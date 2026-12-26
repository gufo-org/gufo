#include "src/families/qwen/npu/qwen3_prefill.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/npu/dense_weights.hpp"
#include "src/families/qwen/npu/instruction_file.hpp"
#include "src/platform/npu/host_ops.hpp"

// qwen3pre.py's layouts (kernels/qwen3pre/plan.py; offsets from
// qwen3pre_<M>_plan.txt). B holds each product's [K][N] weights in phase order,
// column tile (128 outputs) by K tile (64 inputs), each tile the 1x2 8x8-block
// shuffle of bfp16ebs8 blocks (8 consecutive inputs of one output). A token
// record is [xn | x | o | pad] bf16 (REC elements); the input goes into x.
namespace gufo::npu {
namespace {

constexpr int kRecordH = 2048;
constexpr int kAlign = 32;  // rows a sequence starts at a multiple of
constexpr unsigned kArgA = 3, kArgB = 4, kArgC = 5;

int Padded(int rows) {
  return (rows + kAlign - 1) / kAlign * kAlign;
}

float FromBf16(std::uint16_t h) {
  return std::bit_cast<float>(std::uint32_t(h) << 16);
}

struct Gemm {
  int layer, K, N;
  std::string name;
  std::size_t b;  // offset in bfp16 blocks
};

struct Variant {
  int M{};
  std::size_t rec{}, qkv_row{}, piece{}, b_size{}, c_size{}, qs{};
  std::vector<Gemm> gemms;
  // Per layer: where its q/k norm weights, and its queries, keys and values go.
  std::vector<std::size_t> norms, pieces;
  Program program;
  Instructions ins;
};

Variant ReadPlan(const std::filesystem::path& file) {
  std::ifstream in(file);
  if (!in)
    throw Error("Qwen3Prefill: no plan " + file.string());
  Variant v;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "M")
      s >> v.M;
    else if (key == "rec")
      s >> v.rec;
    else if (key == "qkv_row")
      s >> v.qkv_row;
    else if (key == "piece_size")
      s >> v.piece;
    else if (key == "b_size")
      s >> v.b_size;
    else if (key == "c_size")
      s >> v.c_size;
    else if (key == "qs")
      s >> v.qs;
    else if (key == "gemm") {
      Gemm g;
      s >> g.layer >> g.name >> g.K >> g.N >> g.b;
      v.gemms.push_back(g);
    } else if (key == "layer") {
      int l;
      std::size_t norm, piece;
      s >> l >> norm >> piece;
      v.norms.push_back(norm);
      v.pieces.push_back(piece);
    }
  }
  if (v.M <= 0 || v.gemms.empty() || v.pieces.size() != Qwen3Prefill::kLayers)
    throw Error("Qwen3Prefill: bad plan " + file.string());
  return v;
}

}  // namespace

struct Qwen3Prefill::Impl {
  std::vector<Variant> variants;  // by increasing M
  // Shared by the variants, which agree on the weights' layout and on where
  // the norm weights and the RoPE tables are.
  Buffer a, b, c;
  std::vector<std::uint16_t> rope;  // [position][cos 64, sin 64]
  std::vector<int> position;        // of the RoPE table of each row in c
  std::vector<int> start;           // per kAlign rows, as in c
  // The last run's variant and its sequences' first rows, then their end.
  Variant* last{};
  std::vector<int> first;

  void Pack(const Gemm& g, const std::function<void(int, float*)>& column) {
    const std::size_t at = g.b * kDenseBlockBytes;
    PackDenseWeights(g.K, g.N, 0,
                     reinterpret_cast<std::uint8_t*>(b.data()) + at, column);
    b.ToDevice(at, std::size_t(g.K) * std::size_t(g.N) / 8 * kDenseBlockBytes);
  }

  // Tells the cores where the sequences of `first` start and which position
  // each row has.
  void Place(int rows) {
    const Variant& v = variants.back();
    auto* data = reinterpret_cast<std::uint16_t*>(c.data());
    std::vector<int> starts(start.size());
    std::size_t s = 0;
    for (int r = 0; r < rows; ++r) {
      if (s + 2 < first.size() && r == first[s + 1])
        ++s;
      starts[std::size_t(r / kAlign)] = first[s] / kAlign;
      const int p = r - first[s];
      if (std::exchange(position[std::size_t(r)], p) == p)
        continue;
      const std::size_t at = v.qs + std::size_t(r) * v.qkv_row + 4096;
      std::copy_n(rope.data() + std::size_t(p) * kHeadDim, kHeadDim, data + at);
      c.ToDevice(at * 2, kHeadDim * 2);
    }
    if (starts == start)
      return;
    start = starts;
    for (const std::size_t norm : v.norms) {
      const std::size_t at = norm + 2 * kHeadDim;
      for (std::size_t i = 0; i < start.size(); ++i)
        data[at + i] = std::uint16_t(start[i]);
      c.ToDevice(at * 2, start.size() * 2);
    }
  }
};

Qwen3Prefill::Qwen3Prefill() = default;
Qwen3Prefill::~Qwen3Prefill() = default;
Qwen3Prefill::Qwen3Prefill(Qwen3Prefill&&) noexcept = default;
Qwen3Prefill& Qwen3Prefill::operator=(Qwen3Prefill&&) noexcept = default;

Qwen3Prefill Qwen3Prefill::Open(Device& device,
                                const std::filesystem::path& dir) {
  Qwen3Prefill p;
  p.impl_ = std::make_unique<Impl>();
  auto& m = *p.impl_;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    constexpr std::string_view kPrefix = "qwen3pre_";
    if (entry.path().extension() != ".xclbin" ||
        !entry.path().filename().string().starts_with(kPrefix))
      continue;
    const auto stem = dir / entry.path().stem();
    Variant v = ReadPlan(stem.string() + "_plan.txt");
    v.program = Program::Load(device, stem.string() + ".xclbin");
    // The stream is stored compressed: qwen3pre.py writes it at build time.
    v.ins = LoadCompressedInstructions(device, v.program,
                                       stem.string() + ".bin.gz");
    m.variants.push_back(std::move(v));
  }
  if (m.variants.empty())
    throw Error("Qwen3Prefill: no qwen3pre program in " + dir.string());
  std::ranges::sort(m.variants, {}, &Variant::M);
  Variant& most = m.variants.back();
  for (const Variant& v : m.variants)
    if (v.b_size != most.b_size || v.norms != most.norms || v.qs != most.qs)
      throw Error("Qwen3Prefill: variants disagree on the layout");
  m.a = most.program.Allocate(std::size_t(most.M) * most.rec * 2, kArgA);
  m.b = most.program.Allocate(most.b_size * kDenseBlockBytes, kArgB);
  m.c = most.program.Allocate(most.c_size * 2, kArgC);
  if (device.counting())
    return p;
  m.start.assign(std::size_t(most.M / kAlign), -1);
  p.SetRopeTheta(1e6);
  return p;
}

int Qwen3Prefill::max_rows() const noexcept {
  return impl_->variants.back().M;
}

void Qwen3Prefill::SetRopeTheta(double theta) {
  auto& m = *impl_;
  const int rows = max_rows();
  m.rope.clear();
  for (int p = 0; p < rows; ++p)
    for (const bool sine : {false, true})
      for (int i = 0; i < kHeadDim; i += 2) {
        const double a = double(p) * std::pow(theta, -double(i) / kHeadDim);
        m.rope.push_back(
            host::FloatToBf16(float(sine ? std::sin(a) : std::cos(a))));
      }
  m.position.assign(std::size_t(rows), -1);
  m.first = {0, rows};
  m.Place(rows);
}

void Qwen3Prefill::SetLayer(int l, const Layer& w) {
  auto& m = *impl_;
  const Variant& v0 = m.variants.front();
  const std::size_t H = kHidden;
  for (const Gemm& g : v0.gemms) {
    if (g.layer != l)
      continue;
    if (g.name == "qkv") {
      m.Pack(g, [&](int n, float* out) {
        const std::uint16_t* row;
        if (n < 2048)
          row = w.q + std::size_t(n) * H;
        else if (n < 3072)
          row = w.k + std::size_t(n - 2048) * H;
        else
          row = w.v + std::size_t(n - 3072) * H;
        for (std::size_t i = 0; i < H; ++i)
          out[i] = FromBf16(row[i]) * w.input_norm[i];
      });
    } else if (g.name == "attn_out") {
      m.Pack(g, [&](int n, float* out) {
        const std::uint16_t* row = w.o + std::size_t(n) * H;
        for (std::size_t i = 0; i < H; ++i)
          out[i] = FromBf16(row[i]);
      });
    } else if (g.name == "gate_up") {
      m.Pack(g, [&](int n, float* out) {
        const int jb = n / 128, within = n % 128;
        const std::uint16_t* row =
            within < 64 ? w.gate + std::size_t(64 * jb + within) * H
                        : w.up + std::size_t(64 * jb + within - 64) * H;
        for (std::size_t i = 0; i < H; ++i)
          out[i] = FromBf16(row[i]) * w.post_norm[i];
      });
    } else if (g.name == "down") {
      m.Pack(g, [&](int n, float* out) {
        const std::uint16_t* row = w.down + std::size_t(n) * kFfn;
        for (int i = 0; i < kFfn; ++i)
          out[i] = FromBf16(row[i]);
      });
    } else {
      throw Error("Qwen3Prefill: unknown GEMM " + g.name);
    }
  }
  // [q norm * log2(e) / sqrt(128) | k norm]
  const std::size_t at = v0.norms[std::size_t(l)];
  auto* norms = reinterpret_cast<std::uint16_t*>(m.c.data()) + at;
  for (int i = 0; i < kHeadDim; ++i) {
    norms[i] = host::FloatToBf16(
        w.q_norm[i] * float(1.4426950408889634 / std::sqrt(double(kHeadDim))));
    norms[kHeadDim + i] = host::FloatToBf16(w.k_norm[i]);
  }
  m.c.ToDevice(at * 2, 2 * kHeadDim * 2);
}

std::size_t Qwen3Prefill::Together(std::span<const int> rows) noexcept {
  std::size_t n = 0;
  for (int all = 0; n < rows.size(); ++n) {
    all += Padded(rows[n]);
    if (n > 0 && all > kShared)
      break;
  }
  return n;
}

int Qwen3Prefill::RunRows(std::span<const int> rows) const noexcept {
  int all = 0;
  for (const int n : rows)
    all += Padded(n);
  for (const Variant& v : impl_->variants)
    if (v.M >= all)
      return v.M;
  return all;
}

void Qwen3Prefill::Run(std::span<const Sequence> sequences) {
  auto& m = *impl_;
  m.last = nullptr;
  m.first.assign(1, 0);
  for (const Sequence& s : sequences) {
    if (s.rows <= 0)
      throw Error("Qwen3Prefill: empty sequence");
    m.first.push_back(m.first.back() + Padded(s.rows));
  }
  const int n = m.first.back();
  Variant* v = nullptr;
  for (Variant& cand : m.variants)
    if (cand.M >= n) {
      v = &cand;
      break;
    }
  if (!v || n == 0)
    throw Error("Qwen3Prefill: " + std::to_string(n) + " rows exceed " +
                std::to_string(max_rows()));
  // Rows without a sequence belong to the last.
  m.Place(v->M);
  auto* a = reinterpret_cast<std::uint16_t*>(m.a.data());
  host::ParallelFor(std::size_t(v->M), 16, [&](std::size_t lo, std::size_t hi) {
    std::size_t s = 0;
    for (std::size_t r = lo; r < hi; ++r) {
      std::uint16_t* row = a + r * v->rec + kRecordH;  // [x | o]
      while (s < sequences.size() && int(r) >= m.first[s + 1])
        ++s;
      const int i = int(r) - m.first[s];
      if (s < sequences.size() && i < sequences[s].rows)
        host::FloatToBf16(sequences[s].x + std::size_t(i) * kRecordH, row,
                          kRecordH);
      else
        std::fill_n(row, kRecordH, std::uint16_t(0));
      std::fill_n(row + kRecordH, kRecordH, std::uint16_t(0));
    }
  });
  m.a.ToDevice(0, std::size_t(v->M) * v->rec * 2);
  v->program.Start(v->ins, {&m.a, &m.b, &m.c}).Wait();
  m.last = v;
}

void Qwen3Prefill::Kv(std::size_t s, int layer, int head, int n,
                      std::uint16_t* entries) const {
  auto& c = impl_->c;
  const Variant* var = impl_->last;
  if (!var || s + 1 >= impl_->first.size() ||
      impl_->first[s] + n > impl_->first[s + 1])
    throw Error("Qwen3Prefill: no run holds these positions");
  // A piece holds 16 rows of a core's K/V heads 2 q + j, after its queries: K,
  // then V, each [16 blocks of 8 columns][2 halves of the rows][8 x 8] in
  // bfp16, whose groups of eight are V's rows and K's columns.
  constexpr std::size_t kGroup = 8 * kDenseBlockBytes, kHalf = 32 * kGroup;
  const std::size_t first =
      (var->pieces[std::size_t(layer)] + std::size_t(head / 2) * var->piece) *
          2 +
      std::size_t(2 + head % 2) * 2 * kHalf;
  for (int t = 0; t < n; t += 16, entries += 16 * 256) {
    const std::size_t at =
        first + std::size_t((impl_->first[s] + t) / 16) * 8 * var->piece;
    c.FromDevice(at, 2 * kHalf);
    const auto* piece = reinterpret_cast<const std::uint8_t*>(c.data()) + at;
    const int rows = std::min(16, n - t);
    for (int half = 0; half < rows; half += 8)
      for (int d = 0; d < 16; ++d) {
        const std::uint8_t* k = piece + std::size_t(d * 2 + half / 8) * kGroup;
        std::uint16_t block[2][64];
        host::DecodeBfp16Blocks(k, 8, block[0]);
        host::DecodeBfp16Blocks(k + kHalf, 8, block[1]);
        for (int i = 0; i < std::min(8, rows - half); ++i) {
          std::uint16_t* entry = entries + (half + i) * 256 + d * 8;
          std::memcpy(entry, block[0] + i * 8, 16);
          for (int j = 0; j < 8; ++j)
            entry[128 + j] = block[1][j * 8 + i];
        }
      }
  }
}

void Qwen3Prefill::Hidden(std::size_t s, int row, float* out) const {
  auto& a = impl_->a;
  const Variant* var = impl_->last;
  if (!var || s + 1 >= impl_->first.size() || row < 0 ||
      impl_->first[s] + row >= impl_->first[s + 1])
    throw Error("Qwen3Prefill: no run holds this row");
  // The last layer's residual and output.
  const std::size_t at =
      std::size_t(impl_->first[s] + row) * var->rec + kRecordH;
  a.FromDevice(at * 2, 2 * kRecordH * 2);
  const auto* x = reinterpret_cast<const std::uint16_t*>(a.data()) + at;
  for (int i = 0; i < kRecordH; ++i)
    out[i] = FromBf16(x[i]) + FromBf16(x[kRecordH + i]);
}

}  // namespace gufo::npu

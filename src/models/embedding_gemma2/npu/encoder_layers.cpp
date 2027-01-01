#include "src/models/embedding_gemma2/npu/encoder_layers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "src/families/qwen/npu/dense_weights.hpp"
#include "src/families/qwen/npu/instruction_file.hpp"

namespace gufo::models::embedding_gemma2::npu {
namespace host = gufo::npu::host;
using gufo::npu::Error;
using gufo::npu::kDenseBlockBytes;
using gufo::npu::kDenseTileBlocks;

namespace {

constexpr unsigned kArgA = 3, kArgB = 4, kArgC = 5, kArgD = 6;
constexpr int kInputs = 64, kOutputs = 128;  // of a tile of weights
constexpr int kRowStride = 2 * EncoderLayers::kHidden;
constexpr int kTile = 128;  // rows, of which a variant may use fewer

struct Product {
  int layer, K, N;
  std::string name;
  std::size_t b;  // offset in bfp16 blocks
};

// The rotations of the rows of one of the two kinds of heads: [cos | sin] of
// each 128 pairs of columns, at `at` + row * stride + first (and second).
struct Rotation {
  std::size_t at{};
  int stride{}, columns{}, first{}, second{};
  bool operator==(const Rotation&) const = default;
};

// Instructions, in a buffer of their own or, where the driver has no room for
// all streams at once, in host memory until a set needs them.
struct Stream {
  gufo::npu::Instructions own;
  std::vector<std::uint32_t> words;
  std::size_t count{};  // of the words, wherever they are
};

// gemma2enc.py's layout (kernels/gemma2enc/plan.py): offsets in bf16 elements.
struct Variant {
  // Rows, those of a tile, and the groups of 32 that the plan has room for.
  int M{}, tile{}, groups{};
  std::size_t a_size{}, b_size{}, c_size{}, d_size{}, plan{}, first_norm{};
  std::vector<std::int32_t> codes;
  std::vector<Rotation> rotations;
  std::vector<Product> products;
  // Per layer the weights [2][512] of its queries' and keys' norms, and for its
  // attention, its feed-forward block and its own input the weights of the
  // norm of what they add and of the one before the next block.
  std::vector<std::array<std::size_t, 4>> vectors;
  std::vector<std::size_t> own;  // each layer's own input
  Stream ins;
  // The same in two dispatches, if there are such for its length: the layers of
  // the first, where the plan of the second is, and the phases of both.
  struct Parts {
    int layers{}, phases[2]{};
    std::size_t rest_plan{};
    Stream first, rest;
  } parts;
};

Variant ReadPlan(const std::filesystem::path& file) {
  std::ifstream in(file);
  if (!in)
    throw Error("EncoderLayers: no plan " + file.string());
  Variant v;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "M") {
      s >> v.M;
    } else if (key == "tile") {
      s >> v.tile;
    } else if (key == "groups") {
      s >> v.groups;
    } else if (key == "a_size") {
      s >> v.a_size;
    } else if (key == "b_size") {
      s >> v.b_size;
    } else if (key == "c_size") {
      s >> v.c_size;
    } else if (key == "d_size") {
      s >> v.d_size;
    } else if (key == "plan") {
      s >> v.plan;
      for (std::int32_t code; s >> code;)
        v.codes.push_back(code);
    } else if (key == "parts") {
      auto& p = v.parts;
      s >> p.rest_plan >> p.layers >> p.phases[0] >> p.phases[1];
    } else if (key == "rotation") {
      auto& r = v.rotations.emplace_back();
      s >> r.at >> r.stride >> r.columns >> r.first >> r.second;
    } else if (key == "first_norm") {
      s >> v.first_norm;
    } else if (key == "layer") {
      int layer;
      s >> layer;
      for (std::size_t& at : v.vectors.emplace_back())
        s >> at;
      s >> v.own.emplace_back();
    } else if (key == "gemm") {
      Product& p = v.products.emplace_back();
      s >> p.layer >> p.name >> p.K >> p.N >> p.b;
    }
  }
  if (v.M <= 0 || v.tile <= 0 || v.groups * 32 < v.M || v.codes.empty() ||
      v.rotations.size() != 2 || v.own.size() != EncoderLayers::kLayers)
    throw Error("EncoderLayers: bad plan " + file.string());
  return v;
}

}  // namespace

struct EncoderLayers::Impl {
  gufo::npu::Program program;
  std::vector<Variant> variants;  // by increasing M
  // The variants share the buffers and agree on where the weights are.
  gufo::npu::Buffer b;
  struct Set {
    gufo::npu::Buffer a, c, d;
    int max_rows{};
    const Variant* now{};  // of the next run
    int rows{};            // the last one with a text, and one
    bool in_parts{};
    // The streams of the next run: all or the rest, and the first part. Where
    // the driver has no room for every stream, these buffers hold the last
    // ones.
    struct Slot {
      gufo::npu::Instructions buffer;
      const Stream* holds{};
    } all, first;
    gufo::npu::Run run;          // the first part, or all
    std::vector<int> positions;  // of the rows whose rotations are written

    // Where a row is, with the gaps between the tiles.
    [[nodiscard]] std::size_t Place(int row) const {
      return std::size_t(row / now->tile * kTile + row % now->tile);
    }
    [[nodiscard]] std::uint16_t* C(std::size_t at) const {
      return reinterpret_cast<std::uint16_t*>(c.data()) + at;
    }
  } sets[kSets];
  std::vector<std::uint16_t> rotations[2];  // [position][columns]
  double scale = 1;  // of the rows of the next layer, which the weights carry
  bool shares_streams{};

  // Before the run, and not while one of the set is under way.
  static void Fill(Set::Slot& slot, const Stream& stream) {
    if (stream.own || slot.holds == &stream)
      return;
    slot.holds = nullptr;
    slot.buffer.Assign(stream.words);
    slot.holds = &stream;
  }
  static const gufo::npu::Instructions& Of(const Set::Slot& slot,
                                           const Stream& stream) {
    return stream.own ? stream.own : slot.buffer;
  }

  void WriteVector(std::size_t at, const std::uint16_t* w, int count,
                   double by) {
    std::vector<float> values(static_cast<std::size_t>(count));
    host::Bf16ToFloat(w, values.data(), values.size());
    for (float& v : values)
      v = float(v * by);
    for (Set& set : sets) {
      host::FloatToBf16(values.data(), set.C(at), values.size());
      set.c.ToDevice(at * 2, values.size() * 2);
    }
  }
  // A product whose output n is row(n)'s weights times the input, times `by`.
  void Pack(const Product& p, double by,
            const std::function<const std::uint16_t*(int)>& row) {
    const std::size_t at = p.b * kDenseBlockBytes;
    gufo::npu::PackDenseWeights(
        p.K, p.N, 0, reinterpret_cast<std::uint8_t*>(b.data()) + at,
        [&](int n, float* out) {
          host::Bf16ToFloat(row(n), out, std::size_t(p.K));
          for (int i = 0; i < p.K; ++i)
            out[i] = float(out[i] * by);
        });
    b.ToDevice(at, std::size_t(p.N / kOutputs) * std::size_t(p.K / kInputs) *
                       kDenseTileBlocks * kDenseBlockBytes);
  }

  void SetRotations(float window_theta, float full_theta) {
    const std::size_t count = std::size_t(variants.back().M);
    for (std::size_t i = 0; i < 2; ++i) {
      const std::size_t columns = std::size_t(variants[0].rotations[i].columns);
      const double theta = i == 0 ? window_theta : full_theta;
      rotations[i].resize(count * columns);
      std::vector<double> frequency(columns / 2);
      for (std::size_t j = 0; j < columns / 2; ++j)
        frequency[j] =
            double(float(std::pow(theta, -double(2 * j) / double(columns))));
      host::ParallelFor(count, 16, [&](std::size_t begin, std::size_t end) {
        std::vector<float> values(columns);
        for (std::size_t p = begin; p < end; ++p) {
          for (std::size_t j = 0; j < columns / 2; ++j) {
            const double angle = double(p) * frequency[j];
            values[j / 128 * 256 + j % 128] = float(std::cos(angle));
            values[j / 128 * 256 + 128 + j % 128] = float(std::sin(angle));
          }
          host::FloatToBf16(values.data(), &rotations[i][p * columns], columns);
        }
      });
    }
  }
  void WriteRotations(Set& set, std::size_t row, int position) {
    for (std::size_t i = 0; i < 2; ++i) {
      const Rotation& r = set.now->rotations[i];
      const std::size_t columns = std::size_t(r.columns);
      for (const int column : {r.first, r.second}) {
        if (column < 0)
          continue;
        const std::size_t at =
            r.at + row * std::size_t(r.stride) + std::size_t(column);
        std::memcpy(set.C(at), &rotations[i][std::size_t(position) * columns],
                    columns * 2);
        set.c.ToDevice(at * 2, columns * 2);
      }
    }
  }
};

EncoderLayers::EncoderLayers() = default;
EncoderLayers::~EncoderLayers() = default;
EncoderLayers::EncoderLayers(EncoderLayers&&) noexcept = default;
EncoderLayers& EncoderLayers::operator=(EncoderLayers&&) noexcept = default;

EncoderLayers EncoderLayers::Open(gufo::npu::Device& device,
                                  const std::filesystem::path& design,
                                  float window_theta, float full_theta,
                                  bool share_streams) {
  EncoderLayers e;
  e.impl_ = std::make_unique<Impl>();
  auto& m = *e.impl_;
  m.shares_streams = share_streams;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(design, ec)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("gemma2enc_") || !name.ends_with("_plan.txt"))
      continue;
    m.variants.push_back(ReadPlan(entry.path()));
  }
  if (m.variants.empty())
    throw Error("EncoderLayers: no gemma2enc program in " + design.string());
  std::ranges::sort(m.variants, {}, &Variant::M);
  const Variant& most = m.variants.back();
  const auto file = [&](const Variant& v, const char* suffix) {
    return design / ("gemma2enc_" + std::to_string(v.M) + suffix);
  };
  // One program for all variants, which differ in their instructions.
  m.program = gufo::npu::Program::Load(device, file(most, ".xclbin"));
  for (const Variant& v : m.variants)
    if (v.a_size > most.a_size || v.b_size != most.b_size ||
        v.c_size > most.c_size || v.d_size > most.d_size ||
        v.plan != most.plan || v.first_norm != most.first_norm ||
        v.vectors != most.vectors)
      throw Error("EncoderLayers: variants disagree on the layout");
  std::vector<std::pair<Stream*, std::filesystem::path>> files;
  for (Variant& v : m.variants) {
    files.emplace_back(&v.ins, file(v, ".bin.gz"));
    if (v.parts.layers > 0) {
      files.emplace_back(&v.parts.first, file(v, "_first.bin.gz"));
      files.emplace_back(&v.parts.rest, file(v, "_rest.bin.gz"));
    }
  }
  if (device.counting()) {
    // Streams in host memory are counted apart.
    auto host_memory = gufo::npu::Device::Counting();
    auto& on = m.shares_streams ? host_memory : device;
    const auto program = gufo::npu::Program::Load(on, file(most, ".xclbin"));
    for (const auto& [to, path] : files) {
      auto stream = gufo::npu::LoadCompressedInstructions(on, program, path);
      to->count = stream.capacity();
      if (!m.shares_streams)
        to->own = std::move(stream);
    }
  } else {
    std::vector<std::future<std::vector<std::uint32_t>>> streams;
    for (const auto& [to, path] : files)
      streams.push_back(std::async(
          std::launch::async, gufo::npu::ReadCompressedInstructions, path));
    for (std::size_t i = 0; i < streams.size(); ++i) {
      Stream& to = *files[i].first;
      to.words = streams[i].get();
      to.count = to.words.size();
      if (m.shares_streams)
        continue;
      try {
        to.own = m.program.AllocateInstructions(to.words.size());
      } catch (const gufo::npu::InstructionSpaceError&) {
        // Back to host memory with those before, which makes their room free.
        m.shares_streams = true;
        for (std::size_t j = 0; j < i; ++j) {
          Stream& before = *files[j].first;
          const auto words = before.own.words();
          before.words.assign(words.begin(), words.end());
          before.own = {};
        }
        continue;
      }
      to.own.Assign(to.words);
      to.words = std::vector<std::uint32_t>();  // `{}` would keep the memory
    }
  }
  m.b = m.program.Allocate(most.b_size * kDenseBlockBytes, kArgB);
  for (Impl::Set& set : m.sets) {
    const Variant* largest = &most;
    if (&set != m.sets)
      for (const Variant& v : m.variants)
        largest = v.M <= (m.shares_streams ? kSharedStreamRows : kShortRows) ||
                          &v == m.variants.data()
                      ? &v
                      : largest;
    set.max_rows = largest->M;
    if (m.shares_streams) {
      std::size_t all = 0, first = 0;
      for (const Variant& v : m.variants) {
        if (v.M > set.max_rows)
          break;
        all = std::max({all, v.ins.count, v.parts.rest.count});
        first = std::max(first, v.parts.first.count);
      }
      set.all.buffer = m.program.AllocateInstructions(all);
      if (first > 0)
        set.first.buffer = m.program.AllocateInstructions(first);
    }
    set.a = m.program.Allocate(largest->a_size * 2, kArgA);
    set.c = m.program.Allocate(largest->c_size * 2, kArgC);
    set.d = m.program.Allocate(largest->d_size * 2, kArgD);
    if (device.counting())
      continue;
    // The first phase adds nothing to the rows.
    std::memset(set.C(most.first_norm), 0, kHidden * 2);
    set.c.ToDevice(most.first_norm * 2, kHidden * 2);
    set.positions.assign(std::size_t(most.M), -1);
  }
  if (!device.counting())
    m.SetRotations(window_theta, full_theta);
  return e;
}

bool EncoderLayers::shares_streams() const noexcept {
  return impl_->shares_streams;
}

std::size_t EncoderLayers::host_bytes() const noexcept {
  std::size_t words = 0;
  if (impl_->shares_streams)
    for (const Variant& v : impl_->variants)
      words += v.ins.count + v.parts.first.count + v.parts.rest.count;
  return words * 4;
}

int EncoderLayers::max_rows(int set) const noexcept {
  return impl_->sets[set].max_rows;
}

void EncoderLayers::SetLayer(int layer, const Layer& w) {
  auto& m = *impl_;
  const Variant& v = m.variants.back();
  const auto& at = v.vectors[std::size_t(layer)];
  const int head = layer % kPeriod == kPeriod - 1 ? 512 : 256;
  // The queries carry the scale of the scores as powers of two.
  m.WriteVector(at[0], w.q_norm, head, std::numbers::log2e);
  m.WriteVector(at[0] + 512, w.k_norm, head, 1);
  // Rows here are the model's over the scales of the layers before.
  m.WriteVector(at[1], w.after_attention_norm, kHidden, 1 / m.scale);
  m.WriteVector(at[1] + kHidden, w.ffn_norm, kHidden, 1);
  m.WriteVector(at[2], w.after_ffn_norm, kHidden, 1 / m.scale);
  m.WriteVector(at[3], w.after_own_norm, kHidden, 1 / m.scale);
  m.WriteVector(
      (layer == 0 ? v.first_norm : v.vectors[std::size_t(layer) - 1][3]) +
          kHidden,
      w.attention_norm, kHidden, 1);
  const auto rows = [](const std::uint16_t* weights, int n, int K) {
    return weights + std::size_t(n) * std::size_t(K);
  };
  for (const Product& p : v.products) {
    if (p.layer != layer)
      continue;
    const auto all = [&](const std::uint16_t* weights) {
      return [&, weights](int n) { return rows(weights, n, p.K); };
    };
    if (p.name == "qkv") {
      const int queries = 4 * head, keys = (p.N - queries) / 2;
      m.Pack(p, 1, [&](int n) {
        if (n < queries)
          return rows(w.q, n, p.K);
        n -= queries;
        return n < keys ? rows(w.k, n, p.K) : rows(w.v, n - keys, p.K);
      });
    } else if (p.name == "out") {
      m.Pack(p, 1, all(w.out));
    } else if (p.name == "gate_up") {  // 64 gates, then the same channels' up
      m.Pack(p, 1, [&](int n) {
        const int channel = n / kOutputs * 64 + n % 64;
        return rows(n % kOutputs < 64 ? w.gate : w.up, channel, p.K);
      });
    } else if (p.name == "down") {
      m.Pack(p, 1, all(w.down));
    } else if (p.name == "own_gate") {
      m.Pack(p, m.scale, all(w.own_gate));
    } else if (p.name == "own_out") {
      m.Pack(p, 1, all(w.own_out));
    } else {
      throw Error("EncoderLayers: unknown product " + p.name);
    }
  }
  m.scale *= double(w.scale);
}

int EncoderLayers::Begin(int index, std::span<const Text> texts,
                         bool in_parts) {
  auto& m = *impl_;
  Impl::Set& set = m.sets[index];
  set.run = {};  // waits for one that a failure left behind
  const auto v = std::ranges::find_if(m.variants, [&](const Variant& variant) {
    return !texts.empty() && variant.M >= texts.back().last;
  });
  if (v == m.variants.end() || v->M > set.max_rows)
    throw Error("EncoderLayers: the rows exceed " +
                std::to_string(set.max_rows));
  if (set.now && set.now->rotations != v->rotations)
    std::ranges::fill(set.positions, -1);
  set.now = &*v;
  set.rows = texts.back().last;
  std::vector<std::int32_t> plan = v->codes;
  for (std::size_t i = 0; i < texts.size(); ++i) {
    const Text& t = texts[i];
    if (t.first % kTextRows || t.last <= t.first)
      throw Error("EncoderLayers: a text starts between groups of rows");
    // The rows of a block of eight share exponents: also those after a text.
    for (int row = t.first; row < (t.last + 7) / 8 * 8; ++row) {
      const std::size_t at = set.Place(row);
      if (set.positions[at] != row - t.first)
        m.WriteRotations(set, at, set.positions[at] = row - t.first);
    }
    const int end = i + 1 < texts.size() ? texts[i + 1].first : v->groups * 32;
    // The rows after it are computed too, as queries of its keys. Any rotation
    // will do, but what another layout has there may not even leave them
    // numbers, which would reach the texts: no weight is quite zero.
    for (int row = t.last; row < std::min(end, v->M); ++row) {
      const std::size_t at = set.Place(row);
      if (set.positions[at] < 0)
        m.WriteRotations(set, at, set.positions[at] = row - t.first);
    }
    for (int row = t.first; row < end; row += 32)
      plan.insert(plan.end(), {t.first, t.last});
  }
  // Each dispatch has a plan of its own, whose first two numbers are its phases
  // and its first layer: none leaves the cores waiting for another.
  const auto write = [&](std::size_t at) {
    std::memcpy(set.C(at), plan.data(), plan.size() * 4);
    set.c.ToDevice(at * 2, plan.size() * 4);
  };
  set.in_parts = in_parts && v->parts.layers > 0;
  if (set.in_parts)
    Impl::Fill(set.first, v->parts.first);
  Impl::Fill(set.all, set.in_parts ? v->parts.rest : v->ins);
  if (set.in_parts) {
    plan[0] = v->parts.phases[1], plan[1] = v->parts.layers;
    write(v->parts.rest_plan);
    plan[0] = v->parts.phases[0], plan[1] = 0;
  }
  write(v->plan);
  return set.in_parts ? v->parts.layers : kLayers;
}

void EncoderLayers::SetInput(int index, int row, const std::uint16_t* x) {
  Impl::Set& set = impl_->sets[index];
  const std::size_t at = set.Place(row) * kRowStride;
  auto* to = reinterpret_cast<std::uint16_t*>(set.a.data()) + at;
  for (int r = 0; r < 8; ++r)
    std::memcpy(to + r * kRowStride, x + r * kHidden, kHidden * 2);
  set.a.ToDevice(at * 2, 8 * kRowStride * 2);
}

void EncoderLayers::SetOwnInput(int index, int layer, int row,
                                const std::uint16_t* x) {
  Impl::Set& set = impl_->sets[index];
  // In the order of the gate's C objects: 128 x 128 in 8 x 8 blocks.
  const std::size_t place = set.Place(row);
  const std::size_t base = set.now->own[std::size_t(layer)] +
                           place / kTile * 4 * kTile * 128 +
                           place % kTile * 128;
  for (int tile = 0; tile < 4; ++tile) {
    const std::size_t at = base + std::size_t(tile) * kTile * 128;
    std::uint16_t* to = set.C(at);
    for (int block = 0; block < 16; ++block)
      for (int r = 0; r < 8; ++r, to += 8)
        std::memcpy(to, x + r * kHidden + tile * 128 + block * 8, 16);
    set.c.ToDevice(at * 2, 8 * 128 * 2);
  }
}

void EncoderLayers::Enter() const {
  impl_->program.Enter();
}

void EncoderLayers::Start(int index) {
  auto& m = *impl_;
  Impl::Set& set = m.sets[index];
  set.run =
      m.program.Start(set.in_parts ? Impl::Of(set.first, set.now->parts.first)
                                   : Impl::Of(set.all, set.now->ins),
                      {&set.a, &m.b, &set.c, &set.d});
}

void EncoderLayers::Finish(int index) {
  auto& m = *impl_;
  Impl::Set& set = m.sets[index];
  gufo::npu::Run rest;
  if (set.in_parts)
    rest = m.program.Start(Impl::Of(set.all, set.now->parts.rest),
                           {&set.a, &m.b, &set.c, &set.d});
  set.run.Wait();
  rest.Wait();
  set.a.FromDevice(0, (set.Place(set.rows - 1) + 1) * kRowStride * 2);
}

void EncoderLayers::Output(int index, int row, std::uint16_t* x) const {
  const Impl::Set& set = impl_->sets[index];
  const auto* from = reinterpret_cast<const std::uint16_t*>(set.a.data()) +
                     set.Place(row) * kRowStride;
  for (int r = 0; r < 8; ++r)
    std::memcpy(x + r * kHidden, from + r * kRowStride, kHidden * 2);
}

}  // namespace gufo::models::embedding_gemma2::npu

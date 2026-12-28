#include "src/families/qwen/npu/qwen3_decoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/npu/qwen3_weights.hpp"
#include "src/platform/npu/host_ops.hpp"
#include "src/platform/os/module.hpp"

// qwen3dec.py's layouts (kernels/qwen3dec/layout.py; offsets from
// qwen3dec_layout.txt). Core n = 4 c + j is slot j of column c.
namespace gufo::npu {
namespace {

using host::Bf16ToFloat;
using host::FloatToBf16;

constexpr unsigned kArgS = 3, kArgW = 4, kArgH = 5;
constexpr int kCols = Qwen3WeightStreams::kColumns,
              kSlots = Qwen3WeightStreams::kSlots,
              kCores = Qwen3WeightStreams::kCores;
constexpr int kRows = Qwen3Decoder::kRows, kHidden = Qwen3Decoder::kHidden,
              kLayers = Qwen3Decoder::kLayers, kD = Qwen3Decoder::kHeadDim;
constexpr int kSet = 8;  // rows, of which a pass has one or two sets
constexpr std::size_t kPiece = 128, kObject = 9216;
constexpr int kScalars = 14;      // of a pass: qwen3dec.py's SCALARS
constexpr int kEntryBytes = 512;  // one position's k and v, bf16
constexpr int kEntries = kObject / kEntryBytes;

using S = Qwen3WeightStreams;
constexpr std::size_t kRecord = S::kRecord, kNorm = S::kNorm;
constexpr int kLayerUnits = S::kLayer;
constexpr int kUnitColumns = Qwen3WeightFormat::kColumns,
              kUnits = kHidden / kUnitColumns;  // across the hidden size

struct Format : Qwen3WeightFormat {
  [[nodiscard]] constexpr std::size_t At(int units, int norms) const {
    return S::At(*this, units, norms);
  }
};
constexpr Format kExact{{8}}, kDraft{{3}};

// 64 values as two bf16 each, their sum to 2^-17.
void SplitBf16(const float* x, std::uint16_t* hi, std::uint16_t* lo, int n) {
  for (int i = 0; i < n; ++i) {
    hi[i] = FloatToBf16(x[i]);
    lo[i] = FloatToBf16(x[i] - Bf16ToFloat(hi[i]));
  }
}

}  // namespace

struct Qwen3Decoder::Impl {
  Program program;
  DispatchLibrary dispatch;
  // A state holds the inputs and outputs of a pass and the cache. Transfers
  // reach 2 GiB of one, so a larger cache takes two, with half of the sequences
  // each.
  std::array<Buffer, 2> states;
  int bank{};        // the state of the pass
  std::size_t kv{};  // where the cache begins in a state
  Instructions ins;
  std::map<std::string, std::size_t> lay;
  int capacity{}, sequences{};
  int head_rows{}, head_groups{};
  const std::uint16_t* head{};        // [head_rows][kHidden] bf16
  std::vector<float> norm;            // the final norm's weights
  std::vector<float> q_norm, k_norm;  // [layer][kD]
  bool shared{};                      // a drafter reads the cache
  // [position][cos, sin][hi, lo][64]
  std::vector<std::uint16_t> rope;
  Run pending;
  std::vector<Rows> parts;  // of the pass
  // GUFO_NPU_PROFILE: start-to-done times, every 32 passes.
  bool profile{std::getenv("GUFO_NPU_PROFILE") != nullptr};
  std::chrono::steady_clock::time_point started;
  double npu_ms{}, start_ms{};
  int rows{}, timed{}, timed_rows{};

  std::size_t At(const std::string& key) const {
    auto it = lay.find(key);
    if (it == lay.end())
      throw Error("qwen3dec layout lacks " + key);
    return it->second;
  }
  // Bytes of the pass's state.
  std::byte* S(std::size_t at) const {
    return states[std::size_t(bank)].data() + at;
  }

  // How many sequences a state holds.
  [[nodiscard]] int PerState() const {
    constexpr std::size_t kMost = (std::size_t(1) << 31) - 4096;
    const std::size_t all = std::size_t(sequences * capacity + kEntries) *
                            kEntryBytes * kLayers * kKvHeads;
    return kv + all <= kMost ? sequences : (sequences + 1) / 2;
  }
  [[nodiscard]] Buffer& StateOf(int sequence) {
    return states[std::size_t(sequence / PerState())];
  }

  // A state's cache: [layer][head][sequence][position], a head closed by room
  // for the entries of a pass with several sequences (transfers read whole
  // objects, up to one past the last sequence's end).
  [[nodiscard]] std::size_t HeadBytes() const {
    return std::size_t(PerState() * capacity + kEntries) * kEntryBytes;
  }
  // The states for the inputs, outputs and the cache as they now are.
  [[nodiscard]] std::array<Buffer, 2> AllocateStates() const {
    const std::size_t bytes =
        kv + std::size_t(kLayers) * kKvHeads * HeadBytes();
    std::array<Buffer, 2> out;
    out[0] = program.Allocate(bytes, kArgS);
    if (PerState() < sequences)
      out[1] = program.Allocate(bytes, kArgS);
    return out;
  }
  // Where the entries of K/V head `i` of [layer][head] begin in the sequence's
  // state.
  [[nodiscard]] std::size_t KvAt(std::size_t i, int sequence) const {
    return kv + i * HeadBytes() +
           std::size_t(sequence % PerState()) * std::size_t(capacity) *
               kEntryBytes;
  }
  // And those of a pass with several sequences, after the last sequence's.
  [[nodiscard]] std::size_t OwnAt(std::size_t i) const {
    return kv + i * HeadBytes() +
           std::size_t(PerState()) * std::size_t(capacity) * kEntryBytes;
  }
  void Check(int sequence, int pos, int count) const {
    if (sequence < 0 || sequence >= sequences || pos < 0 || count < 0 ||
        pos + count > capacity)
      throw Error("Qwen3Decoder: positions beyond the KV cache");
  }
  // Core n's closing piece i.
  [[nodiscard]] std::size_t Closing(std::size_t n, int i) const {
    return At("closing") + n / kSlots * At("closing_stride") +
           (std::size_t(i) * kSlots + n % kSlots) * kPiece;
  }
  // Moves the entries of a pass to their sequences.
  void Distribute() {
    host::ParallelFor(
        std::size_t(kLayers) * kKvHeads, 16,
        [&](std::size_t lo, std::size_t hi) {
          for (std::size_t i = lo; i < hi; ++i) {
            Buffer& s = states[std::size_t(bank)];
            std::size_t from = OwnAt(i);
            s.FromDevice(from, std::size_t(rows) * kEntryBytes);
            for (const Rows& p : parts) {
              const std::size_t n = std::size_t(p.count) * kEntryBytes,
                                to = KvAt(i, p.sequence) +
                                     std::size_t(p.pos) * kEntryBytes;
              std::memcpy(S(to), S(from), n);
              s.ToDevice(to, n);
              from += n;
            }
          }
        });
  }

  // Makes the entries that a pass put in place readable here.
  void Fetch(const Rows& p) {
    Buffer& s = StateOf(p.sequence);
    host::ParallelFor(
        std::size_t(kLayers) * kKvHeads, 32,
        [&](std::size_t lo, std::size_t hi) {
          for (std::size_t i = lo; i < hi; ++i)
            s.FromDevice(KvAt(i, p.sequence) + std::size_t(p.pos) * kEntryBytes,
                         std::size_t(p.count) * kEntryBytes);
        });
  }

  // Eight columns' transfers, `column` bytes each. In buffers of their own, as
  // transfers reach 2 GiB of one: both copies of the layers, and the head.
  struct Stream {
    Format format;
    std::size_t column{};
    Buffer data;
  };
  Stream exact{kExact}, draft{kDraft}, last{kDraft};

  // Bytes [at, at + n) of core `core`'s stream.
  void Put(const Stream& t, int core, std::size_t at, const void* from,
           std::size_t n) {
    const auto* p = static_cast<const std::byte*>(from);
    while (n > 0) {
      const std::size_t in = at % kRecord, m = std::min(n, kRecord - in);
      std::memcpy(t.data.data() + std::size_t(core / kSlots) * t.column +
                      S::InColumn(core % kSlots, at),
                  p, m);
      p += m, at += m, n -= m;
    }
  }
  static std::size_t ColumnBytes(std::size_t stream) {
    return (stream + kRecord - 1) / kRecord * kRecord * kSlots;
  }
  // `count` units of every core of `t` after `units` units and `norms` norms:
  // rows(core, i, r) sets unit i's eight rows (null: zeros) and returns their
  // first column.
  template<typename Rows>
  void Pack(const Stream& t, int units, int norms, int count, Rows rows) {
    if (!t.column)
      return;
    host::ParallelFor(
        std::size_t(count) * kCores, 4, [&](std::size_t lo, std::size_t hi) {
          for (std::size_t i = lo; i < hi; ++i) {
            const int n = int(i % kCores), u = int(i / kCores);
            const std::uint16_t* r[8];
            const int column = rows(n, u, r);
            std::uint8_t unit[kExact.Unit()];
            t.format.Pack(r, column, unit);
            Put(t, n, t.format.At(units + u, norms), unit, t.format.Unit());
          }
        });
  }
  // Head rows by their exact logits for a normalized state. They compare as
  // the model's own type, BF16, and ties go to the lowest id.
  struct Ranking {
    const Impl& m;
    const float* x;
    Top top{};
    float first{-INFINITY}, second{-INFINITY};

    void Add(int id) {
      float logit;
      host::DotRowsBf16(x, m.head + std::size_t(id) * kHidden, 1, kHidden,
                        &logit);
      const float rounded = Bf16ToFloat(FloatToBf16(logit));
      if (rounded > first || (rounded == first && id < top.id)) {
        second = first, top.second_id = top.id, top.second_logit = top.logit;
        first = rounded, top.id = id, top.logit = logit;
      } else if (rounded > second ||
                 (rounded == second && id < top.second_id)) {
        second = rounded, top.second_id = id, top.second_logit = logit;
      }
    }
  };
  // Each core's 64 weights of a norm.
  void PackNorm(const Stream& t, int units, int norms, const float* norm) {
    if (!t.column)
      return;
    for (int n = 0; n < kCores; ++n) {
      std::uint16_t bf[kNorm / 2];
      host::FloatToBf16(norm + 64 * n, bf, 64);
      Put(t, n, t.format.At(units, norms), bf, kNorm);
    }
  }
};

Qwen3Decoder Qwen3Decoder::Open(Device& device,
                                const std::filesystem::path& dir,
                                const Options& options) {
  if (options.head_rows < 0 || options.head_rows > kMaxHeadRows)
    throw Error("Qwen3Decoder: unsupported head");
  if (options.capacity < 1 || options.capacity > kMaxCapacity ||
      options.sequences < 1 || options.sequences > kSequences)
    throw Error("Qwen3Decoder: unsupported KV cache");
  Qwen3Decoder d;
  d.impl_ = std::make_unique<Impl>();
  auto& m = *d.impl_;
  std::ifstream in(dir / "qwen3dec_layout.txt");
  std::string key;
  std::size_t value;
  while (in >> key >> value)
    m.lay[key] = value;
  if (m.lay.empty())
    throw Error("Qwen3Decoder: no layout in " + dir.string());
  m.kv = m.At("kv");
  m.dispatch = DispatchLibrary::Open(
      dir / ("qwen3dec_dispatch" + std::string(platform::ModuleFileSuffix())),
      kScalars);
  m.program = Program::Load(device, dir / "qwen3dec.xclbin");
  m.capacity = options.capacity;
  m.sequences = options.sequences;
  m.states = m.AllocateStates();
  m.head_rows = options.head_rows;
  m.head_groups = (options.head_rows + 8 * kCores - 1) / (8 * kCores);
  const auto layers = [](const Format& f) {
    return Impl::ColumnBytes(f.At(kLayers * kLayerUnits, 2 * kLayers + 1));
  };
  m.exact.column = layers(kExact);
  m.draft.column = options.draft ? layers(kDraft) : 0;
  m.last.column =
      Impl::ColumnBytes(m.last.format.At(kUnits * m.head_groups, 1));
  m.exact.data = m.program.Allocate(kCols * m.exact.column, kArgW);
  if (options.draft)
    m.draft.data = m.program.Allocate(kCols * m.draft.column, kArgW);
  m.last.data = m.program.Allocate(kCols * m.last.column, kArgH);
  m.ins = m.program.AllocateInstructions(std::size_t(1) << 20);
  if (device.counting())
    return d;
  m.q_norm.resize(std::size_t(kLayers) * kD);
  m.k_norm.resize(m.q_norm.size());
  // The transfers read whole objects: nothing in them may be a stale NaN.
  for (Buffer& s : m.states)
    if (s) {
      std::memset(s.data(), 0, m.kv);
      s.ToDevice(0, m.kv);
    }
  return d;
}

Qwen3Decoder::Qwen3Decoder() = default;
Qwen3Decoder::~Qwen3Decoder() {
  if (impl_ && impl_->pending)
    impl_->pending.Wait();
}
Qwen3Decoder::Qwen3Decoder(Qwen3Decoder&&) noexcept = default;
Qwen3Decoder& Qwen3Decoder::operator=(Qwen3Decoder&&) noexcept = default;

void Qwen3Decoder::SetLayer(int l, const Layer& L) {
  auto& m = *impl_;
  constexpr std::size_t H = kHidden, I = Qwen3Decoder::kFfn;
  const int units = l * kLayerUnits, norms = 2 * l;
  // Eight consecutive rows of a [.][width] matrix, from `row`.
  const auto eight = [](const std::uint16_t* matrix, std::size_t width, int row,
                        const std::uint16_t** r) {
    for (int o = 0; o < 8; ++o)
      r[o] = matrix + std::size_t(row + o) * width;
  };
  for (const Impl::Stream* t : {&m.exact, &m.draft}) {
    m.PackNorm(*t, units, norms, L.input_norm);
    m.Pack(*t, units, norms + 1, S::kQkv,
           [&](int n, int u, const std::uint16_t** r) {
             const int c = n / kSlots, j = n % kSlots, row = u % 16 * 8;
             if (j < 2)
               eight(L.q, H, (2 * c + j) * kD + row, r);
             else
               eight(j == 2 ? L.k : L.v, H, c * kD + row, r);
             return u / 16 * kUnitColumns;
           });
    m.Pack(*t, units + S::kQkv, norms + 1, S::kOut,
           [&](int n, int u, const std::uint16_t** r) {
             eight(L.o, H, 64 * n + u % 8 * 8, r);
             return u / 8 * kUnitColumns;
           });
    m.PackNorm(*t, units + S::kQkv + S::kOut, norms + 1, L.post_attention_norm);
    // Three pieces of 64 channels: per eight their gate, then up rows.
    m.Pack(*t, units + S::kQkv + S::kOut, norms + 2, S::kGateUp,
           [&](int n, int u, const std::uint16_t** r) {
             const int g = u % 48;
             eight(g % 2 == 0 ? L.gate : L.up, H,
                   (g / 16 * kCores + n) * 64 + g % 16 / 2 * 8, r);
             return u / 48 * kUnitColumns;
           });
    m.Pack(*t, units + S::kQkv + S::kOut + S::kGateUp, norms + 2, S::kDown,
           [&](int n, int u, const std::uint16_t** r) {
             eight(L.down, I, 64 * n + u % 8 * 8, r);
             return u / 8 * kUnitColumns;
           });
  }
  std::copy_n(L.q_norm, kD, m.q_norm.data() + l * kD);
  std::copy_n(L.k_norm, kD, m.k_norm.data() + l * kD);
  // The q and k norms close each column's q/k/v results; the queries' are times
  // log2(e) / sqrt(D), which makes the scores exponents of two.
  float scaled[kD];
  for (int i = 0; i < kD; ++i)
    scaled[i] = L.q_norm[i] * 1.4426950409f / std::sqrt(float(kD));
  for (std::size_t c = 0; c < kCols * 2; ++c) {
    const std::size_t to = m.At("qkv") + std::size_t(l) * m.At("qkv_stride") +
                           c * m.At("qkv_set") + 16384;
    for (Buffer& s : m.states) {
      if (!s)
        continue;
      auto* p = reinterpret_cast<std::uint16_t*>(s.data() + to);
      host::FloatToBf16(scaled, p, kD);
      host::FloatToBf16(L.k_norm, p + kD, kD);
      s.ToDevice(to, 512);
    }
  }
}

void Qwen3Decoder::SetHead(const std::uint16_t* weights, const float* norm) {
  auto& m = *impl_;
  m.head = weights;
  m.norm.assign(norm, norm + kHidden);
  m.PackNorm(m.exact, kLayers * kLayerUnits, 2 * kLayers, norm);
  m.PackNorm(m.draft, kLayers * kLayerUnits, 2 * kLayers, norm);
  m.PackNorm(m.last, 0, 0, norm);
  constexpr int kProduct = kUnits * S::kHeadGroups;
  m.Pack(m.last, 0, 1, kUnits * m.head_groups,
         [&](int n, int u, const std::uint16_t** r) {
           const int first = u / kProduct * S::kHeadGroups,
                     groups = std::min(S::kHeadGroups, m.head_groups - first);
           u %= kProduct;
           for (int o = 0; o < 8; ++o) {
             const int row = ((first + u % groups) * kCores + n) * 8 + o;
             r[o] = row < m.head_rows ? weights + std::size_t(row) * kHidden
                                      : nullptr;
           }
           return u / groups * kUnitColumns;
         });
  // The weights are complete.
  for (Impl::Stream* t : {&m.exact, &m.draft, &m.last})
    if (t->column)
      t->data.ToDevice(0, kCols * t->column);
}

void Qwen3Decoder::SetRopeTheta(double theta) {
  auto& m = *impl_;
  m.rope.resize(std::size_t(kMaxCapacity) * 256);  // Resize may need them all
  host::ParallelFor(
      std::size_t(kMaxCapacity), 64, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t pos = lo; pos < hi; ++pos) {
          float cs[64], sn[64];
          for (int i = 0; i < 64; ++i) {
            const double a =
                double(pos) * std::pow(theta, -double(2 * i) / 128.0);
            cs[i] = float(std::cos(a));
            sn[i] = float(std::sin(a));
          }
          std::uint16_t* p = m.rope.data() + pos * 256;
          SplitBf16(cs, p, p + 64, 64);
          SplitBf16(sn, p + 128, p + 192, 64);
        }
      });
}

void Qwen3Decoder::WriteKv(
    int sequence, int pos, int count,
    const std::function<void(int, int, std::uint16_t*)>& fill) {
  auto& m = *impl_;
  Wait();
  m.Check(sequence, pos, count);
  Buffer& s = m.StateOf(sequence);
  host::ParallelFor(
      std::size_t(kLayers) * kKvHeads, 8, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
          const std::size_t at =
              m.KvAt(i, sequence) + std::size_t(pos) * kEntryBytes;
          fill(int(i / kKvHeads), int(i % kKvHeads),
               reinterpret_cast<std::uint16_t*>(s.data() + at));
          s.ToDevice(at, std::size_t(count) * kEntryBytes);
        }
      });
}

void Qwen3Decoder::Save(int sequence, int count, std::uint16_t* k,
                        std::uint16_t* v) {
  auto& m = *impl_;
  Wait();
  m.Check(sequence, 0, count);
  Buffer& s = m.StateOf(sequence);
  host::ParallelFor(
      std::size_t(kLayers) * kKvHeads, 8, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
          const std::size_t at = m.KvAt(i, sequence);
          s.FromDevice(at, std::size_t(count) * kEntryBytes);
          for (std::size_t r = 0; r < std::size_t(count); ++r) {
            const std::byte* p = s.data() + at + r * kEntryBytes;
            const std::size_t to = (i * std::size_t(count) + r) * kD;
            std::memcpy(k + to, p, kEntryBytes / 2);
            std::memcpy(v + to, p + kEntryBytes / 2, kEntryBytes / 2);
          }
        }
      });
}

void Qwen3Decoder::Restore(int sequence, int count, const std::uint16_t* k,
                           const std::uint16_t* v, int held) {
  auto& m = *impl_;
  Wait();
  m.Check(sequence, 0, count);
  if (count > held)
    throw Error("Qwen3Decoder: too few KV entries");
  Buffer& s = m.StateOf(sequence);
  host::ParallelFor(
      std::size_t(kLayers) * kKvHeads, 8, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
          const std::size_t at = m.KvAt(i, sequence);
          for (std::size_t r = 0; r < std::size_t(count); ++r) {
            std::byte* p = s.data() + at + r * kEntryBytes;
            const std::size_t from = (i * std::size_t(held) + r) * kD;
            std::memcpy(p, k + from, kEntryBytes / 2);
            std::memcpy(p + kEntryBytes / 2, v + from, kEntryBytes / 2);
          }
          s.ToDevice(at, std::size_t(count) * kEntryBytes);
        }
      });
}

int Qwen3Decoder::capacity() const noexcept {
  return impl_->capacity;
}

int Qwen3Decoder::sequences() const noexcept {
  return impl_->sequences;
}

int Qwen3Decoder::together() const {
  return impl_->PerState();
}

void Qwen3Decoder::Resize(int sequences, int capacity,
                          std::span<const int> kept) {
  auto& m = *impl_;
  if (capacity < 1 || capacity > kMaxCapacity || sequences < 1 ||
      sequences > kSequences || kept.size() > std::size_t(kSequences) ||
      m.shared)
    throw Error("Qwen3Decoder: unsupported KV cache");
  for (std::size_t q = 0; q < kept.size(); ++q)
    if (kept[q] != 0) {
      m.Check(int(q), 0, kept[q]);
      if (int(q) >= sequences || kept[q] > capacity)
        throw Error("Qwen3Decoder: positions beyond the KV cache");
    }
  Wait();
  // Both layouts for a moment: where an entry was and where it goes.
  constexpr std::size_t kCaches = std::size_t(kLayers) * kKvHeads;
  std::vector<std::size_t> from(kCaches * kept.size());
  std::vector<Buffer*> state(kept.size());
  for (std::size_t q = 0; q < kept.size(); ++q) {
    if (kept[q] == 0)
      continue;
    state[q] = &m.StateOf(int(q));
    for (std::size_t i = 0; i < kCaches; ++i)
      from[i * kept.size() + q] = m.KvAt(i, int(q));
  }
  const int old_sequences = std::exchange(m.sequences, sequences),
            old_capacity = std::exchange(m.capacity, capacity);
  std::array<Buffer, 2> next;
  try {
    next = m.AllocateStates();
  } catch (...) {
    m.sequences = old_sequences;
    m.capacity = old_capacity;
    throw;
  }
  if (next[0].data() == nullptr) {  // on a counting device
    m.states = std::move(next);
    return;
  }
  // Before the cache are the norm weights of its queries and keys.
  for (Buffer& s : next)
    if (s) {
      std::memcpy(s.data(), m.states[0].data(), m.kv);
      s.ToDevice(0, m.kv);
    }
  host::ParallelFor(kCaches, 16, [&](std::size_t lo, std::size_t hi) {
    for (std::size_t i = lo; i < hi; ++i)
      for (std::size_t q = 0; q < kept.size(); ++q) {
        if (kept[q] == 0)
          continue;
        const std::size_t n = std::size_t(kept[q]) * kEntryBytes,
                          was = from[i * kept.size() + q],
                          to = m.KvAt(i, int(q));
        Buffer& s = next[std::size_t(int(q) / m.PerState())];
        state[q]->FromDevice(was, n);
        std::memcpy(s.data() + to, state[q]->data() + was, n);
        s.ToDevice(to, n);
      }
  });
  m.states = std::move(next);
  m.bank = 0;
}

void Qwen3Decoder::Start(const float* rows, std::span<const Rows> parts,
                         const Pass& pass) {
  auto& m = *impl_;
  Wait();
  int count = 0, longest = 0;
  for (const Rows& p : parts) {
    m.Check(p.sequence, p.pos, p.count);
    if (p.count < 1 || (count > 0 && p.sequence <= (&p)[-1].sequence))
      throw Error("Qwen3Decoder: unordered or empty rows");
    count += p.count;
    longest = std::max(longest, p.pos);
  }
  if (count < 1 || count > kRows)
    throw Error("Qwen3Decoder: unsupported number of rows");
  const int per_state = m.PerState();
  m.bank = parts.front().sequence / per_state;
  if (parts.back().sequence / per_state != m.bank)
    throw Error("Qwen3Decoder: sequences that do not go together");
  Buffer& state = m.states[std::size_t(m.bank)];
  Impl::Stream& layers = pass.draft ? m.draft : m.exact;
  if (!layers.column)
    throw Error("Qwen3Decoder: no draft weights");
  const auto t0 = std::chrono::steady_clock::now();

  // [column][set][core][8 groups][8 rows][8]
  const std::size_t input = m.At("input");
  const int sets = (count + kSet - 1) / kSet;
  for (int n = 0; n < kCores; ++n)
    for (int g = 0; g < 8; ++g)
      for (int r = 0; r < sets * kSet; ++r) {
        std::byte* to =
            m.S(input + std::size_t(n / kSlots * 2 + r / kSet) * kObject +
                std::size_t(n % kSlots) * 2048 +
                std::size_t(g * 8 + r % kSet) * 32);
        if (r < count)
          std::memcpy(to, rows + std::size_t(r) * kHidden + 64 * n + 8 * g, 32);
        else
          std::memset(to, 0, 32);
      }
  // The pass reads the caches of every sequence between the first and the last.
  const int first = parts.front().sequence,
            sequences = parts.back().sequence - first + 1;
  const int objects = std::max(1, (longest + kEntries - 1) / kEntries);
  // Whole products of the head.
  constexpr int kProduct = 8 * kCores * S::kHeadGroups;
  const int rounds = (pass.head_rows + kProduct - 1) / kProduct;
  const int groups = std::min(rounds * S::kHeadGroups, m.head_groups);
  alignas(64) std::int32_t params[32] = {};
  params[0] = kLayers;
  params[1] = count;
  params[2] = sequences;
  params[3] = groups;
  params[4] = layers.format.bits;
  params[5] = objects;
  params[6] = sets;
  int position[kRows] = {};  // of each row
  {
    int row = 0, sequence = 0;
    for (const Rows& p : parts) {
      for (; sequence <= p.sequence - first; ++sequence)
        params[8 + sequence] = p.pos, params[16 + sequence] = row;
      for (int i = 0; i < p.count; ++i)
        position[row++] = p.pos + i;
    }
    params[16 + sequence] = row;
  }
  for (std::size_t c = 0; c < 2 * kCols; ++c)
    std::memcpy(m.S(m.At("params") + c * kObject), params, sizeof(params));
  // Per set and group of eight dimensions [cos hi, cos lo, sin hi, sin lo] of
  // [8 rows][8].
  auto* rope = reinterpret_cast<std::uint16_t*>(m.S(m.At("rope")));
  for (int r = 0; r < sets * kSet; ++r)
    for (int g = 0; g < 8; ++g)
      for (int part = 0; part < 4; ++part)
        std::memcpy(
            rope + (((r / kSet * 8 + g) * 4 + part) * kSet + r % kSet) * 8,
            m.rope.data() + std::size_t(position[r]) * 256 + part * 64 + g * 8,
            16);
  state.ToDevice(input, 2 * kCols * kObject);
  state.ToDevice(m.At("rope"), kObject);

  // One sequence's own entries go where they belong.
  const bool apart = parts.size() > 1;
  const std::size_t head = m.HeadBytes(),
                    sequence = std::size_t(m.capacity) * kEntryBytes;
  const std::int32_t scalars[kScalars] = {
      std::int32_t(layers.column),
      std::int32_t(layers.column),
      std::int32_t(m.last.column),
      std::int32_t(Impl::ColumnBytes(m.last.format.At(kUnits * groups, 1))),
      kLayers,
      std::int32_t(m.KvAt(0, first)),
      std::int32_t(kKvHeads * head),
      std::int32_t(head),
      std::int32_t(sequence),
      sequences,
      objects,
      std::int32_t(apart ? std::size_t(per_state - first % per_state) * sequence
                         : std::size_t(longest) * kEntryBytes),
      sets,
      std::max(rounds, 1)};
  m.ins.Assign(m.dispatch.Generate(scalars));
  m.pending = m.program.Start(m.ins, {&state, &layers.data, &m.last.data});
  m.rows = count;
  m.parts.assign(parts.begin(), parts.end());
  m.started = std::chrono::steady_clock::now();
  m.start_ms +=
      std::chrono::duration<double, std::milli>(m.started - t0).count();
}

void Qwen3Decoder::Wait() {
  auto& m = *impl_;
  if (!m.pending)
    return;
  m.pending.Wait();
  m.pending = Run();
  if (m.profile) {
    m.timed_rows += m.rows;
    m.npu_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - m.started)
                    .count();
    if (++m.timed == 32) {
      std::fprintf(stderr,
                   "qwen3dec: per pass %.1f rows, start %.2f npu %.2f ms\n",
                   m.timed_rows / 32.0, m.start_ms / 32, m.npu_ms / 32);
      m.timed = m.timed_rows = 0;
      m.npu_ms = m.start_ms = 0;
    }
  }
  m.states[std::size_t(m.bank)].FromDevice(m.At("closing"),
                                           kCols * m.At("closing_stride"));
  if (m.parts.size() > 1)
    m.Distribute();
  else if (m.shared)
    m.Fetch(m.parts.front());
}

Qwen3Decoder::Top Qwen3Decoder::top(int row) const {
  const auto& m = *impl_;
  // Each core's two best rows, [key, id] twice; keys order like their floats
  // and map to them and back.
  std::int32_t found[kCores][2][2];
  float best = -INFINITY;
  const auto value = [](std::int32_t key) {
    return std::bit_cast<float>(key ^ ((key >> 31) & 0x7FFFFFFF));
  };
  for (std::size_t n = 0; n < kCores; ++n) {
    std::memcpy(found[n],
                m.S(m.Closing(n, row / kSet) + std::size_t(row % kSet) * 16),
                16);
    for (const auto& [key, id] : found[n])
      if (key != INT32_MIN && id < m.head_rows)
        best = std::max(best, value(key));
  }
  // The row after the final norm: the exact weights decide among the rows
  // that the head's few bits, off by up to about four, leave in question.
  alignas(64) float x[kHidden];
  Hidden(row, x);
  host::RmsNormRows(x, x, 1, kHidden, m.norm.data(), 1e-6f);
  Impl::Ranking ranking{m, x};
  for (const auto& core : found)
    for (const auto& [key, id] : core)
      if (key != INT32_MIN && id < m.head_rows && value(key) >= best - 10.0f)
        ranking.Add(id);
  return ranking.top;
}

Qwen3CpuDraft::View Qwen3Decoder::DraftView() {
  auto& m = *impl_;
  if (!m.draft.column || !m.head)
    throw Error("Qwen3Decoder: no draft weights");
  if (m.PerState() < m.sequences)
    throw Error("Qwen3Decoder: no drafts from a cache of this size");
  m.shared = true;
  return {.layers = m.draft.data.data(),
          .head = m.last.data.data(),
          .layers_column = m.draft.column,
          .head_column = m.last.column,
          .head_groups = m.head_groups,
          .q_norm = m.q_norm.data(),
          .k_norm = m.k_norm.data(),
          .rope = m.rope.data(),
          .kv = m.states[0].data() + m.KvAt(0, 0),
          .kv_head = m.HeadBytes(),
          .kv_sequence = std::size_t(m.capacity) * kEntryBytes,
          .sequences = m.sequences};
}

Qwen3Decoder::Top Qwen3Decoder::Best(const Qwen3CpuDraft::Result& r) const {
  const auto& m = *impl_;
  float best = -INFINITY;
  for (const auto& c : r.best)
    if (c.id >= 0 && c.id < m.head_rows)
      best = std::max(best, c.logit);
  Impl::Ranking ranking{m, r.hidden};
  for (const auto& c : r.best)
    if (c.id >= 0 && c.id < m.head_rows && c.logit >= best - 10.0f)
      ranking.Add(c.id);
  return ranking.top;
}

void Qwen3Decoder::Hidden(int row, float* out) const {
  const auto& m = *impl_;
  // After the best rows, a core's 16 pieces of a set, [8 groups][8 rows][8].
  const int sets = (m.rows + kSet - 1) / kSet;
  for (std::size_t n = 0; n < kCores; ++n)
    for (std::size_t g = 0; g < 8; ++g)
      std::memcpy(out + 64 * n + 8 * g,
                  m.S(m.Closing(n, sets + row / kSet * 16 + int(2 * g) +
                                       row % kSet / 4) +
                      std::size_t(row % 4) * 32),
                  32);
}

}  // namespace gufo::npu

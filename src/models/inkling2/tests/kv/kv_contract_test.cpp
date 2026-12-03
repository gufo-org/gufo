// GPU test of the Inkling 2 Mini K/V reader contract, both storages.
//
//   inkling2_kv_contract_test [--rows N] [--verbose]
//
// The Q8_0 layout only works because every reader dequantizes into the same
// fp16 registers the fp16 path loads: no attention, softmax or reduction
// arithmetic may change. This test proves that on the real kernels. It builds
// one synthetic K/V cache, encodes it to Q8_0 rows with a host implementation
// of `kv_layout.hpp` written from that header's documentation (not from the
// production helpers), dequantizes those rows into an fp16 shadow cache, and
// runs the decode kernels twice over the same arguments and the same logical
// values: once with `kv8 = 0` on the shadow cache, once with `kv8 = 1` on the
// Q8_0 rows. Every output float, split maximum and split normalizer must be
// bit-identical. A wrong scale index, head offset, quant stride, ring modulo or
// dequantize rounding cannot pass.
//
// Both decode bodies read K through `q8_load_half` -> `q8_load8` (the helper
// the prefill flash kernel's staging calls with the same arguments) and V
// through `q8_load_quad`; running the single-row and the batched entry points
// therefore covers both loaders and both indexing schemes (ring `row(pk)` and
// the global visits' linear `pk`).
//
// Needs a HIP device but no model file: it runs in seconds.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/kv_layout.hpp"

namespace i2 = gufo::models::inkling2;

namespace {

constexpr int kHd = 128;       // head dimension
constexpr int kNh = 24;        // query heads (3 per KV head)
constexpr int kNkv = 8;        // KV heads
constexpr int kWin = 1024;     // the model's sliding window
constexpr int kMaxRows = 4;    // AttnDecodeRows batches below
constexpr int kMaxSplit = 16;  // the engine's deepest split at 2,048 keys
constexpr std::size_t kRow = i2::kKvWidth;

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    std::fprintf(stderr, "inkling2 kv contract: %s: %s\n", what,
                 hipGetErrorString(e));
    std::exit(1);
  }
}

template<class T>
struct Dev {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Dev(std::size_t count) : n(count) {
    if (hipMalloc(&p, sizeof(T) * count) != hipSuccess)
      throw std::runtime_error("hipMalloc failed");
  }
  ~Dev() {
    if (p)
      (void)hipFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void Put(const std::vector<T>& v) {
    if (hipMemcpy(p, v.data(), sizeof(T) * v.size(), hipMemcpyHostToDevice) !=
        hipSuccess)
      throw std::runtime_error("hipMemcpy to device failed");
  }
  std::vector<T> Get(std::size_t count) const {
    std::vector<T> v(count);
    if (hipMemcpy(v.data(), p, sizeof(T) * count, hipMemcpyDeviceToHost) !=
        hipSuccess)
      throw std::runtime_error("hipMemcpy to host failed");
    return v;
  }
};

// One Q8_0 row of `kv_layout.hpp`, written from its documentation: block b's
// fp16 scale at byte 2 b, its 32 quants at byte 64 + 32 b, and value i's quant
// at byte 64 + i with `value = quant * scale[value / 32]`.
struct Q8Row {
  std::vector<std::uint8_t> bytes;
  std::vector<__half> dequantized;
};

Q8Row EncodeQ8Row(const float* values) {
  Q8Row row;
  row.bytes.assign(i2::kKvQ8RowBytes, 0);
  row.dequantized.assign(kRow, __float2half(0.0f));
  auto* scales = reinterpret_cast<__half*>(row.bytes.data());
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    float amax = 0.0f;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      amax = std::fmax(amax, std::fabs(values[b * i2::kKvQ8Block + i]));
    const __half scale = __float2half(amax / 127.0f);
    scales[b] = scale;
    const float d = __half2float(scale);
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      const std::size_t at = b * i2::kKvQ8Block + i;
      int q = 0;
      if (d > 0.0f)
        q = static_cast<int>(std::round(values[at] / d));
      q = std::max(-127, std::min(127, q));
      row.bytes[i2::kKvQ8QuantOffset + at] =
          static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      // The readers dequantize with one f16 rounding of q * d.
      row.dequantized[at] = __float2half(static_cast<float>(q) * d);
    }
  }
  return row;
}

// The key bucket `row_chunk` (fast.hip) derives for a global visit at `p`, i.e.
// the number of keys one split covers.
int Bucket(int p) {
  int b = 2048;
  while (b < p + 1)
    b *= 2;
  const int c = std::min(std::max(b / 32, 128), 2048);
  return std::max(c, (b / 256 + 63) / 64 * 64);
}

// Deterministic cache values with a wide dynamic range, all-zero blocks, a zero
// row, a large row and a tiny row, so every scale shape is covered.
std::vector<float> CacheValues(std::size_t rows, int flavour) {
  std::vector<float> v(rows * kRow);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::size_t row = i / kRow, at = i % kRow;
    const float base =
        0.4f * std::sin(static_cast<float>(at + flavour) * 0.011f) +
        0.05f * std::cos(static_cast<float>(at) * 0.37f);
    float k = 1.0f;
    if (row % 37 == 5)
      k = 0.0f;
    else if (row % 37 == 11)
      k = 40.0f;
    else if (row % 37 == 23)
      k = 1e-2f;
    v[i] = ((at / i2::kKvQ8Block) % 7 == 3) ? 0.0f : base * k;
  }
  return v;
}

struct Case {
  int pos = 0;                 // first row's position
  int cap = 0;                 // KV rows (position p lives in row p % cap)
  int nsplit = 1;              // splits of the decode
  std::vector<int> positions;  // one per row (AttnDecodeRows), empty = one row
};

struct Harness {
  int rows = 0;
  Dev<__half> k16, v16;
  Dev<std::uint8_t> k8, v8;
  Dev<float> q, r, qscale, rclip;
  Dev<__half> bt;
  Dev<float> sink, out, ws_o, ws_m, ws_l;
  Dev<i2::fast::SlotEntry> slot;
  Dev<int> pos;

  explicit Harness(int cache_rows)
      : rows(cache_rows),
        k16(std::size_t{cache_rows} * kRow),
        v16(std::size_t{cache_rows} * kRow),
        k8(std::size_t{cache_rows} * i2::kKvQ8RowBytes),
        v8(std::size_t{cache_rows} * i2::kKvQ8RowBytes),
        q(std::size_t{kNh} * kHd * kMaxRows),
        // r shares q's token stride in AttnArgs, so it is padded to it.
        r(std::size_t{kNh} * kHd * kMaxRows),
        qscale(std::size_t{kNh} * kHd),
        rclip(std::size_t{kNh} * 16),
        bt(std::size_t{kWin} * 16),
        sink(std::size_t{kNh} * kMaxRows),
        out(std::size_t{kNh} * kHd * kMaxRows),
        ws_o(std::size_t{kMaxSplit} * kNkv * 12 * kHd * kMaxRows),
        ws_m(std::size_t{kMaxSplit} * kNkv * 12 * kMaxRows),
        ws_l(std::size_t{kMaxSplit} * kNkv * 12 * kMaxRows),
        slot(std::size_t{48} * kMaxRows),
        pos(kMaxRows) {
    const std::vector<float> kvals =
        CacheValues(std::size_t{cache_rows}, /*flavour=*/0);
    const std::vector<float> vvals =
        CacheValues(std::size_t{cache_rows}, /*flavour=*/5);
    std::vector<__half> shadow_k(std::size_t{cache_rows} * kRow),
        shadow_v(std::size_t{cache_rows} * kRow);
    std::vector<std::uint8_t> q8_k(std::size_t{cache_rows} * i2::kKvQ8RowBytes);
    std::vector<std::uint8_t> q8_v(std::size_t{cache_rows} * i2::kKvQ8RowBytes);
    long blocks = 0, saturated = 0;
    for (int row = 0; row < cache_rows; ++row) {
      const Q8Row k = EncodeQ8Row(kvals.data() + std::size_t{row} * kRow);
      const Q8Row v = EncodeQ8Row(vvals.data() + std::size_t{row} * kRow);
      std::memcpy(q8_k.data() + std::size_t{row} * i2::kKvQ8RowBytes,
                  k.bytes.data(), i2::kKvQ8RowBytes);
      std::memcpy(q8_v.data() + std::size_t{row} * i2::kKvQ8RowBytes,
                  v.bytes.data(), i2::kKvQ8RowBytes);
      std::memcpy(shadow_k.data() + std::size_t{row} * kRow,
                  k.dequantized.data(), kRow * sizeof(__half));
      std::memcpy(shadow_v.data() + std::size_t{row} * kRow,
                  v.dequantized.data(), kRow * sizeof(__half));
      for (const Q8Row* plane : {&k, &v}) {
        for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
          const auto* qp = reinterpret_cast<const std::int8_t*>(
              plane->bytes.data() + i2::kKvQ8QuantOffset);
          int amax = 0;
          for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
            amax = std::max(amax, std::abs(static_cast<int>(qp[b * 32 + i])));
          if (amax == 0)
            continue;
          // d = amax / 127 is stored as f16: when it is subnormal the scale
          // has too few mantissa bits for the block's largest value to round
          // back to 127 (ggml Q8_0 shares this). The model's K/V rows are O(1).
          const auto* scales =
              reinterpret_cast<const std::uint16_t*>(plane->bytes.data());
          const bool subnormal = ((scales[b] >> 10) & 0x1FU) == 0;
          ++blocks;
          if (amax == 127 || (subnormal && amax == 126)) {
            ++saturated;
            continue;
          }
          throw std::runtime_error("a non-zero block does not peak at 127");
        }
      }
    }
    std::printf("cache: %d rows, %ld non-zero blocks peak at 127\n", cache_rows,
                blocks);
    (void)saturated;
    k16.Put(shadow_k);
    v16.Put(shadow_v);
    k8.Put(q8_k);
    v8.Put(q8_v);

    // Query-side inputs: finite, distinguishable and identical for both runs.
    std::vector<float> qv(q.n), rv(r.n), qs(qscale.n), rc(rclip.n);
    for (std::size_t i = 0; i < qv.size(); ++i)
      qv[i] = 0.3f * std::sin(static_cast<float>(i) * 0.073f);
    for (std::size_t i = 0; i < qs.size(); ++i)
      qs[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
    for (std::size_t i = 0; i < rv.size(); ++i)
      rv[i] = 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    // The kernel reads r's first 16 values of each token's stride.
    for (std::size_t tk = 0; tk < kMaxRows; ++tk)
      for (std::size_t h = 0; h < kNh; ++h)
        for (std::size_t d = 16; d < kHd; ++d)
          rv[(tk * kNh + h) * kHd + d] = 0.0f;
    for (std::size_t i = 0; i < rc.size(); ++i)
      rc[i] = 1.0f;
    q.Put(qv);
    r.Put(rv);
    qscale.Put(qs);
    rclip.Put(rc);
    std::vector<float> sv(sink.n);
    for (std::size_t i = 0; i < sv.size(); ++i)
      sv[i] = -0.5f + 0.01f * static_cast<float>(i % 7);
    sink.Put(sv);
    std::vector<__half> btv(bt.n);
    for (std::size_t i = 0; i < btv.size(); ++i)
      btv[i] = __float2half(0.02f * std::sin(static_cast<float>(i) * 0.05f));
    bt.Put(btv);
    Chk("setup");
  }

  void UploadSlots(const Case& c, int kv8) {
    std::vector<i2::fast::SlotEntry> slots(
        slot.n, i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
    for (std::size_t i = 0; i < slots.size(); i += 48) {
      slots[i].k = kv8 ? static_cast<void*>(k8.p) : static_cast<void*>(k16.p);
      slots[i].v = kv8 ? static_cast<void*>(v8.p) : static_cast<void*>(v16.p);
      slots[i].cap = c.cap;
    }
    slot.Put(slots);
  }

  i2::fast::AttnArgs Args(const Case& c, int kv8) {
    UploadSlots(c, kv8);
    std::vector<int> pv(pos.n, 0);
    if (c.positions.empty())
      pv[0] = c.pos;
    else
      for (std::size_t i = 0; i < c.positions.size(); ++i)
        pv[i] = c.positions[i];
    pos.Put(pv);
    i2::fast::AttnArgs a{};
    a.slot = slot.p;
    a.pos = pos.p;
    a.q = q.p;
    a.r = r.p;
    a.qscale = qscale.p;
    a.rclip = rclip.p;
    a.bt = bt.p;
    a.sink = sink.p;
    a.gate = nullptr;
    a.out = out.p;
    a.ws_o = ws_o.p;
    a.ws_m = ws_m.p;
    a.ws_l = ws_l.p;
    a.ws_tok = kNkv * 12 * c.nsplit;
    a.ldp = kNh * kHd;
    a.swa = 0;
    a.chunk = Bucket(c.pos);
    a.nsplit = c.nsplit;
    a.qk_thr = 30.0f;
    a.r_thr = 30.0f;
    a.tau_floor = 32.0f;
    a.tau_alpha = 0.02f;
    a.kv8 = kv8;
    return a;
  }
};

struct Result {
  std::vector<float> out, ws_o, ws_m, ws_l;
};

Result Run(Harness& h, const Case& c, int kv8, bool rows) {
  const i2::fast::AttnArgs a = h.Args(c, kv8);
  const int nrows = rows ? static_cast<int>(c.positions.size()) : 1;
  const std::size_t ws_elems =
      std::size_t{c.nsplit} * kNkv * 12 * static_cast<std::size_t>(nrows);
  hipStream_t s = nullptr;
  if (rows)
    i2::fast::AttnDecodeRows(s, a, nrows);
  else
    i2::fast::AttnDecode(s, a, nrows);
  Chk(rows ? "attn_decode_rows" : "attn_decode");
  if (hipStreamSynchronize(s) != hipSuccess)
    throw std::runtime_error("stream sync failed");
  Result res;
  res.out = h.out.Get(std::size_t{kNh} * kHd * static_cast<std::size_t>(nrows));
  res.ws_o = h.ws_o.Get(ws_elems * kHd);
  res.ws_m = h.ws_m.Get(ws_elems);
  res.ws_l = h.ws_l.Get(ws_elems);
  return res;
}

bool Compare(const char* label, const std::vector<float>& want,
             const std::vector<float>& got, const char* what) {
  if (want.size() != got.size()) {
    std::printf("FAIL %s: %s size %zu vs %zu\n", label, what, want.size(),
                got.size());
    return false;
  }
  for (std::size_t i = 0; i < want.size(); ++i) {
    const auto a = __builtin_bit_cast(std::uint32_t, want[i]);
    const auto b = __builtin_bit_cast(std::uint32_t, got[i]);
    if (a != b) {
      std::printf("FAIL %s: %s[%zu] fp16 %g != q8_0 %g\n", label, what, i,
                  want[i], got[i]);
      return false;
    }
  }
  return true;
}

bool CaseEqual(Harness& h, const Case& c, bool rows, const char* label) {
  const Result fp16 = Run(h, c, /*kv8=*/0, rows);
  const Result q8 = Run(h, c, /*kv8=*/1, rows);
  bool ok = Compare(label, fp16.out, q8.out, "out");
  ok = Compare(label, fp16.ws_m, q8.ws_m, "ws_m") && ok;
  ok = Compare(label, fp16.ws_l, q8.ws_l, "ws_l") && ok;
  ok = Compare(label, fp16.ws_o, q8.ws_o, "ws_o") && ok;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  int rows = 2048;
  bool verbose = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--rows" && i + 1 < argc)
      rows = std::atoi(argv[++i]);
    else if (k == "--verbose")
      verbose = true;
    else {
      std::fprintf(stderr, "usage: %s [--rows N] [--verbose]\n", argv[0]);
      return 2;
    }
  }
  if (rows < 2048) {
    std::fprintf(stderr, "need --rows >= 2048\n");
    return 2;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    // 77 keeps a future CTest registration honest (SKIP_RETURN_CODE).
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  try {
    Harness h(rows);
    // Decode: positions within the first block, across split boundaries, and
    // past a ring wrap (cap < position), with the split count the engine
    // derives for each position.
    for (const int p : {0, 1, 63, 127, 128, 130, 600, 2047}) {
      for (const int cap : {p + 1, 64}) {
        Case c;
        c.pos = p;
        c.cap = std::min(cap, rows);
        c.nsplit = (p + Bucket(p)) / Bucket(p);
        if (p == 0)
          c.nsplit = 1;
        char label[96];
        std::snprintf(label, sizeof(label), "decode p=%d cap=%d nsplit=%d", p,
                      c.cap, c.nsplit);
        const bool ok = CaseEqual(h, c, /*rows=*/false, label);
        if (verbose)
          std::printf("%s %s\n", ok ? "ok  " : "FAIL", label);
        if (!ok)
          return 1;
      }
    }
    // Rows: one verification step's rows read the same tiles through
    // q8_load_half -> q8_load8, the prefill reader's dequantize.
    for (const int p : {3, 130, 600}) {
      for (const int nb : {1, 2, 3, 4}) {
        Case c;
        c.pos = p;
        c.cap = std::min(p + nb, rows);
        c.nsplit = (p + Bucket(p)) / Bucket(p);
        for (int i = 0; i < nb; ++i)
          c.positions.push_back(p + i);
        char label[96];
        std::snprintf(label, sizeof(label), "rows p=%d nb=%d nsplit=%d", p, nb,
                      c.nsplit);
        const bool ok = CaseEqual(h, c, /*rows=*/true, label);
        if (verbose)
          std::printf("%s %s\n", ok ? "ok  " : "FAIL", label);
        if (!ok)
          return 1;
      }
    }
    std::printf(
        "PASS: fp16 and Q8_0 readers agree bit for bit on both kernels\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "inkling2 kv contract: %s\n", e.what());
    return 1;
  }
}

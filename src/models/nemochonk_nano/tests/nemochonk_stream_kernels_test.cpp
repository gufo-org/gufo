// Streamed experts (Mxfp4Experts::table, GGUF layout) against the resident
// repacked experts: the decode MoE kernels (MoeUp, MoeDown with its combine
// and norm) and the prompt-pass GEMMs (MoeUpGemm, MoeDownGemm) must give the
// same results, bit for bit. Random experts, scattered in a slot buffer in a
// permuted order; never loads the model.
//
// With `--queues N`, under GPU_MAX_HW_QUEUES=N, it checks StreamsConcurrent
// instead: two streams that share the only hardware queue are not concurrent,
// two streams with a queue each are.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefetch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora_kernel.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

constexpr int kTableExperts = 512, kExperts = 24, kUsed = 10;
constexpr int kLatent = 768, kFf = 4096;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}
#define HIPC(x) Check((x), #x)

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  std::uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float Uniform() { return (Next() >> 40) * (1.0f / 16777216.0f); }
  float Normal() {
    const float u1 = std::max(Uniform(), 1e-7f), u2 = Uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
  }
};

template<typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  HIPC(hipMalloc(&p, std::max<std::size_t>(n * sizeof(T), 256)));
  return p;
}

template<typename T>
std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n);
  HIPC(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

template<typename T>
T* Upload(const std::vector<T>& h) {
  T* d = DevAlloc<T>(h.size());
  HIPC(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

/// One expert tensor both ways: the GGUF bytes repacked as Load does, and
/// the same experts copied to scattered slots with their table.
struct Experts {
  hipk::Mxfp4Experts resident;
  hipk::Mxfp4Experts streamed;
  std::vector<void*> owned;
};

Experts Make(int n, int k, bool pairs, int ebase, std::uint64_t seed) {
  const std::size_t kb = k / 32, blocks = kExperts * n * kb;
  const std::size_t expert_bytes = n * kb * 17;
  std::vector<std::uint8_t> raw(blocks * 17);
  Rng r(seed);
  for (std::size_t b = 0; b < blocks; ++b) {
    raw[b * 17] = static_cast<std::uint8_t>(ebase + r.Next() % 4);
    const std::uint64_t v0 = r.Next(), v1 = r.Next();
    for (int i = 0; i < 16; ++i)
      raw[b * 17 + 1 + i] =
          static_cast<std::uint8_t>((i < 8 ? v0 : v1) >> (8 * (i % 8)));
  }
  Experts x;
  std::uint8_t* graw = Upload(raw);
  x.owned.push_back(graw);
  const std::size_t stored =
      pairs ? blocks : hipk::Mxfp4Blocks(kExperts, n, kb);
  auto* qs = DevAlloc<std::uint8_t>(stored * 16);
  auto* e = DevAlloc<std::uint8_t>(stored);
  x.owned.insert(x.owned.end(), {qs, e});
  if (pairs)
    hipk::RepackMxfp4Pairs(nullptr, graw, qs, e, blocks, n, k);
  else
    hipk::RepackMxfp4(nullptr, graw, qs, e, blocks, n, k);
  x.resident = {.qs = qs, .e = e, .n = n, .k = k, .pairs = pairs};
  // Slots in reverse order with a 256-byte gap, as cache slots sit.
  const std::size_t slot = (expert_bytes + 511) / 256 * 256;
  auto* slots = DevAlloc<std::uint8_t>(slot * kExperts);
  x.owned.push_back(slots);
  std::vector<const void*> table(kTableExperts, nullptr);
  for (int i = 0; i < kExperts; ++i) {
    std::uint8_t* dst = slots + slot * (kExperts - 1 - i);
    HIPC(hipMemcpy(dst, raw.data() + i * expert_bytes, expert_bytes,
                   hipMemcpyHostToDevice));
    table[i] = dst;
  }
  const void** gtable = Upload(table);
  x.owned.push_back(gtable);
  x.streamed = {.n = n, .k = k, .table = gtable};
  HIPC(hipDeviceSynchronize());
  return x;
}

/// Routes of `rows` tokens: 10 distinct experts each, skewed so that some
/// experts take several rows (the grouped kernels' path).
std::vector<std::int32_t> Routes(int rows, std::uint64_t seed) {
  Rng r(seed);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(rows) * kUsed);
  for (int t = 0; t < rows; ++t) {
    std::vector<int> pool(kExperts);
    std::iota(pool.begin(), pool.end(), 0);
    for (int j = 0; j < kUsed; ++j) {
      const int pick = j + static_cast<int>(r.Next() % (kExperts - j));
      std::swap(pool[j], pool[pick]);
      ids[t * kUsed + j] = pool[j];
    }
  }
  return ids;
}

std::vector<float> Weights(int rows, std::uint64_t seed) {
  Rng r(seed);
  std::vector<float> w(static_cast<std::size_t>(rows) * kUsed);
  for (auto& v : w)
    v = 0.05f + 0.3f * r.Uniform();
  return w;
}

std::vector<float> Inputs(std::size_t n, std::uint64_t seed) {
  Rng r(seed);
  std::vector<float> x(n);
  for (auto& v : x)
    v = r.Normal();
  return x;
}

int failures = 0;

void Same(const char* what, int rows, const std::vector<float>& a,
          const std::vector<float>& b) {
  std::size_t diff = 0, nonfinite = 0;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      ++diff;
      ++nonfinite;
    } else if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 &&
               !(a[i] == 0.0f && b[i] == 0.0f)) {
      ++diff;
      worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
  }
  std::size_t nonzero = 0;
  for (float v : a)
    nonzero += v != 0.0f && std::isfinite(v);
  std::printf(
      "%-10s rows %4d: %zu of %zu values differ (%zu nonfinite, max finite "
      "%.3g), %zu nonzero\n",
      what, rows, diff, a.size(), nonfinite, worst, nonzero);
  if (diff != 0 || nonzero < a.size() / 4)
    ++failures;
}

/// Decode: MoeUp then MoeDown (combine and norm) on both layouts.
void Decode(const Experts& up, const Experts& down, int rows) {
  const auto ids = Routes(rows, 100 + rows);
  const auto w = Weights(rows, 200 + rows);
  const auto lat = Inputs(static_cast<std::size_t>(rows) * kLatent, 300 + rows);
  std::vector<float> norm(kLatent, 1.0f);
  auto* gids = Upload(ids);
  auto* gw = Upload(w);
  auto* glat = Upload(lat);
  auto* gnorm = Upload(norm);
  const std::size_t entries = static_cast<std::size_t>(rows) * kUsed;
  auto* h = DevAlloc<float>(entries * kFf);
  auto* yslot = DevAlloc<float>(entries * kLatent);
  auto* latn = DevAlloc<float>(static_cast<std::size_t>(rows) * kLatent);
  std::vector<float> h_out[2], latn_out[2];
  for (int pass = 0; pass < 2; ++pass) {
    const auto& u = pass == 0 ? up.resident : up.streamed;
    const auto& d = pass == 0 ? down.resident : down.streamed;
    hipk::MoeUp(nullptr, u, glat, gids, h, rows);
    hipk::MoeDown(nullptr, d, h, gids, gw, yslot, gnorm, latn, kLatent, 1e-5f,
                  rows);
    HIPC(hipDeviceSynchronize());
    h_out[pass] = Down(h, entries * kFf);
    latn_out[pass] = Down(latn, static_cast<std::size_t>(rows) * kLatent);
  }
  Same("MoeUp", rows, h_out[0], h_out[1]);
  Same("MoeDown", rows, latn_out[0], latn_out[1]);
  // Cached and read experts in two launches, as a block with misses runs.
  std::vector<std::int32_t> part[2] = {ids, ids};
  for (std::size_t i = 0; i < ids.size(); ++i)
    part[ids[i] % 3 == 0 ? 0 : 1][i] = -1;
  HIPC(hipMemset(h, 0xff, entries * kFf * sizeof(float)));
  HIPC(hipMemset(yslot, 0xff, entries * kLatent * sizeof(float)));
  std::int32_t* gpart[2] = {Upload(part[0]), Upload(part[1])};
  for (const std::int32_t* g : gpart) {
    hipk::MoeUp(nullptr, up.streamed, glat, g, h, rows);
    hipk::MoeDownSlots(nullptr, down.streamed, h, g, yslot, rows);
  }
  hipk::MoeCombineNorm(nullptr, yslot, gw, gnorm, latn, kLatent, 1e-5f, rows);
  HIPC(hipDeviceSynchronize());
  Same("split up", rows, h_out[0], Down(h, entries * kFf));
  Same("split down", rows, latn_out[0],
       Down(latn, static_cast<std::size_t>(rows) * kLatent));
  for (std::int32_t* g : gpart)
    (void)hipFree(g);
  for (void* p : {static_cast<void*>(gids), static_cast<void*>(gw),
                  static_cast<void*>(glat), static_cast<void*>(gnorm),
                  static_cast<void*>(h), static_cast<void*>(yslot),
                  static_cast<void*>(latn)})
    (void)hipFree(p);
}

/// The LoRA path uses grouped decode kernels even for a prompt. Compare
/// every unweighted slot with a one-token launch, not just the two layouts
/// with each other: both used to leave slots after the 160th unwritten.
void Adapted(const Experts& up, const Experts& down, int rows) {
  using gufo::hip::DeviceLoraPlan;
  using namespace gufo::models::nemochonk;
  auto* ids = Upload(Routes(rows, 700 + rows));
  auto* lat = Upload(Inputs(rows * kLatent, 800 + rows));
  auto* ua = Upload(Inputs(kExperts * kLatent, 901));
  auto* ub = Upload(Inputs(kExperts * kFf, 902));
  auto* da = Upload(Inputs(kExperts * kFf, 903));
  auto* db = Upload(Inputs(kExperts * kLatent, 904));
  const DeviceLoraPlan::Update up_lora[] = {
      {{{.single = ua}, {.single = ub}, 0, kLatent, kFf, 1}, .001f}};
  const DeviceLoraPlan::Update down_lora[] = {
      {{{.single = da}, {.single = db}, 1, kFf, kLatent, 1}, -.001f}};
  const std::size_t entries = static_cast<std::size_t>(rows) * kUsed;
  auto* h = DevAlloc<float>(entries * kFf);
  auto* slots = DevAlloc<float>(entries * kLatent);
  // Independent reference: no grouped launch or shared chunk offsets.
  for (int t = 0; t < rows; ++t) {
    const auto* x = lat + t * kLatent;
    const auto* route = ids + t * kUsed;
    auto* y = slots + t * kUsed * kLatent;
    hipk::MoeUp(nullptr, up.resident, x, route, h, 1, false);
    ApplyExpertUpLora(up_lora, x, h, route, 1, kUsed, nullptr);
    ApplyRelu2(h, kFf, kFf, kUsed, nullptr);
    hipk::MoeDownSlots(nullptr, down.resident, h, route, y, 1);
    ApplyExpertDownLora(down_lora, h, y, kUsed, route, nullptr);
  }
  const auto reference = Down(slots, entries * kLatent);
  for (bool streamed : {false, true}) {
    // Unwritten slots must not inherit valid results from the reference.
    HIPC(hipMemset(h, 0xff, entries * kFf * sizeof(float)));
    HIPC(hipMemset(slots, 0xff, entries * kLatent * sizeof(float)));
    ProjectExpertSlots(nullptr, streamed ? up.streamed : up.resident,
                       streamed ? down.streamed : down.resident, lat, ids, h,
                       slots, rows, up_lora, down_lora);
    Same(streamed ? "stream LoRA" : "LoRA", rows, reference,
         Down(slots, entries * kLatent));
  }
  HIPC(hipFree(ids));
  for (auto* p : {lat, ua, ub, da, db, h, slots})
    HIPC(hipFree(p));
}

/// Prompt pass: MoeUpGemm (F16 latent) and MoeDownGemm at kF16. The
/// resident down experts are paired, the streamed ones not.
void Prefill(const Experts& up, const Experts& down, int rows) {
  const auto ids = Routes(rows, 400 + rows);
  const auto w = Weights(rows, 500 + rows);
  const auto lat = Inputs(static_cast<std::size_t>(rows) * kLatent, 600 + rows);
  std::vector<_Float16> lat16(lat.size());
  for (std::size_t i = 0; i < lat.size(); ++i)
    lat16[i] = static_cast<_Float16>(lat[i]);
  auto* gids = Upload(ids);
  auto* gw = Upload(w);
  auto* glat = Upload(lat16);
  const std::size_t entries = static_cast<std::size_t>(rows) * kUsed;
  auto* h = DevAlloc<float>(entries * kFf);
  auto* yslot = DevAlloc<float>(entries * kLatent);
  auto* out = DevAlloc<float>(static_cast<std::size_t>(rows) * kLatent);
  void* scratch = nullptr;
  HIPC(hipMalloc(&scratch, hipk::MoeGemmScratchBytes()));
  std::vector<float> res[2];
  for (int pass = 0; pass < 2; ++pass) {
    const auto& u = pass == 0 ? up.resident : up.streamed;
    const auto& d = pass == 0 ? down.resident : down.streamed;
    hipk::MoeUpGemm(nullptr, u, glat, gids, h, rows, scratch);
    hipk::MoeDownGemm(nullptr, d, h, gids, gw, yslot, out, rows, scratch);
    HIPC(hipDeviceSynchronize());
    res[pass] = Down(out, static_cast<std::size_t>(rows) * kLatent);
  }
  Same("MoeGemm", rows, res[0], res[1]);
  for (void* p : {static_cast<void*>(gids), static_cast<void*>(gw),
                  static_cast<void*>(glat), static_cast<void*>(h),
                  static_cast<void*>(yslot), static_cast<void*>(out), scratch})
    (void)hipFree(p);
}

int Queues(int queues) {
  // As in Engine::Load, the first two streams of the process.
  hipStream_t main = nullptr, side = nullptr;
  HIPC(hipStreamCreateWithFlags(&main, hipStreamNonBlocking));
  HIPC(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
  bool ok = !hipk::StreamsConcurrent(nullptr, side) &&
            !hipk::StreamsConcurrent(main, nullptr) &&
            !hipk::StreamsConcurrent(main, main);
  // A busy GPU can delay one of the two kernels past the check's window, so
  // separate queues need one success. A shared queue must never have one.
  int concurrent = 0;
  for (int i = 0; i < 5; ++i)
    concurrent += hipk::StreamsConcurrent(main, side) ? 1 : 0;
  ok = ok && (queues == 1 ? concurrent == 0 : concurrent > 0);
  HIPC(hipStreamDestroy(side));
  HIPC(hipStreamDestroy(main));
  std::printf("%s: %d queues, concurrent in %d of 5 checks\n",
              ok ? "PASS" : "FAIL", queues, concurrent);
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--queues")
    return Queues(std::atoi(argv[2]));
  const Experts up = Make(kFf, kLatent, false, 121, 21);
  const Experts down = Make(kLatent, kFf, true, 119, 22);
  for (int rows : {1, 2, 3, 4, 7, 16})
    Decode(up, down, rows);
  for (int rows : {17, 21, 32, 110})
    Adapted(up, down, rows);
  for (int rows : {1, 33, 333, 2048})
    Prefill(up, down, rows);
  for (const Experts* x : {&up, &down})
    for (void* p : x->owned)
      (void)hipFree(p);
  if (failures != 0) {
    std::printf("FAIL: %d comparisons differ\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}

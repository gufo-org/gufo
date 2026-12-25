// The routed down projection's expert-run kernel (expert rows decoded once
// per run of slots sharing an expert) must store the same bytes as the
// per-slot kernel for every slot: Q5_K and Q6_K experts, ragged slot counts,
// shared, disjoint and inactive routing, runs longer than one entry.
//
// routed_vec_ops_test --bench [reps [slots]]: times the routes over 256
// experts in four weight sets (beyond the MALL) for a sweep of
// distinct-expert counts.
// --bench-gate [reps [tokens [distinct]]]: the routed gate/up the same way.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kQ5K = 13;
constexpr int kQ6K = 14;
constexpr int kRows = 2048;  // hidden width
constexpr int kK = 512;      // expert FF

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

constexpr int kQ4K = 12;

std::size_t BlockBytes(int type) {
  return type == kQ6K ? 210 : type == kQ5K ? 176 : 144;
}

/// Random K-quant blocks with finite scales (the field layout of ggml's
/// block_q5_K and block_q6_K).
std::vector<std::uint8_t> MakeExperts(int type, std::size_t experts,
                                      std::uint32_t seed, int rows = kRows,
                                      int k = kK) {
  const std::size_t blocks = experts * rows * (k / 256);
  const std::size_t bytes = BlockBytes(type);
  std::vector<std::uint8_t> w(blocks * bytes);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.data() + b * bytes;
    for (std::size_t i = 0; i < bytes; ++i)
      blk[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    if (type == kQ6K) {
      const __half d = __float2half(Uniform(&seed, 0.0005F) + 0.001F);
      std::memcpy(blk + 208, &d, 2);
    } else {
      const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
      const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
      std::memcpy(blk, &d, 2);
      std::memcpy(blk + 2, &dmin, 2);
    }
  }
  return w;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + 4096), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

std::vector<float> Inputs(int slots, std::uint32_t seed) {
  std::vector<float> x(static_cast<std::size_t>(slots) * kK);
  for (auto& v : x)
    v = Uniform(&seed, 1.0F);
  // Repeat one input at several slots: its rows must not depend on where
  // it sits or which slots share its run.
  if (slots > 4)
    std::copy_n(x.begin(), kK,
                x.begin() + static_cast<std::ptrdiff_t>(kK) * (slots - 1));
  return x;
}

std::vector<float> Run(int type, const void* w, const std::vector<float>& x,
                       const std::vector<std::int32_t>& ids, int experts,
                       int route) {
  const int slots = static_cast<int>(ids.size());
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  const std::size_t n = static_cast<std::size_t>(slots) * kRows;
  float* d_out = Upload(std::vector<float>(n, 123.0F));
  if (qwen4exp_mmq_moe_down_vec_route(type, w, d_x, d_ids, d_out, kRows, kK,
                                      slots, experts, route, nullptr) != 0)
    throw std::runtime_error("routed down launch failed");
  std::vector<float> out(n);
  CheckHip(
      hipMemcpy(out.data(), d_out, n * sizeof(float), hipMemcpyDeviceToHost),
      "download");
  CheckHip(hipFree(d_x), "hipFree");
  CheckHip(hipFree(d_ids), "hipFree");
  CheckHip(hipFree(d_out), "hipFree");
  return out;
}

/// Eight-row waves exist for Q6_K only.
bool HasRoute(int type, int route) {
  return type == kQ6K || route < 0 || ((route >> 8) & 0xF) != 8;
}

const int kRoutes[] = {-1,
                       (4 << 8) | (2 << 4),
                       (4 << 8) | (8 << 4),
                       (8 << 8) | (2 << 4),
                       (4 << 8) | (2 << 4) | 2,
                       (1 << 12) | (4 << 8) | (2 << 4),
                       (1 << 12) | (4 << 8) | (8 << 4),
                       (1 << 12) | (8 << 8) | (2 << 4)};

int TestQ8Gated();
int Test() {
  constexpr int kExperts = 24;
  int failures = 0;
  int cases = 0;
  for (const int type : {kQ5K, kQ6K}) {
    const auto host_w = MakeExperts(type, kExperts, 0x1234U + type);
    std::uint8_t* w = Upload(host_w);
    for (const int slots :
         {2, 8, 9, 15, 16, 17, 24, 32, 33, 64, 65, 176, 512}) {
      for (int routing = 0; routing < 5; ++routing) {
        std::uint32_t seed = 977U * slots + 31U * routing + type;
        std::vector<std::int32_t> ids(slots);
        for (int s = 0; s < slots; ++s) {
          switch (routing) {
            case 0:  // one expert: runs longer than an entry
              ids[s] = 7;
              break;
            case 1:  // disjoint where the experts allow
              ids[s] = s % kExperts;
              break;
            case 2:  // a few shared experts
              ids[s] = static_cast<std::int32_t>(NextRandom(&seed) % 5) * 3;
              break;
            case 3:  // mixed sharing with inactive slots
              ids[s] =
                  NextRandom(&seed) % 7 == 0
                      ? -1
                      : static_cast<std::int32_t>(NextRandom(&seed) % kExperts);
              break;
            default:  // a hot expert plus singles
              ids[s] =
                  s % 3 == 0
                      ? 5
                      : static_cast<std::int32_t>(NextRandom(&seed) % kExperts);
              break;
          }
        }
        const auto x = Inputs(slots, seed);
        const auto want = Run(type, w, x, ids, kExperts, 0);
        for (const int route : kRoutes) {
          if (!HasRoute(type, route))
            continue;
          ++cases;
          const auto got = Run(type, w, x, ids, kExperts, route);
          if (std::memcmp(got.data(), want.data(),
                          want.size() * sizeof(float)) != 0) {
            std::size_t first = 0;
            while (std::memcmp(&got[first], &want[first], sizeof(float)) == 0)
              ++first;
            std::cerr << "MISMATCH type " << type << " slots " << slots
                      << " routing " << routing << " route " << route
                      << " first at slot " << first / kRows << " row "
                      << first % kRows << ": " << got[first]
                      << " != " << want[first] << "\n";
            ++failures;
          }
        }
        // Run-length positions: the slot's rows are the per-slot kernel's
        // whatever the batch, so an inactive slot reads zero too.
        if (routing == 3) {
          for (int s = 0; s < slots; ++s) {
            if (ids[s] >= 0)
              continue;
            for (int r = 0; r < kRows; ++r) {
              if (want[static_cast<std::size_t>(s) * kRows + r] != 0.0F) {
                std::cerr << "inactive slot not zero\n";
                ++failures;
                break;
              }
            }
          }
        }
      }
    }
    CheckHip(hipFree(w), "hipFree");
  }
  std::cout << (failures == 0 ? "routed down runs match the per-slot kernel: "
                              : "FAILED: ")
            << cases - failures << "/" << cases << " cases\n";
  return failures == 0 ? 0 : 1;
}

// Q8_0 gate/up rows of a 9-16-row grouped launch equal those of a launch
// of eight rows and one of the rest (MoeBatch pairs two decode chunks).
int TestQ8Gated() {
  constexpr int kQ80 = 8;
  constexpr int kExperts = 32;
  constexpr int kUsed = 8;
  constexpr int kHidden = 2048;
  constexpr int kFf = 512;
  const auto make = [](std::uint32_t seed) {
    std::vector<std::uint8_t> w(std::size_t{kExperts} * kFf * (kHidden / 32) *
                                34);
    for (std::size_t b = 0; b < w.size(); b += 34) {
      const __half d = __float2half(Uniform(&seed, 0.002F) + 0.004F);
      std::memcpy(&w[b], &d, 2);
      for (int i = 2; i < 34; ++i)
        w[b + i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    return w;
  };
  std::uint8_t* gate = Upload(make(0x51U));
  std::uint8_t* up = Upload(make(0x52U));
  // Down rows: kHidden rows of kFf, the same block count.
  std::uint8_t* down = Upload(make(0x53U));
  int failures = 0;
  for (int tokens = 9; tokens <= 16; ++tokens) {
    std::uint32_t seed = 4099U * tokens;
    std::vector<float> x(static_cast<std::size_t>(tokens) * kHidden);
    for (auto& v : x)
      v = Uniform(&seed, 1.0F);
    // Each row's experts distinct; rows share a few hot experts.
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * kUsed);
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < kUsed; ++j)
        ids[t * kUsed + j] =
            (j < 4 ? j * 2 : static_cast<int>(NextRandom(&seed) % 4) * 6 + j) %
            kExperts;
    float* d_x = Upload(x);
    std::int32_t* d_ids = Upload(ids);
    const std::size_t n = ids.size() * kFf;
    float* got = Upload(std::vector<float>(n, 1.0F));
    float* want = Upload(std::vector<float>(n, 2.0F));
    const std::size_t split = std::size_t{8} * kUsed;
    if (qwen4exp_mmq_moe_gated_vec(kQ80, gate, up, d_x, d_ids, got, kFf,
                                   kHidden, tokens, kExperts, kUsed,
                                   nullptr) != 0 ||
        qwen4exp_mmq_moe_gated_vec(kQ80, gate, up, d_x, d_ids, want, kFf,
                                   kHidden, 8, kExperts, kUsed, nullptr) != 0 ||
        qwen4exp_mmq_moe_gated_vec(kQ80, gate, up, d_x + 8 * kHidden,
                                   d_ids + split, want + split * kFf, kFf,
                                   kHidden, tokens - 8, kExperts, kUsed,
                                   nullptr) != 0)
      throw std::runtime_error("Q8_0 gated launch failed");
    std::vector<float> a(n);
    std::vector<float> b(n);
    CheckHip(hipMemcpy(a.data(), got, n * sizeof(float), hipMemcpyDeviceToHost),
             "download");
    CheckHip(
        hipMemcpy(b.data(), want, n * sizeof(float), hipMemcpyDeviceToHost),
        "download");
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
      std::cerr << "MISMATCH Q8_0 gated " << tokens << " rows\n";
      ++failures;
    }
    // The down projection of every slot at once, against 8 rows' slots and
    // the rest's.
    const int slots = tokens * kUsed;
    const std::size_t nd = static_cast<std::size_t>(slots) * kHidden;
    float* dgot = Upload(std::vector<float>(nd, 1.0F));
    float* dwant = Upload(std::vector<float>(nd, 2.0F));
    if (qwen4exp_mmq_moe_vec(kQ80, down, got, d_ids, dgot, kHidden, kFf, slots,
                             kExperts, 1, nullptr, nullptr, nullptr) != 0 ||
        qwen4exp_mmq_moe_vec(kQ80, down, got, d_ids, dwant, kHidden, kFf,
                             static_cast<int>(split), kExperts, 1, nullptr,
                             nullptr, nullptr) != 0 ||
        qwen4exp_mmq_moe_vec(kQ80, down, got + split * kFf, d_ids + split,
                             dwant + split * kHidden, kHidden, kFf,
                             slots - static_cast<int>(split), kExperts, 1,
                             nullptr, nullptr, nullptr) != 0)
      throw std::runtime_error("Q8_0 down launch failed");
    std::vector<float> da(nd);
    std::vector<float> db(nd);
    CheckHip(
        hipMemcpy(da.data(), dgot, nd * sizeof(float), hipMemcpyDeviceToHost),
        "download");
    CheckHip(
        hipMemcpy(db.data(), dwant, nd * sizeof(float), hipMemcpyDeviceToHost),
        "download");
    if (std::memcmp(da.data(), db.data(), nd * sizeof(float)) != 0) {
      std::cerr << "MISMATCH Q8_0 down " << tokens << " rows\n";
      ++failures;
    }
    CheckHip(hipFree(dgot), "hipFree");
    CheckHip(hipFree(dwant), "hipFree");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_ids),
                    static_cast<void*>(got), static_cast<void*>(want)})
      CheckHip(hipFree(p), "hipFree");
  }
  CheckHip(hipFree(gate), "hipFree");
  CheckHip(hipFree(up), "hipFree");
  CheckHip(hipFree(down), "hipFree");
  std::cout << (failures == 0 ? "Q8_0 gated and down 9-16 rows match 8 + rest\n"
                              : "FAILED: Q8_0 gated wide rows\n");
  return failures;
}

// Gate/up timing over 256 experts in four weight sets: `tokens` rows of
// eight distinct experts each, `distinct` experts in all.
int BenchGate(int reps, int only_tokens, int only_distinct) {
  constexpr int kExperts = 256;
  constexpr int kSets = 4;
  constexpr int kHidden = 2048;
  constexpr int kFf = 512;
  for (const int type : {kQ4K, kQ5K}) {
    std::vector<std::uint8_t*> gates;
    std::vector<std::uint8_t*> ups;
    for (int i = 0; i < kSets; ++i) {
      gates.push_back(
          Upload(MakeExperts(type, kExperts, 91U + i, kFf, kHidden)));
      ups.push_back(
          Upload(MakeExperts(type, kExperts, 191U + i, kFf, kHidden)));
    }
    for (const int tokens : {1, 2, 4, 8, 9, 16, 22, 32}) {
      if (only_tokens > 0 && tokens != only_tokens)
        continue;
      std::uint32_t seed = 99U + tokens;
      std::vector<float> x(static_cast<std::size_t>(tokens) * kHidden);
      for (auto& v : x)
        v = Uniform(&seed, 1.0F);
      float* d_x = Upload(x);
      float* d_out = Upload(
          std::vector<float>(static_cast<std::size_t>(tokens) * 8 * kFf));
      for (const int distinct : {tokens * 2, tokens * 4, tokens * 8}) {
        if (distinct > kExperts || distinct < 8 ||
            (only_distinct > 0 && distinct != only_distinct))
          continue;
        std::vector<std::int32_t*> routings;
        for (int r = 0; r < reps; ++r) {
          std::vector<std::int32_t> pool(kExperts);
          std::iota(pool.begin(), pool.end(), 0);
          for (int i = 0; i < distinct; ++i)
            std::swap(pool[i], pool[i + NextRandom(&seed) % (kExperts - i)]);
          std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * 8);
          int next = 0;
          for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < 8; ++j) {
              int e = 0;
              bool again = true;
              while (again) {
                e = next < distinct ? pool[next++]
                                    : pool[NextRandom(&seed) % distinct];
                again = false;
                for (int i = 0; i < j; ++i)
                  again |= ids[t * 8 + i] == e;
              }
              ids[t * 8 + j] = e;
            }
          }
          routings.push_back(Upload(ids));
        }
        hipEvent_t start;
        hipEvent_t stop;
        CheckHip(hipEventCreate(&start), "event");
        CheckHip(hipEventCreate(&stop), "event");
        for (int r = 0; r < 4; ++r)
          qwen4exp_mmq_moe_gated_vec(type, gates[r % kSets], ups[r % kSets],
                                     d_x, routings[r], d_out, kFf, kHidden,
                                     tokens, kExperts, 8, nullptr);
        CheckHip(hipEventRecord(start, nullptr), "record");
        for (int r = 0; r < reps; ++r)
          qwen4exp_mmq_moe_gated_vec(type, gates[r % kSets], ups[r % kSets],
                                     d_x, routings[r], d_out, kFf, kHidden,
                                     tokens, kExperts, 8, nullptr);
        CheckHip(hipEventRecord(stop, nullptr), "record");
        CheckHip(hipEventSynchronize(stop), "sync");
        float ms = 0.0F;
        CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
        const double us = ms * 1000.0 / reps;
        std::printf("gate/up %s tokens %2d distinct %3d: %.1f us (%.0f GB/s)\n",
                    type == kQ4K ? "Q4_K" : "Q5_K", tokens, distinct, us,
                    2.0 * distinct * kFf * (kHidden / 256) * BlockBytes(type) /
                        us / 1000.0);
        CheckHip(hipEventDestroy(start), "event");
        CheckHip(hipEventDestroy(stop), "event");
        for (auto* p : routings)
          CheckHip(hipFree(p), "hipFree");
      }
      CheckHip(hipFree(d_x), "hipFree");
      CheckHip(hipFree(d_out), "hipFree");
    }
    for (auto* p : gates)
      CheckHip(hipFree(p), "hipFree");
    for (auto* p : ups)
      CheckHip(hipFree(p), "hipFree");
  }
  return 0;
}

int Bench(int reps, int only_slots) {
  constexpr int kExperts = 256;
  constexpr int kSets = 4;
  for (const int type : {kQ6K, kQ5K}) {
    std::vector<std::uint8_t*> sets;
    for (int i = 0; i < kSets; ++i)
      sets.push_back(Upload(MakeExperts(type, kExperts, 77U + i)));
    for (const int slots : {16, 32, 64, 128, 176, 256}) {
      if (only_slots > 0 && slots != only_slots)
        continue;
      const auto x = Inputs(slots, 5U);
      float* d_x = Upload(x);
      float* d_out =
          Upload(std::vector<float>(static_cast<std::size_t>(slots) * kRows));
      for (const int distinct : {slots / 8, slots / 4, slots / 2, slots}) {
        if (distinct < 1 || distinct > kExperts)
          continue;
        // reps routings: `distinct` random experts, every slot one of them
        // (each used at least once).
        std::uint32_t seed = 4242U + slots + distinct;
        std::vector<std::int32_t*> routings;
        for (int r = 0; r < reps; ++r) {
          std::vector<std::int32_t> pool(kExperts);
          std::iota(pool.begin(), pool.end(), 0);
          for (int i = 0; i < distinct; ++i)
            std::swap(pool[i], pool[i + NextRandom(&seed) % (kExperts - i)]);
          std::vector<std::int32_t> ids(slots);
          for (int s = 0; s < slots; ++s)
            ids[s] =
                s < distinct ? pool[s] : pool[NextRandom(&seed) % distinct];
          for (int s = slots - 1; s > 0; --s)
            std::swap(ids[s], ids[NextRandom(&seed) % (s + 1)]);
          routings.push_back(Upload(ids));
        }
        std::printf("%s slots %3d distinct %3d:",
                    type == kQ6K ? "Q6_K" : "Q5_K", slots, distinct);
        for (const int route :
             {0, (4 << 8) | (2 << 4), (4 << 8) | (8 << 4), (8 << 8) | (2 << 4),
              (1 << 12) | (4 << 8) | (2 << 4), (1 << 12) | (4 << 8) | (8 << 4),
              (1 << 12) | (8 << 8) | (2 << 4)}) {
          if (!HasRoute(type, route))
            continue;
          hipEvent_t start;
          hipEvent_t stop;
          CheckHip(hipEventCreate(&start), "event");
          CheckHip(hipEventCreate(&stop), "event");
          for (int r = 0; r < 4; ++r)
            qwen4exp_mmq_moe_down_vec_route(type, sets[r % kSets], d_x,
                                            routings[r], d_out, kRows, kK,
                                            slots, kExperts, route, nullptr);
          CheckHip(hipEventRecord(start, nullptr), "record");
          for (int r = 0; r < reps; ++r)
            qwen4exp_mmq_moe_down_vec_route(type, sets[r % kSets], d_x,
                                            routings[r], d_out, kRows, kK,
                                            slots, kExperts, route, nullptr);
          CheckHip(hipEventRecord(stop, nullptr), "record");
          CheckHip(hipEventSynchronize(stop), "sync");
          float ms = 0.0F;
          CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
          const double us = ms * 1000.0 / reps;
          std::printf(
              " %x=%.1f(%.0fGB/s)", route, us,
              distinct * kRows * (kK / 256) * BlockBytes(type) / us / 1000.0);
          CheckHip(hipEventDestroy(start), "event");
          CheckHip(hipEventDestroy(stop), "event");
        }
        std::printf(" us\n");
        for (auto* p : routings)
          CheckHip(hipFree(p), "hipFree");
      }
      CheckHip(hipFree(d_x), "hipFree");
      CheckHip(hipFree(d_out), "hipFree");
    }
    for (auto* p : sets)
      CheckHip(hipFree(p), "hipFree");
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench-gate")
      return BenchGate(argc > 2 ? std::atoi(argv[2]) : 200,
                       argc > 3 ? std::atoi(argv[3]) : 0,
                       argc > 4 ? std::atoi(argv[4]) : 0);
    if (argc > 1 && std::string(argv[1]) == "--bench")
      return Bench(argc > 2 ? std::atoi(argv[2]) : 200,
                   argc > 3 ? std::atoi(argv[3]) : 0);
    const int failures = TestQ8Gated();
    return Test() != 0 || failures != 0 ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}

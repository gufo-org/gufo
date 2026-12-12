// Per-site time of the shipped low-rank (LoRA) update kernels on the site
// shapes the supported text models declare.
//
//   tools/bench/build.sh low_rank_bench && /tmp/low_rank_bench
//   /tmp/low_rank_bench --filter q27-down --ranks 1,64 --rows 1,2048
//   /tmp/low_rank_bench --decode --ranks 1,4,8,16,64 --rows 1,8
//   /tmp/low_rank_bench --ranks 16,64 --rows 2048 --threads 256
//   /tmp/low_rank_bench --indexed
//
// One TSV line per (shape, rank, rows, input type). hot = back-to-back
// updates; dense cells cycle eight factor sets, indexed cells reuse one
// expert stack and one route vector. cold = the time an update adds after a
// 64 MB read that evicts the 32 MB MALL: a loop of read + update minus the
// same loop of reads alone (only for updates under 2 ms, 0 otherwise). err
// is the relative L2 error of the update of the first 16 rows against an
// FP64 reference using the factors and inputs exactly as the kernel reads
// them; a cell above kMaxError (kTileMaxError for the tile) fails the run.
// --filter, --ranks and --rows select cells in all modes; a selection without
// cells is an error. Dense cells use the matrix regime, which takes the F16
// tile above rank 4 (--threads sets its block size), unless --decode selects
// small rows, timing both launches together above rank 4.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

// The production kernels, compiled into this probe. tools/bench/build.sh
// compiles one file and does not define the CMake HIP switch.
#define ENGINE_ENABLE_HIP 1
#include "src/runtime/lora/low_rank.hip"

namespace {
namespace lora = gufo::hip;

// FP32 accumulation measures 1e-7 typically and up to 6e-6 where a one-row,
// rank-1 update nearly cancels; a wrong factor or layout is far above this.
constexpr double kMaxError = 1e-4;
// The tile rounds the input and the rank vector to half: about 4e-4.
constexpr double kTileMaxError = 2e-3;
constexpr unsigned kSets = 8;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

__global__ void EmptyKernel() {}

// Reads `count` vectors so the next launch finds the MALL holding other data.
__global__ void FlushKernel(const uint4* data, std::size_t count, uint4* sink) {
  const std::size_t n = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t t =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint4 s = make_uint4(0, 0, 0, 0);
  for (std::size_t i = t; i < count; i += n) {
    const uint4 v = data[i];
    s.x ^= v.x;
    s.y += v.y;
  }
  if (s.x == 0x12345678U)
    sink[t] = s;
}

template<typename T>
T* Upload(const std::vector<T>& v) {
  void* p = nullptr;
  Check(hipMalloc(&p, std::max<std::size_t>(v.size(), 1) * sizeof(T)),
        "hipMalloc");
  Check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  return static_cast<T*>(p);
}

// Keep the FP64 reference on the values the kernel reads.
struct Factor {
  __half* half{};
  float* single{};
  void* data() const { return half ? static_cast<void*>(half) : single; }
};
lora::LowRankFactor View(Factor factor) {
  return {factor.half, factor.single};
}
Factor UploadFactor(std::vector<float>& values, bool half_factors) {
  if (!half_factors)
    return {.single = Upload(values)};
  std::vector<__half> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    half[i] = __float2half(values[i]);
    values[i] = __half2float(half[i]);
  }
  return {.half = Upload(half)};
}

double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Timer {
  hipStream_t stream;
  double budget;
  bool cold;
  uint4 *flush{}, *sink{};
  std::size_t count = (64U << 20) / sizeof(uint4);

  // Seconds per update, back to back; `launch` receives the iteration.
  double Hot(const std::function<void(unsigned)>& launch) const {
    for (unsigned i = 0; i < 3; ++i)
      launch(i);
    Check(hipStreamSynchronize(stream), "warm-up");
    for (unsigned n = 4;;) {
      const double t0 = Now();
      for (unsigned i = 0; i < n; ++i)
        launch(i);
      Check(hipStreamSynchronize(stream), "hot loop");
      const double dt = Now() - t0;
      if (dt >= budget || n >= (1U << 20))
        return dt / n;
      n = static_cast<unsigned>(std::min<double>(
          1U << 20, std::max<double>(2.0 * n, 1.2 * n * budget / dt)));
    }
  }

  // Seconds an update adds after a MALL eviction: interleaved loops of
  // flush + update and flush alone, difference of the means.
  double Cold(const std::function<void(unsigned)>& launch) const {
    const auto loop = [&](bool with, unsigned n) {
      const double t0 = Now();
      for (unsigned i = 0; i < n; ++i) {
        FlushKernel<<<320, 256, 0, stream>>>(flush, count, sink);
        if (with)
          launch(i);
      }
      Check(hipStreamSynchronize(stream), "cold loop");
      return (Now() - t0) / n;
    };
    loop(true, 2);
    double with = 0, without = 0;
    unsigned rounds = 0;
    const double t0 = Now();
    while (rounds < 4 || (Now() - t0 < 4 * budget && rounds < 4096)) {
      without += loop(false, 16);
      with += loop(true, 16);
      ++rounds;
    }
    return (with - without) / rounds;
  }

  // Hot and, for updates under 2 ms (the flush costs about 0.5 ms), cold.
  std::pair<double, double> Both(
      const std::function<void(unsigned)>& launch) const {
    const double hot = Hot(launch);
    return {hot, cold && hot < 2e-3 ? Cold(launch) : 0.0};
  }
};

struct Shape {
  const char* name;
  unsigned in, out;
};
// The dense sites the supported text models declare; ink-exp is the routed
// expert width of Inkling timed as a dense site.
constexpr Shape kShapes[] = {
    {"fn-mixer", 6144, 2560},  {"fn-shexp", 640, 2560},
    {"q27-mixer", 6144, 5120}, {"q27-down", 17408, 5120},
    {"ink-attn", 3072, 2304},  {"ink-exp", 1152, 2304},
    {"q4-mixer", 4096, 2048},  {"q4-shexp", 512, 2048},
    {"q27-q", 5120, 12288},    {"q27-kv", 5120, 1024},
    {"q27-qkv", 5120, 10240},  {"q27-gate", 5120, 6144},
    {"q27-ab", 5120, 48},
};

// FP64 update y = m * B (A x) for `rows` rows of `x`, with the factor values
// the kernel reads.
std::vector<double> Reference(const std::vector<float>& x,
                              const std::vector<float>& a,
                              const std::vector<float>& b, double m,
                              unsigned rows, unsigned in, unsigned out,
                              unsigned rank) {
  std::vector<double> y(static_cast<std::size_t>(rows) * out);
  std::vector<double> t(rank);
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned k = 0; k < rank; ++k) {
      t[k] = 0;
      for (unsigned i = 0; i < in; ++i)
        t[k] += static_cast<double>(a[static_cast<std::size_t>(k) * in + i]) *
                x[static_cast<std::size_t>(r) * in + i];
    }
    for (unsigned o = 0; o < out; ++o) {
      double acc = 0;
      for (unsigned k = 0; k < rank; ++k)
        acc += static_cast<double>(b[static_cast<std::size_t>(o) * rank + k]) *
               t[k];
      y[static_cast<std::size_t>(r) * out + o] = m * acc;
    }
  }
  return y;
}

double RelativeL2(const std::vector<float>& got,
                  const std::vector<double>& want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = got[i] - want[i];
    num += d * d;
    den += want[i] * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

struct Dense {
  Shape shape;
  unsigned rank, rows;
  bool half;
  lora::LowRankRegime regime;
  unsigned threads;
  std::span<float> scratch{};
  float* x32{};
  __half* x16{};
  float* y{};
  Factor a[kSets]{}, b[kSets]{};
  std::vector<float> hx, ha, hb;  // host x and site 0, as the kernel reads

  void Fill(std::mt19937& rng, bool half_factors) {
    const auto [name, in, out] = shape;
    std::normal_distribution<float> n(0.0F, 1.0F);
    hx.resize(static_cast<std::size_t>(rows) * in);
    std::vector<__half> x16_host(hx.size());
    for (std::size_t i = 0; i < hx.size(); ++i) {
      hx[i] = n(rng);
      x16_host[i] = __float2half(hx[i]);
      if (half)
        hx[i] = __half2float(x16_host[i]);
    }
    if (regime == lora::LowRankRegime::SmallRows &&
        rank > lora::kLowRankChunk) {
      const auto count = static_cast<std::size_t>(rows) * rank;
      scratch = {Upload(std::vector<float>(count)), count};
    }
    x32 = Upload(hx);
    x16 = Upload(x16_host);
    y = Upload(std::vector<float>(static_cast<std::size_t>(rows) * out));
    for (unsigned s = 0; s < kSets; ++s) {
      std::vector<float> fa(static_cast<std::size_t>(rank) * in);
      std::vector<float> fb(static_cast<std::size_t>(out) * rank);
      const float as = 1.0F / std::sqrt(static_cast<float>(in));
      const float bs = 0.02F / std::sqrt(static_cast<float>(rank));
      for (auto& v : fa)
        v = n(rng) * as;
      for (auto& v : fb)
        v = n(rng) * bs;
      a[s] = UploadFactor(fa, half_factors);
      b[s] = UploadFactor(fb, half_factors);
      if (s == 0) {
        ha = std::move(fa);
        hb = std::move(fb);
      }
    }
  }
  void Launch(unsigned set, hipStream_t stream) const {
    const auto [name, in, out] = shape;
    if (half)
      lora::LaunchLowRankAddFp16(x16, View(a[set]), View(b[set]), 0.5F, y, rows,
                                 in, out, rank, regime, scratch, stream,
                                 threads);
    else
      lora::LaunchLowRankAdd(x32, View(a[set]), View(b[set]), 0.5F, y, rows, in,
                             out, rank, regime, scratch, stream, threads);
  }
  double Error(hipStream_t stream) const {
    const auto [name, in, out] = shape;
    std::vector<float> got(static_cast<std::size_t>(rows) * out);
    Check(hipMemsetAsync(y, 0, got.size() * sizeof(float), stream), "memset");
    Launch(0, stream);
    Check(hipStreamSynchronize(stream), "check launch");
    Check(hipMemcpy(got.data(), y, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "download");
    // At most 16 checked rows keep the FP64 reference fast at 2,048 rows.
    const unsigned checked = std::min(rows, 16U);
    got.resize(static_cast<std::size_t>(checked) * out);
    return RelativeL2(got, Reference(hx, ha, hb, 0.5, checked, in, out, rank));
  }
  void Free() {
    if (!scratch.empty())
      (void)hipFree(scratch.data());
    for (void* p : {static_cast<void*>(x32), static_cast<void*>(x16),
                    static_cast<void*>(y)})
      (void)hipFree(p);
    for (unsigned s = 0; s < kSets; ++s) {
      (void)hipFree(a[s].data());
      (void)hipFree(b[s].data());
    }
  }
};

// The per-expert add, one row per (token, slot) with a random expert each,
// checked like the dense cells on its first 16 rows.
bool Indexed(const Timer& timer, std::mt19937& rng, const std::string& filter,
             const std::vector<unsigned>& ranks,
             const std::vector<unsigned>& rows_list, unsigned* cells,
             bool half_factors) {
  struct Stack {
    const char* name;
    unsigned in, out, experts;
  };
  bool failed = false;
  std::printf("shape\tin\tout\texperts\trank\trows\thot_us\tcold_us\terr\n");
  for (const Stack st :
       {Stack{"ink-exp", 1152, 2304, 128}, Stack{"q4-exp", 512, 2048, 256}})
    for (const unsigned rank : ranks)
      for (const unsigned rows : rows_list) {
        const std::string id = std::string(st.name) + " r" +
                               std::to_string(rank) + " n" +
                               std::to_string(rows);
        if (!filter.empty() && id.find(filter) == std::string::npos)
          continue;
        ++*cells;
        const std::size_t stride = static_cast<std::size_t>(rank) * st.in;
        const std::size_t b_stride = static_cast<std::size_t>(st.out) * rank;
        std::normal_distribution<float> n(0.0F, 0.05F);
        std::vector<float> a(st.experts * stride), b(st.experts * b_stride);
        std::vector<float> x(static_cast<std::size_t>(rows) * st.in);
        std::vector<int> ids(rows);
        for (auto* v : {&a, &b, &x})
          for (float& e : *v)
            e = n(rng);
        for (int& id : ids)
          id = static_cast<int>(rng() % st.experts);
        const Factor da = UploadFactor(a, half_factors),
                     db = UploadFactor(b, half_factors);
        float* dx = Upload(x);
        int* di = Upload(ids);
        // As in Qwen4, keep x and y in pair order. Group once, outside
        // the timed region, and pad each expert's slot list to 16 rows.
        std::vector<int> offsets{0}, slots;
        for (unsigned e = 0; e < st.experts; ++e) {
          for (unsigned i = 0; i < rows; ++i)
            if (ids[i] == static_cast<int>(e))
              slots.push_back(static_cast<int>(i));
          slots.resize((slots.size() + 15) / 16 * 16, -1);
          offsets.push_back(static_cast<int>(slots.size()));
        }
        int *bounds = Upload(offsets), *pairs = Upload(slots);
        const std::size_t out_size = static_cast<std::size_t>(rows) * st.out;
        float* dy = Upload(std::vector<float>(out_size));
        const auto launch = [&](unsigned) {
          lora::LaunchIndexedLowRankAdd(dx, View(da), View(db), 0.5F, dy, rows,
                                        st.in, st.out, rank,
                                        {di,
                                         nullptr,
                                         nullptr,
                                         lora::LowRankRegime::Matrix,
                                         {bounds, st.experts, pairs}},
                                        timer.stream);
        };
        launch(0);
        std::vector<float> got(out_size);
        Check(hipStreamSynchronize(timer.stream), "check launch");
        Check(hipMemcpy(got.data(), dy, out_size * sizeof(float),
                        hipMemcpyDeviceToHost),
              "download");
        const unsigned checked = std::min(rows, 16U);
        std::vector<double> want;
        for (unsigned r = 0; r < checked; ++r) {
          const auto e = static_cast<std::size_t>(ids[r]);
          const std::vector<float> row(x.begin() + r * st.in,
                                       x.begin() + (r + 1) * st.in);
          const auto one =
              Reference(row,
                        std::vector<float>(a.begin() + e * stride,
                                           a.begin() + (e + 1) * stride),
                        std::vector<float>(b.begin() + e * b_stride,
                                           b.begin() + (e + 1) * b_stride),
                        0.5, 1, st.in, st.out, rank);
          want.insert(want.end(), one.begin(), one.end());
        }
        got.resize(want.size());
        const double err = RelativeL2(got, want);
        const bool passed =
            err <= (half_factors && rank > 4 ? kTileMaxError : kMaxError);
        const auto [hot, cold] = timer.Both(launch);
        std::printf("%s\t%u\t%u\t%u\t%u\t%u\t%.2f\t%.2f\t%.2e%s\n", st.name,
                    st.in, st.out, st.experts, rank, rows, hot * 1e6,
                    cold * 1e6, err, passed ? "" : "\tFAIL");
        std::fflush(stdout);
        failed |= !passed;
        for (void* p : {da.data(), db.data(), static_cast<void*>(dx),
                        static_cast<void*>(di), static_cast<void*>(bounds),
                        static_cast<void*>(pairs), static_cast<void*>(dy)})
          (void)hipFree(p);
      }
  return failed;
}

// Comma-separated positive integers; false on anything else.
bool List(const std::string& text, std::vector<unsigned>* values) {
  values->clear();
  std::size_t at = 0;
  do {
    const std::size_t end = std::min(text.find(',', at), text.size());
    const std::string item = text.substr(at, end - at);
    if (item.empty() || item.size() > 9 ||
        item.find_first_not_of("0123456789") != std::string::npos ||
        std::stoul(item) == 0)
      return false;
    values->push_back(static_cast<unsigned>(std::stoul(item)));
    at = end + 1;
  } while (at <= text.size());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  bool indexed = false, half_factors = true;
  auto regime = lora::LowRankRegime::Matrix;
  unsigned threads = 0;
  Timer timer{nullptr, 0.15, true};
  std::vector<unsigned> ranks{1, 3, 16, 64}, rows_list;
  bool ok = true;
  for (int i = 1; i < argc && ok; ++i) {
    const std::string arg = argv[i];
    if (arg == "--filter" && i + 1 < argc)
      filter = argv[++i];
    else if (arg == "--ms" && i + 1 < argc) {
      std::vector<unsigned> ms;
      ok = List(argv[++i], &ms) && ms.size() == 1;
      timer.budget = ok ? ms[0] / 1000.0 : 0;
    } else if (arg == "--ranks" && i + 1 < argc)
      ok = List(argv[++i], &ranks);
    else if (arg == "--factors" && i + 1 < argc) {
      const std::string type = argv[++i];
      half_factors = type == "f16";
      ok = half_factors || type == "f32";
    } else if (arg == "--rows" && i + 1 < argc)
      ok = List(argv[++i], &rows_list);
    else if (arg == "--no-cold")
      timer.cold = false;
    else if (arg == "--threads" && i + 1 < argc) {
      std::vector<unsigned> t;
      ok = List(argv[++i], &t) && t.size() == 1 &&
           (t[0] == 256 || t[0] == 512 || t[0] == 1024);
      threads = ok ? t[0] : 0;
    } else if (arg == "--decode")
      regime = lora::LowRankRegime::SmallRows;
    else if (arg == "--indexed")
      indexed = true;
    else
      ok = false;
  }
  if (!ok || (indexed && regime == lora::LowRankRegime::SmallRows)) {
    std::fprintf(
        stderr,
        "usage: %s [--factors f16|f32] [--filter TEXT] [--ranks 1,3,16,64] "
        "[--rows 1,8,128,2048] [--ms N] [--no-cold] [--threads 256|512|1024] "
        "[--indexed | --decode]\n"
        "(--indexed rows default to 8,64,1024,16384)\n",
        argv[0]);
    return 2;
  }
  if (rows_list.empty() && regime == lora::LowRankRegime::SmallRows)
    rows_list = {1, 8};
  if (rows_list.empty())
    rows_list = indexed ? std::vector<unsigned>{8, 64, 1024, 16384}
                        : std::vector<unsigned>{1, 8, 128, 2048};
  for (const unsigned rank : ranks)
    if (rank == 0 || rank > lora::kLowRankMaxRank) {
      std::fprintf(stderr, "rank %u outside 1..%u\n", rank,
                   lora::kLowRankMaxRank);
      return 2;
    }
  Check(hipStreamCreate(&timer.stream), "hipStreamCreate");
  Check(hipMalloc(&timer.flush, timer.count * sizeof(uint4)), "hipMalloc");
  Check(hipMalloc(&timer.sink, 320 * 256 * sizeof(uint4)), "hipMalloc");
  Check(hipMemset(timer.flush, 1, timer.count * sizeof(uint4)), "hipMemset");
  std::mt19937 rng(24);
  const double empty =
      timer.Hot([&](unsigned) { EmptyKernel<<<1, 32, 0, timer.stream>>>(); });
  std::printf("# empty kernel, back to back: %.2f us per launch\n",
              empty * 1e6);
  std::printf("# factors: %s\n", half_factors ? "f16" : "f32");
  unsigned cells = 0;
  bool failed = false;
  if (indexed)
    failed =
        Indexed(timer, rng, filter, ranks, rows_list, &cells, half_factors);
  else
    std::printf(
        "shape\tin\tout\trank\trows\tinput\thot_us\tcold_us\thot_GBps\terr\n");
  for (const auto& shape :
       indexed ? std::span<const Shape>{} : std::span<const Shape>(kShapes))
    for (const unsigned rank : ranks)
      for (const unsigned rows : rows_list)
        for (const bool half : {false, true}) {
          const std::string id =
              std::string(shape.name) + " r" + std::to_string(rank) + " n" +
              std::to_string(rows) + (half ? " f16" : " f32");
          if (!filter.empty() && id.find(filter) == std::string::npos)
            continue;
          ++cells;
          Dense c{shape, rank, rows, half, regime, threads};
          c.Fill(rng, half_factors);
          const double err = c.Error(timer.stream);
          const bool tile = half_factors &&
                            regime == lora::LowRankRegime::Matrix &&
                            rank > lora::kLowRankChunk && shape.in % 16 == 0 &&
                            (half || shape.in <= lora::kTileNarrow ||
                             rank >= lora::kTileWideFp32Rank);
          const bool passed = err <= (tile ? kTileMaxError : kMaxError);
          const auto [hot, cold] = timer.Both(
              [&](unsigned i) { c.Launch(i % kSets, timer.stream); });
          // Useful bytes per site, excluding intermediate scratch traffic.
          const double bytes =
              static_cast<double>(rows) * shape.in * (half ? 2 : 4) +
              static_cast<double>(rank) * (shape.in + shape.out) *
                  (half_factors ? sizeof(__half) : sizeof(float)) +
              2.0 * rows * shape.out * sizeof(float);
          std::printf("%s\t%u\t%u\t%u\t%u\t%s\t%.2f\t%.2f\t%.1f\t%.2e%s\n",
                      shape.name, shape.in, shape.out, rank, rows,
                      half ? "f16" : "f32", hot * 1e6, cold * 1e6,
                      bytes / hot / 1e9, err, passed ? "" : "\tFAIL");
          std::fflush(stdout);
          failed |= !passed;
          c.Free();
        }
  if (cells == 0) {
    std::fprintf(stderr, "no cell matches the selection\n");
    return 2;
  }
  return failed ? 1 : 0;
}

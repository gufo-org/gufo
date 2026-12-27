// The planar Q6_K output head (qwen4exp_mmq_q6_Kp_*): the conversion keeps
// every code and scale, every width gives the Q6_K head's logits bit for bit,
// and its screen (screen_case.hpp) returns the rows a selection needs with
// their exact logits, returns its scratch words to zero and repeats exactly.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/hip/arch.hpp"
#include "tests/families/qwen/qwen4exp/screen_case.hpp"

namespace {

constexpr int kCols = 2048;
constexpr int kBlockBytes = 210;
constexpr int kRowBytes = kCols / 256 * kBlockBytes;
constexpr float kInf = std::numeric_limits<float>::infinity();

void Check(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}
void CheckHip(hipError_t error, const char* operation) {
  Check(error == hipSuccess,
        std::string(operation) + ": " + hipGetErrorString(error));
}

struct DeviceDelete {
  void operator()(void* pointer) const { (void)hipFree(pointer); }
};
template<typename T>
using Device = std::unique_ptr<T, DeviceDelete>;

template<typename T>
Device<T> Allocate(std::size_t count) {
  T* pointer = nullptr;
  CheckHip(hipMalloc(&pointer, count * sizeof(T)), "allocate");
  return Device<T>(pointer);
}
template<typename T>
Device<T> Upload(const std::vector<T>& host) {
  auto device = Allocate<T>(host.size());
  CheckHip(hipMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}
template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

struct Random {
  std::uint32_t state;
  std::uint32_t Next() {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  }
  float Uniform() { return static_cast<float>(Next() % 20001) / 10000.0F - 1; }
};

/// ggml's Q6_K decoding of value `i` of a row: code (0-63) and scale.
int Code(const std::uint8_t* row, int i) {
  const auto* b = row + i / 256 * kBlockBytes;
  const int v = i % 256, h = v / 128, l = v % 128 % 32, q = v % 128 / 32;
  return ((b[64 * h + 32 * (q % 2) + l] >> (4 * (q / 2))) & 15) |
         (((b[128 + 32 * h + l] >> (2 * q)) & 3) << 4);
}
float Value(const std::uint8_t* row, int i) {
  const auto* b = row + i / 256 * kBlockBytes;
  _Float16 d;
  std::memcpy(&d, b + 208, 2);
  return static_cast<float>(d) *
         static_cast<float>(static_cast<std::int8_t>(b[192 + i % 256 / 16])) *
         static_cast<float>(Code(row, i) - 32);
}

struct Head {
  int rows;
  std::vector<std::uint8_t> host;
  Device<std::uint8_t> q6, planar, sketch;
  const std::uint8_t* Row(int r) const {
    return host.data() + std::size_t{kRowBytes} * r;
  }
};

/// Random codes and scales of both signs; rows 11 and 12 repeat row 10.
Head MakeHead(int rows, std::uint32_t seed) {
  Head h{rows, {}, nullptr, nullptr, nullptr};
  h.host.resize(std::size_t{kRowBytes} * rows);
  Random r{seed};
  for (std::size_t b = 0; b < h.host.size(); b += kBlockBytes) {
    for (int i = 0; i < 208; ++i)
      h.host[b + i] = static_cast<std::uint8_t>(r.Next());
    const auto d =
        static_cast<_Float16>((r.Next() % 9 == 0 ? -1 : 1) * 2.0e-5F *
                              static_cast<float>(1 + r.Next() % 60));
    std::memcpy(&h.host[b + 208], &d, 2);
  }
  for (int dup = 11; dup <= 12; ++dup)
    std::memcpy(&h.host[std::size_t{kRowBytes} * dup], h.Row(10), kRowBytes);
  h.q6 = Upload(h.host);
  h.planar = Upload(h.host);
  Check(
      qwen4exp_mmq_q6_Kp_convertible(h.planar.get(), rows, kCols) == 1 &&
          qwen4exp_mmq_q6_Kp_convert(h.planar.get(), rows, kCols, nullptr) == 0,
      "planar conversion");
  h.sketch =
      Allocate<std::uint8_t>(qwen4exp_mmq_head_sketch_bytes(rows, kCols));
  Check(qwen4exp_mmq_q6_Kp_head_sketch(h.planar.get(), rows, kCols,
                                       h.sketch.get(), nullptr) == 0,
        "head sketch");
  return h;
}

/// Decodes the planar layout independently: groups of eight rows hold the
/// rows' upper bits, then their scales, then their lower bits.
void CheckLayout(const Head& h) {
  const auto p = Download(h.planar.get(), h.host.size());
  for (int r = 0; r < h.rows; ++r) {
    const auto* group = p.data() + std::size_t{8 * kRowBytes} * (r / 8);
    const auto* hi = group + 1024 * (r % 8);
    const auto* scales = group + 8192 + 144 * (r % 8);
    const auto* lo = group + 9344 + 512 * (r % 8);
    for (int i = 0; i < kCols; ++i) {
      const int c = i / 64, j = i % 64;
      const int up = (hi[32 * c + j % 32] >> (4 * (j / 32))) & 15;
      const int low = (lo[16 * c + j % 16] >> (2 * (j / 16))) & 3;
      Check(((up << 2) | low) == Code(h.Row(r), i),
            "planar code differs at row " + std::to_string(r));
    }
    for (int b = 0; b < 8; ++b)
      Check(std::memcmp(scales + 16 * b, h.Row(r) + 210 * b + 192, 16) == 0 &&
                std::memcmp(scales + 128 + 2 * b, h.Row(r) + 210 * b + 208,
                            2) == 0,
            "planar scale differs at row " + std::to_string(r));
  }
}

enum class Inputs { kPeaked, kFlat, kTies, kNan };

Device<std::uint8_t> MakeInputs(const Head& h, int n, Inputs kind,
                                std::uint32_t seed) {
  Random r{seed};
  std::vector<float> x(std::size_t{kCols} * n);
  for (int t = 0; t < n; ++t) {
    const int target = kind == Inputs::kTies
                           ? 10
                           : 17 + static_cast<int>(r.Next()) % (h.rows - 17);
    for (int i = 0; i < kCols; ++i)
      x[std::size_t{kCols} * t + i] =
          kind == Inputs::kFlat
              ? 1.0e-3F * r.Uniform()
              : 0.5F * r.Uniform() + 3.0F * Value(h.Row(target), i);
  }
  if (kind == Inputs::kNan)
    x[5] = std::numeric_limits<float>::quiet_NaN();
  const auto dx = Upload(x);
  auto q = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, kCols));
  Check(qwen4exp_mmq_quantize_q8_1(dx.get(), q.get(), n, kCols, nullptr) == 0,
        "quantize");
  return q;
}

bool SameBits(float a, float b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

void CheckWidths(const Head& h) {
  for (int n = 1; n <= qwen4exp_mmq_q6_K_head_rows(); ++n) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 40U + n);
    const std::size_t count = std::size_t{1} * n * h.rows;
    const auto a = Allocate<float>(count);
    const auto b = Allocate<float>(count);
    Check(qwen4exp_mmq_q6_K_head_wmma_preq(h.q6.get(), x.get(), a.get(), h.rows,
                                           n, kCols, nullptr) == 0 &&
              qwen4exp_mmq_q6_Kp_head_preq(h.planar.get(), x.get(), b.get(),
                                           h.rows, n, kCols, nullptr) == 0,
          "head launches");
    Check(std::memcmp(Download(a.get(), count).data(),
                      Download(b.get(), count).data(), count * 4) == 0,
          "planar logits differ at width " + std::to_string(n));
  }
}

/// `masked`: also give each input a quiet mask (its five largest logits and
/// a spread of rows) and, from the second one on, an allowed mask.
std::size_t CheckScreen(const Head& h, int n, Inputs kind, std::uint32_t seed,
                        int top, bool masked, void* scratch) {
  const std::string where = " n=" + std::to_string(n) +
                            " case=" + std::to_string(static_cast<int>(kind)) +
                            " top=" + std::to_string(top) +
                            (masked ? " masked" : "");
  const auto x = MakeInputs(h, n, kind, seed);
  const std::size_t count = std::size_t{1} * n * h.rows;
  const auto out = Allocate<float>(count);
  Check(qwen4exp_mmq_q6_K_head_wmma_preq(h.q6.get(), x.get(), out.get(), h.rows,
                                         n, kCols, nullptr) == 0,
        "full head");
  const auto want = Download(out.get(), count);
  const ScreenCase c(want, h.rows, n, top, masked);
  std::size_t kept = 0;
  // The launch reads its selections when it runs, and keeps the same rows
  // whether it scans the head or its sketch.
  for (int pass = 0; pass < 4; ++pass) {
    c.Clear();
    Check(qwen4exp_mmq_q6_Kp_screen_head_preq(
              h.planar.get(), pass < 2 ? nullptr : h.sketch.get(), x.get(),
              out.get(), scratch, h.rows, n, kCols, c.selections(), c.masks(),
              c.kept(), nullptr) == 0,
          "screened head");
    CheckHip(hipDeviceSynchronize(), "screened head");
    kept = c.Verify(want, where);
  }
  c.VerifyRows(qwen4exp_mmq_q6_Kp_head_rows_preq, h.planar.get(), x.get(),
               kCols, want, where);
  // The shards' best rows (the first words) return to zero.
  for (const auto word :
       Download(static_cast<const std::uint64_t*>(scratch), 8 * 256))
    Check(word == 0, "scratch not cleared" + where);
  return kept;
}

void Bench(int rows) {
  const auto h = MakeHead(rows, 99);
  const auto out = Allocate<float>(std::size_t{32} * rows);
  const auto scratch =
      Allocate<std::uint8_t>(qwen4exp_mmq_q8_0p_screen_scratch_bytes());
  CheckHip(
      hipMemset(scratch.get(), 0, qwen4exp_mmq_q8_0p_screen_scratch_bytes()),
      "scratch");
  std::map<int, Device<qwen4exp_mmq_screen_selection>> selections;
  for (const int top : {1, 20, 64})
    selections[top] = Upload(std::vector<qwen4exp_mmq_screen_selection>(
        8, {static_cast<std::uint32_t>(top), -1, -1}));
  const auto masks = Allocate<unsigned>(1);
  const auto kept =
      Allocate<qwen4exp_mmq_screen_entry>(8 * QWEN4EXP_MMQ_SCREEN_KEPT);
  const auto time = [&](const std::function<int()>& run) {
    for (int i = 0; i < 40; ++i) {
      Check(run() == 0, "bench launch");
      if (i == 9)
        CheckHip(hipDeviceSynchronize(), "warm");
    }
    CheckHip(hipDeviceSynchronize(), "warm");
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 30; ++i)
      (void)run();
    CheckHip(hipDeviceSynchronize(), "bench");
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start)
               .count() /
           30;
  };
  for (const int n : {1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 24, 32}) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 3);
    std::cout << "N=" << n << " q6_us=" << time([&] {
      return qwen4exp_mmq_q6_K_head_wmma_preq(h.q6.get(), x.get(), out.get(),
                                              rows, n, kCols, nullptr);
    })
              << " planar_us=" << time([&] {
                   return qwen4exp_mmq_q6_Kp_head_preq(h.planar.get(), x.get(),
                                                       out.get(), rows, n,
                                                       kCols, nullptr);
                 });
    if (n <= 8)
      for (const auto [top, sketched] : {std::pair{1, false},
                                         {20, false},
                                         {64, false},
                                         {1, true},
                                         {20, true},
                                         {64, true}})
        std::cout << (sketched ? " sketch" : " screen") << top
                  << "_us=" << time([&] {
                       return qwen4exp_mmq_q6_Kp_screen_head_preq(
                           h.planar.get(), sketched ? h.sketch.get() : nullptr,
                           x.get(), out.get(), scratch.get(), rows, n, kCols,
                           selections[top].get(), masks.get(), kept.get(),
                           nullptr);
                     });
    std::cout << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
      Bench(248320);
      return 0;
    }
    constexpr int kRows = 4104;
    hipDeviceProp_t gpu{};
    CheckHip(hipGetDeviceProperties(&gpu, 0), "device properties");
    if (!gufo::hip::IsStrixHalo(gpu.gcnArchName)) {
      // The planar layout is gfx1151 only: other GPUs must refuse it, for a
      // load and for its memory plan.
      const auto w =
          Allocate<std::uint8_t>(std::size_t{kRowBytes} * std::size_t{kRows});
      Check(qwen4exp_mmq_q6_Kp_supported(kRows, kCols) == 0 &&
                qwen4exp_mmq_q6_Kp_convertible(w.get(), kRows, kCols) == 0,
            "accepted a planar head on an unsupported GPU");
      std::cout << "skipped: no planar Q6_K head on " << gpu.gcnArchName
                << '\n';
      return 77;
    }
    Check(qwen4exp_mmq_q6_Kp_supported(kRows, kCols) == 1,
          "refused a supported head shape");
    const auto h = MakeHead(kRows, 0x5EED);
    if (qwen4exp_mmq_q6_Kp_convertible(h.q6.get(), 4101, kCols) != 0 ||
        qwen4exp_mmq_q6_Kp_convertible(h.q6.get(), 4104, 2560) != 0)
      throw std::runtime_error("accepted an unsupported head shape");
    CheckLayout(h);
    CheckWidths(h);
    const std::size_t bytes = qwen4exp_mmq_q8_0p_screen_scratch_bytes();
    const auto scratch = Allocate<std::uint8_t>(bytes);
    CheckHip(hipMemset(scratch.get(), 0, bytes), "scratch");
    std::size_t kept = 0, cases = 0;
    std::uint32_t seed = 1;
    for (int n = 1; n <= 8; ++n)
      for (const auto kind :
           {Inputs::kPeaked, Inputs::kFlat, Inputs::kTies, Inputs::kNan})
        for (const int top : {1, 2, 20, 64})
          for (const bool masked : {false, true})
            for (int repeat = 0; repeat < 3; ++repeat, ++cases)
              kept +=
                  CheckScreen(h, n, kind, ++seed, top, masked, scratch.get());
    std::cout << "planar Q6_K head: " << cases << " screens exact, mean kept "
              << kept / cases << " of " << h.rows << " rows\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

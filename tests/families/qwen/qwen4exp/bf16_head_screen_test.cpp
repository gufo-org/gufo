// The screen of a BF16 output head (qwen4exp_mmq_bf16_*): it returns the rows
// a selection needs (screen_case.hpp) with the logits of the engine's full
// head (SmallGemm over the rows, SmallGemmC12 over their packed copy) bit for
// bit, returns its scratch words to zero and repeats exactly.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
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

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "tests/families/qwen/qwen4exp/screen_case.hpp"

namespace {

namespace rocm = gufo::models::qwen4exp::rocm;

constexpr int kCols = 2048;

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

float Value(const std::uint16_t* row, int i) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(row[i]) << 16);
}

struct Head {
  int rows;
  std::vector<std::uint16_t> host;
  Device<std::uint16_t> bf16;
  Device<std::uint8_t> packed, sketch;
  std::size_t side{0};
  const std::uint16_t* Row(int r) const {
    return host.data() + std::size_t{kCols} * r;
  }
  /// The packed copy, as the engine's full head reads it.
  rocm::C12Weights Packed() const {
    return {packed.get(), packed.get() + side, true};
  }
};

/// Random values of a few binades; rows 11 and 12 repeat row 10.
Head MakeHead(int rows, std::uint32_t seed) {
  Head h{rows, {}, nullptr, nullptr, nullptr};
  h.host.resize(std::size_t{kCols} * rows);
  Random r{seed};
  for (auto& v : h.host)
    v = static_cast<std::uint16_t>(
        std::bit_cast<std::uint32_t>(0.03F * r.Uniform() * r.Uniform()) >> 16);
  for (int dup = 11; dup <= 12; ++dup)
    std::memcpy(&h.host[std::size_t{kCols} * dup], h.Row(10), kCols * 2);
  h.bf16 = Upload(h.host);
  h.side = h.host.size() / 32 * rocm::kC12BlockBytes;
  std::vector<std::uint8_t> packed(h.side);
  std::vector<std::uint16_t> side;
  Check(rocm::EncodeC12(h.host.data(), h.host.data(), rows, kCols,
                        packed.data(), &side, h.host.size() / 32),
        "packing");
  packed.resize(h.side + side.size() * 2 + 64);
  std::memcpy(packed.data() + h.side, side.data(), side.size() * 2);
  h.packed = Upload(packed);
  h.sketch =
      Allocate<std::uint8_t>(qwen4exp_mmq_head_sketch_bytes(rows, kCols));
  Check(qwen4exp_mmq_bf16_head_sketch(h.bf16.get(), rows, kCols, h.sketch.get(),
                                      nullptr) == 0,
        "head sketch");
  return h;
}

enum class Inputs { kPeaked, kFlat, kTies, kNan };

Device<float> MakeInputs(const Head& h, int n, Inputs kind,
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
  return Upload(x);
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
  Check(rocm::SmallGemmC12(h.Packed(), x.get(), out.get(), n, h.rows, kCols,
                           nullptr),
        "full packed head");
  const auto want = Download(out.get(), count);
  rocm::SmallGemm(h.bf16.get(), rocm::WeightType::kBF16, x.get(), out.get(), n,
                  h.rows, kCols, nullptr);
  Check(std::memcmp(Download(out.get(), count).data(), want.data(),
                    count * sizeof(float)) == 0 ||
            kind == Inputs::kNan,
        "the full heads differ" + where);
  const ScreenCase c(want, h.rows, n, top, masked);
  std::size_t kept = 0;
  for (int pass = 0; pass < 2; ++pass) {
    c.Clear();
    Check(qwen4exp_mmq_bf16_screen_head(
              h.bf16.get(), h.sketch.get(), x.get(), out.get(), scratch, h.rows,
              n, kCols, c.selections(), c.masks(), c.kept(), nullptr) == 0,
          "screened head");
    CheckHip(hipDeviceSynchronize(), "screened head");
    kept = c.Verify(want, where);
  }
  c.VerifyRows(
      [](const void* w, const void* input, int rows, int cols,
         const std::int32_t* list, int listed, float* logits,
         hipStream_t stream) {
        return qwen4exp_mmq_bf16_head_rows(w, static_cast<const float*>(input),
                                           rows, cols, list, listed, logits,
                                           stream);
      },
      h.bf16.get(), x.get(), kCols, want, where);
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
  for (const int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 3);
    std::cout << "N=" << n << " full_us=" << time([&] {
      return rocm::SmallGemmC12(h.Packed(), x.get(), out.get(), n, rows, kCols,
                                nullptr)
                 ? 0
                 : 1;
    });
    for (const int top : {1, 20, 64})
      std::cout << " screen" << top << "_us=" << time([&] {
        return qwen4exp_mmq_bf16_screen_head(
            h.bf16.get(), h.sketch.get(), x.get(), out.get(), scratch.get(),
            rows, n, kCols, selections[top].get(), masks.get(), kept.get(),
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
    constexpr int kRows = 4101;
    const auto h = MakeHead(kRows, 0x5EED);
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
    std::cout << "BF16 head: " << cases << " screens exact, mean kept "
              << kept / cases << " of " << h.rows << " rows\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

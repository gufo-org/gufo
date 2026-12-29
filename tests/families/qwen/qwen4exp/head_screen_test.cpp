// The planar Q8_0 output head (qwen4exp_mmq_q8_0p_*): the conversion keeps
// every code and scale and writes valid error codes, refuses (unchanged) a
// head whose scales leave no code bits, and every planar route (the vector
// and matrix widths, W8A8 batches, row export) gives the Q8_0 head's results
// bit for bit. Its screen (qwen4exp_mmq_q8_0p_screen_head_preq), for every
// width 1-8, returns the rows a selection needs with the full head's logits
// bit for bit (screen_case.hpp) and its scratch words to zero, and repeated
// launches agree. Also checks the property the executor relies on to recompute
// one screened row: each row of an N-row full head launch equals its one-row
// launch.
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
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "tests/families/qwen/qwen4exp/screen_case.hpp"

namespace {

namespace rocm = gufo::models::qwen4exp::rocm;

/// The layout's error-code thresholds and norms (q8_planar.hpp), restated.
constexpr int kCodeThreshold[8] = {2344, 2536, 2687, 2824,
                                   2960, 3111, 3320, 7200};
constexpr float kCodeNorm[8] = {24.2075f, 25.1795f, 25.9183f, 26.5707f,
                                27.2030f, 27.8882f, 28.8098f, 42.4265f};

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

// The message is built only when the check fails: the per-row checks run
// millions of times, and formatting their messages eagerly dominated the run.
#define CHECK(ok, ...)                       \
  do {                                       \
    if (!(ok))                               \
      throw std::runtime_error(__VA_ARGS__); \
  } while (false)

struct DeviceDelete {
  void operator()(void* pointer) const { (void)hipFree(pointer); }
};

template<typename T>
auto Allocate(std::size_t count) {
  T* pointer = nullptr;
  CheckHip(hipMalloc(&pointer, count * sizeof(T)), "allocate");
  return std::unique_ptr<T, DeviceDelete>(pointer);
}

struct Random {
  std::uint32_t state;
  std::uint32_t Next() {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  }
  float Uniform() { return static_cast<float>(Next() % 20001) / 10000.0F - 1; }
};

/// The inputs of one case: N rows of K floats.
enum class Inputs {
  kPeaked,  // aligned with a few head rows: a clear maximum
  kFlat,    // tiny: most rows are candidates
  kTies,    // aligned with a row that has exact duplicates
  kNan,     // one row holds a NaN
};

struct Head {
  std::uint32_t rows, cols;
  std::vector<std::uint8_t> q8;                        // block_q8_0 rows
  std::unique_ptr<std::uint8_t, DeviceDelete> device;  // Q8_0
  std::unique_ptr<std::uint8_t, DeviceDelete> planar, sketch;
};

/// Decodes the planar row `row` to Q8_0 blocks and checks its error codes.
/// Rows go in parts of h, the fewest that fill whole 128-byte lines: each
/// row's blocks in chunks of eight (a line of upper nibbles, one of lower
/// nibbles), then the part's share of its group's scales, block-major. Rows
/// of whole lines take 1024 / blocks parts a group, the others one.
std::uint32_t PartRows(std::uint32_t blocks) {
  std::uint32_t h = 1;
  while (34 * blocks * h % 128 != 0)
    h *= 2;
  return h;
}
std::uint32_t Parts(std::uint32_t blocks) {
  return blocks % 64 == 0 ? 1024 / blocks : 1;
}
std::uint32_t GroupRows(std::uint32_t blocks) {
  return PartRows(blocks) * Parts(blocks);
}

void CheckPlanarRow(const std::uint8_t* p, const std::uint8_t* q8,
                    std::uint32_t blocks, std::uint32_t row) {
  const std::uint32_t g = GroupRows(blocks);
  const std::uint32_t in = row % g;
  const std::uint8_t* base = p + std::size_t{row - in} * blocks * 34;
  const std::uint32_t h = PartRows(blocks);
  const std::uint32_t share = blocks / Parts(blocks);
  const std::uint8_t* chunks =
      base + std::size_t{34} * blocks * h * (in / h) + 32 * blocks * (in % h);
  const std::uint8_t* want = q8 + std::size_t{row} * blocks * 34;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    std::uint16_t bits;
    const std::size_t scale_at = std::size_t{34} * blocks * h * (b / share) +
                                 32 * blocks * h +
                                 2 * (std::size_t{b % share} * g + in);
    std::memcpy(&bits, base + scale_at, 2);
    std::uint16_t d;
    std::memcpy(&d, want + 34 * b, 2);
    CHECK((bits & 0x1FFFu) == d,
          "planar scale differs at row " + std::to_string(row));
    int s4 = 0;
    for (int j = 0; j < 32; ++j) {
      const int m = (j % 16) / 4, k = j % 4;
      const std::uint8_t* hi_at = chunks + 256 * (b / 8) + 16 * (b % 8);
      const unsigned hi = hi_at[4 * m + k];
      const unsigned lo = hi_at[128 + 4 * m + k];
      const unsigned up = j < 16 ? hi & 0x0Fu : hi >> 4;
      const unsigned low = j < 16 ? lo & 0x0Fu : lo >> 4;
      CHECK(((up << 4) | low) == want[34 * b + 2 + j],
            "planar code differs at row " + std::to_string(row));
      const int e = 2 * static_cast<int>(low) - 15;
      s4 += e * e;
    }
    const int code = bits >> 13;
    // The block's code bounds |lo - 7.5|_2 = sqrt(s4) / 2.
    CHECK(std::sqrt(static_cast<double>(s4)) / 2 <= kCodeNorm[code] &&
              (code == 0 || s4 > kCodeThreshold[code - 1]),
          "planar error code wrong at row " + std::to_string(row));
  }
}

Head MakeHead(std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
  Head h{rows, cols, {}, nullptr, nullptr};
  const std::uint32_t blocks = cols / 32;
  h.q8.resize(std::size_t{rows} * blocks * 34);
  Random r{seed};
  for (std::size_t b = 0; b < std::size_t{rows} * blocks; ++b) {
    // Positive scales below 2^-7, like the shipped heads'.
    const auto d =
        static_cast<_Float16>(1.2e-4F * static_cast<float>(1 + r.Next() % 60));
    std::memcpy(&h.q8[b * 34], &d, 2);
    // Q8_0 quantization of heavy-tailed weights: each block's largest
    // magnitude is code 127, like a trained head's.
    float w[32];
    float peak = 0;
    for (float& v : w) {
      v = r.Uniform() + r.Uniform() + r.Uniform();
      if (r.Next() % 29 == 0)
        v *= 3;
      peak = std::max(peak, std::fabs(v));
    }
    for (int i = 0; i < 32; ++i)
      h.q8[b * 34 + 2 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(std::lround(127 * w[i] / peak)));
  }
  // Rows 11 and 12 duplicate row 10 exactly (exact logit ties).
  const std::size_t row_bytes = std::size_t{blocks} * 34;
  for (int dup = 11; dup <= 12; ++dup)
    std::memcpy(&h.q8[dup * row_bytes], &h.q8[10 * row_bytes], row_bytes);
  h.device.reset(Allocate<std::uint8_t>(h.q8.size()).release());
  CheckHip(hipMemcpy(h.device.get(), h.q8.data(), h.q8.size(),
                     hipMemcpyHostToDevice),
           "head upload");
  h.planar.reset(Allocate<std::uint8_t>(h.q8.size()).release());
  CheckHip(hipMemcpy(h.planar.get(), h.q8.data(), h.q8.size(),
                     hipMemcpyHostToDevice),
           "planar upload");
  CHECK(qwen4exp_mmq_q8_0p_convert(h.planar.get(), rows, cols, nullptr) == 0,
        "planar conversion");
  // Only the screened widths have a sketch.
  const std::size_t sketch_bytes = qwen4exp_mmq_head_sketch_bytes(
      static_cast<int>(rows), static_cast<int>(cols));
  CHECK((sketch_bytes != 0) == (cols == 2048 || cols == 2560),
        "head sketch size");
  if (sketch_bytes != 0) {
    h.sketch.reset(Allocate<std::uint8_t>(sketch_bytes).release());
    CHECK(qwen4exp_mmq_q8_0p_head_sketch(h.planar.get(), rows, cols,
                                         h.sketch.get(), nullptr) == 0,
          "head sketch");
  }
  std::vector<std::uint8_t> p(h.q8.size());
  CheckHip(hipMemcpy(p.data(), h.planar.get(), p.size(), hipMemcpyDeviceToHost),
           "planar download");
  for (std::uint32_t row = 0; row < rows; ++row)
    CheckPlanarRow(p.data(), h.q8.data(), cols / 32, row);
  return h;
}

float RowValue(const Head& h, std::uint32_t row, std::uint32_t i) {
  const std::size_t b = std::size_t{row} * (h.cols / 32) + i / 32;
  _Float16 d;
  std::memcpy(&d, &h.q8[b * 34], 2);
  return static_cast<float>(d) * static_cast<float>(static_cast<std::int8_t>(
                                     h.q8[b * 34 + 2 + i % 32]));
}

std::vector<float> MakeInputs(const Head& h, std::uint32_t n, Inputs kind,
                              std::uint32_t seed) {
  Random r{seed};
  std::vector<float> x(std::size_t{n} * h.cols);
  for (std::uint32_t t = 0; t < n; ++t) {
    const std::uint32_t target =
        kind == Inputs::kTies ? 10 : 17 + r.Next() % (h.rows - 17);
    for (std::uint32_t i = 0; i < h.cols; ++i) {
      float v = r.Uniform();
      switch (kind) {
        case Inputs::kFlat:
          v *= 1.0e-3F;
          break;
        case Inputs::kNan:
        case Inputs::kPeaked:
        case Inputs::kTies:
          v = 0.6F * v + 120.0F * RowValue(h, target, i);
          break;
      }
      x[std::size_t{t} * h.cols + i] = v;
    }
    if (kind == Inputs::kNan && t == n / 2)
      x[std::size_t{t} * h.cols + 5] = std::numeric_limits<float>::quiet_NaN();
  }
  return x;
}

bool SameBits(float a, float b) {
  std::uint32_t ua, ub;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  return ua == ub;
}

struct Stats {
  std::size_t rows{0}, kept{0};
};

/// `masked`: also with quiet and allowed row masks (ScreenCase).
void CheckCase(const Head& h, std::uint32_t n, Inputs kind, std::uint32_t seed,
               int top, bool masked, void* scratch, Stats* stats) {
  const auto x = MakeInputs(h, n, kind, seed);
  auto dx = Allocate<float>(x.size());
  CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "inputs");
  auto xq = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, h.cols));
  CHECK(qwen4exp_mmq_quantize_q8_1(dx.get(), xq.get(), n, h.cols, nullptr) == 0,
        "quantize");
  const std::size_t total = std::size_t{n} * h.rows;
  auto full = Allocate<float>(total);
  CHECK(qwen4exp_mmq_q8_0_dense_vec_preq(h.device.get(), nullptr, xq.get(),
                                         full.get(), h.rows, n, h.cols,
                                         nullptr) == 0,
        "full head");
  std::vector<float> want(total);
  CheckHip(hipMemcpy(want.data(), full.get(), total * 4, hipMemcpyDeviceToHost),
           "full download");
  const std::string where =
      " N=" + std::to_string(n) + " K=" + std::to_string(h.cols) +
      " case=" + std::to_string(static_cast<int>(kind)) +
      " top=" + std::to_string(top) + (masked ? " masked" : "");
  const ScreenCase c(want, static_cast<int>(h.rows), static_cast<int>(n), top,
                     masked);
  std::size_t kept = 0;
  // The launch reads its selections when it runs, and keeps the same rows
  // whether it scans the head or its sketch.
  for (int pass = 0; pass < 4; ++pass) {
    c.Clear();
    CHECK(qwen4exp_mmq_q8_0p_screen_head_preq(
              h.planar.get(), pass < 2 ? nullptr : h.sketch.get(), xq.get(),
              full.get(), scratch, h.rows, n, h.cols, c.selections(), c.masks(),
              c.kept(), nullptr) == 0,
          "screened head");
    CheckHip(hipDeviceSynchronize(), "screened head");
    kept = c.Verify(want, where);
  }
  c.VerifyRows(qwen4exp_mmq_q8_0p_head_rows_preq, h.planar.get(), xq.get(),
               static_cast<int>(h.cols), want, where);
  // The shards' best rows (the first words) return to zero.
  std::vector<std::uint64_t> words(std::size_t{8} * 256);
  CheckHip(
      hipMemcpy(words.data(), scratch, words.size() * 8, hipMemcpyDeviceToHost),
      "scratch download");
  CHECK(std::ranges::all_of(words, [](auto w) { return w == 0; }),
        "scratch not cleared" + where);
  stats->rows += n;
  stats->kept += kept * n;
}

/// Each row of an N-row full head launch equals its one-row launch.
void CheckRowInvariance(const Head& h) {
  for (std::uint32_t n = 2; n <= 8; ++n) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 77 + n);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto xq = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, h.cols));
    CHECK(
        qwen4exp_mmq_quantize_q8_1(dx.get(), xq.get(), n, h.cols, nullptr) == 0,
        "quantize");
    auto wide = Allocate<float>(std::size_t{n} * h.rows);
    CHECK(
        qwen4exp_mmq_q8_0p_dense_vec_preq(h.planar.get(), xq.get(), wide.get(),
                                          h.rows, n, h.cols, nullptr) == 0,
        "wide head");
    std::vector<float> all(std::size_t{n} * h.rows), one(h.rows);
    CheckHip(hipMemcpy(all.data(), wide.get(), all.size() * 4,
                       hipMemcpyDeviceToHost),
             "wide download");
    const std::size_t q8_row = qwen4exp_mmq_q8_1_bytes(1, h.cols);
    auto single = Allocate<float>(h.rows);
    for (std::uint32_t t = 0; t < n; ++t) {
      CHECK(qwen4exp_mmq_q8_0p_dense_vec_preq(
                h.planar.get(), xq.get() + t * q8_row, single.get(), h.rows, 1,
                h.cols, nullptr) == 0,
            "one-row head");
      CheckHip(hipMemcpy(one.data(), single.get(), one.size() * 4,
                         hipMemcpyDeviceToHost),
               "one-row download");
      for (std::uint32_t r = 0; r < h.rows; ++r)
        CHECK(SameBits(one[r], all[std::size_t{t} * h.rows + r]),
              "row " + std::to_string(t) + " of " + std::to_string(n) +
                  " differs from its one-row launch at K=" +
                  std::to_string(h.cols));
    }
  }
}

/// Every planar route against the Q8_0 head's, bit for bit.
void CheckRoutes(const Head& h) {
  const std::size_t total = std::size_t{96} * h.rows;
  auto a = Allocate<float>(total);
  auto b = Allocate<float>(total);
  std::vector<float> ga(total), gb(total);
  const auto compare = [&](std::size_t count, const std::string& what) {
    CheckHip(hipMemcpy(ga.data(), a.get(), count * 4, hipMemcpyDeviceToHost),
             "route download");
    CheckHip(hipMemcpy(gb.data(), b.get(), count * 4, hipMemcpyDeviceToHost),
             "route download");
    for (std::size_t i = 0; i < count; ++i)
      CHECK(SameBits(ga[i], gb[i]), what + " differs at " + std::to_string(i) +
                                        ": " + std::to_string(ga[i]) + " vs " +
                                        std::to_string(gb[i]));
  };
  std::vector<std::uint32_t> widths;
  for (std::uint32_t n = 1; n <= 48; ++n)
    widths.push_back(n);
  widths.push_back(64);
  widths.push_back(96);
  for (const std::uint32_t n : widths) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 300 + n);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto xq = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, h.cols));
    CHECK(
        qwen4exp_mmq_quantize_q8_1(dx.get(), xq.get(), n, h.cols, nullptr) == 0,
        "quantize");
    CHECK(
        qwen4exp_mmq_q8_0_dense_vec_preq(h.device.get(), nullptr, xq.get(),
                                         a.get(), h.rows, n, h.cols,
                                         nullptr) == 0 &&
            qwen4exp_mmq_q8_0p_dense_vec_preq(h.planar.get(), xq.get(), b.get(),
                                              h.rows, n, h.cols, nullptr) == 0,
        "vector heads");
    compare(std::size_t{n} * h.rows,
            "planar vector head N=" + std::to_string(n) +
                " K=" + std::to_string(h.cols));
  }
  // W8A8: the narrow and tiled kernels and the tail.
  for (const std::size_t batch : {1, 9, 31, 95, 96, 130, 143, 160}) {
    const auto x =
        MakeInputs(h, static_cast<std::uint32_t>(batch), Inputs::kFlat, 900);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto tiled = Allocate<std::uint8_t>(rocm::Q8TiledBytes(batch, h.cols));
    rocm::QuantizeQ8Tiled(dx.get(), tiled.get(), batch, h.cols, nullptr);
    auto wa = Allocate<float>(batch * h.rows);
    auto wb = Allocate<float>(batch * h.rows);
    CHECK(rocm::W8A8Gemm(h.device.get(), tiled.get(), wa.get(), batch, h.rows,
                         h.cols, nullptr) &&
              rocm::W8A8GemmPlanar(h.planar.get(), tiled.get(), wb.get(), batch,
                                   h.rows, h.cols, nullptr),
          "W8A8 heads");
    std::vector<float> va(batch * h.rows), vb(batch * h.rows);
    CheckHip(
        hipMemcpy(va.data(), wa.get(), va.size() * 4, hipMemcpyDeviceToHost),
        "W8A8 download");
    CheckHip(
        hipMemcpy(vb.data(), wb.get(), vb.size() * 4, hipMemcpyDeviceToHost),
        "W8A8 download");
    for (std::size_t i = 0; i < va.size(); ++i)
      CHECK(SameBits(va[i], vb[i]),
            "planar W8A8 head batch=" + std::to_string(batch) + " differs at " +
                std::to_string(i));
  }
  // Row export.
  auto row = Allocate<std::uint8_t>(std::size_t{h.cols} / 32 * 34);
  std::vector<std::uint8_t> got(std::size_t{h.cols} / 32 * 34);
  for (std::uint32_t r = 0; r < h.rows; r += 997) {
    for (const std::uint32_t id : {r, h.rows - 1 - r}) {
      CHECK(qwen4exp_mmq_q8_0p_row_to_q8_0(h.planar.get(), h.rows, h.cols, id,
                                           row.get(), nullptr) == 0,
            "row export");
      CheckHip(
          hipMemcpy(got.data(), row.get(), got.size(), hipMemcpyDeviceToHost),
          "row download");
      CHECK(std::memcmp(got.data(), &h.q8[std::size_t{id} * got.size()],
                        got.size()) == 0,
            "exported row differs at " + std::to_string(id));
    }
  }
}

/// A head with a scale the layout cannot take converts to nothing.
void CheckRefusal() {
  const std::uint32_t rows = 512, cols = 2048;
  for (const std::uint16_t bad :
       {std::uint16_t{0x8001}, std::uint16_t{0x2000}, std::uint16_t{0x7C00}}) {
    std::vector<std::uint8_t> q8(std::size_t{rows} * cols / 32 * 34, 1);
    for (std::size_t b = 0; b < q8.size(); b += 34) {
      const std::uint16_t d = 0x1000;
      std::memcpy(&q8[b], &d, 2);
    }
    std::memcpy(&q8[34 * 777], &bad, 2);
    auto w = Allocate<std::uint8_t>(q8.size());
    CheckHip(hipMemcpy(w.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
             "refusal upload");
    CHECK(qwen4exp_mmq_q8_0p_convertible(w.get(), rows, cols, nullptr) == 1 &&
              qwen4exp_mmq_q8_0p_convert(w.get(), rows, cols, nullptr) == 1,
          "ineligible head converted");
    std::vector<std::uint8_t> back(q8.size());
    CheckHip(
        hipMemcpy(back.data(), w.get(), back.size(), hipMemcpyDeviceToHost),
        "refusal download");
    CHECK(back == q8, "refused head changed");
  }
  // Shapes: K not a multiple of 256, too few rows, rows not whole groups
  // (K 2560: four rows a group, K 2048: sixteen), a base off a 128-byte
  // line.
  auto w = Allocate<std::uint8_t>(std::size_t{516} * 2560 / 32 * 34 + 128);
  CHECK(qwen4exp_mmq_q8_0p_convert(w.get(), 512, 2080, nullptr) == 1 &&
            qwen4exp_mmq_q8_0p_convert(w.get(), 128, 2048, nullptr) == 1 &&
            qwen4exp_mmq_q8_0p_convert(w.get(), 514, 2560, nullptr) == 1 &&
            qwen4exp_mmq_q8_0p_convert(w.get(), 520, 2048, nullptr) == 1 &&
            qwen4exp_mmq_q8_0p_convert(w.get() + 64, 512, 2048, nullptr) == 1,
        "unsupported shape converted");
}

template<typename Run>
double TimeUs(const Run& run) {
  constexpr int kReps = 30;
  for (int i = 0; i < 3; ++i)
    run();
  CheckHip(hipDeviceSynchronize(), "warm");
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kReps; ++i)
    run();
  CheckHip(hipDeviceSynchronize(), "bench");
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - start)
             .count() /
         kReps;
}

/// The wide routes: vector/matrix widths and W8A8 batches, Q8_0 vs planar.
void BenchRoutes(const Head& h) {
  for (const std::uint32_t n :
       {2U, 3U, 5U, 6U, 7U, 12U, 16U, 20U, 24U, 32U, 40U, 48U, 64U, 96U}) {
    const auto x = MakeInputs(h, n, Inputs::kPeaked, 7);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto xq = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, h.cols));
    (void)qwen4exp_mmq_quantize_q8_1(dx.get(), xq.get(), n, h.cols, nullptr);
    auto out = Allocate<float>(std::size_t{n} * h.rows);
    const double full = TimeUs([&] {
      (void)qwen4exp_mmq_q8_0_dense_vec_preq(h.device.get(), nullptr, xq.get(),
                                             out.get(), h.rows, n, h.cols,
                                             nullptr);
    });
    const double planar = TimeUs([&] {
      (void)qwen4exp_mmq_q8_0p_dense_vec_preq(
          h.planar.get(), xq.get(), out.get(), h.rows, n, h.cols, nullptr);
    });
    std::cout << "route K=" << h.cols << " vector N=" << n
              << " full_us=" << full << " planar_us=" << planar << '\n';
  }
  for (const std::size_t batch :
       {1, 9, 16, 24, 32, 33, 48, 64, 65, 80, 95, 96, 130, 512}) {
    const auto x =
        MakeInputs(h, static_cast<std::uint32_t>(batch), Inputs::kFlat, 9);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto tiled = Allocate<std::uint8_t>(rocm::Q8TiledBytes(batch, h.cols));
    rocm::QuantizeQ8Tiled(dx.get(), tiled.get(), batch, h.cols, nullptr);
    auto out = Allocate<float>(batch * h.rows);
    const double full = TimeUs([&] {
      (void)rocm::W8A8Gemm(h.device.get(), tiled.get(), out.get(), batch,
                           h.rows, h.cols, nullptr);
    });
    const double planar = TimeUs([&] {
      (void)rocm::W8A8GemmPlanar(h.planar.get(), tiled.get(), out.get(), batch,
                                 h.rows, h.cols, nullptr);
    });
    std::cout << "route K=" << h.cols << " W8A8 batch=" << batch
              << " full_us=" << full << " planar_us=" << planar << '\n';
  }
}

void Bench(std::uint32_t rows, std::uint32_t cols) {
  const auto h = MakeHead(rows, cols, 0x51ED270BU);
  BenchRoutes(h);
  auto scratch =
      Allocate<std::uint8_t>(qwen4exp_mmq_q8_0p_screen_scratch_bytes());
  CheckHip(
      hipMemset(scratch.get(), 0, qwen4exp_mmq_q8_0p_screen_scratch_bytes()),
      "scratch");
  auto masks = Allocate<unsigned>(1);
  auto kept = Allocate<qwen4exp_mmq_screen_entry>(std::size_t{8} *
                                                  QWEN4EXP_MMQ_SCREEN_KEPT);
  for (const auto [n, kind, top] :
       {std::tuple{1U, Inputs::kPeaked, 1}, std::tuple{2U, Inputs::kPeaked, 1},
        std::tuple{3U, Inputs::kPeaked, 1}, std::tuple{4U, Inputs::kPeaked, 1},
        std::tuple{5U, Inputs::kPeaked, 1}, std::tuple{6U, Inputs::kPeaked, 1},
        std::tuple{7U, Inputs::kPeaked, 1}, std::tuple{8U, Inputs::kPeaked, 1},
        std::tuple{1U, Inputs::kPeaked, 20},
        std::tuple{8U, Inputs::kPeaked, 20}}) {
    const auto x = MakeInputs(h, n, kind, 5);
    auto dx = Allocate<float>(x.size());
    CheckHip(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice),
             "inputs");
    auto xq = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(n, cols));
    (void)qwen4exp_mmq_quantize_q8_1(dx.get(), xq.get(), n, cols, nullptr);
    auto out = Allocate<float>(std::size_t{n} * rows);
    const std::vector<qwen4exp_mmq_screen_selection> want(
        n, {static_cast<std::uint32_t>(top), -1, -1});
    auto selections = Allocate<qwen4exp_mmq_screen_selection>(n);
    CheckHip(hipMemcpy(selections.get(), want.data(), n * sizeof(want[0]),
                       hipMemcpyHostToDevice),
             "selections");
    const auto time = [&](int route) {
      constexpr int kReps = 50;
      const auto run = [&] {
        if (route >= 2)
          (void)qwen4exp_mmq_q8_0p_screen_head_preq(
              h.planar.get(), route == 2 ? nullptr : h.sketch.get(), xq.get(),
              out.get(), scratch.get(), rows, n, cols, selections.get(),
              masks.get(), kept.get(), nullptr);
        else if (route == 1)
          (void)qwen4exp_mmq_q8_0p_dense_vec_preq(
              h.planar.get(), xq.get(), out.get(), rows, n, cols, nullptr);
        else
          (void)qwen4exp_mmq_q8_0_dense_vec_preq(h.device.get(), nullptr,
                                                 xq.get(), out.get(), rows, n,
                                                 cols, nullptr);
      };
      for (int i = 0; i < 5; ++i)
        run();
      CheckHip(hipDeviceSynchronize(), "warm");
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kReps; ++i)
        run();
      CheckHip(hipDeviceSynchronize(), "bench");
      return std::chrono::duration<double, std::micro>(
                 std::chrono::steady_clock::now() - start)
                 .count() /
             kReps;
    };
    const double full = time(0);
    const double planar = time(1);
    const double screen = time(2);
    const double sketch = time(3);
    std::cout << "bench rows=" << rows << " K=" << cols << " N=" << n
              << (kind == Inputs::kFlat ? " flat" : " peaked") << " top=" << top
              << " full_us=" << full << " planar_us=" << planar
              << " screened_us=" << screen << " sketch_us=" << sketch << '\n';
  }
}

/// qwen4exp_mmq_head_sketch_estimate over the head's first `rows` rows, for
/// more inputs than a pass over the codes takes: the final estimates are near
/// the logits (the error of both codes, not of the first alone), the row an
/// input points at is the best, about a third of the groups are final, and
/// every input's results are those it has alone.
void CheckEstimates(const Head& h, std::uint32_t rows) {
  constexpr std::uint32_t kInputs = 19;
  const std::uint32_t groups = (rows + 31) / 32;
  auto x = MakeInputs(h, kInputs, Inputs::kPeaked, 77 + rows);
  std::vector<_Float16> half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = half[i] = static_cast<_Float16>(x[i]);
  auto dx = Allocate<_Float16>(half.size());
  auto out = Allocate<float>(std::size_t{kInputs} * rows);
  auto words = Allocate<std::uint32_t>(std::size_t{kInputs} * groups);
  auto scratch =
      Allocate<std::uint8_t>(qwen4exp_mmq_head_sketch_estimate_scratch_bytes());
  const auto run = [&](std::uint32_t from, std::uint32_t n,
                       std::vector<float>* e, std::vector<std::uint32_t>* p) {
    CheckHip(hipMemcpy(dx.get(), &half[std::size_t{from} * h.cols],
                       std::size_t{n} * h.cols * 2, hipMemcpyHostToDevice),
             "estimate inputs");
    CHECK(qwen4exp_mmq_head_sketch_estimate(
              h.sketch.get(), h.rows, h.cols, dx.get(), n, rows, out.get(),
              rows, words.get(), scratch.get(), nullptr) == 0,
          "sketch estimates");
    e->resize(std::size_t{n} * rows);
    p->resize(std::size_t{n} * groups);
    CheckHip(
        hipMemcpy(e->data(), out.get(), e->size() * 4, hipMemcpyDeviceToHost),
        "estimates");
    CheckHip(
        hipMemcpy(p->data(), words.get(), p->size() * 4, hipMemcpyDeviceToHost),
        "group words");
  };
  const auto order = [](float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
  };
  std::vector<float> together, alone;
  std::vector<std::uint32_t> peaks, own;
  run(0, kInputs, &together, &peaks);
  for (std::uint32_t t = 0; t < kInputs; ++t) {
    const std::string where = " of input " + std::to_string(t) +
                              " K=" + std::to_string(h.cols) +
                              " rows=" + std::to_string(rows);
    run(t, 1, &alone, &own);
    const float* e = &together[std::size_t{t} * rows];
    const std::uint32_t* p = &peaks[std::size_t{t} * groups];
    CHECK(std::equal(own.begin(), own.end(), p), "group words" + where);
    std::uint32_t kept = 0, best = 0;
    float top = -std::numeric_limits<float>::infinity();
    double error = 0, offset = 0;
    std::size_t refined = 0;
    double norm = 0;
    for (std::uint32_t i = 0; i < h.cols; ++i)
      norm += static_cast<double>(x[std::size_t{t} * h.cols + i]) *
              x[std::size_t{t} * h.cols + i];
    for (std::uint32_t g = 0; g < groups; ++g) {
      if (p[g] == 0)
        continue;
      ++kept;
      float peak = -std::numeric_limits<float>::infinity();
      for (std::uint32_t row = 32 * g; row < std::min(rows, 32 * g + 32);
           ++row) {
        CHECK(SameBits(e[row], alone[row]), "estimate" + where);
        peak = std::max(peak, e[row]);
        if (e[row] > top) {
          top = e[row];
          best = row;
        }
        if (!std::isfinite(e[row]) || refined >= 400)
          continue;
        double logit = 0, square = 0;
        for (std::uint32_t i = 0; i < h.cols; ++i) {
          const double w = RowValue(h, row, i);
          logit += w * x[std::size_t{t} * h.cols + i];
          square += w * w;
        }
        const double unit = std::sqrt(square * norm / h.cols);
        error += (e[row] - logit) * (e[row] - logit) / (unit * unit);
        offset += (e[row] - logit) / unit;
        ++refined;
      }
      CHECK(p[g] == order(peak), "a group's largest estimate" + where);
    }
    CHECK(3 * kept >= groups && 3 * kept < 2 * groups,
          "final groups" + where + ": " + std::to_string(kept));
    // The errors of rows chosen for their estimates share an offset. Around
    // it, one code's are 0.75 units and both codes' 0.37.
    offset /= refined;
    const double spread = std::sqrt(error / refined - offset * offset);
    CHECK(refined > 100 && spread < 0.45 && offset < 0.6,
          "estimates' error" + where + ": " + std::to_string(spread) + " at " +
              std::to_string(offset));
    double exact = 0;
    for (std::uint32_t i = 0; i < h.cols; ++i)
      exact += static_cast<double>(RowValue(h, best, i)) *
               x[std::size_t{t} * h.cols + i];
    CHECK(rows < h.rows || exact > 0.5 * top, "best row" + where);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
      Bench(248320, 2560);
      Bench(248320, 2048);
      return 0;
    }
    auto scratch =
        Allocate<std::uint8_t>(qwen4exp_mmq_q8_0p_screen_scratch_bytes());
    CheckHip(
        hipMemset(scratch.get(), 0, qwen4exp_mmq_q8_0p_screen_scratch_bytes()),
        "scratch");
    CheckRefusal();
    // Parts of eight and four rows (K 2304, 1536), groups of eight one-row
    // parts (K 4096).
    for (const std::uint32_t cols : {2304U, 1536U, 4096U})
      CheckRoutes(MakeHead(4000, cols, 0x1234567U ^ cols));
    // Not a multiple of the kernels' 32 rows per block or wave (K 2560: a
    // group of four rows, nor of 16; K 2048: sixteen one-row parts).
    for (const std::uint32_t cols : {2560U, 2048U}) {
      const auto h =
          MakeHead(cols == 2560 ? 40004 : 40016, cols, 0x9E3779B9U ^ cols);
      CheckRoutes(h);
      CheckRowInvariance(h);
      CheckEstimates(h, h.rows);
      CheckEstimates(h, 20011);
      for (const Inputs kind :
           {Inputs::kPeaked, Inputs::kFlat, Inputs::kTies, Inputs::kNan}) {
        for (const int top : {1, 2, 20, 64}) {
          Stats stats;
          for (std::uint32_t n = 1; n <= 8; ++n)
            for (const bool masked : {false, true})
              CheckCase(h, n, kind, 1000 * n + static_cast<std::uint32_t>(kind),
                        top, masked, scratch.get(), &stats);
          std::cout << "K=" << cols << " case=" << static_cast<int>(kind)
                    << " top=" << top << " rows=" << stats.rows << " mean kept="
                    << stats.kept / std::max<std::size_t>(stats.rows, 1)
                    << '\n';
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

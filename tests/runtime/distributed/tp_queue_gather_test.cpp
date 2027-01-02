// QueueGather and StartGather/FinishGather over an in-process two-rank
// loopback: each rank's send windows are the other rank's peer windows and
// the arrival flag is already raised, so one GPU runs both ranks' halves in
// turn. Covers a gather of several blocks of mixed element sizes at their
// GatherBlockBytes offsets, two started gathers in flight on one
// communicator, and both ranks' results agreeing bit for bit.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/runtime/distributed/tp_all_reduce.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"
#include "src/runtime/distributed/tp_exchange_protocol.hpp"

namespace {

using gufo::distributed::GatherBlock;
using gufo::distributed::GatherBlockBytes;
using gufo::distributed::GatherRegionBytes;
using gufo::distributed::TpCommunicator;

#define CHECK_HIP(call)                                                   \
  do {                                                                    \
    const hipError_t status = (call);                                     \
    if (status != hipSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); \
      return 1;                                                           \
    }                                                                     \
  } while (false)

constexpr std::size_t kWindowBytes = 1 << 20;
constexpr int kWindows = 2;  // QueuePartial's two exchanges in flight
constexpr std::uint64_t kLiveTicks = 200'000'000;  // 2 s of the 100 MHz clock

// The device memory both loopback ranks share: window[rank][slot] is what a
// rank sends in exchange slot `slot`, and its peer reads it there.
struct Loopback {
  void* window[2][kWindows]{};
  std::uint64_t* ready[2]{};
  std::uint32_t* arrivals[2][kWindows]{};
  std::uint32_t* timed_out{nullptr};
  std::uint64_t* arrived{nullptr};  // host-mapped, already raised
  // Exchanges before a live case's: a communicator's numbers, and so the marks
  // that its windows still hold, do not start again.
  std::uint64_t exchanges{0};
};

class LoopbackRank final : public TpCommunicator {
public:
  // With `live`, a flag that stays at zero, the peer's data arrives while the
  // gather runs and nothing else tells of it.
  LoopbackRank(Loopback* shared, std::uint32_t rank,
               const std::uint64_t* live = nullptr)
      : shared_(shared),
        rank_(rank),
        live_(live),
        next_(live != nullptr ? shared->exchanges : 0) {}

  std::uint32_t rank() const noexcept override { return rank_; }
  int device_index() const noexcept override { return 0; }
  std::string Describe() const override { return "loopback"; }
  std::size_t MaxPartialBytes() const noexcept override { return kWindowBytes; }
  Resident ResidentBytes() const noexcept override { return {}; }
  bool BeginOperation(std::uint64_t, std::string*) override { return true; }
  bool EndOperation(std::uint64_t, std::string*) override { return true; }
  const float* ExchangePartial(const float*, std::size_t, hipStream_t,
                               std::string*) override {
    return nullptr;
  }
  bool StartPartial(const float*, std::size_t, hipStream_t,
                    std::string*) override {
    return false;
  }
  const float* FinishPartial(std::size_t, std::string*) override {
    return nullptr;
  }
  bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                    std::string* error) override {
    if (bytes > kWindowBytes) {
      *error = "loopback exchange too large";
      return false;
    }
    const int slot = static_cast<int>(next_ % kWindows);
    *partial = {
        .send = static_cast<float*>(shared_->window[rank_][slot]),
        .peer = static_cast<const float*>(shared_->window[1 - rank_][slot]),
        .ready = shared_->ready[rank_],
        .arrived = live_ != nullptr ? live_ : shared_->arrived,
        .value = next_ + 1,
        .arrivals = shared_->arrivals[rank_][slot],
        .timed_out = shared_->timed_out,
        .wait_ticks = live_ != nullptr ? kLiveTicks : ~0ULL,
        .lands_early = live_ != nullptr,
        .length = gufo::distributed::PaddedLength(bytes),
        .lanes = static_cast<std::uint32_t>(next_ % 5),
    };
    ++next_;
    return true;
  }
  bool CheckQueued(std::string*) override { return true; }
  bool TransferBulk(const void*, std::size_t, bool, void*, std::size_t, bool,
                    hipStream_t, std::string*) override {
    return false;
  }
  void Abort(const std::string&) noexcept override {}

private:
  Loopback* shared_;
  std::uint32_t rank_;
  const std::uint64_t* live_;
  std::uint64_t next_;
};

// Byte b of element (row, column) of block `id`: distinct per position, so a
// misplaced or converted element shows.
std::uint8_t Byte(int id, std::size_t row, std::size_t column, std::size_t b) {
  return static_cast<std::uint8_t>(id * 97 + row * 131 + column * 7 + b * 59 +
                                   1);
}

struct Case {
  std::size_t rows, cols0, cols1, element;
};

// Each rank's packed region (sized for the wider rank, as both send) and the
// full matrix each block gathers to.
struct Region {
  std::vector<std::uint8_t> own[2];
  std::vector<std::vector<std::uint8_t>> expected;
  std::size_t bytes{0};
};

Region MakeRegion(const std::vector<Case>& cases) {
  Region region;
  std::vector<GatherBlock> blocks;
  for (const Case& c : cases) {
    blocks.push_back({.rows = c.rows,
                      .cols0 = c.cols0,
                      .cols1 = c.cols1,
                      .element_bytes = c.element});
  }
  region.bytes = GatherRegionBytes(blocks);
  std::size_t offset[2] = {};
  for (auto& own : region.own) {
    own.assign(region.bytes, 0);
  }
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    const std::size_t full = c.cols0 + c.cols1;
    std::vector<std::uint8_t> expected(c.rows * full * c.element);
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      const std::size_t width = rank == 0 ? c.cols0 : c.cols1;
      const std::size_t first = rank == 0 ? 0 : c.cols0;
      for (std::size_t row = 0; row < c.rows; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
          for (std::size_t b = 0; b < c.element; ++b) {
            const std::uint8_t v =
                Byte(static_cast<int>(i), row, first + column, b);
            region.own[rank][offset[rank] + (row * width + column) * c.element +
                             b] = v;
            expected[(row * full + first + column) * c.element + b] = v;
          }
        }
      }
      offset[rank] += GatherBlockBytes(c.rows, width, c.element);
    }
    region.expected.push_back(std::move(expected));
  }
  return region;
}

int Check(const char* what, std::uint32_t rank, void* out,
          const std::vector<std::uint8_t>& expected) {
  std::vector<std::uint8_t> got(expected.size());
  CHECK_HIP(hipMemcpy(got.data(), out, got.size(), hipMemcpyDeviceToHost));
  if (got != expected) {
    std::size_t at = 0;
    while (got[at] == expected[at]) {
      ++at;
    }
    std::fprintf(stderr,
                 "%s: rank %u gather differs at byte %zu of %zu (%u, want "
                 "%u)\n",
                 what, rank, at, got.size(), got[at], expected[at]);
    return 1;
  }
  return 0;
}

// One QueueGather of several blocks per rank. The checked rank runs second,
// so the peer's window is staged before its gather reads it.
int QueueGatherCase(Loopback* shared, const std::vector<Case>& cases) {
  const Region region = MakeRegion(cases);
  for (std::uint32_t checked = 0; checked < 2; ++checked) {
    LoopbackRank ranks[2] = {LoopbackRank(shared, 0), LoopbackRank(shared, 1)};
    void* own[2] = {};
    std::vector<void*> out[2];
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      CHECK_HIP(hipMalloc(&own[rank], region.bytes));
      CHECK_HIP(hipMemcpy(own[rank], region.own[rank].data(), region.bytes,
                          hipMemcpyHostToDevice));
      for (const auto& expected : region.expected) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, expected.size()));
        CHECK_HIP(hipMemset(p, 0xA5, expected.size()));
        out[rank].push_back(p);
      }
    }
    for (std::uint32_t step = 0; step < 2; ++step) {
      const std::uint32_t rank = step == 0 ? 1 - checked : checked;
      std::vector<GatherBlock> blocks;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        blocks.push_back({.out = out[rank][i],
                          .rows = cases[i].rows,
                          .cols0 = cases[i].cols0,
                          .cols1 = cases[i].cols1,
                          .element_bytes = cases[i].element});
      }
      std::string error;
      if (!gufo::distributed::QueueGather(ranks[rank], own[rank], blocks,
                                          nullptr, &error)) {
        std::fprintf(stderr, "QueueGather: %s\n", error.c_str());
        return 1;
      }
      CHECK_HIP(hipDeviceSynchronize());
    }
    for (std::size_t i = 0; i < cases.size(); ++i) {
      if (Check("QueueGather", checked, out[checked][i], region.expected[i]) !=
          0) {
        return 1;
      }
    }
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
      CHECK_HIP(hipFree(own[rank]));
      for (void* p : out[rank]) {
        CHECK_HIP(hipFree(p));
      }
    }
  }
  return 0;
}

// A gather that takes its sums itself: every float is the one that adding the
// rows in turn gives, in rows that end anywhere in a message's vectors of
// three.
int SumGatherCase(Loopback* shared, std::size_t rows, std::size_t cols0,
                  std::size_t cols1) {
  constexpr std::size_t kAdd = gufo::distributed::kGatherAddRows;
  const std::size_t full = cols0 + cols1;
  std::vector<float> expected(rows * full);
  std::vector<float> own[2], add[2];
  std::uint32_t state = 7;
  const auto next = [&state] {  // magnitudes whose sums depend on the order
    state = state * 1664525U + 1013904223U;
    return std::ldexp(static_cast<float>(state >> 8U) / 8388608.0F - 1.0F,
                      static_cast<int>(state % 13U) - 6);
  };
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    const std::size_t cols = rank == 0 ? cols0 : cols1;
    own[rank].resize(rows * cols);
    add[rank].resize(rows * cols * kAdd);
    std::ranges::generate(own[rank], next);
    std::ranges::generate(add[rank], next);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t i = 0; i < cols; ++i) {
        float sum = own[rank][row * cols + i];
        for (std::size_t r = 0; r < kAdd; ++r) {
          sum += add[rank][(row * kAdd + r) * cols + i];
        }
        expected[row * full + (rank == 0 ? 0 : cols0) + i] = sum;
      }
    }
  }
  std::vector<std::uint8_t> bytes(expected.size() * sizeof(float));
  std::memcpy(bytes.data(), expected.data(), bytes.size());
  for (std::uint32_t checked = 0; checked < 2; ++checked) {
    LoopbackRank ranks[2] = {LoopbackRank(shared, 0), LoopbackRank(shared, 1)};
    for (std::uint32_t step = 0; step < 2; ++step) {
      const std::uint32_t rank = step == 0 ? 1 - checked : checked;
      void *in = nullptr, *more = nullptr, *out = nullptr;
      CHECK_HIP(hipMalloc(&in, own[rank].size() * sizeof(float)));
      CHECK_HIP(hipMalloc(&more, add[rank].size() * sizeof(float)));
      CHECK_HIP(hipMalloc(&out, bytes.size()));
      CHECK_HIP(hipMemcpy(in, own[rank].data(),
                          own[rank].size() * sizeof(float),
                          hipMemcpyHostToDevice));
      CHECK_HIP(hipMemcpy(more, add[rank].data(),
                          add[rank].size() * sizeof(float),
                          hipMemcpyHostToDevice));
      const GatherBlock block{
          .out = out, .rows = rows, .cols0 = cols0, .cols1 = cols1};
      gufo::distributed::GatherStep sums{.add = static_cast<float*>(more)};
      std::string error;
      if (!gufo::distributed::QueueGather(ranks[rank], in, {&block, 1}, nullptr,
                                          &error, &sums)) {
        std::fprintf(stderr, "QueueGather of sums: %s\n", error.c_str());
        return 1;
      }
      CHECK_HIP(hipDeviceSynchronize());
      if (rank == checked && Check("SumGather", rank, out, bytes) != 0) {
        return 1;
      }
      CHECK_HIP(hipFree(in));
      CHECK_HIP(hipFree(more));
      CHECK_HIP(hipFree(out));
    }
  }
  ++shared->exchanges;  // the windows hold the marks of each rank's one
  return 0;
}

// Gathers one after the other on both ranks at once, a stream each, where the
// marks in the messages alone tell that a peer's data is there: the windows
// still hold the message two exchanges ago, or nothing.
int LiveGatherCase(Loopback* shared, const std::vector<Case>& cases,
                   const std::uint64_t* never) {
  constexpr int kExchanges = 6;
  const Region region = MakeRegion(cases);
  LoopbackRank ranks[2] = {LoopbackRank(shared, 0, never),
                           LoopbackRank(shared, 1, never)};
  shared->exchanges += kExchanges;
  hipStream_t stream[2] = {};
  void* own[2] = {};
  std::vector<void*> out[2][kExchanges];
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    CHECK_HIP(hipStreamCreate(&stream[rank]));
    CHECK_HIP(hipMalloc(&own[rank], region.bytes));
    CHECK_HIP(hipMemcpy(own[rank], region.own[rank].data(), region.bytes,
                        hipMemcpyHostToDevice));
    for (auto& exchange : out[rank]) {
      for (const auto& expected : region.expected) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, expected.size()));
        CHECK_HIP(hipMemset(p, 0xA5, expected.size()));
        exchange.push_back(p);
      }
    }
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (int e = 0; e < kExchanges; ++e) {
    for (std::uint32_t step = 0; step < 2; ++step) {
      const std::uint32_t rank = (step + static_cast<std::uint32_t>(e)) % 2;
      std::vector<GatherBlock> blocks;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        blocks.push_back({.out = out[rank][e][i],
                          .rows = cases[i].rows,
                          .cols0 = cases[i].cols0,
                          .cols1 = cases[i].cols1,
                          .element_bytes = cases[i].element});
      }
      std::string error;
      if (!gufo::distributed::QueueGather(ranks[rank], own[rank], blocks,
                                          stream[rank], &error)) {
        std::fprintf(stderr, "QueueGather: %s\n", error.c_str());
        return 1;
      }
    }
    // A window is free again once both ranks are past the exchange after.
    CHECK_HIP(hipStreamSynchronize(stream[0]));
    CHECK_HIP(hipStreamSynchronize(stream[1]));
  }
  std::uint32_t timed_out = 0;
  CHECK_HIP(hipMemcpy(&timed_out, shared->timed_out, sizeof(timed_out),
                      hipMemcpyDeviceToHost));
  if (timed_out != 0) {
    std::fprintf(stderr, "LiveGather: a rank did not see its peer's data\n");
    return 1;
  }
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (const auto& exchange : out[rank]) {
      for (std::size_t i = 0; i < cases.size(); ++i) {
        if (Check("LiveGather", rank, exchange[i], region.expected[i]) != 0) {
          return 1;
        }
        CHECK_HIP(hipFree(exchange[i]));
      }
    }
    CHECK_HIP(hipFree(own[rank]));
    CHECK_HIP(hipStreamDestroy(stream[rank]));
  }
  return 0;
}

// Two started gathers in flight on each rank's communicator: both ranks
// start both, then finish them in order, so every finish reads a staged
// peer window and its own block, untouched since its start.
int StartedPairCase(Loopback* shared, const Case (&cases)[2]) {
  LoopbackRank ranks[2] = {LoopbackRank(shared, 0), LoopbackRank(shared, 1)};
  Region region[2] = {MakeRegion({cases[0]}), MakeRegion({cases[1]})};
  void* own[2][2] = {};
  void* out[2][2] = {};
  gufo::distributed::StartedGather started[2][2];
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (int g = 0; g < 2; ++g) {
      CHECK_HIP(hipMalloc(&own[rank][g], region[g].bytes));
      CHECK_HIP(hipMemcpy(own[rank][g], region[g].own[rank].data(),
                          region[g].bytes, hipMemcpyHostToDevice));
      CHECK_HIP(hipMalloc(&out[rank][g], region[g].expected[0].size()));
      CHECK_HIP(hipMemset(out[rank][g], 0xA5, region[g].expected[0].size()));
    }
  }
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (int g = 0; g < 2; ++g) {
      const GatherBlock block{.out = out[rank][g],
                              .rows = cases[g].rows,
                              .cols0 = cases[g].cols0,
                              .cols1 = cases[g].cols1,
                              .element_bytes = cases[g].element};
      std::string error;
      if (!gufo::distributed::StartGather(ranks[rank], own[rank][g], block,
                                          nullptr, &started[rank][g], &error)) {
        std::fprintf(stderr, "StartGather: %s\n", error.c_str());
        return 1;
      }
    }
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (int g = 0; g < 2; ++g) {
      gufo::distributed::FinishGather(started[rank][g], nullptr);
    }
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (int g = 0; g < 2; ++g) {
      if (Check("StartGather", rank, out[rank][g], region[g].expected[0]) !=
          0) {
        return 1;
      }
      CHECK_HIP(hipFree(own[rank][g]));
      CHECK_HIP(hipFree(out[rank][g]));
    }
  }
  return 0;
}

// Each rank has its columns of all rows and keeps the first `split` of them
// (rank 0) or the rest: it ends up with every column of the rows it keeps.
int CrossGatherCase(Loopback* shared, std::size_t rows, std::size_t split,
                    std::size_t cols0, std::size_t cols1, std::size_t element,
                    std::size_t gap = 0) {
  LoopbackRank ranks[2] = {LoopbackRank(shared, 0), LoopbackRank(shared, 1)};
  const Region region = MakeRegion({{rows, cols0, cols1, element}});
  const std::size_t kept[2] = {split, rows - split};
  const std::size_t line = (cols0 + cols1) * element;
  const std::size_t apart = line + gap * element;
  void* own[2] = {};
  void* out[2] = {};
  gufo::distributed::StartedCross started[2];
  const auto block = [&](std::uint32_t rank, std::uint32_t keeper) {
    return static_cast<const char*>(own[rank]) +
           (keeper == 0 ? 0 : split) * (rank == 0 ? cols0 : cols1) * element;
  };
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    CHECK_HIP(hipMalloc(&own[rank], region.bytes));
    CHECK_HIP(hipMemcpy(own[rank], region.own[rank].data(), region.bytes,
                        hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&out[rank], kept[rank] * apart));
    CHECK_HIP(hipMemset(out[rank], 0x5A, kept[rank] * apart));
    std::string error;
    if (!gufo::distributed::StartCross(
            ranks[rank], block(rank, 1 - rank),
            {.out = out[rank],
             .rows = {kept[1], kept[0]},
             .cols = {cols0, cols1},
             .element_bytes = element,
             .out_stride = gap ? apart / element : 0},
            nullptr, &started[rank], &error)) {
      std::fprintf(stderr, "StartCross: %s\n", error.c_str());
      return 1;
    }
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    gufo::distributed::FinishCross(started[rank], block(rank, rank), nullptr);
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    // What lies between the rows stays as it was.
    std::vector<std::uint8_t> want(kept[rank] * apart, 0x5A);
    for (std::size_t row = 0; row < kept[rank]; ++row) {
      std::copy_n(region.expected[0].begin() +
                      static_cast<std::ptrdiff_t>(
                          ((rank == 0 ? 0 : split) + row) * line),
                  line,
                  want.begin() + static_cast<std::ptrdiff_t>(row * apart));
    }
    if (Check("StartCross", rank, out[rank], want) != 0) {
      return 1;
    }
    CHECK_HIP(hipFree(own[rank]));
    CHECK_HIP(hipFree(out[rank]));
  }
  return 0;
}

// Rows of three arrays computed by one rank each: both ranks end up with
// every row.
int StartedRowsCase(Loopback* shared, std::size_t rows, std::size_t split) {
  constexpr std::size_t kArrays = 3;
  constexpr std::size_t kRowBytes[kArrays] = {2560, 2048, 16};
  LoopbackRank ranks[2] = {LoopbackRank(shared, 0), LoopbackRank(shared, 1)};
  std::vector<std::uint8_t> expected[kArrays];
  gufo::distributed::RowArray arrays[2][kArrays];
  gufo::distributed::StartedRows started[2];
  for (std::size_t a = 0; a < kArrays; ++a) {
    expected[a].resize(rows * kRowBytes[a]);
    for (std::size_t i = 0; i < expected[a].size(); ++i) {
      expected[a][i] =
          Byte(static_cast<int>(a), i / kRowBytes[a], i % kRowBytes[a], 0);
    }
    for (std::size_t rank = 0; rank < 2; ++rank) {
      const std::size_t first = (rank == 0 ? 0 : split) * kRowBytes[a];
      const std::size_t bytes =
          (rank == 0 ? split : rows - split) * kRowBytes[a];
      std::vector<std::uint8_t> own(expected[a].size(), 0xA5);
      std::copy_n(expected[a].begin() + static_cast<std::ptrdiff_t>(first),
                  bytes, own.begin() + static_cast<std::ptrdiff_t>(first));
      void* p = nullptr;
      CHECK_HIP(hipMalloc(&p, own.size()));
      CHECK_HIP(hipMemcpy(p, own.data(), own.size(), hipMemcpyHostToDevice));
      arrays[rank][a] = {.rows = p, .row_bytes = kRowBytes[a]};
    }
  }
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    std::string error;
    if (!gufo::distributed::StartRows(ranks[rank], arrays[rank], rows, split,
                                      nullptr, &started[rank], &error)) {
      std::fprintf(stderr, "StartRows: %s\n", error.c_str());
      return 1;
    }
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (const auto& exchange : started) {
    gufo::distributed::FinishRows(exchange, nullptr);
  }
  CHECK_HIP(hipDeviceSynchronize());
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    for (std::size_t a = 0; a < kArrays; ++a) {
      if (Check("StartRows", rank, arrays[rank][a].rows, expected[a]) != 0) {
        return 1;
      }
      CHECK_HIP(hipFree(arrays[rank][a].rows));
    }
  }
  return 0;
}

int Run() {
  Loopback shared;
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&shared.ready[rank]),
                        sizeof(std::uint64_t)));
    for (int slot = 0; slot < kWindows; ++slot) {
      CHECK_HIP(hipMalloc(&shared.window[rank][slot], kWindowBytes));
      CHECK_HIP(
          hipMalloc(reinterpret_cast<void**>(&shared.arrivals[rank][slot]),
                    sizeof(std::uint32_t)));
      CHECK_HIP(
          hipMemset(shared.arrivals[rank][slot], 0, sizeof(std::uint32_t)));
    }
  }
  CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&shared.timed_out),
                      sizeof(std::uint32_t)));
  CHECK_HIP(hipMemset(shared.timed_out, 0, sizeof(std::uint32_t)));
  CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&shared.arrived),
                          sizeof(std::uint64_t), hipHostMallocMapped));
  *shared.arrived = 1ULL << 62;  // every wait already satisfied

  // The decoder's FFN gather: the shared expert's F32 rows (1280 + 1024)
  // beside the routed FP16 rows (1152 + 1152), then a mixed region of odd
  // widths (each rank's block stays a whole number of floats).
  if (QueueGatherCase(&shared, {{1, 1280, 1024, 4}, {6, 1152, 1152, 2}}) != 0 ||
      QueueGatherCase(&shared, {{3, 6, 4, 2}, {2, 333, 7, 4}, {2, 1, 3, 2}}) !=
          0 ||
      // One launch per exchange: decode's F32 blocks, split unevenly, a block
      // one rank sends alone, and rows that take several workgroups; then one
      // past the size of a single launch.
      QueueGatherCase(&shared, {{1, 2176, 128, 4}, {6, 768, 1536, 4}}) != 0 ||
      QueueGatherCase(&shared, {{1, 2560, 2560, 4}}) != 0 ||
      QueueGatherCase(&shared, {{2, 6144, 0, 4}}) != 0 ||
      QueueGatherCase(&shared, {{3, 0, 333, 4}, {5, 7, 1, 4}}) != 0 ||
      QueueGatherCase(&shared, {{6, 4096, 4096, 4}, {6, 2560, 2560, 4}}) != 0 ||
      QueueGatherCase(&shared, {{1, 64768, 64512, 4}}) != 0 ||
      QueueGatherCase(&shared, {{2, 70000, 70000, 4}}) != 0) {
    return 1;
  }
  if (SumGatherCase(&shared, 1, 2560, 2560) != 0 ||
      SumGatherCase(&shared, 8, 2688, 2432) != 0 ||
      SumGatherCase(&shared, 3, 2556, 2564) != 0 ||
      SumGatherCase(&shared, 5, 4, 12) != 0) {
    return 1;
  }
  // Decode's exchanges, for one row and several, and a rank without columns.
  std::uint64_t* never = nullptr;
  CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&never), sizeof(*never),
                          hipHostMallocMapped | hipHostMallocCoherent));
  *never = 0;
  if (LiveGatherCase(&shared, {{1, 512, 516, 4}}, never) != 0 ||
      LiveGatherCase(&shared,
                     {{1, 2560, 2560, 4}, {1, 1280, 1024, 4}, {1, 8, 20, 4}},
                     never) != 0 ||
      LiveGatherCase(&shared, {{6, 2560, 2560, 4}, {6, 768, 1536, 4}}, never) !=
          0 ||
      LiveGatherCase(&shared, {{3, 0, 332, 4}, {5, 8, 4, 4}}, never) != 0 ||
      LiveGatherCase(&shared, {{12, 4096, 4096, 4}}, never) != 0) {
    return 1;
  }
  CHECK_HIP(hipHostFree(never));
  // A prefill pass's halves in flight together: attention output rows of
  // FP16 o_a, then F32 output rows.
  const Case pair[2] = {{64, 4096, 4096, 2}, {48, 2560, 2560, 4}};
  if (StartedPairCase(&shared, pair) != 0) {
    return 1;
  }
  if (CrossGatherCase(&shared, 64, 32, 2560, 2560, 4) != 0 ||
      CrossGatherCase(&shared, 57, 40, 1024, 2048, 2) != 0 ||
      CrossGatherCase(&shared, 57, 40, 4096, 4096, 2, 64) != 0) {
    return 1;
  }
  // Even and uneven shares, and one rank without rows.
  if (StartedRowsCase(&shared, 256, 128) != 0 ||
      StartedRowsCase(&shared, 77, 50) != 0 ||
      StartedRowsCase(&shared, 9, 9) != 0) {
    return 1;
  }
  std::uint32_t timed_out = 0;
  CHECK_HIP(hipMemcpy(&timed_out, shared.timed_out, sizeof(timed_out),
                      hipMemcpyDeviceToHost));
  if (timed_out != 0) {
    std::fprintf(stderr, "a loopback wait timed out\n");
    return 1;
  }
  return 0;
}

}  // namespace

int main() {
  if (GatherBlockBytes(3, 6, 2) != 48 || GatherBlockBytes(1, 1280, 4) != 5120) {
    std::fprintf(stderr, "GatherBlockBytes rounding differs\n");
    return 1;
  }
  if (Run() != 0) {
    return 1;
  }
  std::printf("tp_queue_gather_test: ok\n");
  return 0;
}

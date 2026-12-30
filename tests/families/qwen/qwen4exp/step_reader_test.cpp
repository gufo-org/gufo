#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace q = gufo::models::qwen4exp::rocm;
namespace {

constexpr std::size_t kMib = std::size_t{1} << 20;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

void Expect(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

/// The reader beside a step played by the host, which sees `progress`.
struct Fixture {
  hipStream_t main{nullptr};
  hipStream_t side{nullptr};
  hipEvent_t fork{nullptr};
  char* weights{nullptr};
  q::StepPlan* device{nullptr};
  q::StepProgress* progress{nullptr};
  std::unique_ptr<q::StepPlan> host{std::make_unique<q::StepPlan>()};

  Fixture() {
    CheckHip(hipStreamCreate(&main), "main stream");
    CheckHip(hipStreamCreate(&side), "side stream");
    CheckHip(hipEventCreate(&fork), "event");
    CheckHip(hipMalloc(&weights, 64 * kMib), "weights");
    CheckHip(hipMalloc(&device, sizeof(*device)), "plan");
    CheckHip(hipMemset(device, 0, sizeof(*device)), "plan");
    CheckHip(hipHostMalloc(&progress, sizeof(*progress), hipHostMallocCoherent),
             "progress");
    *progress = {};
  }
  ~Fixture() {
    (void)hipStreamDestroy(main);
    (void)hipStreamDestroy(side);
    (void)hipEventDestroy(fork);
    (void)hipFree(weights);
    (void)hipFree(device);
    (void)hipHostFree(progress);
  }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;

  /// A launch over 40 MiB, one over a tensor smaller than a chunk and 3 MiB,
  /// and one that counts 8 MiB nobody lists beside experts that read `experts`
  /// bytes. Work on the side stream starts before the last one.
  void Record(std::uint32_t rows, std::size_t experts = 8 * kMib) {
    q::StepReader reader;
    Expect(reader.Begin(host.get(), device, progress, fork, main, side, rows,
                        2 * kMib),
           "Begin failed");
    const q::StepMark first = reader.Stage(true);
    reader.Reads(weights, 40 * kMib);
    const q::StepMark second = reader.Stage();
    reader.Reads(weights + 40 * kMib, 4096);
    reader.Reads(weights + 41 * kMib, 3 * kMib);
    reader.Leave();
    const q::StepMark third = reader.Stage();
    reader.Experts(experts);
    reader.Counts(&progress->skip, 100, 8 * kMib, false);
    reader.Return();
    reader.End();
    Expect(!reader.active() && reader.Stage().at == nullptr,
           "an ended recording still marks launches");
    Expect(first.at == &progress->stage && first.value == 1 &&
               second.value == 3 && third.value == 4,
           "stage numbers");
    CheckHip(hipStreamSynchronize(main), "main");
    CheckHip(hipStreamSynchronize(side), "side");
    CheckHip(
        hipMemcpy(device, host.get(), sizeof(*device), hipMemcpyHostToDevice),
        "plan upload");
  }
  /// One launch over 40 MiB that counts its 640 blocks.
  std::uint32_t* RecordCounted() {
    q::StepReader reader;
    Expect(reader.Begin(host.get(), device, progress, fork, main, side, 1, 0),
           "Begin failed");
    (void)reader.Stage();
    std::uint32_t* const done = reader.Done();
    reader.Reads(weights, 40 * kMib);
    reader.Counts(done, 640, 40 * kMib, true);
    (void)reader.Stage();
    Expect(reader.Done() == done + 1, "launches share a word");
    reader.End();
    Expect(reader.Done() == nullptr, "an ended recording still counts");
    CheckHip(hipStreamSynchronize(main), "main");
    CheckHip(hipStreamSynchronize(side), "side");
    CheckHip(
        hipMemcpy(device, host.get(), sizeof(*device), hipMemcpyHostToDevice),
        "plan upload");
    return done;
  }
  void Start(std::uint32_t stage) {
    *progress = {};
    progress->stage = stage;
  }
  [[nodiscard]] std::uint32_t Chunks() const {
    const auto& last = host->weight[host->weights - 1];
    return last.first + last.chunks;
  }
  [[nodiscard]] bool AllRead() const {
    for (std::uint32_t b = 0; b < q::kStepReaderBlocks; ++b)
      if (progress->next[b] * q::kStepReaderBlocks + b < Chunks())
        return false;
    return true;
  }
};

void Plan(Fixture& f) {
  constexpr std::uint32_t kKib = 1024;
  for (const std::uint32_t rows : {1U, 4U}) {
    for (const std::size_t experts : {8 * kMib, 64 * kMib}) {
      f.Record(rows, experts);
      const auto& p = *f.host;
      Expect(p.weights == 3 && p.weight[0].chunks == 40 * kMib / 8192 &&
                 p.weight[1].chunks == 0 && p.weight[2].at == 40 * kKib + 4 &&
                 p.weight[2].first == p.weight[0].chunks && p.start == 2 * kKib,
             "listed weights");
      Expect(p.stage[1].at == 0 && p.stage[2].at == 40 * kKib &&
                 p.stage[3].at == 40 * kKib && p.stage[4].at == 43 * kKib + 4 &&
                 p.stage[4].units == 100,
             "launch positions");
      // Few expert bytes: read on beside them, nearer. Many: wait for them.
      const bool beside = experts < 64 * kMib;
      Expect(p.stage[4].counted == (beside ? 0 : 8 * kKib) &&
                 p.stage[4].window == (beside ? 16 * kKib : p.window) &&
                 p.stage[3].window == p.window,
             "the reader beside experts");
      // A single row's reader also hands over at the second launch.
      Expect(p.until[0] == 3 && p.until[1] == (rows == 1 ? 3 : UINT32_MAX) &&
                 p.until[2] == UINT32_MAX,
             "parts");
    }
  }
}

void Reads(Fixture& f) {
  f.Record(4);
  // Its last stage has started already: nothing to do.
  f.Start(3);
  q::StepRead(f.device, f.progress, 0, f.side);
  CheckHip(hipStreamSynchronize(f.side), "late part");
  Expect(f.progress->next[0] == 0 && f.progress->off == 0, "a late part read");

  // Behind the first launch's window it waits for the step.
  f.Start(1);
  q::StepRead(f.device, f.progress, 1, f.side);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  Expect(hipStreamQuery(f.side) == hipErrorNotReady,
         "the reader left the step behind");
  __atomic_store_n(&f.progress->stage, 2U, __ATOMIC_RELEASE);
  CheckHip(hipStreamSynchronize(f.side), "whole step");
  Expect(f.AllRead() && f.progress->off == 0, "weights left unread");

  // A part that leaves hands its position to the next one.
  f.Start(1);
  q::StepRead(f.device, f.progress, 0, f.side);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  __atomic_store_n(&f.progress->stage, 3U, __ATOMIC_RELEASE);
  CheckHip(hipStreamSynchronize(f.side), "first part");
  const std::uint32_t next = f.progress->next[0];
  Expect(next != 0 && !f.AllRead() && f.progress->off == 0,
         "the first part's position");
  q::StepRead(f.device, f.progress, 1, f.side);
  CheckHip(hipStreamSynchronize(f.side), "second part");
  Expect(f.AllRead(), "weights left unread by the second part");
}

void Counted(Fixture& f) {
  std::uint32_t* const done = f.RecordCounted();
  f.Start(1);
  q::StepRead(f.device, f.progress, 0, f.side);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  Expect(hipStreamQuery(f.side) == hipErrorNotReady,
         "the reader left the launch behind");
  // The launch moves on without another stage: all but its last blocks.
  __atomic_store_n(done, 600U, __ATOMIC_RELEASE);
  CheckHip(hipStreamSynchronize(f.side), "counted launch");
  Expect(f.AllRead() && f.progress->off == 0,
         "a launch's blocks do not move the reader");
  q::StepReset(f.device, f.progress, f.main);
  CheckHip(hipStreamSynchronize(f.main), "reset");
  Expect(*done == 0, "the reset keeps a launch's blocks");
}

void GivesUp(Fixture& f) {
  f.Record(4);
  for (const std::uint32_t stage : {0U, 1U}) {
    f.Start(stage);
    q::StepRead(f.device, f.progress, 1, f.side);
    CheckHip(hipStreamSynchronize(f.side), "stalled step");
    Expect(f.progress->off == 1 && f.progress->skip == q::kStepReaderPause &&
               !f.AllRead(),
           "a stalled step kept its reader");
  }
  q::StepReset(f.device, f.progress, f.main);
  CheckHip(hipStreamSynchronize(f.main), "reset");
  Expect(f.progress->stage == 0 && f.progress->next[0] == 0 &&
             f.progress->off == 1 &&
             f.progress->skip == q::kStepReaderPause - 1,
         "the pause after giving up");
  q::StepRead(f.device, f.progress, 1, f.side);
  CheckHip(hipStreamSynchronize(f.side), "paused step");
  Expect(f.progress->next[0] == 0, "a paused reader read");
  f.progress->skip = 0;
  q::StepReset(f.device, f.progress, f.main);
  CheckHip(hipStreamSynchronize(f.main), "reset");
  Expect(f.progress->off == 0, "the pause never ends");
}

/// Steps that read slowly, as beside another process, get a smaller window,
/// and fast ones the whole one again.
void Crowded(Fixture& f) {
  f.Record(1);
  // 43 MiB and a 4 KiB tensor, and experts that nobody reads ahead.
  Expect(f.host->kib == 51 * 1024 + 4 && f.host->last == 4, "a step's KiB");
  // The MiB it gets ahead of launch `stage`.
  const auto read = [&](std::uint32_t stage) {
    f.progress->stage = stage;
    q::StepRead(f.device, f.progress, 2, f.side);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    // It says where it got when it leaves.
    __atomic_store_n(&f.progress->off, 1U, __ATOMIC_RELEASE);
    CheckHip(hipStreamSynchronize(f.side), "crowded part");
    std::uint32_t chunks = 0;
    for (const std::uint32_t next : f.progress->next)
      chunks += next;
    return chunks / 128;
  };
  // A step of `kib` that took `ms`, then the next one's start.
  const auto step = [&](std::uint32_t kib, int ms) {
    f.progress->kib = kib;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    q::StepReset(f.device, f.progress, f.main);
    CheckHip(hipStreamSynchronize(f.main), "reset");
  };
  constexpr std::uint32_t kGib = 1024 * 1024;
  f.Start(0);
  step(0, 0);
  Expect(f.progress->crowded == 0 && f.progress->steps == 0 &&
             f.progress->kib == f.host->kib,
         "the first step was judged");
  const std::uint32_t whole = read(1);
  Expect(whole >= 24 && whole <= 28,
         "the whole window: " + std::to_string(whole));
  step(kGib / 64, 10);
  Expect(f.progress->steps == 0, "a pause counts as a step");
  // 1 GiB in at least 10 ms each: 107 GB/s.
  for (std::uint32_t i = 0; i < q::kStepRateSteps; ++i) {
    Expect(f.progress->crowded == 0, "judged too early");
    step(kGib, 10);
  }
  Expect(f.progress->crowded == 1 && f.progress->steps == 0,
         "slow steps kept the whole window");
  const std::uint32_t half = read(1);
  Expect(half >= 10 && half <= 14,
         "the window beside another process: " + std::to_string(half));
  for (std::uint32_t i = 0; i < q::kStepRateSteps; ++i)
    step(64 * kGib, 0);
  Expect(f.progress->crowded == 0, "fast steps kept the small window");

  // A step's last launch, with 20 MiB of the next step behind it.
  q::StepReader reader;
  Expect(reader.Begin(f.host.get(), f.device, f.progress, f.fork, f.main,
                      f.side, 4, 0),
         "Begin failed");
  (void)reader.Stage();
  reader.Reads(f.weights, 20 * kMib);
  reader.End();
  CheckHip(hipStreamSynchronize(f.main), "main");
  CheckHip(hipStreamSynchronize(f.side), "side");
  CheckHip(hipMemcpy(f.device, f.host.get(), sizeof(*f.device),
                     hipMemcpyHostToDevice),
           "plan upload");
  f.Start(1);
  f.progress->crowded = 1;
  q::StepRead(f.device, f.progress, 0, f.side);
  CheckHip(hipStreamSynchronize(f.side), "last launch");
  Expect(f.AllRead() && f.progress->off == 0,
         "the small window never reached the step's last weights");
}

}  // namespace

int main() {
  try {
    Fixture fixture;
    Plan(fixture);
    Reads(fixture);
    Counted(fixture);
    GivesUp(fixture);
    Crowded(fixture);
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: the step reader follows, hands over and gives up\n";
  return 0;
}

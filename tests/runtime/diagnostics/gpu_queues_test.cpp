#include "src/runtime/diagnostics/gpu_queues.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

/// Mirrors the KFD layout: one directory per process, one per queue, each with
/// a `type` file holding a bare digit and no trailing newline.
class FakeKfd {
public:
  FakeKfd()
      : root_(std::filesystem::temp_directory_path() /
              ("gufo-queues-" + std::to_string(gufo::platform::ProcessId()))) {
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(proc_root());
  }

  ~FakeKfd() { std::filesystem::remove_all(root_); }

  FakeKfd(const FakeKfd&) = delete;
  FakeKfd& operator=(const FakeKfd&) = delete;

  void AddTopologyNode(int node, std::uint32_t gpu_id,
                       std::uint32_t simd_count) {
    const auto dir = root_ / "class" / "kfd" / "kfd" / "topology" / "nodes" /
                     std::to_string(node);
    std::filesystem::create_directories(dir);
    {
      std::ofstream id(dir / "gpu_id", std::ios::binary);
      id << gpu_id << '\n';
    }
    {
      std::ofstream props(dir / "properties", std::ios::binary);
      props << "unique_id 18446744073709551615\n"
            << "simd_count " << simd_count << '\n';
    }
  }

  void AddProcess(int pid, int compute, int sdma, std::uint32_t gpuid = 0) {
    const auto queues = proc_root() / std::to_string(pid) / "queues";
    std::filesystem::create_directories(queues);
    int index = 0;
    while (std::filesystem::exists(queues / std::to_string(index))) {
      ++index;
    }
    for (int i = 0; i < compute; ++i, ++index) {
      Write(queues / std::to_string(index), "0", gpuid);
    }
    for (int i = 0; i < sdma; ++i, ++index) {
      Write(queues / std::to_string(index), "1", gpuid);
    }
  }

  [[nodiscard]] const std::filesystem::path& sys_root() const { return root_; }

private:
  [[nodiscard]] std::filesystem::path proc_root() const {
    return root_ / "class" / "kfd" / "kfd" / "proc";
  }

  static void Write(const std::filesystem::path& queue, std::string_view type,
                    std::uint32_t gpuid = 0) {
    std::filesystem::create_directories(queue);
    std::ofstream file(queue / "type", std::ios::binary);
    file << type;
    if (gpuid != 0) {
      std::ofstream id(queue / "gpuid", std::ios::binary);
      id << gpuid;
    }
  }

  std::filesystem::path root_;
};

using gufo::diagnostics::kComputeQueueBudget;
using gufo::diagnostics::PlanQueues;
using gufo::diagnostics::QueryQueueCensus;
using gufo::diagnostics::QueueCensus;
using gufo::diagnostics::QueueProfile;

void CensusCountsComputeQueuesAcrossProcesses() {
  FakeKfd kfd;
  kfd.AddProcess(101, 5, 1);
  kfd.AddProcess(202, 2, 1);
  const auto census = QueryQueueCensus(kfd.sys_root());
  Expect(census.compute_queues == 7, "compute queues across processes");
  Expect(census.sdma_queues == 2, "SDMA queues counted apart from compute");
  Expect(census.processes == 2, "processes holding queues");
}

void CensusIsEmptyWithoutKfd() {
  const auto census =
      QueryQueueCensus(std::filesystem::temp_directory_path() / "gufo-absent");
  Expect(census.compute_queues == 0, "absent KFD reports no queues");
  Expect(census.processes == 0, "absent KFD reports no processes");
}

void ProfilesPickTheirMeasuredCap() {
  const QueueCensus empty;
  const auto text = PlanQueues(QueueProfile::kText, empty, nullptr);
  Expect(text.cap == 2, "text server asks for two queues");
  Expect(text.expected_queues == 3, "text server resolves to three queues");
  Expect(!text.exceeds_budget, "text server fits an empty device");

  const auto audio = PlanQueues(QueueProfile::kAudio, empty, nullptr);
  Expect(audio.cap == 1, "audio server asks for one queue");
  Expect(audio.expected_queues == 2, "audio server resolves to two queues");
}

void UnmeasuredProfileKeepsTheRuntimeDefault() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kUnmeasured, empty, nullptr);
  Expect(plan.cap == 0, "unmeasured modality leaves the variable unset");
  Expect(!plan.exceeds_budget, "unmeasured modality fits an empty device");
}

void UnmeasuredProfileIsClampedWhenRoomIsShort() {
  QueueCensus busy;
  busy.compute_queues = 5;
  const auto plan = PlanQueues(QueueProfile::kUnmeasured, busy, nullptr);
  Expect(plan.cap == 2, "unmeasured modality clamps into the free slots");
  Expect(plan.observed_queues + plan.expected_queues <= kComputeQueueBudget,
         "clamped unmeasured modality stays inside the budget");
}

void CapsClampDownToFreeSlots() {
  QueueCensus busy;
  busy.compute_queues = 5;  // a resident text server
  const auto audio = PlanQueues(QueueProfile::kAudio, busy, nullptr);
  Expect(audio.cap == 1, "audio server keeps its cap when it already fits");
  Expect(!audio.exceeds_budget, "audio server fits beside a text server");

  QueueCensus tight;
  tight.compute_queues = 6;
  const auto text = PlanQueues(QueueProfile::kText, tight, nullptr);
  Expect(text.cap == 1, "text server clamps down to the free slots");
  Expect(text.expected_queues == 2, "clamped text server takes the floor");
  Expect(!text.exceeds_budget, "clamped text server still fits");
}

void CapsAreNeverRaisedToFillFreeSlots() {
  const QueueCensus empty;
  const auto audio = PlanQueues(QueueProfile::kAudio, empty, nullptr);
  Expect(audio.cap == 1,
         "an empty device does not raise the audio cap, so throughput does not"
         " depend on start order");
}

void FullDeviceWarnsInsteadOfRefusing() {
  QueueCensus full;
  full.compute_queues = kComputeQueueBudget;
  const auto plan = PlanQueues(QueueProfile::kAudio, full, nullptr);
  Expect(plan.cap == 1, "a full device still yields a usable cap");
  Expect(plan.expected_queues == 2, "the floor is two queues per process");
  Expect(plan.exceeds_budget, "a full device reports budget pressure");
}

void OperatorValueIsNeverOverridden() {
  QueueCensus busy;
  busy.compute_queues = 3;
  const auto plan = PlanQueues(QueueProfile::kText, busy, "4");
  Expect(plan.operator_supplied, "an operator setting is reported");
  Expect(plan.cap == 0, "an operator setting is left in place");
  Expect(plan.operator_cap == 4, "the operator's value is parsed");
  Expect(!plan.may_exceed_budget, "three queues plus five still fits");

  QueueCensus full;
  full.compute_queues = 7;
  const auto pressured = PlanQueues(QueueProfile::kText, full, "4");
  Expect(pressured.operator_supplied, "an operator setting is still reported");
  Expect(pressured.exceeds_budget,
         "budget pressure is reported even when the operator chose the cap");
}

/// The case the floor alone misses: five resident queues plus an operator cap
/// of four lands at nine, while five plus the two-queue floor is only seven.
void OperatorValuePastTheBudgetIsWarned() {
  QueueCensus busy;
  busy.compute_queues = 5;
  const auto plan = PlanQueues(QueueProfile::kAudio, busy, "4");
  Expect(plan.operator_cap == 4, "the operator's value is parsed");
  Expect(plan.expected_queues == 5,
         "a cap of four bounds five resident queues");
  Expect(!plan.exceeds_budget,
         "the floor alone would fit, so the certain check stays quiet");
  Expect(plan.may_exceed_budget,
         "the operator's own cap does not fit and is warned about");

  const auto line = gufo::diagnostics::DescribeQueuePressure(plan);
  Expect(line.find("adds_up_to=5") != std::string::npos,
         "the warning carries the upper bound that does not fit");
  Expect(line.find("cap=operator:4") != std::string::npos,
         "the warning names the operator's cap");
}

void UnparseableOperatorValueFallsBackToTheFloor() {
  QueueCensus busy;
  busy.compute_queues = 5;
  const auto plan = PlanQueues(QueueProfile::kAudio, busy, "yes");
  Expect(plan.operator_supplied, "a non-numeric value is still an override");
  Expect(plan.operator_cap == 0, "a non-numeric value parses to nothing");
  Expect(plan.expected_queues == 2, "only the floor can be reasoned about");
  Expect(!plan.may_exceed_budget, "the floor fits beside five queues");

  const auto line = gufo::diagnostics::DescribeQueuePlan("tts", plan);
  Expect(line.find("expected_max=unknown") != std::string::npos,
         "an unparseable value bounds nothing");
}

void ChosenCapsNeverWarnWhileTheyFit() {
  QueueCensus busy;
  busy.compute_queues = 5;
  const auto plan = PlanQueues(QueueProfile::kAudio, busy, nullptr);
  Expect(!plan.may_exceed_budget,
         "a cap this process chose always fits, so it never warns");
  Expect(plan.exceeds_budget == plan.may_exceed_budget,
         "both checks agree for a cap this process chose");
}

void EmptyOperatorValueIsIgnored() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kText, empty, "");
  Expect(!plan.operator_supplied, "an empty value is not an operator setting");
  Expect(plan.cap == 2, "an empty value falls back to the measured cap");
  Expect(gufo::platform::SetEnv("GPU_MAX_HW_QUEUES", ""), "set empty cap");
  gufo::diagnostics::ApplyQueuePlan(plan);
  const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
  Expect(cap && std::string_view(cap) == "2", "export the planned cap");
  gufo::platform::UnsetEnv("GPU_MAX_HW_QUEUES");
}

void PlanIsDescribedForTheLog() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kText, empty, nullptr);
  const auto line = gufo::diagnostics::DescribeQueuePlan("llm", plan);
  Expect(line.find("event=queue_budget") != std::string::npos,
         "log line carries the event name");
  Expect(line.find("kind=llm") != std::string::npos, "log line carries a kind");
  Expect(line.find("cap=2") != std::string::npos, "log line carries the cap");
  Expect(line.find("expected_max=3") != std::string::npos,
         "log line carries the resident count");
}

void OperatorPlanDoesNotPredictAQueueCount() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kText, empty, "4");
  const auto line = gufo::diagnostics::DescribeQueuePlan("llm", plan);
  Expect(line.find("cap=operator:4") != std::string::npos,
         "an operator setting is named in the log with its value");
  Expect(line.find("expected_max=5") != std::string::npos,
         "the operator's value bounds the resident count");
}

void ProviderCapReplacesTheProfileCap() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kAudio, empty, nullptr, 2);
  Expect(plan.cap == 2, "provider asks for two queues");
  Expect(plan.expected_queues == 3, "provider cap resolves to three queues");
  Expect(!plan.may_exceed_budget, "provider cap fits an empty device");

  const auto undeclared = PlanQueues(QueueProfile::kAudio, empty, nullptr, 0);
  Expect(undeclared.cap == 1, "providers that declare nothing keep one queue");
}

void ProviderCapIsClampedToFreeSlots() {
  QueueCensus tight;
  tight.compute_queues = 6;
  const auto plan = PlanQueues(QueueProfile::kAudio, tight, nullptr, 2);
  Expect(plan.cap == 1, "provider cap clamps down to the free slots");
  Expect(!plan.exceeds_budget, "clamped provider cap still fits");
}

void OperatorValueOverridesProviderCap() {
  const QueueCensus empty;
  const auto plan = PlanQueues(QueueProfile::kAudio, empty, "1", 2);
  Expect(plan.operator_supplied, "operator value wins over the provider");
  Expect(plan.cap == 0, "operator plan leaves the variable to the operator");
  Expect(plan.operator_cap == 1, "operator value is kept");
}

class ScopedEnv {
public:
  explicit ScopedEnv(std::string name) : name_(std::move(name)) {
    if (const char* value = std::getenv(name_.c_str()); value != nullptr) {
      previous_ = value;
    }
  }

  ~ScopedEnv() {
    if (previous_.has_value()) {
      (void)gufo::platform::SetEnv(name_, *previous_);
    } else {
      gufo::platform::UnsetEnv(name_);
    }
  }

  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
  std::string name_;
  std::optional<std::string> previous_;
};

void DualGpuTopologyResolvesVisibleIds() {
  FakeKfd kfd;
  kfd.AddTopologyNode(0, 0, 0);
  // Non-compute node (e.g. NPU / media / bridge with gpu_id != 0, simd == 0).
  kfd.AddTopologyNode(1, 99999, 0);
  kfd.AddTopologyNode(2, 17795, 168);
  kfd.AddTopologyNode(3, 30078, 80);

  const auto rocr1 =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "1", nullptr);
  Expect(rocr1.size() == 1 && rocr1[0] == 30078,
         "ROCR_VISIBLE_DEVICES=1 -> 30078 (skips simd_count==0 node)");

  const auto rocr0 =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "0", nullptr);
  Expect(rocr0.size() == 1 && rocr0[0] == 17795,
         "ROCR_VISIBLE_DEVICES=0 -> 17795");

  const auto reordered =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), nullptr, "1,0");
  Expect(
      reordered.size() == 2 && reordered[0] == 30078 && reordered[1] == 17795,
      "HIP_VISIBLE_DEVICES=1,0 keeps requested order");

  const auto unpinned =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), nullptr, nullptr);
  Expect(unpinned.size() == 2 && unpinned[0] == 17795 && unpinned[1] == 30078,
         "unpinned lists all compute GPUs in node order");

  const auto stacked =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "1", "0");
  Expect(stacked.size() == 1 && stacked[0] == 30078, "ROCR=1 + HIP=0 -> 30078");

  const auto dedup_oob =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "1,1", "1");
  Expect(dedup_oob.empty(),
         "ROCR=1,1 deduplicates before HIP pass so HIP=1 is out of range");

  const auto dedup_ok =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "1,1", "0");
  Expect(dedup_ok.size() == 1 && dedup_ok[0] == 30078,
         "ROCR=1,1 + HIP=0 -> 30078");

  const auto bad =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "9", nullptr);
  Expect(bad.empty(), "invalid ordinal falls back to empty (unfiltered)");

  const auto neg =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), nullptr, "-1");
  Expect(neg.empty(), "HIP_VISIBLE_DEVICES=-1 falls back to empty");

  const auto leading_comma =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), ",1", nullptr);
  Expect(leading_comma.empty(), "leading empty comma token falls back");

  const auto double_comma =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "0,,1", nullptr);
  Expect(double_comma.empty(), "middle empty comma token falls back");

  const auto trailing_comma =
      gufo::diagnostics::ResolveVisibleGpuIds(kfd.sys_root(), "1,", nullptr);
  Expect(trailing_comma.empty(), "trailing empty comma token falls back");
}

void CensusFiltersQueuesByTargetGpuId() {
  ScopedEnv restore_rocr("ROCR_VISIBLE_DEVICES");
  ScopedEnv restore_hip("HIP_VISIBLE_DEVICES");
  ScopedEnv restore_cuda("CUDA_VISIBLE_DEVICES");

  FakeKfd kfd;
  kfd.AddTopologyNode(0, 0, 0);
  kfd.AddTopologyNode(1, 99999, 0);
  kfd.AddTopologyNode(2, 17795, 168);
  kfd.AddTopologyNode(3, 30078, 80);
  kfd.AddProcess(101, 5, 1, 17795);
  kfd.AddProcess(202, 5, 1, 17795);

  const auto gpu1_empty =
      QueryQueueCensus(kfd.sys_root(), std::array<std::uint32_t, 1>{30078});
  Expect(gpu1_empty.compute_queues == 0, "other GPU compute queues ignored");
  Expect(gpu1_empty.sdma_queues == 0, "other GPU SDMA queues ignored");
  Expect(gpu1_empty.processes == 0, "other GPU processes ignored");

  // Single PID holding queues on both GPUs plus a queue without gpuid.
  kfd.AddProcess(303, 3, 1, 30078);
  kfd.AddProcess(303, 4, 0, 17795);
  kfd.AddProcess(404, 1, 0, 0);

  const auto gpu1 =
      QueryQueueCensus(kfd.sys_root(), std::array<std::uint32_t, 1>{30078});
  Expect(gpu1.compute_queues == 4,
         "gpu1 counts its own queues plus unattributed fallback queues");
  Expect(gpu1.sdma_queues == 1, "gpu1 counts only its own SDMA queues");
  Expect(gpu1.processes == 2, "gpu1 counts both matching processes");

  const auto gpu0 =
      QueryQueueCensus(kfd.sys_root(), std::array<std::uint32_t, 1>{17795});
  Expect(gpu0.compute_queues == 15,
         "gpu0 counts its own 14 queues plus 1 unattributed fallback queue");
  Expect(gpu0.processes == 4, "gpu0 counts all 4 matching processes");

  // Multi-GPU selector list ("1,0") budgets against the first visible GPU only.
  gufo::platform::UnsetEnv("ROCR_VISIBLE_DEVICES");
  gufo::platform::UnsetEnv("CUDA_VISIBLE_DEVICES");
  Expect(gufo::platform::SetEnv("HIP_VISIBLE_DEVICES", "1,0"),
         "set HIP_VISIBLE_DEVICES=1,0");
  const auto env_gpu1 = QueryQueueCensus(kfd.sys_root());
  Expect(env_gpu1.compute_queues == 4,
         "multi-device list counts only the first visible GPU (HIP device 0)");

  // ROCR_VISIBLE_DEVICES=1 selects gpu1 via 1-arg QueryQueueCensus.
  gufo::platform::UnsetEnv("HIP_VISIBLE_DEVICES");
  Expect(gufo::platform::SetEnv("ROCR_VISIBLE_DEVICES", "1"),
         "set ROCR_VISIBLE_DEVICES=1");
  const auto rocr_env_gpu1 = QueryQueueCensus(kfd.sys_root());
  Expect(rocr_env_gpu1.compute_queues == 4,
         "ROCR_VISIBLE_DEVICES=1 filters census to gpu1");

  // CUDA_VISIBLE_DEVICES fallback when HIP_VISIBLE_DEVICES is unset.
  gufo::platform::UnsetEnv("ROCR_VISIBLE_DEVICES");
  Expect(gufo::platform::SetEnv("CUDA_VISIBLE_DEVICES", "1"),
         "set CUDA_VISIBLE_DEVICES=1");
  const auto cuda_env_gpu1 = QueryQueueCensus(kfd.sys_root());
  Expect(cuda_env_gpu1.compute_queues == 4,
         "CUDA_VISIBLE_DEVICES=1 fallback filters census to gpu1");

  // Explicit HIP_VISIBLE_DEVICES takes precedence over CUDA_VISIBLE_DEVICES.
  Expect(gufo::platform::SetEnv("HIP_VISIBLE_DEVICES", "0"),
         "set HIP_VISIBLE_DEVICES=0");
  const auto hip_wins_gpu0 = QueryQueueCensus(kfd.sys_root());
  Expect(hip_wins_gpu0.compute_queues == 15,
         "HIP_VISIBLE_DEVICES takes precedence over CUDA_VISIBLE_DEVICES");

  // HIP_VISIBLE_DEVICES=-1 (NPU-only mode) falls back to unfiltered census.
  Expect(gufo::platform::SetEnv("HIP_VISIBLE_DEVICES", "-1"),
         "set HIP_VISIBLE_DEVICES=-1");
  const auto hip_neg1 = QueryQueueCensus(kfd.sys_root());
  Expect(hip_neg1.compute_queues == 18,
         "HIP_VISIBLE_DEVICES=-1 falls back to counting all compute queues");
}

}  // namespace

int main() {
  CensusCountsComputeQueuesAcrossProcesses();
  CensusIsEmptyWithoutKfd();
  DualGpuTopologyResolvesVisibleIds();
  CensusFiltersQueuesByTargetGpuId();
  ProfilesPickTheirMeasuredCap();
  UnmeasuredProfileKeepsTheRuntimeDefault();
  UnmeasuredProfileIsClampedWhenRoomIsShort();
  CapsClampDownToFreeSlots();
  CapsAreNeverRaisedToFillFreeSlots();
  FullDeviceWarnsInsteadOfRefusing();
  OperatorValueIsNeverOverridden();
  OperatorValuePastTheBudgetIsWarned();
  UnparseableOperatorValueFallsBackToTheFloor();
  ChosenCapsNeverWarnWhileTheyFit();
  EmptyOperatorValueIsIgnored();
  PlanIsDescribedForTheLog();
  OperatorPlanDoesNotPredictAQueueCount();
  ProviderCapReplacesTheProfileCap();
  ProviderCapIsClampedToFreeSlots();
  OperatorValueOverridesProviderCap();
  std::cout << "gpu_queues_test: all checks passed\n";
  return 0;
}

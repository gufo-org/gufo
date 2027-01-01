#include "src/runtime/diagnostics/gpu_queues.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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

  /// A topology node as KFD lists it: a CPU has gpu_id 0 and version 0.
  void AddNode(int node, std::uint32_t gpu_id, std::uint32_t gfx_version) {
    const auto dir = root_ / "class" / "kfd" / "kfd" / "topology" / "nodes" /
                     std::to_string(node);
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "gpu_id") << gpu_id << '\n';
    std::ofstream(dir / "properties")
        << "cpu_cores_count 0\nsimd_count 80\ngfx_target_version "
        << gfx_version << "\nunique_id 18446744073709551615\n";
  }

  /// A `gpu_id` of 0 leaves the queues without a `gpuid` file.
  void AddProcess(int pid, int compute, int sdma, std::uint32_t gpu_id = 0) {
    const auto queues = proc_root() / std::to_string(pid) / "queues";
    std::filesystem::create_directories(queues);
    int index = 0;
    for (int i = 0; i < compute; ++i, ++index) {
      Write(queues / std::to_string(index), "0", gpu_id);
    }
    for (int i = 0; i < sdma; ++i, ++index) {
      Write(queues / std::to_string(index), "1", gpu_id);
    }
  }

  [[nodiscard]] const std::filesystem::path& sys_root() const { return root_; }

private:
  [[nodiscard]] std::filesystem::path proc_root() const {
    return root_ / "class" / "kfd" / "kfd" / "proc";
  }

  static void Write(const std::filesystem::path& queue, std::string_view type,
                    std::uint32_t gpu_id) {
    std::filesystem::create_directories(queue);
    std::ofstream file(queue / "type", std::ios::binary);
    file << type;
    if (gpu_id != 0) {
      std::ofstream(queue / "gpuid", std::ios::binary) << gpu_id;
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

constexpr std::string_view kTargets = "gfx1150,gfx1151";

void CensusSkipsGpusTheBuildCannotUse() {
  FakeKfd kfd;
  kfd.AddNode(0, 0, 0);
  kfd.AddNode(1, 17795, 110000);
  kfd.AddNode(2, 30078, 110501);
  kfd.AddProcess(101, 6, 1, 17795);
  kfd.AddProcess(202, 3, 1, 30078);
  kfd.AddProcess(303, 1, 0);

  const auto census = QueryQueueCensus(kfd.sys_root(), kTargets);
  Expect(census.compute_queues == 4,
         "queues on the gfx1100 GPU are left out, one without a gpuid is not");
  Expect(census.sdma_queues == 1, "SDMA queues follow the same rule");
  Expect(census.processes == 2, "a process only on the other GPU is left out");
}

/// Two GPUs with six and three queues; returns how many the census counts.
std::uint32_t CountWithVersions(std::uint32_t first, std::uint32_t second,
                                std::string_view targets = kTargets) {
  FakeKfd kfd;
  kfd.AddNode(1, 17795, first);
  kfd.AddNode(2, 30078, second);
  kfd.AddProcess(101, 6, 0, 17795);
  kfd.AddProcess(202, 3, 0, 30078);
  return targets.empty()
             ? QueryQueueCensus(kfd.sys_root()).compute_queues
             : QueryQueueCensus(kfd.sys_root(), targets).compute_queues;
}

void CensusFollowsTheBuildTargets() {
  Expect(CountWithVersions(110000, 110500) == 3, "gfx1150 is in the list");
  Expect(CountWithVersions(110000, 110500, "gfx1151") == 9,
         "without a supported GPU every queue is counted");
  Expect(CountWithVersions(0, 110501) == 9,
         "a GPU without a version is counted");
  Expect(CountWithVersions(110003, 110501, "gfx1103,gfx1151") == 9,
         "both GPUs are counted when the build supports both");
  Expect(CountWithVersions(90010, 110501, "gfx90a") == 6,
         "the stepping is a hexadecimal digit");
  // A build has kernels for gfx1150, gfx1151 or both.
  Expect(CountWithVersions(110000, 110500, {}) == 3 ||
             CountWithVersions(110000, 110501, {}) == 3,
         "the default targets are those of the build");
}

/// Which GPU is HIP device 0 depends on more than the topology and the
/// variables, so neither may hide queues of the GPU in use: the second one.
void CensusKeepsQueuesWhateverIsVisible() {
  ScopedEnv restore_rocr("ROCR_VISIBLE_DEVICES");
  ScopedEnv restore_hip("HIP_VISIBLE_DEVICES");
  ScopedEnv restore_cuda("CUDA_VISIBLE_DEVICES");
  struct Case {
    std::uint32_t other_version;
    const char* rocr;
    const char* hip;
    const char* cuda;
    std::string_view message;
  };
  for (const auto& test : {
           Case{110000, "1", nullptr, nullptr, "selected by index"},
           Case{110000, nullptr, "", "1", "HIP reads CUDA's when its is empty"},
           Case{110000, nullptr, nullptr, nullptr,
                "a container with the render node of the second GPU only"},
           Case{110000, "0", nullptr, nullptr,
                "the same container with an index"},
           Case{80003, nullptr, nullptr, nullptr,
                "ROCr skips an old first GPU"},
           Case{80003, nullptr, "0", nullptr,
                "HIP's index does not count the skipped GPU"},
       }) {
    const auto set = [](const char* name, const char* value) {
      if (value == nullptr) {
        gufo::platform::UnsetEnv(name);
      } else {
        Expect(gufo::platform::SetEnv(name, value), "set a variable");
      }
    };
    set("ROCR_VISIBLE_DEVICES", test.rocr);
    set("HIP_VISIBLE_DEVICES", test.hip);
    set("CUDA_VISIBLE_DEVICES", test.cuda);
    FakeKfd kfd;
    kfd.AddNode(1, 17795, test.other_version);
    kfd.AddNode(2, 30078, 110501);
    kfd.AddProcess(101, 1, 0, 17795);
    kfd.AddProcess(202, 7, 0, 30078);
    Expect(QueryQueueCensus(kfd.sys_root(), kTargets).compute_queues == 7,
           test.message);
  }
}

}  // namespace

int main() {
  CensusCountsComputeQueuesAcrossProcesses();
  CensusIsEmptyWithoutKfd();
  CensusSkipsGpusTheBuildCannotUse();
  CensusFollowsTheBuildTargets();
  CensusKeepsQueuesWhateverIsVisible();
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

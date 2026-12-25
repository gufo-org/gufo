#include "src/runtime/diagnostics/gpu_queues.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/platform/os/env.hpp"

namespace gufo::diagnostics {
namespace {

constexpr const char* kQueueCapEnvironment = "GPU_MAX_HW_QUEUES";

/// KFD writes a bare "0" or "1" with no trailing newline, so the file is read
/// whole and trimmed rather than parsed a line at a time.
std::string ReadTrimmed(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  std::string value((std::istreambuf_iterator<char>(file)),
                    std::istreambuf_iterator<char>());
  while (!value.empty() && (value.back() == '\n' || value.back() == '\r' ||
                            value.back() == ' ')) {
    value.pop_back();
  }
  return value;
}

std::uint32_t PreferredCap(QueueProfile profile) {
  switch (profile) {
    case QueueProfile::kText:
      return 2;
    case QueueProfile::kAudio:
      return 1;
    case QueueProfile::kUnmeasured:
      return 0;
  }
  return 0;
}

std::optional<std::uint32_t> ParseU32(std::string_view text) noexcept {
  if (text.empty()) {
    return std::nullopt;
  }
  std::uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

struct TopologyGpu {
  std::uint32_t node{0};
  std::uint32_t gpu_id{0};
};

std::vector<TopologyGpu> ReadTopologyGpus(
    const std::filesystem::path& sys_root) {
  std::vector<TopologyGpu> gpus;
  const auto nodes_root =
      sys_root / "class" / "kfd" / "kfd" / "topology" / "nodes";
  std::error_code error;
  if (!std::filesystem::is_directory(nodes_root, error)) {
    return gpus;
  }
  for (const auto& entry : std::filesystem::directory_iterator(
           nodes_root,
           std::filesystem::directory_options::skip_permission_denied, error)) {
    const auto node = ParseU32(entry.path().filename().string());
    if (!node.has_value()) {
      continue;
    }
    const auto gpu_id = ParseU32(ReadTrimmed(entry.path() / "gpu_id"));
    if (!gpu_id.has_value() || *gpu_id == 0) {
      continue;
    }
    std::ifstream props(entry.path() / "properties", std::ios::binary);
    if (!props) {
      continue;
    }
    constexpr std::string_view kSimdCountPrefix = "simd_count ";
    std::uint32_t simd_count = 0;
    std::string line;
    while (std::getline(props, line)) {
      std::string_view view(line);
      if (!view.empty() && view.back() == '\r') {
        view.remove_suffix(1);
      }
      if (!view.starts_with(kSimdCountPrefix)) {
        continue;
      }
      view.remove_prefix(kSimdCountPrefix.size());
      while (!view.empty() && (view.front() == ' ' || view.front() == '\t')) {
        view.remove_prefix(1);
      }
      while (!view.empty() && (view.back() == ' ' || view.back() == '\t')) {
        view.remove_suffix(1);
      }
      if (const auto val = ParseU32(view); val.has_value()) {
        simd_count = *val;
      }
      break;
    }
    if (simd_count == 0) {
      continue;
    }
    gpus.push_back(TopologyGpu{
        .node = *node,
        .gpu_id = *gpu_id,
    });
  }
  std::sort(gpus.begin(), gpus.end(),
            [](const TopologyGpu& a, const TopologyGpu& b) {
              return a.node < b.node;
            });
  return gpus;
}

std::optional<std::vector<TopologyGpu>> FilterByOrdinals(
    const std::vector<TopologyGpu>& input, std::string_view spec) {
  // Non-numeric selectors (e.g. UUIDs such as GPU-...) and malformed lists
  // conservatively return std::nullopt so callers fall back to unfiltered.
  std::vector<TopologyGpu> selected;
  std::size_t pos = 0;
  while (pos <= spec.size()) {
    const auto comma = spec.find(',', pos);
    auto token = comma == std::string_view::npos
                     ? spec.substr(pos)
                     : spec.substr(pos, comma - pos);
    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) {
      token.remove_prefix(1);
    }
    while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) {
      token.remove_suffix(1);
    }
    if (token.empty()) {
      return std::nullopt;
    }
    const auto ordinal = ParseU32(token);
    if (!ordinal.has_value() || *ordinal >= input.size()) {
      return std::nullopt;
    }
    const auto& gpu = input[*ordinal];
    const bool already_selected = std::any_of(
        selected.begin(), selected.end(), [&](const TopologyGpu& existing) {
          return existing.gpu_id == gpu.gpu_id;
        });
    if (!already_selected) {
      selected.push_back(gpu);
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return selected;
}

bool ContainsGpuId(std::span<const std::uint32_t> ids,
                   std::uint32_t target) noexcept {
  for (const auto id : ids) {
    if (id == target) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::vector<std::uint32_t> ResolveVisibleGpuIds(
    const std::filesystem::path& sys_root, const char* rocr_visible_devices,
    const char* hip_visible_devices) {
  auto visible = ReadTopologyGpus(sys_root);
  if (visible.empty()) {
    return {};
  }

  const bool has_rocr =
      rocr_visible_devices != nullptr && *rocr_visible_devices != '\0';
  const bool has_hip =
      hip_visible_devices != nullptr && *hip_visible_devices != '\0';

  if (has_rocr) {
    auto filtered = FilterByOrdinals(visible, rocr_visible_devices);
    if (!filtered.has_value() || filtered->empty()) {
      return {};
    }
    visible = std::move(*filtered);
  }
  if (has_hip) {
    auto filtered = FilterByOrdinals(visible, hip_visible_devices);
    if (!filtered.has_value() || filtered->empty()) {
      return {};
    }
    visible = std::move(*filtered);
  }

  std::vector<std::uint32_t> ids;
  ids.reserve(visible.size());
  for (const auto& gpu : visible) {
    if (!ContainsGpuId(ids, gpu.gpu_id)) {
      ids.push_back(gpu.gpu_id);
    }
  }
  return ids;
}

QueueCensus QueryQueueCensus(const std::filesystem::path& sys_root,
                             std::span<const std::uint32_t> target_gpu_ids) {
  QueueCensus census;
  const auto root = sys_root / "class" / "kfd" / "kfd" / "proc";
  std::error_code error;
  if (!std::filesystem::is_directory(root, error)) {
    return census;
  }
  for (const auto& process : std::filesystem::directory_iterator(
           root, std::filesystem::directory_options::skip_permission_denied,
           error)) {
    const auto queues = process.path() / "queues";
    if (!std::filesystem::is_directory(queues, error)) {
      continue;
    }
    bool counted = false;
    for (const auto& queue : std::filesystem::directory_iterator(
             queues, std::filesystem::directory_options::skip_permission_denied,
             error)) {
      if (!target_gpu_ids.empty()) {
        const auto gpuid_str = ReadTrimmed(queue.path() / "gpuid");
        if (!gpuid_str.empty()) {
          const auto gpuid = ParseU32(gpuid_str);
          if (gpuid.has_value() && !ContainsGpuId(target_gpu_ids, *gpuid)) {
            continue;
          }
        }
      }
      const auto type = ReadTrimmed(queue.path() / "type");
      if (type == "0") {
        ++census.compute_queues;
        counted = true;
      } else if (type == "1") {
        ++census.sdma_queues;
        counted = true;
      }
    }
    if (counted) {
      ++census.processes;
    }
  }
  return census;
}

QueueCensus QueryQueueCensus(const std::filesystem::path& sys_root) {
  const char* hip_visible = std::getenv("HIP_VISIBLE_DEVICES");
  if (hip_visible == nullptr) {
    hip_visible = std::getenv("CUDA_VISIBLE_DEVICES");
  }
  const auto visible = ResolveVisibleGpuIds(
      sys_root, std::getenv("ROCR_VISIBLE_DEVICES"), hip_visible);
  const std::span<const std::uint32_t> target =
      visible.empty() ? std::span<const std::uint32_t>{}
                      : std::span<const std::uint32_t>{visible}.first(1);
  return QueryQueueCensus(sys_root, target);
}

QueuePlan PlanQueues(QueueProfile profile, const QueueCensus& census,
                     const char* operator_value, std::uint32_t provider_cap) {
  QueuePlan plan;
  plan.observed_queues = census.compute_queues;

  if (operator_value != nullptr && *operator_value != '\0') {
    // A deliberate operator setting is never overridden, but it is still
    // checked: a cap of N resolves to at most N + 1 resident queues, which is
    // enough to tell the operator their choice will not fit.
    plan.operator_supplied = true;
    const std::string_view value(operator_value);
    std::uint32_t parsed = 0;
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error == std::errc{} && end == value.data() + value.size() &&
        parsed > 0) {
      plan.operator_cap = parsed;
      plan.expected_queues = parsed + 1;
    } else {
      // Unparseable: only the floor every process pays can be reasoned about.
      plan.expected_queues = kMinimumProcessQueues;
    }
    plan.exceeds_budget =
        census.compute_queues + kMinimumProcessQueues > kComputeQueueBudget;
    plan.may_exceed_budget =
        census.compute_queues + plan.expected_queues > kComputeQueueBudget;
    return plan;
  }

  const std::uint32_t room = kComputeQueueBudget > census.compute_queues
                                 ? kComputeQueueBudget - census.compute_queues
                                 : 0;
  // A cap of N resolves to at most N + 1 resident queues, so N + 1 has to fit.
  const std::uint32_t fits = room > kMinimumProcessQueues ? room - 1 : 1;
  const std::uint32_t preferred =
      provider_cap != 0 ? provider_cap : PreferredCap(profile);

  if (preferred == 0) {
    if (room >= kRuntimeDefaultCap + 1) {
      // Room to spare and no measurement to justify a cap: leave the runtime
      // default alone.
      plan.expected_queues = kRuntimeDefaultCap + 1;
      return plan;
    }

    plan.cap = fits;
  } else {
    plan.cap = preferred < fits ? preferred : fits;
  }
  if (plan.cap < 1) {
    plan.cap = 1;
  }
  plan.expected_queues = plan.cap + 1;
  // The cap was chosen to fit, so it only fails when even the floor does not.
  plan.exceeds_budget =
      census.compute_queues + plan.expected_queues > kComputeQueueBudget;
  plan.may_exceed_budget = plan.exceeds_budget;
  return plan;
}

void ApplyQueuePlan(const QueuePlan& plan) {
  if (plan.cap == 0) {
    return;
  }
  // Never clobbers an existing value; the operator case returns a zero cap.
  if (const char* value = std::getenv(kQueueCapEnvironment);
      !value || !*value) {
    (void)platform::SetEnv(kQueueCapEnvironment, std::to_string(plan.cap));
  }
}

std::string DescribeQueuePlan(std::string_view kind, const QueuePlan& plan) {
  std::string message = "event=queue_budget kind=";
  message += kind;
  message += " observed=" + std::to_string(plan.observed_queues);
  message += " budget=" + std::to_string(kComputeQueueBudget);
  if (plan.operator_supplied && plan.operator_cap == 0) {
    // An unparseable value bounds nothing beyond the floor every process pays.
    message += " expected_max=unknown cap=operator";
  } else if (plan.operator_supplied) {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=operator:" + std::to_string(plan.operator_cap);
  } else if (plan.cap == 0) {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=runtime";
  } else {
    message += " expected_max=" + std::to_string(plan.expected_queues);
    message += " cap=" + std::to_string(plan.cap);
  }
  return message;
}

std::string DescribeQueuePressure(const QueuePlan& plan) {
  std::string message = "event=queue_budget_exceeded observed=";
  message += std::to_string(plan.observed_queues);
  message += " budget=" + std::to_string(kComputeQueueBudget);
  if (plan.exceeds_budget) {
    // Even the floor every process pays does not fit, so this is certain.
    message += " adds_at_least=" + std::to_string(kMinimumProcessQueues);
  } else {
    // The operator's cap is honoured whether or not it fits; the upper bound
    // is what says it will not.
    message += " adds_up_to=" + std::to_string(plan.expected_queues);
    message += " cap=operator:" + std::to_string(plan.operator_cap);
  }
  message +=
      " detail=the GPU reports a busy engine at its top clock while idle,"
      " about 26 W above idle, until a process holding queues exits";
  return message;
}

}  // namespace gufo::diagnostics

#include "src/runtime/lora/device_lora.hpp"

#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sha256.hpp>

#include "src/runtime/lora/steering.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::hip {
namespace {
// Adapter storage must fit free device memory and, on an integrated GPU,
// the host snapshot ceiling that bounds what the shared memory pool takes.
bool FitsDeviceUpload(std::size_t bytes) {
  const auto memory = QueryAdmissionMemory();
  int ordinal = 0, integrated = 0;
  HIP_CHECK(hipGetDevice(&ordinal));
  HIP_CHECK(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                                  ordinal));
  return memory && bytes <= memory->free_bytes &&
         (!integrated || bytes <= ext::HostSnapshotCeilingBytes());
}
}  // namespace

DeviceLoraAdapter::~DeviceLoraAdapter() {
  if (storage)
    LogCleanupError(hipFree(storage));
}

ext::TextLoraRegistration RegisterDeviceLora(
    const DeviceLoraModel& model, const std::string& path,
    std::string_view architecture, std::span<const lora::TextSite> sites,
    std::span<const std::string_view> unsupported_metadata) {
  for (const auto& site : sites) {
    if (!std::in_range<std::uint32_t>(site.inputs) ||
        !std::in_range<std::uint32_t>(site.outputs) ||
        !std::in_range<std::uint32_t>(site.experts) ||
        (site.layout != lora::TextLayout::Embedding && site.inputs % 4 != 0))
      throw std::invalid_argument(path + ": " + site.name +
                                  ": unsupported HIP factor dimensions");
  }
  auto parsed = lora::ReadTextAdapter(path, architecture, sites,
                                      ext::HostSnapshotCeilingBytes(),
                                      unsupported_metadata);
  auto device = std::make_shared<DeviceLoraAdapter>();
  device->model = model.id();
  device->fingerprint = parsed.fingerprint;
  for (const auto& pair : parsed.pairs) {
    const auto& site = sites[pair.declaration];
    if (site.layout != lora::TextLayout::Embedding && device->bytes % 16 != 0)
      throw std::invalid_argument(path + ": " + site.name +
                                  ": packed A must be 16-byte aligned");
    for (const auto* factor : {&pair.a, &pair.b}) {
      if (factor->size() > (SIZE_MAX - device->bytes) / sizeof(float))
        throw std::invalid_argument(path + ": " + site.name +
                                    ": upload too large");
      device->bytes += factor->size() * sizeof(float);
    }
  }
  if (!FitsDeviceUpload(device->bytes))
    throw std::runtime_error(
        path + ": insufficient memory to upload FP32 adapter factors");
  HIP_CHECK(hipMalloc(&device->storage, device->bytes));
  float* next = device->storage;
  ext::TextLoraRegistration result{device,
                                   std::move(parsed.fingerprint),
                                   std::move(parsed.task_name),
                                   std::move(parsed.prompt_prefix),
                                   parsed.alpha,
                                   {}};
  for (const auto& pair : parsed.pairs) {
    auto copy = [&](const std::vector<float>& factor) {
      float* start = next;
      HIP_CHECK(hipMemcpy(start, factor.data(), factor.size() * sizeof(float),
                          hipMemcpyHostToDevice));
      next += factor.size();
      return start;
    };
    const auto& site = sites[pair.declaration];
    device->pairs.push_back({copy(pair.a), copy(pair.b), site.id,
                             static_cast<std::uint32_t>(site.inputs),
                             static_cast<std::uint32_t>(site.outputs),
                             pair.rank});
    result.ranks.push_back(pair.rank);
  }
  return result;
}

ext::TextLoraRegistration RegisterDeviceSteering(
    const DeviceLoraModel& model, const std::string& path,
    std::string_view architecture, std::uint64_t hidden,
    std::span<const SteeringLayerSites> layers, ext::TextAdapterKind kind) {
  if (kind == ext::TextAdapterKind::kLora)
    throw std::invalid_argument(path + ": not a steering vector kind");
  if (!std::in_range<std::uint32_t>(hidden) ||
      !std::in_range<std::uint32_t>(layers.size()))
    throw std::invalid_argument(path + ": unsupported steering dimensions");
  const bool ablate = kind == ext::TextAdapterKind::kSteeringAblation;
  auto parsed = lora::ReadSteeringVector(
      path, architecture, hidden, static_cast<std::uint32_t>(layers.size()),
      ablate ? lora::SteeringMode::kAblation : lora::SteeringMode::kAddition,
      ext::HostSnapshotCeilingBytes());
  auto device = std::make_shared<DeviceLoraAdapter>();
  device->model = model.id();
  device->fingerprint = parsed.fingerprint;
  device->bytes = parsed.layers.size() * hidden * sizeof(float);
  if (!FitsDeviceUpload(device->bytes))
    throw std::runtime_error(
        path + ": insufficient memory to upload steering vectors");
  HIP_CHECK(hipMalloc(&device->storage, device->bytes));
  float* next = device->storage;
  for (const auto& direction : parsed.layers) {
    HIP_CHECK(hipMemcpy(next, direction.values.data(), hidden * sizeof(float),
                        hipMemcpyHostToDevice));
    const auto& sites = layers[direction.layer];
    const auto width = static_cast<std::uint32_t>(hidden);
    if (ablate)
      for (const auto site : sites.writes)
        device->steers.push_back({next, site, width, true});
    else
      device->steers.push_back({next, sites.output, width, false});
    next += hidden;
  }
  ext::TextLoraRegistration result{
      device, std::move(parsed.fingerprint), {}, {}, 0, {}};
  result.kind = kind;
  result.warnings = std::move(parsed.warnings);
  return result;
}

void ReportNonfiniteLora(std::exception_ptr* failure) {
  sampling::NonfiniteLogits error("adapted target produced nonfinite logits");
  if (!failure)
    throw error;
  *failure = std::make_exception_ptr(error);
}

std::size_t ResidentLoraFactors::Bytes() const {
  const std::lock_guard lock(mutex_);
  std::size_t total = 0;
  for (const auto& f : factors_)
    if (auto live = f.lock())
      total += live->bytes;
  return total;
}

DeviceLoraPlan::DeviceLoraPlan() {
  HIP_CHECK(hipEventCreateWithFlags(&completed_, hipEventDisableTiming));
}

DeviceLoraPlan::Submission::~Submission() {
  if (const auto status = hipEventRecord(plan.completed_, stream);
      status != hipSuccess) {
    LogCleanupError(status);
    LogCleanupError(hipStreamSynchronize(stream));
  }
}

DeviceLoraPlan::~DeviceLoraPlan() {
  if (hipEventQuery(completed_) != hipSuccess)
    LogCleanupError(hipEventSynchronize(completed_));
  LogCleanupError(hipEventDestroy(completed_));
}

bool DeviceLoraPlan::Compatible(const DeviceLoraPlan* first,
                                const DeviceLoraPlan* second) {
  if (!first || !second)
    return first == second;
  return first->selection == second->selection ||
         std::ranges::equal(
             *first->selection, *second->selection,
             [](const auto& a, const auto& b) {
               const auto* first =
                   static_cast<const DeviceLoraAdapter*>(a.handle.get());
               const auto* second =
                   static_cast<const DeviceLoraAdapter*>(b.handle.get());
               return (first == second ||
                       (first->model == second->model &&
                        first->fingerprint == second->fingerprint)) &&
                      a.scale == b.scale && a.multipliers == b.multipliers;
             });
}

bool DeviceLoraPlan::Install(
    std::unique_ptr<DeviceLoraPlan>& current,
    std::unique_ptr<DeviceLoraPlan>& retired, const DeviceLoraModel& model,
    std::size_t site_count,
    std::shared_ptr<const ext::TextLoraSelection> selection) {
  if ((!selection && !current) || (current && current->selection == selection))
    return false;
  std::unique_ptr<DeviceLoraPlan> next;
  if (selection && !selection->empty()) {
    next = std::make_unique<DeviceLoraPlan>();
    next->selection = std::move(selection);
    next->sites.resize(site_count);
    crypto::Sha256Hasher hash;
    // Compatible compares coefficients numerically: hash -0.0 as 0.0.
    const auto update = [&hash](float value) {
      const float canonical = value == 0.0F ? 0.0F : value;
      hash.Update({reinterpret_cast<const std::uint8_t*>(&canonical),
                   sizeof(canonical)});
    };
    for (const auto& term : *next->selection) {
      auto* adapter = dynamic_cast<const DeviceLoraAdapter*>(term.handle.get());
      if (!adapter || adapter->model != model.id() ||
          term.multipliers.size() != adapter->pairs.size())
        throw std::invalid_argument(
            "LoRA selection is incompatible with the model executor");
      for (std::size_t i = 0; i < adapter->pairs.size(); ++i) {
        const auto& pair = adapter->pairs[i];
        next->sites.at(pair.site).push_back({pair, term.multipliers[i]});
      }
      for (const auto& steer : adapter->steers) {
        if (next->steers.size() <= steer.site)
          next->steers.resize(steer.site + 1);
        next->steers[steer.site].push_back(
            {steer.v, steer.width, term.scale, steer.ablate});
      }
      hash.Update(
          {reinterpret_cast<const std::uint8_t*>(adapter->fingerprint.data()),
           adapter->fingerprint.size()});
      update(term.scale);
      for (const float multiplier : term.multipliers)
        update(multiplier);
    }
    const auto digest = hash.Finish();
    next->identity.assign(digest.begin(), digest.end());
  }
  if (Compatible(current.get(), next.get()))
    return false;
  // A stock lease may immediately enqueue its reset. Keep the previous plan
  // until the next active install (or executor teardown), and drain only the
  // event belonging to that plan. At most one inactive plan is retained.
  if (next)
    retired.reset();
  else if (current)
    retired = std::move(current);
  current = std::move(next);
  return true;
}

void DeviceLoraPlan::Add(std::size_t site, const float* x, float* y,
                         std::size_t rows, hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchLowRankAdd(x, f.a, f.b, m, y, static_cast<std::uint32_t>(rows),
                     f.inputs, f.outputs, f.rank, stream);
}
void DeviceLoraPlan::AddFp16(std::size_t site, const void* x, float* y,
                             std::size_t rows, hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchLowRankAddFp16(x, f.a, f.b, m, y, static_cast<std::uint32_t>(rows),
                         f.inputs, f.outputs, f.rank, stream);
}

void DeviceLoraPlan::AddIndexed(std::size_t site, const float* x, float* y,
                                std::uint32_t pairs, LowRankRoutes routes,
                                hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchIndexedLowRankAdd(x, f.a, f.b, m, y, pairs, f.inputs, f.outputs,
                            f.rank, routes, stream);
}
void DeviceLoraPlan::AddIndexedFp16(std::size_t site, const void* x, void* y,
                                    std::uint32_t pairs, LowRankRoutes routes,
                                    hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchIndexedLowRankAddFp16(x, f.a, f.b, m, y, pairs, f.inputs, f.outputs,
                                f.rank, routes, stream);
}
void DeviceLoraPlan::Steer(std::size_t site, float* y, SteeringRows rows,
                           hipStream_t stream) const {
  if (!Steers(site))
    return;
  for (const auto& s : steers[site]) {
    rows.width = s.width;
    LaunchSteer(y, rows, s.v, s.coefficient, s.ablate, stream);
  }
}
void DeviceLoraPlan::SteerFp16(std::size_t site, void* y, SteeringRows rows,
                               hipStream_t stream) const {
  if (!Steers(site))
    return;
  for (const auto& s : steers[site]) {
    rows.width = s.width;
    LaunchSteerFp16(y, rows, s.v, s.coefficient, s.ablate, stream);
  }
}
void DeviceLoraPlan::AddEmbedding(std::size_t site, const int* ids, float* y,
                                  std::uint32_t rows,
                                  hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchEmbeddingLowRankAdd(ids, f.a, f.b, m, y, rows, f.outputs, f.rank,
                              stream);
}
}  // namespace gufo::hip

#include "src/runtime/lora/device_lora.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sha256.hpp>
#include <span>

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

// F16 files stay exact. Reject overflow and allow rounding to zero only
// for values at most 2^-11 times the tensor's peak magnitude (the half
// rounding error bound at the peak). Compare magnitude bits so x86
// denormals-are-zero cannot hide a nonzero factor.
bool FitsHalf(const std::vector<float>& factor) {
  std::uint32_t peak = 0, flushed = 0;
  for (float value : factor) {
    const auto magnitude = std::bit_cast<std::uint32_t>(value) & 0x7FFFFFFFU;
    const auto half = std::bit_cast<std::uint16_t>(__float2half(value)) &
                      std::uint16_t{0x7FFF};
    if (half >= 0x7C00)
      return false;
    peak = std::max(peak, magnitude);
    if (half == 0)
      flushed = std::max(flushed, magnitude);
  }
  // Subtract 11 from the exponent only for a normal result. Below that
  // range the peak itself would round to zero.
  return flushed == 0 || ((peak >> 23) > 11 && flushed <= peak - (11U << 23));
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
        (site.output_sliced &&
         (site.output_first > site.outputs ||
          site.output_count > site.outputs - site.output_first)) ||
        (site.layout != lora::TextLayout::Embedding && site.inputs % 4 != 0))
      throw std::invalid_argument(path + ": " + site.name +
                                  ": unsupported HIP factor dimensions");
  }
  return UploadDeviceLora(model, path, sites,
                          lora::ReadTextAdapter(path, architecture, sites,
                                                ext::HostSnapshotCeilingBytes(),
                                                unsupported_metadata));
}

ext::TextLoraRegistration UploadDeviceLora(
    const DeviceLoraModel& model, const std::string& path,
    std::span<const lora::TextSite> sites, lora::TextAdapter parsed) {
  auto device = std::make_shared<DeviceLoraAdapter>();
  device->model = model.id();
  device->fingerprint = parsed.fingerprint;
  // Each factor tensor is half or float32 (FitsHalf) and starts 16-byte
  // aligned in one allocation.
  struct Placement {
    std::size_t offset;
    bool half;
  };
  std::vector<Placement> placements;
  std::size_t bytes = 0;
  for (auto& pair : parsed.pairs) {
    const auto& site = sites[pair.declaration];
    if (site.output_sliced &&
        (site.output_first > site.outputs ||
         site.output_count > site.outputs - site.output_first))
      throw std::invalid_argument(path + ": " + site.name +
                                  ": invalid output slice");
    // Decide F16 vs F32 on the full B factor before slicing so every TP rank
    // chooses the same precision and cache numerics tag as a single machine.
    const bool factor_half[2] = {FitsHalf(pair.a), FitsHalf(pair.b)};
    if (site.output_sliced) {
      const std::size_t experts =
          site.layout == lora::TextLayout::ExpertStack ? site.experts : 1;
      const std::size_t full_expert =
          static_cast<std::size_t>(site.outputs) * pair.rank;
      const std::size_t slice_expert =
          static_cast<std::size_t>(site.output_count) * pair.rank;
      const std::size_t slice_offset =
          static_cast<std::size_t>(site.output_first) * pair.rank;
      if (pair.b.size() != experts * full_expert)
        throw std::invalid_argument(path + ": " + site.name +
                                    ": unexpected B factor element count");
      if (slice_expert > 0) {
        for (std::size_t e = 0; e < experts; ++e) {
          const float* src = pair.b.data() + e * full_expert + slice_offset;
          float* dst = pair.b.data() + e * slice_expert;
          if (dst != src)
            std::memmove(dst, src, slice_expert * sizeof(float));
        }
      }
      pair.b.resize(experts * slice_expert);
    }
    const std::vector<float>* factors[2] = {&pair.a, &pair.b};
    for (int i = 0; i < 2; ++i) {
      const auto* factor = factors[i];
      const bool half = factor_half[i];
      const std::size_t start = (bytes + 15) / 16 * 16,
                        width = half ? sizeof(__half) : sizeof(float);
      if (start < bytes || factor->size() > (SIZE_MAX - start) / width)
        throw std::invalid_argument(path + ": " + site.name +
                                    ": upload too large");
      placements.push_back({start, half});
      bytes = start + factor->size() * width;
    }
  }
  device->bytes = bytes;
  if (!FitsDeviceUpload(device->bytes))
    throw std::runtime_error(path +
                             ": insufficient memory to upload adapter factors");
  HIP_CHECK(hipMalloc(&device->storage, device->bytes));
  // Uploads come from the parsed values, with no host buffer: a half
  // tensor is converted in place into the front of its own float vector (each
  // half lands at or before the float it was read from).
  auto* base = static_cast<std::byte*>(device->storage);
  std::size_t next = 0;
  for (auto& pair : parsed.pairs)
    for (auto* factor : {&pair.a, &pair.b}) {
      const auto [offset, half] = placements[next++];
      if (factor->empty())
        continue;
      const auto raw = std::as_writable_bytes(std::span{*factor});
      if (half)
        for (std::size_t i = 0; i < factor->size(); ++i) {
          const __half value = __float2half((*factor)[i]);
          std::memcpy(&raw[i * sizeof(__half)], &value, sizeof(value));
        }
      HIP_CHECK(
          hipMemcpy(base + offset, raw.data(),
                    factor->size() * (half ? sizeof(__half) : sizeof(float)),
                    hipMemcpyHostToDevice));
    }
  ext::TextLoraRegistration result{device,
                                   std::move(parsed.fingerprint),
                                   std::move(parsed.task_name),
                                   std::move(parsed.prompt_prefix),
                                   parsed.alpha,
                                   {}};
  const auto stored = [&](const Placement& placement) {
    const auto* data =
        static_cast<const std::byte*>(device->storage) + placement.offset;
    return placement.half
               ? LowRankFactor{.half = reinterpret_cast<const __half*>(data)}
               : LowRankFactor{.single = reinterpret_cast<const float*>(data)};
  };
  for (std::size_t p = 0; p < parsed.pairs.size(); ++p) {
    const auto& pair = parsed.pairs[p];
    const auto& site = sites[pair.declaration];
    const auto outputs = static_cast<std::uint32_t>(
        site.output_sliced ? site.output_count : site.outputs);
    device->pairs.push_back(
        {stored(placements[2 * p]), stored(placements[2 * p + 1]), site.id,
         static_cast<std::uint32_t>(site.inputs), outputs, pair.rank});
    const auto& stored_pair = device->pairs.back();
    if (stored_pair.a.half && stored_pair.b.half &&
        TileShape(stored_pair.inputs, pair.rank)) {
      if (site.layout == lora::TextLayout::ExpertStack)
        device->numerics = LoraNumerics::IndexedTile;
      else if (site.layout == lora::TextLayout::Dense)
        device->numerics = std::max(device->numerics, LoraNumerics::DenseTile);
    }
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
  auto* next = static_cast<float*>(device->storage);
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

DeviceLoraPlan::DeviceLoraPlan(std::span<float> scratch) : scratch_(scratch) {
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
    std::shared_ptr<const ext::TextLoraSelection> selection,
    std::span<float> scratch) {
  if ((!selection && !current) || (current && current->selection == selection))
    return false;
  std::unique_ptr<DeviceLoraPlan> next;
  if (selection && !selection->empty()) {
    next = std::make_unique<DeviceLoraPlan>(scratch);
    next->selection = std::move(selection);
    next->sites.resize(site_count);
    crypto::Sha256Hasher hash;
    const auto numerics = PlanTags(*next->selection).snapshot;
    hash.Update({reinterpret_cast<const std::uint8_t*>(numerics.data()),
                 numerics.size()});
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
                         std::size_t rows, LowRankRegime regime,
                         hipStream_t stream, std::uint32_t y_pitch) const {
  for (const auto& [f, m] : sites[site])
    LaunchLowRankAdd(x, f.a, f.b, m, y, static_cast<std::uint32_t>(rows),
                     f.inputs, f.outputs, f.rank, regime, scratch_, stream, 0,
                     y_pitch);
}
void DeviceLoraPlan::AddFp16(std::size_t site, const void* x, float* y,
                             std::size_t rows, LowRankRegime regime,
                             hipStream_t stream, std::uint32_t y_pitch) const {
  for (const auto& [f, m] : sites[site])
    LaunchLowRankAddFp16(x, f.a, f.b, m, y, static_cast<std::uint32_t>(rows),
                         f.inputs, f.outputs, f.rank, regime, scratch_, stream,
                         0, y_pitch);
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
void DeviceLoraPlan::AddSum(std::size_t site, const void* x, bool x_half,
                            float* y, std::uint32_t rows, std::uint32_t group,
                            const int* experts, hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchLowRankSum(x, x_half, f.a, f.b, m, y, rows, group, f.inputs,
                     f.outputs, f.rank, experts, stream);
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
bool DeviceLoraPlan::SteeringOnly() const noexcept {
  if (!Steering())
    return false;
  for (const auto& updates : sites)
    if (!updates.empty())
      return false;
  return true;
}
bool DeviceLoraPlan::OneSteerPerSite() const noexcept {
  for (const auto& terms : steers)
    if (terms.size() > 1)
      return false;
  return true;
}
SteeringTerm DeviceLoraPlan::FuseSteer(std::size_t site, float* y,
                                       SteeringRows rows,
                                       hipStream_t stream) const {
  if (!Steers(site))
    return {};
  const auto& terms = steers[site];
  for (std::size_t i = 0; i + 1 < terms.size(); ++i) {
    rows.width = terms[i].width;
    LaunchSteer(y, rows, terms[i].v, terms[i].coefficient, terms[i].ablate,
                stream);
  }
  const auto& last = terms.back();
  return {last.v, last.coefficient, last.ablate};
}
SteeringTerm DeviceLoraPlan::SoleSteer(std::size_t site) const noexcept {
  if (!Steers(site) || steers[site].size() != 1)
    return {};
  const auto& term = steers[site].front();
  return {term.v, term.coefficient, term.ablate};
}
bool DeviceLoraPlan::SteerResidualAdd(std::size_t site, const float* residual,
                                      float* update, float* out,
                                      SteeringRows rows,
                                      hipStream_t stream) const {
  const SteeringTerm term = FuseSteer(site, update, rows, stream);
  if (term.v == nullptr)
    return false;
  rows.width = steers[site].back().width;
  LaunchSteerResidualAdd(residual, update, out, rows, term, stream);
  return true;
}
std::uint64_t DeviceLoraPlan::SteeringGraphIdentity() const noexcept {
  // FNV-1a over every steered site's terms.
  std::uint64_t h = 1469598103934665603ULL;
  const auto mix = [&h](const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
      h ^= bytes[i];
      h *= 1099511628211ULL;
    }
  };
  for (std::size_t site = 0; site < steers.size(); ++site) {
    for (const auto& term : steers[site]) {
      const auto address = reinterpret_cast<std::uintptr_t>(term.v);
      const std::uint32_t mode = term.ablate ? 1U : 0U;
      mix(&site, sizeof(site));
      mix(&address, sizeof(address));
      mix(&term.width, sizeof(term.width));
      mix(&term.coefficient, sizeof(term.coefficient));
      mix(&mode, sizeof(mode));
    }
  }
  return h;
}
void DeviceLoraPlan::AddEmbedding(std::size_t site, const int* ids, float* y,
                                  std::uint32_t rows,
                                  hipStream_t stream) const {
  for (const auto& [f, m] : sites[site])
    LaunchEmbeddingLowRankAdd(ids, f.a, f.b, m, y, rows, f.outputs, f.rank,
                              stream);
}
}  // namespace gufo::hip

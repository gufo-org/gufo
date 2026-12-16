#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <mutex>
#include <vector>

#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/lora/low_rank.hpp"
#include "src/runtime/lora/steering_kernels.hpp"
#include "src/runtime/lora/text_adapter.hpp"

namespace gufo::hip {
// A pair's factors, each 16-byte aligned (see RegisterDeviceLora).
struct DeviceLoraFactor {
  LowRankFactor a, b;
  std::uint32_t site, inputs, outputs, rank;
};

// One layer's uploaded steering direction at one residual-write site.
struct DeviceSteer {
  const float* v;
  std::uint32_t site, width;
  bool ablate;
};

// A layer's residual-write sites: ablation projects every write, addition
// lands once on the layer's output write.
struct SteeringLayerSites {
  std::vector<std::uint32_t> writes;
  std::uint32_t output;
};

struct DeviceLoraAdapter final : DeviceLoraHandle {
  DeviceLoraAdapter() = default;
  DeviceLoraAdapter(const DeviceLoraAdapter&) = delete;
  DeviceLoraAdapter& operator=(const DeviceLoraAdapter&) = delete;
  ~DeviceLoraAdapter() override;
  std::shared_ptr<const void> model;
  std::string fingerprint;
  void* storage{};
  std::size_t bytes{};
  std::vector<DeviceLoraFactor> pairs;
  // A steering vector's directions; it has no pairs.
  std::vector<DeviceSteer> steers;
};

ext::TextLoraRegistration RegisterDeviceLora(
    const DeviceLoraModel& model, const std::string& path,
    std::string_view architecture, std::span<const lora::TextSite> sites,
    std::span<const std::string_view> unsupported_metadata = {});
// The second half of RegisterDeviceLora, for an adapter already read against
// sites that passed its dimension checks: the admission check and the upload.
// Beyond bookkeeping it allocates no host memory; half tensors are converted
// in place in `parsed`, which is consumed.
ext::TextLoraRegistration UploadDeviceLora(
    const DeviceLoraModel& model, const std::string& path,
    std::span<const lora::TextSite> sites, lora::TextAdapter parsed);

// Reads a control-vector GGUF and uploads its FP32 directions. `layers` holds
// each layer's sites in the executor's steering-site numbering.
ext::TextLoraRegistration RegisterDeviceSteering(
    const DeviceLoraModel& model, const std::string& path,
    std::string_view architecture, std::uint64_t hidden,
    std::span<const SteeringLayerSites> layers, ext::TextAdapterKind kind);

// A direct caller may omit the row outcome and receive the error as an
// exception.
void ReportNonfiniteLora(std::exception_ptr* failure);

// One runner's resident adapter factors.
class ResidentLoraFactors {
public:
  // Runs one registration at a time, so each upload's memory check sees the
  // factors uploaded before it.
  template<typename Register>
  ext::TextLoraRegistration Track(Register register_adapter) {
    const std::lock_guard registering(registering_);
    auto registration = register_adapter();
    const std::lock_guard lock(mutex_);
    std::erase_if(factors_, [](const auto& f) { return f.expired(); });
    factors_.push_back(
        std::static_pointer_cast<const DeviceLoraAdapter>(registration.handle));
    return registration;
  }
  [[nodiscard]] std::size_t Bytes() const;

private:
  std::mutex registering_;
  mutable std::mutex mutex_;
  std::vector<std::weak_ptr<const DeviceLoraAdapter>> factors_;
};

static_assert(kLowRankMaxRank == lora::kTextLoraMaxRank);

// One FP32 rank vector per verification row (up to eight chains of eight) at
// the largest rank, 128 KiB. A slot reserves this even before its first
// adapter is registered.
inline constexpr std::size_t kLoraScratchFloats = 64 * kLowRankMaxRank;
inline constexpr std::size_t kLoraScratchBytes =
    kLoraScratchFloats * sizeof(float);

struct DeviceLoraPlan {
  decltype(&CheckLoraLogits) check_logits = CheckLoraLogits;
  explicit DeviceLoraPlan(std::span<float> scratch = {});
  ~DeviceLoraPlan();
  DeviceLoraPlan(const DeviceLoraPlan&) = delete;
  DeviceLoraPlan& operator=(const DeviceLoraPlan&) = delete;
  // Record the last use even if a traversal throws after submitting kernels.
  struct Submission {
    const DeviceLoraPlan& plan;
    hipStream_t stream;
    ~Submission();
  };
  struct Update {
    DeviceLoraFactor factor;
    float multiplier;
  };
  struct SteerUpdate {
    const float* v;
    std::uint32_t width;
    float coefficient;
    bool ablate;
  };
  std::shared_ptr<const ext::TextLoraSelection> selection;
  // SHA-256 of the adapters and coefficients, equal for compatible
  // selections.
  std::vector<std::uint8_t> identity;
  // Updates at each physical site, in registration order.
  std::vector<std::vector<Update>> sites;
  // Steering terms at each steering site, in registration order; empty when
  // the selection holds no steering vector.
  std::vector<std::vector<SteerUpdate>> steers;

  static bool Compatible(const DeviceLoraPlan* first,
                         const DeviceLoraPlan* second);
  // `y_pitch` as in LaunchLowRankAdd.
  void Add(std::size_t site, const float* x, float* y, std::size_t rows,
           LowRankRegime regime, hipStream_t stream,
           std::uint32_t y_pitch = 0) const;
  void AddFp16(std::size_t site, const void* x, float* y, std::size_t rows,
               LowRankRegime regime, hipStream_t stream,
               std::uint32_t y_pitch = 0) const;

  // Whether the selection steers any residual write. An executor then keeps
  // every steered write materialized in its F32 (or FP16 row) buffer.
  [[nodiscard]] bool Steering() const noexcept { return !steers.empty(); }
  [[nodiscard]] bool Steers(std::size_t site) const noexcept {
    return site < steers.size() && !steers[site].empty();
  }
  // Applies the site's steering terms in place to `rows` (its width is the
  // direction's).
  void Steer(std::size_t site, float* y, SteeringRows rows,
             hipStream_t stream) const;
  void SteerFp16(std::size_t site, void* y, SteeringRows rows,
                 hipStream_t stream) const;
  // Whether the selection only steers: no LoRA update at any site. Such a
  // plan runs the stock route with steering fused into the kernels that
  // consume each write, and its decode steps can be captured.
  [[nodiscard]] bool SteeringOnly() const noexcept;
  // Whether every steered site holds a single term (SoleSteer).
  [[nodiscard]] bool OneSteerPerSite() const noexcept;
  // The site's last steering term, for a kernel that fuses it. The earlier
  // terms are applied in place to `y` first, so the fused kernel sees the
  // same input as a final Steer pass would. Returns no term when the site is
  // not steered.
  [[nodiscard]] SteeringTerm FuseSteer(std::size_t site, float* y,
                                       SteeringRows rows,
                                       hipStream_t stream) const;
  // As FuseSteer, for a kernel that cannot reach the write before the
  // earlier terms: the site's terms when it holds exactly one, else none.
  [[nodiscard]] SteeringTerm SoleSteer(std::size_t site) const noexcept;
  // out = residual + steer(update) at `site`, fused into one pass per row;
  // returns false (and launches nothing) when the site is not steered.
  bool SteerResidualAdd(std::size_t site, const float* residual, float* update,
                        float* out, SteeringRows rows,
                        hipStream_t stream) const;
  // Names the device directions, coefficients and modes a captured graph
  // bakes into its kernel arguments.
  [[nodiscard]] std::uint64_t SteeringGraphIdentity() const noexcept;

  void AddEmbedding(std::size_t site, const int* ids, float* y,
                    std::uint32_t rows, hipStream_t stream) const;
  void AddIndexed(std::size_t site, const float* x, float* y,
                  std::uint32_t pairs, LowRankRoutes routes,
                  hipStream_t stream) const;
  void AddIndexedFp16(std::size_t site, const void* x, void* y,
                      std::uint32_t pairs, LowRankRoutes routes,
                      hipStream_t stream) const;
  // Sums the updates of each output row's `group` routed input rows, half
  // with x_half, into it.
  void AddSum(std::size_t site, const void* x, bool x_half, float* y,
              std::uint32_t rows, std::uint32_t group, const int* experts,
              hipStream_t stream) const;

  static bool Install(std::unique_ptr<DeviceLoraPlan>& current,
                      std::unique_ptr<DeviceLoraPlan>& retired,
                      const DeviceLoraModel& model, std::size_t site_count,
                      std::shared_ptr<const ext::TextLoraSelection> selection,
                      std::span<float> scratch);

private:
  hipEvent_t completed_{};
  // Borrowed from the slot. Dense updates in a pass are ordered, including
  // across any stream fork and join. Retirement fences reuse by the next plan.
  std::span<float> scratch_;
};
}  // namespace gufo::hip

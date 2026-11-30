#pragma once

#include <gufo/ext/text.hpp>

#include "src/runtime/hip/lora_leases.hpp"
#include "src/runtime/hip/low_rank.hpp"
#include "src/runtime/lora/text_adapter.hpp"

namespace gufo::hip {
struct DeviceLoraFactor {
  const float *a, *b;
  std::uint32_t site, inputs, outputs, rank;
};

struct DeviceLoraAdapter final : ext::TextLoraHandle {
  DeviceLoraAdapter() = default;
  DeviceLoraAdapter(const DeviceLoraAdapter&) = delete;
  DeviceLoraAdapter& operator=(const DeviceLoraAdapter&) = delete;
  ~DeviceLoraAdapter() override;
  const void* model{};
  std::string fingerprint;
  float* storage{};
  std::size_t bytes{};
  std::vector<DeviceLoraFactor> pairs;
};

ext::TextLoraRegistration RegisterDeviceLora(
    const void* model, const std::string& path, std::string_view architecture,
    std::span<const lora::TextSite> sites,
    std::span<const std::string_view> unsupported_metadata = {});

// A direct caller may omit the row outcome and receive the error as an
// exception.
void ReportNonfiniteLora(std::exception_ptr* failure);

class ResidentLoraFactors {
public:
  ext::TextLoraRegistration Track(ext::TextLoraRegistration registration);
  [[nodiscard]] std::size_t Bytes() const;

private:
  std::vector<std::weak_ptr<const DeviceLoraAdapter>> factors_;
};

struct DeviceLoraPlan {
  decltype(&CheckLoraLogits) check_logits = CheckLoraLogits;
  DeviceLoraPlan();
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
  std::shared_ptr<const ext::TextLoraSelection> selection;
  // Updates at each physical site, in registration order.
  std::vector<std::vector<Update>> sites;

  static bool Compatible(const DeviceLoraPlan* first,
                         const DeviceLoraPlan* second);
  void Add(std::size_t site, const float* x, float* y, std::size_t rows,
           hipStream_t stream) const;
  void AddFp16(std::size_t site, const void* x, float* y, std::size_t rows,
               hipStream_t stream) const;

  void AddEmbedding(std::size_t site, const int* ids, float* y,
                    std::uint32_t rows, hipStream_t stream) const;
  void AddIndexed(std::size_t site, const float* x, float* y,
                  std::uint32_t pairs, LowRankRoutes routes,
                  hipStream_t stream) const;
  void AddIndexedFp16(std::size_t site, const void* x, void* y,
                      std::uint32_t pairs, LowRankRoutes routes,
                      hipStream_t stream) const;

  static bool Install(std::unique_ptr<DeviceLoraPlan>& current,
                      std::unique_ptr<DeviceLoraPlan>& retired,
                      const void* model, std::size_t site_count,
                      std::shared_ptr<const ext::TextLoraSelection> selection);

private:
  hipEvent_t completed_{};
};
}  // namespace gufo::hip

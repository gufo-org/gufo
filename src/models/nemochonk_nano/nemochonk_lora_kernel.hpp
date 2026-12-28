#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <gufo/ext/experimental/device_lora.hpp>
#include <span>

namespace gufo::models::nemochonk {
namespace hipk {
struct Mxfp4Experts;
}

// Run the base projections and their optional updates in token/slot order.
// Each chunk reuses h. The caller applies router weights to the final slots.
void ProjectExpertSlots(
    hipStream_t stream, const hipk::Mxfp4Experts& up,
    const hipk::Mxfp4Experts& down, const float* latent,
    const std::int32_t* routes, float* h, float* yslot, int rows,
    std::span<const hip::DeviceLoraPlan::Update> up_updates,
    std::span<const hip::DeviceLoraPlan::Update> down_updates);

// Apply a site's factors in plan order. Pitches are in elements; zero
// selects packed rows. Scratch belongs to this stream until completion.
void ApplyProjectionLora(std::span<const hip::DeviceLoraPlan::Update> updates,
                         const void* x, bool x_f16, std::uint32_t x_pitch,
                         float* y, std::uint32_t y_pitch, std::uint32_t rows,
                         hip::LowRankRegime regime, std::span<float> scratch,
                         hipStream_t stream);

// Apply the squared-ReLU FFN activation in place to `rows` rows of `cols`
// values with row stride `y_pitch`, bit for bit as the model's Relu2.
void ApplyRelu2(float* y, int y_pitch, int cols, int rows, hipStream_t stream);

// Add one embedding factor pair's update to each token's vector: `rows` rows,
// each with `copies` contiguous vectors of `out` values and row stride
// `y_pitch` floats. A is [vocab][rank] (rows of `rank`), B is [out][rank].
void LaunchEmbeddingUpdate(const std::int32_t* ids,
                           const ::gufo::hip::LowRankFactor& a,
                           const ::gufo::hip::LowRankFactor& b,
                           float multiplier, float* y, std::uint32_t rows,
                           std::uint32_t out, std::uint32_t rank,
                           std::uint32_t y_pitch, std::uint32_t copies,
                           hipStream_t stream);

// Add an embedding site's update to each token's vector: `copies` contiguous
// vectors per row, row stride `y_pitch` floats.
void ApplyEmbeddingPlan(const hip::DeviceLoraPlan* plan, std::size_t site,
                        const std::int32_t* ids, float* y,
                        std::uint32_t y_pitch, std::uint32_t copies, int rows,
                        hipStream_t stream);

// Add to unweighted expert-down outputs in token/slot order. The router
// weights are applied once, by MoeCombine or MoeCombineNorm.
void ApplyExpertDownLora(std::span<const hip::DeviceLoraPlan::Update> updates,
                         const float* x, float* y, std::uint32_t pairs,
                         const std::int32_t* experts, hipStream_t stream);

// Apply the plan's routed-expert-up update before the squared-ReLU
// activation: `h` [rows * used][outputs] from `latent` [rows][inputs].
void ApplyExpertUpLora(std::span<const hip::DeviceLoraPlan::Update> updates,
                       const float* latent, float* h, const std::int32_t* ids,
                       std::uint32_t rows, std::uint32_t used,
                       hipStream_t stream);
}  // namespace gufo::models::nemochonk

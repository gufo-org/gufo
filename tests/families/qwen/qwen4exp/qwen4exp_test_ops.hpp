#pragma once

// The family's default operator tables at both known geometries, for tests
// that exercise shared kernels without a model extension.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace gufo::models::qwen4exp::rocm::testing {

/// DefaultOps<G>() of the known geometry whose stream is `hidden` wide
/// (2560: Flash-Next, 2048: Qwen4-35B-A3B).
[[nodiscard]] const Qwen4expOps& OpsForHidden(std::uint32_t hidden);

/// Number of `values` whose RopeSinCos differs in any bit from the device
/// library's sincosf, compared on the device.
[[nodiscard]] std::size_t RopeSinCosMismatches(const float* values,
                                               std::size_t count);

/// Leaves neither instructions nor data of earlier launches in the GPU's
/// caches: 64 KiB of code and `bytes` of reads, as the kernels between two
/// of a decode step's mixers do.
void EvictCaches(const void* data, std::size_t bytes, hipStream_t stream);

/// Fills the room of `blocks` workgroups, two per workgroup processor, until
/// the host clears `*hold` or `ticks` of 10 ns have passed. Each adds one to
/// `*started`; both words are coherent host memory.
void OccupyGpu(int blocks, const std::uint32_t* hold, std::uint32_t* started,
               std::uint64_t ticks, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm::testing

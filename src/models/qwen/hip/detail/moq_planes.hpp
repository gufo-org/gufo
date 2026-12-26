#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_MOQ_PLANES_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_MOQ_PLANES_HPP_

#include <hip/hip_runtime.h>

#include <string>
#include <vector>

#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

/// Mixture of Quants (https://doi.org/10.20944/preprints202610.2435.v1): the
/// base plane is the 4-bit model as loaded (`base`, in device memory) and the
/// residual plane is what the base misses of the 8-bit model (`reference`,
/// read from its GGUF mapping), quantized again to IQ4_NL:
///
///     residual = IQ4_NL(dequantize(reference) - dequantize(base))
///
/// for the token embedding, the output head and each layer's attention, SSM
/// and FFN projections. A tensor the two files store in the same format gets
/// no residual (its ref stays empty). `residual` receives the planes, each an
/// owned allocation appended to `regions`; the reference pages are released
/// as each tensor is done.
[[nodiscard]] bool BuildMixtureOfQuantsResidual(
    const models::QwenModelWeights& base,
    const models::QwenModelWeights& reference,
    models::QwenModelWeights& residual,
    std::vector<QwenGpuWeightRegion>& regions, std::string* error_msg);

/// Writes `blocks` 32-value IQ4_NL blocks (18 bytes each) of
/// IQ4_NL(reference - base) to `residual`, on `stream`. `reference` is a
/// device copy of a Q8_0, BF16, F16 or F32 tensor and `base` a device tensor
/// of the same shape in a 4- to 8-bit GGUF format. False for other formats.
[[nodiscard]] bool LaunchMoqResidual(core::GgmlType reference_type,
                                     const void* reference,
                                     core::GgmlType base_type, const void* base,
                                     std::size_t blocks, void* residual,
                                     hipStream_t stream);

/// Writes the top-1 minus top-2 softmax probability of each of `rows`
/// contiguous rows of `vocab` device logits to the device floats `margins`,
/// on `stream`.
[[nodiscard]] bool LaunchMoqMargins(const float* logits, std::size_t rows,
                                    std::size_t vocab, float* margins,
                                    hipStream_t stream);

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_MOQ_PLANES_HPP_

#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_

#include <cstdint>
#include <deque>
#include <memory>
#include <string>

#include "src/models/qwen38_flash_next/stages.hpp"
#include "src/models/qwen38_flash_next/weight_source.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::ext::qwen::flash_next {

/// The format_state of an I4R128 expert tensor: its input and output sign
/// vectors, on the device once uploaded.
struct I4rExperts {
  TensorRef in_signs;
  TensorRef out_signs;
  std::uint32_t used{0};
  const void* in{nullptr};   ///< device f16 [cols]
  const void* out{nullptr};  ///< device f16 [rows]
};

/// Gives the I4R128 expert tensors of `weights` a format_state kept in
/// `states`; fails for a geometry the kernels are not built for.
bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error);
/// Uploads a tensor TagI4rExperts tagged, in the layout the kernels read.
Tensor UploadI4rExperts(const TensorRef& tensor, UploadContext& upload);
/// The GGUF stages, which also run the MoE FFN of I4R128 expert layers.
std::unique_ptr<Stages> CreateI4rStages();

}  // namespace gufo::ext::qwen::flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_

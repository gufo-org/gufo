#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_

#include <cstdint>
#include <deque>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// The format_state of an I4R128 expert tensor: its input and output sign
/// vectors, on the device once uploaded.
struct I4rExperts {
  TensorRef in_signs;
  TensorRef out_signs;
  std::uint32_t used{0};
  const void* in{nullptr};   ///< device f16 [cols]
  const void* out{nullptr};  ///< device f16 [rows]
};

/// Gives the I4R128 expert tensors of layer `l` (a trunk layer or the MTP
/// draft block, of config `c`) a format_state kept in `states`, which must
/// outlive them; fails for a geometry the kernels are not built for.
bool TagI4rLayer(const Config& c, ::gufo::models::qwen4exp::LayerWeights& l,
                 std::deque<I4rExperts>& states, std::string* error);
/// TagI4rLayer for every trunk layer of `weights`.
bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error);
/// Uploads a tensor TagI4rExperts tagged, in the layout the kernels read.
Tensor UploadI4rExperts(const TensorRef& tensor, UploadContext& upload);
/// `inner` with its I4R128 expert tensors tagged on BindTrunk and uploaded by
/// UploadI4rExperts; everything else is forwarded.
std::unique_ptr<WeightSource> WithI4rExperts(
    std::unique_ptr<WeightSource> inner);
/// The GGUF stages, which also run the MoE FFN of I4R128 expert layers.
std::unique_ptr<Stages> CreateI4rStages();

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_

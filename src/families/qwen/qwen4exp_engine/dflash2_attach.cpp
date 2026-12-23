// Attaching a DFlash2 drafter to the trunk (Model::OpenDflash2): the drafter
// reads the trunk's own embedding and head rows instead of copies.
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp {

bool Model::OpenDflash2(const std::string& path, bool planar_head,
                        std::string* error_msg) {
  const Config& c = weights_->config;
  // The drafter reads the trunk's own rows: a BF16 embedding as stored
  // (else the trunk's Q8_0 copy) and a Q6_K head as stored (else the
  // Q8_0 output()).
  const auto& embd = device_->token_embd();
  const bool embd_bf16 = embd.type == core::GgmlType::kBF16;
  const bool head_q6k = !device_->output_q6k().empty();
  rocm::DeviceTensor head =
      head_q6k ? device_->output_q6k() : device_->output();
  if (head.format_state != nullptr) {
    // The drafter scores Q8_0 head rows: the source's GGUF copy of a head
    // the kernels read in its own format.
    ext::qwen::qwen4exp::Tensor copy;
    if (!source_->DraftHead(rocm::ToTensor(head), &copy, error_msg))
      return false;
    if (!copy.empty())
      head = rocm::FromTensor(copy);
  }
  if ((!embd_bf16 && embd.type != core::GgmlType::kQ8_0) ||
      head.type != (head_q6k ? core::GgmlType::kQ6_K : core::GgmlType::kQ8_0) ||
      head.format_state != nullptr || embd.cols != c.hidden_size ||
      head.cols != c.hidden_size) {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 needs a BF16 or Q8_0 token embedding and a Q6_K or Q8_0 "
          "output head";
    return false;
  }
  dflash_ =
      Dflash2::Open(path,
                    {.token_embd = embd.data,
                     .output = head.data,
                     .embd_bf16 = embd_bf16,
                     .head_q6k = head_q6k,
                     .width = static_cast<int>(c.hidden_size),
                     .layers = static_cast<int>(c.num_layers),
                     .vocab = static_cast<int>(c.vocab_size),
                     .prefix = d2_subset_ ? static_cast<int>(draft_prefix_) : 0,
                     .output_planar = planar_head &&
                                      head.data == device_->target_head().data},
                    error_msg);
  return dflash_ != nullptr;
}

}  // namespace gufo::models::qwen4exp

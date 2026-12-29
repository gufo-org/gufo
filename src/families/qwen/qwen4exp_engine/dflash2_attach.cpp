// Attaching a DFlash2 drafter to the trunk (Model::OpenDflash2): the drafter
// reads the trunk's own embedding and head rows instead of copies. And what a
// session hands it: the kept rows' features, and the chances its width rule
// takes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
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

const Dflash2Calibration& Session::D2Chances(
    const Dflash2::Request& rq, std::array<float, Dflash2::kMaxDraft>& p) {
  const auto& fit = model_->traits().dflash2_policy().sampled_fit;
  if (rq.sampled && !rq.constrained && fit) {
    Dflash2SampledChances(rq, *fit, p.data());
    return Dflash2Calibration::Given();
  }
  p = rq.top;
  return rq.sampled ? d2_cal_sampled_ : D2Calibration();
}

void Session::D2Commit(bool prompt, std::size_t pos0, std::uint32_t keep,
                       std::uint32_t offset) {
  if (!D2Enabled() || keep == 0)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(prompt);
  // the captured range holding the last kept row, from its start
  const std::uint32_t end = offset + keep;
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (end - 1 >= f.ranges[i].first &&
        end - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  if (f.data == nullptr || range == nullptr) {
    // no features: the context restarts after these rows
    d2_.first = d2_.valid = pos0 + keep;
    return;
  }
  // only the last window of rows is ever read
  const std::uint32_t lo =
      std::max({offset, range->first,
                end > Dflash2::kWindow
                    ? end - static_cast<std::uint32_t>(Dflash2::kWindow)
                    : 0U});
  model_->dflash_->Inject(
      exec.stream(), d2_,
      f.data + static_cast<std::size_t>(range->row + (lo - range->first)) *
                   model_->dflash_->FeatureValues(),
      pos0 + (lo - offset), static_cast<int>(end - lo));
}

}  // namespace gufo::models::qwen4exp

#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"

#include <hip/hip_runtime.h>

#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

namespace rocm = ::gufo::models::qwen4exp::rocm;

const I4rExperts* State(const Tensor& t) {
  return static_cast<const I4rExperts*>(t.format_state());
}

class DefaultWithI4r final : public Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return kDefaultRecurrentState;
  }

  std::size_t ScratchBytes(const Limits& limits) const override {
    // Every I4R128 layer, the MTP draft block's too (its config matches the
    // trunk's), has the same expert geometry: the first one sizes the region.
    std::vector<Layer> layers(limits.layers.begin(), limits.layers.end());
    if (limits.mtp.valid())
      layers.push_back(limits.mtp);
    for (const Layer& layer : layers) {
      const Tensor gate = layer.tensor(TensorId::kFfnGateExps);
      if (State(gate) == nullptr)
        continue;
      const std::size_t slots =
          std::size_t{limits.max_batch} * State(gate)->used;
      const std::size_t experts = gate.experts();
      up_counters_ = slots * (gate.rows() / 128);
      // Counters, then the prompt-pass grouping (all 4-byte words) and the
      // rotated input (f16).
      std::size_t words =
          up_counters_ + std::size_t{limits.max_batch} * (gate.cols() / 128);
      offsets_.clear();
      for (const std::size_t n :
           {experts + 1, experts, slots,
            2 * std::size_t{rocm::I4rPromptItems(slots, experts)},
            std::size_t{1}}) {
        words = (words + 3) / 4 * 4;  // 16-byte aligned regions
        offsets_.push_back(words);
        words += n;
      }
      words = (words + 3) / 4 * 4;
      offsets_.push_back(words);
      return words * 4 + std::size_t{limits.max_batch} * gate.cols() * 2;
    }
    return 0;
  }

  bool Attach(const Attachment& attachment, std::string* error) override {
    counters_ = static_cast<unsigned*>(attachment.scratch);
    if (counters_ == nullptr ||
        (hipMemsetAsync(counters_, 0, attachment.scratch_bytes,
                        attachment.stream) == hipSuccess &&
         hipStreamSynchronize(attachment.stream) == hipSuccess))
      return true;
    *error = "I4R128 arrival counters could not be cleared";
    return false;
  }

  bool MoeDefersEpilogue(const StageContext& ctx) override {
    return State(ctx.layer.tensor(TensorId::kFfnGateExps)) == nullptr &&
           ctx.defaults.MoeDefersEpilogue(ctx);
  }

  bool MoeFfn(const StageContext& ctx, const MoeRouting& routing,
              const float* x, float* out) override {
    const Tensor gate = ctx.layer.tensor(TensorId::kFfnGateExps);
    if (State(gate) == nullptr)
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    const Tensor up = ctx.layer.tensor(TensorId::kFfnUpExps);
    const Tensor down = ctx.layer.tensor(TensorId::kFfnDownExps);
    if (!ctx.defaults.SharedExpert(ctx, routing, x, routing.overlap))
      return false;
    const auto half = [](const void* p) {
      return static_cast<const __half*>(p);
    };
    const rocm::I4rExpertArgs a{
        .gate = static_cast<const std::uint8_t*>(gate.data()),
        .up = static_cast<const std::uint8_t*>(up.data()),
        .down = static_cast<const std::uint8_t*>(down.data()),
        .n_experts = gate.experts(),
        .su_experts = half(State(gate)->in),
        .sv_gate = half(State(gate)->out),
        .sv_up = half(State(up)->out),
        .su_down = half(State(down)->in),
        .sv_down = half(State(down)->out),
        .x = x,
        .ids = routing.ids,
        .weights = routing.weights,
        .shared_out = routing.scratch.shared_out,
        .shared_gate = routing.router + routing.num_experts,
        .shared_gate_stride = routing.router_stride,
        .gate_part = routing.scratch.gate,
        .up_part = routing.scratch.up,
        .down_part = routing.scratch.down,
        .up_counters = counters_,
        .down_counters = counters_ + up_counters_,
        .out = out,
        .hidden = gate.cols(),
        .ff = gate.rows(),
        .used = routing.used,
        .n_tokens = ctx.n_tokens,
        .group_offsets = Words<std::int32_t>(0),
        .group_cursor = Words<std::int32_t>(1),
        .group_slots = Words<std::int32_t>(2),
        .group_items = Words<int2>(3),
        .group_n_items = Words<std::int32_t>(4),
        .xr = Words<__half>(5)};
    if (rocm::I4rGateUp(a, ctx.stream) && ctx.defaults.JoinSide(ctx) &&
        rocm::I4rDown(a, ctx.stream))
      return true;
    if (ctx.error != nullptr && ctx.error->empty())
      *ctx.error = "I4R128 expert launch failed";
    return false;
  }

private:
  template<typename T>
  T* Words(std::size_t i) const {
    return reinterpret_cast<T*>(counters_ + offsets_[i]);
  }

  mutable std::size_t up_counters_{0};
  mutable std::vector<std::size_t> offsets_;
  unsigned* counters_{nullptr};
};

/// Tags and uploads I4R128 experts in front of another source.
class I4rWeightSource final : public WeightSource {
public:
  explicit I4rWeightSource(std::unique_ptr<WeightSource> inner)
      : inner_(std::move(inner)) {}

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    return inner_->Probe(model_path);
  }
  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    return inner_->Open(model_path, mtp_path, error);
  }
  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    return inner_->BindTrunk(weights, error) &&
           TagI4rExperts(*weights, i4r_, error);
  }
  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    return inner_->BindMtp(trunk, mtp, error) &&
           TagI4rLayer(mtp->config, mtp->block, i4r_, error);
  }
  std::unique_ptr<::gufo::tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    return inner_->Tokenizer(config, error);
  }
  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    return inner_->Ngram(weights, error);
  }
  [[nodiscard]] std::span<const ::gufo::core::GgufMappedRegion> Regions(
      bool mtp) const override {
    return inner_->Regions(mtp);
  }
  void UploadDone(bool measuring) override { inner_->UploadDone(measuring); }
  Tensor Upload(const TensorRef& tensor, const UploadHint& hint,
                UploadContext& upload) override {
    for (const I4rExperts& s : i4r_) {
      if (tensor.format_state == &s)
        return UploadI4rExperts(tensor, upload);
    }
    return inner_->Upload(tensor, hint, upload);
  }
  bool DraftHead(const Tensor& output, Tensor* head,
                 std::string* error) override {
    return inner_->DraftHead(output, head, error);
  }
  [[nodiscard]] std::string Identity() const override {
    return inner_->Identity();
  }
  [[nodiscard]] std::string DraftIdentity() const override {
    return inner_->DraftIdentity();
  }
  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& model_path) const override {
    return inner_->NativeContextLength(model_path);
  }
  [[nodiscard]] std::string MtpPath(
      const std::string& model_path,
      const std::string& requested) const override {
    return inner_->MtpPath(model_path, requested);
  }
  [[nodiscard]] std::string ModelName() const override {
    return inner_->ModelName();
  }
  [[nodiscard]] std::string VisionPath(
      const std::string& model_path) const override {
    return inner_->VisionPath(model_path);
  }
  [[nodiscard]] std::uint32_t PreferredPrefillChunk() const override {
    return inner_->PreferredPrefillChunk();
  }

private:
  std::unique_ptr<WeightSource> inner_;
  std::deque<I4rExperts> i4r_;
};

}  // namespace

bool TagI4rLayer(const Config& c, models::qwen4exp::LayerWeights& l,
                 std::deque<I4rExperts>& states, std::string* error) {
  const auto& r = l.rotation;
  if (!r.rotated)
    return true;
  if (!rocm::I4rExpertsSupported(c.hidden_size, c.expert_ff)) {
    *error = "no I4R128 expert kernels for hidden " +
             std::to_string(c.hidden_size) + ", expert width " +
             std::to_string(c.expert_ff);
    return false;
  }
  const std::uint32_t used = c.num_experts_used;
  l.ffn_gate_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_gate, used);
  l.ffn_up_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_up, used);
  l.ffn_down_exps.format_state =
      &states.emplace_back(r.su_down, r.sv_down, used);
  return true;
}

std::unique_ptr<WeightSource> WithI4rExperts(
    std::unique_ptr<WeightSource> inner) {
  return std::make_unique<I4rWeightSource>(std::move(inner));
}

bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error) {
  for (auto& l : weights.layers) {
    if (!TagI4rLayer(weights.config, l, states, error))
      return false;
  }
  return true;
}

Tensor UploadI4rExperts(const TensorRef& t, UploadContext& upload) {
  auto& s = *static_cast<I4rExperts*>(const_cast<void*>(t.format_state));
  const std::size_t blocks = t.experts * t.rows * (t.cols / 128);
  void* data = nullptr;
  void* in = nullptr;
  void* out = nullptr;
  if (!upload.Allocate(&data, blocks * 66) ||
      !upload.Allocate(&in, s.in_signs.cols * 2) ||
      !upload.Allocate(&out, s.out_signs.cols * 2)) {
    upload.Fail("I4R128 expert allocation failed");
    return {};
  }
  if (upload.Measuring())
    return {};
  // Codes and scales are separated on the device, from a staged copy.
  void* staged = nullptr;
  const bool ok =
      hipMalloc(&staged, blocks * 66) == hipSuccess &&
      upload.CopyFromRegion(s.in_signs.shard, s.in_signs.file_offset,
                            s.in_signs.cols * 2, in) &&
      upload.CopyFromRegion(s.out_signs.shard, s.out_signs.file_offset,
                            s.out_signs.cols * 2, out) &&
      upload.CopyFromRegion(t.shard, t.file_offset, blocks * 66, staged) &&
      upload.Finish() && rocm::I4rRepack(staged, data, blocks, nullptr) &&
      hipDeviceSynchronize() == hipSuccess;
  (void)hipFree(staged);
  if (!ok) {
    upload.Fail("I4R128 expert upload failed");
    return {};
  }
  s.in = in;
  s.out = out;
  return Tensor(data, t.type, t.cols, t.rows, t.experts, &s);
}

std::unique_ptr<Stages> CreateI4rStages() {
  return std::make_unique<DefaultWithI4r>();
}

}  // namespace gufo::ext::qwen::qwen4exp

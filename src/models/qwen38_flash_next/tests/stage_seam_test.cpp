// The stage and weight-source seam (stages.hpp, weight_source.hpp) on real
// weights. A weight source wrapping the GGUF one tags projections with a
// format_state, and stages that forward to the GGUF defaults run them:
//
// - neutral: only the output head is tagged (it reaches Linear on every
//   route, and the draft tables through DraftHead/UseDraftSource), one mixer
//   norm is served as a host-shard payload, and PromptLayer re-sets a layer
//   to its own tensors. Logits must be bit-identical to the default model.
// - routing: one attention layer's q/k/v, one GDN layer's qkv/z and one
//   layer's routed and shared experts are tagged as well. Tagging leaves
//   their stacked and fused GGUF routes (F16/WMMA prompt tiles, fused
//   gate/up), so logits round differently and greedy text may drift from the
//   default model. Its first greedy tokens must match the default model's,
//   and its MTP decoding must reproduce its own AR greedy text.
//
// - converted: every Q8_0 projection is served as a registered tensor format
//   the upload converts back to Q8_0. Logits must be bit-identical.
//
// Each run asserts that the hooks it relies on were called. The neutral run
// also binds through Config::Validated and serves the PLE table through
// NgramTable::OpenEncoded with a decoder of the GGUF rows; a last load
// builds the serving runner from the non-GGUF entry point.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/ext/continuation.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/gguf/cpp/gguf_identity.hpp"
#include "src/models/qwen38_flash_next/runner.hpp"
#include "src/models/qwen38_flash_next/tests/flash_next_options.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/support/model_path.hpp"

namespace fn = gufo::ext::qwen::qwen4exp;
namespace qfn = gufo::models::qwen4exp;

namespace {

constexpr std::uint32_t kContext = 1024;
constexpr std::size_t kDecodeSteps = 6;
constexpr std::size_t kMtpTokens = 24;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

/// The format_state of a tagged tensor: its GGUF encoding.
struct Format {
  gufo::core::GgmlType type;
};

struct Counters {
  std::atomic<int> ngram_rows{0};
  mutable int native_context_reads{0};
  int validated{0};
  int converted{0};
  int upload_walks_done{0};
  int uploads{0};
  int draft_heads{0};
  int linear{0};
  int groups{0};
  int prompt_layers{0};
  int prompt_layers_used{0};
  int prompt_rows_missing{0};
  int moe_on_prompt_copy{0};
  int linear_with_layer{0};
};

enum class Mode { kNeutral, kRouting, kConverted };

/// Q8_0 rows as a registered format. Encoding their values as Q8_0 again gives
/// the same bytes, so converted tensors must run bit-identically.
bool DecodeQ8Rows(const gufo::quant::TensorFormatMatrix& m,
                  std::uint64_t first_row, std::uint64_t rows,
                  float* out) noexcept {
  gufo::quant::DequantizeQ8_0(m.data + first_row * (m.cols / 32) * 34, out,
                              rows * m.cols);
  return true;
}

/// The GGUF PLE row formats, decoded the way NgramTable decodes them.
qfn::NgramRowDecoder GgufRows(gufo::core::GgmlType type, std::uint32_t dim,
                              std::atomic<int>& rows) {
  return [type, dim, &rows](const std::uint8_t* src, std::uint32_t row,
                            float* dst) {
    (void)row;
    rows.fetch_add(1, std::memory_order_relaxed);
    if (type == gufo::core::GgmlType::kIQ4_NL) {
      gufo::quant::DequantizeIQ4_NL(src, dst, dim);
    } else if (type == gufo::core::GgmlType::kQ8_0) {
      gufo::quant::DequantizeQ8_0(src, dst, dim);
    } else {
      for (std::uint32_t i = 0; i < dim; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + 2 * i, 2);
        const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
        std::memcpy(dst + i, &f, sizeof(float));
      }
    }
  };
}

class TaggingSource final : public fn::WeightSource {
public:
  TaggingSource(Mode mode, Counters& counters)
      : inner_(fn::CreateGgufWeightSource("Qwen3.8-Flash-Next")),
        mode_(mode),
        c_(counters) {}

  [[nodiscard]] bool Probe(const std::string& path) const override {
    return inner_->Probe(path);
  }
  bool Open(const std::string& path, const std::string& mtp,
            std::string* error) override {
    return inner_->Open(path, mtp, error);
  }
  bool BindTrunk(qfn::ModelWeights* w, std::string* error) override {
    if (!inner_->BindTrunk(w, error))
      return false;
    // What another format's binder calls on the Config it builds.
    auto checked = qfn::Config::Validated(w->config, true, error);
    if (!checked)
      return false;
    w->config = *checked;
    ++c_.validated;
    if (mode_ == Mode::kConverted) {
      Convert(w->output);
      for (auto& l : w->layers) {
        for (auto* t : {&l.hc_attn.down, &l.hc_attn.inject, &l.hc_attn.up,
                        &l.hc_ffn.down,  &l.hc_ffn.inject,  &l.hc_ffn.up,
                        &l.ssm_qkv,      &l.ssm_gate,       &l.ssm_alpha,
                        &l.ssm_beta,     &l.ssm_out,        &l.attn_q,
                        &l.attn_k,       &l.attn_v,         &l.attn_out,
                        &l.indexer_q,    &l.indexer_k,      &l.ffn_gate_exps,
                        &l.ffn_up_exps,  &l.ffn_down_exps,  &l.shexp_gate,
                        &l.shexp_up,     &l.shexp_down})
          Convert(*t);
      }
      return true;
    }
    Tag(w->output);
    // A host payload: the first mixer norm, copied out of its mapping.
    auto& norm = w->layers[0].hc_attn.norm;
    host_.assign(
        static_cast<const std::uint8_t*>(norm.data),
        static_cast<const std::uint8_t*>(norm.data) + norm.SizeBytes());
    norm.data = host_.data();
    norm.shard = qfn::kHostShard;
    if (mode_ == Mode::kRouting) {
      for (std::size_t il = 0; il < w->layers.size(); ++il) {
        auto& l = w->layers[il];
        if (!l.linear && attention_layer_ < 0) {
          attention_layer_ = static_cast<int>(il);
          Tag(l.attn_q);
          Tag(l.attn_k);
          Tag(l.attn_v);
        }
        if (l.linear && linear_layer_ < 0) {
          linear_layer_ = static_cast<int>(il);
          Tag(l.ssm_qkv);
          Tag(l.ssm_gate);
        }
      }
      auto& l = w->layers[moe_layer_];
      for (auto* t : {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps,
                      &l.shexp_gate, &l.shexp_up, &l.shexp_down})
        Tag(*t);
    }
    return true;
  }
  bool BindMtp(const qfn::Config& trunk, qfn::MtpWeights* mtp,
               std::string* error) override {
    return inner_->BindMtp(trunk, mtp, error);
  }
  std::unique_ptr<gufo::tokenization::QwenTokenizer> Tokenizer(
      const qfn::Config& config, std::string* error) override {
    return inner_->Tokenizer(config, error);
  }
  std::unique_ptr<qfn::NgramTable> Ngram(const qfn::ModelWeights& w,
                                         std::string* error) override {
    if (mode_ != Mode::kNeutral)
      return inner_->Ngram(w, error);
    const auto& t = w.ple_table;
    return qfn::NgramTable::OpenEncoded(
        inner_->Regions(false)[t.shard].file_descriptor, t.file_offset, t.rows,
        w.config.ple_head_dim, t.RowBytes(),
        GgufRows(t.type, w.config.ple_head_dim, c_.ngram_rows), error);
  }
  [[nodiscard]] std::span<const gufo::core::GgufMappedRegion> Regions(
      bool mtp) const override {
    return inner_->Regions(mtp);
  }
  void UploadDone(bool measuring) override {
    (void)measuring;
    ++c_.upload_walks_done;
  }
  fn::Tensor Upload(const qfn::TensorRef& t, const fn::UploadHint& hint,
                    fn::UploadContext& up) override {
    (void)hint;
    const auto& format = *static_cast<const Format*>(t.format_state);
    qfn::TensorRef gguf = t;
    gguf.type = format.type;
    gguf.format_state = nullptr;
    const std::size_t size = gguf.SizeBytes();
    constexpr std::size_t kTail = 4096;
    void* p = nullptr;
    if (!up.Allocate(&p, size + kTail)) {
      up.Fail("tagged tensor allocation failed");
      return {};
    }
    if (up.Measuring())
      return {};
    if (!up.CopyFromRegion(t.shard, t.file_offset, size, p) ||
        hipMemsetAsync(static_cast<std::uint8_t*>(p) + size, 0, kTail,
                       nullptr) != hipSuccess) {
      up.Fail("tagged tensor copy failed");
      return {};
    }
    ++c_.uploads;
    // The type is the source's to choose; the upload stores kI32 anyway.
    return {p,
            format.type,
            static_cast<std::uint32_t>(t.cols),
            static_cast<std::uint32_t>(t.rows),
            static_cast<std::uint32_t>(t.experts),
            &format};
  }
  bool DraftHead(const fn::Tensor& output, fn::Tensor* head,
                 std::string* error) override {
    (void)error;
    const auto& format = *static_cast<const Format*>(output.format_state());
    *head = {output.data(), format.type, output.cols(), output.rows()};
    ++c_.draft_heads;
    return true;
  }
  [[nodiscard]] std::string ModelName() const override {
    return inner_->ModelName();
  }
  // The non-GGUF runner entry reads these.
  [[nodiscard]] std::string Identity() const override {
    // Disk cache identities are SHA-256 hex digests.
    const std::string seed = "stage-seam-trunk";
    return gufo::crypto::Sha256Hex(
        {reinterpret_cast<const std::uint8_t*>(seed.data()), seed.size()});
  }
  [[nodiscard]] std::string DraftIdentity() const override {
    return draft_identity_;
  }
  std::string draft_identity_ = std::string(64, 'd');
  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& path) const override {
    ++c_.native_context_reads;
    if (native_override_ != 0)
      return native_override_;
    auto reader = gufo::core::GgufReader::OpenFile(path, nullptr);
    return reader ? reader->GetMetadataUint32("qwen4exp.context_length")
                        .value_or(0)
                  : 0;
  }
  /// Non-zero: the native context to report instead of the artifact's.
  std::uint32_t native_override_{0};
  [[nodiscard]] std::string MtpPath(
      const std::string& path, const std::string& requested) const override {
    (void)path;
    return requested.empty() ? mtp_ : requested;
  }
  std::string mtp_;

  int attention_layer() const { return attention_layer_; }
  int linear_layer() const { return linear_layer_; }
  static constexpr int moe_layer_ = 0;

private:
  void Convert(qfn::TensorRef& t) {
    if (t.empty() || t.type != gufo::core::GgmlType::kQ8_0)
      return;
    static const gufo::quant::TensorFormat kFormat{.id = 200,
                                                   .name = "q8-rows",
                                                   .block_cols = 32,
                                                   .block_bytes = 34,
                                                   .decode = DecodeQ8Rows};
    auto stored = std::make_shared<gufo::quant::FormattedTensor>();
    stored->format = &kFormat;
    stored->name = t.name;
    stored->data = {static_cast<const std::uint8_t*>(t.data), t.SizeBytes()};
    stored->cols = t.cols;
    stored->rows = t.rows;
    stored->matrices = t.experts;
    t.converted = std::move(stored);
    t.shard = qfn::kHostShard;
    ++c_.converted;
  }
  void Tag(qfn::TensorRef& t) {
    formats_.push_back({t.type});
    t.format_state = &formats_.back();
  }

  std::unique_ptr<fn::WeightSource> inner_;
  Mode mode_;
  Counters& c_;
  std::deque<Format> formats_;
  std::vector<std::uint8_t> host_;
  int attention_layer_{-1};
  int linear_layer_{-1};
};

class ForwardingStages final : public fn::Stages {
public:
  ForwardingStages(std::vector<std::uint32_t> layers,
                   std::vector<fn::TensorId> ids, Counters& counters)
      : layers_(std::move(layers)), ids_(std::move(ids)), c_(counters) {}

  [[nodiscard]] std::uint32_t Hooks() const override {
    return fn::kPromptLayers;
  }
  bool Linear(const fn::StageContext& ctx, const fn::Tensor& w,
              const fn::LinearInput& in, float* out) override {
    ++c_.linear;
    if (ctx.layer.valid())
      ++c_.linear_with_layer;
    const auto* format = static_cast<const Format*>(w.format_state());
    if (format == nullptr)
      return ctx.defaults.Linear(ctx, w, in, out);
    const fn::Tensor gguf{w.data(), format->type, w.cols(), w.rows(),
                          w.experts()};
    return ctx.defaults.Linear(ctx, gguf, in, out);
  }
  bool LinearGroup(const fn::StageContext& ctx,
                   std::span<const fn::LinearJob> jobs,
                   const fn::LinearInput& in) override {
    ++c_.groups;
    return fn::Stages::LinearGroup(ctx, jobs, in);
  }
  bool MoeFfn(const fn::StageContext& ctx, const fn::MoeRouting& routing,
              const float* x, float* out) override {
    if (ctx.phase == fn::Phase::kPrompt && Edited(ctx.layer.index()) &&
        ctx.layer.tensor(fn::TensorId::kRouter).data() != nullptr)
      ++c_.moe_on_prompt_copy;
    return ctx.defaults.MoeFfn(ctx, routing, x, out);
  }
  bool PromptLayer(const fn::StageContext& ctx, fn::LayerEdit& edit,
                   bool* use) override {
    ++c_.prompt_layers;
    if (ctx.n_tokens == 0)
      ++c_.prompt_rows_missing;
    *use = Edited(ctx.layer.index());
    if (*use) {
      ++c_.prompt_layers_used;
      // The same tensors again: the view must run exactly as the layer.
      const fn::Layer layer = edit.layer();
      for (const auto id : ids_)
        edit.Set(id, layer.tensor(id));
    }
    return true;
  }

private:
  bool Edited(std::uint32_t il) const {
    return std::find(layers_.begin(), layers_.end(), il) != layers_.end();
  }
  std::vector<std::uint32_t> layers_;
  std::vector<fn::TensorId> ids_;
  Counters& c_;
};

struct ReduceCounters {
  int mixer{0};
  int moe{0};
  bool invalid{false};
  std::uint32_t cols{0};
};

class ReduceHookStages final : public fn::Stages {
public:
  explicit ReduceHookStages(ReduceCounters& counters) : c_(counters) {}

  [[nodiscard]] std::uint32_t Hooks() const override {
    return fn::kNoDecodeGraphs | fn::kNoDecodeOverlap | fn::kReduceOutputs;
  }

  bool ReduceOutput(const fn::StageContext& ctx, float* out, std::uint32_t rows,
                    std::uint32_t cols, fn::StageOutputKind kind) override {
    if (out == nullptr || !ctx.layer.valid() || rows == 0 || cols == 0) {
      c_.invalid = true;
      return false;
    }
    if (c_.cols == 0)
      c_.cols = cols;
    else if (c_.cols != cols)
      c_.invalid = true;
    if (kind == fn::StageOutputKind::kMixer)
      ++c_.mixer;
    else
      ++c_.moe;
    return true;
  }

private:
  ReduceCounters& c_;
};

struct Result {
  std::vector<float> prefill;
  std::vector<std::vector<float>> decode;
  std::vector<std::int32_t> ar_tokens;
  std::vector<std::int32_t> mtp_tokens;
};

std::string Prompt() {
  std::string text = "Shipping manifest.\n";
  for (int i = 0; i < 24; ++i)
    text += "Crate " + std::to_string(i) + " weighs " +
            std::to_string(i * 37 % 91 + 5) + " kg and holds part " +
            std::to_string(i * 13 % 29) + ".\n";
  return text + "Which crate is the heaviest? Explain briefly.";
}

Result Run(const std::string& path, const std::string& mtp,
           std::unique_ptr<fn::Stages> stages,
           std::unique_ptr<fn::WeightSource> source,
           const std::function<void(const qfn::Model&)>& inspect = {}) {
  std::string error;
  qfn::ModelOptions options;
  options.max_context = kContext;
  options.mtp_model_path = mtp;
  auto model =
      qfn::Model::Load(path, qwen38_flash_next_test::FlashNext(options),
                       std::move(stages), std::move(source), &error);
  Require(model != nullptr, "load: " + error);
  if (inspect)
    inspect(*model);
  const auto prompt = model->Tokenize(Prompt());
  Result r;
  {
    auto session = model->CreateSession(
        gufo::core::SessionMode::kAutoregressive, kContext, &error);
    Require(session != nullptr, error);
    Require(session->Sync(prompt, &error), error);
    r.prefill.assign(session->Logits().begin(), session->Logits().end());
    for (std::size_t i = 0; i < kMtpTokens; ++i) {
      const auto logits = session->Logits();
      const auto token = static_cast<std::int32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      r.ar_tokens.push_back(token);
      Require(session->Evaluate(token, &error), error);
      if (i < kDecodeSteps)
        r.decode.emplace_back(session->Logits().begin(),
                              session->Logits().end());
    }
  }
  {
    auto session = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                        kContext, &error);
    Require(session != nullptr, error);
    Require(session->Sync(prompt, &error), error);
    gufo::sampling::SamplerState sampler(
        {}, std::vector<gufo::sampling::TokenId>(prompt.begin(), prompt.end()));
    while (r.mtp_tokens.size() < kMtpTokens) {
      qfn::Session::DecodeResult step;
      Require(session->DecodeStep(kMtpTokens - r.mtp_tokens.size(), sampler,
                                  &step, &error, false),
              error);
      Require(!step.tokens.empty(), "MTP step produced no tokens");
      r.mtp_tokens.insert(r.mtp_tokens.end(), step.tokens.begin(),
                          step.tokens.end());
    }
    r.mtp_tokens.resize(kMtpTokens);
  }
  return r;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float d = 0.0F;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

}  // namespace

int main() {
  const std::string model_path =
      gufo::testing::ModelPath(
          "flash-next-q4/UD-Q4_K_XL/"
          "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
          "QWEN38_FLASH_NEXT_MODEL")
          .string();
  const char* model = model_path.empty() ? nullptr : model_path.c_str();
  const std::string head_path =
      gufo::testing::ModelPath(
          "flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
          "QWEN38_FLASH_NEXT_MTP_MODEL")
          .string();
  const char* head = head_path.empty() ? nullptr : head_path.c_str();
  if (!model || !*model || !head || !*head) {
    std::cerr << "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL "
                 "are not set; skipping\n";
    return 77;
  }
  try {
    const Result reference = Run(model, head, nullptr, nullptr);
    bool passed = true;
    const auto check = [&](bool ok, const std::string& what) {
      std::cout << what << ',' << (ok ? "PASS" : "FAIL") << '\n';
      passed = ok && passed;
    };

    {
      Counters c;
      // Layer 0's PLE-free tensors re-set on its prompt view.
      auto stages = std::make_unique<ForwardingStages>(
          std::vector<std::uint32_t>{0},
          std::vector<fn::TensorId>{fn::TensorId::kRouter,
                                    fn::TensorId::kFfnGateExps,
                                    fn::TensorId::kShexpDown},
          c);
      auto source = std::make_unique<TaggingSource>(Mode::kNeutral, c);
      source->draft_identity_.clear();
      // The runner's cache identities, resolved over this source.
      const auto identities = [&](const qfn::Model& loaded) {
        std::string error;
        qfn::Qwen4expCacheIdentities own;
        const std::string seed = loaded.ArtifactIdentity() + ":mtp";
        check(qfn::ResolveWeightSourceIdentities(loaded, true, true, model,
                                                 &own, &error) &&
                  own.model == loaded.ArtifactIdentity() &&
                  own.draft ==
                      gufo::crypto::Sha256Hex(
                          {reinterpret_cast<const std::uint8_t*>(seed.data()),
                           seed.size()}) &&
                  own.model_scheme == fn::kWeightSourceIdentityScheme,
              "identity,own_draft_derived");
        qfn::Qwen4expCacheIdentities separate;
        auto draft = gufo::core::GgufReader::OpenFile(head, nullptr);
        check(draft &&
                  qfn::ResolveWeightSourceIdentities(loaded, true, false, head,
                                                     &separate, &error) &&
                  separate.draft == gufo::core::GgufIdentityHex(*draft) &&
                  separate.draft_scheme == gufo::ext::kGgufIdentityScheme,
              "identity,separate_gguf_draft");
        qfn::Qwen4expCacheIdentities malformed{"not-a-digest"};
        check(!qfn::ResolveWeightSourceIdentities(loaded, false, true, model,
                                                  &malformed, &error) &&
                  error.find("SHA-256") != std::string::npos,
              "identity,malformed_rejected");
      };
      const Result r =
          Run(model, head, std::move(stages), std::move(source), identities);
      check(Same(r.prefill, reference.prefill), "neutral,prefill_bitwise");
      bool decode_same = r.decode.size() == reference.decode.size();
      for (std::size_t i = 0; decode_same && i < r.decode.size(); ++i)
        decode_same = Same(r.decode[i], reference.decode[i]);
      check(decode_same, "neutral,decode_bitwise");
      check(r.ar_tokens == reference.ar_tokens, "neutral,ar_tokens");
      check(r.mtp_tokens == reference.mtp_tokens, "neutral,mtp_tokens");
      check(c.uploads == 1 && c.draft_heads == 1, "neutral,upload_hooks");
      check(c.linear > 0 && c.linear_with_layer == 0, "neutral,linear_hook");
      check(c.prompt_layers > 0 && c.prompt_layers_used > 0 &&
                c.prompt_rows_missing == 0,
            "neutral,prompt_layer_hook");
      check(c.moe_on_prompt_copy > 0, "neutral,prompt_copy_layer_handle");
      check(c.validated == 1, "neutral,config_validated");
      check(c.upload_walks_done == 2, "neutral,upload_done");
      check(c.ngram_rows.load() > 0, "neutral,encoded_ngram_rows");
    }
    {
      Counters c;
      const Result r =
          Run(model, head, nullptr,
              std::make_unique<TaggingSource>(Mode::kConverted, c));
      std::cout << "converted,tensors," << c.converted << '\n';
      check(c.converted > 0, "converted,some_tensors");
      check(Same(r.prefill, reference.prefill), "converted,prefill_bitwise");
      check(r.decode == reference.decode, "converted,decode_bitwise");
      check(r.ar_tokens == reference.ar_tokens, "converted,ar_tokens");
      check(r.mtp_tokens == reference.mtp_tokens, "converted,mtp_tokens");
    }
    {
      ReduceCounters rc;
      auto stages = std::make_unique<ReduceHookStages>(rc);
      const Result r = Run(model, head, std::move(stages), nullptr);
      float diff = MaxDiff(r.prefill, reference.prefill);
      for (std::size_t i = 0;
           i < std::min(r.decode.size(), reference.decode.size()); ++i)
        diff = std::max(diff, MaxDiff(r.decode[i], reference.decode[i]));
      std::cout << "reduce,max_logit_difference," << diff << '\n';
      check(std::isfinite(diff) && diff < 3.0F,
            "reduce,max_logit_difference_bounded");
      check(std::equal(r.ar_tokens.begin(), r.ar_tokens.begin() + kDecodeSteps,
                       reference.ar_tokens.begin()),
            "reduce,first_ar_tokens");
      check(r.mtp_tokens == r.ar_tokens, "reduce,mtp_equals_ar");
      check(!rc.invalid && rc.cols > 0 && rc.mixer > 0 && rc.moe >= rc.mixer,
            "reduce,hooks");
    }
    {
      Counters c;
      auto source = std::make_unique<TaggingSource>(Mode::kRouting, c);
      // The prompt view of the tagged MoE layer re-sets its experts.
      std::vector<std::uint32_t> edited{TaggingSource::moe_layer_};
      auto stages = std::make_unique<ForwardingStages>(
          edited,
          std::vector<fn::TensorId>{
              fn::TensorId::kFfnGateExps, fn::TensorId::kFfnUpExps,
              fn::TensorId::kFfnDownExps, fn::TensorId::kShexpGate,
              fn::TensorId::kShexpUp, fn::TensorId::kShexpDown},
          c);
      const Result r = Run(model, head, std::move(stages), std::move(source));
      float diff = MaxDiff(r.prefill, reference.prefill);
      for (std::size_t i = 0;
           i < std::min(r.decode.size(), reference.decode.size()); ++i)
        diff = std::max(diff, MaxDiff(r.decode[i], reference.decode[i]));
      std::cout << "routing,max_logit_difference," << diff << '\n';
      check(std::equal(r.ar_tokens.begin(), r.ar_tokens.begin() + kDecodeSteps,
                       reference.ar_tokens.begin()),
            "routing,first_ar_tokens");
      check(r.mtp_tokens == r.ar_tokens, "routing,mtp_equals_ar");
      // Output head + q/k/v + qkv/z + three routed + three shared.
      check(c.uploads == 12 && c.draft_heads == 1, "routing,upload_hooks");
      check(c.groups > 0 && c.linear > 0 && c.linear_with_layer == 0,
            "routing,linear_hooks");
      check(c.prompt_layers_used > 0 && c.moe_on_prompt_copy > 0,
            "routing,prompt_layer_hook");
    }
    {
      // A native context that is not the artifact's fails once the model is
      // bound, instead of silently resizing YaRN.
      Counters c;
      auto source = std::make_unique<TaggingSource>(Mode::kNeutral, c);
      source->mtp_ = head;
      source->native_override_ = 131072;
      gufo::ext::TextRunnerOptions options;
      options.model_path = model;
      options.max_context = kContext;
      std::string error;
      const auto runner =
          gufo::models::qwen38_flash_next::CreateQwenFlashNextTextRunner(
              options, nullptr, std::move(source), &error);
      check(runner == nullptr && c.native_context_reads == 1 &&
                error.find("native context") != std::string::npos,
            "runner,native_context_checked");
    }
    {
      // The serving runner over a weight source: context, draft path and
      // cache identities come from the source.
      Counters c;
      auto source = std::make_unique<TaggingSource>(Mode::kNeutral, c);
      source->mtp_ = head;
      // A separate GGUF draft with no DraftIdentity: its GGUF identity.
      source->draft_identity_.clear();
      gufo::ext::TextRunnerOptions options;
      options.model_path = model;
      options.max_context = kContext;
      options.speculative.backend = gufo::ext::TextSpeculativeBackend::kMtp;
      options.disk_cache.directory = "/nonexistent/stage-seam-cache";
      std::string error;
      const auto runner =
          gufo::models::qwen38_flash_next::CreateQwenFlashNextTextRunner(
              options, nullptr, std::move(source), &error);
      check(runner != nullptr && c.uploads == 1 && c.draft_heads == 1 &&
                c.native_context_reads == 1,
            "runner,weight_source_entry");
      if (!runner)
        std::cerr << "runner: " << error << '\n';
    }
    return passed ? 0 : 1;
  } catch (const std::exception& failure) {
    std::cerr << "stage_seam_test: " << failure.what() << '\n';
    return 1;
  }
}

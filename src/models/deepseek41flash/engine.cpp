#include "engine.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <limits>
#include <stdexcept>
#include <utility>

#include "runtime/model_data_internal.h"
#include "runtime/native_internal.h"

namespace gufo::models::deepseek_v41_flash {
namespace {

constexpr std::size_t kErrorCapacity = 512;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

std::vector<int> TakeTokens(ds41_tokens* tokens) {
  std::vector<int> result;
  if (tokens->v != nullptr && tokens->len > 0) {
    result.assign(tokens->v, tokens->v + tokens->len);
  }
  ds41_tokens_free(tokens);
  return result;
}

}  // namespace

Model::Model(ds41_engine* engine, ModelOptions options)
    : engine_(engine),
      options_(std::move(options)),
      lora_model_(std::make_unique<hip::DeviceLoraModel>()) {}

Model::~Model() {
  if (engine_ != nullptr) {
    ds41_engine_close(engine_);
  }
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  if (model_path.empty()) {
    AssignError(error_msg, "DeepSeek V4.1 Flash model path is empty");
    return nullptr;
  }
  if (options.max_context < 2) {
    AssignError(error_msg, "DeepSeek V4.1 Flash context must be at least 2");
    return nullptr;
  }
  if (options.max_context >
      static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
    AssignError(error_msg, "DeepSeek V4.1 Flash context exceeds engine limits");
    return nullptr;
  }

  if (options.prefill_batch != 0 &&
      (options.prefill_batch < DS41_MIN_PREFILL_BATCH ||
       options.prefill_batch > DS41_MAX_PREFILL_BATCH)) {
    AssignError(error_msg,
                "DeepSeek V4.1 Flash prefill batch must be 16 to "
                "4096 tokens");
    return nullptr;
  }

  ds41_engine_options engine_options{};
  engine_options.model_path = model_path.c_str();
  engine_options.prefill_batch = options.prefill_batch;
  engine_options.stream_experts = options.stream_experts;
  engine_options.expert_cache_bytes = options.expert_cache_bytes;
  engine_options.tp = options.tp;
  engine_options.dspark_model_path = options.dspark_model_path.empty()
                                         ? nullptr
                                         : options.dspark_model_path.c_str();

  ds41_engine* engine = nullptr;
  if (ds41_engine_open(&engine, &engine_options) != 0 || engine == nullptr) {
    AssignError(error_msg, "failed to load DeepSeek V4.1 Flash GGUF");
    return nullptr;
  }

  return std::shared_ptr<Model>(new Model(engine, options));
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context < 2 || max_context > options_.max_context ||
      max_context >
          static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
    AssignError(error_msg,
                "DeepSeek V4.1 Flash session context is outside model limits");
    return nullptr;
  }

  ds41_session* session = nullptr;
  if (ds41_session_create(&session, engine_, static_cast<int>(max_context),
                          mode == core::SessionMode::kSpeculative) != 0 ||
      session == nullptr) {
    AssignError(error_msg, "failed to create DeepSeek V4.1 Flash session");
    return nullptr;
  }

  return std::unique_ptr<Session>(new Session(shared_from_this(), session));
}

bool Model::EvaluateBatch(std::span<const SessionBatchItem> items,
                          std::string* error_msg, bool* interrupted) const {
  if (interrupted)
    *interrupted = false;
  if (items.size() < 2 || items.size() > 8) {
    AssignError(error_msg,
                "DeepSeek batch decode requires two to eight sessions");
    return false;
  }

  std::array<ds41_session_batch_item, 8> native_items{};
  std::size_t item_count = 0;
  for (const auto& item : items) {
    if (item.session == nullptr || item.session->model_.get() != this) {
      AssignError(error_msg, "DeepSeek batch contains an incompatible session");
      return false;
    }
    native_items[item_count] = {
        .session = item.session->session_,
        .token = item.token,
    };
    ++item_count;
  }

  std::array<char, kErrorCapacity> error{};
  const int status = ds41_sessions_eval_batch(native_items.data(), item_count,
                                              error.data(), error.size());
  if (status != 0) {
    if (interrupted)
      *interrupted = status == DS41_SESSION_SYNC_INTERRUPTED;
    AssignError(error_msg, error[0] != '\0' ? error.data()
                                            : "DeepSeek batch decode failed");
    return false;
  }
  return true;
}

bool Model::DsparkStepBatch(std::span<const SessionDsparkBatchItem> items,
                            std::string* error_msg, bool* interrupted) const {
  if (interrupted)
    *interrupted = false;
  if (items.empty() || items.size() > 8) {
    AssignError(error_msg,
                "DeepSeek DSpark batch requires one to eight sessions");
    return false;
  }

  std::array<std::array<int, 32>, 8> blocks{};
  std::array<int, 8> produced{};
  std::array<ds41_session_dspark_batch_item, 8> native_items{};
  for (std::size_t index = 0; index < items.size(); ++index) {
    const SessionDsparkBatchItem& item = items[index];
    if (item.session == nullptr || item.session->model_.get() != this ||
        item.emitted == nullptr) {
      AssignError(error_msg,
                  "DeepSeek DSpark batch contains an incompatible session");
      return false;
    }
    if (item.max_tokens == 0 || item.max_draft_tokens == 0) {
      AssignError(error_msg,
                  "DeepSeek DSpark batch needs positive token budgets");
      return false;
    }
    native_items[index] = {
        .session = item.session->session_,
        .emitted = blocks[index].data(),
        .emitted_cap =
            static_cast<int>(std::min(item.max_tokens, blocks[index].size())),
        .max_draft_tokens = item.max_draft_tokens,
        .n_emitted = &produced[index],
        .sampler = item.sampler,
        .stop_at_eos = item.stop_at_eos,
        .nonfinite = item.nonfinite,
    };
  }

  std::array<char, kErrorCapacity> error{};
  const int status = ds41_sessions_dspark_step_batch(
      native_items.data(), items.size(), error.data(), error.size());
  if (status != 0) {
    if (interrupted)
      *interrupted = status == DS41_SESSION_SYNC_INTERRUPTED;
    AssignError(error_msg,
                error[0] != '\0'
                    ? error.data()
                    : "DeepSeek V4.1 Flash speculative batch step failed");
    return false;
  }
  for (std::size_t index = 0; index < items.size(); ++index) {
    items[index].emitted->assign(blocks[index].begin(),
                                 blocks[index].begin() + produced[index]);
  }
  return true;
}

std::vector<int> Model::Tokenize(std::string_view text,
                                 bool parse_special_tokens) const {
  ds41_tokens tokens{};
  if (parse_special_tokens)
    ds41_tokenize_rendered_chat(engine_, text.data(), text.size(), &tokens);
  else
    ds41_tokenize_text(engine_, text.data(), text.size(), &tokens);
  return TakeTokens(&tokens);
}

std::vector<int> Model::EncodeChat(std::span<const ChatMessage> messages,
                                   const ChatTemplateOptions& options) const {
  return EncodeChat(messages, {}, options);
}

std::vector<int> Model::EncodeChat(std::span<const ChatMessage> messages,
                                   std::span<const ChatTool> tools,
                                   const ChatTemplateOptions& options) const {
  return EncodeChat(messages, tools, options, nullptr);
}

std::vector<int> Model::EncodeChat(std::span<const ChatMessage> messages,
                                   std::span<const ChatTool> tools,
                                   const ChatTemplateOptions& options,
                                   std::size_t* stable_prefix_tokens) const {
  std::vector<ContentSpan> spans;
  StablePrefix stable;
  const std::string rendered =
      RenderChat(messages, tools, options, &spans, &stable);
  // The request text's ranges from byte `from` on, counted from there.
  const auto encode = [&](std::size_t from) {
    std::vector<ds41_text_span> literal;
    for (const auto& span : spans) {
      if (span.offset >= from)
        literal.push_back({span.offset - from, span.size});
    }
    ds41_tokens tokens{};
    ds41_tokenize_rendered_chat(engine_, rendered.data() + from,
                                rendered.size() - from, &tokens, literal.data(),
                                literal.size(),
                                options.release == TemplateRelease::k1214);
    return TakeTokens(&tokens);
  };
  auto tokens = encode(0);
  if (stable_prefix_tokens == nullptr)
    return tokens;
  // A control token follows the stable bytes, so their tokens are the
  // prompt's less those of the generation prompt.
  std::size_t kept =
      tokens.size() - std::min(tokens.size(), encode(stable.bytes).size());
  if (stable.joined_from != std::string::npos) {
    // A joined turn appends kUserJoin to the block's text, which can change
    // only its last piece: keep that piece's tokens up to the first change.
    const std::string_view text = std::string_view(rendered).substr(
        stable.joined_from, stable.bytes - stable.joined_from);
    const auto piece =
        text.substr(ds41_last_piece_start(text.data(), text.size()));
    const auto alone = Tokenize(piece);
    const auto joined = Tokenize(std::string(piece) + std::string(kUserJoin));
    const auto same = static_cast<std::size_t>(
        std::mismatch(alone.begin(), alone.end(), joined.begin(), joined.end())
            .first -
        alone.begin());
    kept -= std::min(kept, alone.size() - same);
  }
  *stable_prefix_tokens = kept;
  return tokens;
}

std::string Model::DecodeToken(int token) const {
  std::size_t length = 0;
  char* text = ds41_token_text(engine_, token, &length);
  if (text == nullptr) {
    return {};
  }
  std::string result(text, length);
  std::free(text);
  return result;
}

bool Model::IsStopToken(int token) const {
  return ds41_token_is_stop(engine_, token);
}

int Model::VocabSize() const {
  return ds41_engine_vocab_size(engine_);
}

std::string Model::ModelName() const {
  const char* name = ds41_engine_model_name(engine_);
  return name != nullptr ? std::string(name) : std::string{};
}

std::uint32_t Model::MaxContext() const noexcept {
  return options_.max_context;
}

bool Model::HasDspark() const {
  return ds41_engine_has_dspark(engine_);
}

std::uint32_t Model::PrefillBatch() const noexcept {
  // A TP2 rank runs the widest passes (its decoder's capacity).
  if (options_.tp != nullptr)
    return DS41_TP_PREFILL_BATCH;
  return options_.prefill_batch != 0 ? options_.prefill_batch
                                     : DS41_DEFAULT_PREFILL_BATCH;
}

bool Model::StreamsExperts() const noexcept {
  return ds41_engine_expert_store(engine_) != nullptr;
}

void Model::ReleaseWideScratch() const {
  ds41_engine_release_wide(engine_);
}

gufo::expert_stream::Store* Model::ExpertStore() const noexcept {
  return ds41_engine_expert_store(engine_);
}

bool Model::FitExpertCache() {
  return ds41_engine_fit_expert_cache(engine_);
}

bool Model::EnableImageRouting(std::string* error_msg) {
  if (ds41_engine_enable_image_routing(engine_) != 0) {
    AssignError(error_msg, "cannot set the DeepSeek V4.1 image routing bias");
    return false;
  }
  return true;
}

ext::TextLoraRegistration Model::RegisterLora(const std::string& path) {
  // Serving refuses TP2 adapters too; a rank holds slices of these
  // projections and its FFN down paths skip the updates.
  if (options_.tp)
    throw std::invalid_argument(path +
                                ": text LoRA is not supported under TP2");
  const ds41_weights& weights = *engine_->weights;
  std::vector<lora::TextSite> sites;
  for (std::uint32_t il = 0; il < DS41_N_LAYER; ++il) {
    const ds41_layer_weights& layer = weights.layer[il];
    const auto declare = [&](ds41_lora_site site, const ds41_tensor* w,
                             std::uint64_t experts) {
      if (w == nullptr)
        return;
      sites.push_back(
          {std::string(w->name.ptr, w->name.len),
           il * DS41_N_LORA_SITES + static_cast<std::uint32_t>(site),
           experts > 1 ? lora::TextLayout::ExpertStack
                       : lora::TextLayout::Dense,
           w->dim[0], w->dim[1], experts});
    };
    declare(DS41_LORA_ATTN_OUTPUT_B, layer.attn_output_b, 1);
    declare(DS41_LORA_FFN_DOWN_SHEXP, layer.ffn_down_shexp, 1);
    declare(DS41_LORA_FFN_DOWN_EXPS, layer.ffn_down_exps, weights.n_expert);
    declare(DS41_LORA_ENGRAM_KV, layer.engram_kv, 1);
  }
  return hip::RegisterDeviceLora(*lora_model_, path, "deepseek41", sites);
}

Session::Session(std::shared_ptr<Model> model, ds41_session* session)
    : model_(std::move(model)), session_(session) {}

Session::~Session() {
  if (session_ != nullptr) {
    ds41_session_free(session_);
  }
}

bool Session::Sync(std::span<const int> prompt, std::string* error_msg,
                   std::size_t prompt_end,
                   std::span<const ds41_image_span> images,
                   std::span<const int> after) {
  if (prompt.empty()) {
    AssignError(error_msg, "DeepSeek V4.1 Flash prompt is empty");
    return false;
  }
  if (prompt.size() >= static_cast<std::size_t>(ContextSize())) {
    AssignError(error_msg,
                "DeepSeek V4.1 Flash prompt does not fit in session context");
    return false;
  }
  if (prompt.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    AssignError(error_msg, "DeepSeek V4.1 Flash prompt is too large");
    return false;
  }
  if (prompt_end != 0 &&
      (prompt_end < prompt.size() ||
       prompt_end >= static_cast<std::size_t>(ContextSize()))) {
    AssignError(
        error_msg,
        "DeepSeek V4.1 Flash prompt end is outside the session context");
    return false;
  }

  ds41_tokens tokens{
      .v = const_cast<int*>(prompt.data()),
      .len = static_cast<int>(prompt.size()),
      .cap = static_cast<int>(prompt.size()),
  };
  std::array<char, kErrorCapacity> error{};
  const int result = ds41_session_sync(
      session_, &tokens, static_cast<int>(prompt_end), error.data(),
      error.size(), images.data(), images.size(), after.data(), after.size());
  if (result != 0) {
    AssignError(error_msg, error[0] != '\0'
                               ? error.data()
                               : "DeepSeek V4.1 Flash prefill failed");
    return false;
  }
  return true;
}

void Session::Invalidate() noexcept {
  ds41_session_invalidate(session_);
}

bool Session::InstallLora(
    std::shared_ptr<const ext::TextLoraSelection> selection) {
  return ds41_decoder_install_lora(ds41_session_decoder(session_),
                                   *model_->lora_model_, std::move(selection));
}

bool Session::Adapted() const {
  return ds41_decoder_lora(ds41_session_decoder(session_)) != nullptr;
}

bool Session::NonfiniteLogits() const {
  return ds41_decoder_lora_nonfinite(ds41_session_decoder(session_));
}

int Session::SelectNext(float temperature, std::uint64_t* rng_state, int top_k,
                        float top_p, float min_p) const {
  if (temperature <= 0.0F) {
    return ds41_session_argmax(session_);
  }
  if (rng_state == nullptr) {
    return -1;
  }
  return ds41_session_sample(session_, temperature, top_k, top_p, min_p,
                             rng_state);
}

int Session::DeviceSample(sampling::SamplerState& sampler) const {
  const auto& config = sampler.config();
  if (!(config.temperature > 0.F) || config.top_k != 0 || config.top_p != 1.F ||
      config.min_p > 0.F || config.logprobs || config.penalties_enabled() ||
      sampler.SaveDrawState().pending || sampler.NeedsConstraintMask())
    return -1;
  const std::uint64_t start = sampler.rng_state();
  const double u = sampler.Uniform();
  const std::uint64_t one = sampler.rng_state();
  const double u2 = sampler.Uniform();
  int token = -1, uniforms = 0;
  if (ds41_session_device_sample(session_, config.temperature, u, u2, &token,
                                 &uniforms) != 0) {
    sampler.SetRngState(start);
    return -1;
  }
  if (uniforms == 1)
    sampler.SetRngState(one);
  return token;
}

bool Session::Evaluate(int token, std::string* error_msg) {
  std::array<char, kErrorCapacity> error{};
  if (ds41_session_eval(session_, token, error.data(), error.size()) != 0) {
    AssignError(error_msg, error[0] != '\0'
                               ? error.data()
                               : "DeepSeek V4.1 Flash decode failed");
    return false;
  }
  return true;
}

bool Session::DsparkEnabled() const {
  return ds41_session_dspark_enabled(session_);
}

void Session::BeginRequest() {
  ds41_session_begin_request(session_);
}

bool Session::CanContinue(std::size_t prompt_end) const {
  return prompt_end <= std::numeric_limits<std::uint32_t>::max() &&
         ds41_session_can_continue(session_,
                                   static_cast<std::uint32_t>(prompt_end));
}

bool Session::DsparkStep(std::size_t max_tokens, std::uint32_t max_draft_tokens,
                         std::vector<int>* emitted, std::string* error_msg,
                         const ds41_dspark_sampler* sampler, bool stop_at_eos) {
  const SessionDsparkBatchItem item{
      .session = this,
      .max_tokens = max_tokens,
      .max_draft_tokens = max_draft_tokens,
      .emitted = emitted,
      .sampler = sampler,
      .stop_at_eos = stop_at_eos,
  };
  return model_->DsparkStepBatch(
      std::span<const SessionDsparkBatchItem>(&item, 1), error_msg);
}

bool Session::EvaluatePending(std::string* error_msg) {
  std::array<char, kErrorCapacity> error{};
  if (ds41_session_flush(session_, error.data(), error.size()) == 0)
    return true;
  AssignError(error_msg, error[0] != '\0'
                             ? error.data()
                             : "DeepSeek V4.1 Flash evaluation failed");
  return false;
}

Session::DsparkStats Session::DsparkStatistics() const {
  DsparkStats stats;
  ds41_session_dspark_stats(session_, &stats.verifier_rows,
                            &stats.verifier_accepted, &stats.support_drafted,
                            &stats.support_accepted, &stats.positional_accepted,
                            &stats.anchors, &stats.full_blocks, &stats.steps,
                            &stats.skipped, &stats.context_tokens);
  ds41_session_lookup_stats(session_, &stats.lookup_cycles,
                            &stats.lookup_copied, &stats.lookup_accepted);
  return stats;
}

std::vector<float> Session::CopyLogits(std::string* error_msg) const {
  const int vocab_size = model_->VocabSize();
  if (vocab_size <= 0) {
    AssignError(error_msg, "DeepSeek V4.1 Flash vocabulary size is invalid");
    return {};
  }
  std::vector<float> logits(static_cast<std::size_t>(vocab_size));
  if (ds41_session_copy_logits(session_, logits.data(), vocab_size) !=
      vocab_size) {
    AssignError(error_msg, "failed to copy DeepSeek V4.1 Flash logits");
    return {};
  }
  return logits;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg) const {
  ds41_session_snapshot snapshot{};
  std::array<char, kErrorCapacity> error{};
  if (ds41_session_save_snapshot(session_, &snapshot, error.data(),
                                 error.size()) != 0) {
    AssignError(error_msg, error[0] != '\0'
                               ? error.data()
                               : "failed to snapshot DeepSeek session");
    return nullptr;
  }
  return std::unique_ptr<SessionSnapshot>(new SessionSnapshot(snapshot));
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  std::array<char, kErrorCapacity> error{};
  if (ds41_session_load_snapshot(session_, &snapshot.snapshot_, error.data(),
                                 error.size()) != 0) {
    AssignError(error_msg, error[0] != '\0'
                               ? error.data()
                               : "failed to restore DeepSeek session");
    return false;
  }
  return true;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (payload.empty()) {
    AssignError(error_msg, "DeepSeek session snapshot payload is empty");
    return false;
  }
  ds41_session_snapshot snapshot{
      .ptr = const_cast<std::uint8_t*>(payload.data()),
      .len = payload.size(),
      .cap = payload.size(),
  };
  std::array<char, kErrorCapacity> error{};
  if (ds41_session_load_snapshot(session_, &snapshot, error.data(),
                                 error.size()) != 0) {
    AssignError(error_msg, error[0] != '\0'
                               ? error.data()
                               : "failed to restore DeepSeek session");
    return false;
  }
  return true;
}

void Session::SetCancellationCheck(CancellationCheck is_cancelled) {
  is_cancelled_ = std::move(is_cancelled);
  ds41_session_cancel_fn callback = nullptr;
  if (is_cancelled_) {
    callback = +[](void* user_data) -> bool {
      const auto* session = static_cast<const Session*>(user_data);
      return session->is_cancelled_ && session->is_cancelled_();
    };
  }
  ds41_session_set_cancel(session_, callback, this);
}

int Session::Position() const {
  return ds41_session_pos(session_);
}

int Session::ContextSize() const {
  return ds41_session_ctx(session_);
}

std::uint32_t Session::PrefillCapacity() const {
  return ds41_session_prefill_capacity(session_);
}

std::uint64_t Session::WideScratchBytes(std::uint64_t remaining) const {
  return ds41_decoder_wide_bytes(ds41_session_decoder(session_), remaining);
}

bool Session::WantsWidePrefill(std::uint64_t remaining) const {
  const auto* decoder = ds41_session_decoder(session_);
  return ds41_decoder_prefill_width(decoder, remaining) >
         ds41_decoder_batch_capacity(decoder);
}

bool Session::MapWideScratch(std::uint64_t remaining) {
  return ds41_decoder_map_wide(ds41_session_decoder(session_), remaining) == 0;
}

void Session::ReleaseWideScratch() {
  ds41_decoder_release_wide(ds41_session_decoder(session_));
}

std::uint64_t Session::PayloadBytes() const {
  return ds41_session_payload_bytes(session_);
}

SessionSnapshot::SessionSnapshot(ds41_session_snapshot snapshot)
    : snapshot_(snapshot) {}

SessionSnapshot::~SessionSnapshot() {
  if (snapshot_.ptr != nullptr) {
    ds41_session_snapshot_free(&snapshot_);
  }
}

std::uint64_t SessionSnapshot::SizeBytes() const noexcept {
  return snapshot_.len;
}

std::span<const std::uint8_t> SessionSnapshot::bytes() const noexcept {
  return {snapshot_.ptr, snapshot_.len};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (snapshot_.ptr == nullptr || snapshot_.len != destination.size()) {
    return false;
  }
  std::copy_n(snapshot_.ptr, destination.size(), destination.data());
  return true;
}

}  // namespace gufo::models::deepseek_v41_flash

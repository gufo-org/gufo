#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/families/qwen/control_tokens/control_tokens.hpp>
#include <gufo/ext/sampling.hpp>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/models/qwen/hip/dflash.hpp"

namespace gufo::hip {
namespace {

constexpr std::array<std::uint8_t, 8> kDFlashDraftPersistentMagic = {
    'G', 'D', 'F', 'D', 'R', 'F', '0', '1'};
constexpr std::uint32_t kDFlashDraftPersistentVersion = 4;
constexpr std::size_t kDFlashDraftPersistentHeaderBytes = 80;
constexpr std::uint32_t kDFlashDraftPrimedFlag = 1U << 0U;

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("DFlash draft persistent header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
[[nodiscard]] T GetLittleEndian(std::span<const std::uint8_t> source,
                                std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("DFlash draft persistent header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

[[nodiscard]] std::size_t CheckedPersistentAdd(std::size_t left,
                                               std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("DFlash draft persistent size overflows");
  }
  return left + right;
}

[[nodiscard]] std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("DFlash draft persistent size overflows");
  }
  return static_cast<std::size_t>(value);
}

class QwenDFlashDraftSnapshot final
    : public speculative::IDraftBackendSnapshot {
public:
  QwenDFlashDraftSnapshot(
      std::unique_ptr<QwenDFlashGpuSnapshot> gpu_snapshot,
      std::vector<float> pending_target_features,
      std::size_t target_feature_width, QwenDFlashGpuDraftConfig config,
      float controller_state, std::uint32_t last_full_width, bool primed,
      speculative::PromptLookup<tokenization::TokenId>::State lookup)
      : gpu_snapshot(std::move(gpu_snapshot)),
        pending_target_features(std::move(pending_target_features)),
        target_feature_width(target_feature_width),
        config(config),
        controller_state(controller_state),
        last_full_width(last_full_width),
        primed(primed),
        lookup(lookup) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return (gpu_snapshot != nullptr ? gpu_snapshot->PayloadBytes() : 0) +
           pending_target_features.size() * sizeof(float) +
           sizeof(controller_state) + sizeof(last_full_width) + sizeof(lookup);
  }

  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    if (gpu_snapshot == nullptr ||
        pending_target_features.size() >
            std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) {
      throw std::invalid_argument(
          "DFlash draft snapshot persistent metadata is invalid");
    }
    return CheckedPersistentAdd(
        CheckedPersistentAdd(kDFlashDraftPersistentHeaderBytes,
                             gpu_snapshot->PersistentPayloadBytes()),
        pending_target_features.size() * sizeof(std::uint32_t));
  }

  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const override {
    const std::size_t expected_bytes = PersistentPayloadBytes();
    if (destination.size() != expected_bytes || target_feature_width == 0 ||
        target_feature_width > std::numeric_limits<std::uint32_t>::max() ||
        pending_target_features.size() % target_feature_width != 0) {
      throw std::invalid_argument(
          "DFlash draft persistent destination is invalid");
    }
    const std::size_t gpu_payload_bytes =
        gpu_snapshot->PersistentPayloadBytes();
    const std::size_t pending_bytes =
        pending_target_features.size() * sizeof(std::uint32_t);
    // The nested serializer and pending features overwrite the entire payload.
    std::fill_n(destination.begin(), kDFlashDraftPersistentHeaderBytes,
                std::uint8_t{0});
    std::copy(kDFlashDraftPersistentMagic.begin(),
              kDFlashDraftPersistentMagic.end(), destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8,
                                   kDFlashDraftPersistentVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kDFlashDraftPersistentHeaderBytes));
    PutLittleEndian<std::uint32_t>(destination, 16,
                                   primed ? kDFlashDraftPrimedFlag : 0U);
    PutLittleEndian<std::uint32_t>(
        destination, 20, static_cast<std::uint32_t>(target_feature_width));
    PutLittleEndian<std::uint64_t>(
        destination, 24,
        static_cast<std::uint64_t>(pending_target_features.size()));
    PutLittleEndian<std::uint64_t>(
        destination, 32, static_cast<std::uint64_t>(gpu_payload_bytes));
    PutLittleEndian<std::uint64_t>(destination, 40,
                                   static_cast<std::uint64_t>(expected_bytes));
    PutLittleEndian<std::uint32_t>(destination, 48,
                                   gpu_snapshot->ValidContext());
    PutLittleEndian<std::uint32_t>(destination, 52, config.max_context);
    PutLittleEndian<std::uint32_t>(
        destination, 56, std::bit_cast<std::uint32_t>(controller_state));
    PutLittleEndian<std::uint32_t>(destination, 60,
                                   static_cast<std::uint32_t>(config.policy));
    PutLittleEndian<std::uint32_t>(destination, 64, config.max_draft_tokens);
    PutLittleEndian<std::uint32_t>(destination, 68, last_full_width);
    PutLittleEndian<std::uint32_t>(destination, 72, lookup.resume);
    PutLittleEndian<std::uint32_t>(destination, 76, lookup.request_start);

    const std::size_t gpu_offset = kDFlashDraftPersistentHeaderBytes;
    const std::size_t pending_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t written = gpu_snapshot->SerializePersistent(
        destination.subspan(gpu_offset, gpu_payload_bytes));
    if (written != gpu_payload_bytes) {
      throw std::runtime_error(
          "DFlash GPU persistent serializer returned the wrong byte count");
    }
    for (std::size_t index = 0; index < pending_target_features.size();
         ++index) {
      PutLittleEndian<std::uint32_t>(
          destination, pending_offset + index * sizeof(std::uint32_t),
          std::bit_cast<std::uint32_t>(pending_target_features[index]));
    }
    if (CheckedPersistentAdd(pending_offset, pending_bytes) !=
        destination.size()) {
      throw std::logic_error(
          "DFlash draft persistent serializer size mismatch");
    }
    return destination.size();
  }

  std::unique_ptr<QwenDFlashGpuSnapshot> gpu_snapshot;
  std::vector<float> pending_target_features;
  std::size_t target_feature_width{0};
  QwenDFlashGpuDraftConfig config;
  float controller_state{0.0F};
  std::uint32_t last_full_width{0};
  bool primed{false};
  speculative::PromptLookup<tokenization::TokenId>::State lookup;
};

}  // namespace

QwenDFlashGpuDraftBackend::QwenDFlashGpuDraftBackend(
    std::unique_ptr<QwenDFlashGpuExecutor> executor,
    QwenDFlashGpuDraftConfig config)
    : executor_(std::move(executor)),
      config_(config),
      controller_(
          config.policy, config.max_draft_tokens,
          // The tied output tensor distinguishes the qualified Q8 target
          // (Q8_0 head) from Q4 (Q6_K head) for verification cost selection.
          executor_->GetModel().GetWeights().output.type ==
              core::GgmlType::kQ8_0) {
  const auto& tokenizer = executor_->GetModel().GetTokenizer();
  const std::array names{tokenization::kImStart, tokenization::kImEnd,
                         tokenization::kEndOfText};
  for (std::size_t i = 0; i < names.size(); ++i)
    lookup_boundaries_[i] = tokenizer.FindSpecialToken(names[i]).value_or(
        tokenization::kInvalidTokenId);
}

std::unique_ptr<QwenDFlashGpuDraftBackend> QwenDFlashGpuDraftBackend::Create(
    std::shared_ptr<const QwenDFlashGpuModel> model,
    QwenDFlashGpuDraftConfig config, std::string* error_msg) {
  if (model == nullptr || config.max_draft_tokens == 0 ||
      model->GetDFlashConfig().block_size < 2) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GPU draft configuration is invalid";
    }
    return nullptr;
  }
  config.max_draft_tokens = std::min(
      {config.max_draft_tokens, model->GetDFlashConfig().block_size - 1U,
       speculative::DFlashLengthController::kMaxDraftTokens});
  auto executor = QwenDFlashGpuExecutor::Create(std::move(model),
                                                config.max_context, error_msg);
  if (executor == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<QwenDFlashGpuDraftBackend>(
      new QwenDFlashGpuDraftBackend(std::move(executor), config));
}

std::unique_ptr<QwenDFlashGpuDraftBackend>
QwenDFlashGpuDraftBackend::CreateFromGguf(
    std::string_view dflash_model_path,
    std::shared_ptr<const QwenGpuModel> target_model,
    QwenDFlashGpuDraftConfig config, std::string* error_msg) {
  if (dflash_model_path.empty() || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GGUF path and target GPU model are required";
    }
    return nullptr;
  }
  auto reader_owner =
      core::GgufReader::OpenFile(std::string(dflash_model_path), error_msg);
  if (reader_owner == nullptr) {
    return nullptr;
  }
  std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));
  auto model = QwenDFlashGpuModel::Create(std::move(reader),
                                          std::move(target_model), error_msg);
  if (model == nullptr) {
    return nullptr;
  }
  return Create(std::move(model), config, error_msg);
}

bool QwenDFlashGpuDraftBackend::PrimeTargetContext(
    const speculative::DraftTargetContext& context) {
  CheckContinuation();
  Reset();
  if (context.prompt_tokens.empty()) {
    return false;
  }

  const std::size_t num_tokens = context.prompt_tokens.size();
  const std::size_t enc_in_dim = executor_->GetTargetFeaturesSize();

  if (context.hidden_size != enc_in_dim ||
      context.prompt_hidden_states.size() != num_tokens * enc_in_dim) {
    return false;
  }

  try {
    const auto ok =
        executor_->InjectTargetContext(context.prompt_hidden_states, 0,
                                       static_cast<std::uint32_t>(num_tokens));
    if (!ok) {
      return false;
    }
    primed_ = true;
    return true;
  } catch (const std::exception&) {
    Reset();
    return false;
  }
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::Propose(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens) {
  return ProposeImpl(prompt_tokens, current_pos, max_tokens, 0.0F, nullptr);
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::ProposeSampled(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature <= 0.0F) {
    throw std::invalid_argument(
        "DFlash sampled proposal temperature must be finite and positive");
  }
  if (rng_state == nullptr) {
    throw std::invalid_argument("DFlash sampled proposal requires RNG state");
  }
  return ProposeImpl(prompt_tokens, current_pos, max_tokens, temperature,
                     rng_state);
}

namespace {

/// Whether a request's proposals may depend on timing or on the other
/// requests of its batch: they don't change greedy text, and a sampled request
/// without a seed has nothing to replay.
bool ProposalsMayVary(float temperature,
                      const sampling::SamplerState* sampler) {
  return temperature == 0.0F ||
         (sampler != nullptr && sampler->config().seed < 0);
}

}  // namespace

speculative::DraftProposal QwenDFlashGpuDraftBackend::ProposeForRequest(
    const speculative::DraftProposalRequest& request) {
  if (!std::isfinite(request.temperature) || request.temperature < 0 ||
      (request.temperature > 0 && request.rng_state == nullptr))
    throw std::invalid_argument("invalid DFlash request sampling");
  // The core verifier proposes here only for a request it verifies alone. A
  // seeded sampled request keeps the ordinary width, so its proposals and
  // random draws do not depend on whether it was scheduled alone.
  const bool wide = ProposalsMayVary(request.temperature, request.sampler);
  return ProposeImpl(request.tokens, request.position, request.max_tokens,
                     request.temperature, request.rng_state, request.sampler,
                     wide);
}

std::vector<speculative::DraftProposal> QwenDFlashGpuDraftBackend::ProposeEach(
    std::span<const speculative::DraftProposalRequest> requests) {
  // A verification batch keeps at most eight rows per session, so these
  // proposals never use the wide copy width.
  std::vector<speculative::DraftProposal> proposals;
  proposals.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    if (request.backend == nullptr)
      throw std::invalid_argument("draft batch contains a null backend");
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (request.backend == requests[previous].backend)
        throw std::invalid_argument("draft batch repeats a session");
    }
    auto* backend = dynamic_cast<QwenDFlashGpuDraftBackend*>(request.backend);
    if (backend == nullptr) {
      proposals.push_back(request.backend->ProposeForRequest(request));
      continue;
    }
    if (!std::isfinite(request.temperature) || request.temperature < 0 ||
        (request.temperature > 0 && request.rng_state == nullptr))
      throw std::invalid_argument("invalid DFlash request sampling");
    proposals.push_back(backend->ProposeImpl(
        request.tokens, request.position, request.max_tokens,
        request.temperature, request.rng_state, request.sampler));
  }
  return proposals;
}

std::vector<speculative::DraftProposal> QwenDFlashGpuDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  if (requests.size() < 2 || requests.size() > 8)
    return ProposeEach(requests);
  std::array<QwenDFlashGpuDraftBackend*, 8> backends{};
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* backend =
        dynamic_cast<QwenDFlashGpuDraftBackend*>(requests[index].backend);
    if (backend == nullptr ||
        &backend->executor_->GetModel() != &executor_->GetModel())
      return ProposeEach(requests);
    backends[index] = backend;
  }
  // Validate every request before changing caches or drawing random values.
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto& backend = *backends[index];
    backend.CheckContinuation();
    if (!backend.primed_ || request.tokens.empty() || request.position == 0 ||
        backend.proposal_active_ || !std::isfinite(request.temperature) ||
        request.temperature < 0.0F ||
        (request.temperature > 0.0F && request.rng_state == nullptr))
      throw std::invalid_argument(
          "DFlash2 proposal batch has an invalid request");
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (backends[previous] == backends[index])
        throw std::invalid_argument("DFlash2 proposal batch repeats a session");
    }
  }
  std::vector<QwenDFlashContextRequest> contexts;
  contexts.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& backend = *backends[index];
    if (backend.PendingFeatureCount(requests[index].position) > 0) {
      contexts.push_back({backend.executor_.get(),
                          backend.pending_target_features_,
                          backend.executor_->GetInjectedContextLength(),
                          {}});
    }
  }
  if (!contexts.empty()) {
    QwenDFlashGpuExecutor::InjectTargetContextBatch(contexts);
    for (auto* backend : std::span(backends).first(requests.size()))
      backend->pending_target_features_.clear();
  }
  std::vector<speculative::DraftProposal> proposals(requests.size());
  std::array<
      std::array<float, speculative::DFlashLengthController::kMaxDraftTokens>,
      8>
      uniforms{};
  std::vector<QwenDFlashBlockRequest> blocks;
  std::vector<std::size_t> indices;
  blocks.reserve(requests.size());
  indices.reserve(requests.size());
  // Sampled and mixed cohorts retain private block choices and RNG replay.
  const auto greedy_batch_size =
      std::ranges::all_of(
          requests,
          [](const auto& request) { return request.temperature == 0.0F; })
          ? requests.size()
          : 1U;
  std::array<const speculative::DFlashLengthController*, 8> controllers{};
  std::array<std::uint32_t, 8> budgets{}, positions{};
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto& backend = *backends[index];
    const auto budget =
        request.position < backend.config_.max_context
            ? backend.config_.max_context - request.position - 1U
            : 0U;
    controllers[index] = &backend.controller_;
    budgets[index] = std::min(request.max_tokens, budget);
    positions[index] = request.position;
  }
  const auto shared_count =
      greedy_batch_size > 1
          ? speculative::DFlashLengthController::ChooseGreedyBatch(
                std::span(controllers).first(requests.size()),
                std::span(budgets).first(requests.size()),
                std::span(positions).first(requests.size()))
          : std::nullopt;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    auto& backend = *backends[index];
    proposals[index].start_pos = request.position;
    const auto count =
        shared_count ? *shared_count
                     : backend.controller_.Choose(
                           budgets[index], request.position, greedy_batch_size);
    if (count == 0) {
      if (auto grammar = backend.TryGrammarDraft(
              request.position,
              std::min(budgets[index], backend.config_.max_draft_tokens),
              request.temperature > 0.0F, request.sampler, 1)) {
        proposals[index] = std::move(*grammar);
      }
      continue;
    }
    if (auto copied = backend.TryLookup(
            request.tokens, request.position, budgets[index],
            request.temperature > 0.0F, backend.config_.max_draft_tokens,
            ProposalsMayVary(request.temperature, request.sampler))) {
      proposals[index] = std::move(*copied);
      continue;
    }
    backend.proposed_tokens_.clear();
    if (request.temperature > 0.0F) {
      for (std::uint32_t row = 0; row < count; ++row)
        uniforms[index][row] =
            static_cast<float>(sampling::Uniform(request.rng_state));
    }
    indices.push_back(index);
    // Head eligibility is speculative::DraftSubsetAllowed: sampled requests
    // and jointly planned greedy batches; a greedy request beside sampled
    // peers keeps the full head. The table then decides from the request's
    // own history, so a sampled request drafts the same way in any batch.
    const bool draft_subset =
        backend.UseDraftSubset(request.tokens, request.position,
                               speculative::DraftSubsetAllowed(
                                   request.temperature > 0.0F,
                                   static_cast<std::uint32_t>(requests.size()),
                                   static_cast<std::uint32_t>(requests.size()),
                                   shared_count.has_value()));
    blocks.push_back({backend.executor_.get(),
                      request.tokens.back(),
                      request.position,
                      count,
                      request.temperature,
                      std::span(uniforms[index]).first(count),
                      {},
                      request.sampler,
                      draft_subset});
  }
  if (blocks.empty())
    return proposals;
  auto generated = QwenDFlashGpuExecutor::ForwardBlockBatch(blocks);
  for (std::size_t block = 0; block < generated.size(); ++block) {
    const auto index = indices[block];
    auto& backend = *backends[index];
    if (requests[index].temperature <= 0.0F) {
      backend.FitGreedyGrammarDraft(
          generated[block],
          std::min(budgets[index], backend.config_.max_draft_tokens),
          requests[index].sampler);
    }
    backend.proposed_tokens_ = generated[block].tokens;
    backend.proposal_active_ = !backend.proposed_tokens_.empty();
    proposals[index] = std::move(generated[block]);
  }
  return proposals;
}

bool QwenDFlashGpuDraftBackend::UseDraftSubset(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    bool allowed) {
  const auto& model = executor_->GetModel();
  // Some native callers supply only the anchor; the table needs the history.
  if (!allowed || model.DraftPrefixRows() == 0 ||
      tokens.size() != std::size_t{position} + 1)
    return false;
  const auto committed = tokens.first(position);
  const auto specials =
      static_cast<std::uint32_t>(model.DraftSpecials().size());
  if (draft_vocab_stale_ || draft_vocab_.scanned() > committed.size()) {
    executor_->ClearDraftRows(specials);
    draft_vocab_ =
        speculative::DraftVocab(speculative::kDraftVocabExtraRows - specials);
    draft_vocab_stale_ = false;
  }
  const auto common = [&](std::int32_t token) {
    return token >= 0 &&
           model.InDraftSubset(static_cast<tokenization::TokenId>(token));
  };
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      std::span(reinterpret_cast<const std::int32_t*>(committed.data()),
                committed.size()),
      common, &draft_added_);
  executor_->AppendDraftRows(specials + tabled, draft_added_);
  const bool fits =
      draft_vocab_.Fits(static_cast<std::int32_t>(tokens.back()), common);
  draft_subset_blocks_ += fits;
  return fits;
}

void QwenDFlashGpuDraftBackend::StartPromptViews(
    std::span<const tokenization::TokenId> prompt) {
  speculative::ViewTokenizer tokenizer;
  tokenizer.append = [tok = executor_->GetModel().SharedTokenizer()](
                         std::uint32_t id, std::string& text) {
    if (id >= tok->GetVocabSize() || tok->IsSpecialToken(id))
      return false;
    text += tok->DecodeTokenCopy(id);
    return true;
  };
  tokenizer.encode = [tok = executor_->GetModel().SharedTokenizer()](
                         std::string_view text,
                         std::vector<std::uint32_t>& ids) {
    const auto more = tok->Encode(text, {.parse_special_tokens = false});
    ids.insert(ids.end(), more.begin(), more.end());
  };
  views_.Build(prompt, std::move(tokenizer));
}

std::optional<speculative::DraftProposal> QwenDFlashGpuDraftBackend::TryLookup(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    std::uint32_t limit, bool sampled, std::uint32_t copy_limit, bool views) {
  lookup_proposal_ = false;
  lookup_wide_ = false;
  // Some native callers supply only the anchor, not an indexed history.
  if (limit == 0 || tokens.size() != std::size_t{position} + 1)
    return std::nullopt;
  const bool first = !lookup_.Step(position);
  if (views && !views_.built())
    StartPromptViews(tokens.first(lookup_.Save().request_start));
  if (first)
    return std::nullopt;
  using Lookup = speculative::PromptLookup<tokenization::TokenId>;
  // Parallel DFlash already predicts short schema and reasoning fragments
  // well. Relax the greedy copy gate only after neural acceptance falls below
  // its neutral estimate. This private, snapshotted history uses no timings
  // or new RNG draws; sampled requests retain the longer match.
  const bool weak_neural =
      controller_.State() <
      std::min(3.0F, static_cast<float>(config_.max_draft_tokens));
  const auto minimum =
      !sampled && weak_neural ? Lookup::kMinMatch : Lookup::kSampledMinMatch;
  const auto state = lookup_.Save();
  if (state.resume == Lookup::kNoState &&
      tokens.size() - state.request_start < minimum)
    return std::nullopt;
  const auto committed = tokens.first(position);
  lookup_.Extend(committed, sampled);
  const auto cap = std::min(limit, copy_limit);
  const auto match =
      lookup_.Find(committed, tokens.last(1), minimum, [&](std::size_t start) {
        const auto count =
            std::min(std::size_t{cap}, lookup_.IndexedTokens() - start);
        // A repeated passage often matches closest to the end of a user
        // message. Copying its closing tag/header repeatedly wastes target
        // verification. An earlier matching passage can supply the same text
        // without crossing that boundary. Thinking and tool tags remain valid.
        return std::ranges::none_of(
            committed.subspan(start, count), [&](auto token) {
              return std::ranges::find(lookup_boundaries_, token) !=
                     lookup_boundaries_.end();
            });
      });
  const auto reply = committed.subspan(state.request_start);
  const auto view =
      views ? views_.Find(
                  {reinterpret_cast<const std::int32_t*>(reply.data()),
                   reply.size()},
                  {reinterpret_cast<const std::int32_t*>(&tokens.back()), 1},
                  minimum, match.length, cap, false)
            : speculative::ViewCopy{};
  if (match.length == 0 && view.match == 0)
    return std::nullopt;
  // The source aligns with the context ending at the anchor, so its
  // continuation runs past the committed tokens into the anchor and the copy
  // itself. A short-period repetition then fills the block instead of
  // proposing one period per verification.
  speculative::DraftProposal proposal;
  proposal.start_pos = position;
  proposal.tokens.reserve(cap);
  proposal.tokens.assign(view.tokens.begin(), view.tokens.end());
  for (std::size_t source = match.start;
       view.match == 0 && proposal.tokens.size() < cap; ++source) {
    const auto token = source <= position
                           ? tokens[source]
                           : proposal.tokens[source - position - 1];
    if (std::size_t(token) >= executor_->GetModel().GetConfig().vocab_size ||
        std::ranges::find(lookup_boundaries_, token) !=
            lookup_boundaries_.end())
      break;
    proposal.tokens.push_back(token);
  }
  const auto count = proposal.tokens.size();
  if (count == 0)
    return std::nullopt;
  proposal.from_lookup = true;
  if (sampled) {
    // A deterministic copy is q(token)=1, conditional only on prior history.
    // The ordinary p/q verifier still accepts or corrects every token.
    proposal.candidates_per_token = 1;
    proposal.candidate_ids = proposal.tokens;
    proposal.candidate_probabilities.assign(count, 1.0F);
  }
  proposed_tokens_ = proposal.tokens;
  lookup_start_ = match.start;
  lookup_view_.reset();
  if (view.match > 0)
    lookup_view_ =
        speculative::ViewResume{.json = view.json, .start = view.start};
  lookup_proposal_ = true;
  proposal_active_ = true;
  return proposal;
}

std::optional<speculative::DraftProposal>
QwenDFlashGpuDraftBackend::TryGrammarDraft(
    std::uint32_t position, std::uint32_t limit, bool sampled,
    const sampling::SamplerState* sampler, std::size_t minimum) {
  grammar_proposal_ = false;
  if (sampler == nullptr || !sampler->HasConstraint() || limit < minimum)
    return std::nullopt;
  const auto drafted = sampler->DraftGrammarTokens(limit);
  if (drafted.size() < minimum)
    return std::nullopt;
  speculative::DraftProposal proposal;
  proposal.start_pos = position;
  proposal.tokens.reserve(drafted.size());
  const auto vocab = executor_->GetModel().GetConfig().vocab_size;
  for (const auto token : drafted) {
    if (std::size_t(token) >= vocab ||
        std::ranges::find(lookup_boundaries_, token) !=
            lookup_boundaries_.end()) {
      break;
    }
    proposal.tokens.push_back(token);
  }
  if (proposal.tokens.size() < minimum)
    return std::nullopt;
  proposal.from_lookup = true;
  if (sampled) {
    proposal.candidates_per_token = 1;
    proposal.candidate_ids = proposal.tokens;
    proposal.candidate_probabilities.assign(proposal.tokens.size(), 1.0F);
  }
  proposed_tokens_ = proposal.tokens;
  grammar_proposal_ = true;
  proposal_active_ = true;
  return proposal;
}

void QwenDFlashGpuDraftBackend::FitGreedyGrammarDraft(
    speculative::DraftProposal& proposal, std::uint32_t limit,
    const sampling::SamplerState* sampler) {
  grammar_proposal_ = false;
  if (sampler == nullptr || !sampler->HasConstraint() || limit == 0)
    return;
  auto walk = *sampler;
  const auto vocab = executor_->GetModel().GetConfig().vocab_size;
  std::size_t valid = 0;
  for (; valid < proposal.tokens.size(); ++valid) {
    const auto token = proposal.tokens[valid];
    if (std::size_t(token) >= vocab || !walk.AllowsToken(token))
      break;
    walk.Accept(token);
  }
  const bool truncated = valid < proposal.tokens.size();
  if (truncated)
    proposal.tokens.resize(valid);
  if (proposal.tokens.size() < limit) {
    const auto tail = walk.DraftGrammarTokens(limit - proposal.tokens.size());
    for (const auto token : tail) {
      if (std::size_t(token) >= vocab ||
          std::ranges::find(lookup_boundaries_, token) !=
              lookup_boundaries_.end()) {
        break;
      }
      proposal.tokens.push_back(token);
    }
  }
  if (truncated || proposal.tokens.size() != valid)
    grammar_proposal_ = true;
}

std::uint32_t QwenDFlashGpuDraftBackend::PendingFeatureCount(
    std::uint32_t current_pos) const {
  if (current_pos < executor_->GetInjectedContextLength()) {
    throw std::logic_error(
        "DFlash committed position precedes injected history");
  }
  // Inject newly committed target tokens into DFlash draft KV cache
  if (current_pos > executor_->GetInjectedContextLength()) {
    const std::uint32_t start_p = executor_->GetInjectedContextLength();
    const std::uint32_t count = current_pos - start_p;
    const std::size_t expected =
        static_cast<std::size_t>(count) * executor_->GetTargetFeaturesSize();
    if (pending_target_features_.size() != expected) {
      throw std::logic_error(
          "DFlash committed target feature history is incomplete");
    }
    return count;
  } else if (!pending_target_features_.empty()) {
    throw std::logic_error(
        "DFlash has target features without a matching committed position");
  }
  return 0;
}

void QwenDFlashGpuDraftBackend::InjectPendingFeatures(
    std::uint32_t current_pos) {
  const auto count = PendingFeatureCount(current_pos);
  if (count == 0)
    return;
  if (!executor_->InjectTargetContext(pending_target_features_,
                                      executor_->GetInjectedContextLength(),
                                      count)) {
    throw std::runtime_error(
        "DFlash committed target feature injection failed");
  }
  pending_target_features_.clear();
}

bool QwenDFlashGpuDraftBackend::AppendTargetContext(
    const speculative::DraftTargetContext& context, std::uint32_t position) {
  CheckContinuation();
  if (!primed_ || proposal_active_ ||
      context.hidden_size != executor_->GetTargetFeaturesSize() ||
      context.prompt_hidden_states.size() !=
          context.prompt_tokens.size() * context.hidden_size) {
    return false;
  }
  InjectPendingFeatures(position);
  return executor_->InjectTargetContext(
      context.prompt_hidden_states, position,
      static_cast<std::uint32_t>(context.prompt_tokens.size()));
}

speculative::DraftProposal QwenDFlashGpuDraftBackend::ProposeImpl(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state, const sampling::SamplerState* sampler,
    bool wide) {
  CheckContinuation();
  if (!primed_ || prompt_tokens.empty() || current_pos == 0) {
    throw std::logic_error("DFlash GPU draft backend is not primed");
  }
  if (proposal_active_) {
    throw std::logic_error("DFlash GPU proposal feedback is pending");
  }

  InjectPendingFeatures(current_pos);

  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  const std::uint32_t context_budget =
      current_pos < config_.max_context ? config_.max_context - current_pos - 1U
                                        : 0;
  // A copy needs no draft forward; its cost is the verification rows, whose
  // shared projections a wider pass reads once (kMaxWideVerificationRows).
  wide = wide && config_.max_copy_rows > OrdinaryRows();
  const auto copy_rows = wide ? std::min(std::max(copy_rows_, OrdinaryRows()),
                                         config_.max_copy_rows)
                              : OrdinaryRows();
  if (auto copied =
          TryLookup(prompt_tokens, current_pos,
                    std::min(max_tokens, context_budget), temperature > 0.0F,
                    copy_rows - 1, ProposalsMayVary(temperature, sampler))) {
    lookup_wide_ = wide;
    return std::move(*copied);
  }
  const std::uint32_t count =
      controller_.Choose(std::min(max_tokens, context_budget), current_pos);
  if (count == 0) {
    if (auto grammar = TryGrammarDraft(
            current_pos,
            std::min({max_tokens, context_budget, config_.max_draft_tokens}),
            temperature > 0.0F, sampler, 1)) {
      return std::move(*grammar);
    }
    return proposal;
  }

  proposed_tokens_.clear();

  std::vector<float> sample_uniforms;
  if (temperature > 0.0F) {
    sample_uniforms.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
      sample_uniforms.push_back(
          static_cast<float>(sampling::Uniform(rng_state)));
    }
    proposal.candidates_per_token =
        executor_->GetModel().GetDFlashConfig().selector_top_k;
  }
  // This request decodes alone: speculative::DraftSubsetAllowed holds.
  const bool draft_subset = UseDraftSubset(prompt_tokens, current_pos, true);
  proposed_tokens_ = executor_->ForwardBlock(
      prompt_tokens.back(), current_pos, count, temperature, sample_uniforms,
      nullptr, temperature > 0.0F ? &proposal.candidate_ids : nullptr,
      temperature > 0.0F ? &proposal.candidate_probabilities : nullptr, {},
      sampler, draft_subset);

  proposal.tokens = proposed_tokens_;
  if (temperature <= 0.0F) {
    FitGreedyGrammarDraft(
        proposal,
        std::min({max_tokens, context_budget, config_.max_draft_tokens}),
        sampler);
    proposed_tokens_ = proposal.tokens;
  }
  proposal_active_ = !proposal.tokens.empty();
  return proposal;
}

void QwenDFlashGpuDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId correction_token) {
  CheckContinuation();
  (void)correction_token;
  if (!proposal_active_ || accepted.size() > proposed_tokens_.size()) {
    throw std::logic_error("DFlash GPU proposal feedback is invalid");
  }

  if (grammar_proposal_) {
    // Grammar-derived drafts do not reflect neural drafter acceptance.
  } else if (lookup_proposal_) {
    if (lookup_view_)
      views_.Observe(*lookup_view_, proposed_tokens_.size(), accepted.size());
    else
      lookup_.Observe(lookup_start_, proposed_tokens_.size(), accepted.size());
    if (lookup_wide_)
      ObserveCopyWidth(proposed_tokens_.size() + 1, accepted.size() + 1);
  } else {
    controller_.Observe(accepted.size(), proposed_tokens_.size());
  }
  grammar_proposal_ = false;
  lookup_proposal_ = false;
  lookup_wide_ = false;
  proposal_active_ = false;
  proposed_tokens_.clear();
  CatchUpPendingFeatures();
}

void QwenDFlashGpuDraftBackend::ObserveCopyWidth(std::size_t rows,
                                                 std::size_t kept) noexcept {
  // Two whole copies in a row at the current width double it; any rejected
  // copy returns it to the ordinary width. A whole copy shorter than the
  // width (its source ended) leaves the width unchanged.
  const auto width = std::max(copy_rows_, OrdinaryRows());
  if (kept < rows) {
    copy_rows_ = OrdinaryRows();
    copy_streak_ = 0;
  } else if (rows >= width && ++copy_streak_ >= 2) {
    copy_rows_ = std::min(2 * width, config_.max_copy_rows);
    copy_streak_ = 0;
  }
}

void QwenDFlashGpuDraftBackend::CatchUpPendingFeatures() {
  const std::size_t width = executor_->GetTargetFeaturesSize();
  if (width == 0)
    return;
  const std::size_t rows = pending_target_features_.size() / width;
  if (rows <= kMaxPendingRows)
    return;
  // Every row but the last reaches the draft K/V now, as prompt rows do; the
  // next proposal injects the last one as after an ordinary verification.
  const auto count = static_cast<std::uint32_t>(rows - 1);
  if (!executor_->InjectTargetContext(
          std::span<const float>(pending_target_features_)
              .first(std::size_t{count} * width),
          executor_->GetInjectedContextLength(), count))
    throw std::runtime_error("DFlash wide target feature injection failed");
  pending_target_features_.erase(
      pending_target_features_.begin(),
      pending_target_features_.begin() +
          static_cast<std::ptrdiff_t>(std::size_t{count} * width));
}

void QwenDFlashGpuDraftBackend::UpdateTargetHidden(
    std::span<const float> hidden) {
  CheckContinuation();
  const std::size_t enc_in_dim = executor_->GetTargetFeaturesSize();
  if (hidden.size() != enc_in_dim) {
    throw std::invalid_argument(
        "DFlash committed target feature width is invalid");
  }
  pending_target_features_.insert(pending_target_features_.end(),
                                  hidden.begin(), hidden.end());
}

void QwenDFlashGpuDraftBackend::DiscardPendingTargetContext(
    std::uint32_t position) {
  CheckContinuation();
  if (proposal_active_ || executor_->GetInjectedContextLength() != position)
    throw std::logic_error("DFlash cancellation frontier is not retained");
  pending_target_features_.clear();
}

std::size_t QwenDFlashGpuDraftBackend::SnapshotPayloadBytes() const {
  const std::size_t gpu_bytes = CheckedPersistentAdd(
      executor_->SnapshotPayloadBytes(),
      sizeof(float) + sizeof(std::uint32_t) +
          sizeof(speculative::PromptLookup<tokenization::TokenId>::State));
  if (pending_target_features_.size() >
      (std::numeric_limits<std::size_t>::max() - gpu_bytes) / sizeof(float)) {
    throw std::overflow_error("DFlash snapshot size overflows");
  }
  return gpu_bytes + pending_target_features_.size() * sizeof(float);
}

std::unique_ptr<speculative::IDraftBackendSnapshot>
QwenDFlashGpuDraftBackend::Snapshot() const {
  if (proposal_active_) {
    throw std::logic_error(
        "DFlash snapshot requires a committed proposal boundary");
  }
  return std::make_unique<QwenDFlashDraftSnapshot>(
      executor_->SaveSnapshot(), pending_target_features_,
      executor_->GetTargetFeaturesSize(), config_, controller_.State(),
      controller_.LastFullWidth(), primed_, lookup_.Save());
}

void QwenDFlashGpuDraftBackend::RestoreSnapshot(
    const speculative::IDraftBackendSnapshot& snapshot) {
  CheckContinuation();
  const auto* dflash_snapshot =
      dynamic_cast<const QwenDFlashDraftSnapshot*>(&snapshot);
  if (dflash_snapshot == nullptr || dflash_snapshot->gpu_snapshot == nullptr) {
    throw std::invalid_argument(
        "DFlash draft snapshot is incompatible with the backend");
  }
  const std::size_t feature_width = executor_->GetTargetFeaturesSize();
  if (feature_width == 0 ||
      dflash_snapshot->config.max_context != config_.max_context ||
      dflash_snapshot->config.max_draft_tokens != config_.max_draft_tokens ||
      dflash_snapshot->config.policy != config_.policy ||
      dflash_snapshot->pending_target_features.size() % feature_width != 0) {
    throw std::invalid_argument(
        "DFlash draft snapshot has malformed pending target features");
  }
  auto controller = controller_;
  controller.Restore(dflash_snapshot->controller_state,
                     dflash_snapshot->last_full_width);
  if (!speculative::PromptLookup<tokenization::TokenId>::Valid(
          dflash_snapshot->lookup,
          dflash_snapshot->gpu_snapshot->ValidContext() +
              dflash_snapshot->pending_target_features.size() / feature_width))
    throw std::invalid_argument("DFlash lookup snapshot has invalid positions");
  executor_->RestoreSnapshot(*dflash_snapshot->gpu_snapshot);
  controller_ = controller;
  lookup_.Restore(dflash_snapshot->lookup);
  views_.Clear();
  lookup_proposal_ = false;
  grammar_proposal_ = false;
  ResetCopyWidth();
  pending_target_features_ = dflash_snapshot->pending_target_features;
  proposed_tokens_.clear();
  primed_ = dflash_snapshot->primed;
  proposal_active_ = false;
  draft_vocab_stale_ = true;
}

void QwenDFlashGpuDraftBackend::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  CheckContinuation();
  if (payload.size() < kDFlashDraftPersistentHeaderBytes ||
      !std::equal(kDFlashDraftPersistentMagic.begin(),
                  kDFlashDraftPersistentMagic.end(), payload.begin()) ||
      (GetLittleEndian<std::uint32_t>(payload, 8) !=
           kDFlashDraftPersistentVersion &&
       GetLittleEndian<std::uint32_t>(payload, 8) != 3) ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kDFlashDraftPersistentHeaderBytes ||
      (GetLittleEndian<std::uint32_t>(payload, 8) == 3 &&
       GetLittleEndian<std::uint64_t>(payload, 72) != 0)) {
    throw std::invalid_argument("DFlash draft persistent header is invalid");
  }
  const std::uint32_t flags = GetLittleEndian<std::uint32_t>(payload, 16);
  const std::size_t feature_width = GetLittleEndian<std::uint32_t>(payload, 20);
  const std::size_t pending_count =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 24));
  const std::size_t gpu_payload_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
  const std::size_t total_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
  const std::uint32_t injected_context =
      GetLittleEndian<std::uint32_t>(payload, 48);
  const std::uint32_t max_context = GetLittleEndian<std::uint32_t>(payload, 52);
  const float controller_state =
      std::bit_cast<float>(GetLittleEndian<std::uint32_t>(payload, 56));
  const auto policy = GetLittleEndian<std::uint32_t>(payload, 60);
  const auto max_draft_tokens = GetLittleEndian<std::uint32_t>(payload, 64);
  const auto last_full_width = GetLittleEndian<std::uint32_t>(payload, 68);
  const std::size_t expected_feature_width = executor_->GetTargetFeaturesSize();

  if ((flags & ~kDFlashDraftPrimedFlag) != 0 || feature_width == 0 ||
      feature_width != expected_feature_width ||
      pending_count >
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t) ||
      pending_count % feature_width != 0 ||
      max_context != config_.max_context ||
      policy != static_cast<std::uint32_t>(config_.policy) ||
      max_draft_tokens != config_.max_draft_tokens ||
      injected_context > config_.max_context ||
      pending_count / feature_width >
          static_cast<std::size_t>(config_.max_context - injected_context) ||
      total_bytes != payload.size()) {
    throw std::invalid_argument(
        "DFlash draft persistent metadata is incompatible");
  }
  auto controller = controller_;
  controller.Restore(controller_state, last_full_width);
  speculative::PromptLookup<tokenization::TokenId>::State lookup;
  if (GetLittleEndian<std::uint32_t>(payload, 8) >= 4)
    lookup = {GetLittleEndian<std::uint32_t>(payload, 72),
              GetLittleEndian<std::uint32_t>(payload, 76)};
  if (!speculative::PromptLookup<tokenization::TokenId>::Valid(
          lookup, injected_context + pending_count / feature_width))
    throw std::invalid_argument(
        "DFlash persistent lookup positions are invalid");
  const bool primed = (flags & kDFlashDraftPrimedFlag) != 0;
  if (!primed && (injected_context != 0 || pending_count != 0)) {
    throw std::invalid_argument("DFlash draft unprimed payload contains state");
  }
  const std::size_t gpu_offset = kDFlashDraftPersistentHeaderBytes;
  const std::size_t pending_offset =
      CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
  const std::size_t pending_bytes = pending_count * sizeof(std::uint32_t);
  if (CheckedPersistentAdd(pending_offset, pending_bytes) != payload.size()) {
    throw std::invalid_argument(
        "DFlash draft persistent payload size is invalid");
  }

  std::vector<float> pending_target_features;
  pending_target_features.reserve(pending_count);
  for (std::size_t index = 0; index < pending_count; ++index) {
    pending_target_features.push_back(
        std::bit_cast<float>(GetLittleEndian<std::uint32_t>(
            payload, pending_offset + index * sizeof(std::uint32_t))));
  }

  executor_->RestorePersistentSnapshot(
      payload.subspan(gpu_offset, gpu_payload_bytes));
  if (executor_->GetInjectedContextLength() != injected_context) {
    throw std::invalid_argument(
        "DFlash draft persistent context length is inconsistent");
  }
  pending_target_features_ = std::move(pending_target_features);
  controller_ = controller;
  lookup_.Restore(lookup);
  views_.Clear();
  lookup_proposal_ = false;
  grammar_proposal_ = false;
  ResetCopyWidth();
  proposed_tokens_.clear();
  primed_ = primed;
  proposal_active_ = false;
  draft_vocab_stale_ = true;
}

void QwenDFlashGpuDraftBackend::Reset() noexcept {
  try {
    CheckContinuation();
  } catch (...) {
    if (continuation_hooks_)
      continuation_hooks_->WriteFailed();
    return;
  }
  executor_->Reset();
  controller_.Reset();
  lookup_.Clear();
  views_.Clear();
  lookup_proposal_ = false;
  grammar_proposal_ = false;
  ResetCopyWidth();
  pending_target_features_.clear();
  proposed_tokens_.clear();
  primed_ = false;
  proposal_active_ = false;
  draft_vocab_stale_ = true;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)

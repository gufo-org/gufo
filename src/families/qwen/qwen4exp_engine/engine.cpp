#include "src/families/qwen/qwen4exp_engine/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_partition.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/qwen4exp_continuation_hooks.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/distributed/tp_all_reduce.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::models::qwen4exp {
namespace {

// The narrow prompt pass is the weight source's PreferredPrefillChunk():
// 4096 rows for GGUF. gfx1151, served repository prompts: 4096-token chunks
// prefill 24K-102K tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at
// d32K). Each chunk's n-gram gather grows with it; next-chunk prefetch
// overlaps that read. Prefill logits do not depend on the chunk size
// (pre-budget queries always take the dense attention tiles).
// A prompt pass the scheduler leaves unbounded (no session decoding beside
// it, none free to admit an arrival) takes up to this many rows when the
// host has the memory: served prompts of 28K-85K tokens
// prefill 2-7% faster than in 4096-row passes (#952). Those passes run on a
// second set of the row buffers (4.6 GiB), mapped only while they run and
// freed at the next decode step, so loading costs no more memory than
// before. Passes beside decoders stay narrow: a decoder would wait for every
// layer group of a wider pass (1.4 s instead of 0.6 s between tokens). With
// the tail rows, the widest pass plus the indexer's top-k rows fills a
// 16,384-row ring.
constexpr std::uint32_t kWidePrefillChunkTokens = 14208;
/// Rows an autoregressive session verifies at once: the anchor and the
/// grammar's forced tokens after it (Session::PrepareDecode). Eight rows
/// keep the decode-sized graph shapes and the seven rollback rows.
constexpr std::uint32_t kGrammarVerifyRows = 8;
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// A snapshot under a request adapter selection: its digest follows the
/// header.
constexpr std::array<char, 8> kLoraSnapshotMagic{'Q', 'F', 'N', 'L',
                                                 'O', 'R', 'A', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  /// Dynamic YaRN factor the saved keys are rotated with (1: native).
  float yarn_factor{1.0F};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

/// The request's grammar for FitDflash2Block.
struct SamplerGrammar {
  sampling::SamplerState state;
  [[nodiscard]] bool Allows(std::int32_t token) const {
    return token >= 0 &&
           state.AllowsToken(static_cast<sampling::TokenId>(token));
  }
  void Accept(std::int32_t token) {
    state.Accept(static_cast<sampling::TokenId>(token));
  }
};

/// FitDflash2Block for a request with a grammar (tool calls, JSON);
/// `sampler` has not yet accepted the anchor.
void ConstrainDflash2Drafts(Dflash2::Request& rq,
                            const sampling::SamplerState& sampler) {
  if (!rq.constrained || rq.n == 0)
    return;
  SamplerGrammar grammar{sampler};
  grammar.Accept(rq.anchor);
  FitDflash2Block(rq, grammar);
}

}  // namespace

Model::Model(const ModelOptions& options)
    : batch_policy_(options.traits->mtp_costs()),
      draft_prefix_(options.traits->DraftVocabPrefix()),
      lora_model_(std::make_unique<hip::DeviceLoraModel>()),
      adapted_batch_policy_(
          std::make_unique<hip::SelectionFeedback<MtpBatchController>>(
              options.traits->mtp_costs())) {}

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  return Load(model_path, options, nullptr, nullptr, error_msg);
}

std::shared_ptr<Model> Model::Load(
    const std::string& model_path, const ModelOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error_msg) {
  if (options.traits == nullptr || options.ops == nullptr) {
    AssignError(error_msg, "qwen4exp model traits and operators are required");
    return nullptr;
  }
  std::shared_ptr<Model> m(new Model(options));
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (options.tp_communicator != nullptr) {
    const char* refusal = options.tp_communicator->world_size() != 2
                              ? "TP runs exactly two ranks"
                          : !options.dflash_model_path.empty()
                              ? "TP=2 does not run a DFlash2 drafter"
                          : stages != nullptr || weights != nullptr
                              ? "TP=2 runs the built-in GGUF weights and stages"
                              : nullptr;
    if (refusal != nullptr) {
      AssignError(error_msg, refusal);
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty() && !options.dflash_model_path.empty()) {
    AssignError(error_msg, "MTP and DFlash2 drafters are exclusive");
    return nullptr;
  }
  if ((!options.mtp_model_path.empty() || !options.dflash_model_path.empty()) &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg, std::string(options.traits->display_name()) +
                               " MTP supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = options;
  const bool custom_weights = weights != nullptr;
  m->builtin_traversal_ = !custom_weights && !stages;
  m->source_ = weights ? std::move(weights)
                       : ext::qwen::qwen4exp::CreateGgufWeightSource(
                             std::string(options.traits->display_name()));
  m->stages_ = stages ? std::move(stages)
                      : std::make_unique<ext::qwen::qwen4exp::Stages>();
  m->prefill_chunk_ = m->source_->PreferredPrefillChunk();
  if (m->prefill_chunk_ == 0) {
    AssignError(error_msg, "weight source prefill chunk must be positive");
    return nullptr;
  }
  if (!m->source_->Open(model_path, options.mtp_model_path, error_msg)) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>();
  if (!m->source_->BindTrunk(m->weights_.get(), error_msg)) {
    return nullptr;
  }
  if (!options.traits->AcceptsConfig(m->weights_->config, error_msg) ||
      !options.traits->AcceptsWeights(*m->weights_, nullptr, error_msg)) {
    return nullptr;
  }
  if (options.rope_scaling.has_value()) {
    if (!ValidateRopeScaling(*options.rope_scaling,
                             m->weights_->config.context_length, error_msg)) {
      return nullptr;
    }
    m->weights_->config.rope_scaling = *options.rope_scaling;
  }
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.MaxContextLength()) +
                               " tokens");
    return nullptr;
  }
  try {
    m->vision_ =
        qwen::vision::Encoder::Open(m->source_->VisionPath(model_path),
                                    options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ = m->source_->Tokenizer(c, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  // The token-shape table decodes the vocabulary once: at load, not inside
  // the first request's prompt lookup.
  (void)m->TokenShape(0);
  if (const auto think_end = m->tokenizer_->FindSpecialToken("</think>");
      think_end.has_value()) {
    m->think_end_token_ = *think_end;
  }
  if (c.ple_layer >= 0) {
    m->ngram_ = m->source_->Ngram(*m->weights_, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_weights_ = std::make_unique<MtpWeights>();
    if (!m->source_->BindMtp(c, m->mtp_weights_.get(), error_msg)) {
      return nullptr;
    }
    if (!options.traits->AcceptsWeights(*m->weights_, m->mtp_weights_.get(),
                                        error_msg)) {
      return nullptr;
    }
  }
  const bool dflash = !options.dflash_model_path.empty();
  std::optional<distributed::TpPartition> partition;
  if (options.tp_communicator != nullptr) {
    partition = distributed::TpPartition::Create(
        c.expert_ff, options.tp_communicator->rank(), 2, error_msg);
    if (!partition)
      return nullptr;
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, m->mtp_weights_.get(),
                                         *m->source_, error_msg, dflash,
                                         partition ? &*partition : nullptr);
  if (!m->device_) {
    return nullptr;
  }
  if (m->mtp_weights_ && m->device_->output().format_state != nullptr) {
    // Draft tables copy head rows, which only a GGUF matrix addresses.
    ext::qwen::qwen4exp::Tensor head;
    if (!m->source_->DraftHead(rocm::ToTensor(m->device_->output()), &head,
                               error_msg) ||
        (!head.empty() &&
         !m->device_->UseDraftSource(rocm::FromTensor(head), error_msg)))
      return nullptr;
  }
  if ((m->mtp_weights_ || !options.dflash_model_path.empty()) &&
      m->device_->output().rows > m->draft_prefix_) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = m->draft_prefix_; id < m->device_->output().rows;
         ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < speculative::kDraftVocabExtraRows &&
        !m->mtp_weights_) {
      // DFlash2 (Dflash2::Target::prefix): the drafter keeps the tables.
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      m->d2_specials_ = std::move(specials);
      m->d2_subset_ = true;
    } else if (specials.size() < speculative::kDraftVocabExtraRows) {
      // MTP: a request's table also takes each draft vocabulary extension
      // group (ModelTraits::DraftExtension) once the request commits one of
      // the group's triggers.
      auto extension = options.traits->DraftExtension(
          *m->tokenizer_, m->draft_prefix_, m->device_->output().rows);
      if (extension.groups.size() > speculative::kDraftExtensionGroups) {
        if (error_msg != nullptr)
          *error_msg = "too many draft extension groups";
        return nullptr;
      }
      const auto vocab = static_cast<std::size_t>(m->device_->output().rows);
      m->draft_extension_group_.assign(vocab, 0);
      m->draft_extension_widens_.assign(vocab, 0);
      std::vector<std::vector<std::int32_t>> groups;
      for (std::size_t g = 0; g < extension.groups.size(); ++g) {
        const auto bit = static_cast<std::uint16_t>(1U << g);
        auto& group = extension.groups[g];
        for (const auto id : group.triggers)
          if (id >= 0 && static_cast<std::size_t>(id) < vocab)
            m->draft_extension_widens_[static_cast<std::size_t>(id)] |= bit;
        for (const auto id : group.ids) {
          if (id < 0 || static_cast<std::size_t>(id) >= vocab ||
              m->draft_extension_group_[static_cast<std::size_t>(id)] != 0) {
            if (error_msg != nullptr)
              *error_msg = "draft extension groups must be disjoint";
            return nullptr;
          }
          m->draft_extension_group_[static_cast<std::size_t>(id)] = bit;
        }
        groups.push_back(std::move(group.ids));
      }
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(m->draft_prefix_, std::move(specials),
                                     std::move(groups), error_msg))
        return nullptr;
      m->draft_subset_ = true;
    }
  }
  // Speculative decode steps (Session::DecodeStep, which serving runs only
  // with a drafter) screen the output head for greedy and top-k selections
  // (Executor::Forward's screen_top): its planar layout, in its own bytes.
  // The conversion follows every load-time copy of its rows (draft tables,
  // the drafter's Q2_K head); the drafter rescores the planar rows.
  std::string planar_error;
  const bool planar_head = (m->device_->has_mtp() || dflash) &&
                           m->builtin_traversal_ &&
                           m->device_->PlanarHeadEligible(&planar_error);
  if (!planar_error.empty()) {
    AssignError(error_msg, planar_error);
    return nullptr;
  }
  if (dflash) {
    const auto& embd = m->device_->q8_token_embd();
    rocm::DeviceTensor head = m->device_->output();
    if (head.format_state != nullptr) {
      // The drafter scores Q8_0 head rows: the source's GGUF copy of a head
      // the kernels read in its own format.
      ext::qwen::qwen4exp::Tensor copy;
      if (!m->source_->DraftHead(rocm::ToTensor(head), &copy, error_msg))
        return nullptr;
      if (!copy.empty())
        head = rocm::FromTensor(copy);
    }
    if (embd.type != core::GgmlType::kQ8_0 ||
        head.type != core::GgmlType::kQ8_0 || head.format_state != nullptr ||
        embd.cols != c.hidden_size || head.cols != c.hidden_size) {
      AssignError(error_msg,
                  "DFlash2 needs the Q8_0 token embedding and output head");
      return nullptr;
    }
    m->dflash_ = Dflash2::Open(
        options.dflash_model_path,
        {.token_embd = embd.data,
         .output = head.data,
         .width = static_cast<int>(c.hidden_size),
         .layers = static_cast<int>(c.num_layers),
         .vocab = static_cast<int>(c.vocab_size),
         .prefix = m->d2_subset_ ? static_cast<int>(m->draft_prefix_) : 0,
         .output_planar =
             planar_head && head.data == m->device_->output().data},
        error_msg);
    if (!m->dflash_)
      return nullptr;
  }
  if (planar_head && !m->device_->MakeHeadPlanar(error_msg))
    return nullptr;
  rocm::Executor::Options exec;
  exec.narrow_batch = m->PrefillThroughCapacity();
  // A TP=2 prompt pass is at most two narrow batches, whose exchanges
  // overlap (Executor::ForwardPair). Both ranks size it alike; one host's
  // wide passes depend on its free memory.
  exec.max_batch = options.tp_communicator != nullptr
                       ? std::min(2 * exec.narrow_batch, options.max_context)
                       : std::min(kWidePrefillChunkTokens + kPrefillTailTokens,
                                  options.max_context);
  exec.max_logit_rows =
      m->mtp_weights_ || m->dflash_
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  // Without a drafter, sessions still verify grammar forced tokens. Their
  // snapshots, cache identity and hidden rows keep max_speculative == 1.
  if (exec.max_logit_rows == 1) {
    exec.max_logit_rows = std::min(exec.max_batch, kGrammarVerifyRows);
    exec.max_verify = exec.max_logit_rows;
  }
  exec.max_context = options.max_context;
  exec.stages = m->stages_.get();
  exec.stage_hooks = exec.stages->Hooks();
  m->text_lora_traversal_ =
      m->builtin_traversal_ ||
      (exec.stage_hooks & ext::qwen::qwen4exp::kTextAdapters);
  if (custom_weights && m->text_lora_traversal_)
    m->weights_->hadamard_folded |=
        HadamardFoldedOrUnreadable(model_path, m->base_metadata_unreadable_);
  if (m->dflash_) {
    exec.dflash2_layers = m->dflash_->TargetLayers();
    exec.dflash2_mixed = m->dflash_->feature() == Dflash2::Feature::kMixedRead;
  }
  exec.bf16_prefill_residual = options.traits->bf16_prefill_residual();
  exec.ops = options.ops;
  exec.text_lora = m->SupportsTextLora();
  if (options.tp_communicator != nullptr) {
    auto reduce = gufo::distributed::MakeTpAllReduce(options.tp_communicator);
    exec.all_reduce = std::move(reduce.reduce);
    exec.start_reduce = std::move(reduce.start);
    exec.finish_reduce = std::move(reduce.finish);
    exec.reduce_status = std::move(reduce.status);
  }
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission (5–12 ms here).
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  std::unique_ptr<Session> session(
      new Session(shared_from_this(), std::move(native)));
  if (mode == core::SessionMode::kSpeculative && dflash_ &&
      !dflash_->NewState(&session->d2_, error_msg))
    return nullptr;
  return session;
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(prefill_chunk_, options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(prefill_chunk_ + kPrefillTailTokens, options_.max_context);
}

std::size_t Model::StepThrough(std::size_t remaining,
                               std::size_t budget) const {
  const std::size_t narrow = PrefillThroughCapacity();
  const bool wide = budget > narrow && remaining > narrow &&
                    executor_->AcquireWidePasses(remaining);
  return wide ? std::size_t{executor_->pass_rows()} : narrow;
}

std::size_t Model::StepCapacity(std::size_t remaining,
                                std::size_t budget) const {
  const std::size_t through = StepThrough(remaining, budget);
  if (remaining <= through)
    return through;
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PlannedThrough() const noexcept {
  return executor_->max_batch();
}

std::size_t Model::PlannedChunk() const noexcept {
  const std::size_t through = PlannedThrough();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PassThrough() const noexcept {
  return executor_->pass_rows();
}

std::size_t Model::PassChunk() const noexcept {
  const std::size_t through = executor_->pass_rows();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

void Model::ReleaseWidePasses() const {
  executor_->ReleaseWidePasses();
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

std::size_t Model::ExpandedQ8_0Tensors() const noexcept {
  std::size_t count = 0;
  for (const LayerWeights& layer : weights_->layers) {
    count += qwen4exp::ExpandedQ8_0Tensors(layer);
  }
  return count;
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < draft_prefix_ ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  return source_->ModelName();
}

std::string Model::ArtifactIdentity() const {
  return source_->Identity();
}

std::string Model::DraftIdentity() const {
  return source_->DraftIdentity();
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

void Model::PlaceNgramTable(std::uint64_t host_needed) {
  if (!ngram_ || ngram_->Resident())
    return;
  const auto storage = ngram_->DescribeStorage();
  const auto table_bytes = ngram_->EncodedBytes();
  const auto available = ext::HostAvailableBytes();
  const auto placement =
      ChooseNgramPlacement(storage, table_bytes, available, host_needed);
  std::string line =
      "event=ngram_table device=" + storage.storage.device + " medium=" +
      std::string(platform::StorageMediumName(storage.storage.medium));
  if (storage.probe.has_value()) {
    line +=
        " probe_median_us=" + std::to_string(storage.probe->median.count()) +
        " probe_reads=" + std::to_string(storage.probe->reads);
  }
  line += " table_bytes=" + std::to_string(table_bytes) +
          " host_available_bytes=" + std::to_string(available) +
          " host_needed_bytes=" + std::to_string(host_needed) +
          " reason=" + std::string(placement.reason);
  if (!placement.resident) {
    // On slow storage without room, say what keeps the table on disk.
    const bool slow = placement.reason == "no_room";
    line += " resident=false";
    if (slow)
      server::Logger::Warn("loader", line);
    else
      server::Logger::Info("loader", line);
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  std::string error;
  const bool loaded = ngram_->LoadResident(&error);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
  if (!loaded) {
    server::Logger::Warn("loader",
                         line + " resident=false error=\"" + error + "\"");
    return;
  }
  server::Logger::Info("loader",
                       line + " resident=true load_ms=" + std::to_string(ms));
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  // Rollback rows for the longest verification: drafts in a speculative
  // session, grammar forced tokens in an autoregressive one.
  return executor_->SessionBytes(mode, context, executor_->max_verify() - 1) +
         vision +
         (mode == core::SessionMode::kSpeculative && dflash_
              ? dflash_->StateBytes()
              : 0);
}

std::size_t Model::DemandMappedBytes(core::SessionMode mode,
                                     std::uint32_t context) const {
  return executor_->DemandMappedBytes(mode, context);
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

void Model::LimitCopyRows(std::uint32_t rows) noexcept {
  executor_->LimitCopyRows(rows);
}

std::uint32_t Model::MaxCopyRows() const noexcept {
  return executor_->max_copy_rows();
}

void Model::SetPrefillYield(std::size_t groups,
                            std::function<void()> yield) const {
  if (groups < 2 || !yield) {
    executor_->SetLayerHook({}, {});
    return;
  }
  executor_->SetLayerHook(executor_->LayerHookBoundaries(groups),
                          std::move(yield));
}

std::shared_ptr<mem::StateAccount> Session::StateAccount() const {
  return session_->state_account();
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->traits().mtp_costs(),
                    model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency()),
      draft_vocab_(speculative::kDraftVocabExtraRows - model_->draft_specials_),
      d2_adapted_(
          std::make_unique<hip::SelectionFeedback<D2Estimates>>(D2Estimates{
              Dflash2Calibration{model_->traits().dflash2_policy(), false},
              Dflash2Calibration{Dflash2ChainPrior()},
              Dflash2Rate{d2_costs_}})) {
  logits_.resize(model_->VocabSize());
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      model_->draft_extension(), &draft_added_);
  if (!exec.AppendDraftRows(*session_, first + tabled, draft_added_, error_msg))
    return false;
  const auto groups = draft_vocab_.extended();
  if (groups == exec.DraftTableExtension(*session_))
    return true;
  // Tokens the table took before a group's trigger may be that group's rows.
  // Empty their slots: a sampled proposal must not see a token twice.
  draft_covered_.clear();
  const auto rare = draft_vocab_.rare();
  for (std::size_t i = 0; i < rare.size(); ++i)
    if ((model_->draft_extension().Group(rare[i]) & groups) != 0)
      draft_covered_.push_back(first + static_cast<std::uint32_t>(i));
  return exec.ExtendDraftTable(*session_, groups, draft_covered_, error_msg);
}

Session::~Session() {
  Dflash2::FreeState(d2_);
}

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
  view_lookup_.BeginRequest();
  ResetThinkCloseCache();
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  // Sampled widths learn within the request only: a seeded request replays
  // the same widths, and so the same text, whatever ran before it.
  ResetSampledDraftPolicy();
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

void Session::ResetImpl(bool reuse_scratch) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_scratch);
  tokens_.clear();
  ForgetDraftVocab();
  lookup_.Clear();
  ClearLineView();
  ResetThinkCloseCache();
  hidden_base_ = 0;
  draft_length_.Reset();
  d2_.first = d2_.valid = d2_.pending = 0;
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return LoraIdentity().size() +
         SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  // Under TP=2, both ranks would have to capture the same in-pass points.
  if (!session_->VisionLayout().images.empty() ||
      model_->TpCommunicator() != nullptr)
    return 0;
  return LoraIdentity().size() +
         SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg) || !CompleteLogits(error_msg))
    return nullptr;
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const auto lora_identity = LoraIdentity();
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes + lora_identity.size()));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic =
          lora_identity.empty() ? kSessionSnapshotMagic : kLoraSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .yarn_factor = model_->executor_->YarnFactor(state),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!lora_identity.empty()) {
    std::memcpy(out, lora_identity.data(), lora_identity.size());
    out += lora_identity.size();
  }
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  const auto lora_identity = LoraIdentity();
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != (lora_identity.empty() ? kSessionSnapshotMagic
                                             : kLoraSnapshotMagic) ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      header.executor_bytes > payload.size() ||
      payload.size() - header.executor_bytes !=
          lora_identity.size() +
              SessionSnapshotHostBytes(header.token_count, header.vocab_size,
                                       header.image_identity_bytes)) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  if (!std::equal(lora_identity.begin(), lora_identity.end(), in)) {
    AssignError(error_msg, "snapshot requires its matching LoRA selection");
    return false;
  }
  in += lora_identity.size();
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  auto next_drafts = MtpEnabled()
                         ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count)
                         : 0;
  if (MtpEnabled() && model_->draft_subset_) {
    // The next request's sampler/head is not known yet. Avoid discarding
    // existing scratch that either eligible policy can use after restore.
    next_drafts = std::max(next_drafts,
                           restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count, 0, true));
  }
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  ForgetDraftVocab();
  lookup_.Restore(header.lookup);
  ClearLineView();
  ResetThinkCloseCache();
  logits_ = std::move(logits);
  logits_screened_ = 0;
  hidden_base_ = info.position - info.hidden_rows;
  // (session snapshots carry no drafter context: it restarts at the end)
  d2_.first = d2_.valid = info.position;
  d2_.pending = 0;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  // The restored keys keep the factor they were saved with; the next Feed or
  // decode moves the session to the factor its positions need.
  model_->executor_->AdoptYarnFactor(*session_, header.yarn_factor);
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && candidates == nullptr ? &draft_token_ : nullptr,
           .confidence = &draft_confidence_,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row,
                     propose.empty() || !propose[i]});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::span<const std::uint32_t> boundaries,
                   std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume) {
  const bool capturing = checkpoints != nullptr || bool(consume);
  if (checkpoints != nullptr)
    checkpoints->resize(boundaries.size());
  // The first boundary no pass has captured yet.
  std::size_t next_boundary = 0;
  rocm::Executor& exec = *model_->executor_;
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  // A prompt longer than one narrow pass takes wide passes when the host can
  // spare their scratch (the runner already asked when its step allows it).
  if (prefill && tokens.size() > exec.narrow_batch())
    (void)exec.AcquireWidePasses(tokens.size());
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    auto capacity = remaining <= exec.pass_rows()
                        ? std::size_t{exec.pass_rows()}
                        : model_->PassChunk();
    // A TP rank takes more than one narrow batch only as a paired prompt pass.
    if (!prefill && model_->TpCommunicator() != nullptr)
      capacity = std::min<std::size_t>(capacity, exec.narrow_batch());
    std::size_t n = std::min<std::size_t>(capacity, remaining);
    // A following pass starts on a selection block (WmmaCausalAttention).
    const auto align = [&] {
      if (const auto end = tokens_.size() + n;
          prefill && off + n < tokens.size() && end % ratio != 0 &&
          n > end % ratio)
        n -= end % ratio;
    };
    align();
    // A TP rank runs a pass wider than one batch only as two batches
    // (Executor::ForwardPair), whose halves must each fit a batch: a last
    // pass of nearly two batches from a position off a selection block does
    // not split so. It then takes one batch now; both ranks decide alike.
    if (prefill && model_->TpCommunicator() != nullptr &&
        n > exec.narrow_batch() &&
        !exec.PairsPass(static_cast<std::uint32_t>(tokens_.size()),
                        static_cast<std::uint32_t>(n))) {
      n = exec.narrow_batch();
      align();
    }
    // This pass captures boundaries [next_boundary, last_boundary) in place.
    std::size_t last_boundary = next_boundary;
    // True when the pass ends at its only boundary and the live session is
    // captured there, without an in-pass checkpoint.
    bool live = false;
    if (capturing) {
      while (last_boundary < boundaries.size() &&
             boundaries[last_boundary] <= tokens_.size() + n)
        ++last_boundary;
      // A pass holds a bounded number of checkpoints; the next one starts
      // where the last of them ends.
      if (last_boundary - next_boundary > rocm::kMaxPassCheckpoints) {
        last_boundary = next_boundary + rocm::kMaxPassCheckpoints;
        n = boundaries[last_boundary - 1] - tokens_.size();
      }
      // Extended-context attention can fall back from WMMA to the per-token
      // kernel. Its checkpoint must end a pass: the fused in-pass path
      // requires WMMA for every query group. Preserve ordinary split-pass
      // arithmetic on either side of the boundary. Use the actual launch
      // capability rather than the model's independently configured native
      // context length.
      if (last_boundary > next_boundary &&
          boundaries[next_boundary] < tokens_.size() + n &&
          tokens_.size() + n >
              rocm::WmmaCausalAttentionContextLimit(
                  model_->config().num_heads, model_->config().num_kv_heads,
                  model_->config().head_dim, model_->config().compress_ratio)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
      }
      // Without device room for the checkpoint arena, end the pass at the
      // first boundary and capture the live session there instead:
      // split-pass rows are the same as in-pass rows.
      if (last_boundary > next_boundary &&
          !exec.ReservePrefillCheckpoint(*session_)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
        live = true;
      }
    }
    const auto chunk = tokens.subspan(off, n);
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(*session_, exec.YarnLevelFor(tokens_.size() + n),
                            error_msg)) {
      return false;
    }
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::vector<std::unique_ptr<rocm::PrefillCheckpoint>> captures;
    std::vector<rocm::PrefillCheckpoint*> views;
    for (auto i = next_boundary; !live && i < last_boundary; ++i) {
      const auto prefix =
          static_cast<std::uint32_t>(boundaries[i] - tokens_.size());
      auto capture = exec.MakePrefillCheckpoint(
          *session_, chunk.first(n), prefix, error_msg,
          static_cast<std::uint32_t>(i - next_boundary),
          views.empty() ? 0 : views.back()->tokens);
      if (!capture) {
        if (views.empty())
          return false;
        // No device room for another checkpoint in this pass: end it at
        // the previous one, which the next pass follows.
        if (error_msg)
          error_msg->clear();
        n = views.back()->tokens;
        last_boundary = i;
        break;
      }
      views.push_back(capture.get());
      captures.push_back(std::move(capture));
    }
    const auto chunk_rows = tokens.subspan(off, n);
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.pass_rows() ? std::size_t{exec.pass_rows()}
                                        : model_->PassChunk(),
        rest.size()));
    if (D2Enabled())
      exec.ClearDflashFeatures(prefill);
    logits_screened_ = 0;
    if (!exec.Forward(*session_, chunk_rows, 1, logits_.data(), mode, error_msg,
                      views, next)) {
      return false;
    }
    for (auto* view : views)
      D2CheckpointWindow(*view, tokens_.size());
    // The checkpoints' consumers read (and release) their storage beside
    // this stream: their windows must be written first.
    if (D2Enabled() && !views.empty() &&
        hipStreamSynchronize(exec.stream()) != hipSuccess) {
      AssignError(error_msg, "DFlash2 checkpoint window failed");
      return false;
    }
    D2Commit(prefill, tokens_.size(), static_cast<std::uint32_t>(n));
    const auto kept = !views.empty() && views.back()->tokens < n
                          ? n - views.back()->tokens
                          : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk_rows.begin(), chunk_rows.end());
    for (auto i = next_boundary; i < last_boundary; ++i) {
      const auto* capture = live ? nullptr : captures[i - next_boundary].get();
      const auto started = std::chrono::steady_clock::now();
      if (consume) {
        consume(i, capture);
      } else {
        auto& checkpoint = (*checkpoints)[i];
        checkpoint = SaveSnapshotImpl(
            capture ? *capture->state : *session_,
            std::span<const std::int32_t>(tokens_).first(boundaries[i]),
            capture ? std::span<const float>(capture->logits)
                    : std::span<const float>(logits_),
            capture ? capture->hidden_rows : KeptHiddenRows(), error_msg,
            SnapshotMode::kBorrowed);
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!checkpoint)
          return false;
      }
    }
    if (captures.size() > 1)
      exec.ReleasePassCheckpointStorage();
    next_boundary = last_boundary;
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, {}, nullptr, nullptr, next);
}

bool Session::ValidCheckpointBoundaries(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries, std::string* error_msg) const {
  // An invalid session (a changed adapter selection) replays from zero.
  const std::size_t frontier = valid_ ? tokens_.size() : 0;
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    if (boundaries[i] <= frontier || boundaries[i] > prompt.size() ||
        (i != 0 && boundaries[i] <= boundaries[i - 1])) {
      AssignError(error_msg,
                  "checkpoints must ascend beyond the frontier in the prompt");
      return false;
    }
  return !boundaries.empty();
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint) {
    AssignError(error_msg, "missing checkpoint destination");
    return false;
  }
  checkpoint->reset();
  std::vector<std::unique_ptr<SessionSnapshot>> checkpoints;
  const std::uint32_t boundaries[] = {boundary};
  if (!SyncThrough(prompt, boundaries, &checkpoints, error_msg, capture_ms))
    return false;
  *checkpoint = std::move(checkpoints.front());
  return true;
}

bool Session::SyncThrough(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoints ||
      !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "checkpoints must ascend beyond the frontier in the prompt");
    return false;
  }
  checkpoints->clear();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundaries, checkpoints, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::span<const std::uint32_t> boundaries,
                                    const PrefillCapture& capture,
                                    std::string* error_msg,
                                    std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "component checkpoints must ascend beyond the frontier in the "
                "prompt");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundaries, nullptr, nullptr, next,
                  capture);
}

bool Session::SyncImpl(
    std::span<const std::int32_t> prompt, std::string* error_msg,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    double* capture_ms, std::span<const std::int32_t> next,
    const PrefillCapture& capture) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  view_lookup_.BeginRequest();
  ResetThinkCloseCache();
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  ResetSampledDraftPolicy();
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundaries,
                       checkpoints, capture_ms, next, capture);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  model_->ReleaseWidePasses();
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

namespace {
/// How many of each logit row's largest unpenalized entries the request's
/// selection reads (rocm::Executor::Forward's screen_top), besides its
/// penalized tokens (ScreenExact), or 0 when it reads more: 1 for a greedy
/// argmax; top-k sampling reads its candidates (row.rs collect), never the
/// rest of the row. Forced tokens (a reasoning budget) read no logits.
std::uint32_t ScreenTop(const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  if (config.constraint || config.logprobs)
    return 0;
  if (config.temperature == 0.0F)
    return 1;
  if (config.top_k <= 0)
    return 0;
  const auto top =
      std::max<std::size_t>(static_cast<std::size_t>(config.top_k),
                            std::max<std::size_t>(config.min_keep, 1));
  return top <= rocm::Executor::kMaxScreenTop ? static_cast<std::uint32_t>(top)
                                              : 0;
}

/// The tokens a step's selections may penalize, ascending: the sampler's,
/// and the step's chain, which its later rows accept first.
std::vector<std::int32_t> ScreenExact(const sampling::SamplerState& sampler,
                                      std::span<const std::int32_t> chain) {
  std::vector<std::int32_t> tokens;
  if (!sampler.config().penalties_enabled())
    return tokens;
  tokens.reserve(sampler.penalties().size() + chain.size());
  for (const auto& penalty : sampler.penalties())
    tokens.push_back(static_cast<std::int32_t>(penalty.token));
  tokens.insert(tokens.end(), chain.begin(), chain.end());
  std::ranges::sort(tokens);
  tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
  return tokens;
}
}  // namespace

bool Session::ScreenedLogitsServe(const sampling::SamplerState& sampler) const {
  const auto top = ScreenTop(sampler);
  if (top == 0 || top > logits_screened_top_)
    return false;
  if (!sampler.config().penalties_enabled())
    return true;
  return std::ranges::all_of(sampler.penalties(), [&](const auto& penalty) {
    return std::ranges::binary_search(logits_screened_exact_,
                                      static_cast<std::int32_t>(penalty.token));
  });
}

bool Session::CompleteLogits(std::string* error_msg) const {
  if (logits_screened_ == 0)
    return true;
  if (!model_->executor_->FullHeadRow(*session_, logits_screened_,
                                      logits_screened_row_, logits_, error_msg))
    return false;
  logits_screened_ = 0;
  return true;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  /// The step's target pass was screened (rocm::Executor::ScreenedPass),
  /// for selections of at most screened_top entries.
  std::uint64_t screened_pass{0};
  std::uint32_t screened_top{0};
  std::vector<std::int32_t> screened_exact;  ///< and their penalized tokens
  /// This chain's rows of a batch's greedy predictions
  /// (Executor::BatchGreedyPredictions), or null.
  const rocm::ArgmaxCandidate* batch_predictions{nullptr};
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  /// The chain stops after a proposal below its gate (GateStops).
  bool gated{false};
  /// The greedy gate: kMtpAloneGateProbability for a request decoding alone.
  float gate{kMtpGateProbability};
  /// Greedy and decoding alone (the gate is kMtpAloneGateProbability).
  bool alone{false};
  float draft_confidence{1.0F};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool sampled_subset_cost{false};
  bool planned_greedy{false};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Trailing chain tokens drafted from deterministic grammar prefixes.
  std::uint32_t grammar_draft{0};
  /// Grammar draft row budget (identical in isolated and batched execution).
  std::size_t grammar_cap{0};
  /// An MTP session's backoff step that verifies grammar forced tokens: its
  /// kept tokens count as AR tokens toward the length controller's retry.
  bool backoff{false};
  /// Calibrated estimate that every DFlash2 draft survives, when grammar
  /// tokens follow them, and whether the last draft was the drafter's own
  /// choice rather than a grammar literal.
  float d2_chain{1.0F};
  bool d2_free_last{false};
  /// Committed index the copied tokens were taken from, or with lookup_view
  /// the index in view_tokens_.
  std::size_t lookup_start{0};
  bool lookup_view{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
  /// DFlash2 proposes this cycle's drafts (D2Append); their positions'
  /// top-candidate probabilities feed the acceptance calibration.
  bool d2{false};
  bool d2_proposed{false};
  std::uint32_t d2_drafts{0};
  std::array<float, Dflash2::kMaxDraft> d2_top{};
  /// The session's first row in a batched pass (DecodeBatchImpl).
  std::uint32_t batch_offset{0};
};

bool Session::GateStops(const PendingDecode& pending) {
  if (!pending.gated)
    return false;
  return pending.sampled
             ? pending.proposals.back().probability < kMtpSampledGateProbability
             : pending.draft_confidence < pending.gate;
}

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

std::size_t Session::SampledLookupSourceEnd() {
  const std::uint32_t request_start = lookup_.Save().request_start;
  if (request_start == speculative::PromptLookup<>::kNoState ||
      request_start > tokens_.size()) {
    return tokens_.size();
  }
  const std::int32_t think_end = model_->ThinkEndToken();
  if (think_end < 0) {
    return request_start;
  }
  if (think_scan_request_start_ != request_start ||
      think_scan_pos_ > tokens_.size()) {
    think_scan_request_start_ = request_start;
    think_scan_pos_ = request_start;
    think_close_pos_ = std::numeric_limits<std::size_t>::max();
  }
  if (think_close_pos_ == std::numeric_limits<std::size_t>::max()) {
    for (; think_scan_pos_ < tokens_.size(); ++think_scan_pos_) {
      if (tokens_[think_scan_pos_] == think_end) {
        think_close_pos_ = think_scan_pos_;
        break;
      }
    }
  }
  if (think_close_pos_ != std::numeric_limits<std::size_t>::max() &&
      think_close_pos_ > request_start) {
    return think_close_pos_;
  }
  return request_start;
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume,
                           bool long_match) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  auto match = lookup_.Find(tokens_, pending.chain,
                            pending.sampled || long_match
                                ? speculative::PromptLookup<>::kSampledMinMatch
                                : speculative::PromptLookup<>::kMinMatch,
                            require_resume);
  // A greedy copy of numbered prompt lines finds them without their numbers;
  // the longer match wins. Before any neural draft (chain = anchor), a view
  // copy only resumes one: a diff copying numbered lines marks each line,
  // and a fresh view match there displaced better MTP drafts.
  bool view = false;
  if (!pending.sampled && !view_tokens_.empty()) {
    const auto viewed = view_lookup_.FindIn(
        std::span<const std::int32_t>(view_tokens_), tokens_, pending.chain,
        long_match ? speculative::PromptLookup<>::kSampledMinMatch
                   : speculative::PromptLookup<>::kMinMatch,
        [](std::size_t) { return true; },
        require_resume || pending.chain.size() == 1);
    if (viewed.length > match.length) {
      match = viewed;
      view = true;
    }
  }
  if (match.length == 0) {
    return false;
  }
  if (view)
    return AppendViewLookup(pending, match.start, stop_at_eos, minimum);
  // A source that ends where the context does repeats it with period
  // context - match.start: past the committed history, the copy continues
  // from the chain and its own proposals. Within a repeated token or short
  // cycle (padding, separators) the newest, longest match is one period
  // back; capped at the history, it copied one period a cycle and never
  // reached the copy-first or wide-copy widths. A sampled request indexes
  // only its prompt, and its copies stay within that source.
  const std::size_t history = tokens_.size();
  const std::size_t indexed = lookup_.IndexedTokens();
  const std::size_t room = cap - pending.chain.size();
  const std::size_t available = pending.sampled || indexed < history
                                    ? std::min(room, indexed - match.start)
                                    : room;
  if (available < minimum)
    return false;
  // Greedy copies of this answer's previous line take the prompt list's next
  // entry where that line had its own (PromptLookup::Splice).
  std::vector<std::int32_t> spliced;
  const bool splice =
      !pending.sampled &&
      lookup_.Splice(
          std::span<const std::int32_t>(tokens_), match.start, room,
          [&](std::int32_t t) { return model_->IsLineBreakToken(t); },
          [&](std::int32_t t) { return model_->IsBlankToken(t); }, spliced) &&
      spliced.size() >= minimum;
  const std::size_t copy = splice ? spliced.size() : available;
  std::size_t count = 0;
  for (; count < copy; ++count) {
    const std::size_t at = match.start + count;
    const std::int32_t token =
        splice ? spliced[count]
               : (at < history ? tokens_[at] : pending.chain[at - history]);
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.lookup_view = false;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::AppendViewLookup(PendingDecode& pending, std::size_t start,
                               bool stop_at_eos, std::size_t minimum) {
  // A copy ends with its block (at the separator) or the copy budget.
  const std::size_t room = pending.lookup_cap - pending.chain.size();
  std::size_t available = 0;
  while (available < room && start + available < view_tokens_.size() &&
         view_tokens_[start + available] >= 0)
    ++available;
  if (available < minimum || available == 0)
    return false;
  std::size_t count = 0;
  while (count < available) {
    const std::int32_t token = view_tokens_[start + count++];
    pending.chain.push_back(token);
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = start;
  pending.lookup_view = true;
  pending.width = pending.chain.size();
  return true;
}

std::size_t Session::D2GrammarRows(PendingDecode& pending,
                                   const sampling::SamplerState& sampler,
                                   std::size_t available) {
  // Grammar tokens survive only with every DFlash2 draft before them, and
  // each adds a verification row: verify them as the width policy would a
  // draft of that survival, learned from the cycles that verified grammar
  // tokens. A last draft of the drafter's own choice (ending a string or
  // picking a value) succeeds by request: code strings rarely end where
  // guessed, enum values usually do. Its estimate follows recent outcomes.
  {
    auto walk = sampler;
    for (std::uint32_t j = 0; j < pending.d2_drafts; ++j)
      walk.Accept(static_cast<sampling::TokenId>(pending.chain[j]));
    const auto forced = walk.DraftGrammarTokens(1);
    pending.d2_free_last =
        forced.empty() || static_cast<std::int32_t>(forced.front()) !=
                              pending.chain[pending.d2_drafts];
  }
  const auto& cal = pending.sampled ? d2_cal_sampled_ : D2Calibration();
  double estimate = 1, expect = 1;
  for (std::uint32_t j = 0; j < pending.d2_drafts; ++j) {
    estimate *= cal.Estimate(pending.d2_top[j]);
    expect += estimate;
  }
  pending.d2_chain = static_cast<float>(estimate);
  double survive =
      (pending.sampled ? d2_chain_cal_sampled_ : D2ChainCalibration())
          .Estimate(pending.d2_chain);
  if (pending.d2_free_last)
    survive *= (pending.sampled ? d2_free_sampled_ : d2_free_).Ratio();
  const int rows = static_cast<int>(pending.chain.size());
  const auto context = static_cast<std::uint32_t>(pending.base);
  const double verify = d2_costs_.Verify(rows, context);
  std::size_t best = 0;
  if (d2_costs_.long_run_rate()) {
    const double rate = (pending.sampled ? d2_rate_sampled_ : D2Rate()).rate();
    double best_gain = 0;
    for (std::size_t k = 1; k <= available; ++k) {
      const double gain =
          static_cast<double>(k) * survive -
          rate *
              (d2_costs_.Verify(rows + static_cast<int>(k), context) - verify);
      if (gain > best_gain) {
        best_gain = gain;
        best = k;
      }
    }
  } else {
    const double draft = d2_costs_.Draft(1);
    double best_rate = expect / (draft + verify);
    for (std::size_t k = 1; k <= available; ++k) {
      const double rate =
          (expect + static_cast<double>(k) * survive) /
          (draft + d2_costs_.Verify(rows + static_cast<int>(k), context));
      if (rate > best_rate) {
        best_rate = rate;
        best = k;
      }
    }
  }
  return best;
}

void Session::AppendForcedSpan(PendingDecode& pending,
                               const sampling::SamplerState& sampler,
                               bool stop_at_eos, std::size_t cap) {
  // A step without drafts (an autoregressive session, or MTP backing off)
  // still verifies the grammar's forced tokens after the anchor in the same
  // pass. Greedy verification takes the target's own choice at every row,
  // so the kept tokens are those one-token steps would select; a sampled
  // request keeps its one-token steps and their draws.
  // PrepareDecode set the level for one row past a one-row pass (cap 1):
  // the forced rows stop where one-token decode would take another level.
  if (!MtpEnabled() && !D2Enabled())
    cap = model_->executor_->YarnLevelRows(pending.base + 2, cap);
  if (cap < 2 || !sampler.HasConstraint() ||
      sampler.config().uses_random_sampling()) {
    return;
  }
  pending.grammar_cap = cap;
  if (!AppendGrammarDraft(pending, sampler, stop_at_eos, 1))
    return;
  // Rows are checked on the host with the sampler's own selection.
  pending.gpu_greedy = false;
  pending.gpu_verification = false;
  pending.backoff = MtpEnabled();
  const auto rows = pending.chain.size() * model_->VocabSize();
  if (verify_logits_.size() < rows)
    verify_logits_.resize(rows);
}

bool Session::AppendGrammarDraft(PendingDecode& pending,
                                 const sampling::SamplerState& sampler,
                                 bool stop_at_eos, std::size_t minimum) {
  if (!sampler.HasConstraint() || pending.chain.empty() ||
      pending.chain.size() >= pending.grammar_cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back()))
    return false;
  const std::size_t room = pending.grammar_cap - pending.chain.size();
  if (room < minimum)
    return false;
  auto tentative = sampler;
  for (const auto token : pending.chain) {
    if (token < 0 ||
        !tentative.AllowsToken(static_cast<sampling::TokenId>(token))) {
      return false;
    }
    tentative.Accept(static_cast<sampling::TokenId>(token));
  }
  auto drafted = tentative.DraftGrammarTokens(room);
  if (pending.d2 && pending.d2_drafts != 0 && !drafted.empty())
    drafted.resize(D2GrammarRows(pending, sampler, drafted.size()));
  if (drafted.size() < minimum)
    return false;
  std::uint32_t count = 0;
  for (const auto token : drafted) {
    if (token >= model_->VocabSize())
      break;
    pending.chain.push_back(static_cast<std::int32_t>(token));
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.ids[0] = token;
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = token;
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(token);
    }
    ++count;
    if (stop_at_eos && model_->IsStopToken(static_cast<std::int32_t>(token)))
      break;
  }
  if (count == 0)
    return false;
  pending.grammar_draft += count;
  pending.width = pending.chain.size();
  pending.speculative = pending.chain.size() > 1;
  return true;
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

void Session::D2CheckpointWindow(rocm::PrefillCheckpoint& checkpoint,
                                 std::size_t pos0) {
  if (!D2Enabled() || checkpoint.dflash_window == nullptr)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(true);
  const std::size_t t = checkpoint.tokens;  // pass rows before the boundary
  const std::size_t boundary = pos0 + t;
  const std::size_t lo =
      boundary > Dflash2::kWindow ? boundary - Dflash2::kWindow : 0;
  // the pass's captured rows ending at the boundary
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (t >= 1 && t - 1 >= f.ranges[i].first &&
        t - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  std::size_t pass_lo = boundary;  // first position from the pass's rows
  if (range != nullptr)
    pass_lo = std::max(lo, pos0 + range->first);
  // older rows from the ring (the context before this pass)
  std::size_t ring_lo = pass_lo;
  if (pass_lo == pos0 && d2_.valid == pos0)
    ring_lo = std::max(
        {lo, d2_.first, pos0 > Dflash2::kWindow ? pos0 - Dflash2::kWindow : 0});
  auto* out = static_cast<_Float16*>(checkpoint.dflash_window);
  const std::size_t row_bytes = model_->dflash_->WindowRowBytes();
  std::size_t at = 0;
  for (std::size_t p = ring_lo; p < pass_lo;) {
    const std::size_t r = p % Dflash2::kRingRows;
    const std::size_t n = std::min(pass_lo - p, Dflash2::kRingRows - r);
    (void)hipMemcpyAsync(
        reinterpret_cast<std::byte*>(out) + at * row_bytes,
        reinterpret_cast<const std::byte*>(d2_.ctx) + r * row_bytes,
        n * row_bytes, hipMemcpyDeviceToDevice, exec.stream());
    at += n;
    p += n;
  }
  if (range != nullptr && pass_lo < boundary) {
    const std::size_t row = range->row + (pass_lo - pos0 - range->first);
    model_->dflash_->Encode(
        exec.stream(), f.data + row * model_->dflash_->FeatureValues(),
        static_cast<int>(boundary - pass_lo),
        reinterpret_cast<_Float16*>(reinterpret_cast<std::byte*>(out) +
                                    at * row_bytes));
    at += boundary - pass_lo;
  }
  checkpoint.dflash_rows = static_cast<std::uint32_t>(at);
}

bool Session::D2DraftSubset(std::int32_t anchor) {
  if (!model_->dflash_->HasSubset())
    return false;
  const hipStream_t s = model_->executor_->stream();
  if (draft_vocab_stale_ || draft_vocab_.scanned() == 0 ||
      draft_vocab_.scanned() > tokens_.size()) {
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
    Dflash2::SetTable(s, d2_, 0, model_->d2_specials_);
  }
  const auto common = [&](std::int32_t token) {
    return model_->InDraftSubset(token);
  };
  draft_added_.clear();
  draft_vocab_.CatchUp(tokens_, common, &draft_added_);
  Dflash2::SetTable(s, d2_, d2_.table_count, draft_added_);
  return draft_vocab_.Fits(anchor, common);
}

Dflash2::Request Session::D2Request(const PendingDecode& pending,
                                    const sampling::SamplerState& sampler,
                                    std::int32_t anchor) {
  Dflash2::Request rq;
  rq.st = &d2_;
  rq.anchor = anchor;
  rq.subset = D2DraftSubset(anchor);
  rq.constrained = sampler.HasConstraint() || sampler.ForcedToken();
  rq.pos = pending.base;
  rq.n = static_cast<int>(pending.width) - 1;
  rq.sampled = pending.sampled;
  if (pending.sampled) {
    const auto& cfg = sampler.config();
    rq.temperature = cfg.temperature;
    rq.top_p = cfg.top_p > 0 && cfg.top_p < 1 ? cfg.top_p : 1.0F;
    rq.min_p = cfg.min_p > 0 ? cfg.min_p : 0.0F;
    // the proposal stream's own uniforms (PrepareDecode's draft_rng)
    std::uint64_t rng = pending.draft_rng;
    for (auto& u : rq.u)
      u = static_cast<float>(sampling::Uniform(&rng));
    for (auto& u : rq.redraw)
      u = static_cast<float>(sampling::Uniform(&rng));
  }
  return rq;
}

void Session::D2Append(PendingDecode& pending, const Dflash2::Request& rq,
                       int width, bool stop_at_eos) {
  pending.d2_proposed = true;
  pending.d2_drafts = 0;
  for (int j = 0; j < width && j < rq.n; ++j) {
    const std::int32_t token = rq.tokens[j];
    pending.chain.push_back(token);
    pending.d2_top[pending.d2_drafts++] = rq.top[j];
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.size = Dflash2::kTopK;
      for (int c = 0; c < Dflash2::kTopK; ++c) {
        proposal.ids[c] = static_cast<sampling::TokenId>(rq.ids[j][c]);
        proposal.probabilities[c] =
            static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
      }
      proposal.token = static_cast<sampling::TokenId>(token);
      proposal.probability = rq.confidence[j];
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(proposal.token);
    }
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.width = pending.chain.size();
  // copies may continue a fully drafted chain
  if (pending.chain.size() < pending.lookup_cap &&
      !(stop_at_eos && model_->IsStopToken(pending.chain.back())))
    (void)AppendLookup(pending, stop_at_eos);
  // without drafts the anchor decodes as an ordinary step
  pending.speculative = pending.chain.size() > 1;
}

void Session::D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending) {
  std::array<Dflash2::Request, Dflash2::kMaxSessions> rq{};
  std::array<std::size_t, Dflash2::kMaxSessions> who{};
  int n = 0;
  int fixed_rows = 0, fixed_sessions = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    auto& session = *requests[i].session;
    if (p.chain.empty())
      continue;
    if (!p.d2 || p.chain.size() != 1 || p.width < 2 ||
        session.session_->Cancelled()) {
      if (p.d2) {  // nothing to propose: the chain stays as it is
        p.width = p.chain.size();
        p.speculative = p.chain.size() > 1;
      }
      fixed_rows += static_cast<int>(p.chain.size());
      ++fixed_sessions;
      continue;
    }
    who[n] = i;
    rq[n++] = session.D2Request(p, *requests[i].sampler, p.chain.front());
  }
  if (n == 0)
    return;
  // Every session proposes its whole block: the joint widths use them
  // (capping eight sessions at four drafts each cost 0.8%, at two 3.5%).
  // The sessions share one drafter pass. A sampled session's drafts decide
  // its text, and a seeded request replays in any batch: Propose then rounds
  // every row as when its session drafts alone, and the draft-vocabulary and
  // whole-head requests take a pass each, so that its candidates do not
  // depend on its neighbours.
  std::array<int, Dflash2::kMaxSessions> order{};
  std::iota(order.begin(), order.begin() + n, 0);
  const bool any_sampled = std::any_of(rq.begin(), rq.begin() + n,
                                       [](const auto& r) { return r.sampled; });
  const int first = static_cast<int>(
      std::stable_partition(
          order.begin(), order.begin() + n,
          [&](int g) { return !any_sampled || rq[g].subset; }) -
      order.begin());
  {
    const auto unsorted = rq;
    const auto unsorted_who = who;
    for (int g = 0; g < n; ++g) {
      rq[g] = unsorted[order[g]];
      who[g] = unsorted_who[order[g]];
    }
  }
  auto& model = *requests.front().session->model_;
  if (first != 0)
    model.dflash_->Propose(model.executor_->stream(),
                           std::span(rq).first(first));
  if (first != n)
    model.dflash_->Propose(model.executor_->stream(),
                           std::span(rq).subspan(first, n - first));
  for (int g = 0; g < n; ++g)
    ConstrainDflash2Drafts(rq[g], *requests[who[g]].sampler);
  // A sampled session's width depends on its own drafts alone, as when it
  // decodes alone: a seeded request then replays the same text in any batch.
  // Its rows are fixed rows of the greedy sessions' joint widths.
  std::array<int, Dflash2::kMaxSessions> widths{}, greedy{};
  int joint = 0;
  for (int g = 0; g < n; ++g) {
    const auto& p = pending[who[g]];
    if (!p.sampled) {
      greedy[joint++] = g;
      continue;
    }
    // The rule it takes alone, with its own calibration and rate.
    const auto& own = *requests[who[g]].session;
    widths[g] = ChooseDflash2SessionWidth(rq[g].top.data(), rq[g].n,
                                          own.d2_cal_sampled_, own.d2_costs_,
                                          own.d2_rate_sampled_, p.base, false);
    fixed_rows += 1 + widths[g];
    ++fixed_sessions;
  }
  if (joint != 0) {
    // Greedy sessions with the same adapter, history and drafts (identical
    // requests arriving together) are planned as one, at the calibration of
    // the first: copies on slots with different histories would otherwise
    // take different widths and stop sharing their work (#2170).
    std::array<const float*, Dflash2::kMaxSessions> conf{};
    std::array<int, Dflash2::kMaxSessions> count{}, joint_widths{}, copies{},
        leader{}, slot{};
    std::array<const Dflash2Calibration*, Dflash2::kMaxSessions> cal{};
    const auto session_of = [&](int j) -> const Session& {
      return *requests[who[greedy[j]]].session;
    };
    const int planned = GroupDflash2Copies(
        joint,
        [&](int a, int b) {
          const auto &x = session_of(a), &y = session_of(b);
          return SameDflash2Drafts(rq[greedy[a]], rq[greedy[b]]) &&
                 std::ranges::equal(x.LoraIdentity(), y.LoraIdentity()) &&
                 std::ranges::equal(x.tokens_, y.tokens_);
        },
        leader.data(), slot.data(), copies.data());
    std::uint32_t context = 0;
    for (int j = 0; j < joint; ++j)
      context = std::max<std::uint32_t>(context, pending[who[greedy[j]]].base);
    for (int k = 0; k < planned; ++k) {
      const int g = greedy[leader[k]];
      conf[k] = rq[g].top.data();
      count[k] = rq[g].n;
      cal[k] = &requests[who[g]].session->D2Calibration();
    }
    const Dflash2Costs& costs = requests[who[greedy[0]]].session->d2_costs_;
    ChooseDflash2BatchWidths(planned, conf.data(), count.data(), cal.data(),
                             costs, context, costs.Draft(n), true,
                             joint_widths.data(), fixed_rows, fixed_sessions,
                             copies.data());
    for (int j = 0; j < joint; ++j)
      widths[greedy[j]] = joint_widths[slot[j]];
  }
  for (int g = 0; g < n; ++g) {
    auto& session = *requests[who[g]].session;
    auto& p = pending[who[g]];
    session.D2Append(p, rq[g], widths[g], requests[who[g]].stop_at_eos);
    if (p.lookup == 0 && requests[who[g]].sampler->HasConstraint())
      (void)session.AppendGrammarDraft(p, *requests[who[g]].sampler,
                                       requests[who[g]].stop_at_eos, 1);
  }
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  if (exec.DynamicYarn() &&
      !exec.SetYarnFactor(
          *session_, exec.YarnLevelFor(tokens_.size() + cap + 1), error_msg)) {
    return false;
  }
  // Head eligibility is speculative::DraftSubsetAllowed. Sampled cohorts are
  // never jointly planned (DecodeBatchImpl), so a sampled request decides the
  // same way alone and in any batch. A greedy request decoding alone has no
  // peers to delay, so it drafts as on one session. Every request keeps the
  // established length controller and AR backoff.
  const bool allow_subset = speculative::DraftSubsetAllowed(
      sampler.config().uses_random_sampling(), model_->DecodeConcurrency(),
      occupancy, batch_drafts.has_value());
  pending->policy_concurrency = MtpPolicyConcurrency(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy);
  pending->planned_greedy =
      batch_drafts.has_value() && !sampler.config().uses_random_sampling();
  // Every chain ends after its first proposal below the gate (greedy: the
  // head's confidence, read back with each draft token in every path;
  // sampled: host-side q). An unplanned cycle drafts to its budget; a jointly
  // planned greedy batch keeps the planned width as its cap. The controller
  // still backs off to AR.
  std::uint32_t drafts = 0;
  const bool d2 = D2Enabled() && cap > 1;
  if (d2)  // propose the full block; the policy picks the width after
    drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                     model_->options_.max_draft_tokens);
  if (MtpEnabled() && cap > 1 && request.drafts && !batch_drafts) {
    drafts = std::min<std::uint32_t>(*request.drafts, cap - 1);
  } else if (MtpEnabled() && cap > 1) {
    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                          : draft_length_.Choose(
                                static_cast<std::uint32_t>(cap - 1),
                                static_cast<std::uint32_t>(tokens_.size()),
                                pending->policy_concurrency);
    if (!batch_drafts && drafts != 0)
      drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                       model_->options_.max_draft_tokens);
  }
  const std::size_t width = (MtpEnabled() || d2) && cap > 1 ? 1 + drafts : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  // A screened frontier serves only a selection as narrow as its own.
  if (logits_screened_ != 0 && !ScreenedLogitsServe(sampler) &&
      !CompleteLogits(error_msg))
    return false;
  const auto anchor = static_cast<std::int32_t>(sampler.Sample(logits_));
  auto anchor_logprobs =
      sampling::CollectLogprobs(logits_, anchor, sampler.config().logprobs);
  if (is_stop(anchor)) {
    result->terminal_logprobs = std::move(anchor_logprobs);
    result->stop = true;
    return true;
  }
  if (anchor_logprobs)
    result->logprobs.push_back(std::move(*anchor_logprobs));
  if ((!MtpEnabled() && !d2) || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    // A jointly planned batch (batch_drafts) keeps one-row steps where it
    // chose no drafts. A request without a plan, alone or beside a sampled
    // peer, may still verify forced tokens, within max_speculative with MTP.
    if (!batch_drafts)
      AppendForcedSpan(
          *pending, sampler, stop_at_eos,
          std::min<std::size_t>({max_tokens, room, exec.max_verify()}));
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->gated = true;
  pending->alone = !sampled && !batch_drafts && occupancy <= 1;
  pending->gate =
      pending->alone ? kMtpAloneGateProbability : kMtpGateProbability;
  pending->base = base;
  pending->grammar_cap = cap;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // A request's first speculative step copies nothing (see
  // speculative::PromptLookup<>).
  pending->lookup_cap = lookup_.Step(base) ? cap : 0;
  (void)view_lookup_.Step(base);
  if (pending->lookup_cap != 0) {
    if (sampled) {
      // Sampled requests normally index only their starting prompt. Once the
      // current request closes its `<think>...</think>` block, that reasoning
      // span is also immutable and frequently contains verbatim code/JSON/text
      // emitted in the final answer; index strictly before `</think>` while
      // keeping the live answer excluded.
      const std::size_t source_end = SampledLookupSourceEnd();
      const std::uint32_t request_start = lookup_.Save().request_start;
      if (request_start != speculative::PromptLookup<>::kNoState &&
          source_end > request_start) {
        lookup_.Extend(std::span<const std::int32_t>(tokens_).first(source_end),
                       false);
      } else {
        lookup_.Extend(tokens_, true);
      }
    } else {
      lookup_.Extend(tokens_, false);
      ExtendLineView();
    }
  }
  // A session decoding alone may verify a copy wider than the MTP
  // chain (Executor::ForwardWide): the shared projections read their
  // weights once for every row. The width grows only while whole copies
  // are accepted, so a copy that diverges costs at most the last width.
  // Sampled requests qualify when nothing replays them (no seed) and their
  // rows verify compactly on the device.
  pending->wide = !defer_head && pending->lookup_cap != 0 &&
                  (gpu_greedy || (sampled && sampler.config().seed < 0 &&
                                  rocm::Executor::CanCompactWideVerification(
                                      sampler, exec.max_copy_rows())));
  const std::size_t wide_rows =
      pending->wide
          ? std::min<std::size_t>(
                {max_tokens, room, exec.max_copy_rows(),
                 std::max<std::size_t>(copy_rows_, exec.max_speculative())})
          : 0;
  if (wide_rows > pending->lookup_cap)
    pending->lookup_cap = wide_rows;
  // A sampled copy can skip the neural head only after an accepted copy
  // established its source and a full sampled match still holds. New or
  // short matches retain the neural proposal: replacing it based only on
  // shared syntax previously regressed an identical Pi code write by 9%.
  // DFlash2's drafts are cheap and good: once the request's copies mostly
  // fail (copy_trust_), a new 12..23-token match no longer displaces them
  // (thinking-heavy copy prompts +5.5%; resumed copies keep their rule).
  if (AppendLookup(*pending, stop_at_eos, 3, sampled,
                   d2 && copy_trust_ < 0.5F)) {
    return defer_head || d2 || DraftCatchUp(anchor, false, error_msg);
  }
  pending->lookup_cap = std::min(pending->lookup_cap, cap);
  if (d2) {
    pending->d2 = true;
    pending->gated = false;
    model_->dflash_->Rebuild(exec.stream(), d2_);
    // A restored or reused context without drafter rows restarts it here.
    if (!Dflash2::Ready(d2_, base))
      d2_.first = d2_.valid = base;
    if (defer_head)
      return true;
    Dflash2::Request rq = D2Request(*pending, sampler, anchor);
    // The verification that follows starts with the first layer.
    model_->dflash_->Propose(exec.stream(), std::span(&rq, 1),
                             [&exec] { exec.PrefetchStep(); });
    ConstrainDflash2Drafts(rq, sampler);
    const auto& cal = sampled ? d2_cal_sampled_ : D2Calibration();
    const auto& rate = sampled ? d2_rate_sampled_ : D2Rate();
    const int w = ChooseDflash2SessionWidth(rq.top.data(), rq.n, cal, d2_costs_,
                                            rate, base, !sampled);
    D2Append(*pending, rq, w, stop_at_eos);
    if (pending->lookup == 0 && sampler.HasConstraint())
      (void)AppendGrammarDraft(*pending, sampler, stop_at_eos, 1);
    return true;
  }
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset =
      allow_subset && model_->draft_subset_ &&
      draft_vocab_.Fits(
          anchor,
          [&](std::int32_t token) { return model_->InDraftSubset(token); },
          model_->draft_extension());
  // Wider verification slowed short resumed replies in matched controls.
  // Keep the established costs within two blocks of the remaining budget.
  // Full target rows (for example, active tool constraints) also keep their
  // original costs; the smaller-head curve does not price their transfers.
  // The confidence gate already sets the chain length, so the curve only
  // prices the controller's AR backoff (FinishDecode).
  pending->sampled_subset_cost =
      sampled && gpu_verification && pending->draft_subset &&
      std::min(max_tokens, room) > 2 * exec.max_speculative();
  if (!defer_head && !DraftCatchUp(anchor, true, error_msg,
                                   sampled ? &pending->candidates : nullptr,
                                   pending->draft_subset)) {
    return false;
  }
  pending->draft = draft_token_;
  pending->draft_confidence = draft_confidence_;
  if (!defer_head) {
    while (pending->chain.size() < pending->width) {
      if (!sampled && sampler.HasConstraint()) {
        auto tentative = sampler;
        bool valid = true;
        for (const auto token : pending->chain) {
          if (token < 0 ||
              !tentative.AllowsToken(static_cast<sampling::TokenId>(token))) {
            valid = false;
            break;
          }
          tentative.Accept(static_cast<sampling::TokenId>(token));
        }
        if (valid && (pending->draft < 0 ||
                      !tentative.AllowsToken(
                          static_cast<sampling::TokenId>(pending->draft)))) {
          if (AppendGrammarDraft(*pending, sampler, stop_at_eos, 1))
            break;
          pending->width = pending->chain.size();
          pending->speculative = pending->chain.size() > 1;
          break;
        }
      }
      AppendDraft(*pending);
      if (stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      if (GateStops(*pending)) {
        if (pending->alone && pending->chain.size() > 2 &&
            pending->draft_confidence <
                model_->traits().MtpAloneDropProbability())
          pending->chain.pop_back();
        if (sampler.HasConstraint())
          (void)AppendGrammarDraft(*pending, sampler, stop_at_eos, 1);
        pending->width = pending->chain.size();
        break;
      }
      if (pending->chain.size() < pending->width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .confidence = &pending->draft_confidence,
               .candidates = sampled ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset},
              error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    // The pass downloaded its row into logits_.
    logits_screened_ = pending.screened_pass;
    logits_screened_row_ = 0;
    logits_screened_top_ = pending.screened_top;
    logits_screened_exact_ = pending.screened_exact;
    draft_length_.ObserveArToken();
    // Account for completed DFlash2 cycles with no verified drafts.
    if (pending.d2_proposed) {
      (sampled ? d2_rate_sampled_ : D2Rate()).Observe(1, 0, base);
    }
    D2Commit(false, base, 1, pending.batch_offset);
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  std::array<rocm::ArgmaxCandidate, rocm::Executor::kWideRows - 1> greedy{};
  if (gpu_greedy && pending.batch_predictions != nullptr) {
    std::copy_n(pending.batch_predictions, k - 1, greedy.begin());
  } else if (gpu_greedy && !exec.GreedyMtpPredictions(
                               std::span(greedy).first(k - 1), sampler,
                               std::span(chain).subspan(1), error_msg)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  std::optional<std::int32_t> stop_token;
  bool cpu_rows = false;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                          vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    cpu_rows = true;
    return true;
  };
  std::array<std::span<const sampling::LogitCandidate>,
             rocm::Executor::kWideRows - 1>
      candidates{};
  if (gpu_verification && !gpu_greedy) {
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (!rocm::Executor::CanCompactMtpVerification(sampler) ||
        (k > exec.max_speculative() &&
         !rocm::Executor::CanCompactWideVerification(sampler, k))) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(std::span(candidates).first(k - 1),
                                          sampler, std::span(chain).subspan(1),
                                          error_msg)) {
      return false;
    }
  }
  if (sampled) {
    // Target rows are evaluated with the draft prefix accepted on a copy.
    auto walk = sampler;
    const auto target =
        [&](std::size_t i) -> std::optional<sampling::SamplingDistribution> {
      if (i > 0)
        walk.Accept(static_cast<sampling::TokenId>(chain[i]));
      if (gpu_verification && !cpu_rows) {
        auto compact =
            walk.TryDistributionFromCandidates(candidates[i], kMtpCandidates);
        if (compact)
          return compact;
        verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                              vocab);
        auto row = std::span(verify_logits_).subspan(i * vocab, vocab);
        if (!exec.ReadVerificationRows(static_cast<std::uint32_t>(i), row,
                                       error_msg))
          return std::nullopt;
        return walk.Distribution(std::span<const float>(row));
      }
      return walk.Distribution(
          std::span<const float>(verify_logits_).subspan(i * vocab, vocab));
    };
    const auto verified = VerifyMtpBlock(
        vocab, std::span(proposals).first(k - 1), sampler, target);
    if (!verified)
      return false;
    for (std::size_t j = 1; j <= verified->accepted; ++j) {
      if (is_stop(chain[j])) {
        stop_token = chain[j];
        result->stop = true;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(chain[j]));
      ++keep;
    }
    if (!result->stop && verified->residual) {
      const auto token = static_cast<std::int32_t>(*verified->residual);
      if (is_stop(token)) {
        stop_token = token;
        result->stop = true;
      } else {
        correction = token;
      }
    }
  }
  while (!sampled && keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        if (!download_remaining(keep - 1))
          return false;
        continue;
      }
      if (is_stop(prediction.index)) {
        stop_token = prediction.index;
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      if (result->stop && sampler.config().logprobs) {
        auto copy = sampler;
        stop_token = static_cast<std::int32_t>(
            copy.Sample(std::span<const float>(verify_logits_)
                            .subspan((keep - 1) * vocab, vocab)));
      }
      break;
    }
    ++keep;
  }
  if (sampler.config().logprobs) {
    const auto rows = keep - 1 + (stop_token ? 1 : 0);
    std::vector<float> raw(rows * vocab);
    if (rows && !exec.ReadVerificationRows(0, raw, error_msg))
      return false;
    for (std::uint32_t i = 1; i < keep; ++i)
      result->logprobs.push_back(*sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((i - 1) * vocab, vocab), chain[i],
          sampler.config().logprobs));
    if (stop_token)
      result->terminal_logprobs = sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((keep - 1) * vocab, vocab),
          *stop_token, sampler.config().logprobs);
  }
  D2Commit(false, base, keep, pending.batch_offset);
  if (!exec.Rollback(
          *session_, keep, error_msg,
          gpu_verification && !cpu_rows ? logits_.data() : nullptr)) {
    return false;
  }
  if (pending.d2) {
    // Calibrate on the observed drafts: those kept and the first rejected.
    auto& cal = sampled ? d2_cal_sampled_ : D2Calibration();
    const std::uint32_t seen =
        std::min(pending.d2_drafts, keep - 1 + (result->stop ? 0 : 1));
    for (std::uint32_t j = 0; j < seen; ++j)
      cal.Observe(pending.d2_top[j], j + 1 < keep);
    if (pending.grammar_draft != 0 && pending.d2_drafts != 0) {
      const bool survived = keep > pending.d2_drafts;
      if (pending.d2_free_last)
        (sampled ? d2_free_sampled_ : d2_free_)
            .Observe(pending.d2_chain, survived);
      else
        (sampled ? d2_chain_cal_sampled_ : D2ChainCalibration())
            .Observe(pending.d2_chain, survived);
    }
    (sampled ? d2_rate_sampled_ : D2Rate())
        .Observe(std::min(keep, 1 + pending.d2_drafts), pending.d2_drafts,
                 base);
  }
  if (!gpu_verification || cpu_rows) {
    std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                logits_.begin());
  }
  if (cpu_rows) {
    // ReadVerificationRows returns full rows.
    logits_screened_ = 0;
  } else {
    // The pass's rows, downloaded by the pass itself or by Rollback.
    logits_screened_ = pending.screened_pass;
    logits_screened_row_ = keep - 1;
    logits_screened_top_ = pending.screened_top;
    logits_screened_exact_ = pending.screened_exact;
  }
  // A drafterless session's base follows its last row, as one-token steps
  // leave it.
  hidden_base_ = MtpEnabled() || D2Enabled() ? base : base + keep - 1;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.small_head_cycles += pending.draft_subset;
  // Copied proposals trail the MTP drafts. After a fully accepted MTP part,
  // the length controller also counts the accepted copied tokens as accepted
  // drafts: a copy that ended drafting early would otherwise make a perfect
  // chain look short, and the controller would probe shallower afterwards. A
  // rejected copy says nothing about the MTP head, so it is not a failure.
  const std::uint32_t mtp_drafts =
      k - 1 - pending.lookup - pending.grammar_draft;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += pending.lookup != 0 ? keep - 1 - mtp_accepted : 0;
  if (pending.lookup != 0) {
    (pending.lookup_view ? view_lookup_ : lookup_)
        .Observe(pending.lookup_start, pending.lookup, keep - 1 - mtp_accepted);
    if (mtp_accepted == mtp_drafts)  // the copy was reached
      copy_trust_ = 0.7F * copy_trust_ +
                    0.3F * static_cast<float>(keep - 1 - mtp_accepted) /
                        static_cast<float>(pending.lookup);
    // Only a copy-only cycle that may verify wide sets the width
    // (PrepareDecode): two whole copies in a row at the current width
    // double it, and any rejected copy returns it to the ordinary width.
    if (mtp_drafts == 0 && pending.wide) {
      const auto width = std::max(copy_rows_, exec.max_speculative());
      if (keep < k) {
        copy_rows_ = exec.max_speculative();
        copy_streak_ = 0;
      } else if (k >= width && ++copy_streak_ >= 2) {
        copy_rows_ = std::min(
            2 * width, std::max(exec.max_copy_rows(), exec.max_speculative()));
        copy_streak_ = 0;
      }
    }
  }
  for (std::uint32_t i = 0; pending.backoff && i < keep; ++i)
    draft_length_.ObserveArToken();
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
  // A target stop ends the request; it does not classify the remaining
  // proposals as failed predictions.
  if (pending.grammar_draft == 0 || mtp_drafts != 0) {
    draft_length_.Observe(observed,
                          result->stop || mtp_all ? observed : mtp_drafts, base,
                          pending.policy_concurrency,
                          pending.sampled_subset_cost, pending.planned_greedy);
  }

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  if (MtpEnabled())
    exec.MtpRewind(*session_, base);
  if (MtpEnabled() && keep > exec.max_speculative()) {
    // Snapshots and batched cycles keep at most max_speculative() hidden
    // rows. Catch the draft block up to the last kept row now (K/V only,
    // as for prompt rows) and keep that row's hidden.
    const std::vector<std::int32_t> replay(tokens_.begin() + base + 1,
                                           tokens_.begin() + base + keep);
    if (!exec.MtpForward(*session_, replay, 0, {.kv_only = true}, error_msg) ||
        !exec.KeepHiddenRow(*session_, keep - 1, error_msg))
      return false;
    hidden_base_ = base + keep - 1;
  }
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy,
                         std::optional<std::uint32_t> drafts) {
  // Decoding means the wide passes are over: their scratch goes back to the
  // host before this step, as later passes run beside a decoder.
  model_->ReleaseWidePasses();
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const DecodeRequest request{.session = this,
                              .max_tokens = max_tokens,
                              .sampler = &sampler,
                              .result = result,
                              .stop_at_eos = stop_at_eos,
                              .drafts = drafts};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    return true;
  }
  if (pending.lookup != 0 || pending.grammar_draft != 0)
    BatchPolicy().SkipCycle();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  auto& exec = *model_->executor_;
  if (D2Enabled())
    exec.ClearDflashFeatures(false);
  if (pending.chain.size() > exec.max_verify()) {
    // A wide copy (PrepareDecode).
    if (!pending.gpu_verification)
      verify_logits_.resize(std::max(
          verify_logits_.size(), pending.chain.size() * model_->VocabSize()));
    if (!exec.ForwardWide(*session_, pending.chain, error_msg) ||
        !exec.SelectBatchLogits(
            0, static_cast<std::uint32_t>(pending.chain.size()),
            pending.gpu_verification ? nullptr : verify_logits_.data(),
            error_msg))
      return false;
  } else if (pending.screened_top = ScreenTop(sampler),
             pending.screened_exact = ScreenExact(sampler, pending.chain),
             !exec.Forward(
                 *session_, pending.chain, pending.chain.size(), logits,
                 pending.speculative ? rocm::Executor::ForwardMode::kVerify
                                     : rocm::Executor::ForwardMode::kDecode,
                 error_msg, {}, {}, pending.screened_top,
                 pending.screened_exact)) {
    return false;
  } else {
    pending.screened_pass = exec.ScreenedPass();
  }
  const bool ok = FinishDecode(request, pending, error_msg);
  valid_ = ok;
  return ok;
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              const std::optional<std::uint32_t>* plan,
                              std::string* error_msg) {
  if (requests.size() == 1) {
    // A member left alone runs its own plan; a shared one priced a batch.
    const auto& r = requests.front();
    r.outcome->completed =
        r.session->DecodeStep(r.max_tokens, *r.sampler, r.result,
                              &r.outcome->error, r.stop_at_eos, 1, r.drafts);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  auto& policy = requests.front().session->BatchPolicy();
  const std::optional<std::uint32_t> batch_drafts =
      plan != nullptr ? *plan : PlanBatch(requests);
  std::uint32_t batch_context = 0;
  for (const auto& r : requests)
    batch_context = std::max(batch_context, r.session->Position());
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      r.outcome->exception = std::current_exception();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      propose.push_back(pending[i].speculative &&
                        pending[i].chain.size() < pending[i].width);
    }
  }
  if (!DraftCatchUpBatch(catchup, error_msg, propose))
    return false;
  D2ProposeBatch(requests, pending);
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .confidence = p.sampled ? nullptr : &p.draft_confidence,
              .candidates = p.sampled ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      auto& session = *requests[i].session;
      if (!p.sampled && requests[i].sampler->HasConstraint()) {
        auto tentative = *requests[i].sampler;
        bool valid = true;
        for (const auto token : p.chain) {
          if (token < 0 ||
              !tentative.AllowsToken(static_cast<sampling::TokenId>(token))) {
            valid = false;
            break;
          }
          tentative.Accept(static_cast<sampling::TokenId>(token));
        }
        if (valid &&
            (p.draft < 0 ||
             !tentative.AllowsToken(static_cast<sampling::TokenId>(p.draft)))) {
          if (!session.AppendGrammarDraft(p, *requests[i].sampler,
                                          requests[i].stop_at_eos, 1)) {
            p.width = p.chain.size();
            p.speculative = p.chain.size() > 1;
          }
          continue;
        }
      }
      AppendDraft(p);
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (GateStops(p)) {
        if (batch_drafts && !p.sampled &&
            p.draft_confidence < kMtpBatchDropProbability) {
          // Without proposals left the anchor decodes as an ordinary step;
          // the catch-up already wrote its predictor row.
          p.chain.pop_back();
          p.speculative = p.chain.size() > 1;
        }
        if (requests[i].sampler->HasConstraint())
          (void)session.AppendGrammarDraft(p, *requests[i].sampler,
                                           requests[i].stop_at_eos, 1);
        p.width = p.chain.size();
        continue;
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap =
          std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  if (requests.front().session->D2Enabled())
    exec.ClearDflashFeatures(false);
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  // Greedy verification of every chain in one launch and one download, in
  // place of one GreedyMtpPredictions call (and synchronization) per
  // session. Only chains on its unpenalized route of at most seven rows
  // take it.
  const auto batch_greedy = [&](const PendingDecode& p,
                                const DecodeRequest& r) {
    return p.speculative && p.gpu_greedy && p.chain.size() >= 2 &&
           p.chain.size() - 1 <=
               std::min<std::size_t>(7, exec.max_logit_rows()) &&
           !r.sampler->config().penalties_enabled();
  };
  std::vector<rocm::ArgmaxCandidate> predictions;
  {
    std::size_t rows = 0;
    for (const auto& item : items)
      rows += item.tokens.size();
    bool any = false;
    for (std::size_t i = 0; i < requests.size(); ++i)
      any |= batch_greedy(pending[i], requests[i]);
    if (any && rows <= rocm::kArgmaxParts) {
      predictions.resize(rows);
      if (!exec.BatchGreedyPredictions(predictions, error_msg))
        return false;
    }
  }
  // Frontier and one-row logits come down with one synchronization after
  // the loop (Executor::BeginDeferredRows); FinishDecode does not read them.
  exec.BeginDeferredRows();
  struct DeferredRows {
    const rocm::Executor& exec;
    bool flushed{false};
    ~DeferredRows() {
      if (!flushed)
        (void)exec.FlushDeferredRows(nullptr);
    }
  } deferred{exec};
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    p.batch_offset = row_offset;
    if (included)
      offset += p.chain.size();
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    if (!predictions.empty() && batch_greedy(p, r))
      p.batch_predictions = predictions.data() + row_offset;
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                 &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      r.outcome->exception = std::current_exception();
    }
  }
  deferred.flushed = true;
  if (std::string flush_error; !exec.FlushDeferredRows(&flush_error)) {
    for (const auto& r : requests) {
      if (r.outcome->completed) {
        r.outcome->completed = false;
        r.outcome->error = flush_error;
      }
    }
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  if (used_lookup)
    policy.SkipCycle();
  if (!used_lookup && batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  if (requests.front().session->D2Enabled())
    exec.ClearDflashFeatures(false);
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.logits_screened_ = 0;
      session.D2Commit(false, session.tokens_.size(), 1,
                       static_cast<std::uint32_t>(i));
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      outcome.exception = std::current_exception();
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp

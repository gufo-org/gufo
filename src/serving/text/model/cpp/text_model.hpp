#ifndef GUFO_SERVER_TEXT_MODEL_HPP_
#define GUFO_SERVER_TEXT_MODEL_HPP_

#include <gufo/text_model.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/model/cpp/load_options.hpp"
#include "src/serving/text/model/cpp/scheduler_policy.hpp"
#include "src/serving/text/model/cpp/text_defaults.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server {

struct TpServePair;

/// The loaded text model, which the Rust text requests
/// (src/serving/text/backend) reach through GufoTextModel, and the owner of
/// their GufoTextBackend. Safe to use from any thread.
class TextModel final {
public:
  TextModel();
  ~TextModel();

  TextModel(const TextModel&) = delete;
  TextModel& operator=(const TextModel&) = delete;
  TextModel(TextModel&&) = delete;
  TextModel& operator=(TextModel&&) = delete;

  /// Completes `options` for the selected text provider before its runner is
  /// created (command-line settings that depend on the provider); false, with
  /// `error` set, rejects the load.
  /// `reader` is null for a model directory.
  using PrepareRunnerOptions = std::function<bool(
      const ext::TextProvider& provider, const core::GgufReader* reader,
      ext::TextRunnerOptions* options, std::string* error)>;

  /// Receives each load stage as it starts: the fraction of the load that
  /// precedes the stage (0 to 1) and a short description. Called on the
  /// loading thread.
  using LoadProgress =
      std::function<void(double progress, std::string_view message)>;

  /// Loads weights from a GGUF file, or a model directory a provider's `probe`
  /// claims. Returns false and sets *error on failure.
  /// `enable_yarn` opts Flash-Next into YaRN, required for (and only accepted
  /// with) a `max_context` above its native context; each session scales only
  /// past the native context. `prepare_runner_options` runs after the
  /// provider is selected. `on_progress`, when set, receives the stages.
  bool load(const std::string& model_path, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            const std::string& vision_model_path = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            bool enable_yarn = false,
            const PrepareRunnerOptions& prepare_runner_options = {},
            const LoadProgress& on_progress = {});

  /// Installs a previously prepared runner with request-owned sessions.
  bool load(std::shared_ptr<ext::TextModelRunner> runner, std::string* error,
            std::size_t session_count = 1,
            TextSchedulerPolicy scheduler_policy = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const ext::TextLoraOptions& lora = {});

  /// Makes this backend a rank of a paired TP=2 pair (`PairTpRanks`). Call
  /// before `load`: the model loads its share of the weights through the
  /// provider's TP runner factory, and `load` then finishes the pairing
  /// (handshake, cache components and budget). Rank 0 serves; rank 1 runs
  /// `run_tp_worker` instead.
  void set_tp_pair(std::shared_ptr<TpServePair> pair);
  /// Rank 1: executes rank 0's model calls until rank 0 says goodbye (true)
  /// or the control channel closes or fails (false, with `error` set).
  [[nodiscard]] bool run_tp_worker(std::string* error);
  /// Rank 0, stopping gracefully once it served its last request: releases
  /// the model and its cache (which finishes the cache's disk writes), sends
  /// rank 1 the bulk notices still queued and closes that connection, then
  /// tells rank 1, which exits cleanly instead of as for a lost peer. The
  /// backend serves nothing afterwards.
  void end_tp_pair() noexcept;
  /// Rank 1: makes `run_tp_worker` return, from any thread (not a signal
  /// handler): it closes the control channel and aborts the collectives of a
  /// model call that may be waiting in an exchange.
  void stop_tp_worker() noexcept;
  /// Rank 1, stopping: finishes its peer store's disk writes that rank 0's
  /// disk entries refer to, which a restart restores, within the pair's
  /// timeout. True if none are pending. `peer_ended`: rank 0 said goodbye,
  /// so its last bulk notices are read first.
  bool finish_tp_store(bool peer_ended = false);
  /// Rank 0: why the pair broke (rank 1 or the link was lost), or empty. Once
  /// it did, every later request fails and the server is not ready.
  [[nodiscard]] std::string tp_failure() const;

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const;
  [[nodiscard]] bool ready() const;
  [[nodiscard]] bool device_lost() const;
  [[nodiscard]] SamplingDefaults sampling_defaults() const;
  [[nodiscard]] std::uint32_t max_context() const;
  /// What the loaded runner drafts at most per step when it chose its drafter
  /// itself (ext::TextRunnerDescriptor::draft_limit).
  [[nodiscard]] std::optional<std::uint32_t> draft_limit() const;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const;
  [[nodiscard]] ext::InitialOutputState initial_output_state(
      const ChatRequest& request) const;
  /// The first name is primary; the rest are additional served names.
  void set_model_ids(std::vector<std::string> model_ids);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  void set_reasoning_defaults(const ReasoningOptions& reasoning);

  /// The text requests; null before `load`, on rank 1 of a pair and after
  /// `end_tp_pair`. Valid until the next `load`, `end_tp_pair` or this
  /// object's end.
  [[nodiscard]] const GufoTextBackend* backend() const;
  /// The callbacks `backend` runs on, with this model as their context.
  [[nodiscard]] GufoTextModel Table() const;
  /// A conversation of a C++ caller, for `prepare_chat`; the caller gives it
  /// back to GufoTextModel::release_chat. `facts` point into it. Throws
  /// without a loaded model.
  [[nodiscard]] GufoTextModelChat* NewChat(DecodedChatRequest request,
                                           GufoTextModelChatFacts* facts) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_MODEL_HPP_

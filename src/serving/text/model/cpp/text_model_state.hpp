#ifndef GUFO_SERVER_TEXT_MODEL_STATE_HPP_
#define GUFO_SERVER_TEXT_MODEL_STATE_HPP_

// What the callbacks of GufoTextModel share. Only the files of this directory
// include it.
#include <gufo/text_model.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/runtime/model/reasoning.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"
#include "src/serving/text/model/cpp/text_defaults.hpp"
#include "src/serving/text/model_record/cpp/model_record.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/serving/text/tp_executor.hpp"
#endif

namespace gufo::server::detail {

/// One version of the loaded model, which never changes. Chats, and lanes of
/// a TP2 pair, keep the version they came from. It does not hold the
/// scheduler, whose own thread may drop the last lane.
struct TextModelState {
  /// Null on rank 1 of a TP2 pair.
  std::shared_ptr<TextRunnerPool> pool;
  std::shared_ptr<TextLoraRegistry> registry;

  [[nodiscard]] const ext::TextModelRunner& runner() const {
    return pool->runner();
  }
  [[nodiscard]] LoraSnapshot Admit(
      std::span<const ext::TextLoraScale> entries) const;
  /// Refuses a request the runner cannot honor, before any of its work. The
  /// server's own defaults never refuse one: its reasoning budget, and its
  /// sampling, which depends on the thinking mode.
  void RequireSupported(const ChatRequest& request,
                        sampling::SamplingConfig sampling,
                        std::optional<bool> thinking) const;

  std::string model_id;
  std::vector<std::string> extra_model_ids;
  SamplingDefaults sampling_defaults;
  std::uint32_t max_context{0};
  std::optional<std::uint32_t> draft_limit;
  bool supports_images{false};
  ReasoningOptions reasoning_defaults;
  std::string model_path;
  std::string build_info;
  /// The quantization its GGUF stores; empty when unknown.
  std::string model_ftype;
  /// What the members above say, for the routes.
  std::optional<ModelRecord> record;
  [[nodiscard]] ModelRecord MakeRecord() const;
#if defined(GUFO_HAS_TP2)
  /// Rank 0 of a TP2 pair: the runner that sends rank 1 each model call,
  /// the control channel and the broker of rank 1's responses.
  std::shared_ptr<TpMirroredRunner> tp_runner;
  std::shared_ptr<TpControlChannel> control;
  std::shared_ptr<TpResponseBroker> response_broker;
  /// Rank 1: executes rank 0's model calls. It serves no requests of its
  /// own, so it has no scheduler.
  std::shared_ptr<TpExecutor> tp_executor;
  /// Rank 1: how long it finishes its store's writes when it stops.
  std::chrono::milliseconds tp_flush_bound{0};
  /// Rank 1: its model calls' collective scope, which a stop aborts.
  std::shared_ptr<TpCallScope> tp_scope;
  /// TP2 requests between their command to rank 1 and its verdict, at most
  /// `tp_max_requests`, and the next request's sequence (zero means "no
  /// single request" to the instruction protocol).
  struct TpRequests {
    std::atomic<std::size_t> open{0};
    std::atomic<std::uint64_t> next{1};
  };
  std::shared_ptr<TpRequests> tp_requests;
  std::size_t tp_max_requests{0};
  /// Rank 0: why the pair broke, or empty.
  [[nodiscard]] std::string TpFailure() const;
#endif
};

/// The context of the callbacks.
struct TextModelHost {
  mutable std::mutex state_mutex;
  std::shared_ptr<const TextModelState> state;

  [[nodiscard]] std::shared_ptr<const TextModelState> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  /// Makes `next` the state that readers get from now on. The caller holds
  /// `state_mutex`.
  void Publish(std::shared_ptr<TextModelState> next) {
    next->record = next->MakeRecord();
    state = std::move(next);
  }
};

}  // namespace gufo::server::detail

struct GufoTextModelChat {
  std::shared_ptr<const gufo::server::detail::TextModelState> model;
  gufo::server::DecodedChatRequest decoded;
  /// Responses places probabilities by the pieces of a whole reply.
  bool places_logprobs{false};

  // What the facts point at.
  std::vector<GufoTextModelBytes> tools;
  std::vector<GufoTextModelNamespace> namespaces;
  std::vector<GufoTextModelBytes> stops;

  // From the first `prepare_chat`.
  bool admitted{false};
  gufo::server::LoraSnapshot selection;
  gufo::ext::ReasoningMarkup reasoning;
  std::optional<gufo::server::GenerationParse> parse;
};

#endif  // GUFO_SERVER_TEXT_MODEL_STATE_HPP_

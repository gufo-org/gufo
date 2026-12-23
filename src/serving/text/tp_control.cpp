#include "src/serving/text/tp_control.hpp"

#include <gufo/tp_wire.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include "src/platform/os/os_info.hpp"

namespace gufo::server {
namespace {

/// A received command frame above this is released after use: a request
/// with images can carry a gigabyte.
constexpr std::size_t kRetainedFrameBytes = 16U << 20;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

GufoTpText Text(std::string_view text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

GufoTpText Text(std::span<const std::uint8_t> bytes) noexcept {
  return {bytes.data(), bytes.size()};
}

std::string String(GufoTpText text) {
  return {reinterpret_cast<const char*>(text.data), text.len};
}

/// A command as the C interface describes it; `storage` holds the arrays it
/// points into and must outlive it.
struct CommandView {
  GufoTpCommand command{};
  std::vector<GufoTpTool> tools;
  std::vector<GufoTpPosition> positions;
  std::vector<GufoTpBatchMember> batch;
};

void Describe(const TpControlCommand& from, CommandView* view) {
  auto& out = view->command;
  out = GufoTpCommand{};
  out.sequence = from.sequence;
  out.kind = static_cast<std::uint8_t>(from.kind);
  out.max_tokens = from.max_tokens;
  out.cache_prompt = from.cache_prompt ? 1 : 0;
  out.cache_prefix_tokens = from.cache_prefix_tokens;
  out.prompt_tokens = from.prompt_tokens.data();
  out.prompt_token_count = from.prompt_tokens.size();
  out.client_id = Text(from.client_id);
  out.prompt_context = Text(std::span<const std::uint8_t>(from.prompt_context));
  const auto& sampling = from.sampling;
  out.sampling = GufoTpSampling{
      .temperature = sampling.temperature,
      .top_k = sampling.top_k,
      .top_p = sampling.top_p,
      .min_p = sampling.min_p,
      .min_keep = sampling.min_keep,
      .seed = sampling.seed,
      .repeat_penalty = sampling.repeat_penalty,
      .frequency_penalty = sampling.frequency_penalty,
      .repeat_last_n = sampling.repeat_last_n,
      .presence_penalty = sampling.presence_penalty,
      // Zero means absent; one is an explicitly requested zero.
      .logprobs = sampling.logprobs ? *sampling.logprobs + 1U : 0U,
  };
  const auto& source = from.constraint_source;
  out.constrained =
      from.constrained || sampling.constraint != nullptr || source ? 1 : 0;
  out.stop_at_eos = from.stop_at_eos ? 1 : 0;
  if (source) {
    out.has_constraint_source = 1;
    view->tools.clear();
    view->tools.reserve(source->tools.size());
    for (const auto& tool : source->tools) {
      view->tools.push_back({Text(tool.name), Text(tool.description),
                             Text(tool.parameters_json),
                             Text(tool.definition_json)});
    }
    out.constraint_source = GufoTpConstraintSource{
        .response_format_json = Text(source->response_format_json),
        .tools = view->tools.data(),
        .tool_count = view->tools.size(),
        .response_format_responses =
            static_cast<std::uint8_t>(source->response_format_responses),
        .parallel_tool_calls =
            static_cast<std::uint8_t>(source->parallel_tool_calls),
        .initial_output_state =
            static_cast<std::uint8_t>(source->initial_output_state),
        .history_tool_calls =
            static_cast<std::uint8_t>(source->history_tool_calls),
        .tool_choice = source->tool_choice,
    };
  }
  if (from.reasoning_budget) {
    out.has_reasoning_budget = 1;
    out.reasoning_budget = *from.reasoning_budget;
    out.reasoning_initial = static_cast<std::uint8_t>(from.reasoning_initial);
  }
  const auto& instruction = from.instruction;
  view->positions.clear();
  view->positions.reserve(instruction.positions.size());
  for (const auto& [component, rows] : instruction.positions) {
    view->positions.push_back({component, rows});
  }
  view->batch.clear();
  view->batch.reserve(instruction.batch.size());
  for (const auto& member : instruction.batch) {
    view->batch.push_back({.sequence = member.sequence,
                           .state = member.state,
                           .token = member.token,
                           .count = member.count,
                           .drafts = member.drafts,
                           .rng = member.rng,
                           .pending = member.pending});
  }
  out.instruction = GufoTpInstruction{
      .index = instruction.index,
      .digest = instruction.digest,
      .rng = instruction.rng,
      .first = instruction.first,
      .end = instruction.end,
      .key = instruction.key,
      .key_first = instruction.key_first,
      .positions = view->positions.data(),
      .position_count = view->positions.size(),
      .batch = view->batch.data(),
      .batch_count = view->batch.size(),
      .state = instruction.state,
      .token = instruction.token,
      .offset = instruction.offset,
      .count = instruction.count,
      .prompt_size = instruction.prompt_size,
      .pending = instruction.pending,
      .component = instruction.component,
      .is_private = instruction.is_private,
      .batch_drafts = instruction.batch_drafts,
      .drafts = instruction.drafts,
      .lookahead = instruction.lookahead,
      .prompt_end = instruction.prompt_end,
      .prefill_plan = instruction.prefill_plan,
      .op = static_cast<std::uint8_t>(instruction.op),
  };
}

TpControlCommand Command(const GufoTpCommand& from) {
  TpControlCommand out;
  out.sequence = from.sequence;
  out.kind = static_cast<TpControlCommandKind>(from.kind);
  out.max_tokens = from.max_tokens;
  out.cache_prompt = from.cache_prompt != 0;
  out.cache_prefix_tokens = from.cache_prefix_tokens;
  out.prompt_tokens.assign(from.prompt_tokens,
                           from.prompt_tokens + from.prompt_token_count);
  out.client_id = String(from.client_id);
  out.prompt_context.assign(from.prompt_context.data,
                            from.prompt_context.data + from.prompt_context.len);
  const auto& sampling = from.sampling;
  auto& config = out.sampling;
  config.temperature = sampling.temperature;
  config.top_k = sampling.top_k;
  config.top_p = sampling.top_p;
  config.min_p = sampling.min_p;
  config.min_keep = static_cast<std::size_t>(sampling.min_keep);
  config.seed = sampling.seed;
  config.repeat_penalty = sampling.repeat_penalty;
  config.frequency_penalty = sampling.frequency_penalty;
  config.repeat_last_n = static_cast<std::size_t>(sampling.repeat_last_n);
  config.presence_penalty = sampling.presence_penalty;
  if (sampling.logprobs != 0) {
    config.logprobs = sampling.logprobs - 1U;
  }
  out.constrained = from.constrained != 0;
  out.stop_at_eos = from.stop_at_eos != 0;
  if (from.has_constraint_source != 0) {
    const auto& source = from.constraint_source;
    auto& to = out.constraint_source.emplace();
    to.response_format_json = String(source.response_format_json);
    to.response_format_responses = source.response_format_responses != 0;
    to.parallel_tool_calls = source.parallel_tool_calls != 0;
    to.initial_output_state =
        static_cast<ext::InitialOutputState>(source.initial_output_state);
    to.history_tool_calls = source.history_tool_calls != 0;
    to.tool_choice = source.tool_choice;
    to.tools.reserve(source.tool_count);
    for (std::size_t at = 0; at < source.tool_count; ++at) {
      const auto& tool = source.tools[at];
      to.tools.push_back({String(tool.name), String(tool.description),
                          String(tool.parameters_json),
                          String(tool.definition_json)});
    }
  }
  if (from.has_reasoning_budget != 0) {
    out.reasoning_budget = from.reasoning_budget;
    out.reasoning_initial =
        static_cast<ext::InitialOutputState>(from.reasoning_initial);
  }
  const auto& instruction = from.instruction;
  auto& to = out.instruction;
  to.op = static_cast<TpInstructionOp>(instruction.op);
  to.index = instruction.index;
  to.state = instruction.state;
  to.token = instruction.token;
  to.offset = instruction.offset;
  to.count = instruction.count;
  to.prompt_size = instruction.prompt_size;
  to.digest = instruction.digest;
  to.rng = instruction.rng;
  to.pending = instruction.pending;
  to.component = instruction.component;
  to.is_private = instruction.is_private;
  to.first = instruction.first;
  to.end = instruction.end;
  to.key = instruction.key;
  to.key_first = instruction.key_first;
  to.batch_drafts = instruction.batch_drafts;
  to.drafts = instruction.drafts;
  to.lookahead = instruction.lookahead;
  to.prompt_end = instruction.prompt_end;
  to.prefill_plan = instruction.prefill_plan;
  to.positions.reserve(instruction.position_count);
  for (std::size_t at = 0; at < instruction.position_count; ++at) {
    to.positions.emplace_back(instruction.positions[at].component,
                              instruction.positions[at].rows);
  }
  to.batch.reserve(instruction.batch_count);
  for (std::size_t at = 0; at < instruction.batch_count; ++at) {
    const auto& member = instruction.batch[at];
    to.batch.push_back({.sequence = member.sequence,
                        .state = member.state,
                        .token = member.token,
                        .count = member.count,
                        .rng = member.rng,
                        .pending = member.pending,
                        .drafts = member.drafts});
  }
  return out;
}

GufoTpResponse Describe(const TpControlResponse& from) {
  return GufoTpResponse{
      .sequence = from.sequence,
      .instruction_index = from.instruction_index,
      .draft_tokens = from.draft_tokens,
      .draft_accepted_tokens = from.draft_accepted_tokens,
      .cache_snapshot_bytes = from.cache_snapshot_bytes,
      .tokens = from.tokens.data(),
      .token_count = from.tokens.size(),
      .error = Text(from.error),
      .cached_prompt_tokens = from.cached_prompt_tokens,
      .kind = static_cast<std::uint8_t>(from.kind),
  };
}

TpControlResponse Response(const GufoTpResponse& from) {
  TpControlResponse out;
  out.sequence = from.sequence;
  out.instruction_index = from.instruction_index;
  out.draft_tokens = from.draft_tokens;
  out.draft_accepted_tokens = from.draft_accepted_tokens;
  out.cache_snapshot_bytes = from.cache_snapshot_bytes;
  out.tokens.assign(from.tokens, from.tokens + from.token_count);
  out.error = String(from.error);
  out.cached_prompt_tokens = from.cached_prompt_tokens;
  out.kind = static_cast<TpControlResponseKind>(from.kind);
  return out;
}

/// Calls `convert` for the decoded value; a conversion that cannot allocate
/// stops decoding instead of unwinding through Rust.
template<typename Value, typename Out, typename Convert>
int AcceptDecoded(void* context, const Value* value) noexcept {
  auto* target = static_cast<std::pair<Out*, std::string*>*>(context);
  try {
    *target->first = Convert{}(*value);
    return 0;
  } catch (const std::bad_alloc&) {
    *target->second = "TP frame does not fit in memory";
  } catch (const std::exception& exception) {
    *target->second = exception.what();
  }
  return 1;
}

struct ToCommand {
  TpControlCommand operator()(const GufoTpCommand& value) const {
    return Command(value);
  }
};

struct ToResponse {
  TpControlResponse operator()(const GufoTpResponse& value) const {
    return Response(value);
  }
};

bool ValidateSampling(const TpControlCommand& command, std::string* error) {
  if (command.kind != TpControlCommandKind::kSingle) {
    return true;
  }
  try {
    command.sampling.Validate();
    return true;
  } catch (const std::exception& exception) {
    SetError(error, std::string("TP control request sampling is invalid: ") +
                        exception.what());
    return false;
  }
}

}  // namespace

bool ValidateTpControlCommand(const TpControlCommand& command,
                              std::string* error) {
  CommandView view;
  try {
    Describe(command, &view);
  } catch (const std::bad_alloc&) {
    SetError(error, "TP control command does not fit in memory");
    return false;
  }
  std::string message;
  const auto status =
      gufo_tp_validate_command(&view.command, TpErrorSink(&message));
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, message));
    return false;
  }
  return ValidateSampling(command, error);
}

bool ValidateTpControlResponse(const TpControlResponse& response,
                               std::string* error) {
  const auto described = Describe(response);
  std::string message;
  const auto status =
      gufo_tp_validate_response(&described, TpErrorSink(&message));
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, message));
    return false;
  }
  return true;
}

TpControlChannel::TpControlChannel(std::uint32_t rank, TpPairing pairing)
    : rank_(rank),
      port_(pairing.port),
      link_(std::move(pairing.link)),
      session_(std::move(pairing.session)) {}

std::shared_ptr<TpControlChannel> TpControlChannel::Listen(
    const TpLinkOptions& options, std::string* error) {
  TpPairing pairing;
  if (!TpListen(GUFO_TP_CHANNEL_CONTROL, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpControlChannel>(
      new TpControlChannel(0, std::move(pairing)));
}

std::shared_ptr<TpControlChannel> TpControlChannel::Accept(
    net::Socket listener, const TpLinkOptions& options, std::string* error) {
  TpPairing pairing;
  if (!TpAccept(GUFO_TP_CHANNEL_CONTROL, listener, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpControlChannel>(
      new TpControlChannel(0, std::move(pairing)));
}

std::shared_ptr<TpControlChannel> TpControlChannel::Connect(
    const TpLinkOptions& options, std::string* error) {
  TpPairing pairing;
  if (!TpConnect(GUFO_TP_CHANNEL_CONTROL, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpControlChannel>(
      new TpControlChannel(1, std::move(pairing)));
}

TpControlChannel::~TpControlChannel() {
  StopPeerWatch();
  Interrupt();
}

void TpControlChannel::WatchPeerUntilHandshake(
    std::function<void(std::string)> on_lost) {
  if (peer_watch_.joinable() || handshaken_) {
    return;
  }
  stop_peer_watch_.store(false, std::memory_order_release);
  peer_watch_ = std::thread([this, on_lost = std::move(on_lost)] {
    // Only a hang-up or error ends the watch: the peer's configuration may
    // arrive while this rank still loads, and stays queued for Handshake.
    while (!stop_peer_watch_.load(std::memory_order_acquire)) {
      std::string reason;
      if (net::PeerClosed(link_->watch_socket(), 100, &reason)) {
        if (!stop_peer_watch_.load(std::memory_order_acquire)) {
          on_lost("TP control peer went away before the handshake: " + reason);
        }
        return;
      }
    }
  });
}

void TpControlChannel::StopPeerWatch() noexcept {
  stop_peer_watch_.store(true, std::memory_order_release);
  if (!peer_watch_.joinable()) {
    return;
  }
  // `on_lost` may release the last owner of this channel from the watch.
  if (peer_watch_.get_id() == std::this_thread::get_id()) {
    peer_watch_.detach();
  } else {
    peer_watch_.join();
  }
}

void TpControlChannel::Interrupt() noexcept {
  interrupted_.store(true, std::memory_order_release);
  link_->Shutdown();
}

bool TpControlChannel::Handshake(const TpControlConfig& config,
                                 std::string* error,
                                 std::chrono::milliseconds timeout) {
  // The exchange reports a lost peer itself, with the reason.
  StopPeerWatch();
  if (config.world_size != 2 || config.rank != rank_ || config.rank > 1 ||
      config.max_context == 0 || config.prefill_chunk_tokens == 0 ||
      config.sessions == 0 || handshaken_ ||
      (config.use_mtp && config.max_draft_tokens == 0)) {
    SetError(error, "TP control configuration is invalid");
    return false;
  }
  GufoTpConfig mine{
      .disk_cache_bytes = config.disk_cache_bytes,
      .rank = config.rank,
      .world_size = config.world_size,
      .max_context = config.max_context,
      .prefill_chunk_tokens = config.prefill_chunk_tokens,
      .max_draft_tokens = config.max_draft_tokens,
      .sessions = config.sessions,
      .use_mtp = static_cast<std::uint8_t>(config.use_mtp),
      .vision = static_cast<std::uint8_t>(config.vision),
      .yarn = static_cast<std::uint8_t>(config.yarn),
      .decode_rows = config.decode_rows,
  };
  std::ranges::copy(config.model_identity, mine.model_identity);
  GufoTpConfig peer{};
  {
    const std::lock_guard<std::mutex> send_lock(send_mutex_);
    const std::lock_guard<std::mutex> receive_lock(receive_mutex_);
    TpFramer framer(*link_, session_);
    std::uint64_t sequence = 0;
    std::string message;
    // The peer is authenticated; it may still be loading its model, so this
    // waits up to `timeout`, and keepalive reports a host that died sooner.
    TpDeadline deadline(timeout, [this] { link_->Shutdown(); });
    const bool exchanged =
        framer.Send(
            [&](GufoTpSink frame, GufoTpSink sink) {
              return gufo_tp_seal_config(session_.sealer(), &mine, frame, sink);
            },
            error) &&
        framer.Receive(GUFO_TP_FRAME_HELLO, &sequence, &receive_body_, error);
    if (deadline.Finish()) {
      SetError(error, "the peer's TP configuration did not arrive within " +
                          std::to_string(timeout.count()) +
                          " ms (it may still be loading)");
      return false;
    }
    if (!exchanged) {
      return false;
    }
    const auto status =
        gufo_tp_open_config(session_.opener(), receive_body_.data(),
                            receive_body_.size(), &peer, TpErrorSink(&message));
    if (status != GUFO_TP_OK) {
      SetError(error,
               "TP control configuration: " + TpStatusText(status, message));
      return false;
    }
  }
  // Name every setting the ranks disagree on: both must be started with the
  // same model options, and a bare mismatch leaves the operator guessing.
  std::string mismatch;
  const auto differs = [&](const char* what, std::uint64_t own,
                           std::uint64_t peers) {
    if (own != peers) {
      mismatch += std::string(mismatch.empty() ? "" : ", ") + what + " " +
                  std::to_string(own) + " here, " + std::to_string(peers) +
                  " on the peer";
    }
  };
  differs("rank", 1U - mine.rank, peer.rank);
  differs("world size", mine.world_size, peer.world_size);
  differs("context", mine.max_context, peer.max_context);
  differs("prefill chunk", mine.prefill_chunk_tokens,
          peer.prefill_chunk_tokens);
  differs("MTP", mine.use_mtp, peer.use_mtp);
  differs("draft tokens", mine.max_draft_tokens, peer.max_draft_tokens);
  differs("sessions", mine.sessions, peer.sessions);
  differs("vision (--mmproj)", mine.vision, peer.vision);
  differs("YaRN (--enable-yarn)", mine.yarn, peer.yarn);
  differs("disk cache bytes (--cache-disk-*)", mine.disk_cache_bytes,
          peer.disk_cache_bytes);
  if (!std::ranges::equal(mine.model_identity, peer.model_identity)) {
    mismatch += std::string(mismatch.empty() ? "" : ", ") +
                "the ranks loaded different model files (weights, MTP or "
                "draft model, or vision encoder --mmproj)";
  }
  if (!mismatch.empty()) {
    SetError(error, "TP control configuration mismatch: " + mismatch);
    return false;
  }
  world_size_ = config.world_size;
  max_context_ = config.max_context;
  decode_rows_ = mine.decode_rows == 0 || peer.decode_rows == 0
                     ? std::max(mine.decode_rows, peer.decode_rows)
                     : std::min(mine.decode_rows, peer.decode_rows);
  handshaken_ = true;
  return true;
}

bool TpControlChannel::Usable(std::string* error) const {
  if (interrupted_.load(std::memory_order_acquire)) {
    SetError(error, "TP control channel is closed");
    return false;
  }
  return true;
}

bool TpControlChannel::Sent(bool ok, std::string* error) {
  // A frame cut part way leaves the peer reading garbage: nothing may follow
  // it on this channel.
  if (!ok && !link_->intact()) {
    Interrupt();
    if (error != nullptr) {
      *error += " (TP control channel closed)";
    }
  }
  return ok;
}

bool TpControlChannel::SendCommand(const TpControlCommand& command,
                                   std::string* error) {
  if (!handshaken_ || rank_ != 0) {
    SetError(error, "TP control command role is invalid");
    return false;
  }
  if (command.prompt_tokens.size() > max_context_) {
    SetError(error, "TP control command exceeds the negotiated context");
    return false;
  }
  if (!ValidateSampling(command, error)) {
    return false;
  }
  CommandView view;
  try {
    Describe(command, &view);
  } catch (const std::bad_alloc&) {
    SetError(error, "TP control command does not fit in memory");
    return false;
  }
  const std::lock_guard<std::mutex> lock(send_mutex_);
  if (!Usable(error)) {
    return false;
  }
  TpFramer framer(*link_, session_);
  if (!Sent(framer.Send(
                [&](GufoTpSink frame, GufoTpSink sink) {
                  return gufo_tp_seal_command(session_.sealer(), &view.command,
                                              frame, sink);
                },
                error),
            error)) {
    return false;
  }
  if (command.kind == TpControlCommandKind::kGoodbye) {
    // The last command: this rank exits next, and rank 1 must still get it.
    (void)link_->Drain(kTpDrainTimeout);
  }
  return true;
}

bool TpControlChannel::ReceiveCommand(TpControlCommand* command,
                                      std::string* error) {
  if (!handshaken_ || rank_ != 1 || command == nullptr) {
    SetError(error, "TP control command role is invalid");
    return false;
  }
  *command = {};
  const std::lock_guard<std::mutex> lock(receive_mutex_);
  if (!Usable(error)) {
    return false;
  }
  TpFramer framer(*link_, session_);
  std::uint64_t sequence = 0;
  if (!framer.Receive(GUFO_TP_FRAME_COMMAND, &sequence, &receive_body_,
                      error)) {
    return false;
  }
  struct Release {
    std::vector<std::uint8_t>& body;
    ~Release() {
      if (body.capacity() > kRetainedFrameBytes) {
        std::vector<std::uint8_t>().swap(body);
      }
    }
  } release{receive_body_};
  TpControlCommand parsed;
  std::string message;
  std::pair<TpControlCommand*, std::string*> target{&parsed, &message};
  const auto status = gufo_tp_open_command(
      session_.opener(), receive_body_.data(), receive_body_.size(),
      GufoTpCommandSink{
          &target, &AcceptDecoded<GufoTpCommand, TpControlCommand, ToCommand>},
      TpErrorSink(&message));
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, message));
    return false;
  }
  if (parsed.prompt_tokens.size() > max_context_) {
    SetError(error, "TP control command exceeds the negotiated context");
    return false;
  }
  if (!ValidateSampling(parsed, error)) {
    return false;
  }
  *command = std::move(parsed);
  return true;
}

bool TpControlChannel::SendResponse(const TpControlResponse& response,
                                    std::string* error) {
  if (!handshaken_ || rank_ != 1) {
    SetError(error, "TP control response role is invalid");
    return false;
  }
  const auto described = Describe(response);
  const std::lock_guard<std::mutex> lock(send_mutex_);
  if (!Usable(error)) {
    return false;
  }
  TpFramer framer(*link_, session_);
  return Sent(framer.Send(
                  [&](GufoTpSink frame, GufoTpSink sink) {
                    return gufo_tp_seal_response(session_.sealer(), &described,
                                                 frame, sink);
                  },
                  error),
              error);
}

bool TpControlChannel::ReceiveResponse(TpControlResponse* response,
                                       std::string* error) {
  if (!handshaken_ || rank_ != 0 || response == nullptr) {
    SetError(error, "TP control response role is invalid");
    return false;
  }
  *response = {};
  const std::lock_guard<std::mutex> lock(receive_mutex_);
  if (!Usable(error)) {
    return false;
  }
  TpFramer framer(*link_, session_);
  std::uint64_t sequence = 0;
  if (!framer.Receive(GUFO_TP_FRAME_RESPONSE, &sequence, &receive_body_,
                      error)) {
    return false;
  }
  TpControlResponse parsed;
  std::string message;
  std::pair<TpControlResponse*, std::string*> target{&parsed, &message};
  const auto status = gufo_tp_open_response(
      session_.opener(), receive_body_.data(), receive_body_.size(),
      GufoTpResponseSink{
          &target,
          &AcceptDecoded<GufoTpResponse, TpControlResponse, ToResponse>},
      TpErrorSink(&message));
  if (receive_body_.capacity() > kRetainedFrameBytes) {
    std::vector<std::uint8_t>().swap(receive_body_);
  }
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, message));
    return false;
  }
  *response = std::move(parsed);
  return true;
}

struct TpResponseBroker::Impl {
  struct Pending {
    TpControlResponse response;
    bool ready{false};
    bool delivered{false};
  };

  Impl(std::shared_ptr<TpControlChannel> channel, std::size_t capacity)
      : control(std::move(channel)), capacity(capacity) {
    if (!control || control->rank() != 0 || capacity == 0) {
      throw std::invalid_argument(
          "TP response broker requires a rank-zero channel and capacity");
    }
    reader = std::thread([this] { ReadLoop(); });
  }

  ~Impl() { Stop("TP response broker destroyed"); }

  void Stop(std::string reason) {
    const std::lock_guard<std::mutex> stop_lock(stop_mutex);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!stopping) {
        stopping = true;
        poisoned = true;
        failure = std::move(reason);
      }
      condition.notify_all();
    }
    if (control) {
      control->Interrupt();
    }
    if (reader.joinable()) {
      reader.join();
    }
  }

  void ReadLoop() {
    for (;;) {
      TpControlResponse response;
      std::string error;
      bool received = false;
      try {
        received = control->ReceiveResponse(&response, &error);
      } catch (const std::exception& exception) {
        // An escape here would end the process from the reader thread.
        error = exception.what();
      }
      if (!received) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!stopping) {
          stopping = true;
          poisoned = true;
          failure = "TP worker response receive failed: " + error;
        }
        condition.notify_all();
        return;
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (stopping) {
          return;
        }
        if (response.kind == TpControlResponseKind::kInstruction) {
          if (!ack_expected || ack_ready || ack_sequence != response.sequence ||
              ack_index != response.instruction_index) {
            stopping = poisoned = true;
            failure = "TP cache acknowledgement is unknown or duplicate";
            condition.notify_all();
            control->Interrupt();
            return;
          }
          ack_error = std::move(response.error);
          ack_ready = true;
          condition.notify_all();
          continue;
        }
        if (ack_expected && ack_sequence == response.sequence) {
          stopping = poisoned = true;
          failure =
              "TP final response arrived before cache acknowledgement was "
              "consumed";
          condition.notify_all();
          control->Interrupt();
          return;
        }
        const auto found = pending.find(response.sequence);
        if (found == pending.end() || found->second->ready) {
          stopping = true;
          poisoned = true;
          failure = "TP response sequence is unknown or duplicate: " +
                    std::to_string(response.sequence);
          condition.notify_all();
          control->Interrupt();
          return;
        }
        found->second->response = std::move(response);
        found->second->ready = true;
        condition.notify_all();
      }
    }
  }

  std::shared_ptr<TpControlChannel> control;
  const std::size_t capacity;
  std::mutex mutex;
  std::condition_variable condition;
  std::mutex stop_mutex;
  std::unordered_map<std::uint64_t, std::shared_ptr<Pending>> pending;
  bool ack_expected{false};
  bool ack_ready{false};
  std::uint64_t ack_sequence{0}, ack_index{0};
  std::string ack_error;
  bool stopping{false};
  bool poisoned{false};
  std::string failure;
  std::thread reader;
};

TpResponseBroker::TpResponseBroker(std::shared_ptr<TpControlChannel> control,
                                   std::size_t max_pending_responses)
    : impl_(std::make_unique<Impl>(std::move(control), max_pending_responses)) {
}

TpResponseBroker::~TpResponseBroker() {
  impl_.reset();
}

bool TpResponseBroker::RegisterInstruction(std::uint64_t sequence,
                                           std::uint64_t index,
                                           std::string* error) {
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  // Sequence zero: a cache operation that belongs to no request.
  if (impl_->stopping || impl_->poisoned || impl_->ack_expected ||
      (sequence != 0 && !impl_->pending.contains(sequence))) {
    SetError(error, "TP cache acknowledgement cannot be registered: " +
                        impl_->failure);
    return false;
  }
  impl_->ack_sequence = sequence;
  impl_->ack_index = index;
  impl_->ack_expected = true;
  impl_->ack_ready = false;
  impl_->ack_error.clear();
  return true;
}

bool TpResponseBroker::WaitForInstruction(std::string* error) {
  std::unique_lock<std::mutex> lock(impl_->mutex);
  if (!impl_->ack_expected) {
    SetError(error, "TP cache acknowledgement is not registered");
    return false;
  }
  impl_->condition.wait(lock, [&] {
    return impl_->ack_ready || impl_->stopping || impl_->poisoned;
  });
  impl_->ack_expected = false;
  if (impl_->stopping || impl_->poisoned) {
    SetError(error, impl_->failure);
    return false;
  }
  SetError(error, impl_->ack_error);
  return impl_->ack_error.empty();
}

bool TpResponseBroker::CancelUnsentInstruction(std::string* error) {
  bool interrupt = false;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->ack_expected) {
      SetError(error, "TP cache acknowledgement is not registered");
      return false;
    }
    impl_->ack_expected = false;
    if (impl_->ack_ready) {
      impl_->stopping = true;
      impl_->poisoned = true;
      impl_->failure =
          "TP cache acknowledgement arrived before its instruction was sent";
      impl_->condition.notify_all();
      SetError(error, impl_->failure);
      interrupt = true;
    }
  }
  if (interrupt) {
    impl_->control->Interrupt();
  }
  return !interrupt;
}

bool TpResponseBroker::RegisterPendingResponse(std::uint64_t sequence,
                                               std::string* error) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->stopping || impl_->poisoned) {
    SetError(error, impl_->failure.empty() ? "TP response broker is stopped"
                                           : impl_->failure);
    return false;
  }
  if (impl_->pending.size() >= impl_->capacity) {
    SetError(error, "TP response broker capacity is exhausted");
    return false;
  }
  if (!impl_->pending.emplace(sequence, std::make_shared<Impl::Pending>())
           .second) {
    SetError(error, "TP response sequence is already registered");
    return false;
  }
  return true;
}

bool TpResponseBroker::CancelUnsentResponse(std::uint64_t sequence,
                                            std::string* error) {
  bool interrupt = false;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto found = impl_->pending.find(sequence);
    if (found == impl_->pending.end()) {
      SetError(error, "TP response sequence is not registered");
      return false;
    }
    if (found->second->ready) {
      impl_->stopping = true;
      impl_->poisoned = true;
      impl_->failure = "TP response arrived before command send completed: " +
                       std::to_string(sequence);
      impl_->condition.notify_all();
      SetError(error, impl_->failure);
      interrupt = true;
    } else {
      impl_->pending.erase(found);
    }
  }
  if (interrupt) {
    impl_->control->Interrupt();
  }
  return !interrupt;
}

bool TpResponseBroker::WaitForResponse(std::uint64_t sequence,
                                       TpControlResponse* response,
                                       std::string* error) {
  if (response == nullptr) {
    SetError(error, "TP response output is null");
    return false;
  }
  std::unique_lock<std::mutex> lock(impl_->mutex);
  const auto found = impl_->pending.find(sequence);
  if (found == impl_->pending.end()) {
    SetError(error, "TP response sequence is not registered");
    return false;
  }
  const auto pending = found->second;
  impl_->condition.wait(lock, [&] {
    return pending->ready || impl_->poisoned || impl_->stopping;
  });
  if (pending->delivered) {
    SetError(error, "TP response sequence was already consumed");
    return false;
  }
  if (impl_->poisoned || impl_->stopping) {
    SetError(error, impl_->failure.empty() ? "TP response broker is stopped"
                                           : impl_->failure);
    return false;
  }
  if (pending->ready) {
    pending->delivered = true;
    *response = std::move(pending->response);
    // Another registration may have rehashed the map while this one waited.
    impl_->pending.erase(sequence);
    return true;
  }
  SetError(error, impl_->failure.empty() ? "TP response broker is stopped"
                                         : impl_->failure);
  return false;
}

void TpResponseBroker::FailAll(std::string reason) {
  if (impl_) {
    impl_->Stop(std::move(reason));
  }
}

std::string TpResponseBroker::Failure() const {
  if (!impl_) {
    return "TP response broker is stopped";
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->poisoned && !impl_->stopping) {
    return {};
  }
  return impl_->failure.empty() ? "TP response broker is stopped"
                                : impl_->failure;
}

std::uint16_t TpControlChannel::port() const noexcept {
  return port_;
}
std::uint32_t TpControlChannel::rank() const noexcept {
  return rank_;
}
std::uint32_t TpControlChannel::world_size() const noexcept {
  return world_size_;
}

bool TpRandomBytes(std::span<std::uint8_t> bytes) {
  return platform::FillRandomBytes(bytes);
}

}  // namespace gufo::server

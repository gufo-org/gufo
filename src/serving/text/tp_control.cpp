#include "src/serving/text/tp_control.hpp"

#include <gufo/tp_pair.h>
#include <gufo/tp_wire.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/platform/os/os_info.hpp"

namespace gufo::server {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

GufoTpText Text(std::string_view text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}
// A temporary would be gone before Rust reads it.
GufoTpText Text(std::string&& text) = delete;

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
  std::vector<GufoTpLora> lora;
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
  view->lora.clear();
  view->lora.reserve(from.lora.size());
  for (const auto& entry : from.lora) {
    if (entry.id > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error(
          "TP control request LoRA adapter id exceeds the protocol range");
    }
    view->lora.push_back(
        {.id = static_cast<std::uint32_t>(entry.id), .scale = entry.scale});
  }
  out.lora = view->lora.data();
  out.lora_count = view->lora.size();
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
  out.lora.reserve(from.lora_count);
  for (std::size_t at = 0; at < from.lora_count; ++at) {
    out.lora.push_back({.id = from.lora[at].id, .scale = from.lora[at].scale});
  }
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

/// Runs a gufo_tp_* call that hands its value to a sink, and converts it into
/// `out`. A conversion that fails gives the error.
template<typename Sink, typename Value, typename Convert, typename Out,
         typename Call>
bool Received(Out* out, std::string* error, Call&& call) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    std::pair<Out*, std::string*> target{
        out, static_cast<std::string*>(sink.context)};
    return call(Sink{&target, &AcceptDecoded<Value, Out, Convert>}, sink);
  });
}

/// Null for a pairing that failed, whose error is set.
std::shared_ptr<TpControlChannel> Open(std::uint32_t rank, TpPairing pairing) {
  if (!pairing) {
    return nullptr;
  }
  const std::uint16_t port = gufo_tp_pairing_port(pairing.get());
  TpControlChannel::Handle handle(
      gufo_tp_control_new(TpNet(), pairing.release(), rank));
  if (!handle) {
    throw std::bad_alloc();
  }
  return std::make_shared<TpControlChannel>(rank, port, std::move(handle));
}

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
  } catch (const std::overflow_error& exception) {
    SetError(error, exception.what());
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

std::shared_ptr<TpControlChannel> TpControlChannel::Listen(
    const TpLinkOptions& options, std::string* error) {
  return Open(0, TpListen(GUFO_TP_CHANNEL_CONTROL, options, error));
}

std::shared_ptr<TpControlChannel> TpControlChannel::Accept(
    net::Socket listener, const TpLinkOptions& options, std::string* error) {
  return Open(0, TpAccept(GUFO_TP_CHANNEL_CONTROL, listener, options, error));
}

std::shared_ptr<TpControlChannel> TpControlChannel::Connect(
    const TpLinkOptions& options, std::string* error) {
  return Open(1, TpConnect(GUFO_TP_CHANNEL_CONTROL, options, error));
}

TpControlChannel::~TpControlChannel() {
  gufo_tp_control_free(handle_);
}

void TpControlChannel::WatchPeerUntilHandshake(
    std::function<void(std::string)> on_lost) {
  using OnLost = std::function<void(std::string)>;
  auto context = std::make_unique<OnLost>(std::move(on_lost));
  std::string error;
  if (!TpSucceeds(&error, [&](GufoTpSink sink) {
        return gufo_tp_control_watch_peer(
            handle_,
            {.context = context.release(),
             // `on_lost` ends the process or releases the channel; an
             // exception has no caller to reach.
             .lost =
                 [](void* on_lost, GufoTpText reason) noexcept {
                   (*static_cast<OnLost*>(on_lost))(String(reason));
                 },
             .free =
                 [](void* on_lost) noexcept {
                   delete static_cast<OnLost*>(on_lost);
                 }},
            sink);
      })) {
    throw std::runtime_error(error);
  }
}

void TpControlChannel::Interrupt() noexcept {
  gufo_tp_control_interrupt(handle_);
}

bool TpControlChannel::Handshake(const TpControlConfig& config,
                                 std::string* error,
                                 std::chrono::milliseconds timeout) {
  GufoTpConfig mine{
      .disk_cache_bytes = config.disk_cache_bytes,
      .rank = config.rank,
      .world_size = config.world_size,
      .max_context = config.max_context,
      .prefill_chunk_tokens = config.prefill_chunk_tokens,
      .max_draft_tokens = config.max_draft_tokens,
      .sessions = config.sessions,
      .model_identity = {},
      .use_mtp = static_cast<std::uint8_t>(config.use_mtp),
      .vision = static_cast<std::uint8_t>(config.vision),
      .yarn = static_cast<std::uint8_t>(config.yarn),
      .decode_rows = config.decode_rows,
      .lora_count = config.lora_count,
      .lora_identity = {},
  };
  std::ranges::copy(config.model_identity, mine.model_identity);
  std::ranges::copy(config.lora_identity, mine.lora_identity);
  std::uint32_t decode_rows = 0;
  if (!TpSucceeds(error, [&](GufoTpSink sink) {
        return gufo_tp_control_handshake(handle_, &mine, timeout.count(),
                                         &decode_rows, sink);
      })) {
    return false;
  }
  world_size_ = config.world_size;
  decode_rows_ = decode_rows;
  return true;
}

bool TpControlChannel::SendCommand(const TpControlCommand& command,
                                   std::string* error) {
  if (std::string invalid; !ValidateSampling(command, &invalid)) {
    // The channel's own reasons come first.
    if (TpSucceeds(error, [&](GufoTpSink sink) {
          return gufo_tp_control_check_command(
              handle_, command.prompt_tokens.size(), sink);
        })) {
      SetError(error, std::move(invalid));
    }
    return false;
  }
  CommandView view;
  try {
    Describe(command, &view);
  } catch (const std::bad_alloc&) {
    SetError(error, "TP control command does not fit in memory");
    return false;
  } catch (const std::overflow_error& exception) {
    SetError(error, exception.what());
    return false;
  }
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_control_send_command(handle_, &view.command, sink);
  });
}

bool TpControlChannel::ReceiveCommand(TpControlCommand* command,
                                      std::string* error) {
  if (command == nullptr) {
    SetError(error, "TP control command role is invalid");
    return false;
  }
  TpControlCommand parsed;
  if (!Received<GufoTpCommandSink, GufoTpCommand, ToCommand>(
          &parsed, error,
          [&](GufoTpCommandSink accept, GufoTpSink sink) {
            return gufo_tp_control_receive_command(handle_, accept, sink);
          }) ||
      !ValidateSampling(parsed, error)) {
    *command = {};
    return false;
  }
  *command = std::move(parsed);
  return true;
}

bool TpControlChannel::SendResponse(const TpControlResponse& response,
                                    std::string* error) {
  const auto described = Describe(response);
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_control_send_response(handle_, &described, sink);
  });
}

bool TpControlChannel::ReceiveResponse(TpControlResponse* response,
                                       std::string* error) {
  if (response == nullptr) {
    SetError(error, "TP control response role is invalid");
    return false;
  }
  *response = {};
  return Received<GufoTpResponseSink, GufoTpResponse, ToResponse>(
      response, error, [&](GufoTpResponseSink accept, GufoTpSink sink) {
        return gufo_tp_control_receive_response(handle_, accept, sink);
      });
}

TpResponseBroker::TpResponseBroker(std::shared_ptr<TpControlChannel> control,
                                   std::size_t max_pending_responses) {
  if (!control || control->rank() != 0 || max_pending_responses == 0) {
    throw std::invalid_argument(
        "TP response broker requires a rank-zero channel and capacity");
  }
  std::string error;
  if (!TpSucceeds(&error, [&](GufoTpSink sink) {
        handle_ =
            gufo_tp_broker_new(control->handle_, max_pending_responses, sink);
        return handle_ != nullptr ? 1 : 0;
      })) {
    throw std::runtime_error(error);
  }
}

TpResponseBroker::~TpResponseBroker() {
  gufo_tp_broker_free(handle_);
}

bool TpResponseBroker::RegisterInstruction(std::uint64_t sequence,
                                           std::uint64_t index,
                                           std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_broker_register_instruction(handle_, sequence, index, sink);
  });
}

bool TpResponseBroker::WaitForInstruction(std::string* error) {
  if (!TpSucceeds(error, [&](GufoTpSink sink) {
        return gufo_tp_broker_wait_for_instruction(handle_, sink);
      })) {
    return false;
  }
  SetError(error, {});
  return true;
}

bool TpResponseBroker::CancelUnsentInstruction(std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_broker_cancel_instruction(handle_, sink);
  });
}

bool TpResponseBroker::RegisterPendingResponse(std::uint64_t sequence,
                                               std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_broker_register_response(handle_, sequence, sink);
  });
}

bool TpResponseBroker::CancelUnsentResponse(std::uint64_t sequence,
                                            std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_broker_cancel_response(handle_, sequence, sink);
  });
}

bool TpResponseBroker::WaitForResponse(std::uint64_t sequence,
                                       TpControlResponse* response,
                                       std::string* error) {
  if (response == nullptr) {
    SetError(error, "TP response output is null");
    return false;
  }
  return Received<GufoTpResponseSink, GufoTpResponse, ToResponse>(
      response, error, [&](GufoTpResponseSink accept, GufoTpSink sink) {
        return gufo_tp_broker_wait_for_response(handle_, sequence, accept,
                                                sink);
      });
}

void TpResponseBroker::FailAll(std::string reason) {
  gufo_tp_broker_fail_all(handle_, Text(reason));
}

std::string TpResponseBroker::Failure() const {
  std::string failure;
  (void)gufo_tp_broker_failure(handle_, TpErrorSink(&failure));
  return failure;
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

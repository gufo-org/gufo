#include "src/serving/text/tp_control.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using gufo::server::TpControlChannel;
using gufo::server::TpControlCommand;
using gufo::server::TpControlCommandKind;
using gufo::server::TpControlConfig;
using gufo::server::TpControlResponse;
using gufo::server::TpControlResponseKind;
using gufo::server::TpInstructionOp;
using gufo::server::TpResponseBroker;
using gufo::server::ValidateTpControlCommand;
using gufo::server::ValidateTpControlResponse;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

std::uint16_t FreePort() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    std::perror("socket");
    std::exit(1);
  }
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    std::perror("bind");
    ::close(fd);
    std::exit(1);
  }
  socklen_t length = sizeof(address);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
    std::perror("getsockname");
    ::close(fd);
    std::exit(1);
  }
  const auto port = ntohs(address.sin_port);
  ::close(fd);
  return port;
}

void RequireInvalidCommand(const TpControlCommand& command,
                           const std::string& message) {
  std::string error;
  Require(!ValidateTpControlCommand(command, &error) && !error.empty(),
          message);
}

void RequireInvalidResponse(const TpControlResponse& response,
                            const std::string& message) {
  std::string error;
  Require(!ValidateTpControlResponse(response, &error) && !error.empty(),
          message);
}

}  // namespace

int main() {
  const auto port = FreePort();
  std::string client_error;
  std::shared_ptr<TpControlChannel> client;
  std::thread connector([&] {
    client = TpControlChannel::Connect("127.0.0.1", port, &client_error);
  });

  std::string server_error;
  auto server = TpControlChannel::Listen(port, &server_error);
  connector.join();
  Require(server != nullptr, server_error);
  Require(client != nullptr, client_error);

  TpControlConfig rank0{.rank = 0,
                        .world_size = 2,
                        .max_context = 4096,
                        .max_draft_tokens = 7,
                        .use_mtp = true,
                        .auth_token = "test-token",
                        .prefill_chunk_tokens = 512};
  TpControlConfig rank1 = rank0;
  rank1.rank = 1;
  bool server_handshake = false;
  bool client_handshake = false;
  std::thread server_handshake_thread(
      [&] { server_handshake = server->Handshake(rank0, &server_error); });
  std::thread client_handshake_thread(
      [&] { client_handshake = client->Handshake(rank1, &client_error); });
  server_handshake_thread.join();
  client_handshake_thread.join();
  Require(server_handshake, server_error);
  Require(client_handshake, client_error);

  TpControlCommand command{.sequence = 7,
                           .max_tokens = 4,
                           .cache_prompt = true,
                           .cache_prefix_tokens = 2,
                           .prompt_tokens = {10, 11, 12},
                           .client_id = "probe"};
  Require(server->SendCommand(command, &server_error), server_error);
  TpControlCommand received;
  Require(client->ReceiveCommand(&received, &client_error), client_error);
  Require(received.sequence == command.sequence &&
              received.kind == TpControlCommandKind::kSingle &&
              received.max_tokens == command.max_tokens &&
              received.cache_prompt == command.cache_prompt &&
              received.cache_prefix_tokens == command.cache_prefix_tokens &&
              received.prompt_tokens == command.prompt_tokens &&
              received.client_id == command.client_id,
          "TP control command round trip");
  Require(received.prompt_context.empty(),
          "a text-only request carries no prompt context");

  // A request with images carries its prompt context, byte for byte, and a
  // large one (pixels) crosses the channel in one frame.
  {
    TpControlCommand images = command;
    images.sequence = 9;
    images.prompt_context.resize((24U << 20) + 3);
    for (std::size_t index = 0; index < images.prompt_context.size(); ++index) {
      images.prompt_context[index] =
          static_cast<std::uint8_t>(index * 2654435761U >> 13);
    }
    // Larger than a socket buffer, so the receiver must run while it is sent.
    bool sent = false;
    std::thread sender(
        [&] { sent = server->SendCommand(images, &server_error); });
    TpControlCommand got;
    const bool received = client->ReceiveCommand(&got, &client_error);
    sender.join();
    Require(sent, server_error);
    Require(received, client_error);
    Require(got.prompt_context == images.prompt_context &&
                got.prompt_tokens == images.prompt_tokens &&
                got.client_id == images.client_id,
            "TP control request prompt context round trip");
  }

  // A C1 command carries the request's whole sampling configuration: rank 1
  // builds the same sampler for multi-token decoding, bit for bit.
  {
    TpControlCommand sampled = command;
    sampled.sequence = 8;
    sampled.sampling = {.temperature = 0.8F,
                        .top_k = 40,
                        .top_p = 0.9F,
                        .min_p = 0.05F,
                        .min_keep = 2,
                        .seed = 7,
                        .repeat_penalty = 1.1F,
                        .repeat_last_n = 32,
                        .frequency_penalty = 0.2F,
                        .presence_penalty = -0.3F};
    Require(server->SendCommand(sampled, &server_error), server_error);
    TpControlCommand got;
    Require(client->ReceiveCommand(&got, &client_error), client_error);
    const auto& want = sampled.sampling;
    Require(got.sampling.temperature == want.temperature &&
                got.sampling.top_k == want.top_k &&
                got.sampling.top_p == want.top_p &&
                got.sampling.min_p == want.min_p &&
                got.sampling.min_keep == want.min_keep &&
                got.sampling.seed == want.seed &&
                got.sampling.repeat_penalty == want.repeat_penalty &&
                got.sampling.repeat_last_n == want.repeat_last_n &&
                got.sampling.frequency_penalty == want.frequency_penalty &&
                got.sampling.presence_penalty == want.presence_penalty &&
                received.sampling.can_use_unmodified_argmax(),
            "TP C1 command preserves the sampling configuration");
    TpControlCommand invalid = sampled;
    invalid.sampling.top_p = 1.5F;
    std::string why;
    Require(!server->SendCommand(invalid, &why) && !why.empty(),
            "TP C1 command with invalid sampling is refused");
    for (const std::uint32_t count : {0U, 20U}) {
      auto with_logprobs = sampled;
      with_logprobs.sampling.logprobs = count;
      Require(server->SendCommand(with_logprobs, &server_error), server_error);
      TpControlCommand decoded;
      Require(client->ReceiveCommand(&decoded, &client_error), client_error);
      Require(decoded.sampling.logprobs == count,
              "TP request preserves explicit logprobs count");
    }
    invalid = sampled;
    invalid.sampling.logprobs = 21;
    Require(!server->SendCommand(invalid, &why),
            "TP request refuses out-of-range logprobs");
    Require(!got.sampling.logprobs, "TP request preserves absent logprobs");
    Require(!got.constrained, "TP C1 command is unconstrained by default");

    // Rank 1 must know a request is constrained: rank 0 then picks every
    // token itself, so rank 1 neither checks its greedy choice nor decodes
    // multi-token cycles.
    TpControlCommand constrained = command;
    constrained.sequence = 9;
    constrained.constrained = true;
    Require(server->SendCommand(constrained, &server_error), server_error);
    TpControlCommand got_constrained;
    Require(client->ReceiveCommand(&got_constrained, &client_error),
            client_error);
    Require(got_constrained.constrained &&
                got_constrained.sampling.can_use_unmodified_argmax(),
            "TP C1 command carries the constraint flag apart from sampling");
    Require(got_constrained.stop_at_eos && got.stop_at_eos,
            "TP C1 command stops at EOS by default");

    // A raw completion with ignore_eos decodes past EOS; rank 1's multi-token
    // cycles must not stop there either.
    TpControlCommand past_eos = command;
    past_eos.sequence = 10;
    past_eos.constrained = true;
    past_eos.stop_at_eos = false;
    Require(server->SendCommand(past_eos, &server_error), server_error);
    TpControlCommand got_past_eos;
    Require(client->ReceiveCommand(&got_past_eos, &client_error), client_error);
    Require(!got_past_eos.stop_at_eos && got_past_eos.constrained,
            "TP C1 command carries EOS handling beside the constraint flag");
    Require(!got_past_eos.constraint_source,
            "TP C1 command carries no constraint source unless given one");

    // Rank 1 rebuilds a constraint from its source: every field survives.
    TpControlCommand sourced = command;
    sourced.sequence = 11;
    sourced.constrained = true;
    sourced.constraint_source = gufo::server::TpConstraintSource{
        .response_format_json = R"({"type":"json_object"})",
        .response_format_responses = true,
        .tools = {{.name = "lookup",
                   .description = "Look up a city.",
                   .parameters_json = R"({"type":"object"})",
                   .definition_json = R"({"type":"function"})"},
                  {.name = "empty"}},
        .tool_choice = 2,
        .parallel_tool_calls = false,
        .reasoning = true,
        .history_tool_calls = true,
    };
    Require(server->SendCommand(sourced, &server_error), server_error);
    TpControlCommand got_sourced;
    Require(client->ReceiveCommand(&got_sourced, &client_error), client_error);
    Require(got_sourced.constrained &&
                got_sourced.constraint_source == sourced.constraint_source,
            "TP C1 command carries the constraint source exactly");
    Require(!got_sourced.reasoning_budget && !got.reasoning_budget,
            "TP C1 command carries no reasoning budget unless given one");

    // Rank 1 rebuilds a reasoning budget from its token count, with or without
    // a constraint source before it; a zero budget is a budget.
    for (const bool with_source : {false, true}) {
      TpControlCommand budgeted = with_source ? sourced : command;
      budgeted.sequence = with_source ? 13 : 12;
      budgeted.reasoning_budget = with_source ? 0 : 4096;
      Require(server->SendCommand(budgeted, &server_error), server_error);
      TpControlCommand got_budgeted;
      Require(client->ReceiveCommand(&got_budgeted, &client_error),
              client_error);
      Require(got_budgeted.reasoning_budget == budgeted.reasoning_budget &&
                  got_budgeted.constraint_source == budgeted.constraint_source,
              "TP C1 command carries the reasoning budget exactly");
    }
  }

  // An instruction is one model call for rank 1 to execute within the request
  // named by `sequence`. Every argument must survive the round trip exactly,
  // and a negative token must survive by bit pattern for validation to see it.
  const auto round_trip = [&](const TpControlCommand& sent) {
    std::string why;
    Require(ValidateTpControlCommand(sent, &why), why);
    Require(server->SendCommand(sent, &server_error), server_error);
    TpControlCommand got;
    Require(client->ReceiveCommand(&got, &client_error), client_error);
    Require(got.sequence == sent.sequence &&
                got.kind == TpControlCommandKind::kInstruction &&
                got.prompt_tokens.empty() &&
                got.instruction == sent.instruction,
            "TP instruction round trip");
  };
  const TpControlCommand prefill{
      .sequence = command.sequence,
      .kind = TpControlCommandKind::kInstruction,
      .instruction = {.op = TpInstructionOp::kPrefill,
                      .index = 9,
                      .state = 1,
                      .offset = 512,
                      .count = 512,
                      .prompt_size = 2054,
                      .lookahead = 1024}};
  round_trip(prefill);
  round_trip(
      {.sequence = command.sequence,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kAdvance, .index = 10, .token = 248068}});
  round_trip({.sequence = command.sequence,
              .kind = TpControlCommandKind::kInstruction,
              .instruction = {.op = TpInstructionOp::kDecode,
                              .index = 11,
                              .count = 8,
                              .rng = 0x0123456789abcdefULL,
                              .pending = 248067,
                              .drafts = 5}});
  round_trip({.sequence = command.sequence,
              .kind = TpControlCommandKind::kInstruction,
              .instruction = {.op = TpInstructionOp::kEnd,
                              .index = 12,
                              .count = 3,
                              .digest = 0xfedcba9876543210ULL}});
  // A reset is the one call the continuation cache can make between requests.
  round_trip(
      {.sequence = 0,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kInvalidate, .index = 13, .state = 0}});

  // The component cache works on slots on its own schedule, within a request
  // or between requests.
  for (const std::uint64_t sequence : {std::uint64_t{0}, command.sequence}) {
    for (const auto op :
         {TpInstructionOp::kBeginRestore, TpInstructionOp::kValidate}) {
      round_trip({.sequence = sequence,
                  .kind = TpControlCommandKind::kInstruction,
                  .instruction = {.op = op,
                                  .index = 14,
                                  .state = 3,
                                  .positions = {{1, 2048}, {2, 0}}}});
    }
    round_trip({.sequence = sequence,
                .kind = TpControlCommandKind::kInstruction,
                .instruction = {.op = TpInstructionOp::kReconcile,
                                .index = 15,
                                .state = 3,
                                .first = 2048}});
    round_trip({.sequence = sequence,
                .kind = TpControlCommandKind::kInstruction,
                .instruction = {.op = TpInstructionOp::kStash,
                                .index = 15,
                                .state = 3,
                                .component = 2,
                                .is_private = 1,
                                .first = 16,
                                .end = 32,
                                .key = 0x0123456789abcdefULL}});
    round_trip({.sequence = sequence,
                .kind = TpControlCommandKind::kInstruction,
                .instruction = {.op = TpInstructionOp::kLoadStashed,
                                .index = 16,
                                .state = 2,
                                .component = 3,
                                .first = 256,
                                .end = 384,
                                .key = 0x0123456789abcdefULL,
                                .key_first = 64}});
  }
  round_trip(
      {.sequence = command.sequence,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kReuse, .index = 16, .prompt_size = 2048}});
  round_trip(
      {.sequence = command.sequence,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {.op = TpInstructionOp::kCancelPrepare, .index = 17}});
  // A batched advance belongs to its members' requests, so it carries
  // sequence 0 and names each member's request, state and token.
  const TpControlCommand batch{
      .sequence = 0,
      .kind = TpControlCommandKind::kInstruction,
      .instruction = {
          .op = TpInstructionOp::kAdvanceBatch,
          .index = 18,
          .batch = {
              {.sequence = command.sequence, .state = 2, .token = 248068},
              {.sequence = command.sequence + 1, .state = 0, .token = 11},
              {.sequence = command.sequence + 2, .state = 7, .token = 0}}}};
  round_trip(batch);
  // A batched multi-token decode names each member's request, state, budget
  // and draw state, and carries rank 0's draft plan plus one.
  const TpControlCommand decode_batch{
      .sequence = 0,
      .kind = TpControlCommandKind::kInstruction,
      .instruction = {
          .op = TpInstructionOp::kDecodeBatch,
          .index = 18,
          .batch = {{.sequence = command.sequence,
                     .state = 2,
                     .count = 8,
                     .rng = 0x0123456789abcdefULL,
                     .pending = 248068},
                    {.sequence = command.sequence + 1, .state = 0, .count = 1}},
          .batch_drafts = 4}};
  round_trip(decode_batch);
  // Without a shared plan, each member carries its own draft count instead.
  auto member_plans = decode_batch;
  member_plans.instruction.batch_drafts = 0;
  member_plans.instruction.batch[0].drafts = 3;
  round_trip(member_plans);
  // Binding a state to its request's prompt context belongs to the request;
  // releasing it can happen between requests.
  round_trip(
      {.sequence = command.sequence,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kPromptContext, .index = 19, .state = 3}});
  round_trip(
      {.sequence = 0,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kPromptContext, .index = 20, .state = 3}});
  const TpControlResponse ack{.instruction_index = 17,
                              .sequence = command.sequence,
                              .error = "restore failed",
                              .kind = TpControlResponseKind::kInstruction};
  Require(client->SendResponse(ack, &client_error), client_error);
  TpControlResponse got_ack;
  Require(server->ReceiveResponse(&got_ack, &server_error), server_error);
  Require(got_ack.kind == ack.kind && got_ack.sequence == ack.sequence &&
              got_ack.instruction_index == ack.instruction_index &&
              got_ack.error == ack.error,
          "cache acknowledgement round trip");

  // A malformed instruction must be refused by the validator and on the wire,
  // because the wire is the path a peer exercises.
  const auto refuses = [&](const std::string& what,
                           const TpControlCommand& bad) {
    std::string why;
    Require(
        !ValidateTpControlCommand(bad, &why) && !why.empty(),
        "TP instruction validation must refuse " + what + ", but said: " + why);
    std::string send_why;
    Require(
        !server->SendCommand(bad, &send_why) && !send_why.empty(),
        "TP instruction send must refuse " + what + ", but said: " + send_why);
  };
  const auto with = [&](auto change) {
    TpControlCommand bad = prefill;
    change(bad);
    return bad;
  };
  // Fields that belong to the request, not to one of its calls.
  refuses("a prompt", with([](auto& bad) { bad.prompt_tokens = {10, 11}; }));
  refuses("a token budget", with([](auto& bad) { bad.max_tokens = 4; }));
  refuses("a cache request", with([](auto& bad) { bad.cache_prompt = true; }));
  refuses("a cache prefix",
          with([](auto& bad) { bad.cache_prefix_tokens = 2; }));
  refuses("a client id", with([](auto& bad) { bad.client_id = "probe"; }));
  refuses("a prompt context",
          with([](auto& bad) { bad.prompt_context = {1, 2, 3}; }));
  refuses("a prompt-context binding with a token", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kPromptContext,
                               .token = 4};
          }));
  refuses("a sampling configuration",
          with([](auto& bad) { bad.sampling.temperature = 0.5F; }));
  refuses("logprobs on an instruction",
          with([](auto& bad) { bad.sampling.logprobs = 0; }));
  refuses("a draw state outside a decode",
          with([](auto& bad) { bad.instruction.rng = 1; }));
  refuses("a pending draw outside a decode",
          with([](auto& bad) { bad.instruction.pending = 3; }));
  refuses("a draft count outside a decode",
          with([](auto& bad) { bad.instruction.drafts = 1; }));
  // Arguments that do not fit the operation.
  refuses("an empty prefill",
          with([](auto& bad) { bad.instruction.count = 0; }));
  refuses("a prefill past its prompt",
          with([](auto& bad) { bad.instruction.prompt_size = 512; }));
  refuses("a prefill carrying a token",
          with([](auto& bad) { bad.instruction.token = 5; }));
  refuses("a negative token", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kAdvance, .token = -7};
          }));
  refuses("a one-token decode", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kDecode, .count = 1};
          }));
  refuses("a stash without a key", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kStash, .end = 4};
          }));
  refuses("a key outside a stash",
          with([](auto& bad) { bad.instruction.key = 1; }));
  refuses(
      "an entry row outside a load", with([](auto& bad) {
        bad.instruction = {
            .op = TpInstructionOp::kStash, .end = 4, .key = 1, .key_first = 2};
      }));
  refuses("an empty load", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kLoadStashed,
                               .first = 4,
                               .end = 4,
                               .key = 1};
          }));
  refuses(
      "an unknown stash kind", with([](auto& bad) {
        bad.instruction = {
            .op = TpInstructionOp::kStash, .is_private = 2, .end = 4, .key = 1};
      }));
  refuses("a component outside a copy",
          with([](auto& bad) { bad.instruction.component = 1; }));
  refuses("a row range outside a copy",
          with([](auto& bad) { bad.instruction.end = 1; }));
  refuses("positions outside a restore",
          with([](auto& bad) { bad.instruction.positions = {{1, 1}}; }));
  refuses("a restore without positions", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kBeginRestore};
          }));
  refuses("a validation without positions", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kValidate};
          }));
  refuses("a missing operation", with([](auto& bad) { bad.instruction = {}; }));
  refuses("a model call outside a request",
          with([](auto& bad) { bad.sequence = 0; }));
  const auto with_batch = [&](auto change) {
    TpControlCommand bad = batch;
    change(bad);
    return bad;
  };
  refuses("a one-member batch",
          with_batch([](auto& bad) { bad.instruction.batch.resize(1); }));
  refuses("a batch of nine", with_batch([](auto& bad) {
            bad.instruction.batch.clear();
            for (std::uint32_t state = 0; state < 9; ++state) {
              bad.instruction.batch.push_back(
                  {.sequence = 1, .state = state, .token = 1});
            }
          }));
  refuses("a batch advancing one state twice", with_batch([](auto& bad) {
            bad.instruction.batch[1].state = bad.instruction.batch[0].state;
          }));
  refuses("a batch member without a request",
          with_batch([](auto& bad) { bad.instruction.batch[1].sequence = 0; }));
  refuses("a batch member with a negative token",
          with_batch([](auto& bad) { bad.instruction.batch[2].token = -1; }));
  refuses("a batch sent for one request",
          with_batch([&](auto& bad) { bad.sequence = command.sequence; }));
  refuses("a batch carrying a token",
          with_batch([](auto& bad) { bad.instruction.token = 3; }));
  const auto with_decode_batch = [&](auto change) {
    TpControlCommand bad = decode_batch;
    change(bad);
    return bad;
  };
  refuses("a decode batch serving one request twice",
          with_decode_batch([](auto& bad) {
            bad.instruction.batch[1].sequence =
                bad.instruction.batch[0].sequence;
          }));
  refuses(
      "a decode batch member without a budget",
      with_decode_batch([](auto& bad) { bad.instruction.batch[1].count = 0; }));
  refuses(
      "a decode batch member with a token",
      with_decode_batch([](auto& bad) { bad.instruction.batch[0].token = 5; }));
  refuses("a decode batch member with an invalid pending draw",
          with_decode_batch(
              [](auto& bad) { bad.instruction.batch[0].pending = -2; }));
  refuses("a batched advance member with a draw state",
          with_batch([](auto& bad) { bad.instruction.batch[0].rng = 9; }));
  refuses("a batched advance member with a budget",
          with_batch([](auto& bad) { bad.instruction.batch[0].count = 2; }));
  refuses("a draft plan outside a decode batch",
          with_batch([](auto& bad) { bad.instruction.batch_drafts = 2; }));
  refuses("a batched advance member with a draft count",
          with_batch([](auto& bad) { bad.instruction.batch[0].drafts = 1; }));
  refuses("a member draft count beside a shared plan",
          with_decode_batch(
              [](auto& bad) { bad.instruction.batch[0].drafts = 2; }));
  refuses("members on a single advance", with([&](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kAdvance,
                               .token = 1,
                               .batch = batch.instruction.batch};
          }));
  {
    TpControlCommand bad = command;
    bad.instruction = {.op = TpInstructionOp::kAdvance, .token = 1};
    refuses("an instruction on a request command", bad);
  }
  refuses("a lookahead on an advance", with([](auto& bad) {
            bad.instruction = {
                .op = TpInstructionOp::kAdvance, .token = 1, .lookahead = 1};
          }));

  TpControlResponse response{.sequence = received.sequence,
                             .tokens = {20, 21},
                             .draft_tokens = 3,
                             .draft_accepted_tokens = 2,
                             .cached_prompt_tokens = 2,
                             .cache_snapshot_bytes = 4096,
                             .error = {}};
  Require(client->SendResponse(response, &client_error), client_error);
  TpControlResponse received_response;
  Require(server->ReceiveResponse(&received_response, &server_error),
          server_error);
  Require(received_response.sequence == response.sequence &&
              received_response.kind == TpControlResponseKind::kSingle &&
              received_response.tokens == response.tokens &&
              received_response.draft_tokens == response.draft_tokens &&
              received_response.draft_accepted_tokens ==
                  response.draft_accepted_tokens &&
              received_response.cached_prompt_tokens ==
                  response.cached_prompt_tokens &&
              received_response.cache_snapshot_bytes ==
                  response.cache_snapshot_bytes,
          "TP control response round trip");

  TpControlCommand zero_scope_command{
      .sequence = 0,
      .max_tokens = 1,
      .cache_prompt = false,
      .cache_prefix_tokens = 0,
      .prompt_tokens = {13},
      .client_id = "zero-scope",
  };
  TpControlCommand received_zero_scope;
  Require(server->SendCommand(zero_scope_command, &server_error), server_error);
  Require(client->ReceiveCommand(&received_zero_scope, &client_error),
          client_error);
  Require(received_zero_scope.sequence == 0,
          "TP control preserves a zero operation scope");
  const TpControlResponse zero_scope_response{
      .sequence = 0, .tokens = {14}, .error = {}};
  TpControlResponse received_zero_scope_response;
  Require(client->SendResponse(zero_scope_response, &client_error),
          client_error);
  Require(server->ReceiveResponse(&received_zero_scope_response, &server_error),
          server_error);
  Require(
      received_zero_scope_response.sequence == 0 &&
          received_zero_scope_response.kind == TpControlResponseKind::kSingle,
      "TP control response preserves a zero operation scope");

  // A request carries a prompt it can prefill, a budget, a cache request
  // within its prompt and a bounded client id.
  const auto invalid_request = [&](const std::string& what, auto change) {
    TpControlCommand bad = command;
    change(bad);
    RequireInvalidCommand(bad, "TP control refuses a request with " + what);
  };
  invalid_request("no token budget", [](auto& bad) { bad.max_tokens = 0; });
  invalid_request("an empty prompt", [](auto& bad) { bad.prompt_tokens = {}; });
  invalid_request("a negative prompt token",
                  [](auto& bad) { bad.prompt_tokens[1] = -1; });
  invalid_request("a cache prefix past its prompt",
                  [](auto& bad) { bad.cache_prefix_tokens = 4; });
  invalid_request("an oversized client id",
                  [](auto& bad) { bad.client_id.assign(4097, 'x'); });
  {
    TpControlCommand too_long = command;
    too_long.sequence = 19;
    too_long.prompt_tokens.assign(rank0.max_context + 1, 1);
    server_error.clear();
    Require(!server->SendCommand(too_long, &server_error) &&
                server_error.find("negotiated context") != std::string::npos,
            "TP control refuses a prompt longer than the negotiated context");
  }

  // A response carries only its kind's fields.
  RequireInvalidResponse({.sequence = 7,
                          .tokens = {1},
                          .kind = TpControlResponseKind::kInstruction},
                         "TP control refuses a cache acknowledgement with "
                         "tokens");
  RequireInvalidResponse(
      {.instruction_index = 3, .sequence = 7, .tokens = {1}},
      "TP control refuses a final response with an instruction index");

  // Both ranks must agree on every shape the instruction stream depends on.
  const auto refuses_mismatch = [&](const std::string& what, auto change) {
    const auto mismatch_port = FreePort();
    std::shared_ptr<TpControlChannel> mismatch_client;
    std::thread mismatch_connector([&] {
      mismatch_client =
          TpControlChannel::Connect("127.0.0.1", mismatch_port, &client_error);
    });
    auto mismatch_server =
        TpControlChannel::Listen(mismatch_port, &server_error);
    mismatch_connector.join();
    Require(mismatch_server != nullptr && mismatch_client != nullptr,
            "TP control mismatch pair connects");
    TpControlConfig mismatch_rank0 = rank0;
    TpControlConfig mismatch_rank1 = rank1;
    change(mismatch_rank1);
    bool mismatch_server_handshake = false;
    bool mismatch_client_handshake = false;
    std::thread mismatch_server_thread([&] {
      mismatch_server_handshake =
          mismatch_server->Handshake(mismatch_rank0, &server_error);
    });
    std::thread mismatch_client_thread([&] {
      mismatch_client_handshake =
          mismatch_client->Handshake(mismatch_rank1, &client_error);
    });
    mismatch_server_thread.join();
    mismatch_client_thread.join();
    Require(!mismatch_server_handshake && !mismatch_client_handshake,
            "TP control rejects a " + what + " mismatch");
    // Both ranks name the setting, so either log tells the operator what to
    // change.
    Require(server_error.find(what) != std::string::npos &&
                client_error.find(what) != std::string::npos,
            "TP control names the " + what + " mismatch: " + server_error +
                " / " + client_error);
  };
  refuses_mismatch("draft tokens", [](TpControlConfig& config) {
    config.max_draft_tokens = 3;
  });
  refuses_mismatch("sessions",
                   [](TpControlConfig& config) { config.sessions = 4; });
  refuses_mismatch("vision",
                   [](TpControlConfig& config) { config.vision = true; });
  refuses_mismatch("YaRN", [](TpControlConfig& config) { config.yarn = true; });
  refuses_mismatch("context",
                   [](TpControlConfig& config) { config.max_context = 8192; });
  refuses_mismatch("control token", [](TpControlConfig& config) {
    config.auth_token = "other-token";
  });

  // Rank 0 accepts whoever connects first, so its hello must not carry the
  // token: a stranger reads the hello, sends nothing and learns nothing.
  {
    const auto stranger_port = FreePort();
    std::thread stranger([&] {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      sockaddr_in address{};
      address.sin_family = AF_INET;
      address.sin_port = htons(stranger_port);
      address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      for (int attempt = 0; attempt < 200; ++attempt) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&address),
                      sizeof(address)) == 0) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      std::string received;
      char buffer[4096];
      // The hello is one frame: header and payload well under one buffer.
      timeval timeout{.tv_sec = 2, .tv_usec = 0};
      (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                         sizeof(timeout));
      const auto bytes = ::recv(fd, buffer, sizeof(buffer), 0);
      if (bytes > 0) {
        received.assign(buffer, static_cast<std::size_t>(bytes));
      }
      ::close(fd);
      Require(!received.empty(), "TP control stranger reads rank 0's hello");
      Require(received.find(rank0.auth_token) == std::string::npos,
              "TP control hello does not carry the control token");
    });
    auto stranger_server =
        TpControlChannel::Listen(stranger_port, &server_error);
    Require(stranger_server != nullptr, "TP control accepts the stranger");
    Require(!stranger_server->Handshake(rank0, &server_error),
            "TP control refuses a peer that never proves the token");
    stranger.join();
  }

  const auto broker_port = FreePort();
  std::shared_ptr<TpControlChannel> broker_client;
  std::thread broker_connector([&] {
    broker_client =
        TpControlChannel::Connect("127.0.0.1", broker_port, &client_error);
  });
  auto broker_server = TpControlChannel::Listen(broker_port, &server_error);
  broker_connector.join();
  Require(broker_server != nullptr && broker_client != nullptr,
          "TP broker pair connects");
  bool broker_server_handshake = false;
  bool broker_client_handshake = false;
  std::thread broker_server_thread([&] {
    broker_server_handshake = broker_server->Handshake(rank0, &server_error);
  });
  std::thread broker_client_thread([&] {
    broker_client_handshake = broker_client->Handshake(rank1, &client_error);
  });
  broker_server_thread.join();
  broker_client_thread.join();
  Require(broker_server_handshake && broker_client_handshake,
          "TP broker pair handshakes");

  TpResponseBroker broker(broker_server, 3);
  Require(broker.RegisterPendingResponse(7, &server_error), server_error);
  Require(broker.RegisterPendingResponse(9, &server_error), server_error);
  Require(broker.RegisterPendingResponse(11, &server_error), server_error);

  TpControlCommand broker_command{.sequence = 11,
                                  .max_tokens = 1,
                                  .cache_prompt = false,
                                  .cache_prefix_tokens = 0,
                                  .prompt_tokens = {42},
                                  .client_id = "broker-command"};
  TpControlCommand received_command;
  bool command_received = false;
  std::thread command_thread([&] {
    command_received =
        broker_client->ReceiveCommand(&received_command, &client_error);
  });
  const bool command_sent =
      broker_server->SendCommand(broker_command, &server_error);
  command_thread.join();
  Require(command_sent && command_received &&
              received_command.sequence == broker_command.sequence,
          "TP broker permits full-duplex command sending");

  bool responses_sent = false;
  std::thread response_thread([&] {
    const TpControlResponse nine{.sequence = 9, .tokens = {19}};
    const TpControlResponse seven{.sequence = 7, .tokens = {17}};
    const TpControlResponse eleven{.sequence = 11, .tokens = {11}};
    responses_sent = broker_client->SendResponse(nine, &client_error) &&
                     broker_client->SendResponse(seven, &client_error) &&
                     broker_client->SendResponse(eleven, &client_error);
  });
  TpControlResponse seven_response;
  TpControlResponse nine_response;
  TpControlResponse eleven_response;
  const bool seven_ready =
      broker.WaitForResponse(7, &seven_response, &server_error);
  const bool nine_ready =
      broker.WaitForResponse(9, &nine_response, &server_error);
  const bool eleven_ready =
      broker.WaitForResponse(11, &eleven_response, &server_error);
  response_thread.join();
  Require(responses_sent && seven_ready && nine_ready && eleven_ready &&
              seven_response.tokens == std::vector<std::int32_t>{17} &&
              nine_response.tokens == std::vector<std::int32_t>{19} &&
              eleven_response.tokens == std::vector<std::int32_t>{11},
          "TP broker routes out-of-order responses by sequence");
  Require(broker.Failure().empty(), "a working TP broker reports no failure");

  Require(broker.RegisterPendingResponse(12, &server_error), server_error);
  const TpControlResponse unexpected{.sequence = 13, .tokens = {130}};
  Require(broker_client->SendResponse(unexpected, &client_error), client_error);
  TpControlResponse ignored;
  Require(!broker.WaitForResponse(12, &ignored, &server_error) &&
              server_error.find("unknown or duplicate") != std::string::npos,
          "TP broker fails closed on an unknown response");
  Require(!broker.RegisterPendingResponse(14, &server_error),
          "TP broker rejects registrations after poisoning");
  Require(broker.Failure().find("unknown or duplicate") != std::string::npos,
          "a poisoned TP broker reports why");

  const auto interrupt_port = FreePort();
  std::shared_ptr<TpControlChannel> interrupt_client;
  std::thread interrupt_connector([&] {
    interrupt_client =
        TpControlChannel::Connect("127.0.0.1", interrupt_port, &client_error);
  });
  auto interrupt_server =
      TpControlChannel::Listen(interrupt_port, &server_error);
  interrupt_connector.join();
  Require(interrupt_server != nullptr && interrupt_client != nullptr,
          "TP interrupt pair connects");
  bool interrupt_server_handshake = false;
  bool interrupt_client_handshake = false;
  std::thread interrupt_server_thread([&] {
    interrupt_server_handshake =
        interrupt_server->Handshake(rank0, &server_error);
  });
  std::thread interrupt_client_thread([&] {
    interrupt_client_handshake =
        interrupt_client->Handshake(rank1, &client_error);
  });
  interrupt_server_thread.join();
  interrupt_client_thread.join();
  Require(interrupt_server_handshake && interrupt_client_handshake,
          "TP interrupt pair handshakes");

  TpResponseBroker interrupt_broker(interrupt_server, 1);
  Require(interrupt_broker.RegisterPendingResponse(21, &server_error),
          server_error);
  bool interrupt_wait_returned = false;
  bool interrupt_wait_ok = false;
  std::string interrupt_wait_error;
  std::thread interrupt_waiter([&] {
    TpControlResponse response;
    interrupt_wait_ok =
        interrupt_broker.WaitForResponse(21, &response, &interrupt_wait_error);
    interrupt_wait_returned = true;
  });
  interrupt_broker.FailAll("test response reader interruption");
  interrupt_waiter.join();
  Require(interrupt_wait_returned && !interrupt_wait_ok &&
              interrupt_wait_error.find("test response reader interruption") !=
                  std::string::npos,
          "TP broker failure wakes a blocked response waiter");

  // An idle pair must outlive its I/O timeout: after the handshake the worker
  // waits for its next command, and rank 0's broker for its next response, for
  // as long as the server is idle. A short timeout stands in for the
  // production default, which used to end an idle pair after 24 hours.
  constexpr std::chrono::milliseconds kShortIoTimeout{300};
  const auto idle_port = FreePort();
  std::shared_ptr<TpControlChannel> idle_client;
  std::thread idle_connector([&] {
    idle_client = TpControlChannel::Connect("127.0.0.1", idle_port,
                                            &client_error, kShortIoTimeout);
  });
  auto idle_server =
      TpControlChannel::Listen(idle_port, &server_error, kShortIoTimeout);
  idle_connector.join();
  Require(idle_server != nullptr && idle_client != nullptr,
          "TP idle pair connects");
  bool idle_server_handshake = false;
  bool idle_client_handshake = false;
  std::thread idle_server_thread([&] {
    idle_server_handshake = idle_server->Handshake(rank0, &server_error);
  });
  std::thread idle_client_thread([&] {
    idle_client_handshake = idle_client->Handshake(rank1, &client_error);
  });
  idle_server_thread.join();
  idle_client_thread.join();
  Require(idle_server_handshake && idle_client_handshake,
          "TP idle pair handshakes");

  bool idle_command_received = false;
  TpControlCommand idle_command;
  std::string idle_error;
  std::thread idle_worker([&] {
    idle_command_received =
        idle_client->ReceiveCommand(&idle_command, &idle_error);
  });
  std::this_thread::sleep_for(kShortIoTimeout * 4);
  Require(idle_server->SendCommand(command, &server_error), server_error);
  idle_worker.join();
  Require(idle_command_received && idle_command.sequence == command.sequence,
          "TP worker survives an idle wait longer than its I/O timeout: " +
              idle_error);

  TpResponseBroker idle_broker(idle_server, 1);
  Require(idle_broker.RegisterPendingResponse(command.sequence, &server_error),
          server_error);
  std::this_thread::sleep_for(kShortIoTimeout * 4);
  const TpControlResponse idle_response{.sequence = command.sequence,
                                        .tokens = {20, 21}};
  Require(idle_client->SendResponse(idle_response, &client_error),
          client_error);
  TpControlResponse idle_received;
  Require(idle_broker.WaitForResponse(command.sequence, &idle_received,
                                      &server_error),
          "TP broker survives an idle wait longer than its I/O timeout: " +
              server_error);
  Require(idle_received.tokens == idle_response.tokens,
          "TP broker delivers the response that arrived after the idle wait");
  Require(idle_broker.Failure().empty(), "an idle TP pair is not a lost peer");

  // Rank 1 going away is noticed without any request in flight, so rank 0 can
  // exit rather than fail every later request.
  idle_client.reset();
  const auto lost_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (idle_broker.Failure().empty() &&
         std::chrono::steady_clock::now() < lost_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  Require(idle_broker.Failure().find("receive failed") != std::string::npos,
          "an idle TP broker reports a lost peer: " + idle_broker.Failure());

  // The ranks pair, then each loads its model for about a minute before the
  // handshake. A peer that sends its hello first is not a lost peer: the hello
  // stays queued for the handshake.
  const auto load_port = FreePort();
  std::shared_ptr<TpControlChannel> loading_worker;
  std::thread load_connector([&] {
    loading_worker =
        TpControlChannel::Connect("127.0.0.1", load_port, &client_error);
  });
  auto loaded_server = TpControlChannel::Listen(load_port, &server_error);
  load_connector.join();
  Require(loaded_server != nullptr && loading_worker != nullptr,
          "TP loading pair connects");
  std::atomic<bool> worker_saw_loss{false};
  loading_worker->WatchPeerUntilHandshake(
      [&](const std::string&) { worker_saw_loss.store(true); });
  bool loaded_server_handshake = false;
  std::thread loaded_server_thread([&] {
    loaded_server_handshake = loaded_server->Handshake(rank0, &server_error);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  Require(!worker_saw_loss.load(),
          "a peer hello during the load is not a lost peer");
  Require(loading_worker->Handshake(rank1, &client_error), client_error);
  loaded_server_thread.join();
  Require(loaded_server_handshake && !worker_saw_loss.load(),
          "TP pair handshakes after a watched load");

  // Rank 0 exiting while rank 1 loads is reported at once, not after the
  // load at the handshake, so rank 1 can restart into rank 0's next pairing.
  const auto lost_port = FreePort();
  std::shared_ptr<TpControlChannel> orphan_worker;
  std::thread lost_connector([&] {
    orphan_worker =
        TpControlChannel::Connect("127.0.0.1", lost_port, &client_error);
  });
  auto exiting_server = TpControlChannel::Listen(lost_port, &server_error);
  lost_connector.join();
  Require(exiting_server != nullptr && orphan_worker != nullptr,
          "TP orphan pair connects");
  std::mutex loss_mutex;
  std::string loss_reason;
  std::atomic<int> loss_reports{0};
  orphan_worker->WatchPeerUntilHandshake([&](std::string reason) {
    const std::lock_guard<std::mutex> lock(loss_mutex);
    loss_reason = std::move(reason);
    loss_reports.fetch_add(1);
  });
  exiting_server.reset();
  const auto orphan_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (loss_reports.load() == 0 &&
         std::chrono::steady_clock::now() < orphan_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  {
    const std::lock_guard<std::mutex> lock(loss_mutex);
    Require(loss_reports.load() == 1 &&
                loss_reason.find("closed the channel before the handshake") !=
                    std::string::npos,
            "a peer lost during the load is reported once: " + loss_reason);
  }
  orphan_worker.reset();

  // A watch the handshake already ended stays silent when the pair ends.
  const auto ended_port = FreePort();
  std::shared_ptr<TpControlChannel> ended_worker;
  std::thread ended_connector([&] {
    ended_worker =
        TpControlChannel::Connect("127.0.0.1", ended_port, &client_error);
  });
  auto ended_server = TpControlChannel::Listen(ended_port, &server_error);
  ended_connector.join();
  Require(ended_server != nullptr && ended_worker != nullptr,
          "TP ended pair connects");
  std::atomic<bool> ended_saw_loss{false};
  ended_worker->WatchPeerUntilHandshake(
      [&](const std::string&) { ended_saw_loss.store(true); });
  bool ended_server_handshake = false;
  std::thread ended_server_thread([&] {
    ended_server_handshake = ended_server->Handshake(rank0, &server_error);
  });
  Require(ended_worker->Handshake(rank1, &client_error), client_error);
  ended_server_thread.join();
  Require(ended_server_handshake, server_error);
  ended_server.reset();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  Require(!ended_saw_loss.load(),
          "the handshake ends the watch; later losses go to the worker loop");

  Require(server->port() == port && client->port() == port,
          "TP control service port");

  std::puts(
      "PASS: TP control handshake, requests, instructions, and broker "
      "routing");
  return 0;
}

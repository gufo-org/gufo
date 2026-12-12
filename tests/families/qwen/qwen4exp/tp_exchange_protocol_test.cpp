// The TP=2 RDMA exchange sequence without a device: completions in the
// orders a reliable-connected queue pair may deliver them, held early
// messages, identity and size checks, the peer's abort, and the immediates
// both ranks derive.

#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_protocol.hpp"

#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

using gufo::models::qwen4exp::distributed::ExchangeSequence;
using gufo::models::qwen4exp::distributed::ExpectedMessage;
using gufo::models::qwen4exp::distributed::HostImmediate;
using gufo::models::qwen4exp::distributed::kAbortImmediate;
using gufo::models::qwen4exp::distributed::kGenericReceive;
using gufo::models::qwen4exp::distributed::kReceiveTag;
using gufo::models::qwen4exp::distributed::kSendTag;
using gufo::models::qwen4exp::distributed::Placement;
using gufo::models::qwen4exp::distributed::WindowImmediate;
using gufo::platform::rdma::Completion;
using gufo::platform::rdma::CompletionKind;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

Completion Sent(std::uint64_t operation, CompletionKind kind) {
  Completion completion;
  completion.id = kSendTag | operation;
  completion.kind = kind;
  return completion;
}

Completion WindowMessage(std::uint64_t operation, std::uint32_t immediate,
                         std::uint32_t bytes) {
  Completion completion;
  completion.id = kReceiveTag | operation;
  completion.receive = true;
  completion.kind = CompletionKind::kReceive;
  completion.bytes = bytes;
  completion.immediate = immediate;
  return completion;
}

Completion HostWrite(std::uint64_t operation) {
  Completion completion;
  completion.id = kGenericReceive;
  completion.receive = true;
  completion.kind = CompletionKind::kReceiveWrite;
  completion.immediate = HostImmediate(operation);
  return completion;
}

Completion Abort(std::uint64_t id) {
  Completion completion;
  completion.id = id;
  completion.receive = true;
  completion.kind = CompletionKind::kReceive;
  completion.immediate = kAbortImmediate;
  return completion;
}

bool Take(ExchangeSequence& sequence, const Completion& completion,
          bool* repost = nullptr, std::string* error = nullptr) {
  bool ignored = false;
  return sequence.Take(completion, repost != nullptr ? repost : &ignored,
                       error);
}

ExpectedMessage Window(std::uint64_t scope, std::uint64_t operation,
                       std::uint32_t bytes) {
  return {.immediate = WindowImmediate(scope, operation), .length = bytes};
}

void ImmediatesAreDistinctFromAbort() {
  std::set<std::uint32_t> seen;
  for (std::uint64_t scope = 0; scope < 64; ++scope) {
    for (std::uint64_t operation = 0; operation < 256; ++operation) {
      const std::uint32_t immediate = WindowImmediate(scope, operation);
      Require((immediate & 0x8000'0000U) == 0, "window immediate top bit");
      Require(immediate == WindowImmediate(scope, operation),
              "window immediate is not deterministic");
      seen.insert(immediate);
    }
  }
  Require(seen.size() > 64 * 256 - 8, "window immediates collide often");
  Require((HostImmediate(~0ULL) & 0x8000'0000U) == 0, "host immediate top bit");
  Require((kAbortImmediate & 0x8000'0000U) != 0, "abort lacks the top bit");
}

void WindowsInOrder() {
  ExchangeSequence sequence(Placement::kWindowSend);
  constexpr std::uint64_t kScope = 7;
  for (std::uint64_t operation = 0; operation < 4; ++operation) {
    std::string error;
    Require(sequence.Begin(operation, Window(kScope, operation, 64), &error),
            error);
    Require(!sequence.done(), "an exchange finished before its message");
    Require(Take(sequence, Sent(operation, CompletionKind::kSend)),
            "own send rejected");
    Require(
        Take(sequence,
             WindowMessage(operation, WindowImmediate(kScope, operation), 64)),
        "peer message rejected");
    Require(sequence.done(), "an exchange did not finish");
  }
}

void WindowSendLagsAndPeerRunsAhead() {
  ExchangeSequence sequence(Placement::kWindowSend);
  constexpr std::uint64_t kScope = 3;
  std::string error;
  Require(sequence.Begin(0, Window(kScope, 0, 32), &error), error);
  // The peer's message for 0 and 1 arrive before this rank's send of 0
  // completes; exchange 0 is done without it.
  Require(Take(sequence, WindowMessage(0, WindowImmediate(kScope, 0), 32)),
          "message 0");
  Require(Take(sequence, WindowMessage(1, WindowImmediate(kScope, 1), 96)),
          "early message 1");
  Require(sequence.done(), "exchange 0 waits on its own send");
  Require(sequence.Begin(1, Window(kScope, 1, 96), &error), error);
  Require(!sequence.done(), "exchange 1 needs send 0");
  Require(Take(sequence, Sent(0, CompletionKind::kSend)), "late send 0");
  Require(sequence.done(), "held message 1 was lost");
  Require(sequence.sends_done() == 1, "sends counted wrong");
}

void WindowEarlyMessageIsChecked() {
  ExchangeSequence sequence(Placement::kWindowSend);
  std::string error;
  Require(sequence.Begin(0, Window(1, 0, 32), &error), error);
  Require(Take(sequence, WindowMessage(1, WindowImmediate(2, 1), 32)),
          "an early message is held unchecked");
  Require(!sequence.Begin(1, Window(1, 1, 32), &error),
          "an early message of another scope was accepted");
  Require(error.find("identity") != std::string::npos, error);
}

void WindowRejectsWrongIdentitySizeAndOrder() {
  std::string error;
  ExchangeSequence wrong_scope(Placement::kWindowSend);
  Require(wrong_scope.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(wrong_scope, WindowMessage(0, WindowImmediate(6, 0), 64),
                nullptr, &error),
          "another scope's message was accepted");
  ExchangeSequence wrong_size(Placement::kWindowSend);
  Require(wrong_size.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(wrong_size, WindowMessage(0, WindowImmediate(5, 0), 32),
                nullptr, &error),
          "a short message was accepted");
  ExchangeSequence too_early(Placement::kWindowSend);
  Require(too_early.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(too_early, WindowMessage(2, WindowImmediate(5, 2), 64), nullptr,
                &error),
          "a message two exchanges ahead was accepted");
  ExchangeSequence twice(Placement::kWindowSend);
  Require(twice.Begin(0, Window(5, 0, 64), &error), error);
  Require(Take(twice, WindowMessage(1, WindowImmediate(5, 1), 64)), "early");
  Require(!Take(twice, WindowMessage(1, WindowImmediate(5, 1), 64), nullptr,
                &error),
          "a second early message was accepted");
  ExchangeSequence send_order(Placement::kWindowSend);
  Require(send_order.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(send_order, Sent(1, CompletionKind::kSend), nullptr, &error),
          "a send completed out of order");
  ExchangeSequence write_kind(Placement::kWindowSend);
  Require(write_kind.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(write_kind, Sent(0, CompletionKind::kWrite), nullptr, &error),
          "a write completed in window placement");
}

void HostWritesRepostAndHoldEarly() {
  ExchangeSequence sequence(Placement::kHostWrite);
  std::string error;
  Require(sequence.Begin(0, {}, &error), error);
  bool repost = false;
  Require(Take(sequence, HostWrite(1), &repost), "early write");
  Require(repost, "a generic receive was not handed back");
  Require(Take(sequence, HostWrite(0), &repost), "write 0");
  Require(Take(sequence, Sent(0, CompletionKind::kWrite), &repost), "send 0");
  Require(!repost, "a send asked for a receive");
  Require(sequence.done(), "exchange 0 not done");
  // The held write and send 0 finish exchange 1 at once.
  Require(sequence.Begin(1, {}, &error), error);
  Require(sequence.done(), "the held write of exchange 1 was lost");
  Require(!Take(sequence, HostWrite(3), nullptr, &error),
          "a write two exchanges ahead was accepted");
}

void PeerAbortEndsTheWait() {
  for (const Placement placement :
       {Placement::kWindowSend, Placement::kHostWrite}) {
    ExchangeSequence sequence(placement);
    std::string error;
    Require(sequence.Begin(4, Window(9, 4, 64), &error), error);
    bool repost = false;
    const std::uint64_t id = placement == Placement::kWindowSend
                                 ? (kReceiveTag | 4)
                                 : kGenericReceive;
    Require(!Take(sequence, Abort(id), &repost, &error),
            "the peer's abort was accepted as data");
    Require(error.find("aborted") != std::string::npos, error);
    Require(repost == (placement == Placement::kHostWrite),
            "an abort's generic receive was not handed back");
  }
}

}  // namespace

int main() {
  try {
    ImmediatesAreDistinctFromAbort();
    WindowsInOrder();
    WindowSendLagsAndPeerRunsAhead();
    WindowEarlyMessageIsChecked();
    WindowRejectsWrongIdentitySizeAndOrder();
    HostWritesRepostAndHoldEarly();
    PeerAbortEndsTheWait();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

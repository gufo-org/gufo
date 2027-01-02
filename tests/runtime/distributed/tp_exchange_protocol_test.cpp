// The TP=2 RDMA exchange sequence without a device: completions in the
// orders a reliable-connected queue pair may deliver them, held early
// messages, identity and size checks, the peer's abort, and the immediates
// both ranks derive.

#include "src/runtime/distributed/tp_exchange_protocol.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using gufo::distributed::CheckHostHeader;
using gufo::distributed::ExchangeSequence;
using gufo::distributed::ExpectedMessage;
using gufo::distributed::HostHeader;
using gufo::distributed::HostImmediate;
using gufo::distributed::kAbortImmediate;
using gufo::distributed::kGenericReceive;
using gufo::distributed::kReceiveTag;
using gufo::distributed::kSendTag;
using gufo::distributed::Placement;
using gufo::distributed::WindowImmediate;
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

// What exchange `operation` of `bytes` must carry.
ExpectedMessage Window(std::uint64_t scope, std::uint64_t operation,
                       std::uint32_t bytes) {
  return gufo::distributed::WindowMessage(scope, operation, bytes);
}

// The peer's message of that exchange.
Completion Message(std::uint64_t scope, std::uint64_t operation,
                   std::uint32_t bytes) {
  const ExpectedMessage expected = Window(scope, operation, bytes);
  return WindowMessage(operation, expected.immediate, expected.length);
}

void ImmediatesAreDistinctFromAbort() {
  std::set<std::uint32_t> seen;
  for (std::uint64_t scope = 0; scope < 64; ++scope) {
    for (std::uint64_t operation = 0; operation < 256; ++operation) {
      const std::uint32_t immediate = WindowImmediate(scope, operation, 64);
      Require((immediate & 0x8000'0000U) == 0, "window immediate top bit");
      Require(immediate == WindowImmediate(scope, operation, 64),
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
    Require(Take(sequence, Message(kScope, operation, 64)),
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
  Require(Take(sequence, Message(kScope, 0, 32)), "message 0");
  Require(Take(sequence, Message(kScope, 1, 96)), "early message 1");
  Require(sequence.done(), "exchange 0 waits on its own send");
  Require(sequence.Begin(1, Window(kScope, 1, 96), &error), error);
  Require(!sequence.done(), "exchange 1 needs send 0");
  Require(Take(sequence, Sent(0, CompletionKind::kSend)), "late send 0");
  Require(sequence.done(), "held message 1 was lost");
  Require(sequence.sends_done() == 1, "sends counted wrong");
  // The held message was consumed: exchange 2 waits for its own.
  Require(Take(sequence, Sent(1, CompletionKind::kSend)), "send 1");
  Require(sequence.Begin(2, Window(kScope, 2, 64), &error), error);
  Require(!sequence.done(), "exchange 2 reused the held message of 1");
  Require(Take(sequence, Message(kScope, 2, 64)), "message 2");
  Require(sequence.done(), "exchange 2 not done");
}

void WindowEarlyMessageIsChecked() {
  ExchangeSequence sequence(Placement::kWindowSend);
  std::string error;
  Require(sequence.Begin(0, Window(1, 0, 32), &error), error);
  Require(Take(sequence, Message(2, 1, 32)),
          "an early message is held unchecked");
  Require(!sequence.Begin(1, Window(1, 1, 32), &error),
          "an early message of another scope was accepted");
  Require(error.find("identity") != std::string::npos, error);
}

// Every frame has one place, and any first frames of a message are spread as
// evenly over the lanes' shares as they can be.
void CheckLanes() {
  using gufo::distributed::kWindowLengthAlign;
  using gufo::distributed::SplitLanes;
  Require(SplitLanes(64 * 1024, 0).lanes == 1 &&
              SplitLanes(64 * 1024, 1).lanes == 1 &&
              SplitLanes(kWindowLengthAlign + 32, 2).lanes == 1 &&
              SplitLanes(64 * 1024, 5).lanes == gufo::distributed::kMaxLanes,
          "lanes in use");
  for (std::uint32_t lanes = 2; lanes <= 4; ++lanes) {
    for (std::uint32_t frames = 1; frames <= 80; ++frames) {
      const auto split = SplitLanes(frames * kWindowLengthAlign, lanes);
      // The driver's shares: lane i starts at ceil(frames * i / lanes).
      const auto lane_of = [&](std::uint32_t place) {
        std::uint32_t lane = 0;
        while ((frames * (lane + 1) + lanes - 1) / lanes <= place) {
          ++lane;
        }
        return lane;
      };
      std::vector<bool> taken(frames);
      std::vector<std::uint32_t> held(lanes);
      for (std::uint32_t frame = 0; frame < frames; ++frame) {
        const std::uint32_t place = split.Place(frame);
        Require(place < frames && !taken[place], "a frame's place");
        taken[place] = true;
        ++held[lane_of(place)];
        Require(
            *std::max_element(held.begin(), held.end()) == frame / lanes + 1,
            "frames gather in one lane");
      }
    }
  }
}

void WindowRejectsWrongIdentitySizeAndOrder() {
  std::string error;
  ExchangeSequence wrong_scope(Placement::kWindowSend);
  Require(wrong_scope.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(wrong_scope, Message(6, 0, 64), nullptr, &error),
          "another scope's message was accepted");
  ExchangeSequence wrong_size(Placement::kWindowSend);
  Require(wrong_size.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(wrong_size, WindowMessage(0, Window(5, 0, 64).immediate, 32),
                nullptr, &error),
          "a short message was accepted");
  // 60 and 64 bytes pad to the same length: only the immediate tells them
  // apart. Every small message travels at one length, larger ones at their
  // size rounded to whole frames of the link.
  using gufo::distributed::kSmallMessageBytes;
  using gufo::distributed::PaddedLength;
  Require(PaddedLength(60) == PaddedLength(64) &&
              PaddedLength(64) == kSmallMessageBytes &&
              PaddedLength(kSmallMessageBytes) == kSmallMessageBytes &&
              PaddedLength(kSmallMessageBytes + 1) == kSmallMessageBytes + 4096,
          "padding changed");
  CheckLanes();
  // A scope's small messages share the longest length so far; a larger one
  // keeps its own, and a new scope starts small again.
  using gufo::distributed::kUniformMessageBytes;
  using gufo::distributed::ScopeLengths;
  ScopeLengths lengths;
  const std::size_t region = 2 * 18 * 1024 + 64;
  Require(lengths.Next(8 * 1024) == kSmallMessageBytes &&
              lengths.Next(region) == PaddedLength(region) &&
              lengths.Next(10 * 1024) == PaddedLength(region) &&
              lengths.Next(kUniformMessageBytes + 1) ==
                  PaddedLength(kUniformMessageBytes + 1) &&
              lengths.Next(64) == PaddedLength(region),
          "scope lengths changed");
  lengths.Reset();
  Require(lengths.Next(64) == kSmallMessageBytes, "a scope kept its length");
  lengths.SetSmall(region);
  lengths.Reset();
  Require(lengths.Next(64) == PaddedLength(region) &&
              lengths.Next(2 * region) == PaddedLength(2 * region),
          "a scope does not start at the small length");
  Require(
      gufo::distributed::WindowMessage(0, 1, 64, PaddedLength(region)).length ==
              PaddedLength(region) &&
          gufo::distributed::WindowMessage(0, 1, region, kSmallMessageBytes)
                  .length == PaddedLength(region),
      "window message length");
  ExchangeSequence exact_size(Placement::kWindowSend);
  Require(exact_size.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(exact_size, Message(5, 0, 60), nullptr, &error),
          "a message of another exact size was accepted");
  ExchangeSequence too_early(Placement::kWindowSend);
  Require(too_early.Begin(0, Window(5, 0, 64), &error), error);
  Require(!Take(too_early, Message(5, 2, 64), nullptr, &error),
          "a message two exchanges ahead was accepted");
  ExchangeSequence twice(Placement::kWindowSend);
  Require(twice.Begin(0, Window(5, 0, 64), &error), error);
  Require(Take(twice, Message(5, 1, 64)), "early");
  Require(!Take(twice, Message(5, 1, 64), nullptr, &error),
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

void HostHeldWriteIsUsedOnce() {
  ExchangeSequence sequence(Placement::kHostWrite);
  std::string error;
  Require(sequence.Begin(0, {}, &error), error);
  Require(Take(sequence, HostWrite(1)), "early write");
  Require(!Take(sequence, HostWrite(1), nullptr, &error),
          "a second early write of exchange 1 was accepted");
  ExchangeSequence fresh(Placement::kHostWrite);
  Require(fresh.Begin(0, {}, &error), error);
  Require(Take(fresh, HostWrite(1)), "early write");
  Require(Take(fresh, HostWrite(0)), "write 0");
  Require(Take(fresh, Sent(0, CompletionKind::kWrite)), "send 0");
  Require(fresh.Begin(1, {}, &error) && fresh.done(), "held write 1 lost");
  Require(Take(fresh, Sent(1, CompletionKind::kWrite)), "send 1");
  // The held write was consumed: exchange 2 waits for its own.
  Require(fresh.Begin(2, {}, &error), error);
  Require(!fresh.done(), "exchange 2 reused the held write of 1");
  Require(Take(fresh, HostWrite(2)), "write 2");
  Require(fresh.done(), "exchange 2 not done");
}

void SendsDoNotRunAhead() {
  for (const Placement placement :
       {Placement::kWindowSend, Placement::kHostWrite}) {
    const CompletionKind kind = placement == Placement::kWindowSend
                                    ? CompletionKind::kSend
                                    : CompletionKind::kWrite;
    ExchangeSequence sequence(placement);
    std::string error;
    Require(sequence.Begin(0, Window(5, 0, 64), &error), error);
    Require(Take(sequence, Sent(0, kind)), "send 0");
    // In order, but for an exchange this rank has not started.
    Require(!Take(sequence, Sent(1, kind), nullptr, &error),
            "a send completed before its exchange began");
  }
}

void HostRejectsDuplicateAndWrongKind() {
  std::string error;
  ExchangeSequence twice(Placement::kHostWrite);
  Require(twice.Begin(0, {}, &error), error);
  Require(Take(twice, HostWrite(0)), "write 0");
  Require(!Take(twice, HostWrite(0), nullptr, &error),
          "a second write of the current exchange was accepted");
  ExchangeSequence wrong_kind(Placement::kHostWrite);
  Require(wrong_kind.Begin(0, {}, &error), error);
  Completion send = HostWrite(0);
  send.kind = CompletionKind::kReceive;
  Require(!Take(wrong_kind, send, nullptr, &error),
          "a send was accepted as a host write");
}

void WindowRejectsWrongKind() {
  ExchangeSequence sequence(Placement::kWindowSend);
  std::string error;
  Require(sequence.Begin(0, Window(5, 0, 64), &error), error);
  Completion write = Message(5, 0, 64);
  write.kind = CompletionKind::kReceiveWrite;
  Require(!Take(sequence, write, nullptr, &error),
          "a write was accepted into a device window");
}

void HostHeaderIsChecked() {
  const HostHeader good{.scope_id = 9, .operation_id = 4, .bytes = 4096};
  std::string error;
  Require(CheckHostHeader(good, 9, 4, 4096, &error), error);
  const auto rejected = [&](HostHeader header, const char* what) {
    Require(!CheckHostHeader(header, 9, 4, 4096, &error), what);
  };
  HostHeader wrong = good;
  wrong.magic ^= 1;
  rejected(wrong, "a header without the magic was accepted");
  wrong = good;
  wrong.version += 1;
  rejected(wrong, "a header of another version was accepted");
  wrong = good;
  wrong.scope_id = 8;
  rejected(wrong, "another scope's header was accepted");
  wrong = good;
  wrong.operation_id = 5;
  rejected(wrong, "another exchange's header was accepted");
  wrong = good;
  wrong.bytes = 4092;
  rejected(wrong, "a header of another size was accepted");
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
    HostHeldWriteIsUsedOnce();
    SendsDoNotRunAhead();
    HostRejectsDuplicateAndWrongKind();
    WindowRejectsWrongKind();
    HostHeaderIsChecked();
    PeerAbortEndsTheWait();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

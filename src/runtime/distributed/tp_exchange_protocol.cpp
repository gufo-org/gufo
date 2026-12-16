#include "src/runtime/distributed/tp_exchange_protocol.hpp"

#include <algorithm>
#include <utility>

namespace gufo::distributed {
namespace {

using platform::rdma::Completion;
using platform::rdma::CompletionKind;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

std::uint32_t WindowImmediate(std::uint64_t scope_id,
                              std::uint64_t operation_id,
                              std::uint64_t bytes) noexcept {
  std::uint64_t x = scope_id * 0x9E3779B97F4A7C15ULL ^
                    (operation_id + 1) * 0xC2B2AE3D27D4EB4FULL ^
                    (bytes + 1) * 0x165667B19E3779F9ULL;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ULL;
  return static_cast<std::uint32_t>(x ^ (x >> 32)) & 0x7FFF'FFFFU;
}

ExpectedMessage WindowMessage(std::uint64_t scope_id,
                              std::uint64_t operation_id, std::size_t bytes,
                              std::size_t length) noexcept {
  return {.immediate = WindowImmediate(scope_id, operation_id, bytes),
          .length = static_cast<std::uint32_t>(
              std::max(length, PaddedLength(bytes)))};
}

std::uint32_t HostImmediate(std::uint64_t operation_id) noexcept {
  return static_cast<std::uint32_t>(operation_id) & 0x7FFF'FFFFU;
}

bool CheckHostHeader(const HostHeader& incoming, std::uint64_t scope_id,
                     std::uint64_t operation_id, std::uint64_t bytes,
                     std::string* error) {
  if (incoming.magic != kHostHeaderMagic ||
      incoming.version != kHostHeaderVersion) {
    SetError(error, "TP exchange " + std::to_string(operation_id) +
                        ": the peer's host window header is not valid");
    return false;
  }
  if (incoming.scope_id != scope_id || incoming.operation_id != operation_id ||
      incoming.bytes != bytes) {
    SetError(error, "TP exchange identity or size mismatch: incoming=" +
                        std::to_string(incoming.scope_id) + "/" +
                        std::to_string(incoming.operation_id) + "/" +
                        std::to_string(incoming.bytes) +
                        " expected=" + std::to_string(scope_id) + "/" +
                        std::to_string(operation_id) + "/" +
                        std::to_string(bytes));
    return false;
  }
  return true;
}

bool ExchangeSequence::Accept(std::uint32_t immediate, std::uint32_t length,
                              std::string* error) const {
  if (immediate != expected_.immediate || length != expected_.length) {
    SetError(error, "TP exchange " + std::to_string(operation_) +
                        ": the peer's message has the wrong identity or "
                        "size (length " +
                        std::to_string(length) + ", expected " +
                        std::to_string(expected_.length) + ")");
    return false;
  }
  return true;
}

bool ExchangeSequence::Begin(std::uint64_t operation,
                             const ExpectedMessage& expected,
                             std::string* error) {
  operation_ = operation;
  expected_ = expected;
  received_ = std::exchange(early_, false);
  if (received_ && placement_ == Placement::kWindowSend &&
      !Accept(early_immediate_, early_length_, error)) {
    return false;
  }
  return true;
}

bool ExchangeSequence::Take(const Completion& completion, bool* repost,
                            std::string* error) {
  *repost = completion.receive && completion.id == kGenericReceive;
  if (completion.receive && completion.kind == CompletionKind::kReceive &&
      completion.immediate == kAbortImmediate) {
    SetError(error, "the peer rank failed and aborted the TP exchanges");
    return false;
  }
  if (!completion.receive) {
    const CompletionKind sent = placement_ == Placement::kWindowSend
                                    ? CompletionKind::kSend
                                    : CompletionKind::kWrite;
    // Sends complete in order, possibly an exchange late.
    if (completion.kind != sent || completion.id != (kSendTag | sends_done_) ||
        sends_done_ > operation_) {
      SetError(error, "TP exchange send completion is out of order");
      return false;
    }
    ++sends_done_;
    return true;
  }
  if (!completion.immediate.has_value()) {
    SetError(error, "TP exchange message carries no immediate");
    return false;
  }
  const std::uint32_t immediate = *completion.immediate;
  if (placement_ == Placement::kWindowSend) {
    // Receives complete in the order their windows were posted.
    if (completion.kind != CompletionKind::kReceive) {
      SetError(error, "TP exchange completion has an unexpected kind");
      return false;
    }
    if (completion.id == (kReceiveTag | operation_)) {
      if (!Accept(immediate, completion.bytes, error)) {
        return false;
      }
      received_ = true;
    } else if (completion.id == (kReceiveTag | (operation_ + 1)) && !early_) {
      early_ = true;
      early_immediate_ = immediate;
      early_length_ = completion.bytes;
    } else {
      SetError(error, "TP exchange message from the peer is out of order");
      return false;
    }
    return true;
  }
  if (completion.kind != CompletionKind::kReceiveWrite ||
      completion.id != kGenericReceive) {
    SetError(error, "TP exchange completion has an unexpected kind");
    return false;
  }
  if (immediate == HostImmediate(operation_) && !received_) {
    received_ = true;
  } else if (immediate == HostImmediate(operation_ + 1) && !early_) {
    early_ = true;
  } else {
    SetError(error, "TP exchange write from the peer is out of order");
    return false;
  }
  return true;
}

}  // namespace gufo::distributed

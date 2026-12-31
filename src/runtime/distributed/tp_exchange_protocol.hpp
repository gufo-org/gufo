#ifndef GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_PROTOCOL_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_PROTOCOL_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "src/platform/os/rdma.hpp"

namespace gufo::distributed {

// The order and identity rules of the TP=2 RDMA exchange, without the
// device: what each exchange's message carries and how the completions of
// one queue pair advance a sequence of exchanges. The communicator feeds it
// the completions it polls; tests feed it completions directly.
//
// Exchange k sends this rank's partial and waits for the peer's partial of
// the same exchange. The peer may run one exchange ahead, so its message for
// exchange k + 1 can arrive while this rank still waits for k: that message
// is held, and checked once k + 1 is current. Sends complete in order and may
// lag an exchange behind; exchange k is done once the peer's message for k
// has arrived and this rank's sends before k have completed.

/// The immediate of an exchange of `bytes` in device windows: both ranks
/// derive it from the bound scope, the exchange ordinal and the exact size,
/// so a message sent for another request, position or size fails the
/// identity check, even one its padded length hides. The top bit is clear.
[[nodiscard]] std::uint32_t WindowImmediate(std::uint64_t scope_id,
                                            std::uint64_t operation_id,
                                            std::uint64_t bytes) noexcept;
/// The immediate of an exchange written into host windows, whose header
/// carries the full identity: the low bits of the ordinal, top bit clear.
[[nodiscard]] std::uint32_t HostImmediate(std::uint64_t operation_id) noexcept;
/// A zero-length send with this immediate tells the peer this rank failed
/// and will not finish the sequence. No exchange immediate has the top bit.
inline constexpr std::uint32_t kAbortImmediate = 0xA807'0000U;

/// The scope of TransferBulk's exchanges ("GUBULK"), which no operation may
/// bind.
inline constexpr std::uint64_t kBulkScope = 0x475542554C4BULL;

/// Work request ids: this rank's sends and its posted receives.
inline constexpr std::uint64_t kSendTag = 1ULL << 63;
inline constexpr std::uint64_t kReceiveTag = 1ULL << 62;
/// A receive posted for a host-window exchange or an abort: it has no buffer.
inline constexpr std::uint64_t kGenericReceive = kReceiveTag | (1ULL << 61);

/// How the peer's partials arrive.
enum class Placement : std::uint8_t {
  /// Written with immediate data into this rank's mapped host windows; each
  /// consumes one generic receive, which the caller posts again.
  kHostWrite,
  /// Sent with immediate data into this rank's device window of the same
  /// exchange, one posted receive per window.
  kWindowSend,
};

/// What the peer's message for the current exchange must carry: its
/// immediate, and with device windows its padded length.
struct ExpectedMessage {
  std::uint32_t immediate{0};
  std::uint32_t length{0};
};

/// Device windows place each message at the start of a window, on a page as
/// direct placement requires; lengths are padded to whole frames of the link.
inline constexpr std::size_t kWindowLengthAlign = 4096;
/// Every message up to this size is sent at this length. The USB4 driver
/// holds a receive credit only for a send of the same length as the
/// previous one; a length change costs a release and a full handshake
/// round trip, or a 1-2 ms sleep when the peer answers busy. Decode's small
/// exchanges of different sizes all travel at one length.
inline constexpr std::size_t kSmallMessageBytes = 32 * 1024;
[[nodiscard]] constexpr std::size_t PaddedLength(std::size_t bytes) noexcept {
  if (bytes <= kSmallMessageBytes) {
    return kSmallMessageBytes;
  }
  return (bytes + kWindowLengthAlign - 1) / kWindowLengthAlign *
         kWindowLengthAlign;
}
/// Small messages up to this size share one length across a scope.
inline constexpr std::size_t kUniformMessageBytes = 1024 * 1024;
/// The lengths a scope's messages travel at: every message up to
/// kUniformMessageBytes goes at the longest padded length of the scope's
/// small messages so far, at least SetSmall's, a larger one at its own padded
/// length. The USB4
/// driver keeps its receive credit only while a queue pair's sends keep one
/// length, so a speculative forward, whose larger exchanges would otherwise
/// alternate with 32 KiB ones twice per layer, changes length once. Both
/// ranks make the same exchanges in the same order, so they agree on every
/// length.
class ScopeLengths {
public:
  void SetSmall(std::size_t bytes) noexcept {
    small_ = PaddedLength(bytes < kUniformMessageBytes ? bytes
                                                       : kUniformMessageBytes);
  }
  /// A new scope starts at the smallest length again.
  void Reset() noexcept { length_ = 0; }
  /// The length of the scope's next message, of `bytes`.
  [[nodiscard]] std::size_t Next(std::size_t bytes) noexcept {
    const std::size_t padded = PaddedLength(bytes);
    if (bytes > kUniformMessageBytes) {
      return padded;
    }
    length_ = std::max({length_, padded, small_});
    return length_;
  }

private:
  std::size_t small_{0};
  std::size_t length_{0};
};
/// The message of an exchange of `bytes` in device windows, which both the
/// sender posts and the receiver expects: `length` when nonzero (at least
/// PaddedLength(bytes)), else PaddedLength(bytes). `bytes` and `length` must
/// fit 32 bits.
[[nodiscard]] ExpectedMessage WindowMessage(std::uint64_t scope_id,
                                            std::uint64_t operation_id,
                                            std::size_t bytes,
                                            std::size_t length = 0) noexcept;

/// The USB4 driver sends a message over all lanes of the cables at once, each
/// lane one contiguous share of its frames. A partial shorter than its message
/// would lie in the first lanes' shares and take up to as long as the whole
/// message: its frames go to the lanes in turn instead, each to the next one of
/// the lane's share.
inline constexpr std::uint32_t kMaxLanes = 4;  // as many as it uses
struct LaneFrames {
  std::uint32_t lanes{1};
  std::uint32_t rounds{0};            ///< frames that every lane has
  std::uint32_t first[kMaxLanes]{};   ///< of each lane's share
  std::uint32_t longer[kMaxLanes]{};  ///< the lanes with a frame more, in turn

  /// Where the partial's frame `frame` lies in the message.
  [[nodiscard]] constexpr std::uint32_t Place(
      std::uint32_t frame) const noexcept {
    if (lanes == 1) {
      return frame;
    }
    const std::uint32_t round = frame / lanes;
    const std::uint32_t lane = frame - round * lanes;
    return first[round == rounds ? longer[lane] : lane] + round;
  }
};
/// For a message of `length` bytes, whole frames. Every frame stays in its
/// place with fewer than two lanes.
[[nodiscard]] constexpr LaneFrames SplitLanes(std::size_t length,
                                              std::uint32_t lanes) noexcept {
  LaneFrames split;
  if (lanes < 2 || length % kWindowLengthAlign != 0) {
    return split;
  }
  lanes = std::min(lanes, kMaxLanes);
  const auto frames = static_cast<std::uint32_t>(length / kWindowLengthAlign);
  split.lanes = lanes;
  split.rounds = frames / lanes;
  std::uint32_t longer = 0;
  for (std::uint32_t lane = 0; lane < lanes; ++lane) {
    split.first[lane] = (frames * lane + lanes - 1) / lanes;
    if ((frames * (lane + 1) + lanes - 1) / lanes - split.first[lane] >
        split.rounds) {
      split.longer[longer++] = lane;
    }
  }
  return split;
}

/// A host window starts with the writer's header of its exchange; the
/// partial follows at kHostDataOffset.
inline constexpr std::size_t kHostDataOffset = 64;
inline constexpr std::uint32_t kHostHeaderMagic = 0x47554348U;  // "GUCH"
inline constexpr std::uint32_t kHostHeaderVersion = 1;
struct HostHeader {
  std::uint32_t magic{kHostHeaderMagic};
  std::uint32_t version{kHostHeaderVersion};
  std::uint64_t scope_id{0};
  std::uint64_t operation_id{0};
  std::uint64_t bytes{0};
};
static_assert(sizeof(HostHeader) <= kHostDataOffset);

/// Checks the peer's header in the host window of exchange `operation_id`
/// of `bytes` in scope `scope_id`, once its write has arrived.
[[nodiscard]] bool CheckHostHeader(const HostHeader& incoming,
                                   std::uint64_t scope_id,
                                   std::uint64_t operation_id,
                                   std::uint64_t bytes, std::string* error);

class ExchangeSequence {
public:
  explicit ExchangeSequence(Placement placement) : placement_(placement) {}

  /// Starts waiting for exchange `operation`: takes a held message of it,
  /// failing when it does not carry `expected`.
  [[nodiscard]] bool Begin(std::uint64_t operation,
                           const ExpectedMessage& expected, std::string* error);
  /// Applies one completion of the queue pair to the current exchange.
  /// `repost` is set when it consumed a generic receive, which the caller
  /// posts again. False with `error` for a message out of order, of the
  /// wrong identity or size, or the peer's abort.
  [[nodiscard]] bool Take(const platform::rdma::Completion& completion,
                          bool* repost, std::string* error);
  /// The current exchange may finish.
  [[nodiscard]] bool done() const noexcept {
    return received_ && sends_done_ >= operation_;
  }
  /// Sends whose completion has been seen, in order.
  [[nodiscard]] std::uint64_t sends_done() const noexcept {
    return sends_done_;
  }

private:
  [[nodiscard]] bool Accept(std::uint32_t immediate, std::uint32_t length,
                            std::string* error) const;

  Placement placement_;
  std::uint64_t operation_{0};
  ExpectedMessage expected_{};
  bool received_{false};
  std::uint64_t sends_done_{0};
  // The peer's message for the next exchange, seen while this rank still
  // waited for its own message of the current one.
  bool early_{false};
  std::uint32_t early_immediate_{0};
  std::uint32_t early_length_{0};
};

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_PROTOCOL_HPP_

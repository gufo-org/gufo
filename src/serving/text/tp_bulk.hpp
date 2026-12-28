#ifndef GUFO_SERVER_TP_BULK_HPP_
#define GUFO_SERVER_TP_BULK_HPP_

#include <gufo/tp_pair.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/serving/text/tp_link.hpp"

namespace gufo::server {

/// What one frame of the bulk connection carries.
enum class TpBulkKind : std::uint32_t {
  /// Rank 1's component descriptors, once, when the connection opens.
  kHello = 1,
  /// Rank 0's cache dropped its RAM copy of stored entry `transfer` (the key);
  /// rank 0 sends these, without a payload. (2 and 3 answered transfers before
  /// protocol 24.)
  kRelease = 4,
  /// Rank 0 published one of its disk files: `is_private` and the payload's
  /// 16-byte file id, then the 8-byte keys its references name.
  kPublished = 5,
  /// Rank 0 unlinked a disk file: `is_private` and the 16-byte file id.
  kRemoved = 6,
  /// Rank 0's disk files at its startup, 17 bytes each: id, then 1 if private.
  kLive = 7,
  /// Rank 0's committed cache backing in `first`, without a payload: rank 1
  /// sizes its store's RAM from it (`TpMirroredRunner::SendCacheBudget`).
  kBudget = 8,
  /// Rank 1's cache ceiling in `first`, without a payload, once its slots
  /// exist: the most backing its store can commit. Rank 0's automatic RAM
  /// cache sizes within it (`TpMirroredRunner::PeerCacheCeiling`).
  kCeiling = 9,
  /// Rank 1 has loaded, without a payload: its store exists, and its expert
  /// cache is full if it streams experts (`TpMirroredRunner::AwaitPeer`).
  kReady = 10,
};

struct TpBulkHeader {
  TpBulkKind kind{TpBulkKind::kHello};
  std::uint32_t state{0};
  std::uint32_t component{0};
  /// 1 for private state, whose `first` is a byte offset and `end` its end.
  std::uint32_t is_private{0};
  std::uint64_t transfer{0};
  std::uint64_t first{0};
  std::uint64_t end{0};
  std::uint64_t bytes{0};
};

/// The second connection of a TP2 pair, next to the control channel.
///
/// Rank 0's cache retains rank 1's half of each checkpoint only as keys into
/// rank 1's own store; this connection carries the completions of stashes and
/// loads, and rank 0's releases, which its cache issues from destructors and
/// so cannot wait behind the control channel's instructions. It pairs and
/// tags its frames as the control channel does, under its own keys. One
/// thread may send and another receive at once; sends go out in the order
/// their callers came. The connection is the Rust tp_pair component's.
class TpBulkSocket final {
public:
  using Handle = std::unique_ptr<GufoTpBulk, TpFree<gufo_tp_bulk_free>>;

  explicit TpBulkSocket(Handle handle) noexcept : handle_(handle.release()) {}
  [[nodiscard]] static std::shared_ptr<TpBulkSocket> Listen(
      const TpLinkOptions& options, std::string* error);
  /// Rank 0 on a listener from TpBind, which this closes.
  [[nodiscard]] static std::shared_ptr<TpBulkSocket> Accept(
      net::Socket listener, const TpLinkOptions& options, std::string* error);
  [[nodiscard]] static std::shared_ptr<TpBulkSocket> Connect(
      const TpLinkOptions& options, std::string* error);
  /// A connected pair within one process over loopback TCP, for tests.
  [[nodiscard]] static bool Pair(std::shared_ptr<TpBulkSocket>* rank0,
                                 std::shared_ptr<TpBulkSocket>* rank1,
                                 std::string* error);
  ~TpBulkSocket();
  TpBulkSocket(const TpBulkSocket&) = delete;
  TpBulkSocket& operator=(const TpBulkSocket&) = delete;

  /// Sends a header and its `bytes`-sized payload as one frame. A send that
  /// fails part way closes the connection.
  [[nodiscard]] bool Send(const TpBulkHeader& header,
                          std::span<const std::byte> payload,
                          std::string* error);
  /// Blocks for the next frame and checks its tag before reporting it. An
  /// idle connection is normal, so only a lost peer or `Shutdown` ends the
  /// wait.
  [[nodiscard]] bool ReceiveHeader(TpBulkHeader* header, std::string* error);
  /// Hands out the frame's payload, all of it in one or several calls.
  [[nodiscard]] bool ReceivePayload(std::span<std::byte> payload,
                                    std::string* error);
  /// Before an orderly Shutdown, on the sending side: waits, at most
  /// `timeout`, until the peer has every frame sent; false when it has not.
  bool Drain(std::chrono::milliseconds timeout) noexcept;
  /// Bootstrap messages of a tensor transport, on a connection that carries
  /// nothing else.
  [[nodiscard]] bool SendMessage(std::span<const std::uint8_t> message,
                                 std::string* error);
  [[nodiscard]] bool ReceiveMessage(std::vector<std::uint8_t>* message,
                                    std::string* error);
  /// Bounds each later receive; zero waits without a limit.
  void SetReceiveTimeout(std::chrono::milliseconds timeout) noexcept;
  /// The TCP connection, which reports a lost peer.
  [[nodiscard]] net::Socket watch_socket() const noexcept;
  /// Wakes both directions; every later call fails.
  void Shutdown() noexcept;

private:
  GufoTpBulk* handle_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_BULK_HPP_

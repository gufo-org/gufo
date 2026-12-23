#ifndef GUFO_SERVER_TP_LINK_HPP_
#define GUFO_SERVER_TP_LINK_HPP_

#include <gufo/tp_pair.h>
#include <gufo/tp_wire.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"

namespace gufo::server {

/// How a paired connection carries its frames once the ranks proved the
/// token to each other over TCP.
enum class TpTransport : std::uint8_t {
  /// The TCP connection itself.
  kTcp,
  /// A reliable-connected RDMA queue pair (for example over USB4 with
  /// thunderbolt-ibverbs, whose network device carries no IP). The TCP
  /// connection, which needs any IP route between the hosts, stays open only
  /// to report a peer that went away.
  kRdma,
};

/// Where and how one connection of a TP=2 pair is made.
struct TpLinkOptions {
  /// Rank 0: the local address to listen on. Required: listening on every
  /// interface is a choice, not a default.
  std::string bind_address;
  /// Rank 1: rank 0's address.
  std::string host;
  std::uint16_t port{0};
  /// The shared secret, at least GUFO_TP_MIN_TOKEN_BYTES random bytes (not a
  /// passphrase: rank 1's proof lets an eavesdropper test guesses offline);
  /// never sent. Frames are authenticated but not encrypted.
  std::string token;
  /// Rank 0 waits this long for rank 1 to pair; rank 1 retries connecting
  /// this long.
  std::chrono::milliseconds pair_timeout{std::chrono::seconds(60)};
  /// After its own load, a rank waits this long for its peer's: the
  /// handshake (`TpControlChannel::Handshake`), rank 1's cache components
  /// (`TpMirroredRunner`) and rank 0's cache budget (`TpExecutor`).
  std::chrono::milliseconds load_timeout{std::chrono::seconds(60)};
  /// Each connection must finish its proof within this, however it spaces
  /// its bytes, so a stranger that connects first holds the listener only
  /// this long; rank 1 waits up to three times this per attempt and then
  /// connects again.
  std::chrono::milliseconds proof_timeout{std::chrono::seconds(10)};
  /// Bounds each send once paired: a peer that stops reading fails the
  /// sender instead of blocking it forever.
  std::chrono::milliseconds send_timeout{std::chrono::minutes(2)};
  TpTransport transport{TpTransport::kTcp};
  /// kRdma: the verbs device, port and GID table entry of this rank.
  std::string rdma_device;
  std::uint8_t rdma_port{1};
  int rdma_gid_index{1};
  /// kRdma: receive buffers posted at once, and the bytes of each. Each
  /// channel registers its receive ring and a send ring of 16 buffers: 2 MiB
  /// of locked memory with the defaults, so both channels fit the common
  /// 8 MiB RLIMIT_MEMLOCK. These channels carry requests and notices; tensor
  /// traffic has its own communicator.
  std::uint32_t rdma_slots{16};
  std::uint32_t rdma_slot_bytes{64U << 10};
};

/// Frees a handle of the Rust tp_pair component.
template<auto Free>
struct TpFree {
  template<class Handle>
  void operator()(Handle* handle) const noexcept {
    Free(handle);
  }
};

/// A paired connection, which TpControlChannel or TpBulkSocket takes over.
using TpPairing = std::unique_ptr<GufoTpPairing, TpFree<gufo_tp_pairing_free>>;

/// How long an orderly end waits for the last frames to leave.
inline constexpr std::chrono::milliseconds kTpDrainTimeout{1000};

/// `GUFO_TP_CHANNEL_CONTROL` or `GUFO_TP_CHANNEL_BULK`.
using TpChannelId = std::uint8_t;

/// Rank 0: listens on `options.bind_address`:`options.port` and accepts
/// connections until one proves the token, closing every other one. Null with
/// `error` set on failure, as the two below.
[[nodiscard]] TpPairing TpListen(TpChannelId channel,
                                 const TpLinkOptions& options,
                                 std::string* error);
/// Rank 0 with a port chosen before the pair is made: `listener` is from
/// TpBind and is closed on return.
[[nodiscard]] TpPairing TpAccept(TpChannelId channel, net::Socket listener,
                                 const TpLinkOptions& options,
                                 std::string* error);
[[nodiscard]] net::Socket TpBind(const TpLinkOptions& options,
                                 std::string* error);
/// Rank 1: connects to `options.host`:`options.port` and proves the token.
[[nodiscard]] TpPairing TpConnect(TpChannelId channel,
                                  const TpLinkOptions& options,
                                  std::string* error);
/// This rank's RDMA half of each connection, with the timeouts and `rdma_*`
/// fields of `options` but for the device, which the call names. `options`
/// outlives the hooks.
[[nodiscard]] GufoTpHooks TpRdmaHooks(TpLinkOptions* options) noexcept;

/// Bounds a blocking wait on a connection: unless `Finish` comes first,
/// `expire` runs once `timeout` passed (it shuts the connection down, which
/// ends the wait).
class TpDeadline {
public:
  TpDeadline(std::chrono::milliseconds timeout, std::function<void()> expire)
      : thread_([this, timeout, expire = std::move(expire)] {
          std::unique_lock<std::mutex> lock(mutex_);
          if (!done_.wait_for(lock, timeout, [&] { return finished_; })) {
            expired_ = true;
            lock.unlock();
            expire();
          }
        }) {}
  ~TpDeadline() { (void)Finish(); }
  TpDeadline(const TpDeadline&) = delete;
  TpDeadline& operator=(const TpDeadline&) = delete;

  /// Ends the bound; true if it had expired.
  bool Finish() noexcept {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      finished_ = true;
    }
    done_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
    return expired_;
  }

private:
  std::mutex mutex_;
  std::condition_variable done_;
  bool finished_{false};
  bool expired_{false};
  std::thread thread_;
};

/// The sink for the error of a gufo_tp_* call.
GufoTpSink TpErrorSink(std::string* error) noexcept;
/// A status other than GUFO_TP_OK as text, preferring the sink's message.
[[nodiscard]] std::string TpStatusText(int status, const std::string& message);
/// Runs a gufo_tp_* call that returns 0 after reporting its error.
template<typename Call>
[[nodiscard]] bool TpSucceeds(std::string* error, Call&& call) {
  std::string message;
  if (call(TpErrorSink(&message)) != 0) {
    return true;
  }
  if (error != nullptr) {
    *error = message.empty() ? std::string("TP connection failed")
                             : std::move(message);
  }
  return false;
}
/// The sockets of the Rust side, from src/platform/os/net.hpp.
[[nodiscard]] const GufoTpNet* TpNet() noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_LINK_HPP_

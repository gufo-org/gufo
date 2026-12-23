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

class TpLink;
class TpSession;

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
  /// Runs once on the connection when the ranks proved the token, over that
  /// TCP connection and under its frame keys, before the connection moves to
  /// its transport: it may set `transport` and the `rdma_*` fields of the
  /// options it gets, which the connection then uses. The pairing fails with
  /// `error` when it returns false. Unset: the options as given.
  std::function<bool(TpLink& proven, TpSession& session, TpLinkOptions& options,
                     std::string* error)>
      settle;
};

/// A paired connection's byte stream, a handle of the Rust tp_pair component.
/// One thread may send while another receives; Shutdown may come from any
/// thread and fails both directions.
class TpLink final {
public:
  /// `owned`: free the handle with the link; otherwise it is only lent.
  explicit TpLink(GufoTpLink* handle, bool owned = true) noexcept
      : handle_(handle), owned_(owned) {}
  ~TpLink();
  TpLink(const TpLink&) = delete;
  TpLink& operator=(const TpLink&) = delete;

  /// Sends all of `bytes`, waiting at most the link's send timeout.
  [[nodiscard]] bool Send(std::span<const std::uint8_t> bytes,
                          std::string* error);
  /// Receives exactly `bytes.size()` bytes.
  [[nodiscard]] bool Receive(std::span<std::uint8_t> bytes, std::string* error);
  /// Bounds each later Receive; zero waits without a limit.
  void SetReceiveTimeout(std::chrono::milliseconds timeout);
  void Shutdown() noexcept;
  /// Waits, at most `timeout`, until every byte sent has reached the peer, so
  /// that closing the link does not lose the last ones. For the sending
  /// thread, before an orderly Shutdown. False when bytes are still under way:
  /// the time is over, or the link failed or was shut down.
  bool Drain(std::chrono::milliseconds timeout) noexcept;
  /// The TCP connection that reports a lost peer.
  [[nodiscard]] net::Socket watch_socket() const noexcept;
  /// Every Send so far completed; false once one failed part way, which
  /// leaves the peer reading a cut frame.
  [[nodiscard]] bool intact() const noexcept;
  /// Hands the handle to the caller.
  [[nodiscard]] GufoTpLink* Release() noexcept;

private:
  GufoTpLink* handle_;
  bool owned_;
};

/// The frame keys of a paired channel.
class TpSession {
public:
  TpSession() = default;
  TpSession(GufoTpSealer* sealer, GufoTpOpener* opener) noexcept;
  ~TpSession();
  TpSession(TpSession&& other) noexcept;
  TpSession& operator=(TpSession&& other) noexcept;
  TpSession(const TpSession&) = delete;
  TpSession& operator=(const TpSession&) = delete;

  [[nodiscard]] GufoTpSealer* sealer() const noexcept { return sealer_; }
  [[nodiscard]] GufoTpOpener* opener() const noexcept { return opener_; }
  /// Hands both keys to the caller.
  void Release(GufoTpSealer** sealer, GufoTpOpener** opener) noexcept {
    *sealer = std::exchange(sealer_, nullptr);
    *opener = std::exchange(opener_, nullptr);
  }

private:
  GufoTpSealer* sealer_{nullptr};
  GufoTpOpener* opener_{nullptr};
};

struct TpPairing {
  std::unique_ptr<TpLink> link;
  TpSession session;
  /// The port rank 0 listened on (useful with port 0).
  std::uint16_t port{0};
};

/// How long an orderly end waits for the last frames to leave.
inline constexpr std::chrono::milliseconds kTpDrainTimeout{1000};

/// `GUFO_TP_CHANNEL_CONTROL` or `GUFO_TP_CHANNEL_BULK`.
using TpChannelId = std::uint8_t;

/// Rank 0: listens on `options.bind_address`:`options.port` and accepts
/// connections until one proves the token, closing every other one.
[[nodiscard]] bool TpListen(TpChannelId channel, const TpLinkOptions& options,
                            TpPairing* pairing, std::string* error);
/// Rank 0 with a port chosen before the pair is made: `listener` is from
/// TpBind and is closed on return.
[[nodiscard]] bool TpAccept(TpChannelId channel, net::Socket listener,
                            const TpLinkOptions& options, TpPairing* pairing,
                            std::string* error);
[[nodiscard]] net::Socket TpBind(const TpLinkOptions& options,
                                 std::string* error);
/// Rank 1: connects to `options.host`:`options.port` and proves the token.
[[nodiscard]] bool TpConnect(TpChannelId channel, const TpLinkOptions& options,
                             TpPairing* pairing, std::string* error);

/// Sends and receives the frames of a paired channel.
class TpFramer {
public:
  TpFramer(TpLink& link, TpSession& session) : link_(link), session_(session) {}

  /// `seal` calls a gufo_tp_seal_* function with the frame sink it is given;
  /// the frame goes out as it is sealed.
  template<typename Seal>
  [[nodiscard]] bool Send(Seal seal, std::string* error) {
    Sink sink{this, {}};
    return Finish(seal(FrameSink(&sink), ErrorSink(&sink)), sink, error);
  }
  /// Reads the next frame, which must be of `kind`, into `body`; open it
  /// with the gufo_tp_open_* of that kind.
  [[nodiscard]] bool Receive(std::uint16_t kind, std::uint64_t* sequence,
                             std::vector<std::uint8_t>* body,
                             std::string* error);

  struct Sink {
    TpFramer* framer;
    std::string error;
  };

private:
  static GufoTpSink FrameSink(Sink* sink) noexcept;
  static GufoTpSink ErrorSink(Sink* sink) noexcept;
  [[nodiscard]] bool Finish(int status, Sink& sink, std::string* error);

  TpLink& link_;
  TpSession& session_;
};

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

/// The error sink for a gufo_tp_* call outside TpFramer::Send.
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

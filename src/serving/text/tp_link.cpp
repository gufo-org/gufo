#include "src/serving/text/tp_link.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

#include "src/platform/os/os_info.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

int Milliseconds(std::chrono::milliseconds duration) {
  return static_cast<int>(
      std::clamp<std::int64_t>(duration.count(), 0, std::int64_t{1} << 30));
}

int AppendText(void* context, const std::uint8_t* data,
               std::size_t len) noexcept {
  try {
    static_cast<std::string*>(context)->assign(
        reinterpret_cast<const char*>(data), len);
    return 0;
  } catch (...) {
    return 1;
  }
}

/// Keepalive after one idle minute, then every ten seconds: a dead host is
/// reported about two minutes after it stops answering. Large buffers carry
/// a checkpoint notice at the link's rate over its latency.
void Configure(net::Socket socket) {
  net::ConfigureStream(socket, 16 << 20, 60, 10, 6);
}

/// The TCP connection as the frame stream.
class TcpLink final : public TpLink {
public:
  /// `owned`: close the socket with the link; a borrowed socket is only
  /// read and written.
  TcpLink(net::Socket socket, std::chrono::milliseconds send_timeout,
          bool owned = true)
      : socket_(socket), owned_(owned) {
    // SO_SNDTIMEO bounds each send call, so a peer that stops reading fails
    // the sender instead of blocking it.
    (void)net::SetSocketTimeouts(socket_, Milliseconds(send_timeout));
    (void)net::SetReceiveTimeout(socket_, 0);
  }
  ~TcpLink() override {
    if (owned_) {
      Shutdown();
      net::CloseSocket(socket_);
    }
  }

  bool Send(std::span<const std::uint8_t> bytes, std::string* error) override {
    while (!bytes.empty()) {
      if (shut_.load(std::memory_order_acquire)) {
        broken_.store(true, std::memory_order_release);
        SetError(error, "TP connection is shut down");
        return false;
      }
      const auto sent = net::SendNoSignal(socket_, bytes.data(), bytes.size());
      if (sent > 0) {
        bytes = bytes.subspan(static_cast<std::size_t>(sent));
        continue;
      }
      const auto failure = net::LastSocketFailure();
      if (sent < 0 && failure == net::SocketFailure::kInterrupted) {
        continue;
      }
      broken_.store(true, std::memory_order_release);
      SetError(error, sent < 0 && failure == net::SocketFailure::kTimedOut
                          ? std::string("TP send timed out: the peer stopped "
                                        "reading")
                          : net::SocketErrorText("TP send"));
      return false;
    }
    return true;
  }

  bool Receive(std::span<std::uint8_t> bytes, std::string* error) override {
    while (!bytes.empty()) {
      const auto received = net::Receive(socket_, bytes.data(), bytes.size());
      if (received > 0) {
        bytes = bytes.subspan(static_cast<std::size_t>(received));
        continue;
      }
      const auto failure = net::LastSocketFailure();
      if (received < 0 && failure == net::SocketFailure::kInterrupted &&
          !shut_.load(std::memory_order_acquire)) {
        continue;
      }
      SetError(error, received == 0
                          ? std::string("TP peer closed the connection")
                      : failure == net::SocketFailure::kTimedOut
                          ? std::string("TP receive timed out")
                          : net::SocketErrorText("TP receive"));
      return false;
    }
    return true;
  }

  void SetReceiveTimeout(std::chrono::milliseconds timeout) override {
    (void)net::SetReceiveTimeout(socket_, Milliseconds(timeout));
  }

  void Shutdown() noexcept override {
    if (!shut_.exchange(true, std::memory_order_acq_rel)) {
      (void)net::ShutdownSocket(socket_, net::ShutdownHow::kReadWrite);
    }
  }

  /// The kernel delivers what was sent after the socket closes.
  bool Drain(std::chrono::milliseconds /*timeout*/) noexcept override {
    return intact() && !shut_.load(std::memory_order_acquire);
  }

  net::Socket watch_socket() const noexcept override { return socket_; }
  bool intact() const noexcept override {
    return !broken_.load(std::memory_order_acquire);
  }

private:
  const net::Socket socket_;
  const bool owned_;
  std::atomic<bool> shut_{false};
  std::atomic<bool> broken_{false};
};

/// The frame stream over a reliable-connected queue pair.
///
/// Each direction is a ring of receive buffers the receiver posts and the
/// sender fills with SENDs, in order; a frame longer than a buffer spans
/// several. The sender may have as many sends unconsumed as the receiver has
/// buffers: the receiver writes its consumed count into the sender's credit
/// word with an RDMA write after each quarter of its ring, and the sender
/// waits for room. Writes and sends complete on the send queue, which the
/// sending and the receiving thread share under `post_mutex_`.
class RdmaLink final : public TpLink {
public:
  static constexpr std::uint32_t kSendSlots = 16;
  static constexpr std::uint32_t kCreditSlots = 16;
  static constexpr std::uint64_t kSendTag = 1ULL << 62;
  static constexpr std::uint64_t kCreditTag = 1ULL << 61;

  RdmaLink(net::Socket watch, std::chrono::milliseconds send_timeout)
      : watch_(watch), send_timeout_(send_timeout) {}

  ~RdmaLink() override {
    Shutdown();
    // The queue pair goes before the memory it may still touch.
    queue_.reset();
    net::CloseSocket(watch_);
  }

  /// Creates the queue pair and rings and posts every receive buffer.
  bool Prepare(const TpLinkOptions& options, GufoTpLinkInfo* local,
               std::string* error) {
    if (options.rdma_slots < 2 || options.rdma_slots > 1024 ||
        options.rdma_slot_bytes < 4096 ||
        (options.rdma_slot_bytes & (options.rdma_slot_bytes - 1)) != 0) {
      SetError(error, "TP RDMA ring options are invalid");
      return false;
    }
    device_ = platform::rdma::Device::Open(
        options.rdma_device, options.rdma_port, options.rdma_gid_index, error);
    if (!device_) {
      return false;
    }
    slots_ = options.rdma_slots;
    slot_bytes_ = options.rdma_slot_bytes;
    queue_ = platform::rdma::QueuePair::Create(
        *device_, kSendSlots + kCreditSlots, slots_, error);
    receive_ring_ = platform::rdma::Region::Register(
        *device_, std::size_t{slots_} * slot_bytes_, false, error);
    send_ring_ = queue_ ? platform::rdma::Region::Register(
                              *device_, std::size_t{kSendSlots} * slot_bytes_,
                              false, error)
                        : nullptr;
    credit_in_ = send_ring_ ? platform::rdma::Region::Register(
                                  *device_, sizeof(std::uint64_t), true, error)
                            : nullptr;
    credit_out_ =
        credit_in_
            ? platform::rdma::Region::Register(
                  *device_, kCreditSlots * sizeof(std::uint64_t), false, error)
            : nullptr;
    if (!queue_ || !receive_ring_ || !credit_out_) {
      return false;
    }
    for (std::uint32_t slot = 0; slot < slots_; ++slot) {
      if (!queue_->PostReceive(slot, *receive_ring_,
                               std::size_t{slot} * slot_bytes_, slot_bytes_,
                               error)) {
        return false;
      }
    }
    *local = GufoTpLinkInfo{};
    std::memcpy(local->gid, device_->gid().data(), sizeof(local->gid));
    local->qp_number = queue_->number();
    local->packet_sequence = queue_->packet_sequence();
    local->slots = slots_;
    local->slot_bytes = slot_bytes_;
    local->mtu = device_->mtu();
    local->credit_address = credit_in_->address();
    local->credit_key = credit_in_->remote_key();
    return true;
  }

  bool Connect(const GufoTpLinkInfo& peer, std::string* error) {
    platform::rdma::Peer remote;
    std::memcpy(remote.gid.data(), peer.gid, remote.gid.size());
    remote.qp_number = peer.qp_number;
    remote.packet_sequence = peer.packet_sequence;
    remote.mtu = peer.mtu;
    peer_slots_ = peer.slots;
    peer_slot_bytes_ = peer.slot_bytes;
    peer_credit_address_ = peer.credit_address;
    peer_credit_key_ = peer.credit_key;
    return queue_->Connect(remote, error);
  }

  bool Send(std::span<const std::uint8_t> bytes, std::string* error) override {
    const auto deadline = Clock::now() + send_timeout_;
    while (!bytes.empty()) {
      const std::size_t chunk = std::min<std::size_t>(
          bytes.size(), std::min(slot_bytes_, peer_slot_bytes_));
      // Room on both sides: an unconsumed peer buffer, a free send buffer.
      std::uint64_t spins = 0;
      for (;;) {
        if (shut_.load(std::memory_order_acquire)) {
          return Fail("TP connection is shut down", error);
        }
        {
          const std::lock_guard<std::mutex> lock(post_mutex_);
          if (!ReapLocked(error)) {
            return Fail(error != nullptr ? *error : "", error);
          }
          if (sent_ - PeerConsumed() < peer_slots_ &&
              sends_in_flight_ < kSendSlots) {
            break;
          }
        }
        if (Clock::now() >= deadline) {
          return Fail("TP send timed out: the peer stopped reading", error);
        }
        std::string reason;
        if (net::PeerClosed(watch_, 0, &reason)) {
          return Fail("TP peer closed the connection: " + reason, error);
        }
        // Spin briefly for a credit that is on its way, then yield the core.
        if (++spins > 256) {
          std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
      }
      const std::uint32_t slot = next_send_slot_;
      next_send_slot_ = (next_send_slot_ + 1) % kSendSlots;
      std::memcpy(send_ring_->data() + std::size_t{slot} * slot_bytes_,
                  bytes.data(), chunk);
      {
        const std::lock_guard<std::mutex> lock(post_mutex_);
        if (!queue_->PostSend(kSendTag | slot, *send_ring_,
                              std::size_t{slot} * slot_bytes_,
                              static_cast<std::uint32_t>(chunk), error)) {
          return Fail(error != nullptr ? *error : "", error);
        }
        ++sends_in_flight_;
        ++sent_;
      }
      bytes = bytes.subspan(chunk);
    }
    return true;
  }

  bool Receive(std::span<std::uint8_t> bytes, std::string* error) override {
    while (!bytes.empty()) {
      if (current_ == nullptr && !NextBuffer(error)) {
        return false;
      }
      const std::size_t take = std::min<std::size_t>(
          bytes.size(), current_->bytes - current_offset_);
      std::memcpy(bytes.data(),
                  receive_ring_->data() +
                      std::size_t{current_->slot} * slot_bytes_ +
                      current_offset_,
                  take);
      bytes = bytes.subspan(take);
      current_offset_ += take;
      if (current_offset_ == current_->bytes && !Recycle(error)) {
        return false;
      }
    }
    return true;
  }

  void SetReceiveTimeout(std::chrono::milliseconds timeout) override {
    receive_timeout_ = timeout;
  }

  void Shutdown() noexcept override {
    if (!shut_.exchange(true, std::memory_order_acq_rel)) {
      if (queue_) {
        queue_->Interrupt();
      }
      (void)net::ShutdownSocket(watch_, net::ShutdownHow::kReadWrite);
    }
  }

  /// Destroying the queue pair drops sends the peer has not acknowledged.
  bool Drain(std::chrono::milliseconds timeout) noexcept override {
    const auto deadline = Clock::now() + timeout;
    while (intact() && !shut_.load(std::memory_order_acquire)) {
      {
        const std::lock_guard<std::mutex> lock(post_mutex_);
        if (!ReapLocked(nullptr)) {
          return false;
        }
        if (sends_in_flight_ == 0) {
          return true;
        }
      }
      if (Clock::now() >= deadline || net::PeerClosed(watch_, 0, nullptr)) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return false;
  }

  net::Socket watch_socket() const noexcept override { return watch_; }
  bool intact() const noexcept override {
    return !broken_.load(std::memory_order_acquire);
  }

private:
  struct Arrived {
    std::uint32_t slot;
    std::uint32_t bytes;
  };

  bool Fail(std::string message, std::string* error) {
    broken_.store(true, std::memory_order_release);
    if (!message.empty()) {
      SetError(error, std::move(message));
    }
    return false;
  }

  /// The peer's consumed count, which its RDMA writes update in place.
  [[nodiscard]] std::uint64_t PeerConsumed() const noexcept {
    const auto* word =
        reinterpret_cast<const std::uint64_t*>(credit_in_->data());
    // An aligned 8-byte word: the NIC's write lands whole.
    return std::atomic_ref<std::uint64_t>(*const_cast<std::uint64_t*>(word))
        .load(std::memory_order_acquire);
  }

  /// Retires completed sends and credit writes.
  bool ReapLocked(std::string* error) {
    std::array<platform::rdma::Completion, 16> done{};
    for (;;) {
      const int found = queue_->PollSend(done.data(), done.size(), error);
      if (found < 0) {
        return false;
      }
      for (int at = 0; at < found; ++at) {
        if ((done[at].id & kSendTag) != 0) {
          --sends_in_flight_;
        } else {
          --credits_in_flight_;
        }
      }
      if (found < static_cast<int>(done.size())) {
        return true;
      }
    }
  }

  bool NextBuffer(std::string* error) {
    const auto deadline = receive_timeout_.count() == 0
                              ? Clock::time_point::max()
                              : Clock::now() + receive_timeout_;
    std::array<platform::rdma::Completion, 16> done{};
    bool peer_closed = false;
    while (arrived_.empty()) {
      if (shut_.load(std::memory_order_acquire)) {
        return Fail("TP connection is shut down", error);
      }
      const int found = queue_->PollReceive(done.data(), done.size(), error);
      if (found < 0) {
        return Fail(error != nullptr ? *error : "", error);
      }
      for (int at = 0; at < found; ++at) {
        arrived_.push_back(
            {static_cast<std::uint32_t>(done[at].id), done[at].bytes});
      }
      if (found > 0) {
        break;
      }
      if (peer_closed) {
        return Fail("TP peer closed the connection", error);
      }
      const auto now = Clock::now();
      if (now >= deadline) {
        // Nothing was cut: the link stays intact, as on TCP.
        SetError(error, "TP receive timed out");
        return false;
      }
      const int wait =
          deadline == Clock::time_point::max()
              ? -1
              : Milliseconds(std::chrono::ceil<std::chrono::milliseconds>(
                    deadline - now));
      switch (queue_->WaitReceive(wait, watch_, error)) {
        case platform::rdma::Wait::kCompletion:
        case platform::rdma::Wait::kTimeout:
          break;
        case platform::rdma::Wait::kInterrupted:
          return Fail("TP connection is shut down", error);
        case platform::rdma::Wait::kPeerClosed:
          // Its last frame may have arrived since the poll above.
          peer_closed = true;
          break;
        case platform::rdma::Wait::kError:
          return Fail(error != nullptr ? *error : "", error);
      }
    }
    current_storage_ = arrived_.front();
    arrived_.pop_front();
    current_ = &current_storage_;
    current_offset_ = 0;
    if (current_->bytes == 0 || current_->slot >= slots_) {
      return Fail("TP RDMA link received an empty or unknown buffer", error);
    }
    return true;
  }

  /// Hands a consumed buffer back to the queue and, after each quarter of
  /// the ring, tells the sender.
  bool Recycle(std::string* error) {
    const std::uint32_t slot = current_->slot;
    current_ = nullptr;
    const std::lock_guard<std::mutex> lock(post_mutex_);
    if (!queue_->PostReceive(slot, *receive_ring_,
                             std::size_t{slot} * slot_bytes_, slot_bytes_,
                             error)) {
      return Fail(error != nullptr ? *error : "", error);
    }
    ++consumed_;
    if (consumed_ - reported_ < std::max<std::uint32_t>(1, slots_ / 4)) {
      return true;
    }
    // Credit writes complete on the shared send queue; bound them.
    while (credits_in_flight_ >= kCreditSlots) {
      if (!ReapLocked(error)) {
        return Fail(error != nullptr ? *error : "", error);
      }
      if (shut_.load(std::memory_order_acquire)) {
        return Fail("TP connection is shut down", error);
      }
    }
    const std::uint32_t source = next_credit_slot_;
    next_credit_slot_ = (next_credit_slot_ + 1) % kCreditSlots;
    auto* words = reinterpret_cast<std::uint64_t*>(credit_out_->data());
    words[source] = consumed_;
    if (!queue_->PostWrite(kCreditTag | source, *credit_out_,
                           std::size_t{source} * sizeof(std::uint64_t),
                           sizeof(std::uint64_t), peer_credit_address_,
                           peer_credit_key_, error)) {
      return Fail(error != nullptr ? *error : "", error);
    }
    ++credits_in_flight_;
    reported_ = consumed_;
    return true;
  }

  const net::Socket watch_;
  const std::chrono::milliseconds send_timeout_;
  std::chrono::milliseconds receive_timeout_{0};
  std::unique_ptr<platform::rdma::Device> device_;
  std::unique_ptr<platform::rdma::Region> receive_ring_, send_ring_, credit_in_,
      credit_out_;
  std::unique_ptr<platform::rdma::QueuePair> queue_;
  std::uint32_t slots_{0}, slot_bytes_{0};
  std::uint32_t peer_slots_{0}, peer_slot_bytes_{0}, peer_credit_key_{0};
  std::uint64_t peer_credit_address_{0};
  std::atomic<bool> shut_{false}, broken_{false};
  std::mutex post_mutex_;
  // Send side, guarded by post_mutex_ where the receive side also reaps.
  std::uint64_t sent_{0};
  std::uint32_t sends_in_flight_{0}, credits_in_flight_{0};
  std::uint32_t next_send_slot_{0}, next_credit_slot_{0};
  // Receive side.
  std::deque<Arrived> arrived_;
  Arrived current_storage_{};
  Arrived* current_{nullptr};
  std::size_t current_offset_{0};
  std::uint64_t consumed_{0}, reported_{0};
};

/// The bootstrap connection while the ranks prove the token: raw bytes, all
/// of them by `deadline`. The socket timeout is re-armed to the time left
/// before every call, so a peer that trickles bytes cannot stretch it.
struct RawIo {
  net::Socket socket;
  Clock::time_point deadline;
  /// The last failure was the deadline passing (not a refusal).
  bool timed_out{false};
  /// Rank 1: rank 0's hello arrived, so rank 0 is working on this
  /// connection and a new one would race it.
  bool answered{false};
  /// Rank 1: how far the deadline may move once rank 0 answered.
  Clock::time_point cap{Clock::time_point::min()};

  bool Arm(std::string* error) {
    const auto left =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
    if (left.count() <= 0) {
      timed_out = true;
      SetError(error, "TP peer did not answer in time");
      return false;
    }
    (void)net::SetSocketTimeouts(socket, Milliseconds(left));
    return true;
  }

  bool Send(std::span<const std::uint8_t> bytes, std::string* error) {
    while (!bytes.empty()) {
      if (!Arm(error)) {
        return false;
      }
      const auto sent = net::SendNoSignal(socket, bytes.data(), bytes.size());
      if (sent > 0) {
        bytes = bytes.subspan(static_cast<std::size_t>(sent));
      } else if (const auto failure = net::LastSocketFailure();
                 !(sent < 0 && failure == net::SocketFailure::kInterrupted)) {
        timed_out = sent < 0 && failure == net::SocketFailure::kTimedOut;
        SetError(error, timed_out
                            ? std::string("TP peer did not answer in time")
                            : net::SocketErrorText("TP send"));
        return false;
      }
    }
    return true;
  }

  bool Receive(std::span<std::uint8_t> bytes, std::string* error) {
    while (!bytes.empty()) {
      if (!Arm(error)) {
        return false;
      }
      const auto received = net::Receive(socket, bytes.data(), bytes.size());
      if (received > 0) {
        bytes = bytes.subspan(static_cast<std::size_t>(received));
      } else if (received == 0) {
        SetError(error, "TP peer closed the connection");
        return false;
      } else if (const auto failure = net::LastSocketFailure();
                 failure != net::SocketFailure::kInterrupted) {
        timed_out = failure == net::SocketFailure::kTimedOut;
        SetError(error, timed_out
                            ? std::string("TP peer did not answer in time")
                            : net::SocketErrorText("TP receive"));
        return false;
      }
    }
    return true;
  }
};

/// What every rank checks before it touches the network.
bool CheckOptions(const TpLinkOptions& options, std::string* error) {
  if (options.token.size() < GUFO_TP_MIN_TOKEN_BYTES ||
      options.token.size() > GUFO_TP_MAX_TOKEN_BYTES) {
    SetError(error, "TP token must be " +
                        std::to_string(GUFO_TP_MIN_TOKEN_BYTES) + " to " +
                        std::to_string(GUFO_TP_MAX_TOKEN_BYTES) +
                        " bytes, not " + std::to_string(options.token.size()));
    return false;
  }
  if (options.transport == TpTransport::kRdma && options.rdma_device.empty()) {
    SetError(error, "TP RDMA transport needs a device");
    return false;
  }
  return true;
}

struct Handshake {
  GufoTpHandshake* handle{nullptr};
  ~Handshake() { gufo_tp_handshake_free(handle); }
};

bool Check(GufoTpStatus status, const std::string& message, const char* what,
           std::string* error) {
  if (status == GUFO_TP_OK) {
    return true;
  }
  SetError(error, std::string(what) + ": " + TpStatusText(status, message));
  return false;
}

/// Proves the token in both directions over `socket`; rank 0 answers only a
/// peer that proved it first.
bool Prove(TpChannelId channel, std::uint8_t rank, RawIo& io,
           const TpLinkOptions& options, TpSession* session,
           std::string* error) {
  std::array<std::uint8_t, GUFO_TP_NONCE_BYTES> nonce{};
  if (!platform::FillRandomBytes(nonce)) {
    SetError(error, "TP nonce generation failed");
    return false;
  }
  std::string message;
  Handshake handshake{gufo_tp_handshake_new(
      channel, rank,
      reinterpret_cast<const std::uint8_t*>(options.token.data()),
      options.token.size(), nonce.data(), TpErrorSink(&message))};
  if (handshake.handle == nullptr) {
    SetError(error, message.empty() ? "TP handshake setup failed" : message);
    return false;
  }
  std::array<std::uint8_t, GUFO_TP_HELLO_BYTES> hello{}, peer_hello{};
  std::array<std::uint8_t, GUFO_TP_PROOF_BYTES> proof{};
  (void)gufo_tp_handshake_hello(handshake.handle, hello.data());
  const auto check_peer_hello = [&] {
    return Check(
        gufo_tp_handshake_peer_hello(handshake.handle, peer_hello.data(),
                                     peer_hello.size(), TpErrorSink(&message)),
        message, "TP pairing", error);
  };
  if (rank == 1) {
    if (!io.Send(hello, error) || !io.Receive(peer_hello, error)) {
      return false;
    }
    io.answered = true;
    // Rank 0 now gives this connection its proof timeout; rank 1 does too,
    // however long it waited to be accepted.
    io.deadline = std::max(
        io.deadline, std::min(Clock::now() + options.proof_timeout, io.cap));
    if (!check_peer_hello() ||
        !Check(gufo_tp_handshake_proof(handshake.handle, proof.data(),
                                       TpErrorSink(&message)),
               message, "TP pairing", error) ||
        !io.Send(proof, error)) {
      return false;
    }
    std::string closed;
    if (!io.Receive(proof, &closed)) {
      SetError(error, io.timed_out
                          ? closed
                          : "TP rank 0 refused this rank's token (" + closed +
                                "): both ranks need the same token");
      return false;
    }
  } else {
    if (!io.Receive(peer_hello, error) || !check_peer_hello() ||
        !io.Send(hello, error) || !io.Receive(proof, error)) {
      return false;
    }
  }
  if (!Check(gufo_tp_handshake_check_proof(handshake.handle, proof.data(),
                                           proof.size(), TpErrorSink(&message)),
             message, "TP pairing", error)) {
    return false;
  }
  if (rank == 0 &&
      (!Check(gufo_tp_handshake_proof(handshake.handle, proof.data(),
                                      TpErrorSink(&message)),
              message, "TP pairing", error) ||
       !io.Send(proof, error))) {
    return false;
  }
  GufoTpSealer* sealer = nullptr;
  GufoTpOpener* opener = nullptr;
  if (!Check(gufo_tp_handshake_finish(handshake.handle, &sealer, &opener,
                                      TpErrorSink(&message)),
             message, "TP pairing", error)) {
    return false;
  }
  *session = TpSession(sealer, opener);
  return true;
}

/// Moves a proven connection onto its transport, once `settle` (when set)
/// had its say over it. Owns `socket` from the call on, and has closed it
/// when it returns false.
bool Establish(std::uint8_t rank, net::Socket socket,
               const TpLinkOptions& given, TpPairing* pairing,
               std::string* error) {
  TpLinkOptions options = given;
  if (options.settle) {
    TcpLink proven(socket, options.proof_timeout, /*owned=*/false);
    proven.SetReceiveTimeout(options.proof_timeout);
    if (!options.settle(proven, pairing->session, options, error) ||
        !CheckOptions(options, error)) {
      net::CloseSocket(socket);
      return false;
    }
  }
  if (options.transport == TpTransport::kTcp) {
    pairing->link = std::make_unique<TcpLink>(socket, options.send_timeout);
    return true;
  }
  auto link = std::make_unique<RdmaLink>(socket, options.send_timeout);
  GufoTpLinkInfo local{};
  if (!link->Prepare(options, &local, error)) {
    return false;
  }
  // Each rank describes its receive queue over the proven TCP connection,
  // under the session's frame keys, then both connect their queue pairs and
  // meet once more over TCP so neither sends before the other can receive.
  TcpLink bootstrap(socket, options.proof_timeout, /*owned=*/false);
  bootstrap.SetReceiveTimeout(options.proof_timeout);
  TpFramer framer(bootstrap, pairing->session);
  GufoTpLinkInfo peer{};
  std::uint64_t sequence = 0;
  std::vector<std::uint8_t> body;
  std::string message;
  const auto send = [&] {
    return framer.Send(
        [&](GufoTpSink frame, GufoTpSink sink) {
          return gufo_tp_seal_link(pairing->session.sealer(), &local, frame,
                                   sink);
        },
        error);
  };
  const auto receive = [&] {
    return framer.Receive(GUFO_TP_FRAME_LINK, &sequence, &body, error) &&
           Check(gufo_tp_open_link(pairing->session.opener(), body.data(),
                                   body.size(), &peer, TpErrorSink(&message)),
                 message, "TP RDMA link", error);
  };
  bool ok = rank == 0 ? receive() && send() : send() && receive();
  if (!ok && error != nullptr) {
    *error += " (RDMA link setup)";
  }
  ok = ok && link->Connect(peer, error);
  std::array<std::uint8_t, 1> ready{1};
  RawIo io{socket, Clock::now() + options.proof_timeout};
  ok = ok && io.Send(ready, error) && io.Receive(ready, error);
  // The link owns the socket from here on, also when it failed.
  if (!ok) {
    return false;
  }
  pairing->link = std::move(link);
  return true;
}

}  // namespace

TpSession::TpSession(GufoTpSealer* sealer, GufoTpOpener* opener) noexcept
    : sealer_(sealer), opener_(opener) {}

TpSession::~TpSession() {
  gufo_tp_sealer_free(sealer_);
  gufo_tp_opener_free(opener_);
}

TpSession::TpSession(TpSession&& other) noexcept
    : sealer_(std::exchange(other.sealer_, nullptr)),
      opener_(std::exchange(other.opener_, nullptr)) {}

TpSession& TpSession::operator=(TpSession&& other) noexcept {
  if (this != &other) {
    gufo_tp_sealer_free(sealer_);
    gufo_tp_opener_free(opener_);
    sealer_ = std::exchange(other.sealer_, nullptr);
    opener_ = std::exchange(other.opener_, nullptr);
  }
  return *this;
}

GufoTpSink TpErrorSink(std::string* error) noexcept {
  return GufoTpSink{error, &AppendText};
}

std::string TpStatusText(int status, const std::string& message) {
  if (!message.empty()) {
    return message;
  }
  switch (status) {
    case GUFO_TP_AUTHENTICATION:
      return "TP frame failed its integrity check";
    case GUFO_TP_STATE:
      return "TP channel refused an earlier frame";
    case GUFO_TP_MEMORY:
      return "TP frame buffer allocation failed";
    case GUFO_TP_STOPPED:
      return "TP frame was not delivered";
    default:
      return "TP protocol failure " + std::to_string(status);
  }
}

net::Socket TpBind(const TpLinkOptions& options, std::string* error) {
  if (!CheckOptions(options, error)) {
    return net::kInvalidSocket;
  }
  if (options.bind_address.empty()) {
    SetError(error, "TP rank 0 needs an address to listen on");
    return net::kInvalidSocket;
  }
  return net::ListenTcp(options.bind_address, options.port, 8, error);
}

bool TpListen(TpChannelId channel, const TpLinkOptions& options,
              TpPairing* pairing, std::string* error) {
  const net::Socket listener = TpBind(options, error);
  return listener != net::kInvalidSocket &&
         TpAccept(channel, listener, options, pairing, error);
}

bool TpAccept(TpChannelId channel, net::Socket listener,
              const TpLinkOptions& options, TpPairing* pairing,
              std::string* error) {
  struct Closer {
    net::Socket socket;
    ~Closer() { net::CloseSocket(socket); }
  } closer{listener};
  pairing->port = net::LocalPort(listener);
  const auto deadline = Clock::now() + options.pair_timeout;
  std::string last_refusal;
  for (;;) {
    const auto left =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
    if (left.count() <= 0) {
      SetError(error,
               "TP rank 1 did not pair within the timeout" +
                   (last_refusal.empty()
                        ? std::string()
                        : " (last refused connection: " + last_refusal + ")"));
      return false;
    }
    const auto ready = net::WaitReadable(listener, Milliseconds(left));
    if (ready == net::WaitResult::kTimeout) {
      continue;
    }
    if (ready == net::WaitResult::kError) {
      SetError(error, net::SocketErrorText("TP accept"));
      return false;
    }
    const net::Socket socket = net::AcceptConnection(listener);
    if (socket == net::kInvalidSocket) {
      // Reset before it was accepted, or out of descriptors: the latter
      // keeps the listener readable, so pause instead of spinning.
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    Configure(socket);
    // A connection that does not prove the token in time is dropped; the
    // next one gets its own chance. The whole proof shares one deadline.
    RawIo io{socket, std::min(Clock::now() + options.proof_timeout, deadline)};
    std::string refusal;
    if (!Prove(channel, 0, io, options, &pairing->session, &refusal)) {
      Logger::Warn("tp", "event=tp_pairing_refused reason=\"" + refusal + "\"");
      last_refusal = refusal;
      net::CloseSocket(socket);
      continue;
    }
    if (!Establish(0, socket, options, pairing, error)) {
      return false;
    }
    return true;
  }
}

bool TpConnect(TpChannelId channel, const TpLinkOptions& options,
               TpPairing* pairing, std::string* error) {
  if (!CheckOptions(options, error)) {
    return false;
  }
  if (options.host.empty()) {
    SetError(error, "TP rank 1 needs rank 0's address");
    return false;
  }
  const auto deadline = Clock::now() + options.pair_timeout;
  for (;;) {
    net::Socket socket = net::kInvalidSocket;
    for (;;) {
      std::string failure;
      socket = net::ConnectTcp(options.host, options.port, 1000, &failure);
      if (socket != net::kInvalidSocket) {
        break;
      }
      if (Clock::now() >= deadline) {
        SetError(error, "TP rank 0 is not reachable: " + failure);
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    Configure(socket);
    // Rank 0 proves one connection at a time, each for up to proof_timeout,
    // so this one may wait behind strangers; when rank 0 has not started on
    // it in time, connect again until the pairing deadline. Once rank 0
    // answered, a timeout or a refused token fails at once.
    RawIo io{socket,
             std::min(Clock::now() + options.proof_timeout * 3, deadline)};
    io.cap = deadline;
    if (!Prove(channel, 1, io, options, &pairing->session, error)) {
      net::CloseSocket(socket);
      if (io.timed_out && !io.answered && Clock::now() < deadline) {
        continue;
      }
      return false;
    }
    return Establish(1, socket, options, pairing, error);
  }
}

GufoTpSink TpFramer::FrameSink(Sink* sink) noexcept {
  return GufoTpSink{
      sink,
      [](void* context, const std::uint8_t* data,
         std::size_t len) noexcept -> int {
        auto* state = static_cast<Sink*>(context);
        try {
          return state->framer->link_.Send({data, len}, &state->error) ? 0 : 1;
        } catch (...) {
          state->error = "TP send failed";
          return 1;
        }
      }};
}

GufoTpSink TpFramer::ErrorSink(Sink* sink) noexcept {
  return TpErrorSink(&sink->error);
}

bool TpFramer::Finish(int status, Sink& sink, std::string* error) {
  if (status == GUFO_TP_OK) {
    return true;
  }
  SetError(error, TpStatusText(status, sink.error));
  return false;
}

bool TpFramer::Receive(std::uint16_t kind, std::uint64_t* sequence,
                       std::vector<std::uint8_t>* body, std::string* error) {
  std::array<std::uint8_t, GUFO_TP_HEADER_BYTES> header{};
  if (!link_.Receive(header, error)) {
    return false;
  }
  std::size_t bytes = 0;
  std::string message;
  const auto status =
      gufo_tp_open_header(session_.opener(), header.data(), header.size(), kind,
                          sequence, &bytes, TpErrorSink(&message));
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, message));
    return false;
  }
  try {
    body->resize(bytes);
  } catch (const std::bad_alloc&) {
    SetError(error, "TP frame of " + std::to_string(bytes) +
                        " bytes does not fit in memory");
    return false;
  }
  return link_.Receive(*body, error);
}

}  // namespace gufo::server

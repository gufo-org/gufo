#include "src/serving/text/tp_link.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string_view>
#include <thread>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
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

void Tell(GufoTpSink sink, std::string_view text) noexcept {
  (void)sink.write(sink.context,
                   reinterpret_cast<const std::uint8_t*>(text.data()),
                   text.size());
}

std::string String(GufoTpText text) {
  return text.len == 0
             ? std::string()
             : std::string(reinterpret_cast<const char*>(text.data), text.len);
}

GufoTpText Lend(const std::string& text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

net::Socket FromRust(std::int64_t socket) noexcept {
  return static_cast<net::Socket>(socket);
}

std::int64_t ToRust(net::Socket socket) noexcept {
  return static_cast<std::int64_t>(socket);
}

/// Runs a callback that reports its error; an exception, which only an
/// allocation raises here, becomes one.
template<class R, class F>
R Reported(R failed, GufoTpSink error, F&& call) noexcept {
  try {
    std::string message;
    const R result = call(&message);
    if (result == failed) {
      Tell(error, message);
    }
    return result;
  } catch (...) {
    Tell(error, "TP connection ran out of memory");
    return failed;
  }
}

int FailureCode() noexcept {
  switch (net::LastSocketFailure()) {
    case net::SocketFailure::kInterrupted:
      return GUFO_TP_SOCKET_INTERRUPTED;
    case net::SocketFailure::kTimedOut:
      return GUFO_TP_SOCKET_TIMED_OUT;
    case net::SocketFailure::kOther:
      break;
  }
  return GUFO_TP_SOCKET_OTHER;
}

/// The sockets of the Rust side.
constexpr GufoTpNet kNet{
    .send = [](std::int64_t socket, const std::uint8_t* data, std::size_t len,
               int* failure) noexcept -> std::int64_t {
      const auto sent = net::SendNoSignal(FromRust(socket), data, len);
      if (sent < 0) {
        *failure = FailureCode();
      }
      return sent;
    },
    .receive = [](std::int64_t socket, std::uint8_t* data, std::size_t len,
                  int* failure) noexcept -> std::int64_t {
      const auto received = net::Receive(FromRust(socket), data, len);
      if (received < 0) {
        *failure = FailureCode();
      }
      return received;
    },
    .error_text =
        [](GufoTpText operation, GufoTpSink text) noexcept {
          // Copying the name could change the error: read it first.
          const auto* name = reinterpret_cast<const char*>(operation.data);
          char bounded[32] = {};
          std::memcpy(bounded, name,
                      std::min(operation.len, sizeof(bounded) - 1));
          try {
            Tell(text, net::SocketErrorText(bounded));
          } catch (...) {
            Tell(text, bounded);
          }
        },
    .set_timeouts =
        [](std::int64_t socket, int milliseconds) noexcept {
          (void)net::SetSocketTimeouts(FromRust(socket), milliseconds);
        },
    .set_receive_timeout =
        [](std::int64_t socket, int milliseconds) noexcept {
          (void)net::SetReceiveTimeout(FromRust(socket), milliseconds);
        },
    .shut_down =
        [](std::int64_t socket) noexcept {
          (void)net::ShutdownSocket(FromRust(socket),
                                    net::ShutdownHow::kReadWrite);
        },
    .close =
        [](std::int64_t socket) noexcept {
          net::CloseSocket(FromRust(socket));
        },
    .listen = [](GufoTpText address, std::uint16_t port, int backlog,
                 GufoTpSink error) noexcept -> std::int64_t {
      return Reported<std::int64_t>(-1, error, [&](std::string* message) {
        return ToRust(net::ListenTcp(String(address), port, backlog, message));
      });
    },
    .local_port = [](std::int64_t listener) noexcept -> std::uint16_t {
      return net::LocalPort(FromRust(listener));
    },
    .wait_readable = [](std::int64_t socket, int milliseconds) noexcept -> int {
      switch (net::WaitReadable(FromRust(socket), milliseconds)) {
        case net::WaitResult::kReady:
          return 1;
        case net::WaitResult::kTimeout:
          return 0;
        case net::WaitResult::kError:
          break;
      }
      return -1;
    },
    .peer_closed = [](std::int64_t socket, int milliseconds,
                      GufoTpSink reason) noexcept -> int {
      try {
        std::string text;
        if (!net::PeerClosed(FromRust(socket), milliseconds, &text)) {
          return 0;
        }
        Tell(reason, text);
      } catch (...) {
        // A reason that cannot be allocated is lost, not the end itself.
      }
      return 1;
    },
    .accept = [](std::int64_t listener) noexcept -> std::int64_t {
      return ToRust(net::AcceptConnection(FromRust(listener)));
    },
    .connect = [](GufoTpText host, std::uint16_t port, int milliseconds,
                  GufoTpSink error) noexcept -> std::int64_t {
      return Reported<std::int64_t>(-1, error, [&](std::string* message) {
        return ToRust(
            net::ConnectTcp(String(host), port, milliseconds, message));
      });
    },
    // Keepalive after one idle minute, then every ten seconds: a dead host is
    // reported about two minutes after it stops answering. Large buffers
    // carry a checkpoint notice at the link's rate over its latency.
    .configure =
        [](std::int64_t socket) noexcept {
          net::ConfigureStream(FromRust(socket), 16 << 20, 60, 10, 6);
        },
    .random = [](std::uint8_t* data, std::size_t len) noexcept -> int {
      return platform::FillRandomBytes({data, len}) ? 1 : 0;
    },
    .warn =
        [](GufoTpText message) noexcept {
          try {
            Logger::Warn("tp", String(message));
          } catch (...) {
            // A log line that cannot be allocated is lost.
          }
        },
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
class RdmaLink final {
public:
  static constexpr std::uint32_t kSendSlots = 16;
  static constexpr std::uint32_t kCreditSlots = 16;
  static constexpr std::uint64_t kSendTag = 1ULL << 62;
  static constexpr std::uint64_t kCreditTag = 1ULL << 61;

  RdmaLink(net::Socket watch, std::chrono::milliseconds send_timeout)
      : watch_(watch), send_timeout_(send_timeout) {}

  ~RdmaLink() {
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

  bool Send(std::span<const std::uint8_t> bytes, std::string* error) {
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

  bool Receive(std::span<std::uint8_t> bytes, std::string* error) {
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

  void SetReceiveTimeout(std::chrono::milliseconds timeout) {
    receive_timeout_ = timeout;
  }

  void Shutdown() noexcept {
    if (!shut_.exchange(true, std::memory_order_acq_rel)) {
      if (queue_) {
        queue_->Interrupt();
      }
      (void)net::ShutdownSocket(watch_, net::ShutdownHow::kReadWrite);
    }
  }

  /// Destroying the queue pair drops sends the peer has not acknowledged.
  bool Drain(std::chrono::milliseconds timeout) noexcept {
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

  net::Socket watch_socket() const noexcept { return watch_; }
  bool intact() const noexcept {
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

GufoTpForeignLink Describe(RdmaLink* link) noexcept {
  return GufoTpForeignLink{
      .context = link,
      .connect = [](void* context, const GufoTpLinkInfo* peer,
                    GufoTpSink error) noexcept -> int {
        return Reported(0, error, [&](std::string* message) {
          return static_cast<RdmaLink*>(context)->Connect(*peer, message) ? 1
                                                                          : 0;
        });
      },
      .send = [](void* context, const std::uint8_t* data, std::size_t len,
                 GufoTpSink error) noexcept -> int {
        return Reported(0, error, [&](std::string* message) {
          return static_cast<RdmaLink*>(context)->Send({data, len}, message)
                     ? 1
                     : 0;
        });
      },
      .receive = [](void* context, std::uint8_t* data, std::size_t len,
                    GufoTpSink error) noexcept -> int {
        return Reported(0, error, [&](std::string* message) {
          return static_cast<RdmaLink*>(context)->Receive({data, len}, message)
                     ? 1
                     : 0;
        });
      },
      .set_receive_timeout =
          [](void* context, std::int64_t milliseconds) noexcept {
            static_cast<RdmaLink*>(context)->SetReceiveTimeout(
                std::chrono::milliseconds(milliseconds));
          },
      .shut_down =
          [](void* context) noexcept {
            static_cast<RdmaLink*>(context)->Shutdown();
          },
      .drain = [](void* context, std::int64_t milliseconds) noexcept -> int {
        return static_cast<RdmaLink*>(context)->Drain(
                   std::chrono::milliseconds(milliseconds))
                   ? 1
                   : 0;
      },
      .intact = [](void* context) noexcept -> int {
        return static_cast<RdmaLink*>(context)->intact() ? 1 : 0;
      },
      .free =
          [](void* context) noexcept {
            delete static_cast<RdmaLink*>(context);
          },
      .watch_socket = ToRust(link->watch_socket()),
  };
}

GufoTpTransport Transport(const TpLinkOptions& options) noexcept {
  return {.rdma = options.transport == TpTransport::kRdma ? std::uint8_t{1}
                                                          : std::uint8_t{0},
          .has_device =
              options.rdma_device.empty() ? std::uint8_t{0} : std::uint8_t{1}};
}

GufoTpPairOptions Describe(const TpLinkOptions& options) noexcept {
  return {.bind_address = Lend(options.bind_address),
          .host = Lend(options.host),
          .token = Lend(options.token),
          .pair_timeout = options.pair_timeout.count(),
          .proof_timeout = options.proof_timeout.count(),
          .send_timeout = options.send_timeout.count(),
          .port = options.port,
          .transport = Transport(options)};
}

/// One pairing's hooks. `settle` may throw: that crosses Rust as a failure.
struct PairHooks {
  /// `settle` may change its transport and `rdma_*` fields.
  TpLinkOptions options;
  core::ffi::CallbackFailure failure;

  GufoTpHooks Describe() noexcept {
    return {.context = this,
            .settle = options.settle ? &Settle : nullptr,
            .prepare_rdma = &PrepareRdma};
  }

  static int Settle(void* context, GufoTpLink* link, GufoTpSealer* sealer,
                    GufoTpOpener* opener, GufoTpTransport* transport,
                    GufoTpSink error) noexcept {
    return core::ffi::Call<PairHooks>(context, 0, [&](PairHooks& state) {
      struct Lent {
        TpSession session;
        ~Lent() {
          GufoTpSealer* lent_sealer = nullptr;
          GufoTpOpener* lent_opener = nullptr;
          session.Release(&lent_sealer, &lent_opener);
        }
      } lent{TpSession(sealer, opener)};
      TpLink proven(link, /*owned=*/false);
      std::string message;
      if (!state.options.settle(proven, lent.session, state.options,
                                &message)) {
        Tell(error, message);
        return 0;
      }
      *transport = Transport(state.options);
      return 1;
    });
  }

  static int PrepareRdma(void* context, std::int64_t socket,
                         GufoTpLinkInfo* local, GufoTpForeignLink* link,
                         GufoTpSink error) noexcept {
    auto& options = static_cast<PairHooks*>(context)->options;
    auto* made =
        new (std::nothrow) RdmaLink(FromRust(socket), options.send_timeout);
    if (made == nullptr) {
      net::CloseSocket(FromRust(socket));
      Tell(error, "TP connection ran out of memory");
      return 0;
    }
    std::unique_ptr<RdmaLink> owner(made);
    return Reported(0, error, [&](std::string* message) {
      if (!owner->Prepare(options, local, message)) {
        return 0;
      }
      *link = gufo::server::Describe(owner.release());
      return 1;
    });
  }
};

/// Runs gufo_tp_accept or gufo_tp_connect and takes over its handles.
template<class F>
bool Pair(const TpLinkOptions& options, TpPairing* pairing, std::string* error,
          F&& call) {
  PairHooks hooks{.options = options, .failure = {}};
  const GufoTpPairOptions described = Describe(options);
  GufoTpPairing paired{};
  const bool ok = TpSucceeds(error, [&](GufoTpSink sink) {
    return call(described, hooks.Describe(), &paired, sink);
  });
  hooks.failure.Rethrow();
  if (!ok) {
    return false;
  }
  pairing->session = TpSession(paired.sealer, paired.opener);
  pairing->port = paired.port;
  pairing->link = std::make_unique<TpLink>(paired.link);
  return true;
}

}  // namespace

TpLink::~TpLink() {
  if (owned_) {
    gufo_tp_link_free(handle_);
  }
}

bool TpLink::Send(std::span<const std::uint8_t> bytes, std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_link_send(handle_, bytes.data(), bytes.size(), sink);
  });
}

bool TpLink::Receive(std::span<std::uint8_t> bytes, std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_link_receive(handle_, bytes.data(), bytes.size(), sink);
  });
}

void TpLink::SetReceiveTimeout(std::chrono::milliseconds timeout) {
  gufo_tp_link_set_receive_timeout(handle_, timeout.count());
}

void TpLink::Shutdown() noexcept {
  gufo_tp_link_shut_down(handle_);
}

bool TpLink::Drain(std::chrono::milliseconds timeout) noexcept {
  return gufo_tp_link_drain(handle_, timeout.count()) != 0;
}

net::Socket TpLink::watch_socket() const noexcept {
  return FromRust(gufo_tp_link_watch_socket(handle_));
}

bool TpLink::intact() const noexcept {
  return gufo_tp_link_intact(handle_) != 0;
}

GufoTpLink* TpLink::Release() noexcept {
  owned_ = false;
  return std::exchange(handle_, nullptr);
}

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

const GufoTpNet* TpNet() noexcept {
  return &kNet;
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
  const GufoTpPairOptions described = Describe(options);
  std::int64_t listener = -1;
  (void)TpSucceeds(error, [&](GufoTpSink sink) {
    listener = gufo_tp_bind(TpNet(), &described, sink);
    return listener == -1 ? 0 : 1;
  });
  return FromRust(listener);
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
  return Pair(options, pairing, error,
              [&](const GufoTpPairOptions& described, GufoTpHooks hooks,
                  GufoTpPairing* paired, GufoTpSink sink) {
                return gufo_tp_accept(TpNet(), &described, hooks, channel,
                                      ToRust(listener), paired, sink);
              });
}

bool TpConnect(TpChannelId channel, const TpLinkOptions& options,
               TpPairing* pairing, std::string* error) {
  return Pair(options, pairing, error,
              [&](const GufoTpPairOptions& described, GufoTpHooks hooks,
                  GufoTpPairing* paired, GufoTpSink sink) {
                return gufo_tp_connect(TpNet(), &described, hooks, channel,
                                       paired, sink);
              });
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

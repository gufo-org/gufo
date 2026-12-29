#include "src/serving/text/tp_control.hpp"

#include <gufo/tp_wire.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/serving/text/tp_bulk.hpp"

namespace {

using gufo::server::TpBind;
using gufo::server::TpControlChannel;
using gufo::server::TpControlCommand;
using gufo::server::TpControlCommandKind;
using gufo::server::TpControlConfig;
using gufo::server::TpControlResponse;
using gufo::server::TpControlResponseKind;
using gufo::server::TpInstructionOp;
using gufo::server::TpLinkOptions;
using gufo::server::TpResponseBroker;
using gufo::server::ValidateTpControlCommand;
using gufo::server::ValidateTpControlResponse;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

constexpr std::chrono::milliseconds kShortIoTimeout{100};
const std::string kToken(32, 't');

TpLinkOptions Options(std::string token = kToken) {
  TpLinkOptions options;
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token = std::move(token);
  options.pair_timeout = std::chrono::seconds(5);
  options.proof_timeout = std::chrono::seconds(2);
  return options;
}

/// Pairs rank 0 and rank 1 over loopback.
void MakePair(
    std::shared_ptr<TpControlChannel>* rank0,
    std::shared_ptr<TpControlChannel>* rank1,
    std::chrono::milliseconds send_timeout = std::chrono::minutes(2)) {
  auto options = Options();
  options.send_timeout = send_timeout;
  std::string error;
  const auto listener = TpBind(options, &error);
  Require(listener != gufo::net::kInvalidSocket, "TP bind: " + error);
  options.port = gufo::net::LocalPort(listener);
  std::string connect_error;
  std::thread connector(
      [&] { *rank1 = TpControlChannel::Connect(options, &connect_error); });
  *rank0 = TpControlChannel::Accept(listener, options, &error);
  connector.join();
  Require(*rank0 != nullptr, "TP rank 0 pairs: " + error);
  Require(*rank1 != nullptr, "TP rank 1 pairs: " + connect_error);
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

/// Sends all of `bytes` on a raw socket.
void SendRaw(gufo::net::Socket socket, const void* data, std::size_t bytes) {
  const auto* at = static_cast<const std::uint8_t*>(data);
  while (bytes > 0) {
    const auto sent = gufo::net::SendNoSignal(socket, at, bytes);
    Require(sent > 0, "raw send");
    at += sent;
    bytes -= static_cast<std::size_t>(sent);
  }
}

/// Every byte the peer sends until it closes or `timeout_ms` passes.
std::vector<std::uint8_t> ReadUntilClosed(gufo::net::Socket socket,
                                          int timeout_ms) {
  (void)gufo::net::SetSocketTimeouts(socket, timeout_ms);
  std::vector<std::uint8_t> out;
  std::uint8_t buffer[4096];
  for (;;) {
    const auto received = gufo::net::Receive(socket, buffer, sizeof(buffer));
    if (received <= 0) {
      return out;
    }
    out.insert(out.end(), buffer, buffer + received);
  }
}

/// Rank 0 pairs `options` while `before` runs against its port first.
template<typename Before>
std::shared_ptr<TpControlChannel> PairAfter(TpLinkOptions options,
                                            Before before, std::string* error) {
  const auto listener = TpBind(options, error);
  Require(listener != gufo::net::kInvalidSocket, "TP bind: " + *error);
  options.port = gufo::net::LocalPort(listener);
  std::shared_ptr<TpControlChannel> rank0;
  std::thread acceptor(
      [&] { rank0 = TpControlChannel::Accept(listener, options, error); });
  before(options);
  acceptor.join();
  return rank0;
}

/// The pairing refuses what it must, and a stranger cannot hold rank 0.
void PairingGuards() {
  std::string error;
  {
    auto options = Options();
    options.bind_address.clear();
    const bool refused = TpControlChannel::Listen(options, &error) == nullptr;
    Require(refused && error.find("address") != std::string::npos,
            "TP rank 0 needs an explicit bind address: " + error);
  }
  {
    auto options = Options(std::string(31, 't'));
    options.port = 1;
    const bool refused = TpControlChannel::Connect(options, &error) == nullptr;
    Require(refused && error.find("token") != std::string::npos,
            "TP refuses a token shorter than 32 bytes: " + error);
    options.bind_address = "127.0.0.1";
    const bool listen_refused =
        TpControlChannel::Listen(options, &error) == nullptr;
    Require(listen_refused && error.find("token") != std::string::npos,
            "TP rank 0 refuses a short token too: " + error);
  }
  // A stranger that connects first and says nothing holds the listener only
  // for the proof timeout; rank 1 still pairs well inside the pair timeout.
  {
    auto options = Options();
    options.proof_timeout = std::chrono::milliseconds(300);
    options.pair_timeout = std::chrono::seconds(4);
    gufo::net::Socket silent = gufo::net::kInvalidSocket;
    std::shared_ptr<TpControlChannel> rank1;
    std::string rank1_error;
    const auto started = std::chrono::steady_clock::now();
    auto rank0 = PairAfter(
        options,
        [&](const TpLinkOptions& at) {
          silent = gufo::net::ConnectTcp("127.0.0.1", at.port, 1000, &error);
          Require(silent != gufo::net::kInvalidSocket, "stranger connects");
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          rank1 = TpControlChannel::Connect(at, &rank1_error);
        },
        &error);
    Require(rank0 != nullptr && rank1 != nullptr,
            "TP rank 1 pairs after a silent stranger: " + error + " / " +
                rank1_error);
    Require(
        std::chrono::steady_clock::now() - started < std::chrono::seconds(2),
        "a silent stranger holds rank 0 only for the proof timeout");
    gufo::net::CloseSocket(silent);
  }
  // A stranger that trickles one byte at a time, each well inside the proof
  // timeout, still has only the proof timeout for the whole proof.
  {
    auto options = Options();
    options.proof_timeout = std::chrono::milliseconds(300);
    options.pair_timeout = std::chrono::seconds(4);
    std::atomic<bool> stop{false};
    std::thread trickler;
    std::shared_ptr<TpControlChannel> rank1;
    std::string rank1_error;
    const auto started = std::chrono::steady_clock::now();
    auto rank0 = PairAfter(
        options,
        [&](const TpLinkOptions& at) {
          const auto socket =
              gufo::net::ConnectTcp("127.0.0.1", at.port, 1000, &error);
          Require(socket != gufo::net::kInvalidSocket, "stranger connects");
          trickler = std::thread([socket, &stop] {
            const std::uint8_t byte = 0;
            while (!stop.load() &&
                   gufo::net::SendNoSignal(socket, &byte, 1) == 1) {
              std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            gufo::net::CloseSocket(socket);
          });
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          rank1 = TpControlChannel::Connect(at, &rank1_error);
        },
        &error);
    stop = true;
    trickler.join();
    Require(rank0 != nullptr && rank1 != nullptr,
            "TP rank 1 pairs after a trickling stranger: " + error + " / " +
                rank1_error);
    Require(
        std::chrono::steady_clock::now() - started < std::chrono::seconds(2),
        "a trickling stranger holds rank 0 only for the proof timeout");
  }
  // Silent strangers queued ahead of rank 1 cost it more than its own proof
  // wait; rank 1 connects again instead of giving up.
  {
    auto options = Options();
    options.proof_timeout = std::chrono::milliseconds(150);
    options.pair_timeout = std::chrono::seconds(4);
    std::vector<gufo::net::Socket> silent;
    std::shared_ptr<TpControlChannel> rank1;
    std::string rank1_error;
    auto rank0 = PairAfter(
        options,
        [&](const TpLinkOptions& at) {
          for (int at_stranger = 0; at_stranger < 5; ++at_stranger) {
            silent.push_back(
                gufo::net::ConnectTcp("127.0.0.1", at.port, 1000, &error));
            Require(silent.back() != gufo::net::kInvalidSocket,
                    "stranger connects");
          }
          rank1 = TpControlChannel::Connect(at, &rank1_error);
        },
        &error);
    Require(rank0 != nullptr && rank1 != nullptr,
            "TP rank 1 retries behind queued strangers: " + error + " / " +
                rank1_error);
    for (const auto socket : silent) {
      gufo::net::CloseSocket(socket);
    }
  }
  // A stranger without the token sends a well-formed hello and a guessed
  // proof: rank 0 answers with its hello only, never its own proof, then
  // closes; the real rank 1 pairs afterwards.
  {
    auto options = Options();
    options.proof_timeout = std::chrono::milliseconds(500);
    std::vector<std::uint8_t> stranger_saw;
    std::shared_ptr<TpControlChannel> rank1;
    std::string rank1_error;
    auto rank0 = PairAfter(
        options,
        [&](const TpLinkOptions& at) {
          const std::string wrong(32, 'w');
          std::array<std::uint8_t, GUFO_TP_NONCE_BYTES> nonce{};
          nonce.fill(7);
          auto* handshake = gufo_tp_handshake_new(
              GUFO_TP_CHANNEL_CONTROL, 1,
              reinterpret_cast<const std::uint8_t*>(wrong.data()), wrong.size(),
              nonce.data(), gufo::server::TpErrorSink(&error));
          Require(handshake != nullptr, "stranger handshake: " + error);
          std::array<std::uint8_t, GUFO_TP_HELLO_BYTES> hello{};
          (void)gufo_tp_handshake_hello(handshake, hello.data());
          gufo_tp_handshake_free(handshake);
          const auto socket =
              gufo::net::ConnectTcp("127.0.0.1", at.port, 1000, &error);
          Require(socket != gufo::net::kInvalidSocket, "stranger connects");
          std::array<std::uint8_t, GUFO_TP_PROOF_BYTES> guess{};
          guess.fill(0x5a);
          SendRaw(socket, hello.data(), hello.size());
          SendRaw(socket, guess.data(), guess.size());
          stranger_saw = ReadUntilClosed(socket, 2000);
          gufo::net::CloseSocket(socket);
          rank1 = TpControlChannel::Connect(at, &rank1_error);
        },
        &error);
    Require(stranger_saw.size() == GUFO_TP_HELLO_BYTES,
            "rank 0 sends a stranger its hello and no proof (" +
                std::to_string(stranger_saw.size()) + " bytes)");
    Require(rank0 != nullptr && rank1 != nullptr,
            "TP rank 1 pairs after a refused stranger: " + error + " / " +
                rank1_error);
  }
  // Ranks started with different tokens never pair, and rank 1 says why.
  {
    auto options = Options();
    options.pair_timeout = std::chrono::milliseconds(800);
    std::shared_ptr<TpControlChannel> rank1;
    std::string rank1_error;
    auto rank0 = PairAfter(
        options,
        [&](const TpLinkOptions& at) {
          auto other = at;
          other.token.assign(32, 'o');
          other.pair_timeout = std::chrono::milliseconds(200);
          rank1 = TpControlChannel::Connect(other, &rank1_error);
        },
        &error);
    Require(rank0 == nullptr && rank1 == nullptr &&
                rank1_error.find("token") != std::string::npos,
            "TP ranks with different tokens do not pair: " + rank1_error);
  }
}

/// Forwards rank 1's connection to rank 0, flipping one byte of what rank 0
/// sends at `flip_at`.
class Tamperer {
public:
  Tamperer(std::uint16_t upstream, std::size_t flip_at) : flip_at_(flip_at) {
    TpLinkOptions options = Options();
    std::string error;
    listener_ = TpBind(options, &error);
    Require(listener_ != gufo::net::kInvalidSocket, "tamperer bind");
    port_ = gufo::net::LocalPort(listener_);
    thread_ = std::thread([this, upstream] {
      std::string error;
      (void)gufo::net::WaitReadable(listener_, -1);
      const auto down = gufo::net::AcceptConnection(listener_);
      const auto up =
          gufo::net::ConnectTcp("127.0.0.1", upstream, 1000, &error);
      std::thread to_rank0([&] { Pump(down, up, false); });
      Pump(up, down, true);
      to_rank0.join();
      gufo::net::CloseSocket(down);
      gufo::net::CloseSocket(up);
    });
  }
  ~Tamperer() {
    thread_.join();
    gufo::net::CloseSocket(listener_);
  }
  [[nodiscard]] std::uint16_t port() const { return port_; }

private:
  void Pump(gufo::net::Socket from, gufo::net::Socket to, bool flip) {
    std::uint8_t buffer[4096];
    std::size_t seen = 0;
    for (;;) {
      const auto received = gufo::net::Receive(from, buffer, sizeof(buffer));
      if (received <= 0) {
        (void)gufo::net::ShutdownSocket(to, gufo::net::ShutdownHow::kWrite);
        return;
      }
      const auto count = static_cast<std::size_t>(received);
      if (flip && flip_at_ >= seen && flip_at_ < seen + count) {
        buffer[flip_at_ - seen] ^= 0x01;
      }
      seen += count;
      if (gufo::net::SendNoSignal(to, buffer, count) !=
          static_cast<std::intptr_t>(count)) {
        return;
      }
    }
  }

  std::size_t flip_at_;
  gufo::net::Socket listener_{gufo::net::kInvalidSocket};
  std::uint16_t port_{0};
  std::thread thread_;
};

/// Sends with `send` to a peer that stopped reading until a send fails, and
/// returns how long the failing send took, or nothing when none failed. How
/// much the socket buffers take before a send blocks is the OS's: Linux caps
/// the link's 16 MiB request at its sysctl limits, below one 60 MiB send,
/// while Windows grants it and auto-tunes its window, so a whole send may
/// fit. The contract is that once they are full, a send fails within the
/// send timeout instead of blocking.
template<class Send>
std::optional<std::chrono::steady_clock::duration> UntilStalledSendFails(
    Send send) {
  for (int attempt = 0; attempt < 64; ++attempt) {
    const auto started = std::chrono::steady_clock::now();
    if (!send()) {
      return std::chrono::steady_clock::now() - started;
    }
  }
  return std::nullopt;
}

/// Pairs bulk sockets with `send_timeout`, rank 1 through `via` when set.
void PairBulk(std::shared_ptr<gufo::server::TpBulkSocket>* rank0,
              std::shared_ptr<gufo::server::TpBulkSocket>* rank1,
              std::chrono::milliseconds send_timeout,
              std::uint16_t* port = nullptr,
              const std::function<std::uint16_t(std::uint16_t)>& via = {}) {
  using gufo::server::TpBulkSocket;
  auto options = Options();
  options.send_timeout = send_timeout;
  std::string error;
  const auto listener = TpBind(options, &error);
  Require(listener != gufo::net::kInvalidSocket, "TP bind: " + error);
  options.port = gufo::net::LocalPort(listener);
  if (port != nullptr) {
    *port = options.port;
  }
  auto connect = options;
  if (via) {
    connect.port = via(options.port);
  }
  std::string connect_error;
  std::thread connector(
      [&] { *rank1 = TpBulkSocket::Connect(connect, &connect_error); });
  *rank0 = TpBulkSocket::Accept(listener, options, &error);
  connector.join();
  Require(*rank0 && *rank1, "TP bulk pairs: " + error + " / " + connect_error);
}

/// The bulk connection carries every kind, hands a payload out in parts,
/// refuses a frame changed in flight before any of its payload, and fails a
/// sender whose peer stopped reading instead of blocking it.
void BulkConnection() {
  using gufo::server::TpBulkHeader;
  using gufo::server::TpBulkKind;
  using gufo::server::TpBulkSocket;
  std::string error;
  {
    std::shared_ptr<TpBulkSocket> rank0, rank1;
    Require(TpBulkSocket::Pair(&rank0, &rank1, &error), "bulk pair: " + error);
    std::vector<std::byte> payload(3 << 20);
    for (std::size_t i = 0; i < payload.size(); ++i) {
      payload[i] = static_cast<std::byte>((i * 7) & 0xff);
    }
    const TpBulkHeader header{.kind = TpBulkKind::kPublished,
                              .is_private = 1,
                              .transfer = 5,
                              .bytes = payload.size()};
    std::thread sender([&] {
      std::string send_error;
      Require(rank0->Send(header, payload, &send_error), send_error);
      Require(rank0->Send({.kind = TpBulkKind::kRelease, .transfer = 9}, {},
                          &send_error),
              send_error);
    });
    TpBulkHeader received;
    Require(rank1->ReceiveHeader(&received, &error), error);
    std::vector<std::byte> back(payload.size());
    const auto half = back.size() / 2;
    Require(rank1->ReceivePayload(std::span(back).first(half), &error) &&
                rank1->ReceivePayload(std::span(back).subspan(half), &error),
            error);
    Require(received.kind == header.kind && received.transfer == 5 &&
                received.is_private == 1 && received.bytes == payload.size() &&
                back == payload,
            "TP bulk frame round trip");
    Require(rank1->ReceiveHeader(&received, &error) &&
                received.kind == TpBulkKind::kRelease && received.transfer == 9,
            "TP bulk release round trip: " + error);
    sender.join();
    std::vector<std::byte> extra(1);
    Require(!rank1->ReceivePayload(extra, &error),
            "TP bulk refuses a read past the frame");
    Require(
        !rank0->Send({.kind = TpBulkKind::kRelease, .bytes = 1}, {}, &error),
        "TP bulk refuses a header whose size is not its payload's");
  }
  {
    // Rank 0's bytes on the bulk connection: hello and proof, then the first
    // frame; flip a byte of its payload.
    std::unique_ptr<Tamperer> tamperer;
    std::shared_ptr<TpBulkSocket> rank0, rank1;
    PairBulk(&rank0, &rank1, std::chrono::minutes(2), nullptr,
             [&](std::uint16_t upstream) {
               tamperer = std::make_unique<Tamperer>(
                   upstream, GUFO_TP_HELLO_BYTES + GUFO_TP_PROOF_BYTES +
                                 GUFO_TP_HEADER_BYTES + 48 + 100);
               return tamperer->port();
             });
    std::vector<std::byte> payload(4096, std::byte{1});
    Require(rank0->Send({.kind = TpBulkKind::kLive, .bytes = payload.size()},
                        payload, &error),
            error);
    TpBulkHeader received;
    const bool refused = !rank1->ReceiveHeader(&received, &error);
    Require(refused && error.find("integrity") != std::string::npos,
            "TP bulk refuses a frame changed in flight: " + error);
    std::vector<std::byte> none(1);
    Require(!rank1->ReceivePayload(none, &error),
            "a refused TP bulk frame hands out no payload");
    rank0.reset();
    rank1.reset();
  }
  {
    // Rank 1 stops reading: rank 0's send fails within its timeout, and the
    // connection, cut inside a frame, refuses every later send.
    std::shared_ptr<TpBulkSocket> rank0, rank1;
    PairBulk(&rank0, &rank1, std::chrono::milliseconds(300));
    // Small, so that the limit below measures the send timeout and not the
    // authentication, which is slow in a sanitizer build on a busy machine.
    // The attempts together exceed what the socket buffers take.
    std::vector<std::byte> payload(2 << 20);
    const auto failed = UntilStalledSendFails([&] {
      return rank0->Send({.kind = TpBulkKind::kLive, .bytes = payload.size()},
                         payload, &error);
    });
    // Well under the 2 s pairing proof timeout, which also bounds sends
    // until the link applies its own.
    Require(failed && *failed < std::chrono::milliseconds(1500),
            "a TP bulk send to a peer that stopped reading times out");
    Require(error.find("the peer stopped reading") != std::string::npos,
            "a TP bulk send fails for the full buffers: " + error);
    const bool later = rank0->Send({.kind = TpBulkKind::kRelease}, {}, &error);
    Require(!later && error.find("shut down") != std::string::npos,
            "a TP bulk connection cut inside a frame refuses later sends: " +
                error);
  }
}

/// The broker routes cache acknowledgements and final responses, withdraws
/// an acknowledgement whose instruction was never sent, and stops on an
/// acknowledgement nobody waits for.
void BrokerAcknowledgements(const TpControlConfig& rank0_config,
                            const TpControlConfig& rank1_config) {
  std::shared_ptr<TpControlChannel> rank0, rank1;
  MakePair(&rank0, &rank1);
  std::string error, rank1_error;
  bool handshake1 = false;
  std::thread handshaker(
      [&] { handshake1 = rank1->Handshake(rank1_config, &rank1_error); });
  Require(rank0->Handshake(rank0_config, &error), error);
  handshaker.join();
  Require(handshake1, rank1_error);
  TpResponseBroker broker(rank0, 4);
  Require(broker.RegisterInstruction(0, 5, &error), error);
  Require(broker.CancelUnsentInstruction(&error), error);
  Require(
      broker.RegisterInstruction(0, 6, &error),
      "TP broker registers again after a withdrawn acknowledgement: " + error);
  Require(rank1->SendResponse({.instruction_index = 6,
                               .sequence = 0,
                               .kind = TpControlResponseKind::kInstruction},
                              &rank1_error),
          rank1_error);
  Require(broker.WaitForInstruction(&error), error);
  Require(broker.RegisterPendingResponse(9, &error), error);
  Require(broker.RegisterPendingResponse(10, &error), error);
  Require(
      rank1->SendResponse({.sequence = 9, .tokens = {1, 2, 3}}, &rank1_error),
      rank1_error);
  TpControlResponse response;
  Require(broker.WaitForResponse(9, &response, &error) &&
              response.tokens == std::vector<std::int32_t>{1, 2, 3},
          "TP broker routes a final response: " + error);
  Require(rank1->SendResponse({.instruction_index = 99,
                               .sequence = 0,
                               .kind = TpControlResponseKind::kInstruction},
                              &rank1_error),
          rank1_error);
  Require(!broker.WaitForResponse(10, &response, &error) &&
              error.find("acknowledgement") != std::string::npos,
          "TP broker stops on an unexpected acknowledgement: " + error);
  Require(!broker.Failure().empty(), "TP broker reports why it stopped");
}

/// A control send to a rank that stopped reading fails within the send
/// timeout and closes the channel.
void StalledControlSend(const TpControlConfig& rank0_config,
                        const TpControlConfig& rank1_config,
                        const TpControlCommand& command) {
  std::shared_ptr<TpControlChannel> rank0, rank1;
  MakePair(&rank0, &rank1, std::chrono::milliseconds(300));
  std::string error, rank1_error;
  bool handshake1 = false;
  std::thread handshaker(
      [&] { handshake1 = rank1->Handshake(rank1_config, &rank1_error); });
  Require(rank0->Handshake(rank0_config, &error), error);
  handshaker.join();
  Require(handshake1, rank1_error);
  auto large = command;
  large.prompt_context.assign(60 << 20, 0x11);
  const auto failed =
      UntilStalledSendFails([&] { return rank0->SendCommand(large, &error); });
  Require(failed.has_value(),
          "a TP control send to a rank that stopped reading fails");
  const bool later = rank0->SendCommand(command, &error);
  Require(
      !later && error.find("channel is closed") != std::string::npos,
      "a TP control channel cut inside a frame refuses later sends: " + error);
}

/// A frame changed in flight is refused, and the channel refuses every
/// later one.
void TamperedFrame(const TpControlConfig& rank0_config,
                   const TpControlConfig& rank1_config,
                   const TpControlCommand& command) {
  auto options = Options();
  std::string error;
  const auto listener = TpBind(options, &error);
  Require(listener != gufo::net::kInvalidSocket, "TP bind");
  options.port = gufo::net::LocalPort(listener);
  // Rank 0's hello and proof, its configuration frame (header, payload and
  // tag), then the command frame: flip a byte inside the command's payload.
  // The configuration payload is eleven u32 fields, the 32-byte model
  // identity, the 32-byte LoRA identity and the disk tier's capacity.
  constexpr std::size_t kConfigPayload = 11 * 4 + 32 + 32 + 8;
  constexpr std::size_t kConfigFrame =
      GUFO_TP_HEADER_BYTES + kConfigPayload + 32;
  Tamperer tamperer(options.port, GUFO_TP_HELLO_BYTES + GUFO_TP_PROOF_BYTES +
                                      kConfigFrame + GUFO_TP_HEADER_BYTES + 4);
  auto through = options;
  through.port = tamperer.port();
  std::shared_ptr<TpControlChannel> rank1;
  std::string rank1_error;
  std::thread connector(
      [&] { rank1 = TpControlChannel::Connect(through, &rank1_error); });
  auto rank0 = TpControlChannel::Accept(listener, options, &error);
  connector.join();
  Require(rank0 && rank1,
          "TP pair through the tamperer: " + error + " / " + rank1_error);
  bool handshake1 = false;
  std::thread handshaker(
      [&] { handshake1 = rank1->Handshake(rank1_config, &rank1_error); });
  Require(rank0->Handshake(rank0_config, &error), error);
  handshaker.join();
  Require(handshake1, rank1_error);
  Require(rank0->SendCommand(command, &error), error);
  TpControlCommand received;
  const bool refused = !rank1->ReceiveCommand(&received, &rank1_error);
  Require(refused && rank1_error.find("integrity") != std::string::npos,
          "TP rank 1 refuses a command changed in flight: " + rank1_error);
  rank0.reset();
  rank1.reset();
}
}  // namespace

int main() {
  std::string client_error;
  std::string server_error;
  std::shared_ptr<TpControlChannel> server, client;
  MakePair(&server, &client);
  Require(server != nullptr, server_error);
  Require(client != nullptr, client_error);

  TpControlConfig rank0{.rank = 0,
                        .world_size = 2,
                        .max_context = 4096,
                        .max_draft_tokens = 7,
                        .use_mtp = true,
                        .prefill_chunk_tokens = 512,
                        .decode_rows = 64};
  TpControlConfig rank1 = rank0;
  rank1.rank = 1;
  rank1.decode_rows = 24;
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
  // Each rank fits the decode width to its own memory; both use the
  // narrower one.
  Require(server->decode_rows() == 24 && client->decode_rows() == 24,
          "TP control agrees on the narrower decode width");

  // A peer whose configuration never comes (it still loads, or hangs) fails
  // the handshake once the load bound passed.
  {
    std::shared_ptr<TpControlChannel> waiting, silent;
    MakePair(&waiting, &silent);
    std::string error;
    Require(!waiting->Handshake(rank0, &error, std::chrono::milliseconds(50)) &&
                error.find("did not arrive within 50 ms") != std::string::npos,
            "a TP handshake waits for the peer's configuration only so long: " +
                error);
  }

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

  // Rank 0's goodbye crosses as a command of its own, and one that names a
  // request is refused before it is sent.
  {
    Require(server->SendCommand(
                {.sequence = 0, .kind = TpControlCommandKind::kGoodbye},
                &server_error),
            server_error);
    TpControlCommand got;
    Require(client->ReceiveCommand(&got, &client_error), client_error);
    Require(got.kind == TpControlCommandKind::kGoodbye && got.sequence == 0,
            "TP goodbye round trip");
    std::string goodbye_error;
    Require(!server->SendCommand(
                {.sequence = 5, .kind = TpControlCommandKind::kGoodbye},
                &goodbye_error) &&
                goodbye_error.find("goodbye") != std::string::npos,
            "a goodbye naming a request is refused: " + goodbye_error);
  }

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
        .initial_output_state = gufo::ext::InitialOutputState::kAuto,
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
      budgeted.reasoning_initial = with_source
                                       ? gufo::ext::InitialOutputState::kThought
                                       : gufo::ext::InitialOutputState::kAuto;
      Require(server->SendCommand(budgeted, &server_error), server_error);
      TpControlCommand got_budgeted;
      Require(client->ReceiveCommand(&got_budgeted, &client_error),
              client_error);
      Require(
          got_budgeted.reasoning_budget == budgeted.reasoning_budget &&
              got_budgeted.reasoning_initial == budgeted.reasoning_initial &&
              got_budgeted.constraint_source == budgeted.constraint_source,
          "TP C1 command carries the reasoning budget and its initial "
          "output state exactly");
    }

    // A request's resolved LoRA selection survives with its ids and scales.
    TpControlCommand adapted = command;
    adapted.sequence = 14;
    adapted.lora = {{.id = 0, .scale = 0.75F}, {.id = 3, .scale = -1.25F}};
    Require(server->SendCommand(adapted, &server_error), server_error);
    TpControlCommand got_adapted;
    Require(client->ReceiveCommand(&got_adapted, &client_error), client_error);
    Require(got_adapted.lora == adapted.lora && got.lora.empty(),
            "TP C1 command carries LoRA selections exactly");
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
                      .lookahead = 1024,
                      .prompt_end = 3078,
                      .prefill_plan = 257}};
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
  round_trip(
      {.sequence = command.sequence,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kInstallLora, .index = 21, .state = 3}});
  round_trip(
      {.sequence = 0,
       .kind = TpControlCommandKind::kInstruction,
       .instruction = {
           .op = TpInstructionOp::kInstallLora, .index = 22, .state = 3}});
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
  refuses("a LoRA install with a token", with([](auto& bad) {
            bad.instruction = {.op = TpInstructionOp::kInstallLora,
                               .token = 4};
          }));
  refuses("a LoRA list on an instruction", with([](auto& bad) {
            bad.lora = {{.id = 0, .scale = 1.0F}};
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
  refuses("a prefill plan on an advance", with([](auto& bad) {
            bad.instruction = {
                .op = TpInstructionOp::kAdvance, .token = 1, .prefill_plan = 1};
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
  invalid_request("a zero LoRA scale", [](auto& bad) {
    bad.lora = {{.id = 0, .scale = 0.0F}};
  });
  invalid_request("a nonfinite LoRA scale", [](auto& bad) {
    bad.lora = {{.id = 0, .scale = std::numeric_limits<float>::infinity()}};
  });
  invalid_request("duplicate LoRA ids", [](auto& bad) {
    bad.lora = {{.id = 1, .scale = 1.0F}, {.id = 1, .scale = 0.5F}};
  });
  invalid_request("unsorted LoRA ids", [](auto& bad) {
    bad.lora = {{.id = 2, .scale = 1.0F}, {.id = 1, .scale = 0.5F}};
  });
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
    std::shared_ptr<TpControlChannel> mismatch_server, mismatch_client;
    MakePair(&mismatch_server, &mismatch_client);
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
  refuses_mismatch("disk cache bytes", [](TpControlConfig& config) {
    config.disk_cache_bytes = std::uint64_t{1} << 30;
  });
  refuses_mismatch("different model files", [](TpControlConfig& config) {
    config.model_identity[31] ^= 1;
  });
  refuses_mismatch("LoRA adapters",
                   [](TpControlConfig& config) { config.lora_count = 1; });
  {
    std::shared_ptr<TpControlChannel> mismatch_server, mismatch_client;
    MakePair(&mismatch_server, &mismatch_client);
    Require(mismatch_server != nullptr && mismatch_client != nullptr,
            "TP control LoRA identity mismatch pair connects");
    TpControlConfig mismatch_rank0 = rank0;
    TpControlConfig mismatch_rank1 = rank1;
    mismatch_rank0.lora_count = 1;
    mismatch_rank1.lora_count = 1;
    mismatch_rank0.lora_identity.fill(0x2a);
    mismatch_rank1.lora_identity.fill(0x2a);
    mismatch_rank1.lora_identity[31] ^= 1;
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
            "TP control rejects a LoRA identity mismatch");
    Require(server_error.find("different LoRA adapters") != std::string::npos &&
                client_error.find("different LoRA adapters") !=
                    std::string::npos,
            "TP control names the LoRA identity mismatch: " + server_error +
                " / " + client_error);
  }

  PairingGuards();

  std::shared_ptr<TpControlChannel> broker_server, broker_client;
  MakePair(&broker_server, &broker_client);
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

  std::shared_ptr<TpControlChannel> interrupt_server, interrupt_client;
  MakePair(&interrupt_server, &interrupt_client);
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
  std::shared_ptr<TpControlChannel> idle_server, idle_client;
  MakePair(&idle_server, &idle_client, kShortIoTimeout);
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
  std::shared_ptr<TpControlChannel> loaded_server, loading_worker;
  MakePair(&loaded_server, &loading_worker);
  Require(loaded_server != nullptr && loading_worker != nullptr,
          "TP loading pair connects");
  std::atomic<bool> worker_saw_loss{false};
  loading_worker->WatchPeerUntilHandshake(
      [&](const std::string&) { worker_saw_loss.store(true); });
  bool loaded_server_handshake = false;
  std::thread loaded_server_thread([&] {
    loaded_server_handshake = loaded_server->Handshake(rank0, &server_error);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  Require(!worker_saw_loss.load(),
          "a peer hello during the load is not a lost peer");
  Require(loading_worker->Handshake(rank1, &client_error), client_error);
  loaded_server_thread.join();
  Require(loaded_server_handshake && !worker_saw_loss.load(),
          "TP pair handshakes after a watched load");

  // Rank 0 exiting while rank 1 loads is reported at once, not after the
  // load at the handshake, so rank 1 can restart into rank 0's next pairing.
  std::shared_ptr<TpControlChannel> exiting_server, orphan_worker;
  MakePair(&exiting_server, &orphan_worker);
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
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  {
    const std::lock_guard<std::mutex> lock(loss_mutex);
    Require(loss_reports.load() == 1 &&
                loss_reason.find("went away before the handshake") !=
                    std::string::npos,
            "a peer lost during the load is reported once: " + loss_reason);
  }
  orphan_worker.reset();

  // A watch the handshake already ended stays silent when the pair ends.
  std::shared_ptr<TpControlChannel> ended_server, ended_worker;
  MakePair(&ended_server, &ended_worker);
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
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  Require(!ended_saw_loss.load(),
          "the handshake ends the watch; later losses go to the worker loop");

  TamperedFrame(rank0, rank1, command);
  BrokerAcknowledgements(rank0, rank1);
  StalledControlSend(rank0, rank1, command);
  BulkConnection();

  Require(server->port() != 0 && server->rank() == 0 && client->rank() == 1,
          "TP control reports its port and ranks");

  std::puts(
      "PASS: TP control handshake, requests, instructions, and broker "
      "routing");
  return 0;
}

// Runs fixed scenarios through the TP=2 pair's control side: pairing, the
// control channel, the response broker, the bulk connection and the transport
// decision, over loopback. It compares the transcript, which has the error of
// each rank, with tp_pair_scenarios.golden. The golden was recorded from the
// C++ implementation that the gufo-tp-pair crate replaced.
//
//   --record                    print a new transcript
//   --section N                 run one section and print its transcript
//   --peer RANK PORT            one rank of an exchange of every message, to
//                               pair two builds of this program
//
// Raw ranks speak the protocol through the C interface of tp_wire, so they
// can stop, lie or vanish at any point. Transcripts never show a token.

#include <gufo/tp_wire.h>
#include <netinet/in.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"
#include "src/serving/text/tp_link.hpp"
#include "src/serving/text/tp_serve.hpp"

extern char** environ;

namespace {

namespace net = gufo::net;
using namespace gufo::server;  // NOLINT(google-build-using-namespace)
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::uint8_t>;
using std::chrono::milliseconds;

std::ostringstream transcript;

/// A section's process writes each line as it comes, so one that hangs or
/// fails shows how far it got.
void Write(const std::string& line) {
  std::fputs((line + '\n').c_str(), stdout);
  (void)std::fflush(stdout);
}

void Section(std::string_view name) {
  Write("=== " + std::string(name) + " ===");
}

/// Ports differ from run to run and the system's error texts between C
/// libraries; everything else must not.
std::string Stable(std::string text) {
  static const std::regex kPort(R"((127\.0\.0\.1:|on port |peer_port=)\d+)");
  static const std::regex kTime(R"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d+)? )");
  text = std::regex_replace(text, kTime, "");
  for (const auto& [code, name] : {std::pair{EADDRINUSE, "<EADDRINUSE>"},
                                   {ECONNREFUSED, "<ECONNREFUSED>"},
                                   {ECONNRESET, "<ECONNRESET>"},
                                   {EPIPE, "<EPIPE>"}}) {
    const std::string message = std::generic_category().message(code);
    for (std::size_t at = 0;
         (at = text.find(message, at)) != std::string::npos;) {
      text.replace(at, message.size(), name);
    }
  }
  return std::regex_replace(text, kPort, "$1<port>");
}

void Say(const std::string& line) {
  Write(Stable(line));
}

[[noreturn]] void Broken(const std::string& what) {
  std::cerr << "tp_pair_scenario_test: " << what << '\n';
  std::_Exit(2);
}

std::string Outcome(bool ok, const std::string& error) {
  return ok ? "ok" : "error: " + error;
}

/// The log lines written while it lives.
class CapturedLog {
public:
  /// `sorted`: two ranks log at once, in no particular order.
  explicit CapturedLog(bool sorted = false)
      : sorted_(sorted),
        cerr_(std::cerr.rdbuf(text_.rdbuf())),
        clog_(std::clog.rdbuf(text_.rdbuf())),
        cout_(std::cout.rdbuf(text_.rdbuf())) {}
  ~CapturedLog() {
    std::cerr.rdbuf(cerr_);
    std::clog.rdbuf(clog_);
    std::cout.rdbuf(cout_);
    std::istringstream in(text_.str());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
      lines.push_back(Stable("  log: " + line));
    }
    if (sorted_) {
      std::ranges::sort(lines);
    }
    for (const auto& line : lines) {
      Say(line);
    }
  }

private:
  const bool sorted_;
  std::ostringstream text_;
  std::streambuf* cerr_;
  std::streambuf* clog_;
  std::streambuf* cout_;
};

const std::string kToken(32, 't');

TpLinkOptions Options() {
  TpLinkOptions options;
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token = kToken;
  options.pair_timeout = milliseconds(3000);
  options.proof_timeout = milliseconds(1000);
  return options;
}

net::Socket Bind(TpLinkOptions* options) {
  std::string error;
  const auto listener = TpBind(*options, &error);
  if (listener == net::kInvalidSocket) {
    Broken("bind: " + error);
  }
  options->port = net::LocalPort(listener);
  return listener;
}

std::uint16_t FreePorts(int count);

/// Holds a port on which nobody listens. The sections run side by side, so
/// another one could be given a port that was only closed.
net::Socket BindWithoutListening(TpLinkOptions* options) {
  const auto socket = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (socket < 0 || ::bind(socket, reinterpret_cast<const sockaddr*>(&address),
                           sizeof(address)) != 0) {
    Broken("bind without listening: " + std::string(std::strerror(errno)));
  }
  options->port = net::LocalPort(socket);
  return socket;
}

// ---- Raw ranks ----

int Append(void* context, const std::uint8_t* data, std::size_t len) {
  auto* out = static_cast<Bytes*>(context);
  out->insert(out->end(), data, data + len);
  return 0;
}

int Assign(void* context, const std::uint8_t* data, std::size_t len) {
  static_cast<std::string*>(context)->assign(
      reinterpret_cast<const char*>(data), len);
  return 0;
}

/// One end of a connection driven byte by byte.
class Raw {
public:
  Raw(net::Socket socket, std::uint8_t rank, std::uint8_t channel,
      const std::string& token = kToken)
      : socket_(socket) {
    if (socket_ == net::kInvalidSocket) {
      Broken("raw connection");
    }
    std::array<std::uint8_t, GUFO_TP_NONCE_BYTES> nonce{};
    nonce.fill(static_cast<std::uint8_t>(7 + rank));
    handshake_ = gufo_tp_handshake_new(
        channel, rank, reinterpret_cast<const std::uint8_t*>(token.data()),
        token.size(), nonce.data(), {&error_, &Assign});
    if (handshake_ == nullptr) {
      Broken("raw handshake: " + error_);
    }
  }
  static std::unique_ptr<Raw> Connect(
      std::uint16_t port, std::uint8_t channel = GUFO_TP_CHANNEL_CONTROL,
      std::uint8_t rank = 1, const std::string& token = kToken) {
    std::string error;
    return std::make_unique<Raw>(
        net::ConnectTcp("127.0.0.1", port, 1000, &error), rank, channel, token);
  }
  static std::unique_ptr<Raw> Accept(
      net::Socket listener, std::uint8_t channel = GUFO_TP_CHANNEL_CONTROL,
      const std::string& token = kToken) {
    if (net::WaitReadable(listener, 5000) != net::WaitResult::kReady) {
      Broken("raw rank 0 saw no connection");
    }
    return std::make_unique<Raw>(net::AcceptConnection(listener), 0, channel,
                                 token);
  }
  ~Raw() {
    gufo_tp_handshake_free(handshake_);
    gufo_tp_sealer_free(sealer_);
    gufo_tp_opener_free(opener_);
    Close();
  }
  Raw(const Raw&) = delete;
  Raw& operator=(const Raw&) = delete;

  [[nodiscard]] net::Socket socket() const { return socket_; }
  void Close() {
    if (socket_ != net::kInvalidSocket) {
      net::CloseSocket(socket_);
      socket_ = net::kInvalidSocket;
    }
  }
  /// Closes with a reset instead of an orderly end.
  void Reset() {
    const linger now{.l_onoff = 1, .l_linger = 0};
    (void)::setsockopt(socket_, SOL_SOCKET, SO_LINGER, &now, sizeof(now));
    Close();
  }

  bool Send(std::span<const std::uint8_t> bytes) {
    while (!bytes.empty()) {
      const auto sent = net::SendNoSignal(socket_, bytes.data(), bytes.size());
      if (sent <= 0) {
        return false;
      }
      bytes = bytes.subspan(static_cast<std::size_t>(sent));
    }
    return true;
  }
  template<typename Range>
  bool SendFirst(const Range& bytes, std::size_t count) {
    return Send(std::span<const std::uint8_t>(bytes).first(count));
  }
  /// Exactly `count` bytes, or what came before the connection ended.
  Bytes Read(std::size_t count) {
    (void)net::SetReceiveTimeout(socket_, 5000);
    Bytes out(count);
    std::size_t have = 0;
    while (have < count) {
      const auto got = net::Receive(socket_, out.data() + have, count - have);
      if (got <= 0) {
        break;
      }
      have += static_cast<std::size_t>(got);
    }
    out.resize(have);
    return out;
  }
  /// How many bytes come before the peer closes.
  std::string Rest() {
    std::size_t total = 0;
    for (;;) {
      const auto more = Read(4096);
      total += more.size();
      if (more.size() < 4096) {
        return std::to_string(total) + " bytes, then closed";
      }
    }
  }

  std::array<std::uint8_t, GUFO_TP_HELLO_BYTES> Hello() {
    std::array<std::uint8_t, GUFO_TP_HELLO_BYTES> hello{};
    (void)gufo_tp_handshake_hello(handshake_, hello.data());
    return hello;
  }
  bool TakeHello() {
    const auto hello = Read(GUFO_TP_HELLO_BYTES);
    return gufo_tp_handshake_peer_hello(handshake_, hello.data(), hello.size(),
                                        {&error_, &Assign}) == GUFO_TP_OK;
  }
  std::array<std::uint8_t, GUFO_TP_PROOF_BYTES> Proof() {
    std::array<std::uint8_t, GUFO_TP_PROOF_BYTES> proof{};
    if (gufo_tp_handshake_proof(handshake_, proof.data(), {&error_, &Assign}) !=
        GUFO_TP_OK) {
      Broken("raw proof: " + error_);
    }
    return proof;
  }
  bool TakeProof() {
    const auto proof = Read(GUFO_TP_PROOF_BYTES);
    return gufo_tp_handshake_check_proof(handshake_, proof.data(), proof.size(),
                                         {&error_, &Assign}) == GUFO_TP_OK;
  }
  void Finish() {
    if (gufo_tp_handshake_finish(handshake_, &sealer_, &opener_,
                                 {&error_, &Assign}) != GUFO_TP_OK) {
      Broken("raw finish: " + error_);
    }
  }
  /// The whole handshake.
  Raw& Pair(std::uint8_t rank) {
    const bool ok =
        rank == 1
            ? Send(Hello()) && TakeHello() && Send(Proof()) && TakeProof()
            : TakeHello() && Send(Hello()) && TakeProof() && Send(Proof());
    if (!ok) {
      Broken("raw pairing: " + error_);
    }
    Finish();
    return *this;
  }

  /// Seals a frame with `seal(sealer, frame sink, error sink)`.
  template<typename Seal>
  Bytes Frame(Seal seal) {
    Bytes frame;
    if (seal(sealer_, GufoTpSink{&frame, &Append},
             GufoTpSink{&error_, &Assign}) != GUFO_TP_OK) {
      Broken("raw seal: " + error_);
    }
    return frame;
  }
  Bytes Bulk(const GufoTpBulkHeader& header, const Bytes& payload) {
    return Frame([&](auto* sealer, auto frame, auto error) {
      return gufo_tp_seal_bulk(sealer, &header, payload.data(), payload.size(),
                               frame, error);
    });
  }
  Bytes Config(const GufoTpConfig& config) {
    return Frame([&](auto* sealer, auto frame, auto error) {
      return gufo_tp_seal_config(sealer, &config, frame, error);
    });
  }
  Bytes Response(const GufoTpResponse& response) {
    return Frame([&](auto* sealer, auto frame, auto error) {
      return gufo_tp_seal_response(sealer, &response, frame, error);
    });
  }
  Bytes Command(const GufoTpCommand& command) {
    return Frame([&](auto* sealer, auto frame, auto error) {
      return gufo_tp_seal_command(sealer, &command, frame, error);
    });
  }

  /// The next frame as `kind=K sequence=S payload=...`, or how it ended. The
  /// tag depends on the other rank's random nonce and is left out.
  std::string Take(Bytes* payload = nullptr) {
    const auto header = Read(GUFO_TP_HEADER_BYTES);
    if (header.size() != GUFO_TP_HEADER_BYTES) {
      return "end after " + std::to_string(header.size()) + " bytes";
    }
    std::uint16_t kind = 0;
    std::uint32_t length = 0;
    std::uint64_t sequence = 0;
    std::memcpy(&kind, header.data() + 4, sizeof(kind));
    std::memcpy(&length, header.data() + 8, sizeof(length));
    std::memcpy(&sequence, header.data() + 16, sizeof(sequence));
    auto body = Read(std::size_t{length} + 32);
    if (body.size() != std::size_t{length} + 32) {
      return "end inside a frame";
    }
    body.resize(length);
    if (payload != nullptr) {
      *payload = body;
    }
    return "kind=" + std::to_string(kind) +
           " sequence=" + std::to_string(sequence) + " payload=" + Runs(body);
  }

  /// Bytes as `size[offset:hex ...]`, without runs of zeros.
  static std::string Runs(const Bytes& bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out = std::to_string(bytes.size()) + "[";
    std::size_t at = 0;
    bool first = true;
    while (at < bytes.size()) {
      if (bytes[at] == 0) {
        ++at;
        continue;
      }
      out += (first ? "" : " ") + std::to_string(at) + ":";
      first = false;
      for (; at < bytes.size() && bytes[at] != 0; ++at) {
        out += kHex[bytes[at] >> 4];
        out += kHex[bytes[at] & 15];
      }
    }
    return out + "]";
  }

  [[nodiscard]] const std::string& error() const { return error_; }

private:
  net::Socket socket_;
  std::string error_;
  GufoTpHandshake* handshake_{nullptr};
  GufoTpSealer* sealer_{nullptr};
  GufoTpOpener* opener_{nullptr};
};

// ---- Real ranks ----

struct Ranks {
  std::shared_ptr<TpControlChannel> rank0, rank1;
};

Ranks PairControl(const TpLinkOptions& given = Options()) {
  auto options = given;
  const auto listener = Bind(&options);
  Ranks out;
  std::string error0, error1;
  std::thread connector(
      [&] { out.rank1 = TpControlChannel::Connect(options, &error1); });
  out.rank0 = TpControlChannel::Accept(listener, options, &error0);
  connector.join();
  if (!out.rank0 || !out.rank1) {
    Broken("control pair: " + error0 + " / " + error1);
  }
  return out;
}

TpControlConfig Config(std::uint32_t rank) {
  TpControlConfig config{.rank = rank,
                         .world_size = 2,
                         .max_context = 4096,
                         .max_draft_tokens = 7,
                         .use_mtp = true,
                         .prefill_chunk_tokens = 512,
                         .sessions = 2,
                         .disk_cache_bytes = 1ULL << 33,
                         .decode_rows = rank == 0 ? 64U : 24U};
  config.model_identity.fill(0xab);
  return config;
}

struct Agreed {
  bool ok0{false}, ok1{false};
  std::string error0, error1;
};

Agreed Agree(const Ranks& ranks, const TpControlConfig& config0 = Config(0),
             const TpControlConfig& config1 = Config(1)) {
  Agreed out;
  std::thread other([&] {
    out.ok1 = ranks.rank1->Handshake(config1, &out.error1, milliseconds(3000));
  });
  out.ok0 = ranks.rank0->Handshake(config0, &out.error0, milliseconds(3000));
  other.join();
  return out;
}

Ranks ReadyControl(const TpLinkOptions& options = Options()) {
  auto ranks = PairControl(options);
  const auto agreed = Agree(ranks);
  if (!agreed.ok0 || !agreed.ok1) {
    Broken("handshake: " + agreed.error0 + " / " + agreed.error1);
  }
  return ranks;
}

/// A real rank against a raw one that has paired, before the handshake.
struct AgainstRaw {
  std::shared_ptr<TpControlChannel> channel;
  std::unique_ptr<Raw> raw;
};

AgainstRaw RealRank(std::uint32_t rank, TpLinkOptions options = Options()) {
  AgainstRaw out;
  const auto listener = Bind(&options);
  std::string error;
  if (rank == 0) {
    std::thread other([&] {
      out.raw = Raw::Connect(options.port);
      out.raw->Pair(1);
    });
    out.channel = TpControlChannel::Accept(listener, options, &error);
    other.join();
  } else {
    std::thread other([&] {
      out.raw = Raw::Accept(listener);
      out.raw->Pair(0);
    });
    out.channel = TpControlChannel::Connect(options, &error);
    other.join();
    net::CloseSocket(listener);
  }
  if (!out.channel) {
    Broken("pair with a raw rank: " + error);
  }
  return out;
}

GufoTpConfig WireConfig(std::uint32_t rank) {
  const auto from = Config(rank);
  GufoTpConfig out{};
  out.disk_cache_bytes = from.disk_cache_bytes;
  out.rank = rank;
  out.world_size = 2;
  out.max_context = from.max_context;
  out.prefill_chunk_tokens = from.prefill_chunk_tokens;
  out.max_draft_tokens = from.max_draft_tokens;
  out.sessions = from.sessions;
  std::ranges::copy(from.model_identity, out.model_identity);
  out.use_mtp = 1;
  out.decode_rows = from.decode_rows;
  return out;
}

AgainstRaw ReadyRank(std::uint32_t rank,
                     const TpLinkOptions& options = Options()) {
  auto out = RealRank(rank, options);
  (void)out.raw->Send(out.raw->Config(WireConfig(1 - rank)));
  std::string error;
  if (!out.channel->Handshake(Config(rank), &error)) {
    Broken("handshake with a raw rank: " + error);
  }
  (void)out.raw->Take();
  return out;
}

// ---- Pairing ----

void OptionChecks() {
  Section("pairing options");
  const auto both = [](const std::string& name, const TpLinkOptions& options) {
    std::string error0, error1;
    Say(name + ": rank 0 " +
        Outcome(TpControlChannel::Listen(options, &error0) != nullptr, error0));
    Say(name + ": rank 1 " +
        Outcome(TpControlChannel::Connect(options, &error1) != nullptr,
                error1));
  };
  auto options = Options();
  options.pair_timeout = milliseconds(150);
  options.bind_address.clear();
  options.host.clear();
  options.port = 1;
  both("no address", options);
  for (const std::size_t bytes : {0, 31, 4097}) {
    options = Options();
    options.token = std::string(bytes, 'x');
    both("token of " + std::to_string(bytes) + " bytes", options);
  }
  options = Options();
  options.transport = TpTransport::kRdma;
  both("rdma without a device", options);
  options = Options();
  std::string error;
  options.bind_address = "192.0.2.1";
  (void)TpBind(options, &error);
  Say("a foreign address: " + error);
  options = Options();
  const auto taken = Bind(&options);
  (void)TpBind(options, &error);
  Say("a port in use: " + error);
  net::CloseSocket(taken);
  const auto silent = BindWithoutListening(&options);
  options.pair_timeout = milliseconds(250);
  const auto started = Clock::now();
  Say("nobody listens: " +
      Outcome(TpControlChannel::Connect(options, &error) != nullptr, error));
  if (Clock::now() - started < milliseconds(250)) {
    Say("rank 1 gave up early");
  }
  net::CloseSocket(silent);
  options.bind_address = "127.0.0.1";
  options.port = 0;
  Say("nobody connects: " +
      Outcome(TpControlChannel::Listen(options, &error) != nullptr, error));
}

/// Rank 0 while `stranger` uses its port; then rank 1 pairs, or does not.
void Rank0Against(const std::string& name,
                  const std::function<std::string(std::uint16_t)>& stranger,
                  bool rank1_follows, TpLinkOptions options = Options()) {
  if (!rank1_follows) {
    options.pair_timeout = milliseconds(500);
  }
  const auto listener = Bind(&options);
  std::shared_ptr<TpControlChannel> rank0, rank1;
  std::string error0, error1, saw;
  {
    Say("rank 0, " + name);
    CapturedLog log;
    std::thread acceptor(
        [&] { rank0 = TpControlChannel::Accept(listener, options, &error0); });
    saw = stranger(options.port);
    if (rank1_follows) {
      rank1 = TpControlChannel::Connect(options, &error1);
    }
    acceptor.join();
  }
  Say("  stranger saw " + saw);
  Say("  rank 0 " + Outcome(rank0 != nullptr, error0));
  if (rank1_follows) {
    Say("  rank 1 " + Outcome(rank1 != nullptr, error1));
  }
}

void Rank0Pairing() {
  Section("rank 0 pairing");
  auto quick = Options();
  quick.proof_timeout = milliseconds(200);
  const auto closes = [](std::uint16_t port) {
    Raw::Connect(port)->Close();
    return std::string("nothing");
  };
  for (const bool follows : {false, true}) {
    Rank0Against("a stranger that closes at once", closes, follows);
  }
  Rank0Against(
      "a stranger that resets",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->Send(Bytes(10, 1));
        raw->Reset();
        return std::string("nothing");
      },
      true);
  Rank0Against(
      "a hello cut short",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->SendFirst(raw->Hello(), 39);
        (void)net::ShutdownSocket(raw->socket(), net::ShutdownHow::kWrite);
        return raw->Rest();
      },
      true);
  Rank0Against(
      "a silent stranger",
      [](std::uint16_t port) { return Raw::Connect(port)->Rest(); }, true,
      quick);
  const auto hello = [](std::uint8_t rank, std::uint8_t channel,
                        const std::function<void(std::uint8_t*)>& change) {
    return [=](std::uint16_t port) {
      auto raw = Raw::Connect(port, channel, rank);
      auto bytes = raw->Hello();
      if (change) {
        change(bytes.data());
      }
      (void)raw->Send(bytes);
      return raw->Rest();
    };
  };
  constexpr auto kControl = GUFO_TP_CHANNEL_CONTROL;
  Rank0Against("another protocol",
               hello(1, kControl, [](auto* at) { at[0] ^= 1; }), true);
  Rank0Against("version 31", hello(1, kControl, [](auto* at) { at[4] = 31; }),
               true);
  Rank0Against("version 33", hello(1, kControl, [](auto* at) { at[4] = 33; }),
               false);
  Rank0Against("version 288 (high byte)",
               hello(1, kControl, [](auto* at) { at[5] = 1; }), true);
  Rank0Against("the bulk channel", hello(1, GUFO_TP_CHANNEL_BULK, {}), true);
  Rank0Against("an unknown channel",
               hello(1, kControl, [](auto* at) { at[6] = 9; }), true);
  Rank0Against("another rank 0", hello(0, kControl, {}), true);
  Rank0Against("rank 5", hello(1, kControl, [](auto* at) { at[7] = 5; }), true);
  Rank0Against(
      "a guessed proof",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->Send(raw->Hello());
        (void)raw->Send(Bytes(GUFO_TP_PROOF_BYTES, 0x5a));
        return raw->Rest();
      },
      true);
  Rank0Against(
      "another token",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port, GUFO_TP_CHANNEL_CONTROL, 1,
                                std::string(32, 'o'));
        (void)raw->Send(raw->Hello());
        (void)raw->TakeHello();
        (void)raw->Send(raw->Proof());
        return raw->Rest();
      },
      true);
  Rank0Against(
      "a stranger that leaves after the hellos",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->Send(raw->Hello());
        (void)raw->TakeHello();
        raw->Close();
        return std::string("the hello");
      },
      true);
  Rank0Against(
      "a proof cut short",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->Send(raw->Hello());
        (void)raw->TakeHello();
        (void)raw->SendFirst(raw->Proof(), 31);
        (void)net::ShutdownSocket(raw->socket(), net::ShutdownHow::kWrite);
        return raw->Rest();
      },
      true);
  Rank0Against(
      "a proof that never comes",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        (void)raw->Send(raw->Hello());
        return raw->Rest();
      },
      true, quick);
  Rank0Against(
      "trickled bytes",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        const auto bytes = raw->Hello();
        for (std::size_t at = 0; at < 20; ++at) {
          if (!raw->Send(std::span(bytes).subspan(at, 1))) {
            break;
          }
          std::this_thread::sleep_for(milliseconds(25));
        }
        return std::string("its bytes accepted");
      },
      true, quick);
  Rank0Against(
      "eight refused connections",
      [&](std::uint16_t port) {
        for (int at = 0; at < 8; ++at) {
          (void)hello(1, kControl, [](auto* bytes) { bytes[4] = 30; })(port);
        }
        return std::string("eight refusals");
      },
      true);
  // A slow rank 1 is still rank 1: its bytes may come in any pieces.
  Rank0Against(
      "a proof in single bytes",
      [](std::uint16_t port) {
        auto raw = Raw::Connect(port);
        const auto each = [&](std::span<const std::uint8_t> bytes) {
          for (const auto& byte : bytes) {
            (void)raw->Send({&byte, 1});
          }
        };
        each(raw->Hello());
        (void)raw->TakeHello();
        each(raw->Proof());
        return std::string(raw->TakeProof() ? "rank 0's proof" : "no proof");
      },
      false);
}

/// Rank 1 while `serve` plays rank 0 on a raw listener.
void Rank1Against(const std::string& name,
                  const std::function<std::string(net::Socket)>& serve,
                  TpLinkOptions options = Options()) {
  const auto listener = Bind(&options);
  std::string error, saw;
  std::shared_ptr<TpControlChannel> rank1;
  {
    Say("rank 1, " + name);
    CapturedLog log;
    std::thread server([&] { saw = serve(listener); });
    rank1 = TpControlChannel::Connect(options, &error);
    server.join();
  }
  net::CloseSocket(listener);
  Say("  rank 0 saw " + saw);
  Say("  rank 1 " + Outcome(rank1 != nullptr, error));
}

void Rank1Pairing() {
  Section("rank 1 pairing");
  Rank1Against("closed at once", [](net::Socket listener) {
    auto raw = Raw::Accept(listener);
    (void)raw->Read(GUFO_TP_HELLO_BYTES);
    raw->Close();
    return std::string("a hello");
  });
  Rank1Against("reset", [](net::Socket listener) {
    auto raw = Raw::Accept(listener);
    (void)raw->Read(GUFO_TP_HELLO_BYTES);
    raw->Reset();
    return std::string("a hello");
  });
  const auto answers = [](const std::function<void(std::uint8_t*)>& change,
                          std::size_t bytes = GUFO_TP_HELLO_BYTES) {
    return [=](net::Socket listener) {
      auto raw = Raw::Accept(listener);
      (void)raw->Read(GUFO_TP_HELLO_BYTES);
      auto hello = raw->Hello();
      if (change) {
        change(hello.data());
      }
      (void)raw->Send(std::span(hello).first(bytes));
      (void)net::ShutdownSocket(raw->socket(), net::ShutdownHow::kWrite);
      return "a hello, " + raw->Rest();
    };
  };
  Rank1Against("a hello cut short", answers({}, 12));
  Rank1Against("another protocol", answers([](auto* at) { at[3] ^= 1; }));
  Rank1Against("version 31", answers([](auto* at) { at[4] = 31; }));
  Rank1Against("version 33", answers([](auto* at) { at[4] = 33; }));
  Rank1Against("the bulk channel", answers([](auto* at) { at[6] = 2; }));
  Rank1Against("another rank 1", answers([](auto* at) { at[7] = 1; }));
  Rank1Against("refused after its proof", answers({}));
  Rank1Against("a wrong proof", [](net::Socket listener) {
    auto raw = Raw::Accept(listener);
    (void)raw->TakeHello();
    (void)raw->Send(raw->Hello());
    const bool proven = raw->TakeProof();
    (void)raw->Send(Bytes(GUFO_TP_PROOF_BYTES, 0x5a));
    return std::string(proven ? "a good proof, " : "a bad proof, ") +
           raw->Rest();
  });
  Rank1Against("a proof cut short", [](net::Socket listener) {
    auto raw = Raw::Accept(listener);
    (void)raw->TakeHello();
    (void)raw->Send(raw->Hello());
    (void)raw->TakeProof();
    (void)raw->SendFirst(raw->Proof(), 16);
    raw->Close();
    return std::string("a good proof");
  });
  auto quick = Options();
  quick.proof_timeout = milliseconds(200);
  Rank1Against(
      "no proof in time",
      [](net::Socket listener) {
        auto raw = Raw::Accept(listener);
        (void)raw->TakeHello();
        (void)raw->Send(raw->Hello());
        return raw->Rest();
      },
      quick);
  // Rank 0 that never answers: rank 1 connects again every three proof
  // timeouts, until its pairing deadline.
  quick.proof_timeout = milliseconds(100);
  quick.pair_timeout = milliseconds(750);
  Rank1Against(
      "a rank 0 that never answers",
      [](net::Socket listener) {
        std::vector<std::unique_ptr<Raw>> held;
        while (net::WaitReadable(listener, 500) == net::WaitResult::kReady) {
          held.push_back(Raw::Accept(listener));
        }
        return std::to_string(held.size()) + " connections";
      },
      quick);
  // Rank 0 that answers the second connection.
  quick.pair_timeout = milliseconds(3000);
  Rank1Against(
      "a rank 0 that answers late",
      [](net::Socket listener) {
        const auto silent = Raw::Accept(listener);
        Raw::Accept(listener)->Pair(0);
        return std::string("two connections");
      },
      quick);
  // Rank 0 starts after rank 1.
  auto options = Options();
  options.port = FreePorts(1);
  std::string error1, error0;
  auto connecting = std::async(std::launch::async, [&] {
    return TpControlChannel::Connect(options, &error1);
  });
  std::this_thread::sleep_for(milliseconds(250));
  const auto rank0 = TpControlChannel::Listen(options, &error0);
  Say("rank 0 starts late: rank 0 " + Outcome(rank0 != nullptr, error0) +
      ", rank 1 " + Outcome(connecting.get() != nullptr, error1));
}

// ---- Control channel ----

void ControlHandshake() {
  Section("control handshake");
  {
    const auto ranks = PairControl();
    std::string error;
    Say("a command before the handshake: " +
        Outcome(ranks.rank0->SendCommand({}, &error), error));
    TpControlCommand command;
    Say("receiving before the handshake: " +
        Outcome(ranks.rank1->ReceiveCommand(&command, &error), error));
    TpControlResponse response;
    Say("a response before the handshake: " +
        Outcome(ranks.rank1->SendResponse({}, &error), error));
    Say("receiving a response before the handshake: " +
        Outcome(ranks.rank0->ReceiveResponse(&response, &error), error));
    const auto refuses = [&](const std::string& name, auto change) {
      auto config = Config(0);
      change(config);
      std::string why;
      Say(name + ": " + Outcome(ranks.rank0->Handshake(config, &why), why));
    };
    refuses("world size 1", [](auto& config) { config.world_size = 1; });
    refuses("the other rank", [](auto& config) { config.rank = 1; });
    refuses("rank 2", [](auto& config) { config.rank = 2; });
    refuses("no context", [](auto& config) { config.max_context = 0; });
    refuses("no chunk", [](auto& config) { config.prefill_chunk_tokens = 0; });
    refuses("no sessions", [](auto& config) { config.sessions = 0; });
    refuses("MTP without drafts",
            [](auto& config) { config.max_draft_tokens = 0; });
    const auto agreed = Agree(ranks);
    Say("then rank 0 " + Outcome(agreed.ok0, agreed.error0) + ", rank 1 " +
        Outcome(agreed.ok1, agreed.error1));
    Say("rows " + std::to_string(ranks.rank0->decode_rows()) + " and " +
        std::to_string(ranks.rank1->decode_rows()) + ", ranks " +
        std::to_string(ranks.rank0->rank()) + " and " +
        std::to_string(ranks.rank1->rank()) + ", world " +
        std::to_string(ranks.rank0->world_size()) + ", rank 1's port " +
        std::to_string(ranks.rank1->port()));
    Say("a second handshake: " +
        Outcome(ranks.rank0->Handshake(Config(0), &error), error));
  }
  for (const auto& [rows0, rows1] :
       {std::pair{0U, 0U}, {0U, 9U}, {8U, 0U}, {8U, 9U}}) {
    const auto ranks = PairControl();
    auto config0 = Config(0), config1 = Config(1);
    config0.decode_rows = rows0;
    config1.decode_rows = rows1;
    (void)Agree(ranks, config0, config1);
    Say("rows " + std::to_string(rows0) + " and " + std::to_string(rows1) +
        " agree on " + std::to_string(ranks.rank0->decode_rows()) + " and " +
        std::to_string(ranks.rank1->decode_rows()));
  }
  const auto differs = [](const std::string& name, auto change) {
    const auto ranks = PairControl();
    auto config1 = Config(1);
    change(config1);
    const auto agreed = Agree(ranks, Config(0), config1);
    Say(name + "\n  rank 0 " + Outcome(agreed.ok0, agreed.error0) +
        "\n  rank 1 " + Outcome(agreed.ok1, agreed.error1));
  };
  differs("context", [](auto& config) { config.max_context = 2048; });
  differs("chunk", [](auto& config) { config.prefill_chunk_tokens = 256; });
  differs("MTP", [](auto& config) { config.use_mtp = false; });
  differs("drafts", [](auto& config) { config.max_draft_tokens = 3; });
  differs("sessions", [](auto& config) { config.sessions = 1; });
  differs("vision", [](auto& config) { config.vision = true; });
  differs("YaRN", [](auto& config) { config.yarn = true; });
  differs("disk", [](auto& config) { config.disk_cache_bytes = 0; });
  differs("model", [](auto& config) { config.model_identity[31] = 0; });
  differs("everything", [](auto& config) {
    config = TpControlConfig{.rank = 1,
                             .world_size = 2,
                             .max_context = 1,
                             .max_draft_tokens = 1,
                             .prefill_chunk_tokens = 1,
                             .sessions = 1,
                             .vision = true,
                             .yarn = true};
  });

  // What a peer can do to a rank that waits for its configuration.
  for (const std::uint32_t rank : {0U, 1U}) {
    const auto against = [&](const std::string& name, auto act) {
      auto pair = RealRank(rank);
      std::string error;
      std::thread peer([&] { act(*pair.raw); });
      const bool ok =
          pair.channel->Handshake(Config(rank), &error, milliseconds(300));
      peer.join();
      Say("rank " + std::to_string(rank) + ", " + name + ": " +
          Outcome(ok, error));
      std::string later;
      Say("  a second try: " +
          Outcome(
              pair.channel->Handshake(Config(rank), &later, milliseconds(300)),
              later));
    };
    against("a peer that closes", [](Raw& raw) {
      (void)raw.Take();
      raw.Close();
    });
    against("a silent peer", [](Raw&) {});
    against("a header cut short", [&](Raw& raw) {
      (void)raw.Take();
      (void)raw.SendFirst(raw.Config(WireConfig(1 - rank)), 20);
      (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
    });
    against("a body cut short", [&](Raw& raw) {
      (void)raw.Take();
      (void)raw.SendFirst(raw.Config(WireConfig(1 - rank)), 60);
      (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
    });
    against("a changed tag", [&](Raw& raw) {
      auto frame = raw.Config(WireConfig(1 - rank));
      frame.back() ^= 1;
      (void)raw.Send(frame);
    });
    against("another kind of frame",
            [](Raw& raw) { (void)raw.Send(raw.Bulk({.kind = 4}, {})); });
    against("no frame at all",
            [](Raw& raw) { (void)raw.Send(Bytes(64, 0x20)); });
  }
  // The bytes a rank sends.
  for (const std::uint32_t rank : {0U, 1U}) {
    auto pair = RealRank(rank);
    (void)pair.raw->Send(pair.raw->Config(WireConfig(1 - rank)));
    std::string error;
    (void)pair.channel->Handshake(Config(rank), &error);
    Say("rank " + std::to_string(rank) + " configuration " + pair.raw->Take());
  }
}

/// Requests, instructions and answers of every shape the codec has.
std::vector<TpControlCommand> Commands() {
  std::vector<TpControlCommand> out;
  out.push_back({.sequence = 7,
                 .max_tokens = 4,
                 .cache_prompt = true,
                 .cache_prefix_tokens = 2,
                 .prompt_tokens = {10, 11, 12},
                 .client_id = "probe"});
  auto full = out.front();
  full.sequence = 8;
  full.prompt_context = {1, 0, 2, 255};
  full.sampling = {.temperature = 0.8F,
                   .top_k = 40,
                   .top_p = 0.9F,
                   .min_p = 0.05F,
                   .min_keep = 2,
                   .seed = 7,
                   .repeat_penalty = 1.1F,
                   .repeat_last_n = 32,
                   .frequency_penalty = 0.2F,
                   .presence_penalty = -0.3F};
  full.sampling.logprobs = 0;
  full.constrained = true;
  full.constraint_source = TpConstraintSource{
      .response_format_json = R"({"type":"json_object"})",
      .response_format_responses = true,
      .tools = {{"lookup", "Look up.", R"({"a":1})", R"({"b":2})"}, {"empty"}},
      .tool_choice = 2,
      .parallel_tool_calls = false,
      .initial_output_state = gufo::ext::InitialOutputState::kAuto,
      .history_tool_calls = true};
  full.reasoning_budget = 4096;
  full.reasoning_initial = gufo::ext::InitialOutputState::kThought;
  full.stop_at_eos = false;
  out.push_back(full);
  const auto call = [&](std::uint64_t sequence, TpInstruction instruction) {
    out.push_back({.sequence = sequence,
                   .kind = TpControlCommandKind::kInstruction,
                   .instruction = std::move(instruction)});
  };
  using Op = TpInstructionOp;
  call(7, {.op = Op::kPromptContext, .index = 1, .state = 3});
  call(7, {.op = Op::kPrefill,
           .index = 2,
           .state = 1,
           .offset = 512,
           .count = 512,
           .prompt_size = 2054,
           .lookahead = 1024,
           .prompt_end = 3078,
           .prefill_plan = 257});
  call(7, {.op = Op::kAdvance, .index = 3, .token = 248068});
  call(7, {.op = Op::kDecode,
           .index = 4,
           .count = 8,
           .rng = 0x0123456789abcdefULL,
           .pending = 248067,
           .drafts = 5});
  call(0, {.op = Op::kAdvanceBatch,
           .index = 5,
           .batch = {{.sequence = 7, .state = 2, .token = 9},
                     {.sequence = 8, .state = 0, .token = 11}}});
  call(0, {.op = Op::kDecodeBatch,
           .index = 6,
           .batch =
               {{.sequence = 7, .state = 2, .count = 8, .rng = 5, .pending = 3},
                {.sequence = 8, .state = 0, .count = 1}},
           .batch_drafts = 4});
  call(0, {.op = Op::kBeginRestore,
           .index = 7,
           .state = 3,
           .positions = {{1, 2048}, {2, 0}}});
  call(0, {.op = Op::kLoadStashed,
           .index = 8,
           .state = 2,
           .component = 3,
           .first = 256,
           .end = 384,
           .key = 0x0123456789abcdefULL,
           .key_first = 64});
  call(0, {.op = Op::kStash,
           .index = 9,
           .state = 3,
           .component = 2,
           .is_private = 1,
           .first = 16,
           .end = 32,
           .key = 77});
  call(0, {.op = Op::kReconcile, .index = 10, .state = 3, .first = 2048});
  call(0, {.op = Op::kInvalidate, .index = 11});
  call(7, {.op = Op::kEnd, .index = 12, .count = 3, .digest = ~0ULL});
  out.push_back({.sequence = 0, .kind = TpControlCommandKind::kGoodbye});
  return out;
}

std::vector<TpControlResponse> Responses() {
  return {{.instruction_index = 7,
           .sequence = 0,
           .kind = TpControlResponseKind::kInstruction},
          {.instruction_index = 8,
           .sequence = 7,
           .error = "restore failed",
           .kind = TpControlResponseKind::kInstruction},
          {.sequence = 7,
           .tokens = {1, 2, 300000},
           .draft_tokens = 9,
           .draft_accepted_tokens = 5,
           .cached_prompt_tokens = 2,
           .cache_snapshot_bytes = 1ULL << 40},
          {.sequence = 8, .error = "worker failed"}};
}

std::string Show(const TpControlCommand& command) {
  std::ostringstream out;
  out << "command kind=" << static_cast<int>(command.kind)
      << " sequence=" << command.sequence << " max=" << command.max_tokens
      << " cache=" << command.cache_prompt << '/' << command.cache_prefix_tokens
      << " client=" << command.client_id << " tokens=";
  for (const auto token : command.prompt_tokens) {
    out << token << ',';
  }
  out << " context=" << Raw::Runs(command.prompt_context)
      << " eos=" << command.stop_at_eos
      << " constrained=" << command.constrained;
  const auto& sampling = command.sampling;
  out << " sampling=" << sampling.temperature << ',' << sampling.top_k << ','
      << sampling.top_p << ',' << sampling.min_p << ',' << sampling.min_keep
      << ',' << sampling.seed << ',' << sampling.repeat_penalty << ','
      << sampling.repeat_last_n << ',' << sampling.frequency_penalty << ','
      << sampling.presence_penalty << ','
      << (sampling.logprobs ? std::to_string(*sampling.logprobs) : "none");
  if (command.constraint_source) {
    const auto& source = *command.constraint_source;
    out << " source=" << source.response_format_json << ','
        << source.response_format_responses << ',' << source.parallel_tool_calls
        << ',' << static_cast<int>(source.initial_output_state) << ','
        << source.history_tool_calls << ','
        << static_cast<int>(source.tool_choice);
    for (const auto& tool : source.tools) {
      out << " tool=" << tool.name << '|' << tool.description << '|'
          << tool.parameters_json << '|' << tool.definition_json;
    }
  }
  if (command.reasoning_budget) {
    out << " budget=" << *command.reasoning_budget << ','
        << static_cast<int>(command.reasoning_initial);
  }
  const auto& call = command.instruction;
  if (command.kind == TpControlCommandKind::kInstruction) {
    out << " op=" << static_cast<int>(call.op) << " index=" << call.index
        << " state=" << call.state << " token=" << call.token
        << " offset=" << call.offset << " count=" << call.count
        << " prompt=" << call.prompt_size << " digest=" << call.digest
        << " rng=" << call.rng << " pending=" << call.pending
        << " component=" << call.component << " private=" << call.is_private
        << " rows=" << call.first << '-' << call.end << " key=" << call.key
        << '/' << call.key_first << " drafts=" << call.batch_drafts << '/'
        << call.drafts << " plan=" << call.lookahead << '/' << call.prompt_end
        << '/' << call.prefill_plan;
    for (const auto& [component, rows] : call.positions) {
      out << " position=" << component << ':' << rows;
    }
    for (const auto& member : call.batch) {
      out << " member=" << member.sequence << ',' << member.state << ','
          << member.token << ',' << member.count << ',' << member.rng << ','
          << member.pending << ',' << member.drafts;
    }
  }
  return out.str();
}

std::string Show(const TpControlResponse& response) {
  std::ostringstream out;
  out << "response kind=" << static_cast<int>(response.kind)
      << " sequence=" << response.sequence
      << " index=" << response.instruction_index << " tokens=";
  for (const auto token : response.tokens) {
    out << token << ',';
  }
  out << " drafts=" << response.draft_accepted_tokens << '/'
      << response.draft_tokens << " cached=" << response.cached_prompt_tokens
      << " snapshot=" << response.cache_snapshot_bytes
      << " error=" << response.error;
  return out.str();
}

void ControlMessages() {
  Section("control messages");
  {
    const auto ranks = ReadyControl();
    std::string error;
    TpControlCommand command;
    TpControlResponse response;
    Say("rank 1 sends a command: " +
        Outcome(ranks.rank1->SendCommand({}, &error), error));
    Say("rank 0 receives a command: " +
        Outcome(ranks.rank0->ReceiveCommand(&command, &error), error));
    Say("rank 1 receives into nothing: " +
        Outcome(ranks.rank1->ReceiveCommand(nullptr, &error), error));
    Say("rank 0 sends a response: " +
        Outcome(ranks.rank0->SendResponse({}, &error), error));
    Say("rank 1 receives a response: " +
        Outcome(ranks.rank1->ReceiveResponse(&response, &error), error));
    Say("rank 0 receives into nothing: " +
        Outcome(ranks.rank0->ReceiveResponse(nullptr, &error), error));
    TpControlCommand bad = Commands().front();
    bad.prompt_tokens.assign(4097, 1);
    Say("a prompt past the context: " +
        Outcome(ranks.rank0->SendCommand(bad, &error), error));
    bad = Commands().front();
    bad.sampling.top_p = 1.5F;
    Say("invalid sampling: " +
        Outcome(ranks.rank0->SendCommand(bad, &error), error));
    bad = Commands().front();
    bad.sampling.seed = -7;
    Say("an invalid seed: " +
        Outcome(ranks.rank0->SendCommand(bad, &error), error));
    bad = Commands().front();
    bad.sequence = 0;
    Say("a request without a sequence: " +
        Outcome(ranks.rank0->SendCommand(bad, &error), error));
    (void)ranks.rank1->ReceiveCommand(&command, &error);
    TpControlResponse worse{.sequence = 0, .tokens = {1}};
    Say("a result without a sequence: " +
        Outcome(ranks.rank1->SendResponse(worse, &error), error));
    (void)ranks.rank0->ReceiveResponse(&response, &error);
    // A refused message leaves the channel as it was.
    for (const auto& sent : Commands()) {
      if (!ranks.rank0->SendCommand(sent, &error) ||
          !ranks.rank1->ReceiveCommand(&command, &error)) {
        Say("failed: " + error);
        break;
      }
      Say(Show(command));
    }
    for (const auto& sent : Responses()) {
      if (!ranks.rank1->SendResponse(sent, &error) ||
          !ranks.rank0->ReceiveResponse(&response, &error)) {
        Say("failed: " + error);
        break;
      }
      Say(Show(response));
    }
  }
  {
    auto pair = ReadyRank(0);
    std::string error;
    for (const auto& command : Commands()) {
      (void)pair.channel->SendCommand(command, &error);
      Say("wire command " + pair.raw->Take());
    }
  }
  {
    auto pair = ReadyRank(1);
    std::string error;
    for (const auto& response : Responses()) {
      (void)pair.channel->SendResponse(response, &error);
      Say("wire response " + pair.raw->Take());
    }
  }
}

/// A rank that receives while its peer misbehaves; two receives, so the
/// transcript shows what an error leaves behind.
void ReceiveAgainst(std::uint32_t rank, const std::string& name,
                    const std::function<void(Raw&)>& act) {
  auto pair = ReadyRank(rank);
  std::thread peer([&] { act(*pair.raw); });
  Say("rank " + std::to_string(rank) + ", " + name);
  for (int at = 0; at < 3; ++at) {
    std::string error;
    bool ok = false;
    std::string shown;
    if (rank == 1) {
      TpControlCommand command;
      ok = pair.channel->ReceiveCommand(&command, &error);
      shown = Show(command);
    } else {
      TpControlResponse response;
      ok = pair.channel->ReceiveResponse(&response, &error);
      shown = Show(response);
    }
    Say("  " + (ok ? shown : Outcome(false, error)));
    if (!ok && at > 0) {
      break;
    }
  }
  peer.join();
}

GufoTpCommand Advance(std::uint64_t index) {
  GufoTpCommand command{};
  command.kind = 2;
  command.sequence = 7;
  command.stop_at_eos = 1;
  command.sampling = {.repeat_penalty = 1.0F};
  const auto defaults = gufo::sampling::SamplingConfig{};
  command.sampling = {.temperature = defaults.temperature,
                      .top_k = defaults.top_k,
                      .top_p = defaults.top_p,
                      .min_p = defaults.min_p,
                      .min_keep = defaults.min_keep,
                      .seed = defaults.seed,
                      .repeat_penalty = defaults.repeat_penalty,
                      .frequency_penalty = defaults.frequency_penalty,
                      .repeat_last_n = defaults.repeat_last_n,
                      .presence_penalty = defaults.presence_penalty};
  command.instruction.op = 3;
  command.instruction.index = index;
  command.instruction.token = 5;
  command.instruction.pending = -1;
  return command;
}

void ControlLoss() {
  Section("control loss");
  const auto end = [](Raw& raw) {
    (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
  };
  for (const std::uint32_t rank : {0U, 1U}) {
    const auto message = [rank](Raw& raw, std::uint64_t index) {
      GufoTpResponse response{};
      response.sequence = 7;
      response.instruction_index = index;
      response.kind = 2;
      return rank == 1 ? raw.Command(Advance(index)) : raw.Response(response);
    };
    ReceiveAgainst(rank, "a peer that closes", end);
    ReceiveAgainst(rank, "a peer that resets", [](Raw& raw) { raw.Reset(); });
    ReceiveAgainst(rank, "a message, then a close", [&](Raw& raw) {
      (void)raw.Send(message(raw, 1));
      end(raw);
    });
    ReceiveAgainst(rank, "two messages at once, then a close", [&](Raw& raw) {
      auto both = message(raw, 1);
      const auto second = message(raw, 2);
      both.insert(both.end(), second.begin(), second.end());
      (void)raw.Send(both);
      end(raw);
    });
    ReceiveAgainst(rank, "a message and half of the next", [&](Raw& raw) {
      auto both = message(raw, 1);
      const auto second = message(raw, 2);
      both.insert(both.end(), second.begin(), second.begin() + 30);
      (void)raw.Send(both);
      end(raw);
    });
    ReceiveAgainst(rank, "a message in single bytes", [&](Raw& raw) {
      for (const auto byte : message(raw, 1)) {
        (void)raw.Send({&byte, 1});
      }
      end(raw);
    });
    ReceiveAgainst(rank, "a header cut short", [&](Raw& raw) {
      (void)raw.SendFirst(message(raw, 1), 23);
      end(raw);
    });
    ReceiveAgainst(rank, "a message changed in flight", [&](Raw& raw) {
      auto frame = message(raw, 1);
      frame[GUFO_TP_HEADER_BYTES] ^= 1;
      (void)raw.Send(frame);
      (void)raw.Send(message(raw, 2));
      end(raw);
    });
    ReceiveAgainst(rank, "a message sent twice", [&](Raw& raw) {
      const auto frame = message(raw, 1);
      (void)raw.Send(frame);
      (void)raw.Send(frame);
      end(raw);
    });
    ReceiveAgainst(rank, "a lost message", [&](Raw& raw) {
      (void)message(raw, 1);
      (void)raw.Send(message(raw, 2));
      end(raw);
    });
    ReceiveAgainst(rank, "another kind of frame", [&](Raw& raw) {
      (void)raw.Send(raw.Bulk({.kind = 4}, {}));
      (void)raw.Send(message(raw, 2));
      end(raw);
    });
    ReceiveAgainst(rank, "a length past the limit", [&](Raw& raw) {
      auto frame = message(raw, 1);
      frame[11] = 0x7f;
      (void)raw.Send(frame);
      end(raw);
    });
  }
  ReceiveAgainst(1, "a prompt past the context", [&](Raw& raw) {
    auto command = Advance(0);
    const std::vector<std::int32_t> tokens(4097, 1);
    command.kind = 1;
    command.instruction = {};
    command.instruction.pending = -1;
    command.max_tokens = 1;
    command.prompt_tokens = tokens.data();
    command.prompt_token_count = tokens.size();
    (void)raw.Send(raw.Command(command));
    (void)raw.Send(raw.Command(Advance(2)));
    end(raw);
  });

  // Sending to a peer that went away. The first sends may still fit into the
  // socket buffer, so only the failure and what follows it are recorded.
  for (const bool reset : {false, true}) {
    auto pair = ReadyRank(0);
    reset ? pair.raw->Reset() : pair.raw->Close();
    std::string error;
    for (int at = 0; at < 200; ++at) {
      if (!pair.channel->SendCommand(Commands().front(), &error)) {
        break;
      }
      std::this_thread::sleep_for(milliseconds(1));
    }
    Say(std::string("sending after a ") + (reset ? "reset" : "close") + ": " +
        error);
    std::string later;
    Say("  then: " +
        Outcome(pair.channel->SendCommand(Commands().front(), &later), later));
  }

  // One thread blocked in a receive, ended from another.
  for (const std::uint32_t rank : {0U, 1U}) {
    auto pair = ReadyRank(rank);
    const auto receive = [&] {
      std::string error;
      TpControlCommand command;
      TpControlResponse response;
      const bool ok = rank == 1
                          ? pair.channel->ReceiveCommand(&command, &error)
                          : pair.channel->ReceiveResponse(&response, &error);
      return Outcome(ok, error);
    };
    auto blocked = std::async(std::launch::async, receive);
    auto waiting = std::async(std::launch::async, [&] {
      std::this_thread::sleep_for(milliseconds(50));
      return receive();
    });
    std::this_thread::sleep_for(milliseconds(120));
    pair.channel->Interrupt();
    Say("rank " + std::to_string(rank) +
        " interrupted while receiving: " + blocked.get() +
        "\n  a second receiver: " + waiting.get() + "\n  then: " + receive());
    pair.channel->Interrupt();
    Say("  the peer saw " + pair.raw->Rest());
  }

  // A send the peer does not read, and a second sender behind it.
  auto options = Options();
  const auto stalled = [&](const std::string& name, milliseconds send_timeout,
                           const std::function<void(AgainstRaw&)>& act) {
    options.send_timeout = send_timeout;
    auto pair = ReadyRank(0, options);
    auto large = Commands().front();
    large.prompt_context.assign(60 << 20, 0x11);
    auto first = std::async(std::launch::async, [&] {
      std::string error;
      const bool ok = pair.channel->SendCommand(large, &error);
      return Outcome(ok, error);
    });
    std::vector<std::future<std::string>> later;
    for (int at = 0; at < 3; ++at) {
      later.push_back(std::async(std::launch::async, [&] {
        std::this_thread::sleep_for(milliseconds(150));
        std::string error;
        const bool ok = pair.channel->SendCommand(Commands().front(), &error);
        return Outcome(ok, error);
      }));
    }
    std::this_thread::sleep_for(milliseconds(300));
    act(pair);
    Say(name + ": " + first.get());
    for (auto& waiting : later) {
      Say("  a waiting sender: " + waiting.get());
    }
  };
  stalled("a send that times out", milliseconds(500), [](AgainstRaw&) {});
  stalled("a send interrupted", milliseconds(60000),
          [](AgainstRaw& pair) { pair.channel->Interrupt(); });
  stalled("a send whose peer resets", milliseconds(60000),
          [](AgainstRaw& pair) { pair.raw->Reset(); });
  stalled("a send read late", milliseconds(60000), [](AgainstRaw& pair) {
    Bytes payload;
    (void)pair.raw->Take(&payload);
    Say("rank 1 reads " + std::to_string(payload.size()) + " bytes");
    for (int at = 0; at < 3; ++at) {
      (void)pair.raw->Take(&payload);
      Say("  then " + std::to_string(payload.size()));
    }
  });
}

void PeerWatch() {
  Section("peer watch");
  const auto watched = [](const std::string& name,
                          const std::function<void(AgainstRaw&)>& act) {
    auto pair = RealRank(0);
    std::mutex mutex;
    std::vector<std::string> calls;
    const auto on_lost = [&](const std::string& reason) {
      const std::lock_guard<std::mutex> lock(mutex);
      calls.push_back(reason);
    };
    pair.channel->WatchPeerUntilHandshake(on_lost);
    // Only one watch at a time.
    pair.channel->WatchPeerUntilHandshake(
        [&](const std::string&) { on_lost("a second watch"); });
    act(pair);
    std::this_thread::sleep_for(milliseconds(350));
    pair.channel.reset();
    const std::lock_guard<std::mutex> lock(mutex);
    Say(name + ": " + std::to_string(calls.size()) + " calls");
    for (const auto& reason : calls) {
      Say("  " + reason);
    }
  };
  watched("nothing happens", [](AgainstRaw&) {});
  watched("the peer closes", [](AgainstRaw& pair) { pair.raw->Close(); });
  watched("the peer resets", [](AgainstRaw& pair) { pair.raw->Reset(); });
  watched("the peer stops sending", [](AgainstRaw& pair) {
    (void)net::ShutdownSocket(pair.raw->socket(), net::ShutdownHow::kWrite);
  });
  watched("the peer's configuration arrives early", [](AgainstRaw& pair) {
    (void)pair.raw->Send(pair.raw->Config(WireConfig(1)));
  });
  watched("the peer closes after the handshake", [](AgainstRaw& pair) {
    (void)pair.raw->Send(pair.raw->Config(WireConfig(1)));
    std::string error;
    const auto started = Clock::now();
    Say("handshake under a watch: " +
        Outcome(pair.channel->Handshake(Config(0), &error), error));
    if (Clock::now() - started > milliseconds(300)) {
      Say("  it waited for the watch");
    }
    pair.channel->WatchPeerUntilHandshake(
        [](const std::string&) { Say("a watch after the handshake ran"); });
    pair.raw->Close();
  });
  // The callback drops the last owner of the channel.
  {
    auto pair = RealRank(0);
    std::promise<std::string> reason;
    auto* channel = pair.channel.get();
    auto owner =
        std::make_shared<std::shared_ptr<TpControlChannel>>(pair.channel);
    pair.channel.reset();
    channel->WatchPeerUntilHandshake([owner, &reason](std::string why) {
      owner->reset();
      reason.set_value(std::move(why));
    });
    pair.raw->Close();
    Say("the callback frees the channel: " + reason.get_future().get());
  }
}

void Broker() {
  Section("response broker");
  std::string error;
  const auto refused = [](const std::shared_ptr<TpControlChannel>& channel,
                          std::size_t capacity) {
    try {
      TpResponseBroker broker(channel, capacity);
      return std::string("created");
    } catch (const std::exception& exception) {
      return std::string(exception.what());
    }
  };
  {
    const auto ranks = ReadyControl();
    Say("no channel: " + refused(nullptr, 1));
    Say("rank 1: " + refused(ranks.rank1, 1));
    Say("no capacity: " + refused(ranks.rank0, 0));
  }
  const auto with = [&](const std::string& name, auto act) {
    const auto ranks = ReadyControl();
    TpResponseBroker broker(ranks.rank0, 2);
    Say(name);
    const auto say = [&](const std::string& what, bool ok,
                         const std::string& why) {
      Say("  " + what + ": " + Outcome(ok, why));
    };
    act(broker, *ranks.rank1, say, *ranks.rank0);
    std::string why;
    const auto failure = broker.Failure();
    Say("  failure: " + (failure.empty() ? "none" : failure));
  };
  const auto answer = [](TpControlChannel& rank1, std::uint64_t sequence) {
    std::string why;
    (void)rank1.SendResponse(
        {.sequence = sequence, .tokens = {static_cast<int>(sequence)}}, &why);
  };
  const auto acknowledge = [](TpControlChannel& rank1, std::uint64_t sequence,
                              std::uint64_t index, std::string text = {}) {
    std::string why;
    (void)rank1.SendResponse({.instruction_index = index,
                              .sequence = sequence,
                              .error = std::move(text),
                              .kind = TpControlResponseKind::kInstruction},
                             &why);
  };
  const auto until_stopped = [](TpResponseBroker& broker) {
    for (int at = 0; at < 2000 && broker.Failure().empty(); ++at) {
      std::this_thread::sleep_for(milliseconds(1));
    }
  };
  with("registrations", [&](auto& broker, auto&, auto say, auto&) {
    say("wait without an acknowledgement", broker.WaitForInstruction(&error),
        error);
    say("cancel without one", broker.CancelUnsentInstruction(&error), error);
    say("acknowledgement of an unknown request",
        broker.RegisterInstruction(5, 1, &error), error);
    say("request 5", broker.RegisterPendingResponse(5, &error), error);
    say("request 5 again", broker.RegisterPendingResponse(5, &error), error);
    say("request 6", broker.RegisterPendingResponse(6, &error), error);
    say("request 7", broker.RegisterPendingResponse(7, &error), error);
    say("acknowledgement", broker.RegisterInstruction(5, 1, &error), error);
    say("a second one", broker.RegisterInstruction(0, 2, &error), error);
    say("cancel it", broker.CancelUnsentInstruction(&error), error);
    say("cancel request 6", broker.CancelUnsentResponse(6, &error), error);
    say("cancel request 6 again", broker.CancelUnsentResponse(6, &error),
        error);
    TpControlResponse response;
    say("wait for request 6", broker.WaitForResponse(6, &response, &error),
        error);
    say("wait into nothing", broker.WaitForResponse(5, nullptr, &error), error);
  });
  with("answers out of order", [&](auto& broker, auto& rank1, auto say, auto&) {
    (void)broker.RegisterPendingResponse(5, &error);
    (void)broker.RegisterPendingResponse(6, &error);
    answer(rank1, 6);
    answer(rank1, 5);
    TpControlResponse response;
    for (const std::uint64_t sequence : {5, 6}) {
      const bool ok = broker.WaitForResponse(sequence, &response, &error);
      say("wait", ok, error);
      Say("  " + Show(response));
    }
    say("again", broker.WaitForResponse(6, &response, &error), error);
  });
  with("acknowledgements", [&](auto& broker, auto& rank1, auto say, auto&) {
    (void)broker.RegisterInstruction(0, 4, &error);
    acknowledge(rank1, 0, 4);
    error = "stale";
    say("success", broker.WaitForInstruction(&error), error);
    Say("  error text now '" + error + "'");
    (void)broker.RegisterInstruction(0, 5, &error);
    acknowledge(rank1, 0, 5, "restore failed");
    say("refusal", broker.WaitForInstruction(&error), error);
  });
  with("an unexpected acknowledgement",
       [&](auto& broker, auto& rank1, auto say, auto&) {
         (void)broker.RegisterPendingResponse(5, &error);
         acknowledge(rank1, 0, 9);
         TpControlResponse response;
         say("request 5", broker.WaitForResponse(5, &response, &error), error);
         say("register", broker.RegisterPendingResponse(6, &error), error);
         say("instruction", broker.RegisterInstruction(0, 1, &error), error);
       });
  with("an acknowledgement of another index",
       [&](auto& broker, auto& rank1, auto say, auto&) {
         (void)broker.RegisterInstruction(0, 5, &error);
         acknowledge(rank1, 0, 6);
         say("wait", broker.WaitForInstruction(&error), error);
       });
  with("a result before the acknowledgement",
       [&](auto& broker, auto& rank1, auto say, auto&) {
         (void)broker.RegisterPendingResponse(5, &error);
         (void)broker.RegisterInstruction(5, 5, &error);
         answer(rank1, 5);
         say("wait", broker.WaitForInstruction(&error), error);
       });
  with("an unknown result", [&](auto& broker, auto& rank1, auto say, auto&) {
    (void)broker.RegisterPendingResponse(5, &error);
    answer(rank1, 8);
    TpControlResponse response;
    say("request 5", broker.WaitForResponse(5, &response, &error), error);
  });
  with("a result sent twice", [&](auto& broker, auto& rank1, auto, auto&) {
    (void)broker.RegisterPendingResponse(5, &error);
    answer(rank1, 5);
    answer(rank1, 5);
    until_stopped(broker);
  });
  with("a result before its command went out",
       [&](auto& broker, auto& rank1, auto say, auto&) {
         (void)broker.RegisterPendingResponse(5, &error);
         answer(rank1, 5);
         std::this_thread::sleep_for(milliseconds(100));
         say("cancel", broker.CancelUnsentResponse(5, &error), error);
       });
  with("an acknowledgement before its instruction went out",
       [&](auto& broker, auto& rank1, auto say, auto&) {
         (void)broker.RegisterInstruction(0, 5, &error);
         acknowledge(rank1, 0, 5);
         std::this_thread::sleep_for(milliseconds(100));
         say("cancel", broker.CancelUnsentInstruction(&error), error);
       });
  with("waiters when rank 1 leaves",
       [&](auto& broker, auto& rank1, auto, auto&) {
         (void)broker.RegisterPendingResponse(5, &error);
         (void)broker.RegisterInstruction(0, 5, &error);
         auto one = std::async(std::launch::async, [&] {
           TpControlResponse response;
           std::string why;
           return Outcome(broker.WaitForResponse(5, &response, &why), why);
         });
         auto two = std::async(std::launch::async, [&] {
           std::string why;
           return Outcome(broker.WaitForInstruction(&why), why);
         });
         std::this_thread::sleep_for(milliseconds(50));
         rank1.Interrupt();
         Say("  response: " + one.get());
         Say("  acknowledgement: " + two.get());
       });
  with("waiters when rank 0 stops",
       [&](auto& broker, auto& rank1, auto, auto& rank0) {
         (void)broker.RegisterPendingResponse(5, &error);
         auto one = std::async(std::launch::async, [&] {
           TpControlResponse response;
           std::string why;
           return Outcome(broker.WaitForResponse(5, &response, &why), why);
         });
         std::this_thread::sleep_for(milliseconds(50));
         broker.FailAll("rank 0 stops");
         broker.FailAll("rank 0 stops again");
         Say("  response: " + one.get());
         std::string why;
         Say("  rank 0 sends: " +
             Outcome(rank0.SendCommand(Commands().front(), &why), why));
         TpControlCommand command;
         Say("  rank 1 receives: " +
             Outcome(rank1.ReceiveCommand(&command, &why), why));
       });
}

// ---- Bulk connection ----

struct BulkRank {
  std::shared_ptr<TpBulkSocket> socket;
  std::unique_ptr<Raw> raw;
};

BulkRank BulkAgainstRaw(TpLinkOptions options = Options()) {
  BulkRank out;
  const auto listener = Bind(&options);
  std::string error;
  std::thread other([&] {
    out.raw = Raw::Connect(options.port, GUFO_TP_CHANNEL_BULK);
    out.raw->Pair(1);
  });
  out.socket = TpBulkSocket::Accept(listener, options, &error);
  other.join();
  if (!out.socket) {
    Broken("bulk pair: " + error);
  }
  return out;
}

std::string Show(const TpBulkHeader& header) {
  std::ostringstream out;
  out << "kind=" << static_cast<std::uint32_t>(header.kind)
      << " state=" << header.state << " component=" << header.component
      << " private=" << header.is_private << " transfer=" << header.transfer
      << " rows=" << header.first << '-' << header.end
      << " bytes=" << header.bytes;
  return out.str();
}

std::span<const std::byte> AsBytes(const Bytes& bytes) {
  return std::as_bytes(std::span(bytes));
}

Bytes Pattern(std::size_t size) {
  Bytes out(size);
  for (std::size_t at = 0; at < size; ++at) {
    out[at] = static_cast<std::uint8_t>((at * 2654435761U) >> 13);
  }
  return out;
}

void Bulk() {
  Section("bulk connection");
  const TpBulkHeader every{.kind = TpBulkKind::kPublished,
                           .state = 1,
                           .component = 2,
                           .is_private = 1,
                           .transfer = 3,
                           .first = 4,
                           .end = 5};
  {
    std::shared_ptr<TpBulkSocket> rank0, rank1;
    std::string error;
    if (!TpBulkSocket::Pair(&rank0, &rank1, &error)) {
      Broken(error);
    }
    for (const std::size_t size : {0, 1, 4096, 3 << 20, 40 << 20}) {
      const auto payload = Pattern(size);
      auto header = every;
      header.bytes = size;
      for (const auto& [from, to] : {std::pair{rank0, rank1}, {rank1, rank0}}) {
        auto sending = std::async(std::launch::async, [&, from = from] {
          std::string why;
          return Outcome(from->Send(header, AsBytes(payload), &why), why);
        });
        TpBulkHeader got;
        Bytes back(size);
        const bool ok =
            to->ReceiveHeader(&got, &error) &&
            to->ReceivePayload(std::as_writable_bytes(std::span(back)), &error);
        Say(sending.get() + ", " + Outcome(ok, error) + ": " + Show(got) +
            (back == payload ? " same" : " DIFFERENT"));
      }
    }
    // Several frames in one go, then read one by one and in parts.
    std::string why;
    for (std::uint64_t key = 1; key <= 3; ++key) {
      const auto payload = Pattern(key * 10);
      (void)rank0->Send({.kind = TpBulkKind::kRelease,
                         .transfer = key,
                         .bytes = payload.size()},
                        AsBytes(payload), &why);
    }
    for (int at = 0; at < 3; ++at) {
      TpBulkHeader got;
      (void)rank1->ReceiveHeader(&got, &error);
      std::string parts;
      for (std::size_t left = got.bytes; left > 0;) {
        Bytes part(std::min<std::size_t>(left, 7));
        (void)rank1->ReceivePayload(std::as_writable_bytes(std::span(part)),
                                    &error);
        parts += Raw::Runs(part) + " ";
        left -= part.size();
      }
      Say(Show(got) + " " + parts);
    }
    Bytes one(1);
    Say("past the frame: " +
        Outcome(rank1->ReceivePayload(std::as_writable_bytes(std::span(one)),
                                      &error),
                error));
    Say("a wrong size: " +
        Outcome(
            rank0->Send({.kind = TpBulkKind::kRelease, .bytes = 1}, {}, &error),
            error));
    const Bytes huge((64U << 20) + 1);
    Say("too large: " +
        Outcome(rank0->Send({.kind = TpBulkKind::kLive, .bytes = huge.size()},
                            AsBytes(huge), &error),
                error));
    (void)rank0->Send({.kind = TpBulkKind::kLive, .bytes = 1}, AsBytes(one),
                      &error);
    TpBulkHeader got;
    (void)rank1->ReceiveHeader(&got, &error);
    Say("a payload left unread: " +
        Outcome(rank1->ReceiveHeader(&got, &error), error));
    Say("  sending then: " +
        Outcome(rank1->Send({.kind = TpBulkKind::kRelease}, {}, &error),
                error));
  }
  {
    auto pair = BulkAgainstRaw();
    std::string error;
    auto header = every;
    header.bytes = 4;
    (void)pair.socket->Send(header, AsBytes({1, 0, 0, 9}), &error);
    Say("wire frame " + pair.raw->Take());
  }
  const auto receive = [](const std::string& name,
                          const std::function<void(BulkRank&)>& act) {
    auto pair = BulkAgainstRaw();
    std::thread peer([&] { act(pair); });
    Say(name);
    for (int at = 0; at < 2; ++at) {
      std::string error;
      TpBulkHeader header;
      const bool ok = pair.socket->ReceiveHeader(&header, &error);
      Say("  " + (ok ? Show(header) : Outcome(false, error)));
    }
    peer.join();
  };
  const auto end = [](Raw& raw) {
    (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
  };
  receive("a peer that closes", [&](BulkRank& pair) { end(*pair.raw); });
  receive("a peer that resets", [](BulkRank& pair) { pair.raw->Reset(); });
  receive("shutdown while receiving", [](BulkRank& pair) {
    std::this_thread::sleep_for(milliseconds(50));
    pair.socket->Shutdown();
  });
  receive("a frame changed in flight", [&](BulkRank& pair) {
    auto frame = pair.raw->Bulk({.kind = 4, .bytes = 8}, Bytes(8, 1));
    frame[80] ^= 1;
    (void)pair.raw->Send(frame);
    end(*pair.raw);
  });
  receive("a frame cut short", [&](BulkRank& pair) {
    const auto frame = pair.raw->Bulk({.kind = 4, .bytes = 8}, Bytes(8, 1));
    (void)pair.raw->Send(std::span(frame).first(frame.size() - 1));
    end(*pair.raw);
  });
  receive("another kind of frame", [&](BulkRank& pair) {
    (void)pair.raw->Send(pair.raw->Config(WireConfig(1)));
    end(*pair.raw);
  });

  auto options = Options();
  const auto stalled = [&](const std::string& name, milliseconds send_timeout,
                           const std::function<void(BulkRank&)>& act) {
    options.send_timeout = send_timeout;
    auto pair = BulkAgainstRaw(options);
    const Bytes payload(60 << 20);
    auto first = std::async(std::launch::async, [&] {
      std::string why;
      return Outcome(pair.socket->Send(
                         {.kind = TpBulkKind::kLive, .bytes = payload.size()},
                         AsBytes(payload), &why),
                     why);
    });
    std::vector<std::future<std::string>> later;
    for (int at = 0; at < 3; ++at) {
      later.push_back(std::async(std::launch::async, [&] {
        std::this_thread::sleep_for(milliseconds(150));
        std::string why;
        return Outcome(
            pair.socket->Send({.kind = TpBulkKind::kRelease}, {}, &why), why);
      }));
    }
    std::this_thread::sleep_for(milliseconds(300));
    act(pair);
    Say(name + ": " + first.get());
    for (auto& waiting : later) {
      Say("  a waiting sender: " + waiting.get());
    }
  };
  stalled("a send that times out", milliseconds(500), [](BulkRank&) {});
  stalled("a send shut down", milliseconds(60000),
          [](BulkRank& pair) { pair.socket->Shutdown(); });
  stalled("a send whose peer resets", milliseconds(60000),
          [](BulkRank& pair) { pair.raw->Reset(); });
  // Rank 0 stands in for the control channel: its port refuses the other one.
  Say("a bulk rank 1 on the control port");
  auto cross = Options();
  cross.pair_timeout = milliseconds(300);
  const auto listener = Bind(&cross);
  std::string error0, error1;
  std::shared_ptr<TpBulkSocket> bulk;
  {
    CapturedLog log;
    std::thread connector(
        [&] { bulk = TpBulkSocket::Connect(cross, &error1); });
    const auto control = TpControlChannel::Accept(listener, cross, &error0);
    connector.join();
  }
  Say("  rank 0 error: " + error0);
  Say("  rank 1 " + Outcome(bulk != nullptr, error1));
}

// ---- Two processes ----

/// One rank of an exchange of every message; prints what it received.
int Peer(std::uint32_t rank, std::uint16_t port, bool idle) {
  auto options = Options();
  options.pair_timeout = std::chrono::seconds(20);
  options.port = port;
  std::string error;
  const auto fail = [&](const char* what) {
    std::cout << what << ": " << Stable(error) << std::endl;
    return 1;
  };
  const auto control = rank == 0 ? TpControlChannel::Listen(options, &error)
                                 : TpControlChannel::Connect(options, &error);
  if (!control) {
    return fail("control");
  }
  ++options.port;
  const auto bulk = rank == 0 ? TpBulkSocket::Listen(options, &error)
                              : TpBulkSocket::Connect(options, &error);
  if (!bulk) {
    return fail("bulk");
  }
  if (!control->Handshake(Config(rank), &error)) {
    return fail("handshake");
  }
  std::cout << "paired rows=" << control->decode_rows() << std::endl;
  if (idle) {
    for (;;) {
      ::pause();
    }
  }
  const auto payload = Pattern(5 << 20);
  bool sent = true;
  std::string send_error;
  std::thread sender([&] {
    for (int at = 0; at < 3 && sent; ++at) {
      sent = bulk->Send({.kind = TpBulkKind::kLive,
                         .transfer = static_cast<std::uint64_t>(at),
                         .bytes = payload.size()},
                        AsBytes(payload), &send_error) &&
             bulk->Send({.kind = TpBulkKind::kRelease, .transfer = 9}, {},
                        &send_error);
    }
  });
  bool ok = true;
  for (int at = 0; at < 6 && ok; ++at) {
    TpBulkHeader header;
    ok = bulk->ReceiveHeader(&header, &error);
    Bytes back(header.bytes);
    ok = ok &&
         bulk->ReceivePayload(std::as_writable_bytes(std::span(back)), &error);
    std::cout << Show(header)
              << (back.empty() || back == payload ? " same" : " DIFFERENT")
              << std::endl;
  }
  sender.join();
  if (!ok || !sent) {
    error += send_error;
    return fail("bulk exchange");
  }
  if (rank == 0) {
    for (const auto& command : Commands()) {
      if (!control->SendCommand(command, &error)) {
        return fail("send command");
      }
    }
    for (std::size_t at = 0; at < Responses().size(); ++at) {
      TpControlResponse response;
      if (!control->ReceiveResponse(&response, &error)) {
        return fail("receive response");
      }
      std::cout << Show(response) << std::endl;
    }
  } else {
    for (std::size_t at = 0; at < Commands().size(); ++at) {
      TpControlCommand command;
      if (!control->ReceiveCommand(&command, &error)) {
        return fail("receive command");
      }
      std::cout << Show(command) << std::endl;
    }
    for (const auto& response : Responses()) {
      if (!control->SendResponse(response, &error)) {
        return fail("send response");
      }
    }
    // Rank 0 closes first, after it has read every response.
    TpControlCommand command;
    (void)control->ReceiveCommand(&command, &error);
    std::cout << "end: " << error << std::endl;
  }
  return 0;
}

/// This program as another process.
class Child {
public:
  explicit Child(std::vector<std::string> arguments) {
    int out[2];
    if (::pipe(out) != 0) {
      Broken("pipe");
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, out[1], 1);
    posix_spawn_file_actions_addclose(&actions, out[0]);
    posix_spawn_file_actions_addclose(&actions, out[1]);
    arguments.insert(arguments.begin(), "tp_pair_scenario_test");
    std::vector<char*> argv;
    for (auto& argument : arguments) {
      argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
    if (::posix_spawn(&pid_, "/proc/self/exe", &actions, nullptr, argv.data(),
                      environ) != 0) {
      Broken("spawn");
    }
    posix_spawn_file_actions_destroy(&actions);
    ::close(out[1]);
    output_ = ::fdopen(out[0], "r");
  }
  ~Child() {
    if (pid_ > 0) {
      ::kill(pid_, SIGKILL);
      (void)Wait();
    }
    ::fclose(output_);
  }
  Child(const Child&) = delete;
  Child& operator=(const Child&) = delete;
  std::string Line() {
    std::string line;
    for (int byte = 0; (byte = std::fgetc(output_)) != EOF && byte != '\n';) {
      line += static_cast<char>(byte);
    }
    return line;
  }
  /// Everything until the output closes.
  std::string Rest() {
    std::string out;
    std::array<char, 4096> buffer{};
    while (const auto got =
               std::fread(buffer.data(), 1, buffer.size(), output_)) {
      out.append(buffer.data(), got);
    }
    return out;
  }
  void Signal(int signal) const { ::kill(pid_, signal); }
  int Wait() {
    int status = 0;
    ::waitpid(pid_, &status, 0);
    pid_ = -1;
    return status;
  }

private:
  pid_t pid_{-1};
  std::FILE* output_{nullptr};
};

/// `count` free ports in a row, below the range the system hands out and
/// spread by process, as the sections run side by side.
std::uint16_t FreePorts(int count) {
  static std::uint32_t next = static_cast<std::uint32_t>(::getpid()) * 37U;
  for (int attempt = 0; attempt < 256; ++attempt) {
    auto options = Options();
    const auto first = static_cast<std::uint16_t>(15000 + next % 17000);
    next += static_cast<std::uint32_t>(count);
    std::vector<net::Socket> bound;
    std::string error;
    for (int at = 0; at < count; ++at) {
      options.port = static_cast<std::uint16_t>(first + at);
      const auto socket = TpBind(options, &error);
      if (socket == net::kInvalidSocket) {
        break;
      }
      bound.push_back(socket);
    }
    for (const auto socket : bound) {
      net::CloseSocket(socket);
    }
    if (static_cast<int>(bound.size()) == count) {
      return first;
    }
  }
  Broken("no free ports");
}

void Processes() {
  Section("two processes");
  {
    const auto port = std::to_string(FreePorts(2));
    Child rank0({"--peer", "0", port});
    Child rank1({"--peer", "1", port});
    for (auto* child : {&rank0, &rank1}) {
      Say(child == &rank0 ? "rank 0" : "rank 1");
      for (std::string line; !(line = child->Line()).empty();) {
        Say("  " + line);
      }
      Say("  exit " + std::to_string(WEXITSTATUS(child->Wait())));
    }
  }
  // Rank 0 here, rank 1 in a process that a signal ends or freezes.
  const auto against = [](const std::string& name, int signal,
                          milliseconds send_timeout) {
    auto options = Options();
    options.pair_timeout = std::chrono::seconds(20);
    options.port = FreePorts(2);
    options.send_timeout = send_timeout;
    Child child({"--idle", "1", std::to_string(options.port)});
    std::string error;
    const auto control = TpControlChannel::Listen(options, &error);
    ++options.port;
    const auto bulk = control ? TpBulkSocket::Listen(options, &error) : nullptr;
    if (!bulk || !control->Handshake(Config(0), &error)) {
      Broken("pair with a process: " + error);
    }
    (void)child.Line();
    auto control_wait = std::async(std::launch::async, [&] {
      TpControlResponse response;
      std::string why;
      return Outcome(control->ReceiveResponse(&response, &why), why);
    });
    auto bulk_wait = std::async(std::launch::async, [&] {
      TpBulkHeader header;
      std::string why;
      return Outcome(bulk->ReceiveHeader(&header, &why), why);
    });
    std::this_thread::sleep_for(milliseconds(50));
    child.Signal(signal);
    Say("rank 1 gets " + name);
    if (signal == SIGSTOP) {
      // Nothing reads on the other side: only the send bound reports it.
      auto large = Commands().front();
      large.prompt_context.assign(60 << 20, 0x11);
      std::string why;
      const bool ok = control->SendCommand(large, &why);
      Say("  control send: " + Outcome(ok, why));
      // Its reader must see the shutdown before the kill resets the stream.
      control_wait.wait();
      child.Signal(SIGKILL);
    }
    Say("  control: " + control_wait.get());
    Say("  bulk: " + bulk_wait.get());
  };
  against("SIGKILL", SIGKILL, std::chrono::minutes(2));
  against("SIGTERM", SIGTERM, std::chrono::minutes(2));
  against("SIGSTOP", SIGSTOP, milliseconds(400));

  // Signals handled in this process interrupt no wait on the pair.
  struct sigaction action{}, previous{};
  action.sa_handler = [](int) {};
  ::sigaction(SIGUSR1, &action, &previous);
  auto pair = ReadyRank(1);
  std::atomic<pthread_t> thread{};
  std::atomic<bool> started{false};
  auto receiving = std::async(std::launch::async, [&] {
    thread = ::pthread_self();
    started = true;
    TpControlCommand command;
    std::string error;
    return Outcome(pair.channel->ReceiveCommand(&command, &error), error);
  });
  while (!started) {
    std::this_thread::yield();
  }
  for (int at = 0; at < 10; ++at) {
    std::this_thread::sleep_for(milliseconds(5));
    ::pthread_kill(thread, SIGUSR1);
  }
  (void)pair.raw->Send(pair.raw->Command(Advance(1)));
  Say("a receive with signals: " + receiving.get());
  ::sigaction(SIGUSR1, &previous, nullptr);
}

// ---- Transport decision and the whole pair ----

void Addresses() {
  Section("addresses");
  for (const std::string text :
       {"host:1",   "host:65535", "host:65536",
        "host:0",   "host:",      ":80",
        "host",     "",           "[::1]:80",
        "[]:80",    "::1:80",     "[::1]",
        "host:8 0", "host:+80",   "host:-1",
        "a:b:80",   "host:00080", "host:99999999999999999999",
        "[host:80", "]:80"}) {
    std::string host = "unset";
    std::uint16_t port = 9;
    const bool ok = SplitTpAddress(text, &host, &port);
    Write("'" + text + "' " + (ok ? "is " : "refused ") + host + " " +
          std::to_string(port));
  }
}

std::string Show(const TpTransportDecision& decision) {
  return std::string(decision.transport == TpTransport::kRdma ? "rdma"
                                                              : "tcp") +
         " devices=" + decision.rdma_device[0] + "," + decision.rdma_device[1] +
         " cable=" + std::to_string(decision.by_cable) + " reason='" +
         decision.reason + "' error='" + decision.error + "'";
}

void Decisions() {
  Section("transport decisions");
  using Choice = std::optional<TpTransport>;
  const std::array<Choice, 3> choices{Choice{}, Choice{TpTransport::kTcp},
                                      Choice{TpTransport::kRdma}};
  const auto name = [](const Choice& choice) {
    return !choice ? "none" : *choice == TpTransport::kTcp ? "tcp" : "rdma";
  };
  const std::vector<std::pair<std::string, TpTransportOffer>> offers{
      {"nothing", {}},
      {"no verbs", {.devices_error = "libibverbs is not installed"}},
      {"one device", {.devices = {{.name = "a", .active = true}}}},
      {"a named device",
       {.rdma_device = "a", .devices = {{.name = "a", .active = true}}}},
      {"a missing device",
       {.rdma_device = "b", .devices = {{.name = "a", .active = true}}}},
      {"a device that is down",
       {.rdma_device = "a", .devices = {{.name = "a", .active = false}}}}};
  for (const auto& [name0, offer0] : offers) {
    for (const auto& [name1, offer1] : offers) {
      Say(name0 + " and " + name1);
      for (const auto& choice0 : choices) {
        for (const auto& choice1 : choices) {
          auto rank0 = offer0, rank1 = offer1;
          rank0.transport = choice0;
          rank1.transport = choice1;
          Say(std::string("  ") + name(choice0) + "/" + name(choice1) + ": " +
              Show(DecideTpTransport(rank0, rank1)));
        }
      }
    }
  }
}

TpServeOptions ServeOptions(std::uint32_t rank, std::uint16_t port) {
  TpServeOptions options;
  options.rank = rank;
  options.token = kToken;
  options.transport = TpTransport::kTcp;
  const auto address = "127.0.0.1:" + std::to_string(port);
  (rank == 0 ? options.bind : options.peer) = address;
  return options;
}

/// The bytes of a transport message inside its bulk frame.
Bytes Message(std::size_t size,
              const std::vector<std::pair<std::size_t, std::string>>& fields) {
  Bytes out(size);
  for (const auto& [offset, text] : fields) {
    std::ranges::copy(text, out.begin() + static_cast<std::ptrdiff_t>(offset));
  }
  return out;
}

void PairRanks() {
  Section("pairing three connections");
  const auto refused = [](const std::string& name, TpServeOptions options) {
    std::string error;
    Say(name + ": " + Outcome(PairTpRanks(options, &error) != nullptr, error));
  };
  auto options = ServeOptions(2, 29500);
  refused("rank 2", options);
  for (const std::uint32_t rank : {0U, 1U}) {
    for (const std::string address : {"", "127.0.0.1", "127.0.0.1:65534"}) {
      options = ServeOptions(rank, 29500);
      (rank == 0 ? options.bind : options.peer) = address;
      refused("rank " + std::to_string(rank) + " at '" + address + "'",
              options);
    }
  }
  for (int taken = 0; taken < 3; ++taken) {
    auto link = Options();
    const auto port = FreePorts(3);
    link.port = static_cast<std::uint16_t>(port + taken);
    const auto held = Bind(&link);
    refused("port " + std::to_string(taken) + " in use", ServeOptions(0, port));
    net::CloseSocket(held);
    // The ports before it were given back.
    link.port = port;
    std::string error;
    const auto again = TpBind(link, &error);
    Say("  the first port again: " +
        Outcome(again != net::kInvalidSocket, error));
    net::CloseSocket(again);
  }
  {
    const auto port = FreePorts(3);
    std::array<std::unique_ptr<TpServePair>, 2> pairs;
    std::array<std::string, 2> errors;
    Say("both ranks");
    {
      CapturedLog log(true);
      std::thread other(
          [&] { pairs[1] = PairTpRanks(ServeOptions(1, port), &errors[1]); });
      pairs[0] = PairTpRanks(ServeOptions(0, port), &errors[0]);
      other.join();
    }
    for (std::size_t rank = 0; rank < 2; ++rank) {
      if (!pairs[rank]) {
        Say("  rank failed: " + errors[rank]);
        return;
      }
      const auto& pair = *pairs[rank];
      Say("  rank " + std::to_string(pair.rank) + " of " +
          std::to_string(pair.world_size) + " transport " +
          (pair.link.transport == TpTransport::kTcp ? "tcp" : "rdma") +
          " pair " + std::to_string(pair.link.pair_timeout.count()) +
          " ms, load " + std::to_string(pair.link.load_timeout.count()) +
          " ms, runner " + std::to_string(pair.runner.rank) + "/" +
          std::to_string(pair.runner.world_size) + ", watch " +
          (pair.runner.bootstrap->watch_handle() >= 0 ? "socket" : "none") +
          ", lock " + (pair.peer_store_lock ? "set" : "unset"));
    }
    auto exchange = [&](std::size_t rank, Bytes local) {
      return std::async(std::launch::async, [&, rank, local = local] {
        Bytes remote;
        std::string error;
        const bool ok =
            pairs[rank]->runner.bootstrap->Exchange(local, &remote, &error);
        return Outcome(ok, error) + " " + Raw::Runs(remote);
      });
    };
    for (const auto& [local0, local1] :
         {std::pair{Bytes{1, 2, 3}, Bytes{4}}, {Bytes{}, Bytes{5, 0, 6}}}) {
      auto one = exchange(1, local1);
      const auto zero = exchange(0, local0).get();
      Say("  bootstrap: rank 0 " + zero + ", rank 1 " + one.get());
    }
    pairs[1].reset();
    Say("  rank 1 left: " + exchange(0, {1}).get());
  }

  // Raw rank 1 against rank 0's transport decision, and the other way round.
  constexpr std::size_t kOffer = 2768, kDecision = 656;
  const auto against0 = [](const std::string& name,
                           std::optional<TpTransport> transport,
                           const std::function<void(Raw&)>& act) {
    const auto port = FreePorts(3);
    auto mine = ServeOptions(0, port);
    mine.transport = transport;
    Say("rank 0, " + name);
    std::string error;
    std::unique_ptr<TpServePair> pair;
    std::string saw;
    {
      CapturedLog log;
      std::thread other([&] {
        std::this_thread::sleep_for(milliseconds(50));
        auto raw = Raw::Connect(port);
        raw->Pair(1);
        act(*raw);
        saw = raw->Take();
      });
      pair = PairTpRanks(mine, &error);
      other.join();
    }
    Say("  rank 1 saw " + saw);
    Say("  " + Outcome(pair != nullptr, error));
  };
  const auto offer = [](Raw& raw, const Bytes& message,
                        std::uint32_t kind = 1) {
    (void)raw.Send(raw.Bulk({.kind = kind, .bytes = message.size()}, message));
  };
  const std::string magic = "GTPO";
  using namespace std::string_literals;
  const auto kTcp = TpTransport::kTcp;
  against0("a peer that leaves", kTcp, [](Raw& raw) { raw.Reset(); });
  against0("a peer that closes", kTcp, [](Raw& raw) {
    (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
  });
  against0("an offer cut short", kTcp,
           [&](Raw& raw) { offer(raw, Message(100, {{0, magic}})); });
  against0("another frame kind", kTcp,
           [&](Raw& raw) { offer(raw, Message(kOffer, {{0, magic}}), 4); });
  against0("another magic", kTcp,
           [&](Raw& raw) { offer(raw, Message(kOffer, {{0, "GTPD"}})); });
  against0("an unknown transport", kTcp, [&](Raw& raw) {
    offer(raw, Message(kOffer, {{0, magic}, {4, "\x03"}}));
  });
  against0("too many devices", kTcp, [&](Raw& raw) {
    offer(raw, Message(kOffer, {{0, magic}, {8, "\x11"}}));
  });
  against0("an offer of rdma", kTcp, [&](Raw& raw) {
    offer(raw, Message(kOffer, {{0, magic}, {4, "\x02"}, {16, "usb4"}}));
  });
  against0("a configuration instead", kTcp,
           [](Raw& raw) { (void)raw.Send(raw.Config(WireConfig(1))); });

  const auto against1 = [](const std::string& name,
                           std::optional<TpTransport> transport,
                           const std::function<void(Raw&)>& act) {
    const auto port = FreePorts(3);
    auto link = Options();
    link.port = port;
    const auto listener = Bind(&link);
    auto mine = ServeOptions(1, port);
    mine.transport = transport;
    mine.rdma_device = "a_named_device";
    Say("rank 1, " + name);
    std::string error, saw;
    std::unique_ptr<TpServePair> pair;
    {
      CapturedLog log;
      std::thread other([&] {
        auto raw = Raw::Accept(listener);
        raw->Pair(0);
        saw = raw->Take();
        act(*raw);
        (void)raw->Rest();
      });
      pair = PairTpRanks(mine, &error);
      other.join();
    }
    net::CloseSocket(listener);
    Say("  rank 0 saw " + saw);
    Say("  " + Outcome(pair != nullptr, error));
  };
  const std::string answer = "GTPD";
  against1("a peer that leaves", kTcp, [](Raw& raw) {
    (void)net::ShutdownSocket(raw.socket(), net::ShutdownHow::kWrite);
  });
  against1("a refusal", kTcp, [&](Raw& raw) {
    offer(raw, Message(kDecision, {{0, answer},
                                   {4, "\x01"},
                                   {8, "\x01"},
                                   {144, "rank 0 says no"}}));
  });
  against1("a refusal of full length", kTcp, [&](Raw& raw) {
    offer(raw, Message(kDecision, {{0, answer},
                                   {4, "\x01"},
                                   {8, "\x01"},
                                   {144, std::string(512, 'z')}}));
  });
  against1("a decision without a transport", kTcp,
           [&](Raw& raw) { offer(raw, Message(kDecision, {{0, answer}})); });
  against1("an unknown transport", kTcp, [&](Raw& raw) {
    offer(raw, Message(kDecision, {{0, answer}, {8, "\x07"}}));
  });
  against1("an unknown failure", kTcp, [&](Raw& raw) {
    offer(raw, Message(kDecision, {{0, answer}, {4, "\x02"}, {8, "\x01"}}));
  });
  against1("the other transport", kTcp, [&](Raw& raw) {
    offer(
        raw,
        Message(kDecision,
                {{0, answer}, {8, "\x02"}, {16, "device0"}, {80, "device1"}}));
  });
  against1("an offer instead", kTcp,
           [&](Raw& raw) { offer(raw, Message(kOffer, {{0, magic}})); });

  // Rank 1 leaves after the control connection: rank 0 stops waiting for the
  // next one only at its deadline, so the raw rank says what it wants first.
  {
    const auto port = FreePorts(3);
    std::string error;
    std::unique_ptr<TpServePair> pair;
    Say("rank 0, a stranger on each later port");
    {
      CapturedLog log;
      std::thread other([&] {
        std::this_thread::sleep_for(milliseconds(50));
        auto control = Raw::Connect(port);
        control->Pair(1);
        offer(*control, Message(kOffer, {{0, magic}}));
        (void)control->Take();
        std::vector<std::unique_ptr<Raw>> bulk;
        for (const int at : {1, 2}) {
          const auto next = static_cast<std::uint16_t>(port + at);
          auto stranger = Raw::Connect(next, GUFO_TP_CHANNEL_CONTROL);
          (void)stranger->Send(stranger->Hello());
          (void)stranger->Rest();
          bulk.push_back(Raw::Connect(next, GUFO_TP_CHANNEL_BULK));
          bulk.back()->Pair(1);
        }
      });
      pair = PairTpRanks(ServeOptions(0, port), &error);
      other.join();
    }
    Say("  " + Outcome(pair != nullptr, error));
  }
}

// ---- Comparison ----

std::vector<std::pair<std::string, std::string>> Sections(std::istream& in) {
  std::vector<std::pair<std::string, std::string>> out;
  for (std::string line; std::getline(in, line);) {
    if (line.starts_with("=== ")) {
      out.emplace_back(line, "");
    } else if (!out.empty()) {
      out.back().second += line + '\n';
    }
  }
  return out;
}

int Compare(std::istream& golden) {
  const auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  const auto actual = Sections(recorded);
  int failures = expected.size() == actual.size() ? 0 : 1;
  for (std::size_t at = 0; at < std::min(expected.size(), actual.size());
       ++at) {
    std::istringstream want_lines(expected[at].second);
    std::istringstream got_lines(actual[at].second);
    for (int number = 1;; ++number) {
      std::string want, got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got) {
        break;
      }
      if (more_want != more_got || want != got ||
          expected[at].first != actual[at].first) {
        std::cerr << actual[at].first << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  if (arguments.size() == 3 &&
      (arguments[0] == "--peer" || arguments[0] == "--idle")) {
    return Peer(static_cast<std::uint32_t>(std::stoul(arguments[1])),
                static_cast<std::uint16_t>(std::stoul(arguments[2])),
                arguments[0] == "--idle");
  }
  constexpr std::array kSections{
      OptionChecks,     Rank0Pairing,    Rank1Pairing,
      ControlHandshake, ControlMessages, ControlLoss,
      PeerWatch,        Broker,          Bulk,
      Processes,        Addresses,       Decisions,
      PairRanks};
  if (arguments.size() == 2 && arguments[0] == "--section") {
    kSections.at(std::stoul(arguments[1]))();
    return 0;
  }
  // The sections mostly wait, so each runs in a process of its own.
  std::vector<std::unique_ptr<Child>> running;
  for (std::size_t at = 0; at < kSections.size(); ++at) {
    running.push_back(std::make_unique<Child>(
        std::vector<std::string>{"--section", std::to_string(at)}));
  }
  bool complete = true;
  for (std::size_t at = 0; at < running.size(); ++at) {
    transcript << running[at]->Rest();
    if (const int status = running[at]->Wait(); status != 0) {
      std::cerr << "section " << at << " ended with status " << status << '\n';
      complete = false;
    }
  }
  if (!complete) {
    return 1;
  }
  if (!arguments.empty() && arguments[0] == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_TP_PAIR_SCENARIOS, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "tp_pair_scenario_test: " << failures
              << " section(s) differ\n";
    return 1;
  }
  std::cout << "tp_pair_scenario_test: ok\n";
  return 0;
}

#pragma once

// Asks a running server, records the replies and logs, and compares them with a
// golden file.

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <istream>
#include <map>
#include <memory>
#include <new>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "src/serving/media/media_service/cpp/media_video.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"
#include "tests/serving/api/http_replies_models.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"

namespace gufo::http_replies {

inline void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

inline std::string Replace(std::string text, const char* pattern,
                           const char* replacement) {
  return std::regex_replace(text, std::regex(pattern), replacement);
}

/// Control and non-ASCII bytes as \xNN; a line feed also breaks the line.
inline std::string Visible(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '\n') {
      out += "\\n\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (byte < 0x20 || byte >= 0x7f) {
      out += "\\x";
      out += kHex[byte >> 4U];
      out += kHex[byte & 15U];
    } else {
      out += c;
    }
  }
  if (!out.empty() && !out.ends_with('\n'))
    out += '\n';
  return out;
}

/// Without the values that depend on the clock or a random generator.
inline std::string Stable(std::string text) {
  text = Replace(std::move(text), "\r\n([Dd])ate: [^\r]*", "\r\n$1ate: <date>");
  text = Replace(
      std::move(text),
      R"re((created|created_at|completed_at|expires_at)(\\?"):[0-9]{9,}(\.[0-9]+)?)re",
      "$1$2:<time>");
  text = Replace(std::move(text), ";dur=[0-9.e-]+", ";dur=<time>");
  text = Replace(std::move(text),
                 "(chatcmpl-|cmpl-|resp_|msg_|call_|rs_|fc_)[a-z0-9]{12,20}\\b",
                 "$1<id>");
  return text;
}

/// Everything the server sends until it closes; a reset is part of the reply.
inline std::string Exchange(int port, std::string_view request,
                            bool half_close = false) {
  const net::Socket fd = ConnectTo("127.0.0.1", port);
  (void)net::SendNoSignal(fd, request.data(), request.size());
  if (half_close)
    net::ShutdownSocket(fd, net::ShutdownHow::kWrite);
  std::string response;
  std::array<char, 4096> buffer{};
  for (;;) {
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count < 0)
      response += "<reset>";
    if (count <= 0)
      break;
    response.append(buffer.data(), static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

struct Served {
  explicit Served(std::unique_ptr<HttpServer> selected)
      : server(std::move(selected)) {
    std::string error;
    if (!server->start(&error))
      throw std::runtime_error(error);
    worker = std::jthread([this] { server->run(false); });
  }
  ~Served() {
    server->stop();
    worker.join();
  }
  Served(const Served&) = delete;
  Served& operator=(const Served&) = delete;

  std::string Raw(std::string_view request, bool half_close = false) const {
    return Exchange(server->port(), request, half_close);
  }

  void Ask(std::string_view name, std::string_view request,
           bool half_close = false) const {
    transcript << "--- " << name << '\n'
               << Visible(Stable(Raw(request, half_close)));
  }
  /// Records only whether the reply to a request that fails while it streams
  /// is cut. Whether its header leaves before that varies from run to run.
  void Cut(std::string_view name, std::string_view target,
           std::string_view body, std::string_view headers = {}) const {
    const std::string reply =
        Raw("POST " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
            std::string(headers) + "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
    transcript << "--- " << name << '\n'
               << (reply.ends_with("\r\n0\r\n\r\n") ? "complete" : "cut")
               << '\n';
  }
  void Get(std::string_view target, std::string_view headers = {}) const {
    Ask("GET " + std::string(target), "GET " + std::string(target) +
                                          " HTTP/1.1\r\nHost: test\r\n" +
                                          std::string(headers) + "\r\n");
  }
  void Post(
      std::string_view name, std::string_view target, std::string_view body,
      std::string_view headers = "Content-Type: application/json\r\n") const {
    Ask(std::string(name) + ": POST " + std::string(target),
        "POST " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
            std::string(headers) + "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
  }

  std::unique_ptr<HttpServer> server;
  std::jthread worker;
};

struct Services {
  std::shared_ptr<server::TextGenerationBackend> text;
  std::shared_ptr<server::VideoJobService> video;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> image;
  std::shared_ptr<server::EmbeddingService> embedding;
  std::shared_ptr<server::DecisionService> decision;
  std::shared_ptr<server::RerankService> rerank;
  std::shared_ptr<server::MediaService> media;
};

inline std::unique_ptr<HttpServer> Make(
    const Services& services, server::HttpServerOptions options = {}) {
  return std::make_unique<HttpServer>(
      "127.0.0.1", 0, services.text, services.video, services.tts, services.asr,
      std::move(options), services.image, services.embedding, services.decision,
      services.rerank, services.media);
}

/// The lines grouped by request. A client may have its reply, and send the
/// next request, before the server logs that the first one completed.
inline std::string ByRequest(const std::string& text) {
  static const std::regex id(R"re(request"?[=:]"?r([0-9]+))re");
  std::vector<std::pair<int, std::string>> lines;
  std::istringstream input(text);
  for (std::string line; std::getline(input, line);) {
    std::smatch match;
    const bool found = std::regex_search(line, match, id);
    lines.emplace_back(found ? std::stoi(match[1]) : 0, line + '\n');
  }
  std::ranges::stable_sort(lines, {}, &std::pair<int, std::string>::first);
  std::string out;
  for (const auto& [unused, line] : lines)
    out += line;
  return out;
}

/// Log lines without times, ports and memory figures.
inline std::string StableLog(std::string text) {
  text = Replace(std::move(text), "(^|\n)[^\n]*?(TRACE|DEBUG|INFO|WARN|ERROR)",
                 "$1$2");
  text =
      Replace(std::move(text),
              "(duration_ms|synthesis_ms|monotonic_us)=[0-9.]+", "$1=<time>");
  text = Replace(std::move(text), "127\\.0\\.0\\.1:[0-9]+", "127.0.0.1:<port>");
  text =
      Replace(std::move(text), "\"(ts|time|timestamp)\":(\"[^\"]*\"|[0-9.]+)",
              "\"$1\":<time>");
  // The memory figures end a line of a completed request.
  text = Replace(std::move(text),
                 " (rss|mem|memory|ram|vram|gtt|host|gpu)[a-z_]*=[^\n]*",
                 " <memory>");
  return Stable(std::move(text));
}

/// What `run` logs at `level`.
inline std::string Capture(LogLevel level, const std::function<void()>& run) {
  const LogLevel previous = Logger::Level();
  Logger::SetLevel(level);
  std::ostringstream output;
  auto* sink = std::clog.rdbuf(output.rdbuf());
  run();
  std::clog.rdbuf(sink);
  Logger::SetLevel(previous);
  return output.str();
}

inline std::map<std::string, std::string> Sections(std::istream& golden) {
  std::map<std::string, std::string> sections;
  std::string* current = nullptr;
  for (std::string line; std::getline(golden, line);) {
    if (line.ends_with('\r'))
      line.pop_back();
    if (line.starts_with("=== "))
      current = &sections[line];
    else if (current != nullptr)
      *current += line + '\n';
  }
  return sections;
}

/// A recorded line as this platform's C++ library words it: the recordings
/// come from libstdc++, and a reply carries the text of std::bad_alloc.
inline std::string PlatformLine(std::string line) {
  constexpr std::string_view kRecorded = "std::bad_alloc";
  const std::string_view own = std::bad_alloc().what();
  for (std::size_t at = 0; (at = line.find(kRecorded, at)) != std::string::npos;
       at += own.size())
    line.replace(at, kRecorded.size(), own);
  return line;
}

inline int Compare(std::istream& golden) {
  auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  int failures = 0;
  for (const auto& [name, actual] : Sections(recorded)) {
    std::istringstream want_lines(expected[name]);
    std::istringstream got_lines(actual);
    expected.erase(name);
    std::string request;
    for (int number = 1;; ++number) {
      std::string want;
      std::string got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got)
        break;
      want = PlatformLine(std::move(want));
      if (want.starts_with("--- "))
        request = want;
      if (more_want != more_got || want != got) {
        std::cerr << name << ' ' << request << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  for (const auto& [name, unused] : expected) {
    std::cerr << name << " was not recorded\n";
    ++failures;
  }
  return failures;
}

}  // namespace gufo::http_replies

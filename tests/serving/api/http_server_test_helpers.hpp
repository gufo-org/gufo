#pragma once

// Helpers shared by the http_server_test sources.

#include <gufo/http_server.h>

#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/env.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/net.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
namespace {

using gufo::server::Logger;
using gufo::server::LogLevel;
using gufo::server::LogLevelFromName;
using gufo::server::LogLevelName;

struct CapturedLogs {
  std::string text;
  std::string request_id;
};

// Drives one pass of traffic at a fixed verbosity. The process-wide filter is
// shared by every test in this binary, so the previous level is restored.
inline CapturedLogs CaptureTraffic(LogLevel level) {
  const LogLevel previous = Logger::Level();
  Logger::SetLevel(level);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  CapturedLogs captured;
  {
    RunningServer server;
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
    const auto response = server.Post(
        "/v1/chat/completions?private-query",
        R"({"model":"test","messages":[{"role":"user","content":"private-prompt"}],"stream":true})");
    ExpectStatus(response, 200);
    auto lower_resp = response;
    for (char& c : lower_resp)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto header = lower_resp.find("x-request-id: ");
    assert(header != std::string::npos);
    const auto begin = header + std::string("x-request-id: ").size();
    captured.request_id =
        response.substr(begin, response.find("\r\n", begin) - begin);

    const auto failed = server.Post("/stream-error", "");
    ExpectStatus(failed, 200);
    assert(failed.find("first chunk") != std::string::npos);
    assert(failed.find("HTTP/1.1", 1) == std::string::npos);

    ExpectStatus(server.Send("GET /not-a-route HTTP/1.1\r\n\r\n"), 404);
  }
  Logger::Info("test", "escaped\n\x1b[31m");
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);
  captured.text = output.str();
  return captured;
}

// One header's value from a raw response, matched case-insensitively over the
// header block only; empty when the header is absent.
inline std::string HeaderField(const std::string& response,
                               std::string_view name) {
  const auto lower = [](std::string_view text) {
    std::string out(text);
    for (char& character : out)
      character = static_cast<char>(
          std::tolower(static_cast<unsigned char>(character)));
    return out;
  };
  const auto header_end = response.find("\r\n\r\n");
  assert(header_end != std::string::npos);
  auto line_start = response.find("\r\n");
  assert(line_start != std::string::npos);
  line_start += 2;  // past the status line
  while (line_start < header_end) {
    const auto next = response.find("\r\n", line_start);
    const auto stop =
        next == std::string::npos || next > header_end ? header_end : next;
    const std::string_view line(response.data() + line_start,
                                stop - line_start);
    const auto colon = line.find(':');
    if (colon != std::string_view::npos &&
        lower(line.substr(0, colon)) == lower(name)) {
      auto value = line.substr(colon + 1);
      while (!value.empty() && value.front() == ' ')
        value.remove_prefix(1);
      return std::string(value);
    }
    line_start = stop + 2;
  }
  return {};
}

// Some CI containers have no IPv6 loopback; listener checks skip there.
inline bool HasIpv6Loopback() {
  const net::Socket fd = net::CreateStreamSocket(AF_INET6);
  if (fd == net::kInvalidSocket)
    return false;
  sockaddr_in6 address{};
  address.sin6_family = AF_INET6;
  address.sin6_addr = in6addr_loopback;
  const bool bound = ::bind(fd, reinterpret_cast<const sockaddr*>(&address),
                            sizeof(address)) == 0;
  net::CloseSocket(fd);
  return bound;
}

inline net::Socket ConnectTo(const std::string& host, int port) {
  sockaddr_storage address{};
  net::SocklenT length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv4);
  } else {
    assert(::inet_pton(AF_INET6, host.c_str(), &ipv6->sin6_addr) == 1);
    ipv6->sin6_family = AF_INET6;
    ipv6->sin6_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv6);
  }
  const net::Socket fd = net::CreateStreamSocket(address.ss_family);
  assert(fd != net::kInvalidSocket);
  // Only stops a hung test; a sanitizer build takes seconds for a 30 MB body.
  assert(net::SetSocketTimeouts(fd, 60'000));
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) != 0) {
    net::CloseSocket(fd);
    return net::kInvalidSocket;
  }
  return fd;
}

// Sends every byte of `bytes` on `fd`, outside assert so the send is not a
// side effect of the check.
inline void SendAll(net::Socket fd, std::string_view bytes) {
  const auto sent = net::SendNoSignal(fd, bytes.data(), bytes.size());
  assert(sent == static_cast<std::intptr_t>(bytes.size()));
}

// Sends each part separately, pausing between them, and reads to EOF.
inline std::string SendParts(const std::string& host, int port,
                             const std::vector<std::string>& parts) {
  const net::Socket fd = ConnectTo(host, port);
  assert(fd != net::kInvalidSocket);
  for (std::size_t index = 0; index < parts.size(); ++index) {
    if (index > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    assert(net::SendNoSignal(fd, parts[index].data(), parts[index].size()) ==
           static_cast<std::intptr_t>(parts[index].size()));
  }
  std::string response;
  char buffer[4096];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    if (count == 0)
      break;
    response.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

}  // namespace

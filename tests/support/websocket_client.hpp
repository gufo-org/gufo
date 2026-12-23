#ifndef GUFO_TESTS_SUPPORT_WEBSOCKET_CLIENT_HPP_
#define GUFO_TESTS_SUPPORT_WEBSOCKET_CLIENT_HPP_

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/net.hpp"

namespace gufo::test {

/// A WebSocket client whose failures stop the test.
class WebSocketClient {
public:
  WebSocketClient(int port, std::string_view path, std::string first = {},
                  std::string_view key = "dGhlIHNhbXBsZSBub25jZQ==",
                  std::string_view authorization = "",
                  std::string_view extra = {}) {
    fd = net::CreateStreamSocket(AF_INET);
    assert(fd != net::kInvalidSocket);
    assert(net::SetSocketTimeouts(fd, 3'000));
    sockaddr_in address{.sin_family = AF_INET, .sin_port = htons(port)};
    assert(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    assert(::connect(fd, reinterpret_cast<sockaddr*>(&address),
                     sizeof(address)) == 0);
    Send("GET " + std::string(path) +
         " HTTP/1.1\r\nHost: localhost\r\nUpgrade: other,\twebsocket\r\n"
         "Connection: keep-alive,\tUpgrade\r\nSec-WebSocket-Version: "
         "13\r\nSec-WebSocket-Key: " +
         std::string(key) + "\r\n" +
         (authorization.empty()
              ? std::string()
              : "Authorization: " + std::string(authorization) + "\r\n") +
         std::string(extra) + "\r\n" + first);
    while (!headers.ends_with("\r\n\r\n")) {
      char c;
      Read(&c, 1);
      headers += c;
    }
  }
  ~WebSocketClient() {
    net::ShutdownSocket(fd, net::ShutdownHow::kReadWrite);
    net::CloseSocket(fd);
  }
  void Send(std::string_view bytes) {
    while (!bytes.empty()) {
      const auto count = net::SendNoSignal(fd, bytes.data(), bytes.size());
      assert(count > 0);
      bytes.remove_prefix(static_cast<std::size_t>(count));
    }
  }
  static std::string Frame(std::string_view payload, unsigned opcode = 1,
                           bool final = true, bool masked = true) {
    std::string frame(1, static_cast<char>((final ? 128 : 0) | opcode));
    const unsigned mask = masked ? 128 : 0;
    if (payload.size() < 126)
      frame += static_cast<char>(mask | payload.size());
    else if (payload.size() <= 65535) {
      frame += static_cast<char>(mask | 126);
      frame += static_cast<char>(payload.size() >> 8);
      frame += static_cast<char>(payload.size() & 255);
    } else {
      frame += static_cast<char>(mask | 127);
      for (int shift = 56; shift >= 0; shift -= 8)
        frame += static_cast<char>((payload.size() >> shift) & 255);
    }
    if (masked)
      frame += "abcd";
    for (std::size_t i = 0; i < payload.size(); ++i)
      frame += static_cast<char>(payload[i] ^ (masked ? "abcd"[i % 4] : 0));
    return frame;
  }
  void Text(std::string_view text) { Send(Frame(text)); }
  std::pair<unsigned, std::string> Receive() {
    std::array<unsigned char, 2> head{};
    Read(reinterpret_cast<char*>(head.data()), 2);
    assert((head[0] & 128) && !(head[1] & 128));
    std::size_t size = head[1] & 127;
    if (size >= 126) {
      const int count = size == 126 ? 2 : 8;
      size = 0;
      for (int i = 0; i < count; ++i) {
        unsigned char byte;
        Read(reinterpret_cast<char*>(&byte), 1);
        size = size * 256 + byte;
      }
    }
    assert(size < (4U << 20));
    std::string payload(size, '\0');
    Read(payload.data(), payload.size());
    if ((head[0] & 15) == 8 && size >= 2)
      close_code_ = static_cast<unsigned char>(payload[0]) * 256 +
                    static_cast<unsigned char>(payload[1]);
    return {head[0] & 15, std::move(payload)};
  }
  std::string Next() {
    auto [opcode, payload] = Receive();
    assert(opcode == 1);
    return json::parse(payload).member_str("type");
  }
  json::Value Event(std::string_view type) {
    auto [opcode, payload] = Receive();
    assert(opcode == 1);
    auto event = json::parse(payload);
    if (event.member_str("type") != type)
      std::fprintf(stderr, "expected %s, got %s\n", std::string(type).c_str(),
                   payload.c_str());
    assert(event.member_str("type") == type);
    return event;
  }
  net::Socket fd;
  std::string headers;

private:
  void Read(char* bytes, std::size_t size) {
    while (size) {
      const auto count = net::Receive(fd, bytes, size);
      if (count <= 0) {
        std::fprintf(stderr, "the connection %s, close code %d\n",
                     count == 0 ? "ended" : "failed", close_code_);
        std::abort();
      }
      bytes += count;
      size -= static_cast<std::size_t>(count);
    }
  }
  // Of the close frame received, for the message above.
  int close_code_{0};
};

}  // namespace gufo::test

#endif  // GUFO_TESTS_SUPPORT_WEBSOCKET_CLIENT_HPP_

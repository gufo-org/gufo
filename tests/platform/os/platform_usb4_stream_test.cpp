// Tests the USB4STREAM OS leaf without USB4 hardware: missing-device error
// reporting, non-blocking loopback I/O, interruptible PollControl, and watch
// socket peer-close detection.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/platform/os/usb4_stream.hpp"

namespace usb4 = gufo::platform::usb4_stream;
namespace net = gufo::net;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  try {
    std::string open_error;
    auto missing =
        usb4::Channel::Open("/dev/gufo-no-such-tbstream", &open_error);
    Require(missing == nullptr, "a missing device path opened");
    Require(!open_error.empty(), "failed Open gave no reason");

    std::unique_ptr<usb4::Channel> a;
    std::unique_ptr<usb4::Channel> b;
    std::string pair_error;
    if (!usb4::Channel::CreateLoopbackPair(&a, &b, &pair_error)) {
      // Non-Linux platforms report unavailability consistently.
      Require(!pair_error.empty(), "failed CreateLoopbackPair gave no reason");
      std::cout << "USB4STREAM unavailable: " << pair_error << '\n';
      return 0;
    }
    Require(a != nullptr && b != nullptr, "loopback channels were null");

    // Non-blocking read on an empty channel returns 0 (would block), not error.
    std::uint8_t byte = 0;
    std::string io_error;
    Require(b->TryRead(&byte, 1, &io_error) == 0,
            "empty channel TryRead did not return 0");
    Require(io_error.empty(), "would-block TryRead set an error: " + io_error);

    // Full-duplex 512 KiB exchange across the non-blocking pair.
    constexpr std::size_t kBytes = 512U << 10;
    std::vector<std::uint8_t> tx_a(kBytes);
    std::vector<std::uint8_t> tx_b(kBytes);
    std::vector<std::uint8_t> rx_a(kBytes, 0);
    std::vector<std::uint8_t> rx_b(kBytes, 0);
    for (std::size_t i = 0; i < kBytes; ++i) {
      tx_a[i] = static_cast<std::uint8_t>((i * 13 + 7) & 0xFF);
      tx_b[i] = static_cast<std::uint8_t>((i * 29 + 3) & 0xFF);
    }
    std::size_t wa = 0;
    std::size_t wb = 0;
    std::size_t ra = 0;
    std::size_t rb = 0;
    while (wa < kBytes || wb < kBytes || ra < kBytes || rb < kBytes) {
      if (wa < kBytes) {
        const std::ptrdiff_t n =
            a->TryWrite(tx_a.data() + wa, kBytes - wa, &io_error);
        Require(n >= 0, "a->TryWrite failed: " + io_error);
        wa += static_cast<std::size_t>(n);
      }
      if (wb < kBytes) {
        const std::ptrdiff_t n =
            b->TryWrite(tx_b.data() + wb, kBytes - wb, &io_error);
        Require(n >= 0, "b->TryWrite failed: " + io_error);
        wb += static_cast<std::size_t>(n);
      }
      if (ra < kBytes) {
        const std::ptrdiff_t n =
            a->TryRead(rx_a.data() + ra, kBytes - ra, &io_error);
        Require(n >= 0, "a->TryRead failed: " + io_error);
        ra += static_cast<std::size_t>(n);
      }
      if (rb < kBytes) {
        const std::ptrdiff_t n =
            b->TryRead(rx_b.data() + rb, kBytes - rb, &io_error);
        Require(n >= 0, "b->TryRead failed: " + io_error);
        rb += static_cast<std::size_t>(n);
      }
    }
    Require(rx_a == tx_b && rx_b == tx_a,
            "full-duplex loopback payload mismatch");

    // PollControl timeout with no events.
    Require(a->PollControl(5, net::kInvalidSocket, &io_error) ==
                usb4::Wait::kTimeout,
            "idle PollControl did not time out");

    // Watch socket peer close wakes PollControl immediately.
    std::string net_error;
    const net::Socket listener = net::ListenTcp("127.0.0.1", 0, 4, &net_error);
    Require(listener != net::kInvalidSocket, "ListenTcp failed: " + net_error);
    const std::uint16_t port = net::LocalPort(listener);
    const net::Socket client =
        net::ConnectTcp("127.0.0.1", port, 5000, &net_error);
    Require(client != net::kInvalidSocket, "ConnectTcp failed: " + net_error);
    Require(net::WaitReadable(listener, 5000) == net::WaitResult::kReady,
            "listener did not become readable");
    const net::Socket server = net::AcceptConnection(listener);
    Require(server != net::kInvalidSocket, "AcceptConnection failed");
    net::CloseSocket(listener);

    std::thread closer([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      net::CloseSocket(server);
    });
    const usb4::Wait watch_result = a->PollControl(2000, client, &io_error);
    closer.join();
    net::CloseSocket(client);
    Require(watch_result == usb4::Wait::kPeerClosed,
            "closing watch peer did not return kPeerClosed");

    // Interrupt wakes PollControl immediately.
    std::thread interrupter([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      b->Interrupt();
    });
    const usb4::Wait wake_result =
        b->PollControl(2000, net::kInvalidSocket, &io_error);
    interrupter.join();
    Require(wake_result == usb4::Wait::kInterrupted && b->interrupted(),
            "Interrupt did not wake PollControl");

    std::cout << "platform_usb4_stream_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

// Rank 0's mirrored runner ends its bulk connection over RDMA, against the fake
// libibverbs of tp_link_close_test: the notices queued last still reach rank 1.

#include <dlfcn.h>

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/net.hpp"
#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"

TEST_CASE("LastNoticesArriveBeforeBulkEnds") {
  using namespace std::chrono_literals;
  void* library = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
  Require(library != nullptr, "libibverbs.so.1 is not loaded");
  auto* carry = reinterpret_cast<void (*)(int, int)>(
      dlsym(library, "gufo_fake_carry_sends"));
  Require(carry != nullptr, "libibverbs.so.1 is not the fake");
  carry(3000, 1);

  auto options = LinkOptions();
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token = "0123456789abcdef0123456789abcdef";
  options.pair_timeout = 10s;
  options.transport = gufo::server::TpTransport::kRdma;
  options.rdma_device = "fake0";
  std::string error0, error1;
  const auto listener = gufo::server::TpBind(options, &error0);
  Require(listener != gufo::net::kInvalidSocket, error0);
  options.port = gufo::net::LocalPort(listener);
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::thread connect([&] { bulk1 = TpBulkSocket::Connect(options, &error1); });
  bulk0 = TpBulkSocket::Accept(listener, options, &error0);
  connect.join();
  Require(bulk0 && bulk1, "pairing: " + error0 + " / " + error1);

  const auto inner = std::make_shared<ToyRunner>(ToyOptions{});
  constexpr std::size_t kAmple = std::size_t{1} << 40;
  gufo::cache::ResourceLedger ledger{{kAmple, kAmple, kAmple, kAmple}};
  const auto hello = gufo::server::tp_detail::EncodeDescriptors(
      inner->CreateComponentCacheResources(ledger, 0)->adapter->Components());
  Require(bulk1->Send({.kind = TpBulkKind::kHello, .bytes = hello.size()},
                      hello, &error1),
          error1);
  auto runner = std::make_shared<gufo::server::TpMirroredRunner>(
      inner, std::make_shared<CaptureSink>(), bulk0, options);
  bulk0.reset();
  std::size_t notices = 0;
  std::thread reader([&] {
    gufo::server::TpBulkHeader header;
    while (bulk1->ReceiveHeader(&header, &error1)) {
      ++notices;
    }
  });
  for (int i = 0; i < 4; ++i) {
    runner->SendCacheBudget();
  }
  runner->EndBulk();
  runner.reset();
  reader.join();
  carry(-1, 1);
  Require(notices == 4,
          "rank 1 got " + std::to_string(notices) + " of 4 notices: " + error1);
}

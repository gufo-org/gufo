// The missed-guard death check of slot_test: a pin after an unguarded reset
// must abort, observed from a forked child.
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cassert>
#include <csignal>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/cache/slot.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"

using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace {
constexpr ResourceLimits kLimits{1 << 20, 1 << 20, 1 << 20, 1 << 20};
// Simulate an adapter that resets its generation while omitting preservation.
class BadAdapter final : public Adapter {
public:
  std::vector<Rows> PlanPrefill(const Slot&, Rows first,
                                Rows end) const override {
    return first == end ? std::vector<Rows>{} : std::vector<Rows>{end};
  }
  FakeAdapter fake;
  MutationGuard* guard{};
  Capabilities GetCapabilities() const override {
    return fake.GetCapabilities();
  }
  std::span<const ComponentDescriptor> Components() const override {
    return fake.Components();
  }
  Identity CompatibilityIdentity() const override {
    return fake.CompatibilityIdentity();
  }
  std::unique_ptr<Slot> CreateSlot(MutationGuard& g) override {
    guard = &g;
    return fake.CreateSlot(g);
  }
  std::vector<ComponentPosition> Positions(const Slot& s) const override {
    return fake.Positions(s);
  }
  void BeginRestore(Slot& s, std::span<const ComponentPosition> p) override {
    fake.BeginRestore(s, p);
  }
  Completion CapturePrivate(const Slot& s, ComponentId c,
                            std::span<std::byte> b, Stream& t) override {
    return fake.CapturePrivate(s, c, b, t);
  }
  Completion CopyRowsOut(const Slot& s, ComponentId c, Rows a, Rows b,
                         std::span<std::byte> v, Stream& t) override {
    return fake.CopyRowsOut(s, c, a, b, v, t);
  }
  Completion CopyRowsIn(Slot& s, ComponentId c, Rows a, Rows b,
                        std::span<const std::byte> v, Stream& t) override {
    return fake.CopyRowsIn(s, c, a, b, v, t);
  }
  Completion LoadPrivate(Slot& s, ComponentId c, std::span<const std::byte> b,
                         Stream& t) override {
    return fake.LoadPrivate(s, c, b, t);
  }
  bool Validate(Slot& s, std::span<const ComponentPosition> p) override {
    return fake.Validate(s, p);
  }
  bool Invalidate(Slot& s) noexcept override { return fake.Invalidate(s); }
};
void MissedGuard() {
#ifndef NDEBUG
  const auto child = fork();
  assert(child >= 0);
  if (!child) {
    ResourceLedger ledger{kLimits};
    BadAdapter adapter;
    FakeStream stream;
    LeasedSlot slot(ledger, adapter, stream, SlotId{1});
    auto lease = slot.Acquire();
    std::array<Token, 4> tokens{1, 2, 3, 4};
    adapter.fake.Append(lease.Execution(), tokens, tokens);
    auto pool = ledger.Reserve(ResourceCategory::kBackingFree, 16).Convert();
    auto buffer = std::make_shared<std::vector<std::byte>>(16);
    auto rows = lease.Borrow(
        kTarget, 0, 4, pool.ReserveBacking(ResourceCategory::kBackingAssigned),
        buffer, *buffer);
    assert(rows->IsValid());
    adapter.guard->AfterReset();
    assert(!rows->IsValid());
    (void)rows->Pin();
    _exit(0);
  }
  int status{};
  assert(waitpid(child, &status, 0) == child);
  assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
#endif
}
}  // namespace
int main() {
  MissedGuard();
  std::cout << "slot missed-guard check passed\n";
}

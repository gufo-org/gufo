// The NPU API without an NPU: the sysfs probe, instruction patching, dispatch
// libraries, a clean refusal when no device can open, and another try when a
// signal interrupts the opening.
#include "src/platform/npu/npu.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/platform/npu/interrupted.hpp"
#include "src/platform/npu/xrt_wait.hpp"

namespace fs = std::filesystem;
namespace npu = gufo::npu;

namespace {

void Expect(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

void Write(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path) << text;
}

template<typename F>
bool Throws(F&& f) {
  try {
    f();
  } catch (const npu::Error&) {
    return true;
  }
  return false;
}

// accel0: another driver's accel node (ignored); accel1: an XDNA NPU.
void ProbeFindsOnlyXdna(const fs::path& root) {
  fs::remove_all(root);
  const fs::path drivers = root / "bus" / "pci" / "drivers";
  fs::create_directories(drivers / "amdxdna");
  fs::create_directories(drivers / "other");
  for (const char* node : {"accel0", "accel1"}) {
    const fs::path pci = root / "devices" / node;
    fs::create_directories(pci);
    fs::create_directories(root / "class" / "accel" / node);
    fs::create_directory_symlink(pci,
                                 root / "class" / "accel" / node / "device");
  }
  fs::create_directory_symlink(drivers / "other",
                               root / "devices" / "accel0" / "driver");
  fs::create_directory_symlink(drivers / "amdxdna",
                               root / "devices" / "accel1" / "driver");
  Write(root / "devices" / "accel1" / "vendor", "0x1022\n");
  Write(root / "devices" / "accel1" / "device", "0x17f0\n");
  Write(root / "devices" / "accel1" / "fw_version", "1.1.2.65\n");

  const auto found = npu::ProbeDevices(root);
  Expect(found.size() == 1,
         "probe found " + std::to_string(found.size()) + " NPUs, expected 1");
  Expect(found[0].node == "accel1", "probe named " + found[0].node);
  Expect(found[0].driver == "amdxdna", "probe driver " + found[0].driver);
  Expect(found[0].pci_id == "1022:17f0", "probe PCI id " + found[0].pci_id);
  Expect(found[0].firmware == "1.1.2.65",
         "probe firmware " + found[0].firmware);
  Expect(npu::ProbeDevices(root / "missing").empty(),
         "probe of a missing sysfs found NPUs");
}

// The sum of a loader's allocations, without XRT, an xclbin or memory.
void CountingDeviceAddsUp() {
  auto device = npu::Device::Counting();
  Expect(device.counting() && device.counted_bytes() == 0, "an empty count");
  Expect(!npu::Device().counting(), "a closed device does not count");
  const auto program = npu::Program::Load(device, "missing.xclbin");
  auto buffer = program.Allocate(5000, 3);
  Expect(buffer && buffer.size() == 5000 && !buffer.data(),
         "a counted buffer has a size and no memory");
  Expect(device.counted_bytes() == 8192, "buffers take whole pages");
  const auto instructions = program.AllocateInstructions(1024);
  Expect(device.counted_bytes() == 12288, "instruction streams count too");
  buffer = {};
  Expect(device.counted_bytes() == 12288, "a freed buffer stays counted");
  Expect(Throws([&] { (void)program.Allocate(0, 3); }), "as on a real device");
  Expect(Throws([&] { (void)program.Start(instructions, {}); }),
         "a counting device runs nothing");
  alignas(4096) static std::byte page[4096];
  Expect(
      program.Import(page, 3).data() == page && device.counted_bytes() == 12288,
      "imported memory is the caller's");
  auto second = program.Allocate(1, 3);
  Expect(Throws([&] { second.ToDevice(); }), "and has nothing to flush");
}

void DispatchAndPatch(const fs::path& library) {
  Expect(Throws([&] { (void)npu::DispatchLibrary::Open(library, 1); }),
         "stale dispatch scalar ABI rejected before calling it");
  const auto dispatch = npu::DispatchLibrary::Open(library, 2);
  const std::array<std::int32_t, 2> at0{0, 5}, at1{1, 5}, at9{9, 5};
  const auto s0 = dispatch.Generate(at0);
  const std::vector<std::uint32_t> base(s0.begin(), s0.end());
  const auto s1 = dispatch.Generate(at1);
  const auto patches = npu::DiffInstructions(
      base, std::vector<std::uint32_t>(s1.begin(), s1.end()));
  Expect(patches.size() == 1 && patches[0].index == 1 &&
             patches[0].delta == 0x200u,
         "token patch");

  // Patching the id-0 stream for token 9 must equal generating it.
  std::vector<std::uint32_t> patched = base;
  for (const auto& p : patches)
    patched[p.index] += 9u * p.delta;
  const auto s9 = dispatch.Generate(at9);
  Expect(std::equal(patched.begin(), patched.end(), s9.begin(), s9.end()),
         "patched stream differs");

  Expect(
      Throws([&] { (void)dispatch.Generate(std::array<std::int32_t, 1>{0}); }),
      "scalar count mismatch was accepted");
  Expect(Throws([&] {
           (void)npu::DispatchLibrary::Open(library, 0, "dispatch_empty")
               .Generate({});
         }),
         "an empty stream was accepted");
  Expect(Throws([&] {
           (void)npu::DispatchLibrary::Open(library, 2, "dispatch_missing");
         }),
         "a missing symbol was accepted");
  Expect(Throws([&] {
           (void)npu::DiffInstructions(base, std::vector<std::uint32_t>(3));
         }),
         "streams of different length were diffed");
}

// Without an NPU, Open reports an npu::Error.
void OpenWithoutNpu() {
  if (!npu::ProbeDevices().empty())
    return;
  Expect(Throws([] { (void)npu::Device::Open(); }),
         "opened an NPU on a machine without one");
}

// How often an opener runs that fails `failures` times with `error`, and
// whether it opens in the end.
template<typename E>
std::pair<int, bool> Opens(int failures, const E& error) {
  int calls = 0;
  try {
    npu::RetryInterrupted([&] {
      if (++calls <= failures)
        throw error;
    });
  } catch (const E& e) {
    Expect(std::string(e.what()) == error.what(), "the error changed");
    return {calls, false};
  }
  return {calls, true};
}

// Only an interrupted open is tried again, and not for ever.
void InterruptedOpenIsTriedAgain() {
  const auto system = [](int code) {
    return std::system_error(code, std::system_category(),
                             "mmap(addr=(nil)) failed (err=-4)");
  };
  const std::runtime_error text(
      "mmap(addr=(nil)) failed (err=-4): Interrupted system call");
  constexpr int kTries = npu::kInterruptedTries;
  using Outcome = std::pair<int, bool>;
  Expect(Opens(0, system(EINTR)) == Outcome(1, true), "an open that works");
  Expect(Opens(1, system(EINTR)) == Outcome(2, true), "one EINTR");
  Expect(Opens(kTries - 1, system(EINTR)) == Outcome(kTries, true),
         "EINTR until the last try");
  Expect(Opens(kTries, system(EINTR)) == Outcome(kTries, false),
         "EINTR without end");
  Expect(Opens(1, text) == Outcome(2, true), "EINTR only as text");
  for (const int code : {EBUSY, EACCES, EAGAIN, ENODEV, ENOMEM})
    Expect(Opens(1, system(code)) == Outcome(1, false),
           "tried again after error " + std::to_string(code));
  // The number decides when there is one, whatever the text says.
  Expect(Opens(1, std::system_error(EBUSY, std::system_category(),
                                    "Interrupted system call")) ==
             Outcome(1, false),
         "tried a busy NPU again for its text");
  Expect(Opens(1, std::runtime_error("no such device")) == Outcome(1, false),
         "tried again after an error without a number");
}

struct FakeClock {
  using duration = std::chrono::milliseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<FakeClock, duration>;
  [[maybe_unused]] static constexpr bool is_steady = true;

  static inline time_point current{duration{0}};

  static time_point now() noexcept { return current; }
  static void Advance(duration delta) noexcept { current += delta; }
  static void Reset() noexcept { current = time_point{duration{0}}; }
};

void BoundedWaitAndQosPolicy() {
  Expect(npu::kAmdxdnaQosNormalPriority == 0x200u,
         "AMDXDNA normal priority QoS must be 0x200");
  Expect(npu::ParseWaitTimeoutMs(nullptr) == npu::kDefaultRunWaitTimeoutMs,
         "null timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("") == npu::kDefaultRunWaitTimeoutMs,
         "empty timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("bad") == npu::kDefaultRunWaitTimeoutMs,
         "invalid timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("-1") == npu::kDefaultRunWaitTimeoutMs,
         "negative timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("+100") == npu::kDefaultRunWaitTimeoutMs,
         "signed timeout uses default");
  Expect(npu::ParseWaitTimeoutMs(" 500") == npu::kDefaultRunWaitTimeoutMs,
         "whitespace-prefixed timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("100ms") == npu::kDefaultRunWaitTimeoutMs,
         "trailing garbage timeout uses default");
  Expect(npu::ParseWaitTimeoutMs("0") == npu::kMinRunWaitTimeoutMs,
         "zero timeout clamps to minimum");
  Expect(npu::ParseWaitTimeoutMs("2500") == 2500u, "valid timeout parsed");
  Expect(npu::ParseWaitTimeoutMs("99999999") == npu::kMaxRunWaitTimeoutMs,
         "huge timeout clamps to maximum");
  Expect(npu::ParseWaitTimeoutMs("99999999999999999999999999999") ==
             npu::kMaxRunWaitTimeoutMs,
         "overflowing all-digit timeout clamps to maximum");
  Expect(npu::ParseWaitTimeoutMs("99999999999999999999999999999x") ==
             npu::kDefaultRunWaitTimeoutMs,
         "overflowing non-digit timeout uses default");

  Expect(npu::IsUnsupportedQosError(
             std::system_error(EINVAL, std::system_category(), "qos")),
         "EINVAL is unsupported QoS");
  Expect(npu::IsUnsupportedQosError(
             std::system_error(EOPNOTSUPP, std::system_category(), "qos")),
         "EOPNOTSUPP is unsupported QoS");
  Expect(npu::IsUnsupportedQosError(
             std::system_error(ENOTSUP, std::system_category(), "qos")),
         "ENOTSUP is unsupported QoS");
  Expect(
      npu::IsUnsupportedQosError(std::runtime_error("Operation not supported")),
      "unsupported text without errno falls back");
  Expect(!npu::IsUnsupportedQosError(std::system_error(
             EBUSY, std::system_category(), "Operation not supported")),
         "EBUSY must not strip QoS even if message mentions unsupported");
  Expect(!npu::IsUnsupportedQosError(
             std::system_error(EINTR, std::system_category(), "interrupted")),
         "EINTR is not unsupported QoS");
  Expect(!npu::IsUnsupportedQosError(std::runtime_error("xclbin invalid")),
         "real xclbin error must not strip QoS");

  constexpr int kCompleted = 4;
  constexpr int kError = 5;
  constexpr int kSubmitted = 7;
  constexpr int kTimeout = 8;
  constexpr int kRunning = 3;
  const auto is_pending = [](int st) {
    return st == kRunning || st == kSubmitted || st == kTimeout;
  };

  // Completes on second bounded slice (after ERT_CMD_STATE_SUBMITTED) -> clean.
  {
    FakeClock::Reset();
    int slices = 0;
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(50), kTimeout,
        [&](std::chrono::milliseconds s) {
          Expect(s >= std::chrono::milliseconds(1),
                 "wait slice must be >= 1ms");
          FakeClock::Advance(s);
          return (++slices >= 2) ? kCompleted : kSubmitted;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(5));
    Expect(st == kCompleted && !stuck && slices == 2,
           "bounded wait should keep polling through SUBMITTED until complete");
  }

  // Terminal error state (ERT_CMD_STATE_ERROR) -> returns error, not stuck.
  {
    FakeClock::Reset();
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(50), kTimeout,
        [&](std::chrono::milliseconds s) {
          FakeClock::Advance(s);
          return kError;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(5));
    Expect(st == kError && !stuck,
           "terminal error state must return error with stuck=false");
  }

  // Non-positive timeout and max_slice never pass 0ms to wait_slice (0ms means
  // infinite wait in xrt::run::wait).
  {
    FakeClock::Reset();
    int slices = 0;
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(0), kTimeout,
        [&](std::chrono::milliseconds s) {
          ++slices;
          Expect(s >= std::chrono::milliseconds(1),
                 "zero timeout/slice must clamp slice to >= 1ms");
          FakeClock::Advance(s);
          return kCompleted;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(0));
    Expect(st == kCompleted && !stuck && slices == 1,
           "zero timeout/slice clamps cleanly to 1ms");

    FakeClock::Reset();
    slices = 0;
    const int st_neg = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(-10), kTimeout,
        [&](std::chrono::milliseconds s) {
          ++slices;
          Expect(s >= std::chrono::milliseconds(1),
                 "negative timeout/slice must clamp slice to >= 1ms");
          FakeClock::Advance(s);
          return kCompleted;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(-5));
    Expect(st_neg == kCompleted && !stuck && slices == 1,
           "negative timeout/slice clamps cleanly to 1ms");
  }

  // EINTR during wait_slice retries instead of failing and leaking Run.
  {
    FakeClock::Reset();
    int calls = 0;
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(50), kTimeout,
        [&](std::chrono::milliseconds s) -> int {
          ++calls;
          FakeClock::Advance(std::chrono::milliseconds(1));
          if (calls == 1)
            throw std::system_error(EINTR, std::system_category(), "wait");
          if (calls == 2)
            throw std::runtime_error("ioctl failed: Interrupted system call");
          (void)s;
          return kCompleted;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(5));
    Expect(st == kCompleted && !stuck && calls == 3,
           "EINTR during wait_slice must retry cleanly without marking stuck");
  }

  // EINTR during final poll_state retries cleanly.
  {
    FakeClock::Reset();
    int polls = 0;
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(5), kTimeout,
        [&](std::chrono::milliseconds s) {
          FakeClock::Advance(s);
          return kTimeout;
        },
        [&]() -> int {
          if (++polls == 1)
            throw std::system_error(EINTR, std::system_category(), "state");
          return kCompleted;
        },
        is_pending, &stuck, std::chrono::milliseconds(5));
    Expect(st == kCompleted && !stuck && polls == 2,
           "EINTR during poll_state must retry cleanly");
  }

  // Spurious immediate pending return invokes backoff rather than hot-spinning.
  {
    FakeClock::Reset();
    int slices = 0;
    int backoffs = 0;
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(10), kTimeout,
        [&](std::chrono::milliseconds) {
          // Returns pending immediately without advancing clock.
          return (++slices >= 4) ? kCompleted : kSubmitted;
        },
        [&]() { return kRunning; }, is_pending, &stuck,
        std::chrono::milliseconds(5),
        [&]() {
          ++backoffs;
          FakeClock::Advance(std::chrono::milliseconds(1));
        });
    Expect(st == kCompleted && !stuck && slices == 4 && backoffs == 3,
           "immediate pending return must invoke backoff");
  }

  // Never completes before deadline -> marks stuck and returns timeout.
  {
    FakeClock::Reset();
    bool stuck = false;
    int slices = 0;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(15), kTimeout,
        [&](std::chrono::milliseconds s) {
          ++slices;
          FakeClock::Advance(s);
          return kTimeout;
        },
        [&]() { return kSubmitted; }, is_pending, &stuck,
        std::chrono::milliseconds(5));
    Expect(st == kTimeout && stuck && slices == 3,
           "stuck run must time out and set stuck=true");
  }

  // Finishes right at final poll_state() -> not stuck.
  {
    FakeClock::Reset();
    bool stuck = true;
    const int st = npu::WaitBoundedRun<FakeClock>(
        std::chrono::milliseconds(5), kTimeout,
        [&](std::chrono::milliseconds s) {
          FakeClock::Advance(s);
          return kTimeout;
        },
        [&]() { return kCompleted; }, is_pending, &stuck,
        std::chrono::milliseconds(5));
    Expect(st == kCompleted && !stuck,
           "run finishing at final poll must not be marked stuck");
  }

  // Exception during wait_slice -> marks stuck=true before rethrowing.
  {
    FakeClock::Reset();
    bool stuck = false;
    bool threw = false;
    try {
      (void)npu::WaitBoundedRun<FakeClock>(
          std::chrono::milliseconds(15), kTimeout,
          [&](std::chrono::milliseconds) -> int {
            throw std::runtime_error("xrt wait failed");
          },
          [&]() { return kRunning; }, is_pending, &stuck,
          std::chrono::milliseconds(5));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Expect(threw && stuck,
           "exception during bounded wait must mark stuck=true");
  }

  // Exception during final poll_state() -> marks stuck=true before rethrowing.
  {
    FakeClock::Reset();
    bool stuck = false;
    bool threw = false;
    try {
      (void)npu::WaitBoundedRun<FakeClock>(
          std::chrono::milliseconds(5), kTimeout,
          [&](std::chrono::milliseconds s) {
            FakeClock::Advance(s);
            return kTimeout;
          },
          [&]() -> int { throw std::runtime_error("xrt state failed"); },
          is_pending, &stuck, std::chrono::milliseconds(5));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Expect(threw && stuck,
           "exception during final poll_state must mark stuck=true");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Expect(argc == 3, "usage: npu_test <dispatch fixture> <scratch sysfs dir>");
    CountingDeviceAddsUp();
    ProbeFindsOnlyXdna(argv[2]);
    DispatchAndPatch(argv[1]);
    OpenWithoutNpu();
    InterruptedOpenIsTriedAgain();
    BoundedWaitAndQosPolicy();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

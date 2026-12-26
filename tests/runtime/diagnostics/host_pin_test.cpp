#include "src/runtime/diagnostics/host_pin.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

using gufo::diagnostics::DescribeHostPinFailure;
using gufo::diagnostics::HostPinHitsLimit;
using gufo::diagnostics::kHostPinTrialBytes;

constexpr std::uint64_t kMiB = 1ULL << 20;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void ExpectText(int error, std::optional<std::uint64_t> limit, bool hits_limit,
                std::string_view cause, std::string_view repair) {
  const gufo::platform::HostPinTrial trial{.bytes = kHostPinTrialBytes,
                                           .pinned = false,
                                           .error = error,
                                           .limit_bytes = limit};
  const auto text = DescribeHostPinFailure(trial);
  const auto expected =
      "cannot pin host memory: " + std::string(cause) +
      ". The kernel may move buffers the GPU uses and pause GPU work"
      " meanwhile, so requests can become slower. " +
      std::string(repair);
  Expect(text == expected, text);
  Expect(HostPinHitsLimit(trial) == hits_limit, "limit or refusal: " + text);
}

#if defined(__linux__)

int failures = 0;

void CountFailure(const gufo::platform::HostPinTrial& trial) noexcept {
  ++failures;
  Expect(trial.error == EPERM && !trial.pinned, "the hook gets the failure");
}

// What a container profile does: io_uring_setup is refused.
void RefuseIoUring() {
  sock_filter code[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_io_uring_setup, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)};
  const sock_fprog program{.len = std::size(code), .filter = code};
  Expect(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
             prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0,
         "the filter is set");
}

int LowestFreeDescriptor() {
  const int fd = open("/dev/null", O_RDONLY);
  Expect(fd >= 0, "a descriptor is free");
  close(fd);
  return fd;
}

void TestTrials() {
  using gufo::platform::TryPinHostPages;
  const int free_descriptor = LowestFreeDescriptor();
  // Lower than any default, and allowed without privileges.
  rlimit limit{};
  Expect(getrlimit(RLIMIT_MEMLOCK, &limit) == 0, "the limit is read");
  limit.rlim_cur = std::min<rlim_t>(limit.rlim_cur, kMiB);
  Expect(setrlimit(RLIMIT_MEMLOCK, &limit) == 0, "the limit is lowered");
  const auto small = TryPinHostPages(4096);
  const auto large = TryPinHostPages(kHostPinTrialBytes);
  Expect(small && large, "both trials ran");
  Expect(LowestFreeDescriptor() == free_descriptor, "a trial keeps no ring");
  Expect(large->limit_bytes == limit.rlim_cur, "the trial reads the limit");
  if (!small->pinned || large->pinned) {
    // io_uring is blocked here, or CAP_IPC_LOCK lifts the limit.
    std::cout << "host_pin_test: the limit cannot be tested here\n";
  } else {
    Expect(HostPinHitsLimit(*large), "a low limit fails the large trial");
  }

  RefuseIoUring();
  const auto refused = TryPinHostPages(4096);
  Expect(refused && !refused->pinned && refused->error == EPERM &&
             !HostPinHitsLimit(*refused),
         "a refused call is not the limit");
  gufo::platform::ReportNextPinFailure(CountFailure);
  (void)TryPinHostPages(4096);
  (void)TryPinHostPages(4096);
  Expect(failures == 1, "a failure is reported once");
}

#else

void TestTrials() {
  Expect(!gufo::platform::TryPinHostPages(kHostPinTrialBytes),
         "there is nothing to try");
}

#endif

}  // namespace

int main() {
  const gufo::platform::HostPinTrial pinned{.bytes = kHostPinTrialBytes,
                                            .pinned = true};
  Expect(DescribeHostPinFailure(pinned).empty() && !HostPinHitsLimit(pinned),
         "a pinned trial has nothing to say");

  const std::string guide =
      "https://github.com/gufo-org/gufo/blob/main/docs/install/";
  const std::string raise = "Raise the limit: " + guide + "host.md";
  const std::string allow =
      "A container's seccomp profile or kernel.io_uring_disabled can block"
      " io_uring_setup and io_uring_register: " +
      guide + "container.md";
  const auto refuses = [](int error, std::string_view limit) {
    return "the system refuses it (" + std::generic_category().message(error) +
           "), and the locked-memory limit (memlock) is " + std::string(limit);
  };
  ExpectText(ENOMEM, 8 * kMiB, true,
             "the locked-memory limit (memlock) is 8 MiB", raise);
  ExpectText(ENOMEM, 64 * 1024, true,
             "the locked-memory limit (memlock) is 64 KiB", raise);
  ExpectText(EPERM, std::nullopt, false, refuses(EPERM, "unlimited"), allow);
  ExpectText(ENOSYS, 8 * kMiB, false, refuses(ENOSYS, "8 MiB"), allow);
  ExpectText(ENOMEM, std::nullopt, false, refuses(ENOMEM, "unlimited"),
             "See " + guide + "host.md");
  TestTrials();
  std::cout << "host_pin_test: all checks passed\n";
}

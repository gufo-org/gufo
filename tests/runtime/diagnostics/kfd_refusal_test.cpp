#include "src/runtime/diagnostics/kfd_refusal.hpp"

#include <cerrno>
#include <string>
#include <system_error>

#include "src/platform/os/kfd_map.hpp"
#include "tests/support/doctest.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using gufo::diagnostics::DescribeKfdMapRefusal;
using gufo::platform::KfdMapRefusal;

TEST_CASE("a refusal names its cause and the guide") {
  CHECK(DescribeKfdMapRefusal(0).empty());
  const std::string text = DescribeKfdMapRefusal(EACCES);
  for (const std::string part :
       {std::string("/dev/kfd"), std::generic_category().message(EACCES),
        std::string("Memory in use"), std::string("SELinux"),
        std::string("docs/troubleshooting.md#the-gpu-isnt-found")}) {
    CAPTURE(part);
    CHECK(text.find(part) != std::string::npos);
  }
}

TEST_CASE("a device that is not there is no refusal") {
  CHECK(KfdMapRefusal("/nonexistent/kfd") == 0);
}

#if defined(__linux__)

TEST_CASE("only a mapping without permission is a refusal") {
  const int fd = memfd_create("kfd", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  REQUIRE(fd >= 0);
  const std::string path = "/proc/self/fd/" + std::to_string(fd);
  CHECK(KfdMapRefusal(path.c_str()) == 0);  // mapped
  // Opens as before, but the kernel refuses a shared writable mapping.
  REQUIRE(fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE) == 0);
  CHECK(KfdMapRefusal(path.c_str()) == EPERM);
  close(fd);
  // Its driver cannot map it (ENODEV), as /dev/kfd's at offset 0.
  CHECK(KfdMapRefusal("/dev/null") == 0);
}

#endif

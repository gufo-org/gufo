// The mapped-prefetch case of gguf_reader_test that truncates a file under a
// live mapping: POSIX lets the mapping outlive the shrink and reports the
// missing pages as read failures, which Windows does not allow.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <system_error>

#include "src/platform/os/mapped_prefetch.hpp"

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

void TestMappedPrefetch() {
  char path[] = "/tmp/gufo-prefetch-XXXXXX";
  const int fd = mkstemp(path);
  Expect(fd >= 0, "create prefetch fixture");
  unlink(path);
  constexpr std::size_t bytes = (17U << 20) + 7;
  Expect(ftruncate(fd, bytes) == 0, "size two-chunk prefetch fixture");
  const char marker = 'Q';
  Expect(pwrite(fd, &marker, 1, bytes - 1) == 1, "write tail marker");
  auto* data = static_cast<const char*>(
      mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
  Expect(data != MAP_FAILED, "map prefetch fixture");
  gufo::core::PrefaultMappedRange(data + 13, bytes - 13);
  Expect(data[13] == 0 && data[bytes - 1] == marker,
         "parallel unaligned prefetch preserves the complete readable range");
  gufo::core::PrefaultMappedRange(nullptr, 0);
  Expect(ftruncate(fd, 4096) == 0, "truncate mapped fixture");
  bool rejected = false;
  try {
    gufo::core::PrefaultMappedRange(data, bytes);
  } catch (const std::system_error&) {
    rejected = true;
  }
  Expect(rejected, "failed parallel reads are joined and propagated");
  munmap(const_cast<char*>(data), bytes);
  close(fd);
}

}  // namespace

int main() {
  TestMappedPrefetch();
  std::cout << "gguf mapped prefetch POSIX test passed\n";
}

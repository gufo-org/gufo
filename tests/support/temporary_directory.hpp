#ifndef GUFO_TESTS_SUPPORT_TEMPORARY_DIRECTORY_HPP_
#define GUFO_TESTS_SUPPORT_TEMPORARY_DIRECTORY_HPP_

// A unique directory under the temporary path, or under `base`, owner-only
// where the OS supports it, removed when the test ends.

#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#include "src/platform/os/fs.hpp"
#include "src/platform/os/os_info.hpp"

namespace {

class TemporaryDirectory {
public:
  explicit TemporaryDirectory(std::string name,
                              const std::filesystem::path& base =
                                  std::filesystem::temp_directory_path()) {
    // A random suffix keeps the name unpredictable in a shared temporary
    // root, as mkdtemp's was.
    std::random_device random;
    for (int attempt = 0; attempt < 64; ++attempt) {
      std::error_code error;
      const auto candidate =
          base / (name + "-" + std::to_string(gufo::platform::ProcessId()) +
                  "-" + std::to_string(random()));
      if (std::filesystem::create_directory(candidate, error)) {
        if (!gufo::platform::RestrictToOwner(candidate)) {
          std::filesystem::remove(candidate, error);
          throw std::runtime_error("failed to restrict " + name + " directory");
        }
        path_ = candidate;
        return;
      }
    }
    throw std::runtime_error("failed to create " + name + " directory");
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

// The base for a store whose test does not need its flushes to reach a disk:
// there they take nearly all of the test's time, longer beside other writers.
// /dev/shm where it is writable and has room (such a test uses up to 2 MiB,
// and several run at once), else the temporary path.
[[maybe_unused]] std::filesystem::path MemoryDirectory() {
  constexpr std::uintmax_t kRoom = 32ULL << 20;
  const std::filesystem::path memory = "/dev/shm";
  std::error_code error;
  const auto space = std::filesystem::space(memory, error);
  if (!error && space.available >= kRoom) {
    try {
      const TemporaryDirectory probe("gufo-memory-probe", memory);
      return memory;
    } catch (const std::runtime_error&) {
      // Not writable.
    }
  }
  return std::filesystem::temp_directory_path();
}

}  // namespace

#endif  // GUFO_TESTS_SUPPORT_TEMPORARY_DIRECTORY_HPP_

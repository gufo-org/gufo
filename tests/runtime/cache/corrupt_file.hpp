#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace gufo::cache::testing {

/// Overwrites one byte of a payload file in place. The store skips the
/// checksum of a file it verified while its inode, size, mtime and ctime are
/// unchanged, and Linux stamps those times from a coarse clock, so a write in
/// the same tick as the file's last change can leave them all equal. Moving
/// mtime forward makes the store check the file again.
///
/// Another process can hold a new file on Windows (a virus scanner), and the
/// open then fails for a moment: the write is retried, and throws if it never
/// succeeds, since a test would otherwise read an intact file.
inline void Corrupt(const std::filesystem::path& path,
                    std::streamoff offset = 0, char byte = '\xff') {
  const auto write = [&] {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(offset);
    file.put(byte);
    file.close();
    return file.good();
  };
  for (int attempt = 1; !write(); ++attempt) {
    if (attempt == 100)
      throw std::runtime_error("cannot corrupt " + path.string());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::filesystem::last_write_time(
      path, std::filesystem::last_write_time(path) + std::chrono::seconds(1));
}

}  // namespace gufo::cache::testing

#include "src/runtime/hip/expert_stream/file_reads.hpp"

#include <system_error>

#include "src/platform/os/fs.hpp"

namespace gufo::expert_stream {

size_t read_at(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
               uint64_t offset) {
  std::error_code ec;
  for (;;) {
    const size_t got =
        platform::ReadAt(file, offset, dst, static_cast<size_t>(bytes), ec);
    if (got || ec != std::errc::interrupted)
      return got;
  }
}

bool read_all(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
              uint64_t offset) {
  while (bytes) {
    const size_t got = read_at(file, dst, bytes, offset);
    if (!got)
      return false;
    dst += got;
    offset += static_cast<uint64_t>(got);
    bytes -= static_cast<uint64_t>(got);
  }
  return true;
}

bool read_direct(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
                 uint64_t offset, uint64_t* skip) {
  if (!platform::FileValid(file))
    return false;
  const uint64_t aligned = offset / kDirectAlign * kDirectAlign;
  *skip = offset - aligned;
  const uint64_t need = *skip + bytes;
  const uint64_t length =
      (need + kDirectAlign - 1) / kDirectAlign * kDirectAlign;
  uint64_t done = 0;
  while (done < need) {
    const size_t got = read_at(file, dst + done, length - done, aligned + done);
    if (!got)
      return false;
    done += static_cast<uint64_t>(got);
    if (done < need && static_cast<uint64_t>(got) % kDirectAlign)
      return false;
  }
  return true;
}

}  // namespace gufo::expert_stream

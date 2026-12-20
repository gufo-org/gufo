#pragma once

/* Positional file reads for the expert store (store.cpp): plain reads retried
 * when interrupted, and direct reads of aligned ranges. */

#include <cstddef>
#include <cstdint>

#include "src/platform/os/mapped_file.hpp"

namespace gufo::expert_stream {

/* Direct reads need buffers, offsets and lengths aligned to this. */
inline constexpr uint64_t kDirectAlign = 4096;

/* One positional read, retried when interrupted; 0 on failure or EOF. */
size_t read_at(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
               uint64_t offset);

/* Reads exactly `bytes` at `offset`; false on failure or EOF. */
bool read_all(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
              uint64_t offset);

/* Direct reads need aligned buffers and ranges. The last read can end at an
 * unaligned EOF, provided it contains the entire requested tensor span. The
 * requested bytes start `*skip` bytes into `dst`. */
bool read_direct(platform::PlatformFile file, uint8_t* dst, uint64_t bytes,
                 uint64_t offset, uint64_t* skip);

}  // namespace gufo::expert_stream

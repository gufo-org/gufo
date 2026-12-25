// Weights a decode pass reads next, loaded into the 32 MiB last-level cache
// while the pass runs small launches that leave the DRAM idle. No value
// depends on it: only where the next launch finds its weights.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::nemochonk::hipk {

/// Byte ranges, read in order.
struct PrefetchRanges {
  static constexpr int kMax = 2;
  const void* data[kMax]{};
  std::size_t bytes[kMax]{};
  int n{0};
};

/// Reads the ranges on `s`. With `done`, first waits until it reaches
/// `target` (modulo 2^32), some milliseconds at most: a schedule, not a
/// dependency.
void Prefetch(hipStream_t s, const PrefetchRanges& ranges,
              const unsigned* done = nullptr, unsigned target = 0);

/// True when `producer` and `consumer` can execute concurrently (distinct
/// hardware queues), so a spin-wait on `consumer` waiting for `producer` will
/// not head-of-line block its producer.
[[nodiscard]] bool StreamsConcurrent(hipStream_t producer,
                                     hipStream_t consumer);

}  // namespace gufo::models::nemochonk::hipk

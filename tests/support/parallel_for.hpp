#pragma once

// Splits host reference and fixture loops over worker threads. Each index
// runs exactly the code the serial loop ran, so a loop whose iterations write
// disjoint outputs gives the same bits whatever the thread count.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gufo::test {

/// Calls body(begin, end) over contiguous chunks covering [0, count), on up
/// to std::thread::hardware_concurrency() threads. The first exception thrown
/// by a body is rethrown on the calling thread once every worker has joined.
template<typename Body>
void ParallelRanges(std::size_t count, const Body& body) {
  const std::size_t hardware =
      std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t workers = std::min(hardware, count);
  if (workers <= 1) {
    if (count != 0)
      body(std::size_t{0}, count);
    return;
  }
  std::exception_ptr failure;
  std::mutex failure_mutex;
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (std::size_t w = 0; w < workers; ++w) {
    threads.emplace_back([&, w] {
      try {
        body(count * w / workers, count * (w + 1) / workers);
      } catch (...) {
        const std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure)
          failure = std::current_exception();
      }
    });
  }
  for (std::thread& thread : threads)
    thread.join();
  if (failure)
    std::rethrow_exception(failure);
}

/// Calls body(i) for every i in [0, count), split as ParallelRanges splits.
template<typename Body>
void ParallelFor(std::size_t count, const Body& body) {
  ParallelRanges(count, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i)
      body(i);
  });
}

/// One step of the xorshift32 generator (13, 17, 5) the kernel tests draw
/// their fixtures from.
constexpr std::uint32_t XorShift32(std::uint32_t state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

/// The xorshift32 state after `steps` steps from `state`, in O(log steps):
/// the step is linear over GF(2), so it jumps by powers of its 32x32 matrix.
/// A fixture split over threads starts each chunk from the state its serial
/// fill would have reached, and so draws the same values.
inline std::uint32_t XorShift32Jump(std::uint32_t state, std::uint64_t steps) {
  // Column j of the matrix is the image of bit j.
  std::array<std::uint32_t, 32> matrix{};
  for (int j = 0; j < 32; ++j)
    matrix[j] = XorShift32(std::uint32_t{1} << j);
  const auto apply = [](const std::array<std::uint32_t, 32>& m,
                        std::uint32_t x) {
    std::uint32_t y = 0;
    for (int j = 0; j < 32; ++j)
      if ((x >> j) & 1U)
        y ^= m[j];
    return y;
  };
  for (; steps != 0; steps >>= 1) {
    if (steps & 1U)
      state = apply(matrix, state);
    std::array<std::uint32_t, 32> squared{};
    for (int j = 0; j < 32; ++j)
      squared[j] = apply(matrix, matrix[j]);
    matrix = squared;
  }
  return state;
}

/// The parallel form of `for (b = 0; b < blocks; ++b) block(b, &state);`
/// over a fixture whose every block draws exactly `draws` xorshift32 values
/// from `state`. Each chunk starts from the state the serial loop reaches at
/// its first block, so the fixture keeps its serial bytes; a chunk that ends
/// anywhere else (a wrong `draws`) throws. Returns the state after the last
/// block, as the serial loop leaves it.
template<typename Block>
std::uint32_t ParallelXorShift32Blocks(std::size_t blocks, std::uint32_t state,
                                       std::uint64_t draws,
                                       const Block& block) {
  ParallelRanges(blocks, [&](std::size_t begin, std::size_t end) {
    const std::uint32_t first = XorShift32Jump(state, begin * draws);
    std::uint32_t local = first;
    for (std::size_t b = begin; b < end; ++b)
      block(b, &local);
    if (local != XorShift32Jump(first, (end - begin) * draws))
      throw std::logic_error("fixture block draws a different count");
  });
  return XorShift32Jump(state, blocks * draws);
}

}  // namespace gufo::test

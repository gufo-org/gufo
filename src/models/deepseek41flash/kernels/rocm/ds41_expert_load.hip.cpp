/* What the experts' rows pass through while they load
 * (runtime/expert_load.cpp): the packing of MXFP4 rows and the checksum of rows
 * that cross a pair's link. */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "ds41_mxfp4_rows.hpp"
#include "ds41_v41.h"

namespace {

/* Packs MXFP4 rows of `blocks` times 256 values from w to `out` and counts
 * those that the type does not hold. The 32 threads of a row take its blocks in
 * turn, so that they read neighbouring bytes. */
constexpr uint32_t kRowThreads = 32, kGroupRows = 8;
constexpr uint32_t kMostBlocks = DS41_V41_MXFP4_ROWS_K / 32;
__global__ void __launch_bounds__(kRowThreads* kGroupRows)
    pack_mxfp4_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ out,
                      uint32_t blocks, uint32_t rows, uint32_t* misfits) {
  namespace packed = ds41_mxfp4_rows;
  __shared__ uint8_t exponents[kGroupRows][kMostBlocks];
  const uint32_t own = threadIdx.x / kRowThreads,
                 lane = threadIdx.x % kRowThreads;
  const uint32_t row = blockIdx.x * kGroupRows + own;
  uint8_t* const to = out + (uint64_t)row * packed::RowBytes(blocks);
  if (row < rows) {
    const uint8_t* const from = w + (uint64_t)row * blocks * 136;
    for (uint32_t block = lane; block < 8 * blocks; block += kRowThreads) {
      exponents[own][block] = from[17 * block];
      uint32_t codes[4];
      __builtin_memcpy(codes, from + 17 * block + 1, sizeof(codes));
      reinterpret_cast<uint4*>(to)[block] =
          make_uint4(codes[0], codes[1], codes[2], codes[3]);
    }
  }
  __syncthreads();
  if (row >= rows || lane >= 8)
    return;
  uint32_t lowest = 255, highest = 0;
  for (uint32_t block = 0; block < 8 * blocks; ++block) {
    const uint32_t e = exponents[own][block];
    lowest = min(lowest, e);
    highest = max(highest, e);
  }
  if (!ds41_v41_mxfp4_row_fits(lowest, highest)) {
    if (lane == 0)
      atomicAdd(misfits, 1u);
    return;
  }
  const uint32_t words = packed::TaskWords(blocks);
  uint64_t fields = (uint64_t)(lowest - packed::kLowest) << (32 * words - 4);
  for (uint32_t b = 0; b < blocks; ++b)
    fields |= (uint64_t)(exponents[own][8 * b + lane] - lowest) << (3 * b);
  auto* const last =
      reinterpret_cast<uint32_t*>(to + packed::CodeBytes(blocks)) +
      lane * words;
  last[0] = (uint32_t)fields;
  if (words == 2)
    last[1] = (uint32_t)(fields >> 32);
}

/* Adds up word i times 2 i + 1. */
constexpr uint32_t kSumThreads = 256, kSumSteps = 256;
__global__ void __launch_bounds__(kSumThreads)
    checksum_kernel(const uint4* __restrict__ data, uint32_t count,
                    unsigned long long* sum) {
  const uint32_t first = blockIdx.x * kSumThreads * kSumSteps + threadIdx.x;
  unsigned long long own = 0;
  for (uint32_t step = 0; step < kSumSteps; ++step) {
    const uint32_t i = first + step * kSumThreads;
    if (i >= count)
      break;
    const uint4 x = data[i];
    own += (unsigned long long)x.x * (8 * i + 1);
    own += (unsigned long long)x.y * (8 * i + 3);
    own += (unsigned long long)x.z * (8 * i + 5);
    own += (unsigned long long)x.w * (8 * i + 7);
  }
  atomicAdd(sum, own);
}

}  // namespace

extern "C" int ds41_v41_pack_mxfp4(const void* w, void* out, uint64_t rows,
                                   uint32_t k, uint32_t* misfits,
                                   hipStream_t stream) {
  if (!w || !out || !misfits || rows == 0 || k == 0 || k % 256 != 0 ||
      k > DS41_V41_MXFP4_ROWS_K)
    return 1;
  constexpr uint64_t kStep = 1u << 20;
  for (uint64_t row = 0; row < rows; row += kStep) {
    const auto n = static_cast<uint32_t>(std::min(kStep, rows - row));
    pack_mxfp4_kernel<<<(n + kGroupRows - 1) / kGroupRows,
                        kRowThreads * kGroupRows, 0, stream>>>(
        static_cast<const uint8_t*>(w) + row * (k / 32 * 17),
        static_cast<uint8_t*>(out) + row * DS41_V41_MXFP4_ROW_BYTES(k), k / 256,
        n, misfits);
  }
  return hipGetLastError() != hipSuccess;
}

extern "C" int ds41_v41_checksum(const void* data, uint64_t bytes,
                                 uint64_t* device_sum, uint64_t* sum,
                                 hipStream_t stream) {
  constexpr uint32_t kGroup = kSumThreads * kSumSteps;
  const uint64_t count = bytes / sizeof(uint4);
  if (!data || !device_sum || !sum || count == 0 ||
      bytes % sizeof(uint4) != 0 || count > (1u << 28) ||
      hipMemsetAsync(device_sum, 0, sizeof(*device_sum), stream) != hipSuccess)
    return 1;
  checksum_kernel<<<static_cast<uint32_t>((count + kGroup - 1) / kGroup),
                    kSumThreads, 0, stream>>>(
      static_cast<const uint4*>(data), static_cast<uint32_t>(count),
      reinterpret_cast<unsigned long long*>(device_sum));
  return hipGetLastError() != hipSuccess ||
         hipMemcpyAsync(sum, device_sum, sizeof(*sum), hipMemcpyDeviceToHost,
                        stream) != hipSuccess ||
         hipStreamSynchronize(stream) != hipSuccess;
}

// GatherColumns joins two ranks' column blocks, of equal or unequal width
// and of 2- or 4-byte elements, into the full row-major matrix bit for bit,
// and both ranks' results agree.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/runtime/distributed/tp_exchange_kernels.hpp"

namespace {

#define CHECK_HIP(call)                                                   \
  do {                                                                    \
    const hipError_t status = (call);                                     \
    if (status != hipSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); \
      return 1;                                                           \
    }                                                                     \
  } while (false)

// Byte b of element (row, column), as distinct patterns: a float NaN
// payload or signed zero would show any conversion.
std::uint8_t Byte(std::size_t row, std::size_t column, std::size_t b) {
  return static_cast<std::uint8_t>(row * 131 + column * 7 + b * 59 + 1);
}

int RunCase(std::size_t rows, std::size_t cols0, std::size_t cols1,
            std::size_t element, std::size_t out_stride) {
  const std::size_t full = cols0 + cols1;
  const std::size_t stride = out_stride != 0 ? out_stride : full;
  const std::size_t widths[2] = {cols0, cols1};
  std::vector<std::uint8_t> expected(rows * stride * element, 0xA5);
  std::vector<std::uint8_t> blocks[2];
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    const std::size_t first = rank == 0 ? 0 : cols0;
    blocks[rank].resize(rows * widths[rank] * element);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < widths[rank]; ++column) {
        for (std::size_t b = 0; b < element; ++b) {
          const std::uint8_t value = Byte(row, first + column, b);
          blocks[rank][(row * widths[rank] + column) * element + b] = value;
          expected[(row * stride + first + column) * element + b] = value;
        }
      }
    }
  }
  void* device_blocks[2] = {nullptr, nullptr};
  void* out = nullptr;
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    CHECK_HIP(hipMalloc(&device_blocks[rank], blocks[rank].size() + 1));
    CHECK_HIP(hipMemcpy(device_blocks[rank], blocks[rank].data(),
                        blocks[rank].size(), hipMemcpyHostToDevice));
  }
  CHECK_HIP(hipMalloc(&out, expected.size()));
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    CHECK_HIP(hipMemset(out, 0xA5, expected.size()));
    gufo::distributed::GatherColumns(device_blocks[rank],
                                     device_blocks[1 - rank], out, rows, cols0,
                                     cols1, element, rank, nullptr, out_stride);
    CHECK_HIP(hipGetLastError());
    std::vector<std::uint8_t> got(expected.size());
    CHECK_HIP(hipMemcpy(got.data(), out, got.size(), hipMemcpyDeviceToHost));
    if (got != expected) {
      std::fprintf(stderr,
                   "rank %u: %zu x (%zu + %zu) x %zu B gather differs\n", rank,
                   rows, cols0, cols1, element);
      return 1;
    }
    // This rank's columns lie in `out` already: staging packs them as the
    // block above, and the join adds the peer's and touches nothing else.
    const std::size_t line = stride * element;
    const std::size_t at = (rank == 0 ? 0 : cols0) * element;
    const std::size_t width = widths[rank] * element;
    std::vector<std::uint8_t> placed(expected.size(), 0xA5);
    for (std::size_t row = 0; row < rows; ++row) {
      std::memcpy(placed.data() + row * line + at,
                  blocks[rank].data() + row * width, width);
    }
    CHECK_HIP(
        hipMemcpy(out, placed.data(), placed.size(), hipMemcpyHostToDevice));
    struct Flags {
      std::uint64_t arrived, ready;
      std::uint32_t arrivals;
    };
    const std::size_t guard = 64;
    void* send = nullptr;
    void* flags = nullptr;
    CHECK_HIP(hipMalloc(&send, rows * width + guard));
    CHECK_HIP(hipMemset(send, 0x5A, rows * width + guard));
    CHECK_HIP(hipMalloc(&flags, sizeof(Flags)));
    CHECK_HIP(hipMemset(flags, 0, sizeof(Flags)));
    auto* const f = static_cast<Flags*>(flags);
    gufo::distributed::StageColumns(static_cast<std::uint8_t*>(out) + at,
                                    static_cast<float*>(send), rows,
                                    widths[rank], stride, element, &f->arrivals,
                                    &f->ready, &f->arrived, 7, nullptr);
    gufo::distributed::GatherColumns(nullptr, device_blocks[1 - rank], out,
                                     rows, cols0, cols1, element, rank, nullptr,
                                     out_stride);
    CHECK_HIP(hipGetLastError());
    std::vector<std::uint8_t> sent(rows * width + guard);
    Flags state{};
    CHECK_HIP(hipMemcpy(sent.data(), send, sent.size(), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&state, flags, sizeof(Flags), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got.data(), out, got.size(), hipMemcpyDeviceToHost));
    std::vector<std::uint8_t> packed = blocks[rank];
    packed.resize(sent.size(), 0x5A);
    if (sent != packed || state.ready != 7 || state.arrivals != 0 ||
        got != expected) {
      std::fprintf(stderr,
                   "rank %u: %zu x (%zu + %zu) x %zu B in place differs\n",
                   rank, rows, cols0, cols1, element);
      return 1;
    }
    CHECK_HIP(hipFree(send));
    CHECK_HIP(hipFree(flags));
  }
  for (void* buffer : device_blocks) {
    CHECK_HIP(hipFree(buffer));
  }
  CHECK_HIP(hipFree(out));
  return 0;
}

}  // namespace

int main() {
  // {rows, cols0, cols1, element bytes}: one decode row, the SwiGLU rows,
  // the shared expert's and the vocabulary's 256-aligned uneven splits, FP16
  // prefill rows, odd widths, and a block large enough for the grid-stride
  // loop. Rows follow each other or leave a gap, of whole vectors (8 elements)
  // or not (5).
  const std::size_t cases[][4] = {{1, 2560, 2560, 4},  {7, 1152, 1152, 4},
                                  {1, 1280, 1024, 4},  {2, 64768, 64512, 4},
                                  {64, 4096, 4096, 2}, {3, 1, 2, 2},
                                  {5, 333, 7, 4},      {1024, 1152, 1152, 4}};
  for (const auto& c : cases) {
    if (RunCase(c[0], c[1], c[2], c[3], 0) != 0 ||
        RunCase(c[0], c[1], c[2], c[3], c[1] + c[2] + 5) != 0 ||
        RunCase(c[0], c[1], c[2], c[3], c[1] + c[2] + 8) != 0) {
      return 1;
    }
  }
  std::printf("tp_gather_test: ok\n");
  return 0;
}

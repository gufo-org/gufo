#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_C11_WEIGHTS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_C11_WEIGHTS_HPP_

// The entropy-coded copy of a BF16 projection that narrow decode passes read
// (DeviceTensor::c11): about 10.9 bits per weight, lossless against the F16
// rows HalfProjection narrows. The idea follows DFloat11
// (https://arxiv.org/abs/2504.11651): sign and mantissa are incompressible,
// the exponents hold 2.7 bits.
//
// A unit is two consecutive 2,048-weight chunks: two rows of a 2,048-wide
// projection or one row of a 4,096-wide one. It holds 2,048 code bytes per
// chunk (seven mantissa bits above the sign bit), then each chunk's exponent
// stream: 32 bit streams, one per lane of the wave that decodes the unit,
// back to back. A lane's stream codes the exponent pairs of its weights in
// the order the lane multiplies them (weights 128 s + 4 lane + 0..3 for step
// s), with one length-limited Huffman code per tensor over the 1,024 pairs of
// 5-bit exponent fields. Rare pairs take an escape code and ten raw bits.
// A field is the F16 exponent of the weight times 2^(10 + shift), so a row's
// values are its F16 products times one power of two; 0 is a zero weight.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::models::qwen4exp::rocm {

inline constexpr std::uint32_t kC11ChunkK = 2048;
/// Longest exponent code, and the index bits of its decode table.
inline constexpr unsigned kC11TableBits = 10;
/// Code words (32 bits) of a unit ahead of its two streams.
inline constexpr std::uint32_t kC11CodeWords = 2 * kC11ChunkK / 4;
/// Per unit: each chunk's stream position in words (26 bits) and shift + 16
/// (6 bits), then per lane both streams' lengths in bits less `min_length`.
inline constexpr std::size_t kC11HeaderBytes = 72;
/// Stream words a lane loads per chunk: its first bit is anywhere in the
/// first word, and two unused bits precede it (the table index is taken from
/// bits 2-11 of the window, a byte offset into the table).
inline constexpr unsigned kC11StreamWords = 10;
/// Words readable past the last unit.
inline constexpr std::size_t kC11TailWords = 64;
/// Upper bound of `data` in bits per weight; a tensor above it keeps only its
/// 12.25-bit copy. UD-Q8_K_XL's projections take 10.8 to 10.9.
inline constexpr double kC11MaxBits = 11.1;

/// Projections with fewer rows keep only their 12.25-bit copy.
inline constexpr std::size_t kC11MinRows = 2048;

/// Token rows a launch takes of a projection `cols` wide, 0 for other widths.
/// A block's LDS holds their inputs, and with more than four 4,096-wide rows
/// the 12.25-bit copy is as fast.
constexpr std::uint32_t C11MaxRows(std::size_t cols) {
  return cols == kC11ChunkK ? 8 : cols == 2 * kC11ChunkK ? 4 : 0;
}

/// The copy in device memory.
struct C11Weights {
  const std::uint32_t* data{nullptr};
  const std::uint8_t* headers{nullptr};
  const std::uint32_t* table{nullptr};
  std::uint32_t min_length{0};
};

/// The copy on the host. Encoding the next tensor into the same object reuses
/// its buffers: fresh pages would take longer than the encoding.
struct C11Host {
  /// Per index: code length (bits 0-4), the pair's fields (bits 16-20 and
  /// 24-28), bit 31 for the escape code.
  std::vector<std::uint32_t> table;
  std::vector<std::uint8_t> headers;  ///< the first header_bytes
  std::vector<std::uint32_t> data;    ///< the first data_words
  std::size_t header_bytes{0};
  std::size_t data_words{0};
  std::uint32_t min_length{0};

  /// One worker's share of the units, before their positions are known.
  struct Part {
    std::vector<std::uint32_t> data;
    std::vector<std::uint16_t> lengths;  ///< [chunk][lane], in bits
    std::vector<std::uint32_t> streams;  ///< word position per chunk
    unsigned longest{0};
    unsigned shortest{0};
    unsigned window{0};
  };
  std::vector<Part> parts;
};

/// Encodes BF16 rows of `cols` (2,048 or 4,096) weights, given by address.
/// Returns false when the rows do not fit the format: an odd number of
/// chunks, a magnitude of 64 or more, a stream longer than its window or
/// more than kC11MaxBits.
bool EncodeC11(const std::vector<const std::uint16_t*>& rows, std::size_t cols,
               C11Host* out);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_C11_WEIGHTS_HPP_

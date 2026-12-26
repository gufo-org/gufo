#pragma once

// The weight formats of Qwen3Decoder: units of eight output rows of 256
// columns in 8 or 3 bits, with a bf16 scale per 32 columns of a row.

#include <cstddef>
#include <cstdint>

namespace gufo::npu {

struct Qwen3WeightFormat {
  int bits;  // 8, or 3 for drafts and the head
  static constexpr int kColumns = 256;

  /// Bytes of a unit: codes, then scales.
  [[nodiscard]] constexpr std::size_t Unit() const {
    return 256 * std::size_t(bits) + 128;
  }
  /// Packs columns [column, column + 256) of eight bf16 rows (null: zeros).
  void Pack(const std::uint16_t* const rows[8], int column,
            std::uint8_t* out) const;
};

// Weights are two streams per core, the layers and the head: the first norm's,
// then per layer the q/k/v rows, the output projection and a norm, gate and up,
// down and the next layer's norm, or the final one; the final norm's, then the
// head's rows. A core's share of a norm has kNorm bytes, all else is units: of
// a product all with its first 256 columns, then of the next. Gate and up rows
// take turns by eight; the head is products of kHeadGroups units a column. A
// column's transfers interleave its cores' streams by kRecord bytes. Core n = 4
// c + j is slot j of column c.
struct Qwen3WeightStreams {
  static constexpr int kColumns = 8, kSlots = 4, kCores = kColumns * kSlots;
  static constexpr std::size_t kRecord = 2048, kNorm = 128;
  static constexpr int kQkv = 128, kOut = 64, kGateUp = 384, kDown = 192,
                       kLayer = kQkv + kOut + kGateUp + kDown;  // units
  static constexpr int kHeadGroups = 48;

  // Where a stream is after `units` units and `norms` norms.
  [[nodiscard]] static constexpr std::size_t At(const Qwen3WeightFormat& f,
                                                int units, int norms) {
    return std::size_t(units) * f.Unit() + std::size_t(norms) * kNorm;
  }
  // Byte `at` of the stream of a column's slot, in the column's transfers.
  [[nodiscard]] static constexpr std::size_t InColumn(int slot,
                                                      std::size_t at) {
    return (at / kRecord * kSlots + std::size_t(slot)) * kRecord + at % kRecord;
  }
};

}  // namespace gufo::npu

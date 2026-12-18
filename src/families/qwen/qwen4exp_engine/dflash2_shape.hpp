#pragma once

namespace gufo::models::qwen4exp::d2 {

inline constexpr int kHead = 128, kBlock = 8, kTopK = 16, kRank = 256,
                     kFeatures = 5,  // target layers
    kShortlist = 64;                 // head rows rescored exactly per draft row

/// A drafter's widths. The kernels are compiled for each of kShapes, and a
/// launch takes its drafter's Shape.
struct Shape {
  int embd;      ///< Hidden size: the target's.
  int heads;     ///< Query heads of kHead.
  int kv_heads;  ///< KV heads of kHead.
  int ff;        ///< FFN width.
  [[nodiscard]] constexpr int q() const { return heads * kHead; }
  [[nodiscard]] constexpr int kv() const { return kv_heads * kHead; }
  /// Dynamic-convolution groups (16 channels each).
  [[nodiscard]] constexpr int groups() const { return embd / 16; }
  /// Per-row dynamic-convolution coefficients: [side][tap][group].
  [[nodiscard]] constexpr int conv_coef() const { return 2 * 2 * groups(); }
  /// The fc input: kFeatures target features.
  [[nodiscard]] constexpr int feat() const { return kFeatures * embd; }
  constexpr bool operator==(const Shape&) const = default;
};
/// incoai's Qwen3.8 Flash-Next drafter.
inline constexpr Shape kFlashNextShape{2560, 32, 8, 7680};
/// RadixArk's Qwen4-35B-A3B drafter.
inline constexpr Shape kQwen4Shape{2048, 16, 2, 6144};
inline constexpr Shape kShapes[] = {kFlashNextShape, kQwen4Shape};
/// Whether the kernels are compiled for `s`.
[[nodiscard]] constexpr bool KnownShape(const Shape& s) {
  for (const Shape& k : kShapes)
    if (k == s)
      return true;
  return false;
}
// Rows of 256-thread blocks and 32-value int8 blocks, 512-channel feature
// blocks, and the attention's tiles of 4 query heads that share a KV head.
static_assert([] {
  for (const Shape& s : kShapes)
    if (s.embd % 512 != 0 || s.ff % 256 != 0 || s.q() % 256 != 0 ||
        s.heads % 4 != 0 || s.heads / 4 % s.kv_heads != 0)
      return false;
  return true;
}());

}  // namespace gufo::models::qwen4exp::d2

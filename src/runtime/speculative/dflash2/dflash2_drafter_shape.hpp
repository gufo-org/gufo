// The compile-time shapes of the DFlash2 drafter (dflash2_drafter.hpp). Every
// shape has five layers, 128-dim heads, four query heads per KV head, a
// two-tap convolution over groups of 16 channels and a rank-256, top-16
// selector; they differ in width, heads, feed-forward size, block size and
// the number of target features.
#pragma once

namespace gufo::speculative::dflash2 {

inline constexpr int kMaxBlock = 16;

template<int kE, int kH, int kKvH, int kF, int kB, int kNF, int kCpt>
struct Shape {
  static constexpr int E = kE;      // hidden width
  static constexpr int H = kH;      // query heads
  static constexpr int KVH = kKvH;  // KV heads
  static constexpr int FF = kF;     // feed-forward width
  static constexpr int B = kB;      // block rows (anchor + B - 1 proposals)
  static constexpr int NF = kNF;    // target features per token
  static constexpr int Q = H * 128, KV = KVH * 128;
  static constexpr int Groups = E / 16;
  static constexpr int ConvCoef = 2 * 2 * Groups;  // [side][tap][group]
  static constexpr int Feat = NF * E;              // fc input
  /// Channels per thread of the fused convolution, residual and norm (a
  /// block of E / kCpt threads per row).
  static constexpr int Cpt = kCpt, CanThreads = E / kCpt;
  static constexpr int RmsPer = E / 256;  // values per thread of a 256 block
  static_assert(E % 256 == 0 && FF % 32 == 0 && E % kCpt == 0 &&
                CanThreads % 32 == 0 && CanThreads <= 1024);
  static_assert(H == 4 * KVH, "four query heads per KV head");
  static_assert(B % 8 == 0 && B <= kMaxBlock, "blocks of 8 or 16 rows");
};

/// incoai's Inkling 2 Mini drafter.
using Shape2304x8 = Shape<2304, 32, 8, 6912, 8, 4, 3>;
/// Liquid's LFM3 drafters (LFM3-1.7B, LFM3-VL-2B).
using Shape2048x16 = Shape<2048, 16, 4, 6144, 16, 5, 4>;

}  // namespace gufo::speculative::dflash2

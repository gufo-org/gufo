// Bitwise 3-bit activation x 1-bit weight draft-head shortlist for the DFlash2
// drafter (dflash2_drafter.hpp). Replaces the Q2_K head copy and full-vocab
// logit buffer with a compact wave-interleaved 1-bit sign table (1/8 of Q8_0):
//   Stage 1 (SignShortlist): 3-bit symmetric-odd bit-sliced activations against
//     the 1-bit sign table via XOR + popcount, emitting wave-local top-K
//     candidate token IDs per row (m = SignStage1Count(vocab): 1,564 for
//     V=200,058, 512 for V=65,536).
//   Stage 2 (Rescore + Top16OfList): exact Q8_0 dot product over all m wave
//     candidates directly (no cross-wave pruning, so low-norm or outlier-
//     channel tokens cannot be evicted across waves).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/speculative/dflash2/dflash2_drafter_shape.hpp"

namespace gufo::speculative::dflash2 {

/// Number of 256-row waves covering `vocab` rows.
inline constexpr int SignHeadWaves(int vocab) {
  return (vocab + 255) / 256;
}

/// Number of wave-local candidates kept per 256-row wave in Stage 1.
/// Production vocabularies (n_waves >= 128, i.e. vocab > 32,512) emit 2 per
/// wave; smaller vocabularies emit more so Stage 1 never under-populates
/// top-16.
inline constexpr int SignHeadKPerWave(int vocab) {
  const int nw = SignHeadWaves(vocab);
  if (nw <= 8)
    return 256;
  if (nw < 128)
    return 16;
  return 2;
}

/// Number of Stage-1 candidate token IDs emitted per hidden row.
inline constexpr int SignStage1Count(int vocab) {
  return SignHeadWaves(vocab) * SignHeadKPerWave(vocab);
}

/// Number of uint32_t words required for the sign table of [vocab][embd]:
/// (embd / 32) bitplane rows + 1 row of mean(|w|) scales, each of length v_pad.
inline constexpr std::size_t SignHeadWords(int vocab, int embd) {
  const std::size_t v_pad =
      static_cast<std::size_t>(SignHeadWaves(vocab)) * 256;
  return (static_cast<std::size_t>(embd / 32) + 1) * v_pad;
}

/// Non-owning view of the wave-interleaved 1-bit sign table built from a
/// target's Q8_0 LM head.
struct SignHead {
  const std::uint32_t* table = nullptr;
  int vocab = 0;
  int embd = 0;
  int n_waves = 0;
  int v_pad = 0;
  int n_words = 0;  // embd / 32 (words per vocab row)
};

/// Build the wave-interleaved 1-bit sign table + per-row mean(|w|) scales from
/// Q8_0 LM head weights [vocab][S::E]. Only rows [0, vocab) are read.
template<class S>
void BuildSignHead(hipStream_t s, const void* q8_head, int vocab,
                   std::uint32_t* table);

/// Stage 1: score all vocab rows against `rows` F16 hidden vectors [rows][S::E]
/// using 3-bit symmetric-odd bit-sliced activations x 1-bit sign table, writing
/// m = SignStage1Count(head.vocab) candidate token IDs per row to out_i (-1 for
/// padded slots when a wave has fewer than k_per_wave valid tokens).
/// Bit-identical across batch sizes (a row in a batch produces the exact same
/// outputs as rows == 1).
template<class S>
void SignShortlist(hipStream_t s, const SignHead& head, const _Float16* h16,
                   int rows, int* out_i);

}  // namespace gufo::speculative::dflash2

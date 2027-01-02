// PopSieve Hadamard 1-bit shortlist for the DFlash2 drafter
// (dflash2_drafter.hpp). Replaces the Q2_K head copy, full-vocab logit buffer,
// and hrows > 32 Q8_0 fallback with a compact Hadamard-rotated 1-bit index
// (~1/8 of Q8_0) scored with 4-bit symmetric-odd activations via native RDNA3.5
// v_dot8_i32_iu4 and fused chunk-local top-K selection:
//
//   BuildPopSieveHead: computes the unit mean direction u of the target Q8_0
//     LM head, projects out c_v = w . u, rotates r_v = w - c_v u with a
//     stateless 2-round 256-point orthonormal Walsh-Hadamard transform and
//     in-place involution block mix (zero persistent sign VRAM, supports any
//     E % 256 == 0 including E=2304 and E=2048), and packs coalesced 1-bit
//     signs + 8-byte RaBitQ least-squares row coefficients in chunk-strided
//     order.
//   PopSieveShortlist: rotates each F16 draft hidden row, quantizes to 4-bit
//     symmetric-odd {-15,-13,...,-1,+1,...,+15} clipped at 3 sigma, scores all
//     vocab rows in a single coalesced pass (4 x v_dot8_i32_iu4 per 32 dims),
//     and emits chunk-local top-K candidate token IDs directly for Stage-2
//     exact Q8_0 rescoring (bit-identical across batch sizes).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/speculative/dflash2/dflash2_drafter_shape.hpp"

namespace gufo::speculative::dflash2 {

/// Number of 256-row tiles per chunk for `vocab`.
inline constexpr int PopSieveTilesPerChunk(int vocab) {
  if (vocab > 65536)
    return 4;
  if (vocab > 16384)
    return 2;
  return 1;
}

/// Number of strided chunks covering `vocab`.
inline constexpr int PopSieveChunks(int vocab) {
  const int chunk_rows = PopSieveTilesPerChunk(vocab) * 256;
  return vocab > 0 ? (vocab + chunk_rows - 1) / chunk_rows : 0;
}

/// Number of candidates emitted per chunk in Stage 1.
inline constexpr int PopSieveKPerChunk(int vocab) {
  const int nc = PopSieveChunks(vocab);
  if (nc >= 160)
    return 3;
  if (nc >= 64)
    return 4;
  if (nc >= 16)
    return 8;
  return 16;
}

/// Total Stage-1 candidate token IDs emitted per draft hidden row.
inline constexpr int PopSieveStage1Count(int vocab) {
  return PopSieveChunks(vocab) * PopSieveKPerChunk(vocab);
}

/// Total padded rows in the chunk-strided PopSieve index.
inline constexpr std::size_t PopSievePaddedRows(int vocab) {
  return static_cast<std::size_t>(PopSieveChunks(vocab)) *
         static_cast<std::size_t>(PopSieveTilesPerChunk(vocab)) * 256;
}

/// Device bytes required for the PopSieve index of [vocab][embd]:
///   - unit mean direction u: embd floats (aligned to 16 bytes)
///   - 1-bit signs (chunk-strided coalesced uint4): padded_rows * (embd / 8)
///   - row coefficients (8 bytes/row: float f, bf16 c, int16 bias):
///     padded_rows * 8
inline constexpr std::size_t PopSieveHeadBytes(int vocab, int embd) {
  const std::size_t dir_bytes =
      ((static_cast<std::size_t>(embd) * sizeof(float) + 15) / 16) * 16;
  const std::size_t padded = PopSievePaddedRows(vocab);
  return dir_bytes + padded * (static_cast<std::size_t>(embd) / 8 + 8);
}

/// Maximum hidden rows accepted in one PopSieveShortlist call.
inline constexpr int kPopSieveMaxRows = 64;

/// Device bytes required for PopSieveShortlist scratch (up to kPopSieveMaxRows
/// prepared queries).
std::size_t PopSieveScratchBytes(int embd);

/// Non-owning view of a built PopSieve draft-head index.
struct PopSieveHead {
  const void* data = nullptr;
  int vocab = 0;
  int embd = 0;
  int n_chunks = 0;
  int tiles_per_chunk = 0;
  int k_per_chunk = 0;
};

/// Build the PopSieve Hadamard 1-bit index of Q8_0 LM head [vocab][S::E] into
/// `memory` (PopSieveHeadBytes(vocab, S::E) bytes, 16-byte aligned).
/// Synchronizes `s`.
template<class S>
PopSieveHead BuildPopSieveHead(hipStream_t s, const void* q8_head, int vocab,
                               void* memory);

/// Stage 1: score all `head.vocab` rows against `rows` (1..kPopSieveMaxRows)
/// F16 hidden vectors [rows][S::E] and write m = PopSieveStage1Count(vocab)
/// candidate token IDs per row to `out_i` (-1 for empty padded slots).
/// Bit-identical across batch sizes (row r in a batch produces the exact same
/// candidates as rows == 1).
template<class S>
void PopSieveShortlist(hipStream_t s, const PopSieveHead& head,
                       const _Float16* h16, int rows, void* scratch,
                       int* out_i);

}  // namespace gufo::speculative::dflash2

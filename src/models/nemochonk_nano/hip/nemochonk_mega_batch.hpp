// Batched decode and verification (Engine::LanesPass): kernels that run the
// per-session work of every lane of a batch in one launch. Every value is
// the one the separate per-lane kernels compute: the same per-wave device
// code on the same inputs.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Most lanes of one batched launch.
inline constexpr int kBatchMaxLanes = 16;
/// Most rows of one SignScoresChunkTopLanes.
inline constexpr int kSignMaxLanes = 8;

/// One session's GDP operands: its rows [row0, row0 + rows) of the batch.
struct GdpBatchLane {
  float* hist{};   // conv history [3][kGdpChannels]
  float* state{};  // recurrent state
  // With GdpBatchArgs::delta: the session's kept rows of its last
  // verification, applied to hist and state first.
  GdpReplay replay{};
  int row0{0};
  int rows{0};
};

struct GdpBatchArgs {
  int rows{0};  // all lanes' rows
  int nlanes{0};
  GdpBatchLane lane[kBatchMaxLanes]{};
  // Gemv(proj_w, x) -> proj [rows][ld_proj] (Q8_0 or Q6_K)
  QuantMatrix proj_w{};
  const float* x{};
  int ldx{0};
  float* proj{};
  int ld_proj{0};
  const float* conv_w{};
  float* conv{};  // [rows][kGdpChannels]
  int alpha_off{0}, beta_off{0};
  const float* a{};
  const float* dt_bias{};
  float* beta{};
  float* g{};
  float* out{};
  int ldo{0};
  const float* gate{};
  int ld_gate{0};
  const float* norm{};
  float eps{0.0f};
  /// A verification: proj, conv and g are the rows' GdpRowLog and this its
  /// delta; every lane's hist and state then stay as they are before its
  /// rows. Null: decode, replays not allowed.
  float* delta{};
  /// GdpBatchSyncBytes() of zeroed device memory; the launch leaves it
  /// zeroed.
  unsigned* sync{};
  WaitBound waits{};
};

/// The GDP mixer of every lane through the gated norm in one launch: the
/// gdp_proj GEMV over all rows (GemvQ8's blocks), then per lane GdpConv
/// (one chunk), GdpPrep, GdpRecur and GdpGateNorm, as the per-lane launches
/// compute them. Returns false (launching nothing) for unsupported shapes.
bool GdpBatchMega(hipStream_t s, const GdpBatchArgs& a);
std::size_t GdpBatchSyncBytes();

/// SignScoresChunkTop of each of `lanes` (1..kSignMaxLanes) rows
/// x + l ldx, to ids + l ld_ids, reading the sign bits once for all of them:
/// each lane's scores add the same table entries in the same order, so its
/// ids are the ones SignScoresChunkTop gives for that row.
void SignScoresChunkTopLanes(hipStream_t s, const SignMatrix& w, const float* x,
                             int ldx, int lanes, int k, std::int32_t* ids,
                             int ld_ids);

}  // namespace gufo::models::nemochonk::hipk

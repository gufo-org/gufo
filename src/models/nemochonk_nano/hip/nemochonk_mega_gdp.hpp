// Decode and verification GDP mixer in one launch: the gdp_proj GEMV and the
// fused conv / prep / recurrence / gated norm (for one row also the gdp_out
// GEMV and the mixer's deferred HC write/read), with device-side completion
// counters in place of the launch boundaries. Every value is the one the
// separate kernels compute: the same per-wave device code on the same inputs.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

struct GdpMegaArgs {
  int rows{0};
  // Gemv(proj_w, x) -> proj [rows][ld_proj] (Q8_0 or Q6_K)
  QuantMatrix proj_w{};
  const float* x{};
  int ldx{0};
  float* proj{};
  int ld_proj{0};
  // GdpDecodeFused's operands (channels kGdpChannels).
  float* hist{};
  // The last verification's kept rows, applied to hist and state first.
  GdpReplay replay{};
  const float* conv_w{};
  float* conv{};
  int tree_mode{0};
  int alpha_off{0}, beta_off{0};
  const float* a{};
  const float* dt_bias{};
  float* beta{};
  float* g{};
  float* state{};
  float* out{};
  int ldo{0};
  // Verification: proj, conv and g are the rows' GdpRowLog and this its
  // delta; hist and state then stay as they are before the rows.
  float* delta{};
  const float* gate{};
  int ld_gate{0};
  const float* norm{};
  float eps{0.0f};
  // Gemv(out_w, out) -> y [rows][ldy] (kStore; Q8_0 or Q6_K).
  QuantMatrix out_w{};
  float* y{};
  int ldy{0};
  // HcWriteReadDeferred(streams, mix, write, y, hc_read, hc_norm, xf).
  float* streams{};
  const float* mix{};
  const float* write{};
  const float* hc_read{};
  const float* hc_norm{};
  float* xf{};
  int ldxf{0};
  float hc_eps{0.0f};
  /// Counts the head pairs whose q, k and v rows are done, kGdpMegaPairs a
  /// launch and never reset (GdpWaitPairs); null: not counted.
  unsigned* pairs_done{nullptr};
  /// GdpMegaSyncBytes() of zeroed device memory; the launch leaves it zeroed
  /// (also after a wait gave up, though late blocks may then raise it again).
  unsigned* sync{};
  WaitBound waits{};
};

enum class GdpMegaRan {
  kNo,     // shapes not supported: nothing queued
  kMixer,  // through the gated norm (GdpDecodeFused's outputs)
  kAll,    // also gdp_out and the HC write/read (one row)
};

/// Rows 1..7. gdp_out and the HC write/read join the launch for one row
/// when out_w and streams are given.
GdpMegaRan GdpLayerMega(hipStream_t s, const GdpMegaArgs& a);
std::size_t GdpMegaSyncBytes();

inline constexpr unsigned kGdpMegaPairs = 12;

/// Holds `s` until `pairs_done` reaches `target` (modulo 2^32), some
/// milliseconds at most: a schedule, not a dependency.
void GdpWaitPairs(hipStream_t s, const unsigned* pairs_done, unsigned target);

}  // namespace gufo::models::nemochonk::hipk

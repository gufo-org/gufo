// Decode and verification MoE layer launches merged with device-side
// completion counters in place of the launch boundaries. Every value is the
// one the separate kernels compute: the same products and sums in their
// order, and the router selection's ranks (counted among fewer candidates).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// The MoE layer's routing in one launch: GemvDense(router, x) to logits,
/// RouterSelect of them to ids and weights and GemvQ8(lat_w, x) (kStore) to
/// lat, the latent the routed up reads.
struct MoeRouteArgs {
  int rows{0};
  DenseMatrix router{};
  const float* x{};
  int ldx{0};
  float* logits{};
  const float* bias{};
  float scale{0.0f};
  std::int32_t* ids{};
  float* weights{};
  Q8Matrix lat_w{};
  float* lat{};
  int ld_lat{0};
  /// MoeRouteSyncBytes() of zeroed device memory; the launch leaves it
  /// zeroed (it may be shared with other launches of the same stream that
  /// do the same).
  unsigned* sync{};
};

/// Whether MoeRouteMega runs these rows and matrices: rows 1..8 of the
/// model's shapes.
bool MoeRouteSupported(int rows, const DenseMatrix& router,
                       const Q8Matrix& lat_w);
/// False (nothing queued) when not MoeRouteSupported.
bool MoeRouteMega(hipStream_t s, const MoeRouteArgs& a);
std::size_t MoeRouteSyncBytes();

}  // namespace gufo::models::nemochonk::hipk

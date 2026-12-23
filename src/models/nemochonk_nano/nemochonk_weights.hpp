// The tensor table of a NemoChonk GGUF (trunk, and the MTP sidecar's block),
// bound by name with every shape and storage type checked. Host-only: binding
// indexes the mapping and reads no tensor data, so the probe uses it.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace gufo::core {
class GgufReader;
struct GgufTensorInfo;
}  // namespace gufo::core

namespace gufo::models::nemochonk {

using Tensor = const core::GgufTensorInfo*;

struct GdpWeights {
  Tensor q, k, v, gate, out;  // Q8_0 or Q6_K (fused projection uniform)
  Tensor alpha, beta;         // Q8_0 or Q6_K (same type as q/k/v/gate)
  Tensor conv;                // F32 [4, 16896]
  Tensor a, dt_bias, norm;    // F32
};

struct MqaWeights {
  Tensor q, k, v, out;              // Q8_0 or Q6_K (q/k/v/idx_k uniform)
  Tensor idx_k, idx_q_b;            // Q8_0 or Q6_K
  Tensor idx_k_norm, idx_k_norm_b;  // F32 [128]
  Tensor idx_q_norm, idx_q_norm_b;  // F32 [3072]
  Tensor idx_proj;                  // F32 [3072, 4]
};

struct MoeWeights {
  Tensor router;                  // F32 [3072, 512]
  Tensor router_bias;             // F32 [512]
  Tensor latent_down, latent_up;  // Q8_0 or Q6_K
  Tensor routed_norm;             // F32 [768]
  Tensor pre_exp_norm;            // F32 [3072]
  Tensor up_exps, down_exps;      // MXFP4
  Tensor up_shexp, down_shexp;    // Q8_0 or Q6_K
};

struct DenseWeights {
  Tensor up, down;  // Q8_0 or Q6_K
};

struct HcWeights {
  Tensor read, write, mix;  // F32 [3], [3], [3, 3]
};

struct BlockWeights {
  BlockKind kind;
  Tensor attn_norm{};
  HcWeights hc_attn{};
  GdpWeights gdp{};
  MqaWeights mqa{};
  Tensor ffn_norm{};
  HcWeights hc_ffn{};
  Tensor hc_moe_read{};
  DenseWeights dense{};
  MoeWeights moe{};
};

struct TrunkWeights {
  Config config;
  Tensor token_embd{}, output{}, output_norm{}, hc_head_read{};
  std::vector<BlockWeights> blocks;

  /// Binds every trunk tensor. Nullopt and *reason on any missing tensor,
  /// shape or type the engine does not implement.
  [[nodiscard]] static std::optional<TrunkWeights> Bind(
      const core::GgufReader& reader, std::string* reason);
};

struct MtpWeights {
  Tensor eh_proj{}, enorm{}, hnorm{}, shared_head_norm{};
  BlockWeights block;

  /// Binds the sidecar's MTP block (its token_embd and output duplicate the
  /// trunk's and are not used).
  [[nodiscard]] static std::optional<MtpWeights> Bind(
      const core::GgufReader& reader, const Config& trunk, std::string* reason);
};

}  // namespace gufo::models::nemochonk

#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp {

/// Optional host destinations for independent predictor qualification.
/// Every populated span contains the final complete row of its stage.
struct MtpTrace {
  std::span<float> normalized_hidden;
  std::span<float> fused;
  std::span<float> attention;
  std::span<float> hidden;
  std::span<float> head;
  std::span<float> ffn_input;
  std::span<float> ffn_output;
  [[nodiscard]] bool Valid(std::size_t H, std::size_t D) const noexcept {
    for (const auto row : {normalized_hidden, fused, attention, hidden})
      if (!row.empty() && row.size() != D)
        return false;
    for (const auto row : {head, ffn_input, ffn_output})
      if (!row.empty() && row.size() != H)
        return false;
    return true;
  }
};

/// `TensorRef::shard` of a payload in host memory the weight source prepared
/// (a converted tensor), not in a mapped file region.
inline constexpr std::uint32_t kHostShard = 0xFFFFFFFFU;

/// Non-owning view of one GGUF tensor. `rows` x `cols` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole matrices.
/// A tensor in another encoding sets `format_state`, which its weight source
/// owns and uploads (WeightSource::Upload); the device stores it as kI32.
/// Only projections the stages run may carry it (ssm_qkv/gate/out,
/// attn_q/k/v/out, indexer_q/k, routed and shared experts, the output head,
/// nextn_fc_embedding/hidden); the upload rejects it on every other tensor,
/// which is stacked, split or read by raw kernels. `type` then only sizes
/// host-shard payloads.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
  std::uint64_t file_offset{0};  ///< Byte offset inside the owning shard.
  std::uint32_t shard{0};        ///< Mapped region index in the reader.
  std::string_view name;
  const void* format_state{nullptr};

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr && format_state == nullptr;
  }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows * experts;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * rows * experts;
  }
  /// Base address of one stacked expert matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(data) + RowBytes() * rows * e;
  }
};

/// Two hyper-connection mixers per layer plus the output head mixer share
/// this shape; `inject` is absent on the head mixer.
struct HcMixer {
  TensorRef norm;    ///< [hc_dim] grouped RMSNorm gamma, (1 + w) folded.
  TensorRef down;    ///< [hc_dim -> low_rank]
  TensorRef up;      ///< [low_rank -> hc_dim]
  TensorRef inject;  ///< [hc_dim -> hc_count], empty on the head mixer.
};

/// Sign vectors of a layer whose experts are I4R128 (i4r_rotation.hpp); gate
/// and up share su_experts.
struct LayerRotation {
  bool rotated{false};
  TensorRef su_experts;  ///< [hidden]
  TensorRef sv_gate;     ///< [expert_ff]
  TensorRef sv_up;       ///< [expert_ff]
  TensorRef su_down;     ///< [expert_ff]
  TensorRef sv_down;     ///< [hidden]
};

/// Metadata every file with I4R128 experts carries.
inline constexpr std::string_view kRotationMarkerKey =
    "qwen4exp.experts.rotation";
inline constexpr std::string_view kRotationMarkerValue = "hadamard128";

struct LayerWeights {
  bool linear{false};
  HcMixer hc_attn;
  HcMixer hc_ffn;

  // Gated DeltaNet (linear layers).
  TensorRef ssm_qkv;     ///< [hidden -> 2*key_dim + value_dim]
  TensorRef ssm_gate;    ///< [hidden -> value_dim], the z output gate.
  TensorRef ssm_conv1d;  ///< [conv_kernel, channels]
  TensorRef ssm_alpha;   ///< [hidden -> v_heads]
  TensorRef ssm_beta;    ///< [hidden -> v_heads]
  TensorRef ssm_dt;      ///< [v_heads] softplus bias
  TensorRef ssm_a;       ///< [v_heads] = -exp(A_log)
  TensorRef ssm_norm;    ///< [ssm_head_dim]
  TensorRef ssm_out;     ///< [value_dim -> hidden]

  // Gated GQA + QSA indexer (attention layers).
  TensorRef attn_q;       ///< [hidden -> heads * 2 * head_dim], q|gate per head
  TensorRef attn_k;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_v;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_out;     ///< [heads * head_dim -> hidden]
  TensorRef attn_q_norm;  ///< [head_dim]
  TensorRef attn_k_norm;  ///< [head_dim]
  TensorRef indexer_q;    ///< [hidden -> indexer_heads * indexer_dim]
  TensorRef indexer_k;    ///< [hidden -> indexer_dim]
  TensorRef indexer_q_norm;
  TensorRef indexer_k_norm;

  // PLE n-gram injection (one linear layer).
  TensorRef ple_key;         ///< [ple_dim -> hc_dim]
  TensorRef ple_value;       ///< [ple_dim -> hidden]
  TensorRef ple_norm_key;    ///< [hc_dim]
  TensorRef ple_norm_query;  ///< [hc_dim]
  TensorRef ple_norm_conv;   ///< [hc_dim]
  TensorRef ple_conv1d;      ///< [conv_kernel, hc_dim]

  // Mixture of experts.
  TensorRef router;          ///< [hidden -> num_experts] F32
  TensorRef ffn_gate_exps;   ///< [hidden -> expert_ff] x experts
  TensorRef ffn_up_exps;     ///< [hidden -> expert_ff] x experts
  TensorRef ffn_down_exps;   ///< [expert_ff -> hidden] x experts
  LayerRotation rotation;    ///< When the three above are I4R128.
  TensorRef shexp_gate_inp;  ///< [hidden] -> scalar sigmoid gate
  TensorRef shexp_gate;      ///< [hidden -> shared_ff]
  TensorRef shexp_up;        ///< [hidden -> shared_ff]
  TensorRef shexp_down;      ///< [shared_ff -> hidden]

  // Speculative `nextn` block only.
  TensorRef nextn_enorm;  ///< [hidden]
  TensorRef nextn_hnorm;  ///< [hc_dim], one RMS denominator across all streams
  TensorRef nextn_eh_proj;  ///< GGUF rows: [fc_embedding | fc_hidden]
  /// The two halves of nextn_eh_proj, for sources that store them apart
  /// (nextn_eh_proj is then empty).
  TensorRef nextn_fc_embedding;
  TensorRef nextn_fc_hidden;
  HcMixer nextn_head;  ///< Output mixer of the draft block.
};

struct ModelWeights {
  Config config;
  /// The artifact declares a Hadamard-rotated (Prism) basis, which request
  /// adapters cannot target.
  bool hadamard_folded{false};
  TensorRef token_embd;  ///< [hidden -> vocab]
  TensorRef output;      ///< [hidden -> vocab]
  HcMixer hc_head;       ///< Final mixer, doubles as the output norm.
  TensorRef ple_table;   ///< [ple_head_dim, ple_rows], read from disk only.
  std::vector<LayerWeights> layers;

  /// Binds and validates the trunk artifact. Tensor payloads stay mapped and
  /// untouched; only headers are read.
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// Binds the sign vectors of layer `il` when its expert tensors are I4R128.
[[nodiscard]] bool BindExpertRotation(const core::GgufReader& reader,
                                      std::uint32_t il, std::uint64_t hidden,
                                      std::uint64_t expert_ff, LayerWeights& l,
                                      std::string* error_msg = nullptr);

/// The MTP draft block from the `shared-*` sidecar: one attention layer with
/// its own hyper-connection mixers and experts; token embedding and LM head
/// are borrowed from the trunk.
struct MtpWeights {
  Config config;
  LayerWeights block;

  [[nodiscard]] static std::optional<MtpWeights> Bind(
      const core::GgufReader& reader, const Config& trunk,
      std::string* error_msg = nullptr);
};

/// Hyper-connection inject and GDN alpha/beta tensors of `layer` stored as
/// Q8_0. The official trunk GGUF keeps them in F32; the device expands Q8_0
/// copies to F32 at load, because their W8A8 route breaks copied identifiers.
[[nodiscard]] std::size_t ExpandedQ8_0Tensors(
    const LayerWeights& layer) noexcept;

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_

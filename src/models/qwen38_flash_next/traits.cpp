#include "src/models/qwen38_flash_next/traits.hpp"

#include <gufo/ext/gguf_reader.hpp>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace gufo::models::qwen38_flash_next {
namespace {

using core::GgmlType;

constexpr GgmlType kDense[] = {GgmlType::kQ8_0, GgmlType::kBF16,
                               GgmlType::kF16, GgmlType::kF32};
constexpr GgmlType kInject[] = {GgmlType::kF32, GgmlType::kQ8_0,
                                GgmlType::kBF16};
constexpr GgmlType kF32Only[] = {GgmlType::kF32};

bool OneOf(const TensorRef& t, std::span<const GgmlType> types) {
  if (t.empty()) {
    return true;
  }
  for (const GgmlType type : types) {
    if (t.type == type) {
      return true;
    }
  }
  return false;
}

class FlashNextTraits final : public qwen4exp::ModelTraits {
public:
  [[nodiscard]] const qwen4exp::Geometry& geometry() const noexcept override {
    return qwen4exp::kFlashNextGeometry;
  }
  [[nodiscard]] std::string_view display_name() const noexcept override {
    return "Qwen3.8-Flash-Next";
  }
  [[nodiscard]] std::string_view state_abi() const noexcept override {
    return "qwen38-flash-next-rocm-session-v1";
  }
  [[nodiscard]] tokenization::QwenChatDialect chat_dialect()
      const noexcept override {
    return tokenization::QwenChatDialect::kQwen38;
  }

  /// The shared binder also accepts the formats Qwen4-35B-A3B's converter
  /// writes (Q5_K/Q6_K projections, an IQ4_NL token table, F16 PLE taps).
  /// This engine's device upload copies tensors as stored and has kernels for
  /// none of them, so it keeps the formats it was validated on.
  [[nodiscard]] bool AcceptsWeights(const ModelWeights& trunk,
                                    const MtpWeights* mtp,
                                    std::string* error) const override {
    const auto fail = [&](std::string_view name) {
      if (error != nullptr) {
        *error = "Qwen3.8-Flash-Next does not run the format of " +
                 std::string(name);
      }
      return false;
    };
    const auto mixer_bad = [](const HcMixer& m) -> const TensorRef* {
      if (!OneOf(m.down, kDense)) {
        return &m.down;
      }
      if (!OneOf(m.up, kDense)) {
        return &m.up;
      }
      return OneOf(m.inject, kInject) ? nullptr : &m.inject;
    };
    const auto layer_bad = [&](const LayerWeights& l) -> const TensorRef* {
      for (const TensorRef* t :
           {&l.ssm_qkv, &l.ssm_gate, &l.ssm_out, &l.attn_q, &l.attn_k,
            &l.attn_v, &l.attn_out, &l.indexer_q, &l.indexer_k, &l.ple_key,
            &l.ple_value, &l.shexp_gate, &l.shexp_up, &l.shexp_down,
            &l.nextn_eh_proj}) {
        if (!OneOf(*t, kDense)) {
          return t;
        }
      }
      if (!OneOf(l.ple_conv1d, kF32Only)) {
        return &l.ple_conv1d;
      }
      for (const HcMixer* m : {&l.hc_attn, &l.hc_ffn, &l.nextn_head}) {
        if (const TensorRef* bad = mixer_bad(*m)) {
          return bad;
        }
      }
      return nullptr;
    };
    if (trunk.token_embd.type == GgmlType::kIQ4_NL) {
      return fail(trunk.token_embd.name);
    }
    if (const TensorRef* bad = mixer_bad(trunk.hc_head)) {
      return fail(bad->name);
    }
    for (const LayerWeights& l : trunk.layers) {
      if (const TensorRef* bad = layer_bad(l)) {
        return fail(bad->name);
      }
    }
    if (mtp != nullptr) {
      if (const TensorRef* bad = layer_bad(mtp->block)) {
        return fail(bad->name);
      }
    }
    return true;
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const FlashNextTraits traits;
  return traits;
}

}  // namespace gufo::models::qwen38_flash_next

#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"
#include "src/families/qwen/qwen4exp_engine/dflash2_shape.hpp"

namespace gufo::models::qwen4exp {

struct Dflash2Metadata {
  d2::Shape shape{};
  std::array<std::uint32_t, d2::kFeatures> target_layers{};
  Dflash2::Feature feature = Dflash2::Feature::kStreamMean;
  float theta = 0.f, eps = 0.f, softcap = 0.f;
  bool causal = false;
  int mask_id = -1;
  bool default_feature = false, default_causal = false, default_theta = false;

  [[nodiscard]] std::string Defaulted() const;
  [[nodiscard]] std::string Info() const;
  [[nodiscard]] std::string Warning() const;
};

/// Validate the drafter against the target before any device allocation.
[[nodiscard]] Dflash2Metadata ResolveDflash2Metadata(
    const core::GgufReader& reader, const Dflash2::Target& target);

}  // namespace gufo::models::qwen4exp

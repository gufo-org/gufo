#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_ROPE_SCALING_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_ROPE_SCALING_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#if defined(__HIPCC__)
#define QWEN4EXP_HOST_DEVICE __host__ __device__
#else
#define QWEN4EXP_HOST_DEVICE
#endif

namespace gufo::models::qwen4exp {

/// Static YaRN context extension as in Hugging Face `rope_type: yarn`:
/// truncated correction range, linear ramp between the beta bounds, and
/// attention factor 0.1 ln(factor) + 1 applied to cos and sin. `factor == 1`
/// is off and leaves every rope site on its original instruction sequence.
struct RopeScaling {
  float factor{1.0F};
  std::uint32_t original_context{0};  ///< Pretraining context (262144).
  float beta_fast{32.0F};
  float beta_slow{1.0F};

  [[nodiscard]] bool Enabled() const noexcept { return factor != 1.0F; }
  friend bool operator==(const RopeScaling&, const RopeScaling&) = default;
};

/// Rope angles use float positions, which are exact below 2^24.
inline constexpr std::uint32_t kMaxRopePositions = 1U << 24;

/// Launch constants shared by the CPU oracle and every HIP rope site.
struct YarnRope {
  std::uint32_t enabled{0};
  float low{0.0F};         ///< First ramped rotary pair.
  float high{0.0F};        ///< Pair from which frequencies are divided.
  float inv_factor{1.0F};  ///< 1 / factor.
  float mscale{1.0F};      ///< Multiplies cos and sin.
};

/// Rejects non-finite or sub-unit factors, an original context outside
/// (0, native], betas that are not beta_fast > beta_slow > 0, and scaled
/// contexts past kMaxRopePositions. `factor == 1` is always valid (off).
[[nodiscard]] bool ValidateRopeScaling(const RopeScaling& scaling,
                                       std::uint32_t native_context,
                                       std::string* error);

/// Native context when off; floor(original x factor), never below native.
[[nodiscard]] std::uint32_t ScaledContextLength(
    const RopeScaling& scaling, std::uint32_t native_context) noexcept;

/// Derives the YaRN scaling for a requested serving context (factor =
/// requested / native, Qwen's own advice; the largest factor a session takes).
/// Returns nullopt when `native == 0` or `requested <= native` (YaRN stays
/// off). Otherwise nudges the float factor up with `std::nextafter` when needed
/// so `ScaledContextLength` of the result does not round below `requested`;
/// only needed for a non-power-of-two native context. Bounded by
/// `ScaledContextLength`'s own kMaxRopePositions clamp, so it always
/// terminates.
[[nodiscard]] std::optional<RopeScaling> RopeScalingForContext(
    std::uint32_t requested, std::uint32_t native) noexcept;

/// Applies the `--enable-yarn` opt-in to a requested context. Above `native`
/// the flag is required, and `*scaling` receives `RopeScalingForContext`;
/// at or below `native` the flag has no effect and is rejected. Returns
/// false and sets `*error` on either violation. An unknown `native` (0)
/// leaves YaRN off, so the model's own context check rejects the request,
/// and rejects the flag.
[[nodiscard]] bool ResolveRopeScaling(std::uint32_t requested,
                                      std::uint32_t native, bool enable_yarn,
                                      std::optional<RopeScaling>* scaling,
                                      std::string* error);

/// Correction range and scale for a rotary dimension and base.
[[nodiscard]] YarnRope MakeYarnRope(const RopeScaling& scaling,
                                    std::uint32_t rotary_dim,
                                    float theta) noexcept;

/// Disk-cache position policy: "absolute-v1" when off (unchanged identity).
[[nodiscard]] std::string RopePositionPolicy(const RopeScaling& scaling);

/// Collapses a disabled scaling (`factor == 1`) to the same default fields
/// regardless of whatever `original_context`/beta values happen to be set on
/// it (they are unused while off), so two off configurations always compare
/// equal wherever the raw struct is used as an identity key. An enabled
/// scaling passes through unchanged.
[[nodiscard]] inline RopeScaling NormalizedRopeScaling(
    const RopeScaling& scaling) noexcept {
  return scaling.Enabled() ? scaling : RopeScaling{};
}

/// Dynamic YaRN level of a pass whose rows end before `end_position`: the
/// multiple of `original_context` it reaches, at most `max_factor`, and 1
/// within the original context or when `original_context` is 0.
[[nodiscard]] inline float DynamicYarnLevel(std::size_t end_position,
                                            std::size_t original_context,
                                            float max_factor) noexcept {
  if (original_context == 0 || end_position <= original_context)
    return 1.0F;
  const auto level = static_cast<float>((end_position + original_context - 1) /
                                        original_context);
  return std::min(level, max_factor);
}

/// Consecutive rows, at most `cap`, whose levels DynamicYarnLevel(end + i)
/// equal the first row's, DynamicYarnLevel(end): a pass of that many rows
/// gives every row the level a pass of its own would.
[[nodiscard]] inline std::size_t DynamicYarnLevelRows(
    std::size_t end, std::size_t cap, std::size_t original_context,
    float max_factor) noexcept {
  const float level = DynamicYarnLevel(end, original_context, max_factor);
  std::size_t rows = std::min<std::size_t>(cap, 1);
  while (rows < cap &&
         DynamicYarnLevel(end + rows, original_context, max_factor) == level)
    ++rows;
  return rows;
}

/// Frequency multiplier of rotary pair `pair`: 1 below `low`, 1 / factor
/// from `high`, linear between (HF `linear_ramp_factor`).
QWEN4EXP_HOST_DEVICE inline float YarnPairMultiplier(
    const YarnRope& yarn, std::uint32_t pair) noexcept {
  const float width = yarn.high - yarn.low;
  const float span = width > 0.001F ? width : 0.001F;
  float ramp = (static_cast<float>(pair) - yarn.low) / span;
  ramp = ramp < 0.0F ? 0.0F : (ramp > 1.0F ? 1.0F : ramp);
  return 1.0F - ramp * (1.0F - yarn.inv_factor);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_ROPE_SCALING_HPP_

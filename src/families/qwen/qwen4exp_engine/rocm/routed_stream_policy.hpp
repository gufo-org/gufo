#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_ROUTED_STREAM_POLICY_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_ROUTED_STREAM_POLICY_HPP_

#include <cstdint>
#include <gufo/ext/experimental/moe_streaming.hpp>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::qwen4exp::rocm {

using gufo::storage::CeilDiv;
using gufo::storage::DeskRoomHasSlotHeadroom;
using gufo::storage::DeskRoomPrefetchPlan;
using gufo::storage::PlanDeskRoomPrefetch;

[[nodiscard]] constexpr bool UsesRoutedF16ExpertFormats(
    core::GgmlType gate, core::GgmlType up, core::GgmlType down,
    std::uint32_t hidden_size, std::uint32_t expert_ff) noexcept {
  return (gate == core::GgmlType::kQ4_K || gate == core::GgmlType::kQ5_K) &&
         up == gate &&
         (down == core::GgmlType::kQ5_1 || down == core::GgmlType::kQ5_K ||
          down == core::GgmlType::kQ8_0) &&
         hidden_size % 256 == 0 && expert_ff % 64 == 0;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_ROUTED_STREAM_POLICY_HPP_

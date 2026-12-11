#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "src/families/qwen/hip_common/execution_policy.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace gufo::speculative {
struct SpeculativeOptions;
}

namespace gufo::models::qwen {

inline constexpr std::uint32_t kQwenComponentPayloadVersion = 2;

inline constexpr std::string_view QwenStateAbi(
    bool speculative, bool fp16_attention_kv,
    bool bf16_recurrent_state) noexcept {
  if (bf16_recurrent_state) {
    if (speculative) {
      return fp16_attention_kv
                 ? "qwen-gfx1151-dflash-state-v4-fp16-kv-bf16-recurrent"
                 : "qwen-gfx1151-dflash-state-v4-fp32-kv-bf16-recurrent";
    }
    return fp16_attention_kv ? "qwen-gfx1151-state-v3-fp16-kv-bf16-recurrent"
                             : "qwen-gfx1151-state-v3-fp32-kv-bf16-recurrent";
  }
  if (speculative) {
    return fp16_attention_kv ? "qwen-gfx1151-dflash-state-v3-fp16-kv"
                             : "qwen-gfx1151-dflash-state-v3-fp32-kv";
  }
  return fp16_attention_kv ? "qwen-gfx1151-state-v2-fp16-kv"
                           : "qwen-gfx1151-state-v2-fp32-kv";
}

/// State ABI for any KV storage. The 8-bit cache shares the FP16 layout and
/// ABI except for the element format, so its ABI names "q8_0-kv" in place of
/// "fp16-kv", and FP16 and 8-bit cache entries never mix.
inline std::string QwenStateAbi(bool speculative,
                                hip::QwenKvCacheStorage kv_storage,
                                bool bf16_recurrent_state) {
  std::string abi(QwenStateAbi(speculative,
                               kv_storage != hip::QwenKvCacheStorage::kFp32,
                               bf16_recurrent_state));
  if (kv_storage == hip::QwenKvCacheStorage::kQ8)
    abi.replace(abi.find("fp16-kv"), 7, "q8_0-kv");
  return abi;
}

bool IsSha256Hex(std::string_view value) noexcept;

std::vector<std::uint8_t> QwenCompatibilityIdentity(
    std::string_view artifact_fingerprint,
    std::string_view draft_artifact_fingerprint, std::uint32_t max_context,
    const hip::QwenExecutionPolicy& execution_policy, bool speculative,
    const speculative::SpeculativeOptions& speculative_options,
    speculative::DFlashDraftPolicy draft_policy);

std::vector<std::uint8_t> QwenProcessIdentity(const void* model,
                                              const void* draft,
                                              std::uint32_t max_context);

}  // namespace gufo::models::qwen

namespace gufo::server {
using models::qwen::kQwenComponentPayloadVersion;
using models::qwen::QwenCompatibilityIdentity;
using models::qwen::QwenProcessIdentity;
using models::qwen::QwenStateAbi;
}  // namespace gufo::server

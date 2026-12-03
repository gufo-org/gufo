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

/// Q8_0 K/V rows have their own state ABI: a cache written with fp16 or fp32
/// rows is never read as a Q8_0 session (the row bytes differ too).
inline constexpr std::string_view QwenStateAbi(
    bool speculative, hip::QwenKvCacheStorage kv_cache_storage,
    bool bf16_recurrent_state) noexcept {
  if (kv_cache_storage == hip::QwenKvCacheStorage::kQ8_0) {
    if (bf16_recurrent_state) {
      return speculative ? "qwen-gfx1151-dflash-state-v4-q8-kv-bf16-recurrent"
                         : "qwen-gfx1151-state-v3-q8-kv-bf16-recurrent";
    }
    return speculative ? "qwen-gfx1151-dflash-state-v3-q8-kv"
                       : "qwen-gfx1151-state-v2-q8-kv";
  }
  const bool fp16_attention_kv =
      kv_cache_storage == hip::QwenKvCacheStorage::kFp16;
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

bool IsSha256Hex(std::string_view value) noexcept;

/// `kv_storage=` value: fp16 and fp32 keep their existing spelling, Q8_0 adds
/// its own.
[[nodiscard]] constexpr std::string_view QwenKvStorageName(
    hip::QwenKvCacheStorage storage) noexcept {
  switch (storage) {
    case hip::QwenKvCacheStorage::kQ8_0:
      return "q8_0";
    case hip::QwenKvCacheStorage::kFp32:
      return "fp32";
    case hip::QwenKvCacheStorage::kFp16:
      break;
  }
  return "fp16";
}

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

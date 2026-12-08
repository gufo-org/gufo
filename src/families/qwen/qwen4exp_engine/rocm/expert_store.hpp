#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_STORE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_STORE_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Manages Gufo's experimental routed-expert store for a qwen4exp model
/// (Qwen4-35B-A3B, Qwen3.8-Flash-Next): maps every trunk layer's gate, up and
/// down expert tensors directly from the open GGUF shards into a bounded
/// device cache, supports hit/miss overlapped execution, lookahead router
/// prefetching, dual-drive tails files, routing traces and histogram seeding.
class ExpertStore final {
public:
  ~ExpertStore();
  ExpertStore(const ExpertStore&) = delete;
  ExpertStore& operator=(const ExpertStore&) = delete;

  /// Creates the store from `weights` and its open trunk GGUF shard mappings.
  /// `trunk_shards` (and its file handles) must outlive the returned store.
  /// When `histogram_path` or `tails_path` names an existing file, it seeds
  /// the cache ranking or attaches split-read tails respectively.
  [[nodiscard]] static std::unique_ptr<ExpertStore> Create(
      const ModelWeights& weights,
      std::span<const core::GgufMappedRegion> trunk_shards,
      std::uint64_t cache_limit_bytes, std::uint32_t max_batch_tokens,
      std::string_view histogram_path = {}, std::string_view tails_path = {},
      std::string* error_msg = nullptr);

  /// The underlying Gufo expert store, for serving's
  /// TextRunnerExpertCacheClaim.
  [[nodiscard]] expert_stream::Store* Handle() const noexcept {
    return store_.get();
  }

  /// Sizes and fills the cache for non-serving callers (`gufo bench`,
  /// `gufo prompt`, `gufo chat`), leaving `headroom_bytes` free on the host.
  [[nodiscard]] bool FitAvailable(std::uint64_t headroom_bytes = 0) const;

  /// Prepares routed expert tables for `layer`, running `overlap` while cold
  /// miss experts stream from disk.
  [[nodiscard]] bool Prepare(
      std::uint32_t layer, const std::int32_t* routes, std::uint32_t n_tokens,
      const void* const** gate, const void* const** up,
      const void* const** down,
      bool (*overlap)(void*, const expert_stream::Overlap*) = nullptr,
      void* overlap_context = nullptr, hipEvent_t routes_ready = nullptr,
      hipStream_t stream = nullptr) const;

  /// Submits an asynchronous lookahead prediction for `layer` once `done`
  /// lands; `ids` resides in caller-owned pinned memory.
  [[nodiscard]] bool Predict(std::uint32_t layer, hipEvent_t done,
                             const std::int32_t* ids, std::uint32_t count,
                             bool wide) const;

  void Expect(std::uint32_t layer) const;
  void PredictFlush() const;
  [[nodiscard]] bool Tracing() const;
  void TracePrediction(std::uint32_t layer, std::uint32_t lead,
                       const std::int32_t* ids, std::uint32_t n_tokens,
                       std::uint32_t k) const;
  [[nodiscard]] expert_stream::Stats GetStats() const;
  void Log() const;

private:
  ExpertStore(std::unique_ptr<expert_stream::Store> store,
              std::uint64_t default_headroom_bytes);

  std::unique_ptr<expert_stream::Store> store_;
  std::uint64_t default_headroom_bytes_{0};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_STORE_HPP_

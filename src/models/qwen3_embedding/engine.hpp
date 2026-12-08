// Qwen3-Embedding engine: weights, device buffers and the packed forward pass.
// No Gufo dependency: it takes token ids and returns L2-normalised vectors.
// The backbone reuses the Qwen3-Reranker structure (same 28-layer Qwen3
// backbone); the head reads the last-token hidden state and L2-normalises it,
// per the checkpoint's 1_Pooling/config.json (last-token pooling) and the
// sentence-transformers Normalize module.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/models/qwen3_embedding/config.hpp"

namespace gufo::models::qwen3_embedding {

// The runner uses the defaults. Tests change them to check that every setting
// returns the same vectors, and to time the stages.
struct EngineOptions {
  // Tokens per forward; a longer sequence runs alone.
  int max_batch_tokens{49152};
  // Attention key slots per forward (2 KiB of K and 2 KiB of V each). Each
  // input holds its own copy of the keys it reads. The default holds a full
  // token batch of ordinary inputs; a sequence over it runs alone.
  int max_kv_slots{98384};
  // Exact: the last layer's Q, attention, O and FFN run only for each input's
  // last row.
  bool last_layer_trim{true};
  // Per-stage GPU timing (adds events; sums into Profile()).
  bool profile{false};
};

enum class Status { kOk, kCancelled, kInvalid, kFailed, kDeviceLost };

class Engine {
public:
  static std::unique_ptr<Engine> Create(const std::string& model_dir,
                                        const EngineOptions& opts,
                                        std::string* err);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Embeds each full token sequence and returns one L2-normalised 1024-dim
  // vector per sequence, in input order. The result for a sequence depends
  // only on its own tokens. `cancelled` is polled between layers.
  Status Embed(const std::vector<std::vector<std::int32_t>>& seqs,
               const std::function<bool()>& cancelled,
               std::vector<std::vector<float>>* out, std::string* err);

  [[nodiscard]] const ModelConfig& config() const;
  // Stage name -> accumulated ms (EngineOptions::profile). Cleared by
  // ResetProfile().
  [[nodiscard]] const std::map<std::string, double>& Profile() const;
  void ResetProfile();
  [[nodiscard]] std::size_t DeviceBytes() const;

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_embedding

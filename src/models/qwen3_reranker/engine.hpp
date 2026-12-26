// Qwen3-Reranker engine: weights, device buffers and the packed forward pass.
// No Gufo dependency: it takes token ids and returns fp32 margins.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/models/qwen3_reranker/config.hpp"

namespace gufo::hip {
class BufferSink;
}

namespace gufo::models::qwen3_reranker {

// The runner uses the defaults. The tests and the bench change them to check
// that every setting returns the same bits, and to time the stages.
struct EngineOptions {
  // Tokens per forward; a longer sequence runs alone.
  int max_batch_tokens{49152};
  // Attention key slots per forward (2 KiB of K and 2 KiB of V each). Every
  // pair holds its own copy of the keys it reads: a shared prefix runs once
  // but is copied into each pair's slots, so a long query beside many short
  // documents needs far more slots than tokens. The default holds a full
  // token batch of ordinary pairs; a sequence over it runs alone.
  int max_kv_slots{98304};
  // Exact: the last layer's Q, attention, O and FFN run only for each pair's
  // last row.
  bool last_layer_trim{true};
  // Per-stage GPU timing (adds events; sums into Profile()).
  bool profile{false};
  // Keep the fp32 final hidden row of every pair.
  bool dump_hidden{false};
  // Canonical tiling: every pair's query tiles are split at the pair's own
  // boundary (the token after the marker below), in every path, so a prefix
  // row runs the identical tile and WMMA sequence whether the prefix is shared
  // or recomputed per pair. Token ids of "<Document" and ">:" (Qwen3
  // tokenizer): the boundary is the index just past their first occurrence.
  std::vector<std::int32_t> boundary_marker{75692, 26818};
};

struct PairScore {
  float margin{0};  // l_yes - l_no, fp32
  float l_yes{0};
  float l_no{0};
};

enum class Status { kOk, kCancelled, kInvalid, kFailed, kDeviceLost };

class Engine {
public:
  static std::unique_ptr<Engine> Create(const std::string& model_dir,
                                        const EngineOptions& opts,
                                        std::string* err);
  // Adds the device memory Create() would take to `sink`, by the same walk but
  // without the device. False when the files cannot be loaded; Create() gives
  // the reason.
  static bool Count(const std::string& model_dir, gufo::hip::BufferSink& sink);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Scores each full token sequence (prompt prefix + body + suffix; the score
  // is read at the last token). The result for a sequence depends only on its
  // own tokens. `cancelled` is polled between layers.
  //
  // `shared_prefix` > 0 declares that the first `shared_prefix` tokens of every
  // sequence are identical (checked; kInvalid otherwise). The prefix then runs
  // once per micro-batch and its K/V are read by every pair; the result is
  // bit-identical to scoring each pair in full.
  Status Score(const std::vector<std::vector<std::int32_t>>& seqs,
               const std::function<bool()>& cancelled,
               std::vector<PairScore>* out, std::string* err,
               std::size_t shared_prefix = 0);

  // The pair's canonical boundary: the index just past the first boundary
  // marker in `ids`, 0 when absent. A shared prefix must
  // have exactly this length for every pair.
  [[nodiscard]] std::size_t Boundary(
      const std::vector<std::int32_t>& ids) const;

  [[nodiscard]] const ModelConfig& config() const;
  // Stage name -> accumulated ms (EngineOptions::profile). Cleared by
  // ResetProfile().
  [[nodiscard]] const std::map<std::string, double>& Profile() const;
  void ResetProfile();
  // fp32 final normed hidden rows of the last Score call
  // (EngineOptions::dump_hidden).
  [[nodiscard]] const std::vector<float>& HiddenRows() const;
  [[nodiscard]] std::size_t DeviceBytes() const;

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_reranker

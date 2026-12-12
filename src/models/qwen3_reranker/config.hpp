// Model configuration (host only; no GPU code).
#pragma once

#include <cstdint>
#include <string>

namespace gufo::core {
enum class GgmlType : std::uint16_t;
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::qwen3_reranker {

struct ModelConfig {
  int layers{28};
  int hidden{1024};
  int heads{16};
  int kv_heads{8};
  int head_dim{128};
  int inter{3072};
  int vocab{151669};
  float eps{1e-6F};
  double rope_theta{1e6};
  bool tied{true};
};

// File name of the served Q8_0 artifact inside a model directory: the pinned
// ggml-org GGUF (see extension.json and models.lock.json). A directory holds
// either this (quantized install set, tokenizer from the same GGUF) or the
// official BF16 model.safetensors plus the tokenizer files; holding both is
// an ambiguous-weights error (remove one side to serve the other).
inline constexpr char kQ8GgufFile[] = "qwen3-reranker-0.6b-q8_0.gguf";

// True when <dir> holds both model.safetensors and at least one .gguf file.
// Sets *err to the mixed-directory error (same text the loader throws).
bool MixedWeights(const std::string& dir, std::string* err);
// Lowercase GGML type label for logs and DescribeWeights ("q8_0", "f32",
// ...). Derived from the file's own tensor type, never a constant.
std::string GgmlTypeLabel(gufo::core::GgmlType type);
// True when the GGUF tensor `name` is the Q8_0-packed [rows, cols] linear the
// loader serves. On false, *err names the type the file actually holds, so a
// wider accepted set cannot leave the message stale.
bool CheckGgufQ8Linear(const gufo::core::GgufReader& reader,
                       const std::string& name, std::uint64_t rows,
                       std::uint64_t cols, std::string* err);
// Serving format for <dir>: "bf16" (model.safetensors) or the lowercase
// GGML type of the GGUF linears (today "q8_0", read from the file, not a
// constant). Mixed, missing and multi-gguf directories are errors
// with the loader texts. Shared with the probe and the engine so core and
// the extension agree.
bool DescribeWeights(const std::string& dir, std::string* format,
                     std::string* artifact, std::string* err);

// Reads <dir>/config.json when present, otherwise the single .gguf file in
// <dir> (quantized install set). Returns false with *err when neither
// carries the shape.
bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err);
// True when the config is a shape this engine runs (today:
// Qwen3-Reranker-0.6B).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

// The single .gguf file in <dir>. False when there is not exactly one.
// Shared with the probe: a quantized directory holds only the GGUF.
bool FindSingleGguf(const std::string& dir, std::string* path,
                    std::string* err);
// Shape from GGUF metadata (qwen3.block_count, embedding_length, ...; vocab
// from tokenizer.ggml.tokens).
bool ReadModelConfigFromGguf(const std::string& gguf_path, ModelConfig* cfg,
                             std::string* err);

}  // namespace gufo::models::qwen3_reranker

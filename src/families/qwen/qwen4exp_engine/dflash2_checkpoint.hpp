// A DFlash2 drafter's original checkpoint: the directory a SpecForge/SGLang
// training run publishes (config.json and one BF16 model.safetensors, as
// incoai's and RadixArk's Hugging Face repositories hold), read in place of a
// converted GGUF. Dflash2::Open quantizes its matrices on the device with
// llama.cpp's Q4_K_M rule (Dflash2MoreBits), so the drafter runs the bytes
// `llama-quantize ... Q4_K_M` writes for the converted BF16 GGUF.
#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/platform/mapped_file.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4exp {

/// One checkpoint tensor under its GGUF name (llama.cpp's DFlashModel names,
/// as the converters write them).
struct Dflash2CheckpointTensor {
  std::string name;        ///< GGUF name, such as "blk.0.attn_q.weight"
  std::string source;      ///< checkpoint name
  std::uint64_t rows = 0;  ///< 1 for vectors
  std::uint64_t cols = 0;  ///< values per row
  /// ggml type it becomes: 0 (F32), 12 (Q4_K) or 14 (Q6_K).
  int type = 0;
  const std::uint16_t* bf16 = nullptr;  ///< in the mapping
};

struct Dflash2Checkpoint {
  int layers = 0, embd = 0, heads = 0, kv_heads = 0, ff = 0, head_dim = 0;
  int block = 0, conv_kernel = 0, conv_group = 0, rank = 0, top_k = 0;
  int window = 0, vocab = 0, mask_token = 0;
  bool causal = false;
  float theta = 0, eps = 0;
  float softcap = 0;  ///< 0: none
  /// The target layers whose inputs follow the checkpoint's
  /// target_layer_ids (llama.cpp's +1, as `dflash.target_layers`).
  std::vector<std::int64_t> target_layers;
  std::vector<Dflash2CheckpointTensor> tensors;
  std::uint64_t bf16_bytes = 0;  ///< all tensors' payload
  platform::ReadOnlyMappedFile file;
  std::filesystem::path weights;

  /// `path`: the checkpoint directory, or its model.safetensors (with
  /// config.json beside it). Throws std::runtime_error.
  [[nodiscard]] static Dflash2Checkpoint Open(
      const std::filesystem::path& path);
  /// Whether `path` names a checkpoint rather than a GGUF.
  [[nodiscard]] static bool Is(const std::filesystem::path& path);
  [[nodiscard]] const Dflash2CheckpointTensor* Find(
      std::string_view name) const;
};

/// llama.cpp's Q4_K_M rule for a DFlash2 drafter (llama-quant.cpp,
/// use_more_bits): `attn_v` and `ffn_down` of layer i of n take Q6_K when
/// i < n / 8, i >= 7 n / 8 or (i - n / 8) % 3 == 2, every other matrix
/// Q4_K.
[[nodiscard]] bool Dflash2MoreBits(int layer, int layers);

/// Identity scheme of a checkpoint drafter: the SHA-256 of a length-framed
/// "dflash2-checkpoint-v1", config.json and model.safetensors.
inline constexpr std::string_view kDflash2CheckpointIdentityScheme =
    "dflash2-checkpoint-sha256-v1";
/// The content fingerprint (SHA-256 hex) of the drafter at `path`, a GGUF
/// (GgufIdentityHex: its digests are cached by file) or a checkpoint (hashed
/// in full, once per launch with a disk cache); `scheme` receives its
/// scheme. Throws std::runtime_error.
[[nodiscard]] std::string Dflash2ArtifactIdentity(
    const std::filesystem::path& path, std::string_view* scheme);

}  // namespace gufo::models::qwen4exp

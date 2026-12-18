// NemoChonk Nano 95B-A7B hyper-parameters, read from GGUF metadata
// (general.architecture "nemochonk") and checked against the one geometry this
// extension implements.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::nemochonk {

/// The mixer of a block: Gated DeltaProduct (recurrent) or sparse MQA.
enum class Mixer : std::uint8_t { kGdp, kMqa };
/// The feed-forward of a block: none, dense squared-ReLU FFN, or latent MoE.
enum class Ffn : std::uint8_t { kNone, kDense, kMoe };

struct BlockKind {
  Mixer mixer{Mixer::kGdp};
  Ffn ffn{Ffn::kNone};
};

struct Config {
  // Fixed geometry (checked by Read).
  static constexpr std::uint32_t kEmbd = 3072;
  static constexpr std::uint32_t kVocab = 262144;
  static constexpr std::uint32_t kStreams = 3;  // hyper-connection streams

  // Gated DeltaProduct.
  static constexpr std::uint32_t kGdpHeads = 24;
  static constexpr std::uint32_t kGdpKey = 128;
  static constexpr std::uint32_t kGdpValue = 64;
  static constexpr std::uint32_t kGdpSteps = 3;  // Householder sub-steps
  static constexpr std::uint32_t kGdpConv = 4;
  static constexpr std::uint32_t kGdpQ = kGdpHeads * kGdpKey;  // 3072
  static constexpr std::uint32_t kGdpK =
      kGdpSteps * kGdpHeads * kGdpKey;  // 9216
  static constexpr std::uint32_t kGdpV =
      kGdpSteps * kGdpHeads * kGdpValue;                                // 4608
  static constexpr std::uint32_t kGdpChannels = kGdpQ + kGdpK + kGdpV;  // 16896
  static constexpr std::uint32_t kGdpInner = kGdpHeads * kGdpValue;     // 1536
  static constexpr std::uint32_t kGdpBeta = kGdpSteps * kGdpHeads;      // 72

  // Sparse MQA.
  static constexpr std::uint32_t kHeads = 16;
  static constexpr std::uint32_t kHeadDim = 256;
  static constexpr std::uint32_t kQ = kHeads * kHeadDim;  // 4096
  static constexpr std::uint32_t kIdxHeads = 4;
  static constexpr std::uint32_t kIdxDim = 128;
  static constexpr std::uint32_t kIdxTopK = 2048;

  // FFNs.
  static constexpr std::uint32_t kDenseFf = 12288;
  static constexpr std::uint32_t kExperts = 512;
  static constexpr std::uint32_t kExpertsUsed = 10;
  static constexpr std::uint32_t kExpertFf = 4096;
  static constexpr std::uint32_t kLatent = 768;
  static constexpr float kReluClamp = 16.0f;

  std::uint32_t n_layers{0};  // trunk blocks (40)
  std::vector<BlockKind> blocks;
  std::uint32_t context_length{0};
  float rms_eps{1e-5f};
  float ln_eps{1e-6f};
  float expert_weights_scale{3.16f};

  [[nodiscard]] std::uint32_t CountMixer(Mixer m) const;
};

/// Reads and validates the trunk configuration. False and *error on any
/// mismatch with the implemented geometry.
[[nodiscard]] bool ReadConfig(const core::GgufReader& reader, Config* out,
                              std::string* error);

/// Validates an MTP sidecar GGUF (nextn_predict_layers 1, block n_layers is an
/// MQA + MoE block with the nextn tensors) against `trunk`.
[[nodiscard]] bool CheckMtpConfig(const core::GgufReader& reader,
                                  const Config& trunk, std::string* error);

}  // namespace gufo::models::nemochonk

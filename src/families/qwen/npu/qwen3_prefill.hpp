#pragma once

// A whole Qwen3 dense prefill (28 layers x 2048, 16 query / 8 KV heads of
// 128, SwiGLU 6144) in one NPU dispatch: the IRON design in
// src/families/qwen/npu/kernels/qwen3pre runs every GEMM, residual + RMSNorm,
// q/k norm + RoPE and causal attention on the NPU cores, for up to M rows per
// program (qwen3pre_<M>.xclbin, one per M). The host stages the input rows and
// reads back the K/V cache entries, for handing the sequence over to
// Qwen3Decoder.
//
// Several short prompts can share a dispatch.
//
// GEMMs run as bf16 x bfp16 (about 1% relative per product); the residual
// stream and activations are bf16.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "src/platform/npu/npu.hpp"

namespace gufo::npu {

class Qwen3Prefill {
public:
  static constexpr int kLayers = 28, kHidden = 2048, kHeads = 16, kKvHeads = 8,
                       kHeadDim = 128, kFfn = 6144;

  /// One layer's weights, row-major [out][in] bf16 bit patterns, and its norm
  /// weights in f32.
  struct Layer {
    const std::uint16_t *q, *k, *v, *o, *gate, *up, *down;
    const float *input_norm, *post_norm, *q_norm, *k_norm;
  };

  /// Loads every `dir`/qwen3pre_<M>.xclbin with its instruction stream and
  /// plan. Throws Error when there is none.
  static Qwen3Prefill Open(Device& device, const std::filesystem::path& dir);

  Qwen3Prefill();
  ~Qwen3Prefill();
  Qwen3Prefill(Qwen3Prefill&&) noexcept;
  Qwen3Prefill& operator=(Qwen3Prefill&&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept {
    return impl_ != nullptr;
  }

  /// Packs layer `l` (bfp16 of the bf16 weights, norm weights folded).
  void SetLayer(int l, const Layer& layer);
  /// RoPE frequencies theta^(-2i / 128).
  void SetRopeTheta(double theta);
  /// The most rows one Run takes.
  [[nodiscard]] int max_rows() const noexcept;

  /// A sequence's first `rows` rows x [rows][2048] (f32, the embeddings).
  struct Sequence {
    const float* x{};
    int rows{};
  };
  /// How many of the first sequences to run together, given their rows: one
  /// that exceeds kShared alone, else those that fit it. Larger runs take as
  /// long per row.
  static constexpr int kShared = 512;
  [[nodiscard]] static std::size_t Together(std::span<const int> rows) noexcept;
  /// The rows a run of sequences with these rows computes, which its time goes
  /// with: those of the smallest program that they fit.
  [[nodiscard]] int RunRows(std::span<const int> rows) const noexcept;
  /// Runs sequences side by side, each with the results it has alone in a run
  /// of the same size up to the last bits: a run pads them to its size.
  void Run(std::span<const Sequence> sequences);
  /// After Run: the cache entries of a layer's K/V head at positions [0, n) of
  /// sequence `s`, bf16 [n][k 128 | v 128], k after its norm and rotation.
  void Kv(std::size_t s, int layer, int head, int n,
          std::uint16_t* entries) const;
  /// After Run: the final hidden state [2048] of a sequence's row, before the
  /// final norm.
  void Hidden(std::size_t s, int row, float* out) const;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::npu

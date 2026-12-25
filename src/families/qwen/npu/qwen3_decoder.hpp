#pragma once

// Passes of up to 16 rows through a Qwen3 dense stack on the NPU: the 28
// layers (hidden 2048, 16 query and 8 KV heads of 128, SwiGLU 6144, per-head
// q/k RMSNorm, NeoX RoPE) of Qwen3-ASR's text decoder and Qwen3-TTS's talker,
// and the best of an output head of up to 152064 rows. The program is the IRON
// design in src/families/qwen/npu/kernels/qwen3dec: weights have 8 bits and a
// bf16 scale per 32 columns, activations are int16 with a power-of-two scale
// per 32 columns, the KV cache is bf16. A second copy of the weights in 3 bits
// drafts tokens for passes of the first to check.
//
// A pass streams every weight once, which takes nearly all of its time, so
// many rows cost about as much as one. A row's results do not depend on the
// rows beside it, bit for bit.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>

#include "src/families/qwen/npu/qwen3_cpu_draft.hpp"
#include "src/platform/npu/npu.hpp"

namespace gufo::npu {

class Qwen3Decoder {
public:
  static constexpr int kLayers = 28, kHidden = 2048, kHeads = 16, kKvHeads = 8,
                       kHeadDim = 128, kFfn = 6144;
  static constexpr int kMaxHeadRows = 152064;
  static constexpr int kRows = 16;      ///< rows of a pass; up to eight take
                                        ///< a little less
  static constexpr int kSequences = 8;  ///< with a KV cache each
  static constexpr int kMaxCapacity = 4096;  ///< positions of a sequence

  /// One layer's weights, row-major [out][in] bf16 bit patterns, and its norm
  /// weights in f32.
  struct Layer {
    const std::uint16_t *q, *k, *v, *o, *gate, *up, *down;
    const float *input_norm, *post_attention_norm, *q_norm, *k_norm;
  };

  struct Options {
    int head_rows{};  ///< of the output head; without one, passes give hidden
                      ///< states only
    bool draft{};     ///< hold draft weights too
    int capacity{kMaxCapacity};  ///< positions of each sequence's KV cache
    int sequences{1};            ///< up to kSequences, with a KV cache each
  };
  /// Rows of a pass: `count` positions of `sequence` from `pos` on, whose KV
  /// cache holds the positions before.
  struct Rows {
    int sequence{}, pos{}, count{1};
  };
  struct Pass {
    bool draft{};     ///< with the draft weights
    int head_rows{};  ///< consider only the first rows of the head
  };
  /// A row's two largest logits; an id is -1 when there is none.
  struct Top {
    int id{-1}, second_id{-1};
    float logit{-INFINITY}, second_logit{-INFINITY};
  };

  /// Loads `dir`/qwen3dec.xclbin, its dispatch library and layout.
  static Qwen3Decoder Open(Device& device, const std::filesystem::path& dir,
                           const Options& options);

  Qwen3Decoder();
  ~Qwen3Decoder();
  Qwen3Decoder(Qwen3Decoder&&) noexcept;
  Qwen3Decoder& operator=(Qwen3Decoder&&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept {
    return impl_ != nullptr;
  }

  /// Packs layer `l`.
  void SetLayer(int l, const Layer& layer);
  /// The output head ([head_rows][2048] bf16, which must outlive this) and the
  /// final norm, after the layers.
  void SetHead(const std::uint16_t* weights, const float* norm);
  /// RoPE frequencies theta^(-2i / 128).
  void SetRopeTheta(double theta);

  [[nodiscard]] int capacity() const noexcept;
  [[nodiscard]] int sequences() const noexcept;
  /// The sequences of a pass are of one group of this many, the first of them
  /// a multiple of it: all, unless the cache exceeds 2 GiB, then half.
  [[nodiscard]] int together() const;
  /// Moves the KV cache to one of another size, with the first `kept[q]`
  /// positions of each sequence q. Not while a drafter views the cache.
  void Resize(int sequences, int capacity, std::span<const int> kept);

  /// Writes `sequence`'s cache at positions [pos, pos + count), as a prefill
  /// computed it: `fill(layer, head, entries)`, called from several threads,
  /// sets a head's entries, bf16 [count][k 128 | v 128], k after its norm and
  /// rotation.
  void WriteKv(int sequence, int pos, int count,
               const std::function<void(int layer, int head,
                                        std::uint16_t* entries)>& fill);
  /// Copies the cache's positions [0, count), bf16
  /// [28 layers][8 heads][count][128]; Restore puts the first `count` of a
  /// copy of `held` positions back.
  void Save(int sequence, int count, std::uint16_t* k, std::uint16_t* v);
  void Restore(int sequence, int count, const std::uint16_t* k,
               const std::uint16_t* v, int held);

  /// Starts a pass over up to kRows rows (2048 f32 each, the embeddings), those
  /// of `parts` one after the other, by increasing sequence.
  void Start(const float* rows, std::span<const Rows> parts, const Pass& pass);
  /// Waits for the started pass. Its outputs are then readable.
  void Wait();
  /// The head finds each core's best rows with few bits; their logits are the
  /// exact weights'.
  [[nodiscard]] Top top(int row) const;
  /// `row`'s final hidden state, before the final norm.
  void Hidden(int row, float* out) const;

  /// For drafts on the CPU: with one, every pass leaves its K/V entries where
  /// the drafter reads them. After the weights.
  [[nodiscard]] Qwen3CpuDraft::View DraftView();
  /// The two best head rows of a drafter's result, by the exact weights.
  [[nodiscard]] Top Best(const Qwen3CpuDraft::Result& result) const;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::npu

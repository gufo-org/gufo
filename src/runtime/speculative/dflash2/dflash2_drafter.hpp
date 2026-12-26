// A DFlash2 drafter in llama.cpp's DFlash2 GGUF layout
// (general.architecture = dflash, with the conv/selector tensors), for a
// target whose token embeddings and LM head are Q8_0.
//
// Context: each committed token's target features (the hidden states the
// GGUF's dflash.target_layers name, concatenated in that order) become
// c = rms_norm(fc . f), and every layer keeps K = rope(k_norm(W_k c)),
// V = W_v c in a ring (all positions, or the last sliding_window when the
// GGUF sets one). A block [anchor, mask x (B - 1)] at positions pos..pos+B-1
// runs five layers (non-causal attention over the context and the block,
// each sublayer wrapped in a two-tap grouped dynamic convolution over the
// block rows), the target head scores its rows and the candidate selector
// walks the head's top 16 of each row with the predecessor/successor
// codebooks' transition scores. The drafter only proposes: the target checks
// every proposal exactly, so its arithmetic is not part of a model's
// numerical contract.
//
// Supported shapes (dflash2_drafter_shape.hpp): hidden 2304, 32/8 heads, FF
// 6912, block 8, 4 features (Inkling 2 Mini); hidden 2048, 16/4 heads, FF 6144,
// block 16, 5 features (LFM3). Weights: Q8_0, Q4_K or Q6_K.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

// The HIP stream type, declared as hip_runtime.h does (this header is also
// read by host-only code).
typedef struct ihipStream_t* hipStream_t;

namespace gufo::hip {
class CountingSink;
}  // namespace gufo::hip

namespace gufo::speculative {

class Dflash2Drafter {
public:
  /// Target tensors the drafter borrows (device pointers).
  struct Target {
    const void* token_embd;        // Q8_0 [vocab rows][hidden]
    const float* token_embd_norm;  // [hidden], or null: raw embedding rows
    const void* output;            // Q8_0 LM head
    int vocab;                     // text rows of the head
    /// The target's final logit softcap (0: none), for a GGUF without
    /// dflash.final_logit_softcapping.
    float softcap = 0.f;
  };
  static constexpr int kLayers = 5, kMaxLayers = 5;
  /// Per-session state (buffers declared with the session): per layer, F16
  /// rings of K and V rows [cap][kv_width()]. Context rows of positions
  /// [first, valid) are injected (after a restore the context starts again
  /// at the restored position, and drafts attend to what there is). f_pos is
  /// the last injected position (a restore checks it); `f` is unused (a
  /// model's cache layout may keep its place).
  ///
  /// `sink` pins the rows of positions [0, sink) at ring rows [0, sink) of
  /// every layer; later positions rotate in rows [sink, cap). Drafts attend
  /// to the pinned rows of positions [0, sink_valid) below the ring's oldest
  /// position as well (a full-attention drafter whose ring is smaller than
  /// the context keeps the sequence's start). Injection keeps sink_valid;
  /// a caller that resets or restores the context sets it (0 unless the
  /// pinned rows are restored too). 0 for a drafter with a sliding window.
  struct State {
    void* k[kMaxLayers] = {};
    void* v[kMaxLayers] = {};
    std::size_t cap[kMaxLayers] = {};  // rows (window layers: rings)
    bool window[kMaxLayers] = {};      // layer keeps a window (a ring)
    float* f = nullptr;
    std::size_t first = 0, valid = 0;
    std::size_t f_pos = static_cast<std::size_t>(-1);
    std::size_t sink = 0, sink_valid = 0;
  };
  /// Most proposals of any shape (block 16).
  static constexpr int kMaxDraft = 15;
  /// Most sessions of one ProposeBatch or InjectRows of any shape;
  /// max_sessions() is the drafter's own.
  static constexpr int kMaxSessions = 8;

  /// Rows [pos0, pos0 + n) enter st's context (Inject's bookkeeping): a gap
  /// restarts the ring's context at pos0, and the pinned rows stay valid up
  /// to the first position rewritten.
  static void Admit(State& st, std::size_t pos0, std::size_t n);
  /// The oldest ring position layer l's drafts at `pos` attend to: the ring
  /// holds the last cap - sink positions (the pinned ones besides).
  [[nodiscard]] static std::size_t RingFirst(const State& st, int layer,
                                             std::size_t pos);

  /// With `counter`, the weights and scratch are only requested from it: such
  /// a drafter has its shape, needs no uploaded target and must not be run.
  [[nodiscard]] static std::unique_ptr<Dflash2Drafter> Open(
      const std::string& path, const Target& target, std::string* error,
      ::gufo::hip::CountingSink* counter = nullptr);
  ~Dflash2Drafter();
  Dflash2Drafter(const Dflash2Drafter&) = delete;
  Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

  [[nodiscard]] std::size_t weight_bytes() const;
  [[nodiscard]] int hidden() const;
  /// Block rows: the anchor and max_draft() proposals.
  [[nodiscard]] int block() const;
  [[nodiscard]] int max_draft() const { return block() - 1; }
  /// Sessions of one ProposeBatch or InjectRows (64 block rows in all).
  [[nodiscard]] int max_sessions() const;
  /// Floats of one token's features ([features][hidden]).
  [[nodiscard]] std::size_t feature_floats() const;
  /// The target hidden states the features are, in order: llama.cpp's layer
  /// input indices (index i is the residual stream entering target layer i,
  /// the output of layer i - 1).
  [[nodiscard]] const std::vector<std::uint32_t>& target_layers() const;
  /// F16 values of one context K or V row.
  [[nodiscard]] int kv_width() const;
  /// Context rows a layer reads, or 0: every position.
  [[nodiscard]] std::size_t window() const;

  /// Injects the features [n][feature_floats()] of positions [pos0, pos0 +
  /// n). After a gap (pos0 > valid) the context restarts at pos0.
  void Inject(hipStream_t s, State& st, const float* feats, std::size_t pos0,
              int n);
  /// Inject for several sessions' rows (max_sessions() sessions) at once:
  /// every context weight is read once for all of them.
  struct Rows {
    State* st = nullptr;
    const float* feats = nullptr;  // [n][feature_floats()]
    std::size_t pos0 = 0;
    int n = 0;
  };
  void InjectRows(hipStream_t s, std::span<const Rows> rows);

  /// A model's dense GEMM for prefill injection: y [rows][m] = x [rows][k] .
  /// W^T, x F16, W Q8_0/Q4_K/Q6_K (ggml type). Begin(rows) precedes the
  /// GEMMs of a chunk of `rows` rows.
  class PrefillGemm {
  public:
    virtual ~PrefillGemm() = default;
    virtual void Begin(hipStream_t s, int rows) = 0;
    virtual void Gemm(hipStream_t s, int type, const void* w, int m, int k,
                      const _Float16* x, float* y) = 0;
  };
  /// Prefill injection: the features as F16 ([n][feature_floats()]) through
  /// the model's dense GEMMs (every row the same whatever the chunking;
  /// decode steps' rows take the int8 GEMVs). The engine provides the scratch
  /// (PrefillScratchFloats of its ubatch) and its GEMM before the first call.
  [[nodiscard]] std::size_t PrefillScratchFloats(int rows) const;
  void SetPrefillScratch(float* scratch, int rows, PrefillGemm* gemm);
  void InjectPrefill16(hipStream_t s, State& st, const _Float16* feats,
                       std::size_t pos0, int n);
  /// Whether Propose can run at `pos` (context present).
  [[nodiscard]] bool Ready(const State& st, std::size_t pos) const {
    return pos > 0 && st.valid == pos;
  }
  /// After proposal i (1-based) with the probabilities so far: whether to
  /// draft the next one.
  using More = std::function<bool(int, const float*)>;
  /// Coupled proposals for a request that samples with temperature only (the
  /// target sampler's linear draw): proposal i is drawn from the drafter's
  /// distribution with u[i - 1], the uniform the target's selection after
  /// proposal i - 1 will use. Null: greedy proposals.
  struct Coupled {
    float temperature = 1.f, min_p = 0.f;
    float u[kMaxDraft] = {};
  };
  /// Up to `n` (<= max_draft()) greedy proposals after `anchor` at `pos`,
  /// and optionally each one's draft probability (the softmax maximum over
  /// the proposal head). Returns how many were drafted.
  int Propose(hipStream_t s, State& st, std::int32_t anchor, std::size_t pos,
              int n, std::int32_t* out, float* confidence = nullptr,
              const More& more = {}, const Coupled* coupled = nullptr);
  /// Proposals of several sessions at once (up to max_sessions()): each
  /// request's drafts are those a lone Propose gives, and every weight row is
  /// read once for all of them.
  struct Request {
    State* st = nullptr;
    std::int32_t anchor = 0;
    std::size_t pos = 0;
    int n = 0;
    std::int32_t* out = nullptr;
    float* confidence = nullptr;
    const More* more = nullptr;
    const Coupled* coupled = nullptr;
    int done = 0;  // out: drafts written
  };
  void ProposeBatch(hipStream_t s, std::span<Request> requests);

  /// The implementation of one shape (dflash2_drafter.cpp).
  class Impl;

private:
  explicit Dflash2Drafter(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::speculative

// The DFlash2 drafters of the qwen4exp models (`--speculative dflash2
// --dflash-model PATH`): incoai's of Qwen3.8 Flash-Next, the Q4_K_M GGUF of
// incoai/Qwen3.8-Flash-Next-DFlash2-GGUF, and RadixArk's of Qwen4-35B-A3B,
// RadixArk/Qwen4-35B-A3B-Dflash2 converted by
// tools/models/qwen4_35b_a3b/convert_dflash2.py and quantized to Q4_K_M.
//
// Context: each committed token's five target features (Feature, at the
// GGUF's dflash.target_layers; Executor::DflashFeatures) become
// c = rms_norm(fc . f), and every drafter layer keeps K = rope(k_norm(W_k c))
// and V = W_v c in a ring of the last kWindow positions. A block [anchor,
// mask x 7] at positions pos..pos+7 runs five layers (attention over the
// context window and the block, non-causal or, with dflash.attention.causal,
// block-causal; each sublayer wrapped in a two-tap grouped dynamic
// convolution over the block rows), and the candidate selector walks the
// target head's top 16 of each row with the predecessor/successor codebooks'
// transition scores. The kernels are the Inkling 2 Mini drafter's (PR #1527)
// at each drafter's widths (rocm/dflash2_kernels.hpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

// The HIP stream and event types, declared as hip_runtime.h does (this header
// is also read by host-only code).
typedef struct ihipStream_t* hipStream_t;
typedef struct ihipEvent_t* hipEvent_t;

namespace gufo::core {
class GgufReader;
}
namespace gufo::hip {
class WeightUpload;
}

namespace gufo::hip {
class CountingSink;
}  // namespace gufo::hip

namespace gufo::models::qwen4exp {

class Dflash2 {
public:
  static constexpr int kLayers = 5, kMaxDraft = 7, kBlock = 8, kMaxSessions = 8,
                       kTopK = 16;
  /// Context positions a block row attends to (the trained window).
  static constexpr std::size_t kWindow = 2048;
  /// Ring rows per layer: the window plus the widest commit (a wide copy's
  /// rows land before the next proposal reads the window).
  static constexpr std::size_t kRingRows = kWindow + 64;

  /// What a target feature is: at each target layer, the mean of the four
  /// hyper-connection streams of the residual entering it (incoai's
  /// drafter), or the layer's mixed read, the hyper-connection mix its
  /// attention consumes (RadixArk's; the GGUF's dflash.target_feature
  /// "hc_mixed").
  enum class Feature { kStreamMean, kMixedRead };

  /// The target tensors the drafter shares (device pointers, rows of
  /// `width`, the target's hidden size and the drafter's): the token
  /// embedding as the trunk keeps it (BF16 or Q8_0) and the output head
  /// (Q6_K or Q8_0).
  struct Target {
    const void* token_embd = nullptr;
    const void* output = nullptr;
    bool embd_bf16 = false;
    bool head_q6k = false;
    int width = 0;
    int layers = 0;  ///< trunk layers: the target layers lie below
    int vocab = 0;
    /// The draft vocabulary's leading head rows (draft_vocab.hpp; 0: none):
    /// a subset Request scores them and its session's table.
    int prefix = 0;
    /// `output` becomes a planar head (qwen4exp_mmq_{q8_0p,q6_Kp}_convert)
    /// once Open returns: the drafter rescores its rows in that layout.
    bool output_planar = false;
    /// UseHeadSketch will follow: a count has its scratch instead of the
    /// rounded head.
    bool head_sketch = false;
  };
  /// Shortlists with the sketch of the target head (qwen4exp_mmq.h, all its
  /// rows) from now on, and frees the drafter's own rounded copy of it. Null:
  /// keeps that copy.
  void UseHeadSketch(const void* sketch);
  /// Rows of a session's draft vocabulary table.
  static constexpr std::size_t kTableRows = 1024;

  /// One session's context: the K/V rings of the five layers (F16
  /// [kRingRows][KV width], position p at row p % kRingRows), the encoded
  /// context rows they came from (F16 [kRingRows][width], the same rows; a
  /// cached window), and the committed positions they hold: [first, valid),
  /// of which the last kWindow count. `restore` receives a cached window;
  /// `pending` of its rows, ending at position `pending_end`, replace the
  /// context before the next use (Rebuild). `table`: the first
  /// `table_count` head rows of the session's draft vocabulary table
  /// (device; `host_table` stages them). `stored` completes after the
  /// context rows queued last (AwaitStored).
  struct State {
    std::array<_Float16*, kLayers> k{};
    std::array<_Float16*, kLayers> v{};
    _Float16* ctx = nullptr;
    _Float16* restore = nullptr;
    std::size_t first = 0, valid = 0;
    std::size_t pending = 0, pending_end = 0;
    std::int32_t* table = nullptr;
    std::int32_t* host_table = nullptr;
    std::size_t table_count = 0;
    void* memory = nullptr;
    hipEvent_t stored = nullptr;
    std::size_t width = 0;
    std::uint64_t graph_id = 0;
  };

  /// A cached context window (a continuation component): this header, then
  /// kWindow rows of encoded context (F16 [kWindow][width]), the first `rows`
  /// of them valid, ending at position `end`.
  struct WindowHeader {
    std::uint32_t magic = kWindowMagic;
    std::uint32_t rows = 0;
    std::uint64_t end = 0;
    std::array<std::uint8_t, 48> reserved{};
  };
  static constexpr std::uint32_t kWindowMagic = 0x32574644;  // "DFW2"
  /// A cached window's bytes at `width`.
  [[nodiscard]] static constexpr std::size_t WindowBytes(std::size_t width) {
    return sizeof(WindowHeader) + kWindow * width * sizeof(_Float16);
  }
  /// The window of a live context: its header and the (up to two) device
  /// ranges of its rows in the ring, oldest first.
  struct Window {
    WindowHeader header;
    std::array<const void*, 2> data{};
    std::array<std::size_t, 2> bytes{};
  };
  [[nodiscard]] static Window LiveWindow(const State& st) noexcept;
  /// Waits on the host until the context rows queued so far are written.
  /// Readers on other threads (cache captures) use it instead of
  /// synchronizing the stream the rows were queued on: another session may
  /// be recording a decode graph there, and a peer's operation on a
  /// capturing stream breaks that capture and can leave its streams
  /// capturing for good.
  static void AwaitStored(const State& st);

  /// A proposal request: up to `n` (<= kMaxDraft) drafts after `anchor`,
  /// the token at position `pos` (== st->valid). Greedy: the selector's
  /// argmax path; `sampled`: each draft is drawn from the selector's
  /// distribution over the 16 candidates (temperature, top-p, min-p) with
  /// the uniforms `u`, and the exact proposal (candidate ids and 2^24-unit
  /// masses, summing to 2^24) comes back for rejection sampling. `subset`:
  /// the candidates come from the draft vocabulary (Target::prefix and the
  /// session's table) instead of the whole head; a batch scores the whole
  /// head unless every request may take the subset (a sampled request shares
  /// a batch only with requests of its own `subset`). `top` is the
  /// drafter's probability of each position's best candidate, before the
  /// sampling controls (top-p leaves most positions a single candidate, sure
  /// or not) and before its draw: a sampled width may depend on it but not on
  /// `confidence` (the drawn token's), or the verified tokens stop following
  /// the target.
  struct Request {
    State* st = nullptr;
    std::int32_t anchor = 0;
    std::size_t pos = 0;
    int n = 0;
    bool sampled = false;
    bool subset = false;
    /// A grammar constrains the request: `ids` and `mass` are read back for
    /// greedy drafts too (Session::D2Constrain).
    bool constrained = false;
    float temperature = 1.f, top_p = 1.f, min_p = 0.f;
    std::array<float, kMaxDraft> u{};
    /// Independent uniforms for a draft the grammar refuses
    /// (FitDflash2Block).
    std::array<float, kMaxDraft> redraw{};
    // out
    std::array<std::int32_t, kMaxDraft> tokens{};
    std::array<float, kMaxDraft> confidence{};
    std::array<float, kMaxDraft> top{};
    std::array<std::array<std::int32_t, kTopK>, kMaxDraft> ids{};
    std::array<std::array<std::uint32_t, kTopK>, kMaxDraft> mass{};
  };

  ~Dflash2();
  Dflash2(const Dflash2&) = delete;
  Dflash2& operator=(const Dflash2&) = delete;

  /// Opens and uploads the drafter; `target` must outlive it. `path`: a
  /// DFlash2 GGUF (Q4_K and Q6_K matrices). With `counter`, the weights and
  /// scratch are only requested from it: such a drafter has its shape, needs no
  /// rows of the target and must not be run.
  [[nodiscard]] static std::unique_ptr<Dflash2> Open(
      const std::string& path, const Target& target, std::string* error,
      ::gufo::hip::CountingSink* counter = nullptr);

  /// The target layers the features are taken at (Executor option): the
  /// GGUF's dflash.target_layers, llama.cpp's convention (the layers whose
  /// inputs follow the checkpoint's target layers).
  [[nodiscard]] const std::array<std::uint32_t, 5>& TargetLayers()
      const noexcept {
    return target_layers_;
  }
  [[nodiscard]] Feature feature() const noexcept { return feature_; }
  /// The drafter's width (the target's hidden size), its features per
  /// committed row (F16) and a cached window's row and total bytes.
  [[nodiscard]] std::size_t Width() const noexcept { return width_; }
  [[nodiscard]] std::size_t FeatureValues() const noexcept {
    return target_layers_.size() * width_;
  }
  [[nodiscard]] std::size_t WindowRowBytes() const noexcept {
    return width_ * sizeof(_Float16);
  }
  [[nodiscard]] std::size_t WindowBytes() const noexcept {
    return WindowBytes(width_);
  }
  [[nodiscard]] std::size_t WeightBytes() const noexcept {
    return weight_bytes_;
  }
  /// Device bytes held, and pinned host bytes, without the sessions' States.
  [[nodiscard]] std::size_t HeldBytes() const noexcept;
  [[nodiscard]] std::size_t HostBytes() const noexcept;
  /// Device bytes of one session's State.
  [[nodiscard]] std::size_t StateBytes() const noexcept;
  [[nodiscard]] bool NewState(State* st, std::string* error) const;
  static void FreeState(State& st) noexcept;

  /// Whether a proposal at `pos` has its context.
  [[nodiscard]] static bool Ready(const State& st, std::size_t pos) noexcept {
    return pos > 0 && st.valid == pos;
  }
  /// The positions before `pos` stay; later rows are forgotten.
  static void Truncate(State& st, std::size_t pos) noexcept;
  /// The table's rows from `at` become `ids` (at + ids.size() <=
  /// kTableRows); the table then ends there.
  static void SetTable(hipStream_t s, State& st, std::size_t at,
                       std::span<const std::int32_t> ids);
  [[nodiscard]] bool HasSubset() const noexcept;

  /// Writes the context rows of committed positions [pos0, pos0 + n) from
  /// their features (F16 [n][FeatureValues()]).
  void Inject(hipStream_t s, State& st, const _Float16* feats, std::size_t pos0,
              int n);
  /// The encoded context rows of `n` feature rows (F16 [n][Width()] to
  /// `out`): a window cached at an in-pass checkpoint.
  void Encode(hipStream_t s, const _Float16* feats, int n, _Float16* out);
  /// Replaces the context with a restored window (State::pending rows of
  /// State::restore); a no-op without one.
  void Rebuild(hipStream_t s, State& st);
  /// One block per request (1..kMaxSessions), then waits for the stream.
  /// With a sampled request in the batch every request gets the drafts it
  /// gets alone, bit for bit (given the `subset` rule above).
  /// `queued` runs once the pass is queued, before the wait.
  void Propose(hipStream_t s, std::span<Request> req,
               const std::function<void()>& queued = {});

private:
  struct Impl;
  explicit Dflash2(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::size_t weight_bytes_ = 0;
  std::size_t width_ = 0;
  Feature feature_ = Feature::kStreamMean;
  std::array<std::uint32_t, 5> target_layers_{};
  /// The K/V rows of encoded context rows `c16` (F16 [n][Width()]) at
  /// positions [pos0, pos0 + n), and the rows themselves into the ring.
  void StoreContext(hipStream_t s, State& st, const _Float16* c16,
                    std::size_t pos0, int n, bool quantized);
};

}  // namespace gufo::models::qwen4exp

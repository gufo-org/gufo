// incoai's DFlash2 drafter of Qwen3.8 Flash-Next
// (`--speculative dflash2 --dflash-model PATH`), the Q4_K_M GGUF of
// incoai/Qwen3.8-Flash-Next-DFlash2-GGUF.
//
// Context: each committed token's five target features (the four-stream mean
// of the residual entering target layers 6, 16, 26, 36 and 46: the completed
// outputs of layers 5..45; Executor::DflashFeatures) become
// c = rms_norm(fc . f), and every drafter layer keeps K = rope(k_norm(W_k c))
// and V = W_v c in a ring of the last kWindow positions. A block [anchor,
// mask x 7] at positions pos..pos+7 runs five layers (non-causal attention
// over the context window and the block, each sublayer wrapped in a two-tap
// grouped dynamic convolution over the block rows), and the candidate
// selector walks the target head's top 16 of each row with the
// predecessor/successor codebooks' transition scores. The kernels are the
// Inkling 2 Mini drafter's (PR #1527) at Flash-Next's widths
// (kernels/rocm/dflash2.hpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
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

namespace gufo::models::qwen38_flash_next {

class Dflash2 {
public:
  static constexpr int kLayers = 5, kMaxDraft = 7, kBlock = 8, kMaxSessions = 8,
                       kTopK = 16;
  /// Context positions a block row attends to (the trained window).
  static constexpr std::size_t kWindow = 2048;
  /// Ring rows per layer: the window plus the widest commit (a wide copy's
  /// rows land before the next proposal reads the window).
  static constexpr std::size_t kRingRows = kWindow + 64;
  /// Features per committed row (F16).
  static constexpr std::size_t kFeatureValues = 5 * 2560;

  /// The target tensors the drafter shares (device pointers, Q8_0 rows).
  struct Target {
    const void* token_embd = nullptr;
    const void* output = nullptr;
    int vocab = 0;
    /// The draft vocabulary's leading head rows (draft_vocab.hpp; 0: none):
    /// a subset Request scores them and its session's table.
    int prefix = 0;
  };
  /// Rows of a session's draft vocabulary table.
  static constexpr std::size_t kTableRows = 1024;

  /// One session's context: the K/V rings of the five layers (F16
  /// [kRingRows][1024], position p at row p % kRingRows), the encoded
  /// context rows they came from (F16 [kRingRows][2560], the same rows; a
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
  };

  /// A cached context window (a continuation component): this header, then
  /// kWindow rows of encoded context (F16 [kWindow][2560]), the first `rows`
  /// of them valid, ending at position `end`.
  struct WindowHeader {
    std::uint32_t magic = kWindowMagic;
    std::uint32_t rows = 0;
    std::uint64_t end = 0;
    std::array<std::uint8_t, 48> reserved{};
  };
  static constexpr std::uint32_t kWindowMagic = 0x32574644;  // "DFW2"
  static constexpr std::size_t kWindowRowBytes = 2560 * sizeof(_Float16);
  static constexpr std::size_t kWindowBytes =
      sizeof(WindowHeader) + kWindow * kWindowRowBytes;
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
  /// head unless every request may take the subset. `top` is each
  /// position's largest candidate probability, fixed before its draw: a
  /// sampled width may depend on it but not on `confidence` (the drawn
  /// token's), or the verified tokens stop following the target.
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

  /// Opens and uploads the drafter; `target` must outlive it.
  [[nodiscard]] static std::unique_ptr<Dflash2> Open(const std::string& path,
                                                     const Target& target,
                                                     std::string* error);

  /// The target layers whose inputs are the features (Executor option).
  [[nodiscard]] static constexpr std::array<std::uint32_t, 5> TargetLayers() {
    return {6, 16, 26, 36, 46};
  }
  [[nodiscard]] std::size_t WeightBytes() const noexcept {
    return weight_bytes_;
  }
  /// Device bytes of one session's State.
  [[nodiscard]] static std::size_t StateBytes() noexcept;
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
  /// their features (F16 [n][kFeatureValues]).
  void Inject(hipStream_t s, State& st, const _Float16* feats, std::size_t pos0,
              int n);
  /// The encoded context rows of `n` feature rows (F16 [n][2560] to `out`):
  /// a window cached at an in-pass checkpoint.
  void Encode(hipStream_t s, const _Float16* feats, int n, _Float16* out);
  /// Replaces the context with a restored window (State::pending rows of
  /// State::restore); a no-op without one.
  void Rebuild(hipStream_t s, State& st);
  /// One block per request (1..kMaxSessions), then waits for the stream.
  void Propose(hipStream_t s, std::span<Request> req);

private:
  struct Impl;
  explicit Dflash2(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::size_t weight_bytes_ = 0;
  /// The K/V rows of encoded context rows `c16` (F16 [n][2560]) at
  /// positions [pos0, pos0 + n), and the rows themselves into the ring.
  void StoreContext(hipStream_t s, State& st, const _Float16* c16,
                    std::size_t pos0, int n, bool quantized);
};

}  // namespace gufo::models::qwen38_flash_next

#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_INTERNAL_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_INTERNAL_HPP_

// What executor.cpp, executor_layers.cpp and executor_passes.cpp share: the
// executor's private helpers, tuning constants and snapshot storage types.
// Private to the executor; include it only from those units.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/snapshot_transfer.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/platform/pages.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace gufo::models::qwen4exp::rocm {
namespace executor_detail {

using core::GgmlType;

// Rows past the frontier that must be backed now: tile-rounded attention
// reads and the next steps' writes.
inline constexpr std::size_t kKvTileRows = 2048;
// Rows the pool thread maps further ahead, off the scheduler thread: a
// prefill pass and more, so a writer normally finds its pages mapped.
inline constexpr std::size_t kKvAheadRows = 8192;

inline void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

inline bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  if (error_msg != nullptr)
    AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hip::AllocateDevice(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "allocation of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

inline WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported qwen4exp matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
inline constexpr std::uint32_t kVecBatch = 8;
static_assert(kScreenRows <= kVecBatch);
/// Prompt rows per SelectBlocksDeep launch: its sweep reads every key once
/// per launch, its scratch holds kSelectDeepCandidates blocks per row.
inline constexpr std::uint32_t kSelectDeepRows = 1024;
/// Rows of a decode batch's fused HC mixer (HcMixQ8Fused's widest launch).
inline constexpr std::uint32_t kFusedMixerRows = 12;
/// Rows per draft projection launch, not the number of sessions.
inline constexpr std::uint32_t kDraftHeadRows = 8;
// Keep prompt arithmetic independent of chunk width: every prefill pass, even
// a resumed tail of a few rows, keeps the BF16 residual and the paired routed
// expert tiles, so splitting a prompt at any row gives the rows of one whole
// pass. Decode and verification batches keep their single-token arithmetic.
// A scoped, per-thread policy also lets the output head retain its existing
// logits-row arithmetic.
inline thread_local bool prefill_phase = false;
struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
inline bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
inline bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > 4 * kVecBatch;
}
/// Prefill passes wider than a vector batch take the fused projections: they
/// round like the separate projections and win from 9 rows up, while a
/// shorter pass (a resumed tail) reads Q8_0 weights faster through the
/// separate ones.
inline bool WideProjections(std::uint32_t rows) {
  return prefill_phase && rows > kVecBatch;
}

/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout.
inline bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
inline constexpr std::uint32_t kAttnSplits = 8;
/// A BF16 projection with a 12.25-bit copy (DeviceTensor::c12) is read from
/// the copy: fewer bytes per tile, the same F16 values and results.
[[nodiscard]] inline DenseWeights WeightsOf(const DeviceTensor& w) noexcept {
  if (!w.f16_projection)
    return DenseWeights::kQ8_0;
  return w.c12 != nullptr ? DenseWeights::kC12 : DenseWeights::kF16;
}
/// The weight rows WeightsOf(w) names.
[[nodiscard]] inline const void* DenseRowsOf(const DeviceTensor& w) noexcept {
  return WeightsOf(w) == DenseWeights::kC12 ? w.c12 : w.data;
}

/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
inline constexpr std::uint32_t kDenseF16MinRows = 2048;
inline constexpr std::uint32_t kDenseF16MaxCols = 2560;

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
inline constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
inline constexpr std::uint32_t kRoutedTileRowsWide = 48;

inline std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  return slots >= static_cast<std::size_t>(16) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}

/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
inline std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}

/// Address space reserved per row of the widest pass for its scratch set
/// (about 0.35 MiB per row today, plus 2 MiB alignment per buffer).
inline constexpr std::size_t kArenaRowBytesBound = std::size_t{1} << 20;
/// Rows between the widths of the wide scratch sets. Creating pages costs
/// the driver about 11 ms per GiB, and a step of rows about 0.28 GiB: a pass
/// maps at most a step more than its rows need.
inline constexpr std::uint32_t kWideSetStep = 1024;

// Decode weight prefetch (Executor::Prefetch), ROCm 10.1: 12 MiB of each
// attention output projection beside the input projection
// (PrefetchOutputEarly) or the recurrence or attention that follows it; the
// next attention mixer's down projection after the MoE; and 4 MiB of the input
// projection during its mixer. 6 MiB or more of it, the FFN mixer's projections
// and the shared expert's down projection measured no better; its gate and up
// projections are read beside the router (Moe). Passes of two to eight rows
// take 8 MiB of the input and, beside the recurrence, 4 MiB of the output
// projection, or 12 MiB of one with a compact BF16 copy.
inline constexpr std::size_t kPrefetchOutputBytes = std::size_t{12} << 20;
inline constexpr std::size_t kPrefetchMixerBytes = std::size_t{4} << 20;
inline constexpr std::size_t kPrefetchInputBytes = std::size_t{4} << 20;
inline constexpr std::size_t kPrefetchRowsInputBytes = std::size_t{8} << 20;
inline constexpr std::size_t kPrefetchRowsOutputBytes = std::size_t{4} << 20;
/// Of a draft's attention input projection, beside its embedding and hidden
/// projections and first mixer, and of its head's sketch, beside the head's
/// mixer. 6 and 10 MiB save less, 18 and 24 the same.
inline constexpr std::size_t kPrefetchDraftBytes = std::size_t{16} << 20;
inline constexpr std::size_t kStepPrefetchMixerBytes = std::size_t{8} << 20;
/// Head of the next projection that a fused decode mixer's idle blocks load
/// into the cache once its down tiles are done (HcFusedMix::next).
/// 512 KiB and 2 MiB measured the same, 3 MiB slower.
inline constexpr std::size_t kMixNextBytes = std::size_t{1} << 20;
/// Draft head rows whose sketch logit lies within this margin of the
/// largest get their exact logit (DraftLogits). Over 3,500 real greedy
/// drafts (code, prose, Italian, JSON, reasoning, depth 4,096) the exact
/// argmax lay at most 5.9 below the largest sketch logit; a row outside the
/// margin only changes a draft, never verified text. Sampled drafts are drawn
/// from the same logits, which verification corrects for.
inline constexpr float kDraftSketchMargin = 10.0F;
/// Most routed slots HcMixQ8Fused sums as the MoE epilogue (kFusedMoeSlots).
inline constexpr std::uint32_t kFusedMoeEpilogueSlots = 16;
std::size_t WeightBytes(const DeviceTensor& w);
std::size_t DecodeWeightBytes(const DeviceTensor& w);
/// Whether the launches read `w` as Q8_0 blocks in the file's layout.
bool StoredQ8(const DeviceTensor& w);
/// Bytes of one of a routed projection's experts.
std::size_t ExpertBytes(const DeviceTensor& w);
/// The bytes a pass of `n_tokens` decode rows reads of a dense weight.
std::pair<const void*, std::size_t> DecodeWeights(const DeviceTensor& w,
                                                  std::uint32_t n_tokens);

/// Memory a wide pass needs beyond its scratch set: its own K/V, indexer
/// and checkpoint pages.
inline constexpr std::size_t kWidePassSpare = std::size_t{1} << 30;

inline std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                                     std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

inline void PopulateSnapshotPrefix(std::uint8_t* data, std::uint64_t bytes,
                                   std::uint64_t worker_limit = 4) {
  platform::PopulateWritablePages(data, static_cast<std::size_t>(bytes),
                                  static_cast<std::size_t>(worker_limit));
}

inline constexpr std::uint64_t kSnapshotReuseBytes = 8ULL << 20;
// Device memory kept free beyond the executor's own lazy scratch, for the
// runtime and driver. Snapshot storage never grows into it.
inline constexpr std::uint64_t kSnapshotDeviceSlackBytes = 512ULL << 20;

/// Snapshot storage would leave too little device memory. Callers keep the
/// checkpoint in its host payload instead; the request continues.
class SnapshotDeviceExhausted : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
inline int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                          std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
inline const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace executor_detail
using namespace executor_detail;  // NOLINT(google-build-using-namespace)

// Legacy hipFree synchronizes unrelated inference streams. Pool allocations
// have stream-ordered release, so evicting a checkpoint cannot stall a peer.
// Every transfer finishes before dropping its last storage reference.
class SnapshotAllocator
    : public std::enable_shared_from_this<SnapshotAllocator> {
public:
  // Every capture freezes the same mutable state size. Keep this many released
  // blocks of it committed for the next captures: ROCm commits pool pages on
  // each allocation (about 25 GB/s here), and an allocation also stalls other
  // HIP calls, so a background refill would land in a peer's decode instead.
  static constexpr std::size_t kSpareBlocks = 2;

  /// `reserve` is the device memory every commit leaves free.
  explicit SnapshotAllocator(std::uint64_t reserve) : reserve_(reserve) {
    hipMemPoolProps properties{};
    properties.allocType = hipMemAllocationTypePinned;
    properties.handleTypes = hipMemHandleTypeNone;
    properties.location.type = hipMemLocationTypeDevice;
    CheckStatus(hipGetDevice(&properties.location.id), "snapshot pool device");
    CheckStatus(hipMemPoolCreate(&pool_, &properties), "snapshot pool");
    const auto created =
        hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (created != hipSuccess) {
      (void)hipMemPoolDestroy(pool_);
      CheckStatus(created, "snapshot allocator stream");
    }
  }
  ~SnapshotAllocator() {
    for (void* spare : spares_)
      (void)hipFree(spare);
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    for (hipStream_t stream : free_streams_)
      (void)hipStreamDestroy(stream);
    (void)hipMemPoolDestroy(pool_);
  }
  std::shared_ptr<void> Allocate(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes), bytes);
  }
  /// Allocates storage the reserve already counts (the checkpoint arena): it
  /// needs the reserve free only beyond its own bytes.
  std::shared_ptr<void> AllocateReserved(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes, bytes), bytes);
  }
  /// Allocates the recurring mutable-state size, from a released block when
  /// one is kept.
  std::shared_ptr<void> AllocateSpare(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (spare_bytes_ != bytes) {
      for (void* spare : spares_)
        (void)hipFree(spare);
      spares_.clear();
      spare_bytes_ = bytes;
    }
    if (spares_.empty())
      return Own(Commit(bytes), bytes);
    void* data = spares_.back();
    spares_.pop_back();
    return Own(data, bytes);
  }
  /// Bytes the spare blocks may hold, for scratch accounting.
  [[nodiscard]] static std::uint64_t SpareBytes(std::uint64_t block) {
    return kSpareBlocks * block;
  }
  /// Whether committing `bytes` keeps the reserve free. The snapshot budget
  /// counts host payloads, but on an APU the device limit can be lower than
  /// host RAM. ROCm 7.2's VM pool corrupts its heap when a page commit
  /// fails, so storage is never requested beyond the device headroom.
  [[nodiscard]] bool Fits(std::uint64_t bytes,
                          std::uint64_t reserved = 0) const {
    std::size_t free = 0;
    std::size_t total = 0;
    if (mem::MemGetInfo(&free, &total) != hipSuccess)
      return false;
    return free >= bytes && free - bytes + reserved >= reserve_;
  }
  /// A transfer on a stream of its own, reused across transfers: creating a
  /// stream can stall for milliseconds, and a shared stream would make a
  /// capture wait for a peer's bulk materialization.
  [[nodiscard]] std::unique_ptr<gufo::hip::SnapshotTransfer> Transfer() {
    hipStream_t stream = nullptr;
    {
      std::lock_guard lock(streams_mutex_);
      if (!free_streams_.empty()) {
        stream = free_streams_.back();
        free_streams_.pop_back();
      }
    }
    if (stream == nullptr)
      CheckStatus(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                  "snapshot transfer stream");
    return std::make_unique<gufo::hip::SnapshotTransfer>(
        stream, [owner = shared_from_this()](hipStream_t done) {
          std::lock_guard lock(owner->streams_mutex_);
          owner->free_streams_.push_back(done);
        });
  }

private:
  static void CheckStatus(hipError_t error, const char* operation) {
    if (error != hipSuccess)
      throw std::runtime_error(std::string(operation) + ": " +
                               hipGetErrorString(error));
  }
  void* Commit(std::uint64_t bytes, std::uint64_t reserved = 0) {
    if (!Fits(bytes, reserved))
      throw SnapshotDeviceExhausted("snapshot storage exceeds device headroom");
    void* data = nullptr;
    CheckStatus(hipMallocFromPoolAsync(&data, bytes, pool_, stream_),
                "snapshot allocate");
    const auto ready = hipStreamSynchronize(stream_);
    if (ready != hipSuccess) {
      (void)hipFree(data);
      (void)hipStreamSynchronize(stream_);
      CheckStatus(ready, "snapshot allocation ready");
    }
    return data;
  }
  std::shared_ptr<void> Own(void* data, std::uint64_t bytes) {
    return {data, [owner = shared_from_this(), bytes](void* pointer) {
              owner->Release(pointer, bytes);
            }};
  }
  void Release(void* pointer, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (bytes == spare_bytes_ && spares_.size() < kSpareBlocks) {
      spares_.push_back(pointer);
      return;
    }
    // In ROCm, hipFree recognizes pool allocations and bypasses SyncAllStreams.
    // Unlike hipFreeAsync, it also permits a peer blocking-stream capture.
    (void)hipFree(pointer);
    // Keep physical memory bounded by retained checkpoints and the spares,
    // including when their source session has already been destroyed.
    (void)hipStreamSynchronize(stream_);
  }
  std::uint64_t reserve_;
  std::mutex mutex_;
  std::vector<void*> spares_;
  std::uint64_t spare_bytes_{0};
  hipStream_t stream_{nullptr};
  std::mutex streams_mutex_;
  std::vector<hipStream_t> free_streams_;
  hipMemPool_t pool_{nullptr};
};

// Provenance describes rows actually copied by a restore, rather than token
// equality: different prefill shapes can produce different KV for the same
// tokens. A branch shares its parent's rows only below its restored frontier.
// These nodes retain metadata alone, never snapshot payloads or device storage.
struct SnapshotLineage {
  using Rows = std::array<std::uint32_t, 4>;
  std::shared_ptr<const SnapshotLineage> parent;
  Rows prefix{};
  std::size_t depth = 0;
  explicit SnapshotLineage(
      std::shared_ptr<const SnapshotLineage> source = nullptr, Rows rows = {})
      : parent(std::move(source)),
        prefix(rows),
        depth(parent ? parent->depth + 1 : 0) {}

  static Rows Common(std::shared_ptr<const SnapshotLineage> left,
                     std::shared_ptr<const SnapshotLineage> right,
                     Rows bounds) {
    const auto ascend = [&](auto& node) {
      for (std::size_t i = 0; i < bounds.size(); ++i)
        bounds[i] = std::min(bounds[i], node->prefix[i]);
      node = node->parent;
    };
    if (!left || !right)
      return {};
    while (left->depth > right->depth)
      ascend(left);
    while (right->depth > left->depth)
      ascend(right);
    while (left != right) {
      if (!left->parent || !right->parent)
        return {};
      ascend(left);
      ascend(right);
    }
    return bounds;
  }
};

struct SnapshotBlock {
  SnapshotBlock(const std::shared_ptr<SnapshotAllocator>& allocator,
                std::uint64_t bytes)
      : storage(allocator->Allocate(bytes)), capacity(bytes) {}
  std::shared_ptr<void> storage;
  std::uint64_t capacity;
  std::atomic<std::uint32_t> chunks{0};
  std::uint64_t used = 0;
};
struct SnapshotChunk {
  std::shared_ptr<SnapshotBlock> block;
  std::uint8_t* device;
  ~SnapshotChunk() { --block->chunks; }
};
struct SnapshotRegistry {
  explicit SnapshotRegistry(std::shared_ptr<SnapshotAllocator> allocator)
      : allocator(std::move(allocator)) {}
  std::shared_ptr<SnapshotAllocator> allocator;
  std::mutex mutex;
  std::vector<std::weak_ptr<SnapshotState>> pending;
  std::vector<std::weak_ptr<SnapshotBlock>> reserve;
  std::exception_ptr failure;
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks);
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_INTERNAL_HPP_

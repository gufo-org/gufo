// Component layout of a NemoChonk session for Gufo's component cache.
//
// Rows: each sparse-MQA trunk block keeps, per position, a K row and a V row
// (f16, one 256-wide head: 512 bytes each) and an indexer key row (f16, 128
// wide: 256 bytes): append rows over the whole context, in demand-mapped
// regions at fixed addresses, so checkpoints may share their pages.
// Private state, valid only at its exact boundary: the 64-byte metadata, the
// logits of the last token, and per Gated DeltaProduct trunk block its
// recurrent state (f32 [24][64][128]) and its convolution history (f32
// [3][16896]).
//
// Component ids are 1 + the index in components(): metadata, logits, then the
// trunk blocks in order (GDP: state, conv; MQA: K, V, indexer key). With the
// MTP head, its K, V and indexer-key rows and the trunk hidden it reads next
// (h_last) follow the trunk, so the trunk's ids never move. MTP row p reads
// the token at p + 1: a session at position n holds n - 1 of them (their
// frontier is n - 1), and h_last is the trunk hidden of position n - 1.
//
// Host-side arithmetic only (no HIP): SessionStateAccess (state_layout.cpp)
// is the single place that knows how a Session holds its buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <span>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace gufo::hip {
class TransferStream;
}

namespace gufo::models::nemochonk {

class Session;

inline constexpr std::uint32_t kStateLayoutVersion = 2;
inline constexpr std::size_t kKvRowBytes = Config::kHeadDim * 2;  // f16
inline constexpr std::size_t kIdxRowBytes = Config::kIdxDim * 2;  // f16
inline constexpr std::size_t kGdpStateBytes =
    std::size_t{Config::kGdpHeads} * Config::kGdpValue * Config::kGdpKey * 4;
inline constexpr std::size_t kGdpConvBytes =
    std::size_t{Config::kGdpConv - 1} * Config::kGdpChannels * 4;
inline constexpr std::size_t kLogitsBytes = std::size_t{Config::kVocab} * 4;
inline constexpr std::size_t kHiddenBytes = std::size_t{Config::kEmbd} * 4;
inline constexpr cache::Rows kRowsPerChunk = 256;
inline constexpr std::size_t kMetaBytes = 64;

enum class Part : std::uint8_t {
  kMeta,
  kLogits,
  kGdpState,
  kGdpConv,
  kKey,
  kValue,
  kIndexKey,
  kMtpKey,
  kMtpValue,
  kMtpIndexKey,
  kMtpHidden,
};

struct StateComponent {
  cache::ComponentDescriptor descriptor;
  Part part;
  /// Trunk block (kGdp*, kKey, kValue, kIndexKey).
  std::uint32_t block{0};
  /// Index of the block among the MQA blocks (row parts).
  std::uint32_t mqa{0};
};

/// The private metadata component. Fixed layout, little endian on the
/// supported hosts.
struct StateMeta {
  static constexpr std::uint32_t kVersion = 1;
  std::uint32_t version{kVersion};
  std::uint32_t layout_version{kStateLayoutVersion};
  std::uint64_t position{0};
  std::uint32_t logits_valid{0};
  std::uint32_t mqa_blocks{0};
  std::uint32_t gdp_blocks{0};
  std::uint32_t mtp{0};  // the MTP components follow the trunk
  std::uint8_t reserved[32]{};
};
static_assert(sizeof(StateMeta) == kMetaBytes);

class StateLayout {
public:
  StateLayout(const Config& config, bool mtp);
  [[nodiscard]] bool mtp() const { return mtp_; }

  [[nodiscard]] std::span<const StateComponent> components() const {
    return components_;
  }
  [[nodiscard]] const StateComponent& Component(cache::ComponentId id) const;
  [[nodiscard]] std::uint32_t mqa_blocks() const { return mqa_blocks_; }
  [[nodiscard]] std::uint32_t gdp_blocks() const { return gdp_blocks_; }

  /// The frontier of every component for a session at `position` tokens.
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::size_t position) const;
  /// What a restore to `position` writes into a component: rows [0,
  /// position), or the whole private state.
  [[nodiscard]] static std::pair<cache::Rows, cache::Rows> RestoreRange(
      const cache::ComponentDescriptor& d, cache::Rows position);
  /// Pinned backing classes for a RAM cache of `ram_bytes` (one class of 64
  /// KiB pages).
  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const;
  [[nodiscard]] std::size_t PrivateBytes() const;
  [[nodiscard]] std::size_t RowBytesPerToken() const;

private:
  std::vector<StateComponent> components_;
  std::uint32_t mqa_blocks_{0}, gdp_blocks_{0};
  bool mtp_{false};
};

/// The only code that touches a Session's buffers for the cache: row ranges,
/// recurrent state, logits and the frontier. Takes no engine lock: the cache
/// adapter serializes what must not overlap the engine (cache_adapter.cpp).
/// With a transfer lease, copies are queued on it and settle with its
/// completion; without one they run on the null stream and are waited for.
class SessionStateAccess {
public:
  [[nodiscard]] static std::size_t Position(const Session&);
  static void RowsOut(const Session&, const StateComponent&, cache::Rows first,
                      cache::Rows end, std::byte* dst,
                      hip::TransferStream* transfer);
  static void RowsIn(Session&, const StateComponent&, cache::Rows first,
                     cache::Rows end, const std::byte* src,
                     hip::TransferStream* transfer);
  /// Device bytes of rows [first, end) (fixed addresses, never wrapped).
  [[nodiscard]] static std::span<const std::byte> RowsView(
      const Session&, const StateComponent&, cache::Rows first,
      cache::Rows end);
  /// `n` bytes at byte `inner` of a device-held private component (logits,
  /// GDP state or conv history).
  static void PrivateOut(const Session&, const StateComponent&,
                         std::size_t inner, std::size_t n, std::byte* dst,
                         hip::TransferStream* transfer);
  /// `n` device bytes at `src` (an in-pass checkpoint's copy) to the host.
  static void DeviceOut(const std::byte* src, std::size_t n, std::byte* dst,
                        hip::TransferStream* transfer);
  static void PrivateIn(Session&, const StateComponent&, std::size_t inner,
                        std::size_t n, const std::byte* src,
                        hip::TransferStream* transfer);
  /// Before a restore of `rows` rows: pages others share become private,
  /// rows [0, rows) are backed. On the engine's thread rule (no launch in
  /// flight that uses the regions).
  static void PrepareRestore(Session&, std::size_t rows);
  /// Clears the recurrent state and conv histories (an empty session) on
  /// `stream` and waits for it.
  static void ResetRecurrent(Session&, void* stream);
  static void SetPosition(Session&, std::size_t position);
};

}  // namespace gufo::models::nemochonk

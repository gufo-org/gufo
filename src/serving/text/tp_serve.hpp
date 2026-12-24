#ifndef GUFO_SERVER_TP_SERVE_HPP_
#define GUFO_SERVER_TP_SERVE_HPP_

// `gufo serve llm --tp-world-size 2`: pairs the two ranks of a TP=2 pair
// before either loads its model (Linux only, like the TP=2 link).

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/ext/text_tp.hpp"
#include "src/runtime/cache/tp_peer_store.hpp"
#include "src/runtime/distributed/rdma_cable.hpp"
#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"
#include "src/serving/text/tp_link.hpp"

namespace gufo::server {

/// The pair's bounds, nested so they never race when a supervisor restarts
/// a rank: a stopping rank 1 finishes its store's writes within the flush
/// bound; a restarted rank 1 waits longer than that for the store's
/// directory before it pairs; rank 0 waits longer still for rank 1 to pair.
/// Each rank then waits for the other's model load. The hosts' disks need not
/// match: a cold Q8_0 load, hashing included, took 19 minutes on a slow one.
/// Keepalive reports a peer that died sooner; this bounds one that hangs.
inline constexpr std::chrono::minutes kTpPeerStoreFlushBound{10};
inline constexpr std::chrono::minutes kTpPeerStoreLockWait{11};
inline constexpr std::chrono::minutes kTpPairTimeout{12};
inline constexpr std::chrono::minutes kTpLoadTimeout{60};
static_assert(kTpPeerStoreFlushBound < kTpPeerStoreLockWait &&
              kTpPeerStoreLockWait < kTpPairTimeout);

/// The `--tp-*` options of `gufo serve llm`.
struct TpServeOptions {
  /// `--tp-world-size`; the launch allows only 2 (gufo-text-launch).
  std::uint32_t world_size{2};
  std::uint32_t rank{0};
  /// Rank 0: `ADDR:PORT` to listen on. Rank 0 also listens on PORT+1 and
  /// PORT+2: the control channel, the bulk connection and the tensor
  /// transport's bootstrap each have their own connection.
  std::string bind;
  /// Rank 1: rank 0's `HOST:PORT`.
  std::string peer;
  /// The pair's shared secret (`--tp-token-file`).
  std::string token;
  /// `--tp-transport`; unset lets rank 0 choose (DecideTpTransport).
  std::optional<TpTransport> transport;
  /// True when `--tp-transport ipc` selects single-host HIP P2P IPC for tensor
  /// collectives (while control and bulk connections use loopback TCP).
  bool ipc_tensors{false};
  std::string rdma_device;
  std::uint8_t rdma_port{1};
  std::optional<std::uint32_t> gid_index;
};

/// A rank whose connections to its peer are paired.
struct TpServePair {
  std::uint32_t world_size{2};
  std::uint32_t rank{0};
  /// The pair's link settings: `pair_timeout` bounds the pairing, and
  /// `load_timeout` how long either rank waits, after its own load, for the
  /// other's (the handshake, rank 1's cache components, rank 0's budget).
  TpLinkOptions link;
  std::shared_ptr<TpControlChannel> control;
  std::shared_ptr<TpBulkSocket> bulk;
  /// What the runner factory gets: its rank, transport and bootstrap.
  ext::experimental::TpPair runner;
  /// Rank 1 with a disk tier: its peer store directory, locked before the
  /// pairing so it never loads beside a previous rank 1 still writing there.
  std::shared_ptr<const cache::TpPeerStoreLock> peer_store_lock;
};

/// What one rank brings to the transport choice: its `--tp-transport` and
/// `--tp-rdma-device`, and its verbs devices that have the TP port.
struct TpTransportOffer {
  std::optional<TpTransport> transport;
  std::string rdma_device;
  std::vector<distributed::RdmaDeviceEntry> devices;
  /// Why the devices could not be listed; empty when they were.
  std::string devices_error;
};

/// Rank 0's choice, which it sends rank 1 while they pair.
struct TpTransportDecision {
  TpTransport transport{TpTransport::kTcp};
  /// kRdma: the device of rank 0 and of rank 1.
  std::array<std::string, 2> rdma_device;
  /// kRdma: chosen by cable rather than as named.
  bool by_cable{false};
  /// kTcp without a `--tp-transport tcp`: why no RDMA device pair was found.
  std::string reason;
  /// Set when the pair cannot start; the rest is then unused.
  std::string error;
};

/// The pair's control and bulk transport: an explicit `--tp-transport` on
/// either rank wins, and two that differ fail. Otherwise RDMA when the ranks'
/// devices select a pair (SelectRdmaDevices: named or matched by cable), and
/// TCP when they do not. An explicit rdma without a device pair fails.
[[nodiscard]] TpTransportDecision DecideTpTransport(
    const TpTransportOffer& rank0, const TpTransportOffer& rank1);

/// Splits `HOST:PORT` (`[V6]:PORT` too); false when either part is missing.
[[nodiscard]] bool SplitTpAddress(const std::string& text, std::string* host,
                                  std::uint16_t* port);

/// Pairs this rank's three connections with the peer: rank 0 listens and
/// waits up to the link's pair timeout, rank 1 connects. Once the control
/// connection proved the token, rank 1 sends its offer over it and rank 0
/// decides the transport (DecideTpTransport) and announces it; the control
/// connection and then the other two move to that transport. Null with
/// `*error` set on failure.
[[nodiscard]] std::unique_ptr<TpServePair> PairTpRanks(
    const TpServeOptions& options, std::string* error);

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_SERVE_HPP_

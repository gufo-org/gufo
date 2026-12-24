#ifndef GUFO_RUNTIME_DISTRIBUTED_TP_COMMUNICATOR_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_TP_COMMUNICATOR_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace gufo::distributed {

/// The ordered communication boundary of a TP=2 forward. A two-rank sum is
/// one exchange followed by adding the returned peer partial to this rank's
/// partial on the GPU. Each rank adds local plus peer, and float addition of
/// two operands is commutative, so both ranks hold identical sums.
///
/// Collectives run inside one exclusive operation scope per request, an
/// opaque identity both ranks agree on (the serving layer uses its control
/// command sequence). Every exchange carries and checks its ordinal within
/// the communicator, so a collective cannot be matched with another
/// request's or position's. Any failure poisons the communicator: every later
/// call fails with the first error, and the peer is told to stop waiting.
/// Poisoning is permanent; to recover, destroy the communicator on both ranks
/// and bootstrap a new pair over the control channel. Destroy it only after
/// every stream that queued its exchanges has drained: it frees the windows
/// and flags those streams read and write. Destroying it tells a living
/// peer, best effort: an abort the peer has no receive posted for yet is
/// lost, and the peer then learns from its watch connection.
class TpCommunicator {
public:
  virtual ~TpCommunicator() = default;
  [[nodiscard]] virtual std::uint32_t rank() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t world_size() const noexcept { return 2; }
  [[nodiscard]] virtual int device_index() const noexcept = 0;
  /// The transport's settings, for the log.
  [[nodiscard]] virtual std::string Describe() const = 0;
  /// The largest partial one exchange carries.
  [[nodiscard]] virtual std::size_t MaxPartialBytes() const noexcept = 0;
  /// Memory the communicator holds until it is destroyed, for the engine to
  /// reserve: device memory, and pinned host memory (which the RDMA device
  /// may also have registered).
  struct Resident {
    std::size_t device_bytes{0};
    std::size_t pinned_host_bytes{0};
  };
  [[nodiscard]] virtual Resident ResidentBytes() const noexcept = 0;

  /// Binds `scope_id`; fails, leaving the communicator usable, for an id the
  /// transport reserves for its own exchanges (TransferBulk's).
  [[nodiscard]] virtual bool BeginOperation(std::uint64_t scope_id,
                                            std::string* error) = 0;
  [[nodiscard]] virtual bool EndOperation(std::uint64_t scope_id,
                                          std::string* error) = 0;

  /// Sends this rank's `bytes` of `data`, complete once `stream` drains, and
  /// returns a GPU-readable pointer to the peer's partial of the same size,
  /// or null on failure. Every exchange must use the same stream, and the
  /// add that reads the peer's partial must be queued on it before the
  /// second exchange after this one starts: that exchange reuses the buffer.
  [[nodiscard]] virtual const float* ExchangePartial(const float* data,
                                                     std::size_t bytes,
                                                     hipStream_t stream,
                                                     std::string* error) = 0;
  /// The overlapped form of ExchangePartial, so the GPU computes other rows
  /// while a partial is in flight. StartPartial queues the exchange of this
  /// rank's partial, complete once `stream` reaches this point, and returns
  /// at once. FinishPartial waits for the oldest started exchange, which must
  /// carry `bytes`, and returns the peer's partial. Both forms share one
  /// sequence and the rule above, so at most two started exchanges are
  /// unfinished (a third fails); finish every started exchange before the
  /// next ExchangePartial or EndOperation.
  [[nodiscard]] virtual bool StartPartial(const float* data, std::size_t bytes,
                                          hipStream_t stream,
                                          std::string* error) = 0;
  [[nodiscard]] virtual const float* FinishPartial(std::size_t bytes,
                                                   std::string* error) = 0;

  /// The GPU's half of a queued exchange (QueuePartial). Queue on the stream,
  /// in this order: copy the partial to `send` and then publish `value` in
  /// `ready`, visibly to the host, unless `arrived` holds kArrivedFailed
  /// (StagePartial, given `arrived`); hold the stream until `arrived` reaches
  /// `value` (WaitValue, giving up after `wait_ticks` of the device wall
  /// clock and setting `timed_out`, which stays set and fails the next
  /// CheckQueued for good); then add `peer`. A failure stores kArrivedFailed
  /// in `arrived`, which releases every wait and stops every later stage.
  /// All pointers are device addresses; `send` is 16-byte aligned, and a
  /// 16-byte aligned partial stages fastest.
  struct QueuedPartial {
    float* send{nullptr};
    const float* peer{nullptr};
    std::uint64_t* ready{nullptr};
    const std::uint64_t* arrived{nullptr};
    std::uint64_t value{0};
    std::uint32_t* arrivals{nullptr};  ///< StagePartial's block counter
    std::uint32_t* timed_out{nullptr};
    std::uint64_t wait_ticks{0};
    /// Optional event recorded on an async comm stream once reading `data`
    /// completes; finish must wait on it before mutating `data` in place.
    hipEvent_t send_done{nullptr};
  };
  /// Queues an exchange of `bytes` without blocking the caller: a background
  /// thread sends this rank's partial once the stream publishes it and
  /// releases the stream's wait once the peer's partial has arrived, so the
  /// caller keeps queuing work. Shares the sequence and rules above. A failed
  /// exchange releases every wait and is reported by CheckQueued; the stream
  /// then carries meaningless sums to the end of the operation.
  [[nodiscard]] virtual bool QueuePartial(std::size_t bytes,
                                          QueuedPartial* partial,
                                          std::string* error) = 0;
  /// Optional transport-optimized start of a queued partial (for example,
  /// dispatching a large P2P SDMA copy on a dedicated comm stream so compute
  /// on `stream` overlaps the transfer). Returns false if not supported or on
  /// error (`*error` non-empty distinguishes error from unsupported).
  [[nodiscard]] virtual bool QueueStartPartial(const float* data,
                                               std::size_t bytes,
                                               hipStream_t stream,
                                               QueuedPartial* partial,
                                               std::string* error) {
    (void)data;
    (void)bytes;
    (void)stream;
    (void)partial;
    (void)error;
    return false;
  }
  /// After the stream has drained: false with the first failure of a queued
  /// exchange.
  [[nodiscard]] virtual bool CheckQueued(std::string* error) = 0;

  /// True when the transport can execute fused collectives purely on the GPU
  /// with device-side sequence tracking, making it safe to capture and replay
  /// inside HIP decode graphs without host calls.
  [[nodiscard]] virtual bool SupportsDeviceGraph() const noexcept {
    return false;
  }
  /// Device-resident fast IPC ring pointers for fusing single-block AllReduce
  /// directly inside downstream GPU kernels (such as HcMixQ8Fused). Valid when
  /// GetDeviceFastRing returns true.
  struct DeviceFastRing {
    float* peer_slots{nullptr};
    const float* local_slots{nullptr};
    std::size_t slot_floats{0};
    std::uint32_t slot_mask{0};
    std::uint64_t* peer_flag{nullptr};
    const std::uint64_t* local_flag{nullptr};
    std::uint64_t* d_seq{nullptr};
    std::uint32_t* timed_out{nullptr};
    std::uint64_t wait_ticks{0};
  };
  [[nodiscard]] virtual bool GetDeviceFastRing(
      DeviceFastRing* out) const noexcept {
    (void)out;
    return false;
  }
  /// Graph-capturable 0-byte GPU-to-GPU barrier on `stream`.
  [[nodiscard]] virtual bool QueueBarrier(hipStream_t stream,
                                          std::string* error) {
    (void)stream;
    (void)error;
    return true;
  }
  /// Graph-capturable fused in-place float32 AllReduce (sum). Valid when
  /// SupportsDeviceGraph() is true.
  [[nodiscard]] virtual bool QueueFusedAllReduce(float* data, std::size_t bytes,
                                                 hipStream_t stream,
                                                 std::string* error) {
    (void)data;
    (void)bytes;
    (void)stream;
    (void)error;
    return false;
  }
  /// Graph-capturable float32 AllGather: sends `bytes` from `local_src` to
  /// peer and writes peer's `bytes` into `peer_dst`.
  [[nodiscard]] virtual bool QueueAllGather(const float* local_src,
                                            float* peer_dst, std::size_t bytes,
                                            hipStream_t stream,
                                            std::string* error) {
    (void)local_src;
    (void)peer_dst;
    (void)bytes;
    (void)stream;
    (void)error;
    return false;
  }
  /// Graph-capturable float32 column AllGather for `rows` x `half_cols` blocks
  /// packed in `local_packed`, scattering both ranks into `full_out`.
  [[nodiscard]] virtual bool QueueAllGatherRows(
      const float* local_packed, float* full_out, std::size_t rows,
      std::size_t half_cols, hipStream_t stream, std::string* error) {
    (void)local_packed;
    (void)full_out;
    (void)rows;
    (void)half_cols;
    (void)stream;
    (void)error;
    return false;
  }

  /// Exchanges an IPC handle for `local_ptr`'s allocation and returns the peer
  /// GPU's corresponding device pointer (HIP P2P IPC only). Returns false on
  /// transports without direct peer memory access.
  [[nodiscard]] virtual bool MapPeerPointer(const void* local_ptr,
                                            void** peer_out, hipStream_t stream,
                                            std::string* error) {
    (void)local_ptr;
    (void)peer_out;
    (void)stream;
    (void)error;
    return false;
  }
  /// Non-blocking 1-thread release signal on the SP-HC direct-write flag.
  [[nodiscard]] virtual bool QueueSpSignal(std::uint64_t seq,
                                           hipStream_t stream,
                                           std::string* error) {
    (void)seq;
    (void)stream;
    (void)error;
    return false;
  }
  /// 1-thread acquire spin-wait on the SP-HC direct-write flag reaching `seq`.
  [[nodiscard]] virtual bool QueueSpWait(std::uint64_t seq, hipStream_t stream,
                                         std::string* error) {
    (void)seq;
    (void)stream;
    (void)error;
    return false;
  }

  /// Transfers unequal-size buffers between the ranks: this rank's
  /// `send_bytes` must equal the peer's `recv_bytes` and the other way
  /// round. For weight distribution at load; valid before BeginOperation and
  /// inside an operation with no exchange in flight.
  [[nodiscard]] virtual bool TransferBulk(
      const void* send_data, std::size_t send_bytes, bool send_is_device,
      void* recv_data, std::size_t recv_bytes, bool recv_is_device,
      hipStream_t stream, std::string* error) = 0;

  /// Fails this rank's sequence with `reason` and tells the peer, whose
  /// current or next exchange then fails at once instead of waiting for its
  /// timeout. For a rank whose forward failed between collectives; a failure
  /// inside the communicator does this itself. Any thread may call it. When
  /// the abort cannot be posted (the link already failed), the first error
  /// that later calls report says so; the caller should then tell the peer
  /// over its control channel, or the peer learns only once its watch
  /// connection closes or its exchange times out.
  virtual void Abort(const std::string& reason) noexcept = 0;
};

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_COMMUNICATOR_HPP_

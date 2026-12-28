/* Loads the routed experts, which are most of the model: the SSD's reads never
 * wait for the packing, and a TP2 pair's faster rank reads for the other. */

#include "expert_load.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <gufo/ext/experimental/tp_communicator.hpp>
#include <gufo/ext/host.hpp>
#include <memory>
#include <thread>

#include "ds41_v41.h"
#include "model_data_internal.h"
#include "resident_api.h"

namespace {

using Batch = ds41_load_queue::Batch;

constexpr uint64_t kBatchBytes = 64ull << 20;
constexpr uint32_t kOwnParts = 4; /* batches that the own SSD reads at once */

struct FreeDevice {
  void operator()(void* p) const { (void)hipFree(p); }
};
using DeviceBytes = std::unique_ptr<uint8_t, FreeDevice>;

DeviceBytes Device(uint64_t bytes) {
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  return DeviceBytes(static_cast<uint8_t*>(p));
}

struct FreeStream {
  void operator()(hipStream_t s) const { (void)hipStreamDestroy(s); }
};
using Stream = std::unique_ptr<ihipStream_t, FreeStream>;

Stream NewStream() {
  hipStream_t s = nullptr;
  return Stream(hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess
                    ? s
                    : nullptr);
}

uint64_t file_row_bytes(uint32_t k) {
  return k / 32 * 17;
}

/* Bytes of one expert's rows on the device. */
uint64_t device_bytes(const ds41_expert_matrix& x) {
  return x.k ? x.rows.bytes / file_row_bytes(x.k) *
                   DS41_V41_MXFP4_ROW_BYTES(x.k)
             : x.rows.bytes;
}

class ExpertLoad {
public:
  ExpertLoad(const ds41_model* m, std::vector<ds41_expert_matrix>* matrices)
      : model_(m), matrices_(*matrices), queue_(Batches(*matrices)) {}

  bool Run(gufo::distributed::TpCommunicator* peer,
           const std::function<void()>& allocated) {
    stream_ = NewStream();
    staging_ = Device(kOwnParts * kBatchBytes);
    const uint64_t counts = matrices_.size() * sizeof(uint32_t);
    misfits_ = Device(counts);
    if (!stream_ || !staging_ || !misfits_ ||
        hipMemset(misfits_.get(), 0, counts) != hipSuccess)
      return Fail("the staging memory cannot be allocated");
    for (const ds41_expert_matrix& x : matrices_) {
      device_.push_back(static_cast<uint8_t*>(ds41_gpu_new_model_range(
          x.rows.experts * device_bytes(x), "experts")));
      if (!device_.back())
        return Fail("their memory cannot be allocated");
    }
    allocated();
    if (peer) {
      std::jthread exchange([&] {
        if (!Share(peer))
          failed_ = true;
      });
      if (!LoadOwn())
        peer->Abort("its peer failed to load its experts");
    }
    for (const Batch& batch : damaged_)
      queue_.Return(batch);
    /* All of it without a peer. */
    return !failed_ && LoadOwn() && Register();
  }

  uint64_t from_peer() const { return from_peer_; }

  /* The host of ds41_tp_share_load. */
  ds41_load_note Note() { return queue_.Note(ds41_load_queue::Clock::now()); }
  bool Waiting() const { return !queue_.Empty(); }
  ds41_load_rows Ask(const ds41_load_note& peer) {
    const std::optional<Batch> batch = queue_.TakeForPeer(peer);
    if (!batch)
      return {};
    asked_.push_back(*batch);
    return Rows(*batch);
  }
  bool Start(size_t slot, const ds41_load_rows& rows) {
    if (rows.experts > kBatchBytes || rows.bytes > kBatchBytes / rows.experts)
      return Fail("the peer asked for too many rows");
    queue_.Serve(rows.total());
    sent_[slot] = Upload(rows, SendPart(slot));
    return sent_[slot] != 0;
  }
  const void* Finish(size_t slot, const ds41_load_rows& rows, uint64_t* sum) {
    if (!ds41_gpu_wait_upload(sent_[slot]) ||
        !Checksum(SendPart(slot), rows.total(), sum))
      return nullptr;
    queue_.Read(rows.total());
    return SendPart(slot);
  }
  void* Landing(const ds41_load_rows&) {
    return Target(asked_.front(), SendPart(DS41_TP_LOAD_AHEAD));
  }
  bool Arrived(const ds41_load_rows& rows, uint64_t sum) {
    const Batch batch = asked_.front();
    asked_.pop_front();
    uint64_t own = 0;
    uint8_t* const at = Target(batch, SendPart(DS41_TP_LOAD_AHEAD));
    if (!Checksum(at, rows.total(), &own))
      return false;
    if (own != sum) {
      gufo::server::Logger::LogFormatted(
          gufo::server::LogLevel::kWarn, "tp",
          "expert rows arrived damaged from the peer; reading them here");
      damaged_.push_back(batch);
      return true;
    }
    from_peer_ += batch.bytes;
    return Pack(batch, at, exchange_stream_.get());
  }

private:
  static std::deque<Batch> Batches(const std::vector<ds41_expert_matrix>& all) {
    std::deque<Batch> batches;
    for (uint32_t i = 0; i < all.size(); i++) {
      const ds41_load_rows& rows = all[i].rows;
      const uint64_t each =
          std::max<uint64_t>(1, rows.bytes ? kBatchBytes / rows.bytes : 0);
      for (uint64_t at = 0; at < rows.experts; at += each) {
        const uint64_t n = std::min(each, rows.experts - at);
        batches.push_back({i, at, n, n * rows.bytes});
      }
    }
    return batches;
  }

  bool Fail(const char* what) {
    fprintf(stderr, "ds41: loading the experts failed: %s\n", what);
    failed_ = true;
    return false;
  }

  ds41_load_rows Rows(const Batch& b) const {
    ds41_load_rows rows = matrices_[b.matrix].rows;
    rows.offset += b.first * rows.stride;
    rows.experts = b.experts;
    return rows;
  }

  /* Where the file's rows go: to the staging part if they are packed. */
  uint8_t* Target(const Batch& b, uint8_t* part) const {
    const ds41_expert_matrix& x = matrices_[b.matrix];
    return x.k ? part : device_[b.matrix] + b.first * x.rows.bytes;
  }

  uint64_t Upload(const ds41_load_rows& rows, uint8_t* to) {
    return ds41_gpu_upload_rows(model_, rows.offset, rows.experts, rows.stride,
                                rows.bytes, to);
  }

  /* Packs a batch from its staging part, which is free again on return. */
  bool Pack(const Batch& b, const uint8_t* part, hipStream_t stream) {
    const ds41_expert_matrix& x = matrices_[b.matrix];
    if (x.k && (ds41_v41_pack_mxfp4(
                    part, device_[b.matrix] + b.first * device_bytes(x),
                    b.bytes / file_row_bytes(x.k), x.k,
                    reinterpret_cast<uint32_t*>(misfits_.get()) + b.matrix,
                    stream) != 0 ||
                hipStreamSynchronize(stream) != hipSuccess))
      return Fail("their rows cannot be packed");
    loaded_ += b.bytes;
    return true;
  }

  /* Reads batches from this host's SSD until none is left. */
  bool LoadOwn() {
    struct Part {
      Batch batch;
      uint64_t uploaded = 0;
    } parts[kOwnParts];
    const auto part_at = [&](uint32_t p) {
      return staging_.get() + p * kBatchBytes;
    };
    const auto finish = [&](uint32_t p) {
      const Part part = std::exchange(parts[p], {});
      if (part.uploaded == 0)
        return true;
      if (!ds41_gpu_wait_upload(part.uploaded))
        return Fail("their file cannot be read");
      queue_.Read(part.batch.bytes);
      if (!Pack(part.batch, part_at(p), stream_.get()))
        return false;
      ds41_gpu_note_loading(loaded_);
      return true;
    };
    uint32_t p = 0;
    for (; !failed_; p = (p + 1) % kOwnParts) {
      if (!finish(p))
        return false;
      const std::optional<Batch> batch = queue_.TakeOwn();
      if (!batch)
        break;
      parts[p] = {*batch, Upload(Rows(*batch), Target(*batch, part_at(p)))};
      if (parts[p].uploaded == 0)
        return Fail("their file cannot be read");
    }
    for (uint32_t i = 0; i < kOwnParts; i++)
      if (!finish((p + i) % kOwnParts))
        return false;
    return !failed_;
  }

  uint8_t* SendPart(size_t slot) const {
    return exchanged_.get() + slot * kBatchBytes;
  }

  bool Checksum(const uint8_t* rows, uint64_t bytes, uint64_t* sum) {
    return ds41_v41_checksum(rows, bytes,
                             reinterpret_cast<uint64_t*>(sum_.get()), sum,
                             exchange_stream_.get()) == 0 ||
           Fail("their checksum cannot be computed");
  }

  /* On its own thread, beside LoadOwn. */
  bool Share(gufo::distributed::TpCommunicator* peer) {
    std::string error;
    bool ok = hipSetDevice(peer->device_index()) == hipSuccess;
    if (ok) {
      exchange_stream_ = NewStream();
      exchanged_ = Device((DS41_TP_LOAD_AHEAD + 1) * kBatchBytes);
      sum_ = Device(sizeof(uint64_t));
      ok = exchange_stream_ && exchanged_ && sum_;
    }
    if (!ok)
      error = "the staging memory cannot be allocated";
    ok = ok && ds41_tp_share_load(
                   [&](const void* send, size_t send_bytes, void* receive,
                       size_t receive_bytes, bool rows, std::string* message) {
                     return peer->TransferBulk(send, send_bytes, rows, receive,
                                               receive_bytes, rows,
                                               exchange_stream_.get(), message);
                   },
                   *this, &error);
    if (ok)
      return true;
    peer->Abort("its peer failed to load its experts");
    if (!error.empty())
      Fail(error.c_str());
    return false;
  }

  /* Every row is in place: enters the matrices as model ranges, or drops those
   * whose group has rows that did not fit. */
  bool Register() {
    std::vector<uint32_t> misfits(matrices_.size());
    if (hipMemcpy(misfits.data(), misfits_.get(),
                  misfits.size() * sizeof(uint32_t),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return Fail("their packing cannot be checked");
    for (size_t i = 0, end = 0; i < matrices_.size(); i = end) {
      bool fits = true;
      for (end = i;
           end < matrices_.size() && matrices_[end].group == matrices_[i].group;
           end++)
        fits = fits && misfits[end] == 0;
      for (size_t j = i; j < end; j++) {
        ds41_expert_matrix& x = matrices_[j];
        x.loaded = fits;
        if (fits)
          ds41_gpu_add_model_range(model_, x.rows.offset,
                                   x.rows.experts * device_bytes(x),
                                   device_[j]);
        else
          ds41_gpu_free_model_range(device_[j]);
      }
    }
    return true;
  }

  const ds41_model* model_;
  std::vector<ds41_expert_matrix>& matrices_;
  ds41_load_queue queue_;
  std::vector<uint8_t*> device_;
  Stream stream_, exchange_stream_;
  DeviceBytes staging_, misfits_, exchanged_, sum_;
  uint64_t sent_[DS41_TP_LOAD_AHEAD] = {};
  std::deque<Batch> asked_;
  std::vector<Batch> damaged_; /* what LoadOwn reads after the exchange */
  std::atomic<uint64_t> loaded_{0}, from_peer_{0};
  std::atomic<bool> failed_{false};
};

}  // namespace

bool ds41_load_experts(const ds41_model* m,
                       std::vector<ds41_expert_matrix>* matrices,
                       gufo::distributed::TpCommunicator* peer,
                       const std::function<void()>& allocated) {
  const double t0 = ds41_now_seconds();
  uint64_t bytes = 0;
  for (const ds41_expert_matrix& x : *matrices)
    bytes += x.rows.total();
  bool ok = false;
  uint64_t from_peer = 0;
  {
    ExpertLoad load(m, matrices);
    ok = load.Run(peer, allocated);
    from_peer = load.from_peer();
    /* Reads into the staging memory end before it is freed. */
    ok = ds41_gpu_release_model_staging() && ok;
  }
  if (ok)
    gufo::server::Logger::LogFormatted(
        gufo::server::LogLevel::kInfo, "ds41",
        "loaded %.2f GiB of experts in %.3fs, %.2f GiB of them from the peer",
        (double)bytes / 1073741824.0, ds41_now_seconds() - t0,
        (double)from_peer / 1073741824.0);
  return ok;
}

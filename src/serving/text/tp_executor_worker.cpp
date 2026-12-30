#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/tp_executor.hpp"
#include "src/serving/text/tp_executor_detail.hpp"

namespace gufo::server {
using tp_detail::DigestTpContext;
using tp_detail::DigestTpLora;
using tp_detail::DrawFromWire;
using tp_detail::EncodeDescriptors;
using tp_detail::Hex;
using tp_detail::MemberCall;
using tp_detail::OpName;
using tp_detail::RebuildConstraint;
using tp_detail::RunsForward;
using tp_detail::SetError;
using tp_detail::UnsharedMemberFailure;

/// One open request on rank 1: what it needs to execute rank 0's calls for it
/// and to judge them.
struct TpExecutor::Request {
  /// `sampling` is the request's, with its constraint when rank 1 rebuilt it.
  Request(const TpControlCommand& begin,
          const sampling::SamplingConfig& sampling,
          std::vector<TextRunnerToken> tokens)
      : prompt(std::move(tokens)),
        greedy(sampling.can_use_unmodified_argmax() && !begin.constrained),
        stop_at_eos(begin.stop_at_eos),
        sampler(sampling, prompt) {}

  void Note(std::string message) {
    if (failure.empty()) {
      failure = std::move(message);
    }
  }

  std::vector<TextRunnerToken> prompt;
  bool stop_at_eos{true};
  [[nodiscard]] bool lora_active() const noexcept {
    return lora != nullptr && lora->terms != nullptr && !lora->terms->empty();
  }

  /// The request's prompt context (its images), rebuilt from `kSingle`.
  std::shared_ptr<const TextPromptContext> images;
  /// The request's resolved LoRA selection, rebuilt from `kSingle`.
  LoraSnapshot lora;
  /// Under greedy decoding the logits are bit-identical on both ranks, so rank
  /// 1's own choice must equal every token rank 0 advances. Rank 0's token is
  /// what both ranks feed, so without this check a numerical divergence (the
  /// full-Q8 bug was one) would go unnoticed. Rank 1 chooses right after each
  /// call that leaves logits, while rank 0 is still selecting, and checks the
  /// choice where rank 0 selected: at the advance of rank 0's token.
  bool greedy;
  /// Built as rank 0's pool builds the request's sampler, and fed the same
  /// accepted tokens, so a multi-token decode sees the same history; each
  /// `decode` instruction supplies rank 0's draw state.
  sampling::SamplerState sampler;
  TpExecutionDigest digest;
  std::uint64_t count{0};
  std::string failure;
};

/// A few threads that read queued disk loads in submission order, so reads
/// overlap without a thread per load.
class TpExecutor::LoadReaders {
public:
  explicit LoadReaders(std::size_t threads) {
    try {
      threads_.reserve(threads);
      for (std::size_t i = 0; i < threads; ++i) {
        threads_.emplace_back([this] { Run(); });
      }
    } catch (...) {
      // No destructor runs for a constructor that throws: join what started.
      Join();
      throw;
    }
  }
  ~LoadReaders() { Join(); }
  LoadReaders(const LoadReaders&) = delete;
  LoadReaders& operator=(const LoadReaders&) = delete;

  /// Its future is broken if the readers stop before it runs.
  [[nodiscard]] std::future<std::span<const std::byte>> Submit(
      std::function<std::span<const std::byte>()> read) {
    std::packaged_task<std::span<const std::byte>()> task(std::move(read));
    auto future = task.get_future();
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push_back(std::move(task));
    }
    ready_.notify_one();
    return future;
  }

private:
  void Join() noexcept {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    ready_.notify_all();
    for (auto& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }
  void Run() noexcept {
    for (;;) {
      std::packaged_task<std::span<const std::byte>()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
        if (stop_) {
          return;
        }
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();  // stores its result or exception in the future
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::packaged_task<std::span<const std::byte>()>> tasks_;
  bool stop_{false};
  std::vector<std::thread> threads_;
};

namespace {
[[nodiscard]] std::string Describe(const std::exception_ptr& failure) {
  try {
    std::rethrow_exception(failure);
  } catch (const std::exception& exception) {
    return exception.what();
  } catch (...) {
  }
  return "unknown error";
}

/// Rank 1 keeps no checkpoints: nothing borrows its slots' rows, so nothing
/// needs preserving before they change.
class NoBorrowers final : public cache::MutationGuard {
public:
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

/// A disk notice rank 0 sent before its cache budget: a listing of the live
/// files, or one removed file.
struct EarlyNotice {
  bool live{false};
  std::vector<cache::TpDiskFile> files;
};

}  // namespace

/// Rank 1's end of the bulk connection: its descriptors once, then rank 0's
/// releases, which a thread applies to the store.
class TpExecutor::Bulk {
public:
  Bulk(TpExecutor* owner, std::shared_ptr<TpBulkSocket> socket)
      : owner_(owner), socket_(std::move(socket)) {}
  ~Bulk() {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      // Releases rank 0 sent before it closed its end still count: they tell
      // the store which halves to keep on disk.
      if (in_.joinable()) {
        (void)received_.wait_for(lock, std::chrono::seconds(2),
                                 [&] { return received_all_; });
      }
    }
    socket_->Shutdown();
    if (in_.joinable()) {
      in_.join();
    }
  }
  void SendHello(std::span<const cache::ComponentDescriptor> components) {
    const auto bytes = EncodeDescriptors(components);
    std::string error;
    if (!socket_->Send({.kind = TpBulkKind::kHello, .bytes = bytes.size()},
                       bytes, &error)) {
      throw std::runtime_error("TP bulk hello failed: " + error);
    }
  }
  /// The most backing this rank's store can commit, for rank 0's automatic
  /// cache size (`TpBulkKind::kCeiling`).
  void SendCeiling(std::size_t ceiling) {
    std::string error;
    if (!socket_->Send({.kind = TpBulkKind::kCeiling, .first = ceiling}, {},
                       &error)) {
      throw std::runtime_error("TP bulk cache ceiling failed: " + error);
    }
  }
  /// This rank can run calls (`TpBulkKind::kReady`).
  void SendReady() {
    std::string error;
    if (!socket_->Send({.kind = TpBulkKind::kReady}, {}, &error)) {
      throw std::runtime_error("TP bulk ready notice failed: " + error);
    }
  }
  void Start() {
    in_ = std::thread([this] { ReceiveLoop(); });
  }
  /// Waits until the connection ended, as rank 0 ends it after its last
  /// notice, or `timeout` passed. True when it ended with every notice
  /// applied; false after the timeout or a notice that broke the protocol
  /// (`Failure`), which also ends it.
  bool AwaitEnd(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    const bool ended =
        !in_.joinable() ||
        received_.wait_for(lock, timeout, [&] { return received_all_; });
    return ended && received_all_ && failure_.empty();
  }
  /// Before Start: waits for rank 0's committed backing (`kBudget`). Rank 0's
  /// disk tier may report before it: its startup listing (`kLive`, an empty
  /// one too: it still drops every file) and files it removed while it
  /// opened (`kRemoved`, an announced file its startup trim dropped). They
  /// are kept in `early`, in order, for the store that does not exist yet;
  /// each then applies as it would have once the store existed, so a later
  /// listing reconciles against the files an earlier one left. Nothing else
  /// can come first: publications and releases need a request, and rank 0
  /// serves none before it sent the budget. Rank 0 loads meanwhile: the
  /// budget must arrive within `timeout`, or the connection is shut down.
  std::size_t ReceiveBudget(std::vector<EarlyNotice>* early,
                            std::chrono::milliseconds timeout) {
    TpDeadline deadline(timeout, [this] { socket_->Shutdown(); });
    try {
      const auto budget = ReceiveBudgetFrames(early);
      if (!deadline.Finish()) {
        return budget;
      }
    } catch (...) {
      if (!deadline.Finish()) {
        throw;
      }
    }
    throw std::runtime_error("rank 0's TP cache budget did not arrive within " +
                             std::to_string(timeout.count()) +
                             " ms (it may still be loading)");
  }

  /// ReceiveBudget without its bound.
  std::size_t ReceiveBudgetFrames(std::vector<EarlyNotice>* early) {
    for (;;) {
      TpBulkHeader header;
      std::string error;
      if (!socket_->ReceiveHeader(&header, &error)) {
        throw std::runtime_error("TP bulk budget failed: " + error);
      }
      if (header.kind == TpBulkKind::kBudget && header.bytes == 0) {
        return static_cast<std::size_t>(header.first);
      }
      const bool live = header.kind == TpBulkKind::kLive &&
                        header.bytes % (kFileBytes + 1) == 0 &&
                        header.bytes <= kMaxPayload;
      const bool removed =
          header.kind == TpBulkKind::kRemoved && header.bytes == kFileBytes;
      if (!live && !removed) {
        throw std::runtime_error(
            "TP bulk frame of kind " +
            std::to_string(static_cast<unsigned>(header.kind)) +
            " arrived before rank 0's cache budget");
      }
      std::vector<std::byte> payload(static_cast<std::size_t>(header.bytes));
      if (!payload.empty() && !socket_->ReceivePayload(payload, &error)) {
        throw std::runtime_error("TP bulk frame payload failed: " + error);
      }
      auto& notice = early->emplace_back();
      notice.live = live;
      if (removed) {
        cache::TpDiskFile file{header.is_private != 0, {}};
        std::memcpy(file.second.data(), payload.data(), kFileBytes);
        notice.files.push_back(file);
        continue;
      }
      for (std::size_t at = 0; at < payload.size(); at += kFileBytes + 1) {
        cache::TpDiskFile file{payload[at + kFileBytes] != std::byte{0}, {}};
        std::memcpy(file.second.data(), payload.data() + at, kFileBytes);
        notice.files.push_back(file);
      }
    }
  }
  /// Why the connection broke the protocol, or empty: rank 1's store no
  /// longer follows rank 0's cache then, so the pair must stop.
  [[nodiscard]] std::string Failure() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return failure_;
  }

private:
  void Fail(std::string reason) noexcept {
    try {
      Logger::Warn("tp", "event=tp_bulk_protocol_failed reason=" + reason);
      const std::lock_guard<std::mutex> lock(mutex_);
      if (failure_.empty()) {
        failure_ = std::move(reason);
      }
    } catch (...) {
    }
  }
  static constexpr std::size_t kFileBytes = 16;
  static constexpr std::uint64_t kMaxPayload = std::uint64_t{1} << 28;

  void ReceiveLoop() noexcept {
    std::vector<std::byte> payload;
    for (;;) {
      TpBulkHeader header;
      std::string error;
      if (!socket_->ReceiveHeader(&header, &error)) {
        break;  // rank 0 closed its end, or this executor shuts down
      }
      if (header.bytes > kMaxPayload) {
        Fail("TP bulk frame of " + std::to_string(header.bytes) +
             " bytes is too large");
        break;
      }
      const auto bytes = static_cast<std::size_t>(header.bytes);
      const bool valid =
          header.kind == TpBulkKind::kRelease ? bytes == 0
          : header.kind == TpBulkKind::kPublished
              ? bytes >= kFileBytes && (bytes - kFileBytes) % 8 == 0
          : header.kind == TpBulkKind::kRemoved ? bytes == kFileBytes
          : header.kind == TpBulkKind::kLive    ? bytes % (kFileBytes + 1) == 0
                                                : false;
      if (!valid) {
        Fail("TP bulk frame of kind " +
             std::to_string(static_cast<unsigned>(header.kind)) + " with " +
             std::to_string(bytes) + " bytes is malformed");
        break;
      }
      try {
        payload.resize(bytes);
      } catch (...) {
        Fail("TP bulk frame payload could not be allocated");
        break;
      }
      if (bytes != 0 && !socket_->ReceivePayload(payload, &error)) {
        Fail("TP bulk frame payload failed: " + error);
        break;
      }
      const auto file_at = [&](std::size_t offset, bool is_private) {
        cache::TpDiskFile file{is_private, {}};
        std::memcpy(file.second.data(), payload.data() + offset, kFileBytes);
        return file;
      };
      try {
        switch (header.kind) {
          case TpBulkKind::kRelease:
            owner_->store_->Release(header.transfer);
            break;
          case TpBulkKind::kPublished: {
            std::vector<std::uint64_t> keys((bytes - kFileBytes) / 8);
            std::memcpy(keys.data(), payload.data() + kFileBytes,
                        keys.size() * 8);
            owner_->store_->Published(file_at(0, header.is_private != 0), keys);
            break;
          }
          case TpBulkKind::kRemoved:
            owner_->store_->Removed(file_at(0, header.is_private != 0));
            break;
          case TpBulkKind::kLive: {
            std::vector<cache::TpDiskFile> files;
            for (std::size_t at = 0; at < bytes; at += kFileBytes + 1) {
              files.push_back(
                  file_at(at, payload[at + kFileBytes] != std::byte{0}));
            }
            owner_->store_->Live(files);
            break;
          }
          default:
            break;
        }
      } catch (...) {
        // The store missed one of rank 0's notices, so it no longer follows
        // rank 0's cache: the pair must stop, as for a malformed frame.
        Fail("TP peer store notice failed: " +
             Describe(std::current_exception()));
        break;
      }
    }
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      received_all_ = true;
    }
    received_.notify_all();
  }

  TpExecutor* owner_;
  std::shared_ptr<TpBulkSocket> socket_;
  std::thread in_;
  mutable std::mutex mutex_;
  std::condition_variable received_;
  bool received_all_{false};
  std::string failure_;
};

std::span<std::byte> TpExecutor::Staging(std::size_t bytes) {
  if (bytes > staging_.size()) {
    const auto size = std::max<std::size_t>(std::bit_ceil(bytes), 1U << 20);
    auto allocation = resources_->staging(size);
    staging_owner_ = std::move(allocation.owner);
    staging_ = {reinterpret_cast<std::byte*>(allocation.bytes.data()), size};
  }
  return staging_.first(bytes);
}

void TpExecutor::RunStored(const TpInstruction& job) {
  auto& slot = *slots_.at(job.state);
  const cache::ComponentId id{job.component};
  const auto& descriptor = Descriptor(id);
  const bool whole = job.is_private != 0;
  if (whole != (descriptor.kind == cache::ComponentKind::kPrivateState)) {
    throw std::invalid_argument("TP stored transfer names the wrong component");
  }
  std::unique_ptr<cache::Stream> stream;
  while ((stream = resources_->stream()) == nullptr) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  const auto settle = [](cache::Completion completion) {
    if (completion.Wait() != cache::TransferResult::kSucceeded) {
      throw std::runtime_error("device transfer failed");
    }
  };
  if (job.op == TpInstructionOp::kStash && job.count != 0) {
    // Rank 0 copies a checkpoint kept inside the last prefill.
    if (kept_state_ != job.state) {
      throw std::logic_error("TP stash names no kept checkpoint");
    }
    auto live = job;
    live.count = 0;
    tp_->ReadPrefillCapture(StateFor(job.state), job.count - 1,
                            [&] { RunStored(live); });
    return;
  }
  if (job.op == TpInstructionOp::kStash) {
    const std::size_t rows = whole ? 1 : job.end - job.first;
    const cache::PayloadRequest request{
        id,
        whole ? cache::ResourceCategory::kPrivateState
              : cache::ResourceCategory::kBackingAssigned,
        whole ? 0 : job.first, whole ? 0 : job.end,
        whole ? descriptor.state_bytes : rows * descriptor.row_bytes};
    store_->Stash(
        job.key, request, rows, [&](std::span<std::byte> destination) {
          settle(whole
                     ? adapter_->CapturePrivate(slot, id, destination, *stream)
                     : adapter_->CopyRowsOut(slot, id, job.first, job.end,
                                             destination, *stream));
        });
    return;
  }
  store_->Load(
      job.key, id, whole, whole ? 0 : job.key_first,
      whole ? 1 : job.key_first + (job.end - job.first),
      [&](std::size_t bytes) { return Staging(bytes); },
      [&](std::span<const std::byte> source) {
        settle(whole ? adapter_->LoadPrivate(slot, id, source, *stream)
                     : adapter_->CopyRowsIn(slot, id, job.first, job.end,
                                            source, *stream));
      });
}

void TpExecutor::CopyStored(const TpInstruction& job,
                            std::span<const std::byte> source) {
  auto& slot = *slots_.at(job.state);
  const cache::ComponentId id{job.component};
  const bool whole = job.is_private != 0;
  std::unique_ptr<cache::Stream> stream;
  while ((stream = resources_->stream()) == nullptr) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  auto completion = whole ? adapter_->LoadPrivate(slot, id, source, *stream)
                          : adapter_->CopyRowsIn(slot, id, job.first, job.end,
                                                 source, *stream);
  if (completion.Wait() != cache::TransferResult::kSucceeded) {
    throw std::runtime_error("device transfer failed");
  }
}

void TpExecutor::QueueLoad(const TpInstruction& job) {
  // Same checks as an inline load, before any read starts.
  if (job.state >= slots_.size()) {
    throw std::out_of_range("TP cache instruction names no slot");
  }
  const auto& descriptor = Descriptor(cache::ComponentId{job.component});
  if ((job.is_private != 0) !=
      (descriptor.kind == cache::ComponentKind::kPrivateState)) {
    throw std::invalid_argument("TP stored transfer names the wrong component");
  }
  if (pending_loads_.size() >= read_ahead_) {
    DrainOneLoad();
  }
  const auto index = free_load_buffers_.back();
  free_load_buffers_.pop_back();
  auto read = [this, job, index]() -> std::span<const std::byte> {
    auto& buffer = load_buffers_[index];
    const auto room = [&](std::size_t bytes) {
      if (bytes > buffer.bytes.size()) {
        const auto size = std::max<std::size_t>(std::bit_ceil(bytes), 1U << 20);
        const std::lock_guard<std::mutex> lock(load_buffer_mutex_);
        auto allocation = resources_->staging(size);
        buffer.owner = std::move(allocation.owner);
        buffer.bytes = {reinterpret_cast<std::byte*>(allocation.bytes.data()),
                        size};
      }
      return buffer.bytes.first(bytes);
    };
    const bool whole = job.is_private != 0;
    std::span<const std::byte> out;
    store_->Load(
        job.key, cache::ComponentId{job.component}, whole,
        whole ? 0 : job.key_first,
        whole ? 1 : job.key_first + (job.end - job.first), room,
        [&](std::span<const std::byte> source) {
          const auto* begin = buffer.bytes.data();
          if (begin != nullptr && source.data() >= begin &&
              source.data() + source.size() <= begin + buffer.bytes.size()) {
            out = source;  // read from disk into this buffer
            return;
          }
          // A RAM copy may go once Load returns: keep the bytes.
          auto destination = room(source.size());
          std::memcpy(destination.data(), source.data(), source.size());
          out = destination;
        });
    return out;
  };
  try {
    pending_loads_.push_back({job, index, readers_->Submit(std::move(read))});
  } catch (...) {
    free_load_buffers_.push_back(index);
    throw;
  }
}

void TpExecutor::DrainOneLoad() noexcept {
  auto pending = std::move(pending_loads_.front());
  pending_loads_.pop_front();
  try {
    try {
      CopyStored(pending.instruction, pending.read.get());
    } catch (const std::exception& exception) {
      Logger::Warn("tp", std::string("event=tp_peer_store_failed op=") +
                             std::string(OpName(pending.instruction.op)) +
                             " reason=" + exception.what());
      failed_restores_.insert(pending.instruction.state);
    }
  } catch (...) {
    failed_restores_.insert(pending.instruction.state);
  }
  free_load_buffers_.push_back(pending.buffer);
}

void TpExecutor::DrainLoads() noexcept {
  if (pending_loads_.empty()) {
    return;
  }
  while (!pending_loads_.empty()) {
    DrainOneLoad();
  }
  // Idle buffers sit outside the store's budget: keep a few for the next
  // restore and free the rest.
  constexpr std::size_t kKeptBytes = std::size_t{64} << 20;
  std::size_t kept = 0;
  const std::lock_guard<std::mutex> lock(load_buffer_mutex_);
  for (auto& buffer : load_buffers_) {
    kept += buffer.bytes.size();
    if (kept > kKeptBytes) {
      kept -= buffer.bytes.size();
      buffer = {};
    }
  }
}

const cache::ComponentDescriptor& TpExecutor::Descriptor(
    cache::ComponentId id) const {
  for (const auto& descriptor : adapter_->Components()) {
    if (descriptor.id == id) {
      return descriptor;
    }
  }
  throw std::invalid_argument("TP transfer names no component");
}

bool TpExecutor::FinishPeerStore(std::chrono::milliseconds bound,
                                 bool peer_ended) {
  const auto start = std::chrono::steady_clock::now();
  // Rank 0's last notices first, then no thread but the store's writer
  // touches the store. After its goodbye rank 0 closes the bulk connection
  // once its last notice is out, so this waits for that within `bound`;
  // otherwise rank 0 may still run, and the connection waits only a moment.
  bool notices = true;
  if (peer_ended && bulk_ != nullptr && !bulk_->AwaitEnd(bound)) {
    Logger::Warn("tp", "event=tp_peer_notices_incomplete");
    notices = false;
  }
  bulk_.reset();
  readers_.reset();
  const auto dropped = store_->DropSpillWrites();
  const auto elapsed_ms = [&] {
    return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
                              .count());
  };
  bool done = false;
  for (;;) {
    const auto stats = store_->Snapshot();
    Logger::Info(
        "tp", "event=tp_peer_store_flushing pending_writes=" +
                  std::to_string(stats.queued_writes) +
                  " pending_bytes=" + std::to_string(stats.queued_write_bytes) +
                  " dropped_spills=" + std::to_string(dropped) +
                  " elapsed_ms=" + elapsed_ms());
    const auto left = bound - (std::chrono::steady_clock::now() - start);
    if (left <= std::chrono::steady_clock::duration::zero()) {
      break;
    }
    // Progress every 5 seconds while the writer works through the queue.
    if (store_->Flush(std::min<std::chrono::milliseconds>(
            std::chrono::duration_cast<std::chrono::milliseconds>(left),
            std::chrono::seconds(5)))) {
      done = true;
      break;
    }
  }
  Logger::Info("tp", std::string("event=tp_peer_store_flushed complete=") +
                         (done ? "true" : "false") +
                         " elapsed_ms=" + elapsed_ms());
  if (!done) {
    return false;
  }
  // Closing the store rewrites an index cut back after a failed append. Its
  // queues are empty, so this is quick; a closing store that still hangs is
  // left to the process exit.
  auto closed = std::make_shared<std::promise<void>>();
  auto finished = closed->get_future();
  std::thread close([store = std::move(store_), closed]() mutable {
    store.reset();
    closed->set_value();
  });
  const auto left =
      std::max(bound - (std::chrono::steady_clock::now() - start),
               std::chrono::steady_clock::duration(std::chrono::seconds(5)));
  if (finished.wait_for(left) != std::future_status::ready) {
    close.detach();
    Logger::Warn("tp", "event=tp_peer_store_close_incomplete");
    return false;
  }
  close.join();
  return notices;
}

std::size_t PeerCacheOffer(const ext::TextRunnerResourceClaim& claim,
                           std::size_t sessions) {
  const auto ceiling = claim.retained_snapshot_ceiling_bytes.value_or(
      claim.retained_snapshot_capacity_bytes.value_or(0));
  return claim.expert_cache.store
             ? std::min(ceiling, ext::AutomaticRetainedBytes(claim, sessions))
             : ceiling;
}

TpExecutor::TpExecutor(
    std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
    std::shared_ptr<TpBulkSocket> bulk, std::shared_ptr<TpCallScope> scope,
    cache::TpPeerStoreOptions store, std::optional<std::size_t> load_read_ahead,
    bool peer_budget, std::chrono::milliseconds budget_timeout,
    std::shared_ptr<const TextLoraRegistry> lora_registry)
    : runner_(std::move(runner)),
      lora_registry_(std::move(lora_registry)),
      scope_(std::move(scope)) {
  if (runner_ == nullptr || state_count == 0 || bulk == nullptr) {
    throw std::invalid_argument(
        "TP executor needs a runner, a state and a bulk connection");
  }
  // A runner without TP2 hooks has the defaults: no prompt context transfers,
  // and a planned call fails.
  static const ext::experimental::TpTextRunner kNoHooks;
  const auto* hooks = ext::experimental::TpHooks(*runner_);
  tp_ = hooks != nullptr ? hooks : &kNoHooks;
  // The store's pool is bounded by its committed backing, not by the ledger.
  constexpr std::size_t kUnlimited = std::size_t{1} << 62;
  ledger_ = std::make_unique<cache::ResourceLedger>(
      cache::ResourceLimits{kUnlimited, kUnlimited, kUnlimited, kUnlimited});
  resources_ = runner_->CreateComponentCacheResources(*ledger_, 0);
  if (resources_ == nullptr || resources_->adapter == nullptr) {
    throw std::runtime_error("TP2 needs a runner with a component cache");
  }
  adapter_ = resources_->adapter.get();
  guard_ = std::make_unique<NoBorrowers>();
  bulk_ = std::make_unique<Bulk>(this, std::move(bulk));
  // Rank 0 sizes its cache from these before either rank allocates a session.
  bulk_->SendHello(adapter_->Components());
  slots_.reserve(state_count);
  states_.reserve(state_count);
  for (std::size_t index = 0; index < state_count; ++index) {
    slots_.push_back(adapter_->CreateSlot(*guard_));
    auto state = runner_->BindComponentState(*adapter_, *slots_.back());
    if (state == nullptr) {
      throw std::runtime_error("TP executor state creation failed");
    }
    states_.push_back(std::move(state));
  }
  choices_.resize(states_.size());
  // As rank 0's cache does: backing is sized and committed once the slots
  // exist, from what the host still holds then.
  const auto claim = runner_->ResourceClaim();
  const auto ceiling = claim.retained_snapshot_ceiling_bytes.value_or(
      claim.retained_snapshot_capacity_bytes.value_or(0));
  // Rank 0 commits its cache's backing once its slots exist too; in
  // automatic mode it sizes that backing within this ceiling.
  std::vector<EarlyNotice> early;
  if (peer_budget) {
    bulk_->SendCeiling(PeerCacheOffer(claim, state_count));
    store.ram_bytes = bulk_->ReceiveBudget(&early, budget_timeout);
  }
  // Only the host's ceiling bounds it here: in automatic mode rank 0 uses
  // its measured size, so the caller passes rank 0's resolved RAM size, or
  // rank 1 could commit up to the ceiling while rank 0 keeps less. A store
  // smaller than rank 0's cache would drop halves rank 0 still holds, and
  // refuse stashes while its copies are being written, which breaks the
  // pair under load: refuse to start instead. Only an explicit RAM cache
  // size on rank 0 can exceed it.
  if (store.ram_bytes > ceiling) {
    throw std::runtime_error(
        "rank 1 can hold " + std::to_string(ceiling) +
        " bytes of cache backing, less than the " +
        std::to_string(store.ram_bytes) +
        " bytes rank 0's cache committed: give rank 0 a smaller "
        "--cache-ram-bytes, leave it automatic, or give rank 1 more free host "
        "memory");
  }
  if (resources_->commit_backing && store.ram_bytes != 0) {
    resources_->commit_backing(store.ram_bytes);
  }
  Logger::Info("tp", "event=tp_peer_store_configured ram_bytes=" +
                         std::to_string(store.ram_bytes) + " disk_mirror=" +
                         (store.disk_directory.empty() ? "off" : "on"));
  // Rank 0's cache does the same for its own experts, if it streams them.
  FitExpertCache(*runner_, claim.expert_cache, *resources_, store.ram_bytes,
                 store.ram_bytes);
  const bool disk_tier = !store.disk_directory.empty();
  store_ = std::make_unique<cache::TpPeerStore>(resources_->allocate,
                                                std::move(store));
  for (const auto& notice : early) {
    if (notice.live) {
      store_->Live(notice.files);
    } else {
      store_->Removed(notice.files.front());
    }
  }
  // Disk loads are separate small reads; reading several ahead overlaps them
  // (zero loads each inline).
  read_ahead_ =
      std::min<std::size_t>(load_read_ahead.value_or(disk_tier ? 8 : 0), 32);
  load_buffers_.resize(read_ahead_);
  for (std::size_t i = read_ahead_; i > 0; --i) {
    free_load_buffers_.push_back(i - 1);
  }
  if (read_ahead_ != 0) {
    readers_ =
        std::make_unique<LoadReaders>(std::min<std::size_t>(read_ahead_, 4));
  }
  Logger::Info("tp",
               "event=tp_load_read_ahead depth=" + std::to_string(read_ahead_));
  bulk_->Start();
  // Rank 0's scheduler prepares its vocabulary before serving; rank 1 would
  // otherwise build its own inside the first constrained request, while rank 0
  // waits for it in the request's first exchange.
  (void)runner_->PrepareConstraintVocabulary();
  if (claim.expert_cache.store) {
    relief_thread_ = std::jthread(
        [this, relief = ExpertCacheRelief(claim.expert_cache.store)](
            std::stop_token stop) { RelieveExperts(std::move(stop), relief); });
  }
  if (peer_budget) {
    bulk_->SendReady();
  }
}

TpExecutor::~TpExecutor() = default;

void TpExecutor::RelieveExperts(std::stop_token stop,
                                ExpertCacheRelief relief) {
  // The scheduler's idle interval on rank 0.
  constexpr std::chrono::seconds kInterval{1};
  std::condition_variable_any wake;
  std::unique_lock<std::mutex> lock(execute_mutex_);
  while (!stop.stop_requested()) {
    (void)wake.wait_for(lock, stop, kInterval, [] { return false; });
    if (stop.stop_requested() || !requests_.empty()) {
      continue;
    }
    try {
      auto sample = ext::SampleHostMemory();
      if (const auto reserve = relief.Reserve(sample)) {
        sample = relief.Sample(sample, *reserve);
        relief.Relieve(sample, *reserve, ext::SampleHostMemory);
      }
    } catch (...) {
      // Keeping that memory until the next interval is still correct.
    }
  }
}

bool TpExecutor::TakeIndex(const TpControlCommand& command,
                           std::string* error) {
  if (command.instruction.index != next_index_) {
    SetError(error, "TP instruction " +
                        std::to_string(command.instruction.index) +
                        " arrived, expected " + std::to_string(next_index_));
    return false;
  }
  ++next_index_;
  return true;
}

TextRunnerState& TpExecutor::StateFor(std::uint32_t id) {
  if (id >= states_.size()) {
    throw std::out_of_range("TP instruction names state " + std::to_string(id) +
                            " of " + std::to_string(states_.size()));
  }
  return *states_[id];
}

void TpExecutor::ChooseEagerly(std::uint32_t id) noexcept {
  // Right after the forward, while rank 0 is still selecting: off the next
  // advance's path. A state without logits (a mid-prompt reuse) has no
  // choice; rank 0 does not select there either.
  auto& choice = choices_[id];
  choice.reset();
  try {
    sampling::SamplerState greedy{sampling::SamplingConfig{}};
    const auto selection = runner_->SelectNext(*states_[id], greedy);
    choice = OwnChoice{.stop = selection.stop, .token = selection.token};
  } catch (...) {
  }
}

void TpExecutor::CheckGreedy(Request& request, std::uint32_t id,
                             TextRunnerToken token, const std::string& where) {
  // Rank 0 selected `token` from these logits just before sending it. Without
  // an eager choice, rank 1 chooses now.
  auto choice = std::exchange(choices_[id], std::nullopt);
  std::string failure;
  if (!choice.has_value()) {
    try {
      sampling::SamplerState greedy{sampling::SamplingConfig{}};
      const auto selection = runner_->SelectNext(*states_[id], greedy);
      choice = OwnChoice{.stop = selection.stop, .token = selection.token};
    } catch (const std::exception& exception) {
      failure = std::string("could not select (") + exception.what() + ")";
    } catch (...) {
      failure = "could not select";
    }
  }
  if (choice.has_value()) {
    if (!choice->stop && choice->token == token) {
      return;
    }
    failure = choice->stop ? std::string("stopped")
                           : "selected token " + std::to_string(choice->token);
  }
  request.Note("rank 1 " + failure + " where rank 0 advanced token " +
               std::to_string(token) + where);
}

bool TpExecutor::BeginScope(std::uint64_t index, std::string* error) {
  std::string scope_error;
  if (scope_ != nullptr && !scope_->Begin(index, &scope_error)) {
    SetError(error, "TP collective scope bind failed: " + scope_error);
    return false;
  }
  return true;
}

bool TpExecutor::EndScope(std::uint64_t index, std::string* error) {
  std::string scope_error;
  if (scope_ != nullptr && !scope_->End(index, &scope_error)) {
    SetError(error, "TP collective scope release failed: " + scope_error);
    return false;
  }
  return true;
}

bool TpExecutor::Execute(const TpControlCommand& command,
                         const Respond& respond, std::string* error) {
  // Anything that escapes a call's own handling breaks the pair, as a
  // protocol failure does: a caller cannot tell how far the command got.
  const std::lock_guard<std::mutex> lock(execute_mutex_);
  try {
    return ExecuteCommand(command, respond, error);
  } catch (const std::exception& exception) {
    SetError(error, std::string("TP worker failed: ") + exception.what());
  } catch (...) {
    SetError(error, "TP worker failed");
  }
  return false;
}

bool TpExecutor::ExecuteCommand(const TpControlCommand& command,
                                const Respond& respond, std::string* error) {
  if (const auto failure = bulk_->Failure(); !failure.empty()) {
    SetError(error, failure);
    return false;
  }
  // Queued loads land before anything else runs, in their channel order.
  if (command.kind == TpControlCommandKind::kSingle ||
      command.instruction.op != TpInstructionOp::kLoadStashed) {
    DrainLoads();
  }
  if (command.kind == TpControlCommandKind::kSingle) {
    return Open(command, error);
  }
  if (!TakeIndex(command, error)) {
    return false;
  }
  const auto& instruction = command.instruction;
  // Kept checkpoints serve only the copies that follow their prefill.
  if (RunsForward(instruction.op) ||
      (instruction.op != TpInstructionOp::kStash &&
       kept_state_ == instruction.state)) {
    kept_state_.reset();
  }
  // Rank 0 sends a multi-token decode only with its draft counts: without
  // them each rank would choose its own cycle width.
  if ((instruction.op == TpInstructionOp::kDecode && instruction.drafts == 0) ||
      (instruction.op == TpInstructionOp::kDecodeBatch &&
       instruction.batch_drafts == 0 &&
       std::ranges::any_of(instruction.batch, [](const TpBatchMember& member) {
         return member.drafts == 0;
       }))) {
    SetError(error, "TP instruction " + std::to_string(instruction.index) +
                        " decodes without rank 0's draft count");
    return false;
  }
  // Any other call on a state outdates the choice made from its logits; an
  // advance consumes it, and the calls that leave fresh logits choose again.
  // A stash only copies rows out (rank 0 may stash a prompt-end checkpoint
  // before the first advance), and a batch names its states in its members.
  const bool advance = instruction.op == TpInstructionOp::kAdvance ||
                       instruction.op == TpInstructionOp::kAdvanceBatch;
  if (!advance && instruction.batch.empty() &&
      instruction.op != TpInstructionOp::kEnd &&
      instruction.op != TpInstructionOp::kStash &&
      instruction.state < choices_.size()) {
    choices_[instruction.state].reset();
  }
  for (const auto& member : instruction.batch) {
    if (!advance && member.state < choices_.size()) {
      choices_[member.state].reset();
    }
  }
  if (instruction.op == TpInstructionOp::kBeginRestore ||
      instruction.op == TpInstructionOp::kValidate ||
      instruction.op == TpInstructionOp::kReconcile ||
      instruction.op == TpInstructionOp::kStash ||
      instruction.op == TpInstructionOp::kLoadStashed) {
    return ExecuteCacheOp(command.sequence, instruction, respond, error);
  }
  if (instruction.op == TpInstructionOp::kAdvanceBatch ||
      instruction.op == TpInstructionOp::kDecodeBatch) {
    return ExecuteBatch(instruction, error);
  }
  if (command.sequence == 0) {
    return ExecuteIdle(instruction, error);
  }
  const auto found = requests_.find(command.sequence);
  if (found == requests_.end()) {
    SetError(error, "TP instruction names request " +
                        std::to_string(command.sequence) +
                        ", which is not open");
    return false;
  }
  auto& request = *found->second;
  if (instruction.op != TpInstructionOp::kEnd) {
    return ExecuteCall(command.sequence, request, instruction, respond, error);
  }
  if (request.failure.empty() &&
      (instruction.count != request.count ||
       instruction.digest != request.digest.value())) {
    request.failure = "TP ranks ran different model calls: rank 0 made " +
                      std::to_string(instruction.count) + " with digest " +
                      Hex(instruction.digest) + ", rank 1 made " +
                      std::to_string(request.count) + " with digest " +
                      Hex(request.digest.value());
  }
  TpControlResponse response{.sequence = command.sequence,
                             .error = std::move(request.failure)};
  if (response.error.size() > (1U << 20)) {
    response.error.resize(1U << 20);
  }
  requests_.erase(found);
  return respond(response, error);
}

bool TpExecutor::Open(const TpControlCommand& begin, std::string* error) {
  if (begin.sequence == 0 || requests_.contains(begin.sequence)) {
    SetError(error, "TP request " + std::to_string(begin.sequence) +
                        " is unnamed or already open");
    return false;
  }
  std::vector<TextRunnerToken> prompt;
  prompt.reserve(begin.prompt_tokens.size());
  for (const auto token : begin.prompt_tokens) {
    if (token < 0) {
      SetError(error, "TP request prompt holds a negative token");
      return false;
    }
    prompt.push_back(static_cast<TextRunnerToken>(token));
  }
  // A LoRA selection rank 1 cannot resolve breaks the pair: rank 0 already
  // validated it against the same registered adapters.
  LoraSnapshot lora;
  if (!begin.lora.empty()) {
    std::string lora_error;
    if (lora_registry_ == nullptr) {
      lora_error = "rank 1 has no registered LoRA adapters";
    } else {
      try {
        lora = lora_registry_->ResolveExplicit(begin.lora);
      } catch (const std::exception& exception) {
        lora_error = exception.what();
      }
    }
    if (!lora_error.empty()) {
      const auto reason =
          "TP request " + std::to_string(begin.sequence) +
          " has a LoRA selection rank 1 could not resolve: " + lora_error;
      if (scope_ != nullptr) {
        // Rank 0 may already wait in the request's first exchange.
        scope_->Abort(reason);
      }
      SetError(error, reason);
      return false;
    }
  }
  // A reasoning budget rank 1 cannot rebuild fails the request, not the pair.
  // A constraint it cannot rebuild breaks the pair: rank 0 builds it from the
  // same source with the same code, so the ranks have diverged, and rank 0
  // treats the constraint's runtime failures as shared on the promise that
  // this rank holds it.
  auto sampling = begin.sampling;
  std::string constraint_error;
  if (begin.constraint_source) {
    try {
      sampling.constraint =
          RebuildConstraint(*begin.constraint_source, *runner_);
    } catch (const std::exception& exception) {
      constraint_error = exception.what();
    }
  }
  std::string budget_error;
  if (begin.reasoning_budget) {
    try {
      sampling.reasoning_budget = runner_->BuildReasoningBudget(
          *begin.reasoning_budget, prompt, begin.reasoning_initial);
    } catch (const std::exception& exception) {
      budget_error = exception.what();
    } catch (...) {
      budget_error = "unknown error";
    }
  }
  std::unique_ptr<Request> request;
  std::string sampler_error;
  try {
    request = std::make_unique<Request>(begin, sampling, prompt);
  } catch (...) {
    sampler_error = Describe(std::current_exception());
  }
  if (begin.constraint_source &&
      (!constraint_error.empty() || request == nullptr)) {
    const auto reason =
        "TP request " + std::to_string(begin.sequence) +
        (constraint_error.empty()
             ? " has a constraint rank 1 could not build a sampler for: " +
                   sampler_error
             : " has a constraint rank 1 could not rebuild: " +
                   constraint_error);
    if (scope_ != nullptr) {
      // Rank 0 may already wait in the request's first exchange.
      scope_->Abort(reason);
    }
    SetError(error, reason);
    return false;
  }
  if (request == nullptr) {
    // Its calls still run, on the request's plain sampler, so the stream
    // stays in step; the request fails.
    auto plain = begin.sampling;
    plain.constraint = nullptr;
    plain.reasoning_budget = nullptr;
    request = std::make_unique<Request>(begin, plain, std::move(prompt));
    request->Note("rank 1 could not build the request's sampler: " +
                  sampler_error);
  }
  if (!budget_error.empty()) {
    request->Note("rank 1 could not rebuild the request's reasoning budget: " +
                  budget_error);
  }
  if (begin.reasoning_budget && sampling.reasoning_budget == nullptr) {
    request->Note("rank 1 could not rebuild the request's reasoning budget");
  }
  if (!begin.prompt_context.empty()) {
    // A context rank 1 cannot rebuild fails the request, not the pair: its
    // calls still run, and the digest reports the difference.
    try {
      request->images = tp_->DecodePromptContext(begin.prompt_context);
    } catch (const std::exception& exception) {
      request->Note(std::string("rank 1 prompt context is invalid: ") +
                    exception.what());
    }
  }
  request->lora = std::move(lora);
  requests_.emplace(begin.sequence, std::move(request));
  return true;
}

bool TpExecutor::ExecuteIdle(const TpInstruction& instruction,
                             std::string* error) {
  if (instruction.op != TpInstructionOp::kInvalidate &&
      instruction.op != TpInstructionOp::kPromptContext &&
      instruction.op != TpInstructionOp::kInstallLora) {
    SetError(error, "TP worker received a model call outside a request");
    return false;
  }
  try {
    if (instruction.op == TpInstructionOp::kPromptContext) {
      runner_->SetPromptContext(StateFor(instruction.state), nullptr);
    } else if (instruction.op == TpInstructionOp::kInstallLora) {
      if (auto* capability = runner_->TextLora()) {
        capability->Install(StateFor(instruction.state), nullptr);
      }
    } else {
      // A restore rank 0 abandoned leaves the slot refusing execution; this
      // rank's adapter makes it an empty slot again.
      StateFor(instruction.state).Invalidate();
    }
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
  return true;
}

bool TpExecutor::ExecuteCacheOp(std::uint64_t sequence,
                                const TpInstruction& instruction,
                                const Respond& respond, std::string* error) {
  std::string call_error;
  try {
    if (instruction.state >= slots_.size()) {
      throw std::out_of_range("TP cache instruction names no slot");
    }
    auto& slot = *slots_[instruction.state];
    std::vector<cache::ComponentPosition> positions;
    positions.reserve(instruction.positions.size());
    for (const auto& [component, rows] : instruction.positions) {
      positions.push_back({{component}, rows});
    }
    switch (instruction.op) {
      case TpInstructionOp::kBeginRestore:
        failed_restores_.erase(instruction.state);
        adapter_->BeginRestore(slot, positions);
        break;
      case TpInstructionOp::kValidate:
        if (failed_restores_.erase(instruction.state) != 0) {
          throw std::runtime_error("rank 1 could not load its stored state");
        }
        if (!adapter_->Validate(slot, positions)) {
          throw std::runtime_error("rank 1 refused the restored state");
        }
        break;
      case TpInstructionOp::kReconcile:
        runner_->ReconcileComponentState(StateFor(instruction.state),
                                         instruction.first);
        break;
      case TpInstructionOp::kStash:
      case TpInstructionOp::kLoadStashed:
        // Unanswered: a failed stash leaves its key missing, and a failed
        // load fails the restore's validation.
        try {
          // Only disk reads go ahead; a RAM copy loads inline as before,
          // after the queued loads, so the copies keep the channel order.
          if (instruction.op == TpInstructionOp::kLoadStashed &&
              read_ahead_ != 0 && !store_->InRam(instruction.key)) {
            QueueLoad(instruction);
          } else {
            if (instruction.op == TpInstructionOp::kLoadStashed) {
              DrainLoads();
            }
            RunStored(instruction);
          }
        } catch (const std::exception& exception) {
          Logger::Warn("tp", std::string("event=tp_peer_store_failed op=") +
                                 std::string(OpName(instruction.op)) +
                                 " reason=" + exception.what());
          if (instruction.op == TpInstructionOp::kLoadStashed) {
            failed_restores_.insert(instruction.state);
          }
        }
        break;
      default:
        throw std::logic_error("not a TP cache instruction");
    }
  } catch (const std::exception& exception) {
    call_error = "rank 1 " + std::string(OpName(instruction.op)) +
                 " failed: " + exception.what();
  }
  if (TpCacheAcknowledged(instruction.op)) {
    return respond({.instruction_index = instruction.index,
                    .sequence = sequence,
                    .error = call_error,
                    .kind = TpControlResponseKind::kInstruction},
                   error);
  }
  if (!call_error.empty()) {
    SetError(error, call_error);
    return false;
  }
  return true;
}

bool TpExecutor::ExecuteCall(std::uint64_t sequence, Request& request,
                             const TpInstruction& instruction,
                             const Respond& respond, std::string* error) {
  ++request.count;
  const bool prompt_fits = instruction.prompt_size <= request.prompt.size();
  const auto prefill_prompt =
      instruction.op == TpInstructionOp::kPrefill && prompt_fits
          ? std::span<const TextRunnerToken>(request.prompt)
                .first(instruction.prompt_size)
          : std::span<const TextRunnerToken>{};
  DigestTpCall(request.digest, instruction, prefill_prompt);
  const bool forward = RunsForward(instruction.op);
  if (forward && !BeginScope(instruction.index, error)) {
    return false;
  }
  std::string call_error;
  // A constraint's runtime failure in a decode under the request's
  // constraint, which rank 0 meets at the same point: the scope ends cleanly
  // and the request alone fails. Elsewhere it breaks the pair, as on rank 0.
  bool mirrored_failure = false;
  // The call left logits rank 0 selects from next: choose after the scope.
  bool choose = false;
  // The sampler follows the call's tokens after the scope: a constraint that
  // refuses one fails the request, as on rank 0, not the pair.
  std::optional<TextRunnerToken> accept_token;
  std::optional<TextDecodeStep> decoded;
  try {
    auto& state = StateFor(instruction.state);
    // Multi-token cycles stop at EOS unless the request ignores it, on both
    // ranks alike.
    state.SetStopAtEos(request.stop_at_eos);
    switch (instruction.op) {
      case TpInstructionOp::kReuse:
        if (!prompt_fits)
          throw std::invalid_argument("reuse exceeds request prompt");
        runner_->PreparePrefixReuse(
            state, std::span<const TextRunnerToken>(request.prompt)
                       .first(instruction.prompt_size));
        request.digest.Add(runner_->CheckpointPosition(state));
        break;
      case TpInstructionOp::kCancelPrepare:
        runner_->PrepareCancellation(state);
        break;
      case TpInstructionOp::kPromptContext:
        DigestTpContext(request.digest, request.images);
        runner_->SetPromptContext(state, request.images);
        break;
      case TpInstructionOp::kInstallLora: {
        const auto terms =
            request.lora != nullptr ? request.lora->terms : nullptr;
        DigestTpLora(request.digest, terms);
        auto* capability = runner_->TextLora();
        if (capability == nullptr) {
          throw std::invalid_argument(
              "TP worker runner does not support text LoRA");
        }
        capability->Install(state, terms);
        break;
      }
      case TpInstructionOp::kInvalidate:
        state.Invalidate();
        break;
      case TpInstructionOp::kPrefill: {
        if (!prompt_fits) {
          throw std::invalid_argument("prefill exceeds the request prompt");
        }
        struct ClearLookahead {
          TextRunnerState& state;
          ~ClearLookahead() { state.SetPrefillLookahead({}); }
        } clear_lookahead{state};
        // Rank 0's prompt end, which may lie past the lookahead (the pool's
        // lookahead stops at the next checkpoint).
        state.SetPrefillPromptEnd(instruction.prompt_end);
        state.SetPrefillLookahead(
            std::span<const TextRunnerToken>(request.prompt)
                .subspan(instruction.prompt_size)
                .first(std::min<std::size_t>(
                    instruction.lookahead,
                    request.prompt.size() - instruction.prompt_size)));
        // Rank 0's plan of the pass's shape, which it chose from its own
        // free memory.
        std::vector<std::size_t> boundaries;
        for (const auto& [component, rows] : instruction.positions) {
          boundaries.push_back(rows);
        }
        const auto step =
            !boundaries.empty()
                ? tp_->PrefillKeeping(state, prefill_prompt, instruction.offset,
                                      instruction.count, boundaries)
            : instruction.prefill_plan != 0
                ? tp_->PrefillPlanned(state, prefill_prompt, instruction.offset,
                                      instruction.count,
                                      instruction.prefill_plan - 1)
                : runner_->Prefill(state, prefill_prompt, instruction.offset,
                                   instruction.count);
        DigestTpPrefill(request.digest, step,
                        runner_->CheckpointPosition(state));
        if (!boundaries.empty()) {
          kept_state_ = instruction.state;
        }
        // Rank 0 selects next.
        choose = request.greedy && step.decode_ready;
        break;
      }
      case TpInstructionOp::kAdvance: {
        const auto token = static_cast<TextRunnerToken>(instruction.token);
        if (request.greedy) {
          CheckGreedy(request, instruction.state, token,
                      " at instruction " + std::to_string(instruction.index));
        }
        runner_->Advance(state, token);
        accept_token = token;
        break;
      }
      case TpInstructionOp::kDecode: {
        request.sampler.RestoreDrawState(
            DrawFromWire(instruction.rng, instruction.pending));
        // Rank 0's draft count, which it chose from its own history
        // (ExecuteCommand refuses a decode without one).
        decoded = tp_->DecodeStepPlanned(
            state, instruction.count, request.sampler, instruction.drafts - 1);
        break;
      }
      case TpInstructionOp::kAdvanceBatch:
      case TpInstructionOp::kDecodeBatch:
      case TpInstructionOp::kBeginRestore:
      case TpInstructionOp::kValidate:
      case TpInstructionOp::kReconcile:
      case TpInstructionOp::kStash:
      case TpInstructionOp::kLoadStashed:
      case TpInstructionOp::kEnd:
      case TpInstructionOp::kNone:
        throw std::logic_error("TP instruction has no model call");
    }
  } catch (const sampling::ConstraintRuntimeError&) {
    mirrored_failure = instruction.op == TpInstructionOp::kDecode &&
                       request.sampler.config().constraint != nullptr;
    call_error = "rank 1 " + std::string(OpName(instruction.op)) +
                 " failed: " + Describe(std::current_exception());
    DigestTpFailure(request.digest);
    request.Note(call_error);
  } catch (const sampling::NonfiniteLogits&) {
    mirrored_failure = forward && request.lora_active();
    call_error = "rank 1 " + std::string(OpName(instruction.op)) +
                 " failed: " + Describe(std::current_exception());
    DigestTpFailure(request.digest);
    request.Note(call_error);
  } catch (...) {
    call_error = "rank 1 " + std::string(OpName(instruction.op)) +
                 " failed: " + Describe(std::current_exception());
    DigestTpFailure(request.digest);
    request.Note(call_error);
  }
  if (forward && !call_error.empty() && !mirrored_failure &&
      scope_ != nullptr) {
    // Rank 0 may wait in an exchange this rank never made: fail it now
    // instead of at its exchange timeout, and stop serving the pair.
    scope_->Abort(call_error);
    SetError(error, call_error);
    return false;
  }
  if (forward && !EndScope(instruction.index, error)) {
    if (!call_error.empty() && error != nullptr) {
      *error = call_error + "; " + *error;
    }
    return false;
  }
  if (call_error.empty() && (accept_token || decoded)) {
    try {
      auto& state = StateFor(instruction.state);
      if (accept_token) {
        request.sampler.Accept(*accept_token);
        DigestTpAdvance(request.digest, runner_->CheckpointPosition(state));
        choose = request.greedy;
      } else {
        for (const auto& selection : decoded->selections) {
          request.sampler.Accept(selection.token);
        }
        // Rank 0 usually decodes again, so a choice here would be wasted;
        // an advance that follows selects on the spot.
        DigestTpDecode(request.digest, *decoded,
                       runner_->CheckpointPosition(state));
      }
    } catch (...) {
      call_error = "rank 1 " + std::string(OpName(instruction.op)) +
                   " failed: " + Describe(std::current_exception());
      DigestTpFailure(request.digest);
      request.Note(call_error);
    }
  }
  if (!call_error.empty() && !runner_->DeviceUsable()) {
    // A lost device fails every later call too: break the pair now.
    SetError(error, call_error + "; rank 1's device is lost");
    return false;
  }
  // Outside the collective scope, while rank 0 selects. A reuse (which rank
  // 0 awaits) leaves it to the advance's on-the-spot select.
  if (choose && call_error.empty()) {
    ChooseEagerly(instruction.state);
  }
  if (TpCacheAcknowledged(instruction.op)) {
    const TpControlResponse response{
        .instruction_index = instruction.index,
        .sequence = sequence,
        .error = call_error,
        .kind = TpControlResponseKind::kInstruction};
    return respond(response, error);
  }
  return true;
}

bool TpExecutor::ExecuteBatch(const TpInstruction& instruction,
                              std::string* error) {
  // Every member must name an open request and a state: a batch that does
  // not is a broken stream, not a failed call.
  std::vector<Request*> members;
  members.reserve(instruction.batch.size());
  for (const auto& member : instruction.batch) {
    const auto found = requests_.find(member.sequence);
    if (found == requests_.end() || member.state >= states_.size()) {
      SetError(error, "TP batch member names request " +
                          std::to_string(member.sequence) + " and state " +
                          std::to_string(member.state) +
                          ", which are not open");
      return false;
    }
    members.push_back(found->second.get());
  }
  const bool decode = instruction.op == TpInstructionOp::kDecodeBatch;
  std::vector<std::exception_ptr> failures(members.size());
  std::vector<TextRunnerAdvance> advances;
  std::vector<TextRunnerDecode> decodes;
  std::vector<std::uint32_t> member_plans;
  if (decode) {
    decodes.reserve(members.size());
  } else {
    advances.reserve(members.size());
  }
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto& member = instruction.batch[index];
    auto& request = *members[index];
    ++request.count;
    DigestTpCall(request.digest, MemberCall(instruction.op, member));
    if (decode) {
      try {
        request.sampler.RestoreDrawState(
            DrawFromWire(member.rng, member.pending));
      } catch (...) {
        // The member still runs, so the batch matches rank 0's; it fails.
        request.Note("rank 1 could not restore the draw state: " +
                     Describe(std::current_exception()));
      }
      decodes.push_back({.state = *states_[member.state],
                         .max_tokens = member.count,
                         .sampler = request.sampler});
      // Without a shared plan every member has its own (ExecuteCommand).
      if (instruction.batch_drafts == 0)
        member_plans.push_back(member.drafts - 1);
      continue;
    }
    const auto token = static_cast<TextRunnerToken>(member.token);
    if (request.greedy) {
      CheckGreedy(
          request, member.state, token,
          " in batched instruction " + std::to_string(instruction.index));
    }
    advances.push_back({.state = *states_[member.state],
                        .token = token,
                        .failure = &failures[index]});
  }
  if (!BeginScope(instruction.index, error)) {
    return false;
  }
  std::vector<TextDecodeStep> steps;
  std::string batch_error;
  bool mirrored_failure = false;
  try {
    if (decode) {
      // Rank 0's draft count, which it chose from its own timings.
      const auto plan =
          instruction.batch_drafts != 0
              ? std::optional<std::uint32_t>(instruction.batch_drafts - 1)
              : std::nullopt;
      steps = tp_->DecodeBatchPlanned(decodes, plan, member_plans);
      if (steps.size() != members.size()) {
        throw std::runtime_error(
            "text runner returned an invalid decode batch size");
      }
      for (std::size_t index = 0; index < members.size(); ++index) {
        failures[index] = steps[index].failure;
      }
    } else {
      runner_->AdvanceBatch(advances);
    }
  } catch (...) {
    // The batch failed as a whole, including members it had run.
    const auto failure = std::current_exception();
    try {
      std::rethrow_exception(failure);
    } catch (const sampling::ConstraintRuntimeError&) {
      // Shared only in a decode under a member's constraint, as on rank 0.
      mirrored_failure =
          decode && std::ranges::any_of(members, [](const Request* member) {
            return member->sampler.config().constraint != nullptr;
          });
    } catch (const sampling::NonfiniteLogits&) {
      mirrored_failure = std::ranges::any_of(
          members, [](const Request* member) { return member->lora_active(); });
    } catch (...) {
    }
    batch_error = "rank 1 " + std::string(OpName(instruction.op)) +
                  " failed: " + Describe(failure);
    for (auto& member : failures) {
      if (!member) {
        member = failure;
      }
    }
  }
  // A member's failure rank 0 may not share breaks the pair too.
  for (std::size_t index = 0; batch_error.empty() && index < members.size();
       ++index) {
    batch_error = UnsharedMemberFailure(
        index, failures[index],
        decode && members[index]->sampler.config().constraint != nullptr,
        members[index]->lora_active());
  }
  if (!batch_error.empty() && !mirrored_failure && scope_ != nullptr) {
    // As in ExecuteCall: rank 0 may wait in an exchange this rank never made.
    scope_->Abort(batch_error);
    SetError(error, batch_error);
    return false;
  }
  if (!EndScope(instruction.index, error)) {
    return false;
  }
  if (std::ranges::any_of(failures,
                          [](const auto& f) { return f != nullptr; }) &&
      !runner_->DeviceUsable()) {
    SetError(error, "rank 1 " + std::string(OpName(instruction.op)) +
                        " failed and its device is lost");
    return false;
  }
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto& member = instruction.batch[index];
    auto& request = *members[index];
    auto& state = *states_[member.state];
    if (failures[index]) {
      DigestTpFailure(request.digest);
      request.Note("rank 1 " + std::string(OpName(instruction.op)) +
                   " failed: " + Describe(failures[index]));
      continue;
    }
    // As in ExecuteCall: a member whose constraint refuses the token fails
    // its request, not the batch or the pair.
    try {
      if (decode) {
        for (const auto& selection : steps[index].selections) {
          request.sampler.Accept(selection.token);
        }
        DigestTpDecode(request.digest, steps[index],
                       runner_->CheckpointPosition(state));
      } else {
        const auto token = static_cast<TextRunnerToken>(member.token);
        request.sampler.Accept(token);
        DigestTpAdvance(request.digest, runner_->CheckpointPosition(state));
      }
    } catch (...) {
      DigestTpFailure(request.digest);
      request.Note("rank 1 " + std::string(OpName(instruction.op)) +
                   " failed: " + Describe(std::current_exception()));
      continue;
    }
    if (request.greedy && !decode) {
      ChooseEagerly(member.state);
    }
  }
  return true;
}

}  // namespace gufo::server

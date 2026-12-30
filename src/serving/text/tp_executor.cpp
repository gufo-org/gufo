#include "src/serving/text/tp_executor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/disk_observers.hpp"
#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/response_format.hpp"
#include "src/serving/text/tp_executor_detail.hpp"

namespace gufo::server {
namespace {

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

constexpr std::uint64_t kFnvPrime = 0x100000001b3ULL;
/// Recorded in place of a result when a call throws.
constexpr std::uint64_t kFailureMarker = 0xdead'c0de'0000'0001ULL;

[[nodiscard]] std::uint32_t ToWire(std::size_t value, const char* what) {
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error(std::string("TP instruction ") + what +
                              " exceeds the protocol range");
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::int32_t TokenToWire(TextRunnerToken token) {
  if (token >
      static_cast<TextRunnerToken>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("TP2 token exceeds the instruction range");
  }
  return static_cast<std::int32_t>(token);
}

/// The sampler's draw state as a decode instruction carries it.
[[nodiscard]] std::int32_t PendingToWire(
    const sampling::SamplerState::DrawState& draw) {
  if (!draw.pending.has_value()) {
    return -1;
  }
  if (*draw.pending > static_cast<sampling::TokenId>(
                          std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("TP2 pending draw exceeds the protocol range");
  }
  return static_cast<std::int32_t>(*draw.pending);
}

[[nodiscard]] std::vector<cache::ComponentDescriptor> DecodeDescriptors(
    std::span<const std::byte> bytes) {
  std::size_t offset = 0;
  const auto get = [&] {
    if (bytes.size() - offset < 8) {
      throw std::runtime_error("TP rank 1 sent truncated cache components");
    }
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) {
      value |= static_cast<std::uint64_t>(bytes[offset++]) << (8 * i);
    }
    return value;
  };
  const auto count = get();
  if (count > bytes.size() / 56) {
    throw std::runtime_error("TP rank 1 sent invalid cache components");
  }
  std::vector<cache::ComponentDescriptor> out(count);
  for (auto& d : out) {
    d.id.value = static_cast<std::uint32_t>(get());
    d.layout_version = static_cast<std::uint32_t>(get());
    d.kind = static_cast<cache::ComponentKind>(get());
    d.row_bytes = get();
    d.rows_per_chunk = get();
    d.state_bytes = get();
    d.window_rows = get();
  }
  return out;
}

std::uint64_t RandomNonzero() {
  std::random_device device;
  std::uint64_t value = 0;
  while (value == 0)
    value = (std::uint64_t{device()} << 32) ^ device();
  return value;
}

}  // namespace

void TpExecutionDigest::Add(std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    value_ ^= (value >> shift) & 0xffU;
    value_ *= kFnvPrime;
  }
}

void TpExecutionDigest::Add(std::span<const TextRunnerToken> tokens) noexcept {
  Add(tokens.size());
  for (const auto token : tokens) {
    Add(token);
  }
}

void DigestTpCall(TpExecutionDigest& digest, const TpInstruction& instruction,
                  std::span<const TextRunnerToken> prefill_prompt) {
  digest.Add(static_cast<std::uint64_t>(instruction.op));
  digest.Add(instruction.state);
  digest.Add(static_cast<std::uint32_t>(instruction.token));
  digest.Add(instruction.offset);
  digest.Add(instruction.count);
  digest.Add(instruction.prompt_size);
  digest.Add(instruction.rng);
  digest.Add(static_cast<std::uint32_t>(instruction.pending));
  if (instruction.op == TpInstructionOp::kPrefill) {
    digest.Add(prefill_prompt);
    // A runner may shape its passes by the prompt end.
    digest.Add(instruction.prompt_end);
    for (const auto& [component, rows] : instruction.positions) {
      digest.Add(rows);
    }
  }
}

void DigestTpPrefill(TpExecutionDigest& digest, const TextPrefillStep& step,
                     std::size_t checkpoint) {
  digest.Add(step.consumed_tokens);
  digest.Add(step.decode_ready ? 1U : 0U);
  digest.Add(checkpoint);
}

void DigestTpAdvance(TpExecutionDigest& digest, std::size_t checkpoint) {
  digest.Add(checkpoint);
}

void DigestTpDecode(TpExecutionDigest& digest, const TextDecodeStep& step,
                    std::size_t checkpoint) {
  digest.Add(step.selections.size());
  for (const auto& selection : step.selections) {
    digest.Add(selection.token);
    digest.Add(selection.stop ? 1U : 0U);
  }
  digest.Add(step.stop ? 1U : 0U);
  digest.Add(step.draft_tokens);
  digest.Add(step.draft_accepted_tokens);
  digest.Add(checkpoint);
}

void DigestTpFailure(TpExecutionDigest& digest) {
  digest.Add(kFailureMarker);
}

bool TpCacheAcknowledged(TpInstructionOp op) noexcept {
  return op == TpInstructionOp::kBeginRestore ||
         op == TpInstructionOp::kValidate || op == TpInstructionOp::kReuse ||
         op == TpInstructionOp::kCancelPrepare;
}

void TpControlInstructionSink::Synchronize(std::uint64_t sequence,
                                           TpInstruction instruction,
                                           const std::function<void()>& local) {
  const std::lock_guard<std::mutex> lock(mutex_);
  instruction.index = next_index_;
  std::string error;
  if (!broker_->RegisterInstruction(sequence, instruction.index, &error)) {
    throw std::runtime_error(error);
  }
  bool sent = false;
  try {
    sent = channel_->SendCommand({.sequence = sequence,
                                  .kind = TpControlCommandKind::kInstruction,
                                  .instruction = std::move(instruction)},
                                 &error);
  } catch (...) {
    // Never sent: withdraw its acknowledgement, which would otherwise wait
    // for ever and take the next instruction's.
    std::string cancel_error;
    if (!broker_->CancelUnsentInstruction(&cancel_error)) {
      Fail("TP cache instruction withdrawal failed: " + cancel_error);
    }
    throw;
  }
  if (!sent) {
    Fail("TP cache instruction send failed: " + error);
    throw std::runtime_error(error);
  }
  ++next_index_;
  std::exception_ptr local_failure;
  try {
    local();
  } catch (...) {
    local_failure = std::current_exception();
  }
  // Drain even after a local failure: the next instruction must not overtake
  // a worker copy, and its acknowledgement must not become an orphan.
  const bool ok = broker_->WaitForInstruction(&error);
  if (local_failure)
    std::rethrow_exception(local_failure);
  if (!ok)
    throw std::runtime_error("TP cache worker failed: " + error);
}

void TpControlInstructionSink::Fail(const std::string& reason) noexcept {
  try {
    broker_->FailAll(reason);
  } catch (...) {
  }
  channel_->Interrupt();
}

bool TpControlInstructionSink::Send(std::uint64_t sequence,
                                    TpInstruction instruction,
                                    std::uint64_t* index, std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  instruction.index = next_index_;
  const TpControlCommand command{
      .sequence = sequence,
      .kind = TpControlCommandKind::kInstruction,
      .instruction = std::move(instruction),
  };
  if (!channel_->SendCommand(command, error)) {
    return false;
  }
  if (index != nullptr) {
    *index = next_index_;
  }
  ++next_index_;
  return true;
}

/// A rank-0 state paired with the id that names rank 1's corresponding state.
class TpMirroredRunner::State final : public TextRunnerState {
public:
  State(const TpMirroredRunner* owner, std::unique_ptr<TextRunnerState> inner,
        std::uint32_t id)
      : owner_(owner), inner_(std::move(inner)), id_(id) {}

  void Invalidate() noexcept override {
    owner_->SendInvalidate(id_);
    inner_->Invalidate();
  }
  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return inner_->state_account();
  }
  /// Deliberately not forwarded; see `TpMirroredRunner`.
  void SetCancellationCheck(const CancellationCheck&) override {}
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return inner_->MeasuredResources();
  }

  [[nodiscard]] TextRunnerState& inner() const noexcept { return *inner_; }
  [[nodiscard]] std::uint32_t id() const noexcept { return id_; }

private:
  const TpMirroredRunner* owner_;
  std::unique_ptr<TextRunnerState> inner_;
  std::uint32_t id_;
};

/// Binds a forward's collective scope while the forward runs. A scope that
/// cannot be bound or released leaves the pair's collectives untrustworthy, so
/// it fails the channel as well as the call.
class TpMirroredRunner::CallScope {
public:
  /// `constraint_shared`: the call samples under a constraint rank 1 holds
  /// too, so the constraint's runtime failure is met at the same point on
  /// both ranks.
  /// `lora_shared`: the call runs an adapted forward both ranks mirror, so
  /// nonfinite logits are detected on identical gathered logits on both ranks.
  CallScope(const TpMirroredRunner& owner, std::uint64_t index,
            bool constraint_shared = false, bool lora_shared = false)
      : owner_(owner),
        index_(index),
        constraint_shared_(constraint_shared),
        lora_shared_(lora_shared) {
    if (owner_.scope_ == nullptr) {
      return;
    }
    std::string error;
    if (!owner_.scope_->Begin(index_, &error)) {
      Fail("TP collective scope bind failed: " + error);
    }
    bound_ = true;
  }
  CallScope(const CallScope&) = delete;
  CallScope& operator=(const CallScope&) = delete;

  /// Releases the scope once the forward returned.
  void End() {
    if (!bound_) {
      return;
    }
    bound_ = false;
    std::string error;
    if (!owner_.scope_->End(index_, &error)) {
      Fail("TP collective scope release failed: " + error);
    }
  }

  /// Runs the forward and releases the scope once it returned. A forward
  /// that throws a constraint's runtime failure, when rank 1 holds the
  /// constraint and so meets it at the same point, ends the scope cleanly and
  /// fails the request only; any other failure may be this rank's alone (the
  /// peer may wait in an exchange this rank never makes), so it aborts the
  /// pair's collectives and breaks the pair at once.
  template<typename Forward>
  decltype(auto) Run(Forward&& forward) {
    try {
      if constexpr (std::is_void_v<std::invoke_result_t<Forward&>>) {
        forward();
        End();
      } else {
        auto result = forward();
        End();
        return result;
      }
    } catch (...) {
      Settle(std::current_exception());
      throw;
    }
  }

  /// Still bound: a forward threw outside `Run`. Abort, as `Run` does.
  ~CallScope() {
    if (bound_) {
      Settle(nullptr);
    }
  }

private:
  [[noreturn]] void Fail(const std::string& message) const {
    owner_.Fail(message);
    throw std::runtime_error(message);
  }

  void Settle(const std::exception_ptr& failure) noexcept {
    if (!bound_) {
      return;  // End itself failed and already failed the pair
    }
    bound_ = false;
    std::string reason;
    bool mirrored = false;
    try {
      reason =
          "rank 0's call at instruction " + std::to_string(index_) + " failed";
      if (failure) {
        try {
          std::rethrow_exception(failure);
        } catch (const sampling::ConstraintRuntimeError& error) {
          mirrored = constraint_shared_;
          reason += ": " + std::string(error.what());
        } catch (const sampling::NonfiniteLogits& error) {
          mirrored = lora_shared_;
          reason += ": " + std::string(error.what());
        } catch (const std::exception& error) {
          reason += ": " + std::string(error.what());
        } catch (...) {
        }
      }
    } catch (...) {
    }
    if (mirrored) {
      std::string error;
      if (owner_.scope_->End(index_, &error)) {
        return;
      }
      reason += "; TP collective scope release failed: " + error;
    }
    owner_.scope_->Abort(reason);
    owner_.Fail(reason);
  }

  const TpMirroredRunner& owner_;
  std::uint64_t index_;
  bool constraint_shared_;
  bool lora_shared_;
  bool bound_{false};
};

void TpMirroredRunner::SendCacheOp(const TpInstruction& instruction) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!failure_.empty()) {
    throw std::runtime_error("TP instruction channel failed: " + failure_);
  }
  auto sent = instruction;
  if (sent.op == TpInstructionOp::kStash && exposed_ &&
      exposed_->state == sent.state) {
    sent.count = exposed_->index + 1;
  }
  std::string error;
  if (!sink_->Send(0, sent, nullptr, &error)) {
    FailLocked(error.empty() ? "send failed" : error);
    throw std::runtime_error("TP instruction send failed: " + failure_);
  }
}

void TpMirroredRunner::SyncCacheOp(const TpInstruction& instruction) const {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!failure_.empty()) {
      throw std::runtime_error("TP instruction channel failed: " + failure_);
    }
  }
  sink_->Synchronize(0, instruction, [] {});
}

void TpMirroredRunner::Fail(const std::string& reason) const noexcept {
  try {
    const std::lock_guard<std::mutex> lock(mutex_);
    FailLocked(reason);
  } catch (...) {
  }
}

void TpMirroredRunner::FailLocked(const std::string& reason) const noexcept {
  try {
    if (failure_.empty()) {
      failure_ = reason;
    }
  } catch (...) {
  }
  // Rank 1 can no longer be trusted: stop the channel, so waiters for its
  // responses fail now, and wake requests waiting for verdicts.
  sink_->Fail(reason);
  settled_.notify_all();
}

std::uint64_t TpMirroredRunner::ProducerOf(std::uint32_t state) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = producers_.find(state);
  return found != producers_.end() ? found->second : 0;
}

bool TpMirroredRunner::AdoptRestored(std::uint32_t state, std::uint64_t nonce,
                                     std::uint64_t producer) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (nonce != nonce_) {
    // Written by an earlier process, whose verdicts are gone. It finished, and
    // its pair restarted cleanly, or it would never have been kept.
    producers_.erase(state);
    return true;
  }
  if (rejected_.contains(producer)) {
    return false;
  }
  producers_[state] = producer;
  return true;
}

void TpMirroredRunner::ForgetProducer(std::uint32_t state) const noexcept {
  try {
    const std::lock_guard<std::mutex> lock(mutex_);
    producers_.erase(state);
  } catch (...) {
  }
}

/// Rank 0's end of the bulk connection: rank 1's descriptors when it opens,
/// then its cache ceiling once its slots exist, and rank 0's releases after
/// that. Rank 1 sends nothing more, so its end closing means the peer is gone.
class TpMirroredRunner::Bulk {
public:
  Bulk(const TpMirroredRunner* owner, std::shared_ptr<TpBulkSocket> socket)
      : owner_(owner), socket_(std::move(socket)) {
    if (socket_ == nullptr) {
      throw std::invalid_argument("TP mirrored runner needs a bulk connection");
    }
  }
  ~Bulk() { Close(); }

  /// An orderly end: the reader's wake-up is no lost peer.
  void Close() noexcept {
    if (stopping_.exchange(true)) {
      return;
    }
    (void)socket_->Drain(kTpDrainTimeout);
    socket_->Shutdown();
    if (reader_.joinable()) {
      reader_.join();
    }
  }

  /// Rank 1's descriptors, within `timeout`: a peer that never says hello
  /// shuts the connection down then.
  [[nodiscard]] std::vector<cache::ComponentDescriptor> ReceiveHello(
      std::chrono::milliseconds timeout) {
    TpDeadline deadline(timeout, [this] { socket_->Shutdown(); });
    TpBulkHeader header;
    std::string error;
    std::vector<std::byte> bytes;
    bool ok = false;
    try {
      ok = socket_->ReceiveHeader(&header, &error) &&
           header.kind == TpBulkKind::kHello && header.bytes <= (1U << 24);
      if (ok) {
        bytes.resize(header.bytes);
        ok = socket_->ReceivePayload(bytes, &error);
      }
    } catch (...) {
      (void)deadline.Finish();
      throw;
    }
    if (deadline.Finish()) {
      throw std::runtime_error("TP bulk hello did not arrive within " +
                               std::to_string(timeout.count()) + " ms");
    }
    if (!ok) {
      throw std::runtime_error("TP bulk hello failed: " + error);
    }
    return DecodeDescriptors(bytes);
  }

  void Start() {
    reader_ = std::thread([this] { Read(); });
  }

  /// Has rank 1 copy its rows [first, end) of `component` (or its private
  /// state) into its own store under `key`, before its next call.
  void Stash(std::uint32_t state, std::uint32_t component, bool is_private,
             std::uint64_t first, std::uint64_t end, std::uint64_t key) const {
    owner_->SendCacheOp({.op = TpInstructionOp::kStash,
                         .state = state,
                         .component = component,
                         .is_private = is_private ? 1U : 0U,
                         .first = first,
                         .end = end,
                         .key = key});
  }
  /// Has rank 1 load its stored `key`, from entry row `key_first` on, into
  /// rows [first, end) of `component` (or its private state); the restore's
  /// validation reports whether it could.
  void Load(std::uint32_t state, std::uint32_t component, bool is_private,
            std::uint64_t first, std::uint64_t end, std::uint64_t key,
            std::uint64_t key_first) const {
    owner_->SendCacheOp({.op = TpInstructionOp::kLoadStashed,
                         .state = state,
                         .component = component,
                         .is_private = is_private ? 1U : 0U,
                         .first = first,
                         .end = end,
                         .key = key,
                         .key_first = key_first});
  }
  [[nodiscard]] const std::shared_ptr<TpBulkSocket>& Socket() const noexcept {
    return socket_;
  }

  /// Rank 1's cache ceiling (`TpBulkKind::kCeiling`), within `timeout`.
  [[nodiscard]] std::size_t Ceiling(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!arrived_.wait_for(lock, timeout, [&] { return ceiling_ || ended_; })) {
      throw std::runtime_error(
          "rank 1's TP cache ceiling did not arrive within " +
          std::to_string(timeout.count()) + " ms (it may still be loading)");
    }
    if (!ceiling_) {
      throw std::runtime_error(
          "the TP bulk connection ended before rank 1's cache ceiling");
    }
    return *ceiling_;
  }

  /// Returns once rank 1 can run calls (`TpBulkKind::kReady`).
  void AwaitReady(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!arrived_.wait_for(lock, timeout, [&] { return ready_ || ended_; })) {
      throw std::runtime_error("rank 1 did not finish loading within " +
                               std::to_string(timeout.count()) + " ms");
    }
    if (!ready_) {
      throw std::runtime_error(
          "the TP bulk connection ended before rank 1 finished loading: see "
          "rank 1's log");
    }
  }

private:
  void Read() noexcept {
    TpBulkHeader header;
    std::string error;
    while (socket_->ReceiveHeader(&header, &error)) {
      // One ceiling, then one ready notice, without payloads; anything else
      // breaks the protocol.
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (header.bytes == 0 && header.kind == TpBulkKind::kCeiling &&
            !ceiling_) {
          ceiling_ = static_cast<std::size_t>(header.first);
        } else if (header.bytes == 0 && header.kind == TpBulkKind::kReady &&
                   ceiling_ && !ready_) {
          ready_ = true;
        } else {
          error = "unexpected frame";
          break;
        }
      }
      arrived_.notify_all();
    }
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ended_ = true;
    }
    arrived_.notify_all();
    if (!stopping_.load()) {
      owner_->Fail("TP bulk connection lost: " + error);
    }
  }

  const TpMirroredRunner* owner_;
  std::shared_ptr<TpBulkSocket> socket_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::condition_variable arrived_;
  std::optional<std::size_t> ceiling_;
  bool ready_{false};
  bool ended_{false};
  std::thread reader_;
};

/// Sends rank 0's bulk notices (disk files and releases) from one thread, in
/// the order they were posted, so the cache paths that post them (the disk
/// store's removal observer, under its locks, and payload destructors) never
/// wait on the connection. A full queue or a failed send fails the pair.
class TpMirroredRunner::BulkSender {
public:
  static constexpr std::size_t kMaxQueued = std::size_t{1} << 16;

  BulkSender(std::shared_ptr<TpBulkSocket> socket,
             std::function<void(const std::string&)> fail)
      : socket_(std::move(socket)), fail_(std::move(fail)) {
    thread_ = std::thread([this] { Run(); });
  }
  ~BulkSender() { Stop(); }
  BulkSender(const BulkSender&) = delete;
  BulkSender& operator=(const BulkSender&) = delete;

  void Post(const TpBulkHeader& header,
            std::span<const std::byte> payload) noexcept {
    bool full = false;
    try {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || failed_) {
        return;
      }
      if (queue_.size() >= kMaxQueued) {
        failed_ = true;
        queue_.clear();
        full = true;
      } else {
        queue_.push_back({header, {payload.begin(), payload.end()}});
      }
    } catch (...) {
      Failed("TP bulk notice could not be queued");
      return;
    }
    if (full) {
      Notify("TP bulk notices backed up past " + std::to_string(kMaxQueued));
    } else {
      ready_.notify_one();
    }
  }

  /// Sends what is queued, then stops; later posts are dropped.
  void Stop() noexcept {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ && !thread_.joinable()) {
        return;
      }
      stopping_ = true;
    }
    ready_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
    // Waits for a callback another thread is running.
    const std::lock_guard<std::mutex> lock(fail_mutex_);
    fail_ = nullptr;
  }

private:
  struct Notice {
    TpBulkHeader header;
    std::vector<std::byte> payload;
  };
  void Run() noexcept {
    for (;;) {
      Notice notice;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
          return;  // stopping, and everything was sent
        }
        notice = std::move(queue_.front());
        queue_.pop_front();
      }
      std::string error;
      bool sent = false;
      try {
        sent = socket_->Send(notice.header, notice.payload, &error);
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
      }
      if (!sent) {
        Failed("TP bulk notice send failed: " + error);
        return;
      }
    }
  }
  void Failed(const std::string& reason) noexcept {
    try {
      const std::lock_guard<std::mutex> lock(mutex_);
      failed_ = true;
      queue_.clear();
    } catch (...) {
    }
    Notify(reason);
  }
  /// Calls the owner's failure callback, unless Stop cleared it: under
  /// `fail_mutex_`, so Stop never returns while it runs.
  void Notify(const std::string& reason) noexcept {
    const std::lock_guard<std::mutex> lock(fail_mutex_);
    if (fail_) {
      fail_(reason);
    }
  }

  std::shared_ptr<TpBulkSocket> socket_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Notice> queue_;
  std::mutex fail_mutex_;
  std::function<void(const std::string&)> fail_;
  bool stopping_{false};
  bool failed_{false};
  std::thread thread_;
};

/// One execution slot of the pair: rank 0's own, and the id of the slot at the
/// same index on rank 1.
class TpMirroredRunner::PairSlot final : public cache::Slot {
public:
  PairSlot(std::unique_ptr<cache::Slot> slot, std::uint32_t slot_id,
           PairAdapter* adapter)
      : id(slot_id), slot_(std::move(slot)), adapter_(adapter) {}
  ~PairSlot() override;
  [[nodiscard]] bool IsValid() const noexcept override {
    return slot_->IsValid();
  }
  [[nodiscard]] bool ExecutionComplete() const noexcept override {
    return slot_->ExecutionComplete();
  }
  [[nodiscard]] cache::Slot& inner() const noexcept { return *slot_; }

  const std::uint32_t id;
  /// Who produced the rows being restored: the nonce of the writing process
  /// and its request.
  std::array<std::uint64_t, 2> restored{};

private:
  std::unique_ptr<cache::Slot> slot_;
  PairAdapter* adapter_;
};

/// Presents both ranks' execution state to rank 0's cache as one model.
///
/// The components are rank 0's, then rank 1's under ids from `kPeerBase`, then
/// `kProducer`: the request that left the rows, so a checkpoint carries its
/// producer through RAM and disk. Rank 1's components hold references, not
/// bytes: each row (and a private state) is a `PeerRef` naming an entry of
/// rank 1's `TpPeerStore`, which a capture fills on rank 1 (a stash) and a
/// restore reads back there (a load), so rank 1's half never crosses the link.
/// Retention, sharing, eviction and persistence stay upstream's, unchanged,
/// and a checkpoint holds both halves or neither; its references' payloads
/// tell rank 1 when the cache drops them (`CreateComponentCacheResources`).
/// Rank 1's rows are never borrowed.
class TpMirroredRunner::PairAdapter final : public cache::Adapter,
                                            public cache::DiskObserved {
public:
  static constexpr std::uint32_t kPeerBase = 1U << 20;
  static constexpr std::uint32_t kProducer = 1U << 21;
  [[nodiscard]] static bool IsPair(cache::ComponentId id) noexcept {
    return id.value >= kPeerBase;
  }
  /// One row of a rank-1 component, or its private state, in rank 0's cache:
  /// the stored entry and the entry row, checked so that bytes that are not a
  /// reference never reach rank 1 as one.
  struct PeerRef {
    std::uint64_t key{0};
    std::uint32_t row{0};
    std::uint32_t check{0};
  };
  static_assert(sizeof(PeerRef) == 16);
  [[nodiscard]] static std::uint32_t RefCheck(std::uint64_t key,
                                              std::uint32_t row) noexcept {
    return 0x54505246U ^ static_cast<std::uint32_t>(key) ^
           static_cast<std::uint32_t>(key >> 32) ^ (row * 0x9E3779B1U);
  }
  /// Writes references to rows [0, count) of entry `key`.
  static void WriteRefs(std::span<std::byte> bytes, std::uint64_t key) {
    if (bytes.size() % sizeof(PeerRef) != 0) {
      throw std::invalid_argument("TP peer reference buffer is misaligned");
    }
    const auto count = bytes.size() / sizeof(PeerRef);
    for (std::size_t row = 0; row < count; ++row) {
      const PeerRef ref{key, static_cast<std::uint32_t>(row),
                        RefCheck(key, static_cast<std::uint32_t>(row))};
      std::memcpy(bytes.data() + row * sizeof(PeerRef), &ref, sizeof(ref));
    }
  }
  [[nodiscard]] static PeerRef ReadRef(std::span<const std::byte> bytes,
                                       std::size_t row) {
    PeerRef ref;
    std::memcpy(&ref, bytes.data() + row * sizeof(PeerRef), sizeof(ref));
    if (ref.key == 0 || ref.check != RefCheck(ref.key, ref.row)) {
      throw std::runtime_error("TP peer reference is corrupt");
    }
    return ref;
  }
  /// The distinct entries `bytes` refers to, for releasing them.
  [[nodiscard]] static std::vector<std::uint64_t> RefKeys(
      std::span<const std::byte> bytes) {
    std::vector<std::uint64_t> keys;
    for (std::size_t row = 0; row < bytes.size() / sizeof(PeerRef); ++row) {
      PeerRef ref;
      std::memcpy(&ref, bytes.data() + row * sizeof(PeerRef), sizeof(ref));
      if (ref.key != 0 && ref.check == RefCheck(ref.key, ref.row) &&
          std::ranges::find(keys, ref.key) == keys.end()) {
        keys.push_back(ref.key);
      }
    }
    return keys;
  }

  PairAdapter(const TpMirroredRunner* owner,
              std::unique_ptr<cache::Adapter> inner)
      : owner_(owner), inner_(std::move(inner)) {
    const auto own = inner_->Components();
    const auto& peer = owner_->peer_components_;
    if (peer.size() != own.size()) {
      throw std::runtime_error("TP ranks hold different cache components");
    }
    descriptors_.assign(own.begin(), own.end());
    identity_ = inner_->CompatibilityIdentity();
    constexpr std::string_view kMarker = "tp2=pair-v2-peer-store\n";
    identity_.insert(identity_.end(), kMarker.begin(), kMarker.end());
    const auto add = [&](std::uint64_t value) {
      for (unsigned i = 0; i < 8; ++i) {
        identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
      }
    };
    for (std::size_t i = 0; i < own.size(); ++i) {
      if (peer[i].id != own[i].id || peer[i].kind != own[i].kind ||
          peer[i].rows_per_chunk != own[i].rows_per_chunk ||
          own[i].id.value == 0 || own[i].id.value >= kPeerBase) {
        throw std::runtime_error("TP ranks hold different cache components");
      }
      auto descriptor = peer[i];
      descriptor.id.value += kPeerBase;
      // Rank 1's layout keys the cache, though only references are kept.
      add(descriptor.row_bytes);
      add(descriptor.state_bytes);
      if (cache::HasRows(descriptor.kind)) {
        descriptor.row_bytes = sizeof(PeerRef);
      } else {
        descriptor.state_bytes = sizeof(PeerRef);
      }
      descriptors_.push_back(descriptor);
      const auto bytes = [](const cache::ComponentDescriptor& d) {
        return cache::HasRows(d.kind) ? d.row_bytes * d.rows_per_chunk
                                      : d.state_bytes;
      };
      if (largest_.value == 0 || bytes(own[i]) >= largest_bytes_) {
        largest_ = own[i].id;
        largest_bytes_ = bytes(own[i]);
      }
    }
    descriptors_.push_back({.id = {kProducer},
                            .layout_version = 1,
                            .kind = cache::ComponentKind::kPrivateState,
                            .state_bytes = sizeof(PairSlot::restored)});
  }

  [[nodiscard]] cache::Adapter& inner() const noexcept { return *inner_; }
  [[nodiscard]] cache::ComponentId LargestComponent() const noexcept {
    return largest_;
  }
  void Release(std::uint32_t id) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    free_slots_.push_back(id);
  }

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t bytes) const override {
    return inner_->BackingPlan(bytes);
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return inner_->GetCapabilities();
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return descriptors_;
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::optional<std::string> DeviceArch() const override {
    return inner_->DeviceArch();
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    auto slot = inner_->CreateSlot(guard);
    std::uint32_t id = 0;
    bool reused = false;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (!free_slots_.empty()) {
        id = free_slots_.back();
        free_slots_.pop_back();
        reused = true;
      } else {
        id = next_slot_++;
      }
    }
    // The cache replaced a slot it could not reset; rank 1 keeps its own, and
    // empties it.
    if (reused) {
      owner_->SendInvalidate(id);
      owner_->ForgetProducer(id);
    }
    return std::make_unique<PairSlot>(std::move(slot), id, this);
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    auto positions = inner_->Positions(As(slot).inner());
    return WithPeer(std::move(positions));
  }
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override {
    return inner_->PlanPrefill(As(slot).inner(), first, end);
  }
  [[nodiscard]] cache::Rows OptionalCaptureBoundary(
      const cache::Slot& slot, cache::Rows position,
      cache::Rows prompt) const override {
    return inner_->OptionalCaptureBoundary(As(slot).inner(), position, prompt);
  }
  /// A prediction that sizes a capture; the pool asks for one at an aligned
  /// prefill boundary even without in-pass checkpoints.
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot& slot,
                             cache::Rows boundary) const override {
    auto positions =
        inner_->PrefillCheckpointPositions(As(slot).inner(), boundary);
    return positions.empty() ? positions : WithPeer(std::move(positions));
  }
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& pair = As(slot);
    const auto split = Split(positions);
    inner_->BeginRestore(pair.inner(), split.own);
    pair.restored = {};
    owner_->SyncCacheOp({.op = TpInstructionOp::kBeginRestore,
                         .state = pair.id,
                         .positions = split.peer});
  }
  [[nodiscard]] std::vector<cache::RestoredRows> BeginSharedRestore(
      cache::Slot& slot, std::span<const cache::ComponentPosition> positions,
      std::span<const cache::RestoreSource> sources) override {
    auto& pair = As(slot);
    const auto split = Split(positions);
    std::vector<cache::RestoreSource> own_sources;
    own_sources.reserve(sources.size());
    for (const auto& source : sources) {
      if (source.component.value < kPeerBase) {
        own_sources.push_back(source);
      }
    }
    auto restored =
        inner_->BeginSharedRestore(pair.inner(), split.own, own_sources);
    pair.restored = {};
    owner_->SyncCacheOp({.op = TpInstructionOp::kBeginRestore,
                         .state = pair.id,
                         .positions = split.peer});
    return restored;
  }
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& pair = As(slot);
    const auto split = Split(positions);
    if (!inner_->Validate(pair.inner(), split.own)) {
      return false;
    }
    try {
      owner_->SyncCacheOp({.op = TpInstructionOp::kValidate,
                           .state = pair.id,
                           .positions = split.peer});
    } catch (const std::exception& exception) {
      Logger::Warn("tp", std::string("event=tp_restore_refused reason=") +
                             exception.what());
      return false;
    }
    return owner_->AdoptRestored(pair.id, pair.restored[0], pair.restored[1]);
  }
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    auto& pair = As(slot);
    if (!inner_->Invalidate(pair.inner())) {
      return false;
    }
    owner_->SendInvalidate(pair.id);
    owner_->ForgetProducer(pair.id);
    return true;
  }
  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot& slot, cache::ComponentId id,
      std::span<std::byte> bytes, cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream& stream) override {
    const auto& pair = As(slot);
    if (id.value == kProducer) {
      const std::array<std::uint64_t, 2> producer{owner_->nonce_,
                                                  owner_->ProducerOf(pair.id)};
      if (offset + bytes.size() > sizeof(producer)) {
        throw std::invalid_argument("TP producer capture is out of range");
      }
      std::memcpy(bytes.data(),
                  reinterpret_cast<const std::byte*>(producer.data()) + offset,
                  bytes.size());
      return Ready();
    }
    if (id.value >= kPeerBase) {
      if (offset != 0 || bytes.size() != sizeof(PeerRef)) {
        throw std::invalid_argument("TP peer private capture is not whole");
      }
      const auto key = RandomNonzero();
      WriteRefs(bytes, key);
      owner_->bulk_->Stash(pair.id, id.value - kPeerBase, true, 0, 1, key);
      return Ready();
    }
    return offset == 0 && bytes.size() == Private(id)
               ? inner_->CapturePrivate(pair.inner(), id, bytes, stream)
               : inner_->CapturePrivatePiece(pair.inner(), id, offset, bytes,
                                             stream);
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream& stream) override {
    auto& pair = As(slot);
    if (id.value == kProducer) {
      if (offset + bytes.size() > sizeof(pair.restored)) {
        throw std::invalid_argument("TP producer restore is out of range");
      }
      std::memcpy(reinterpret_cast<std::byte*>(pair.restored.data()) + offset,
                  bytes.data(), bytes.size());
      return Ready();
    }
    if (id.value >= kPeerBase) {
      if (offset != 0 || bytes.size() != sizeof(PeerRef)) {
        throw std::invalid_argument("TP peer private restore is not whole");
      }
      const auto ref = ReadRef(bytes, 0);
      owner_->bulk_->Load(pair.id, id.value - kPeerBase, true, 0, 1, ref.key,
                          0);
      return Ready();
    }
    return offset == 0 && bytes.size() == Private(id)
               ? inner_->LoadPrivate(pair.inner(), id, bytes, stream)
               : inner_->LoadPrivatePiece(pair.inner(), id, offset, bytes,
                                          stream);
  }
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte> bytes,
                                              cache::Stream& stream) override {
    const auto& pair = As(slot);
    if (id.value >= kPeerBase) {
      if (end <= first || bytes.size() != (end - first) * sizeof(PeerRef)) {
        throw std::invalid_argument("TP peer row capture size is invalid");
      }
      const auto key = RandomNonzero();
      WriteRefs(bytes, key);
      owner_->bulk_->Stash(pair.id, id.value - kPeerBase, false, first, end,
                           key);
      return Ready();
    }
    return inner_->CopyRowsOut(pair.inner(), id, first, end, bytes, stream);
  }
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end) const override {
    return id.value >= kPeerBase
               ? std::span<const std::byte>{}
               : inner_->BorrowRowsView(As(slot).inner(), id, first, end);
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId id,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte> bytes,
                                             cache::Stream& stream) override {
    auto& pair = As(slot);
    if (id.value >= kPeerBase) {
      if (end <= first || bytes.size() != (end - first) * sizeof(PeerRef)) {
        throw std::invalid_argument("TP peer row restore size is invalid");
      }
      // Rows may come from several entries (merged adjacent chunks): one load
      // per run of consecutive rows of one entry.
      std::size_t row = 0;
      const auto rows = static_cast<std::size_t>(end - first);
      while (row < rows) {
        const auto ref = ReadRef(bytes, row);
        auto next = row + 1;
        while (next < rows) {
          const auto following = ReadRef(bytes, next);
          if (following.key != ref.key ||
              following.row != ref.row + (next - row)) {
            break;
          }
          ++next;
        }
        owner_->bulk_->Load(pair.id, id.value - kPeerBase, false, first + row,
                            first + next, ref.key, ref.row);
        row = next;
      }
      return Ready();
    }
    return inner_->CopyRowsIn(pair.inner(), id, first, end, bytes, stream);
  }
  /// Rank 1's disk tier mirrors this one (`DiskMirror`, `TpPeerStore`).
  void SetDiskObservers(cache::DiskObservers observers) {
    observers_ = std::move(observers);
  }
  [[nodiscard]] cache::DiskObservers DiskTierObservers() const override {
    return observers_;
  }

private:
  struct Positions_ {
    std::vector<cache::ComponentPosition> own;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> peer;
  };
  class ReadySignal final : public cache::CompletionSignal {
  public:
    [[nodiscard]] bool Ready() const noexcept override { return true; }
    [[nodiscard]] cache::TransferResult Wait() noexcept override {
      return cache::TransferResult::kSucceeded;
    }
  };
  [[nodiscard]] static cache::Completion Ready() {
    return cache::Completion(std::make_unique<ReadySignal>());
  }
  [[nodiscard]] static PairSlot& As(cache::Slot& slot) {
    return dynamic_cast<PairSlot&>(slot);
  }
  [[nodiscard]] static const PairSlot& As(const cache::Slot& slot) {
    return dynamic_cast<const PairSlot&>(slot);
  }
  [[nodiscard]] std::size_t Private(cache::ComponentId id) const {
    for (const auto& descriptor : descriptors_) {
      if (descriptor.id == id) {
        return descriptor.state_bytes;
      }
    }
    throw std::invalid_argument("unknown TP cache component");
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> WithPeer(
      std::vector<cache::ComponentPosition> own) const {
    const auto count = own.size();
    own.reserve(2 * count + 1);
    // Rows count themselves, and both ranks made the same calls, so a peer
    // component stands exactly where rank 0's does.
    cache::Rows boundary = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto position = own[i];
      own.push_back({{position.id.value + kPeerBase}, position.valid_rows});
      boundary = std::max(boundary, position.valid_rows);
    }
    own.push_back({{kProducer}, boundary});
    return own;
  }
  [[nodiscard]] static Positions_ Split(
      std::span<const cache::ComponentPosition> positions) {
    Positions_ split;
    for (const auto& position : positions) {
      if (position.id.value == kProducer) {
        continue;
      }
      if (position.id.value >= kPeerBase) {
        split.peer.emplace_back(position.id.value - kPeerBase,
                                position.valid_rows);
      } else {
        split.own.push_back(position);
      }
    }
    return split;
  }

  const TpMirroredRunner* owner_;
  std::unique_ptr<cache::Adapter> inner_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
  cache::ComponentId largest_{};
  std::size_t largest_bytes_{0};
  std::mutex mutex_;
  std::uint32_t next_slot_{0};
  std::vector<std::uint32_t> free_slots_;
  cache::DiskObservers observers_;
};

TpMirroredRunner::PairSlot::~PairSlot() {
  adapter_->Release(id);
}

TpMirroredRunner::TpMirroredRunner(std::shared_ptr<TextModelRunner> inner,
                                   std::shared_ptr<TpInstructionSink> sink,
                                   std::shared_ptr<TpBulkSocket> bulk,
                                   const TpLinkOptions& link,
                                   std::shared_ptr<TpCallScope> scope)
    : inner_(std::move(inner)),
      sink_(std::move(sink)),
      scope_(std::move(scope)),
      bulk_(std::make_unique<Bulk>(this, std::move(bulk))) {
  if (inner_ == nullptr || sink_ == nullptr) {
    throw std::invalid_argument("TP mirrored runner needs a runner and a sink");
  }
  tp_ = ext::experimental::TpHooks(*inner_);
  const auto capabilities = inner_->Descriptor().capabilities;
  multi_token_decode_ = capabilities.multi_token_decode;
  nonce_ = RandomNonzero();
  peer_components_ = bulk_->ReceiveHello(link.load_timeout);
  sender_ = std::make_shared<BulkSender>(
      bulk_->Socket(), [this](const std::string& reason) { Fail(reason); });
  bulk_->Start();
}

void TpMirroredRunner::EndBulk() noexcept {
  if (sender_ != nullptr) {
    sender_->Stop();
  }
  bulk_->Close();
}

TpMirroredRunner::~TpMirroredRunner() {
  // What the cache released so far still reaches rank 1; payloads that
  // outlive this runner release nothing more.
  if (sender_ != nullptr) {
    sender_->Stop();
  }
}

void TpMirroredRunner::BeginRequest(std::uint64_t sequence,
                                    bool constraint_mirrored,
                                    bool lora_mirrored) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (sequence == 0 || requests_.contains(sequence) ||
      unsettled_.contains(sequence) || rejected_.contains(sequence)) {
    throw std::logic_error("TP request is unnamed or already open");
  }
  requests_.emplace(sequence,
                    Request{.constraint_mirrored = constraint_mirrored,
                            .lora_mirrored = lora_mirrored});
  unsettled_.insert(sequence);
}

bool TpMirroredRunner::CyclesMirrored(
    const TextRunnerState& state, const sampling::SamplerState& sampler) const {
  return sampler.config().constraint == nullptr ||
         ConstraintShared(state, sampler);
}

bool TpMirroredRunner::ConstraintShared(
    const TextRunnerState& state, const sampling::SamplerState& sampler) const {
  if (sampler.config().constraint == nullptr)
    return false;
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto lease = leases_.find(Mirrored(state).id());
  if (lease == leases_.end())
    return false;
  const auto request = requests_.find(lease->second);
  return request != requests_.end() && request->second.constraint_mirrored;
}

bool TpMirroredRunner::LoraShared(const TextRunnerState& state) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto lease = leases_.find(Mirrored(state).id());
  if (lease == leases_.end())
    return false;
  const auto request = requests_.find(lease->second);
  return request != requests_.end() && request->second.lora_mirrored;
}

bool TpMirroredRunner::EndRequest(std::uint64_t sequence, std::string* error) {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = requests_.find(sequence);
  if (found == requests_.end()) {
    SetError(error, "TP request " + std::to_string(sequence) + " is not open");
    return false;
  }
  const Request request = found->second;
  requests_.erase(found);
  std::erase_if(leases_,
                [&](const auto& lease) { return lease.second == sequence; });
  if (!failure_.empty()) {
    SetError(error, "TP instruction channel failed: " + failure_);
    return false;
  }
  if (request.count > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "TP request made too many model calls to report");
    return false;
  }
  const TpInstruction end{.op = TpInstructionOp::kEnd,
                          .count = static_cast<std::uint32_t>(request.count),
                          .digest = request.digest.value()};
  std::string send_error;
  if (!sink_->Send(sequence, end, nullptr, &send_error)) {
    FailLocked(send_error.empty() ? "send failed" : send_error);
    SetError(error, "TP request end send failed: " + failure_);
    return false;
  }
  return true;
}

void TpMirroredRunner::CancelRequest(std::uint64_t sequence) noexcept {
  // It made no model call, so no request reused anything of it: it leaves
  // nothing to settle and is no rejected producer.
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    requests_.erase(sequence);
    unsettled_.erase(sequence);
    dependencies_.erase(sequence);
  }
  settled_.notify_all();
}

void TpMirroredRunner::Settle(std::uint64_t sequence, bool agreed) {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    unsettled_.erase(sequence);
    dependencies_.erase(sequence);
    if (!agreed) {
      rejected_.insert(sequence);
    }
  }
  settled_.notify_all();
}

bool TpMirroredRunner::AwaitDependencies(std::uint64_t sequence) const {
  // A verdict follows within one round trip once rank 1 reaches a producer's
  // end, so only a producer that has ended can be overdue. One still open may
  // legitimately run for much longer than this request.
  std::unique_lock<std::mutex> lock(mutex_);
  std::optional<std::chrono::steady_clock::time_point> deadline;
  for (;;) {
    const auto grace = dependency_grace_;
    const auto found = dependencies_.find(sequence);
    if (found == dependencies_.end()) {
      return true;
    }
    bool pending = false;
    bool open = false;
    for (const auto producer : found->second) {
      if (rejected_.contains(producer)) {
        return false;
      }
      pending = pending || unsettled_.contains(producer);
      open = open || requests_.contains(producer);
    }
    if (!pending) {
      return true;
    }
    // A failed channel settles nothing more.
    if (!failure_.empty()) {
      return false;
    }
    if (open) {
      deadline.reset();
      settled_.wait_for(lock, grace);
      continue;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!deadline.has_value()) {
      deadline = now + grace;
    } else if (now >= *deadline) {
      return false;
    }
    settled_.wait_until(lock, *deadline);
  }
}

std::string TpMirroredRunner::Failure() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return failure_;
}

void TpMirroredRunner::SendCacheBudget() const {
  // Queued behind any disk listing the cache already sent; rank 1 keeps those
  // until its store exists.
  sender_->Post({.kind = TpBulkKind::kBudget,
                 .first = committed_backing_.load(std::memory_order_acquire)},
                {});
}

std::size_t TpMirroredRunner::PeerCacheCeiling(
    std::chrono::milliseconds timeout) const {
  return bulk_->Ceiling(timeout);
}

void TpMirroredRunner::AwaitPeer(std::chrono::milliseconds timeout) const {
  bulk_->AwaitReady(timeout);
}

bool TpMirroredRunner::HasDecodeFrontier(const TextRunnerState& state) const {
  return inner_->HasDecodeFrontier(Mirrored(state).inner());
}

bool TpMirroredRunner::CanContinue(const TextRunnerState& state,
                                   std::size_t prompt_tokens) const {
  if (!inner_->CanContinue(Mirrored(state).inner(), prompt_tokens)) {
    return false;
  }
  // A released state is reused before its producer's verdict arrives, as on
  // one host; the reusing request then depends on that verdict.
  const auto id = Mirrored(state).id();
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = producers_.find(id);
  return found == producers_.end() || !rejected_.contains(found->second);
}

TpMirroredRunner::State& TpMirroredRunner::Mirrored(TextRunnerState& state) {
  auto* mirrored = dynamic_cast<State*>(&state);
  if (mirrored == nullptr) {
    throw std::logic_error("text runner state is not a TP2 mirrored state");
  }
  return *mirrored;
}

const TpMirroredRunner::State& TpMirroredRunner::Mirrored(
    const TextRunnerState& state) {
  const auto* mirrored = dynamic_cast<const State*>(&state);
  if (mirrored == nullptr) {
    throw std::logic_error("text runner state is not a TP2 mirrored state");
  }
  return *mirrored;
}

TpMirroredRunner::Sent TpMirroredRunner::Send(
    std::uint32_t state, const TpInstruction& instruction,
    std::span<const TextRunnerToken> prefill_prompt) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!failure_.empty()) {
    throw std::runtime_error("TP instruction channel failed: " + failure_);
  }
  const auto lease = leases_.find(state);
  if (lease == leases_.end()) {
    throw std::logic_error("TP2 model call outside a request");
  }
  Sent sent{.sequence = lease->second};
  auto& request = requests_.at(sent.sequence);
  DigestTpCall(request.digest, instruction, prefill_prompt);
  ++request.count;
  producers_[state] = sent.sequence;
  std::string error;
  if (!sink_->Send(sent.sequence, instruction, &sent.index, &error)) {
    FailLocked(error.empty() ? "send failed" : error);
    throw std::runtime_error("TP instruction send failed: " + failure_);
  }
  return sent;
}

TpMirroredRunner::Sent TpMirroredRunner::SendBatch(
    TpInstruction& instruction) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!failure_.empty()) {
    throw std::runtime_error("TP instruction channel failed: " + failure_);
  }
  for (auto& member : instruction.batch) {
    const auto lease = leases_.find(member.state);
    if (lease == leases_.end()) {
      throw std::logic_error("TP2 model call outside a request");
    }
    member.sequence = lease->second;
  }
  // Recorded only once every member has a request, so a refused batch leaves
  // no trace in any of them.
  for (const auto& member : instruction.batch) {
    auto& request = requests_.at(member.sequence);
    DigestTpCall(request.digest, MemberCall(instruction.op, member));
    ++request.count;
    producers_[member.state] = member.sequence;
  }
  Sent sent;
  std::string error;
  if (!sink_->Send(0, instruction, &sent.index, &error)) {
    FailLocked(error.empty() ? "send failed" : error);
    throw std::runtime_error("TP instruction send failed: " + failure_);
  }
  return sent;
}

void TpMirroredRunner::SendInvalidate(std::uint32_t state) const noexcept {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
  try {
    lock.lock();
    if (!failure_.empty()) {
      return;
    }
    const TpInstruction instruction{.op = TpInstructionOp::kInvalidate,
                                    .state = state};
    // A reset of a leased state belongs to its request; the cache also resets
    // states between requests.
    std::uint64_t sequence = 0;
    if (const auto lease = leases_.find(state); lease != leases_.end()) {
      sequence = lease->second;
      auto& request = requests_.at(sequence);
      DigestTpCall(request.digest, instruction);
      ++request.count;
    }
    producers_.erase(state);
    std::string error;
    if (!sink_->Send(sequence, instruction, nullptr, &error)) {
      FailLocked(error.empty() ? "reset send failed" : error);
    }
  } catch (...) {
    if (lock.owns_lock()) {
      FailLocked("reset send failed");
    }
  }
}

void TpMirroredRunner::Record(
    std::uint64_t sequence,
    const std::function<void(TpExecutionDigest&)>& add) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = requests_.find(sequence);
  if (found != requests_.end()) {
    add(found->second.digest);
  }
}

TextRunnerDescriptor TpMirroredRunner::Descriptor() const {
  auto descriptor = inner_->Descriptor();
  // Rank 1 must keep an in-pass checkpoint for the copies that follow the
  // call; without that the pool splits the pass at the boundary.
  descriptor.capabilities.in_pass_checkpoint &=
      tp_ != nullptr && tp_->TpInPassCheckpoints();
  // Rolling back an interrupted prefill needs the call to stop mid-pass,
  // where rank 1 would be left inside an exchange; calls here always finish.
  descriptor.capabilities.prefill_rollback = false;
  // Several grammar-forced tokens from one DecodeStep: without
  // multi_token_decode, DecodeStep here runs one token at a time (mirroring
  // each Advance), so the pair does not offer it.
  descriptor.capabilities.constrained_multi_token_decode = false;
  return descriptor;
}

TextRunnerResourceClaim TpMirroredRunner::ResourceClaim() const {
  return inner_->ResourceClaim();
}

std::vector<TextExecutionPlan> TpMirroredRunner::SupportedPlans() const {
  // Batched advances and decodes are each mirrored as one instruction.
  return inner_->SupportedPlans();
}

std::shared_ptr<const sampling::ConstraintVocabulary>
TpMirroredRunner::BuildConstraintVocabulary() const {
  return inner_->BuildConstraintVocabulary();
}

sampling::JsonConstraint::ToolFormat TpMirroredRunner::ToolFormat() const {
  return inner_->ToolFormat();
}

std::string TpMirroredRunner::ToolDialectId() const {
  return inner_->ToolDialectId();
}

bool TpMirroredRunner::EnforcesToolArguments(const ChatRequest& request) const {
  return inner_->EnforcesToolArguments(request);
}

TextModelRunner::ReasoningTags TpMirroredRunner::ReasoningBudgetTags() const {
  return inner_->ReasoningBudgetTags();
}

TextModelRunner::ReasoningMarkup TpMirroredRunner::ReasoningDelimiters() const {
  return inner_->ReasoningDelimiters();
}

std::optional<sampling::JsonConstraint::ToolSyntax>
TpMirroredRunner::ToolGrammarSyntax(const ChatRequest& request) const {
  return inner_->ToolGrammarSyntax(request);
}

std::optional<TextModelRunner::ReasoningMarkup>
TpMirroredRunner::ReasoningGrammarMarkers(const ChatRequest& request) const {
  return inner_->ReasoningGrammarMarkers(request);
}

std::uint32_t TpMirroredRunner::VocabularySize() const {
  return inner_->VocabularySize();
}

// Device probes are local to rank 0's GPU and exchange nothing with rank 1.
TextModelRunner::DeviceProbeStatus TpMirroredRunner::PollDevice() const {
  return inner_->PollDevice();
}

bool TpMirroredRunner::DeviceUsable() const {
  return inner_->DeviceUsable();
}

std::vector<TextRunnerToken> TpMirroredRunner::Tokenize(
    std::string_view text) const {
  return inner_->Tokenize(text);
}

std::vector<TextRunnerToken> TpMirroredRunner::TokenizeControl(
    std::string_view text) const {
  return inner_->TokenizeControl(text);
}

std::optional<std::vector<TextRunnerToken>> TpMirroredRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  return inner_->RenderAndTokenize(request);
}

std::optional<TextPreparedPrompt> TpMirroredRunner::PreparePrompt(
    const ChatRequest& request) const {
  return inner_->PreparePrompt(request);
}

std::optional<std::size_t> TpMirroredRunner::CountPromptTokens(
    const ChatRequest& request) const {
  return inner_->CountPromptTokens(request);
}

std::optional<std::string> TpMirroredRunner::RenderPrompt(
    const ChatRequest& request) const {
  return inner_->RenderPrompt(request);
}

void TpMirroredRunner::SetPromptContext(
    TextRunnerState& state,
    std::shared_ptr<const TextPromptContext> context) const {
  auto& mirrored = Mirrored(state);
  const auto* request = dynamic_cast<const TpRequestContext*>(context.get());
  if (context != nullptr && request == nullptr) {
    throw std::invalid_argument("TP2 prompt context names no request");
  }
  const auto images = request != nullptr ? request->images : nullptr;
  // Binding a context can reset the model state, so rank 1 binds it too, at
  // the same point in the call order.
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!failure_.empty()) {
      throw std::runtime_error("TP instruction channel failed: " + failure_);
    }
    std::uint64_t sequence = 0;
    if (request == nullptr) {
      leases_.erase(mirrored.id());
    } else if (!requests_.contains(request->sequence)) {
      throw std::logic_error("TP request context names no open request");
    } else {
      sequence = request->sequence;
      leases_[mirrored.id()] = sequence;
      // The state may hold what a request rank 1 has not judged yet.
      const auto producer = producers_.find(mirrored.id());
      if (producer != producers_.end() && producer->second != sequence &&
          unsettled_.contains(producer->second)) {
        dependencies_[sequence].insert(producer->second);
      }
    }
    const TpInstruction instruction{.op = TpInstructionOp::kPromptContext,
                                    .state = mirrored.id()};
    if (sequence != 0) {
      auto& open = requests_.at(sequence);
      DigestTpCall(open.digest, instruction);
      DigestTpContext(open.digest, images);
      ++open.count;
    }
    std::string error;
    if (!sink_->Send(sequence, instruction, nullptr, &error)) {
      FailLocked(error.empty() ? "send failed" : error);
      throw std::runtime_error("TP instruction send failed: " + failure_);
    }
  }
  // The model reads the request's EOS handling from the state it runs on.
  mirrored.inner().SetStopAtEos(state.stop_at_eos());
  inner_->SetPromptContext(mirrored.inner(), images);
}

std::vector<std::uint8_t> TpMirroredRunner::EncodePromptContext(
    const TextPromptContext& context) const {
  return tp_ != nullptr ? tp_->EncodePromptContext(context)
                        : TpTextRunner::EncodePromptContext(context);
}

std::shared_ptr<const TextPromptContext> TpMirroredRunner::DecodePromptContext(
    std::span<const std::uint8_t> bytes) const {
  return tp_ != nullptr ? tp_->DecodePromptContext(bytes)
                        : TpTextRunner::DecodePromptContext(bytes);
}

ext::InitialOutputState TpMirroredRunner::InitialOutputState(
    const ChatRequest& request) const {
  return inner_->InitialOutputState(request);
}

std::string TpMirroredRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  return inner_->Decode(tokens);
}

/// Tells rank 1 which of rank 0's disk files hold references to its stored
/// halves: once published, with the keys they name, and once unlinked.
class TpMirroredRunner::DiskMirror {
public:
  explicit DiskMirror(std::shared_ptr<BulkSender> sender)
      : sender_(std::move(sender)) {}

  void Opened(cache::DiskStore& store) {
    std::vector<std::byte> list;
    const std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : store.Entries()) {
      ForEachPeerFile(entry.Manifest(), [&](bool private_file,
                                            const cache::DiskPayload& payload) {
        if (announced_.Announce({private_file, payload.file})) {
          const auto* id =
              reinterpret_cast<const std::byte*>(payload.file.data());
          list.insert(list.end(), id, id + payload.file.size());
          list.push_back(
              std::byte{private_file ? std::uint8_t{1} : std::uint8_t{0}});
        }
      });
    }
    Send({.kind = TpBulkKind::kLive, .bytes = list.size()}, list);
  }

  void Published(cache::DiskStore& store, cache::CheckpointId id) {
    // While a publication reads its files, a removal of one it has not
    // announced yet leaves a tombstone, so it never announces a dead file.
    struct Publishing {
      DiskMirror& mirror;
      explicit Publishing(DiskMirror& owner) : mirror(owner) {
        const std::lock_guard<std::mutex> lock(mirror.mutex_);
        mirror.announced_.BeginPublish();
      }
      ~Publishing() {
        const std::lock_guard<std::mutex> lock(mirror.mutex_);
        mirror.announced_.EndPublish();
      }
    } publishing(*this);
    const auto snapshot = store.Open(id);
    if (!snapshot) {
      return;
    }
    std::vector<std::uint8_t> staging;
    ForEachPeerFile(
        snapshot->Manifest(),
        [&](bool private_file, const cache::DiskPayload& payload) {
          const cache::TpDiskFile file{private_file, payload.file};
          {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (announced_.Announced(file)) {
              return;  // an earlier checkpoint's chunk, already announced
            }
          }
          try {
            // The references just written, read back and checked.
            std::vector<std::byte> refs(payload.bytes);
            staging.resize(
                std::clamp<std::size_t>(payload.bytes, 4096, 1U << 20));
            (void)store.ReadPayload(
                *snapshot, private_file, payload, staging,
                [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
                  std::memcpy(refs.data() + offset, piece.data(), piece.size());
                });
            const auto keys = PairAdapter::RefKeys(refs);
            std::vector<std::byte> message(file.second.size() +
                                           keys.size() * sizeof(std::uint64_t));
            std::memcpy(message.data(), file.second.data(), file.second.size());
            std::memcpy(message.data() + file.second.size(), keys.data(),
                        keys.size() * sizeof(std::uint64_t));
            const std::lock_guard<std::mutex> lock(mutex_);
            if (announced_.Announce(file)) {
              Send({.kind = TpBulkKind::kPublished,
                    .is_private = private_file ? 1U : 0U,
                    .bytes = message.size()},
                   message);
            }
          } catch (const std::exception& exception) {
            // Rank 1 keeps no copy: restoring this checkpoint will miss.
            Logger::Warn("tp",
                         std::string("event=tp_disk_mirror_failed reason=") +
                             exception.what());
          }
        });
  }

  /// Runs under the disk store's locks: no store calls, and the notice is
  /// only queued.
  void Removed(bool private_file, const cache::DiskFileId& id) noexcept {
    try {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (announced_.Remove({private_file, id})) {
        Send({.kind = TpBulkKind::kRemoved,
              .is_private = private_file ? 1U : 0U,
              .bytes = id.size()},
             std::as_bytes(std::span(id)));
      }
    } catch (...) {
    }
  }

private:
  template<class F>
  static void ForEachPeerFile(const cache::DiskManifest& manifest, F&& f) {
    for (const auto& component : manifest.components) {
      if (!PairAdapter::IsPair(component.descriptor.id) ||
          component.descriptor.id.value == PairAdapter::kProducer) {
        continue;
      }
      for (const auto& chunk : component.chunks) {
        f(false, chunk);
      }
      for (const auto& piece : {component.tail, component.private_state}) {
        if (piece) {
          f(true, *piece);
        }
      }
    }
  }
  /// Queued under `mutex_`, so notices keep the order of their decisions.
  void Send(const TpBulkHeader& header, std::span<const std::byte> payload) {
    sender_->Post(header, payload);
  }

  std::shared_ptr<BulkSender> sender_;
  std::mutex mutex_;
  tp_detail::TpDiskAnnouncements announced_;
};

std::unique_ptr<ComponentCacheResources>
TpMirroredRunner::CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                                std::size_t ram) const {
  return WrapComponentCacheResources(
      inner_->CreateComponentCacheResources(ledger, ram));
}

std::unique_ptr<ComponentCacheResources>
TpMirroredRunner::CreateComponentCacheResourcesForSessions(
    cache::ResourceLedger& ledger, std::size_t ram_bytes,
    std::size_t sessions) const {
  return WrapComponentCacheResources(
      inner_->CreateComponentCacheResourcesForSessions(ledger, ram_bytes,
                                                       sessions));
}

std::unique_ptr<ComponentCacheResources>
TpMirroredRunner::WrapComponentCacheResources(
    std::unique_ptr<ComponentCacheResources> resources) const {
  if (resources == nullptr || resources->adapter == nullptr) {
    throw std::runtime_error("TP2 needs a runner with a component cache");
  }
  // Control operations (begin-restore, validate, load-stashed) share rank 1's
  // sequential control channel with decode steps, so restores must stay
  // serialized outside active decode exchanges.
  resources->restore_beside_decode = false;
  auto pair =
      std::make_unique<PairAdapter>(this, std::move(resources->adapter));
  const auto largest_component = pair->LargestComponent();
  // The provider sizes its allocations by the components it was built with.
  // Rank 1's references take whole shared backing pages too, so they ask under
  // the provider's largest class; the request's bytes still bound them. Their
  // payload tells rank 1 when the cache drops it, so rank 1 frees its RAM copy
  // (`TpPeerStore::Release`).
  struct PeerRefs {
    PeerRefs(cache::Payload references, std::vector<std::uint64_t> stored,
             std::shared_ptr<BulkSender> notices)
        : payload(std::move(references)),
          keys(std::move(stored)),
          sender(std::move(notices)) {}
    PeerRefs(const PeerRefs&) = delete;
    PeerRefs& operator=(const PeerRefs&) = delete;
    ~PeerRefs() {
      for (const auto key : keys) {
        sender->Post({.kind = TpBulkKind::kRelease, .transfer = key}, {});
      }
    }
    cache::Payload payload;
    std::vector<std::uint64_t> keys;
    std::shared_ptr<BulkSender> sender;
  };
  auto allocate = std::move(resources->allocate);
  resources->allocate = [allocate = std::move(allocate),
                         largest = largest_component,
                         sender = sender_](cache::PayloadRequest request) {
    if (!PairAdapter::IsPair(request.component)) {
      return allocate(request);
    }
    request.component = largest;
    auto buffer = allocate(request);
    const auto refs = buffer.bytes.first(request.bytes);
    buffer.finish = [finish = std::move(buffer.finish), refs, sender] {
      auto holder = std::make_shared<PeerRefs>(
          finish(), PairAdapter::RefKeys(refs), sender);
      auto charge = holder->payload.CommittedCharge();
      // The owner's address is the payload's bytes to the cache: keep it,
      // under the holder's lifetime.
      const void* data = holder->payload.Owner().get();
      return cache::Payload::Committed(
          std::move(charge),
          std::shared_ptr<const void>(std::move(holder), data));
    };
    buffer.borrow = {};
    return buffer;
  };
  // Rank 1 sizes its store as this cache sizes its backing.
  if (resources->commit_backing) {
    resources->commit_backing = [commit = std::move(resources->commit_backing),
                                 this](std::size_t bytes) {
      committed_backing_.store(bytes, std::memory_order_release);
      commit(bytes);
    };
  }
  // Rank 1's disk tier mirrors this one (`TpPeerStore`).
  auto mirror = std::make_shared<DiskMirror>(sender_);
  pair->SetDiskObservers({
      .opened = [mirror](cache::DiskStore& store) { mirror->Opened(store); },
      .published =
          [mirror](cache::DiskStore& store, cache::CheckpointId id) {
            mirror->Published(store, id);
          },
      .removed =
          [mirror](bool private_file, cache::DiskFileId id) {
            mirror->Removed(private_file, id);
          },
  });
  resources->adapter = std::move(pair);
  return resources;
}

std::unique_ptr<TextRunnerState> TpMirroredRunner::BindComponentState(
    cache::Adapter& adapter, cache::Slot& slot) const {
  auto& pair = dynamic_cast<PairAdapter&>(adapter);
  auto& bound = dynamic_cast<PairSlot&>(slot);
  return std::make_unique<State>(
      this, inner_->BindComponentState(pair.inner(), bound.inner()), bound.id);
}

void TpMirroredRunner::ReconcileComponentState(TextRunnerState& state,
                                               std::size_t position) const {
  auto& mirrored = Mirrored(state);
  SendCacheOp({.op = TpInstructionOp::kReconcile,
               .state = mirrored.id(),
               .first = position});
  inner_->ReconcileComponentState(mirrored.inner(), position);
}

bool TpMirroredRunner::BeginTpOperation(std::uint64_t index,
                                        std::string* error) const {
  return tp_ == nullptr || tp_->BeginTpOperation(index, error);
}

bool TpMirroredRunner::EndTpOperation(std::uint64_t index,
                                      std::string* error) const {
  return tp_ == nullptr || tp_->EndTpOperation(index, error);
}

std::optional<TextDecodeSelection> TpMirroredRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  return inner_->PreviewFirstToken(Mirrored(state).inner(), sampler);
}

void TpMirroredRunner::PreparePrefixReuse(
    TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  auto& mirrored = Mirrored(state);
  const auto sequence =
      CacheCall(mirrored.id(),
                {.op = TpInstructionOp::kReuse,
                 .state = mirrored.id(),
                 .prompt_size = ToWire(prefix.size(), "reuse prefix")},
                [&] { inner_->PreparePrefixReuse(mirrored.inner(), prefix); });
  Record(sequence, [&](TpExecutionDigest& digest) {
    digest.Add(inner_->CheckpointPosition(mirrored.inner()));
  });
}

// Rank 0's own gathers; rank 1 gathers the same rows for its state.
TextRunnerNgramRows TpMirroredRunner::NgramRows(
    const TextRunnerState& state) const {
  return inner_->NgramRows(Mirrored(state).inner());
}

void TpMirroredRunner::PrepareBatchExecution(TextRunnerState& state) const {
  inner_->PrepareBatchExecution(Mirrored(state).inner());
}

std::optional<std::size_t> TpMirroredRunner::PrefillCheckpointBytes(
    const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens,
    std::size_t boundary) const {
  if (tp_ == nullptr || !tp_->TpInPassCheckpoints()) {
    return std::nullopt;
  }
  return inner_->PrefillCheckpointBytes(Mirrored(state).inner(), prompt, offset,
                                        max_input_tokens, boundary);
}

TextPrefillStep TpMirroredRunner::Prefill(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  return PrefillCall(state, prompt, offset, max_input_tokens, {}, {});
}

TextPrefillStep TpMirroredRunner::PrefillThrough(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens,
    std::span<const std::size_t> boundaries,
    const InPassConsumer& consume) const {
  if (tp_ == nullptr || !tp_->TpInPassCheckpoints() || boundaries.empty() ||
      !consume) {
    throw std::logic_error("invalid TP in-pass checkpoint request");
  }
  return PrefillCall(state, prompt, offset, max_input_tokens, boundaries,
                     consume);
}

TextPrefillStep TpMirroredRunner::PrefillCall(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens,
    std::span<const std::size_t> boundaries,
    const InPassConsumer& consume) const {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  auto& mirrored = Mirrored(state);
  if (offset >= prompt.size() || max_input_tokens == 0) {
    // Nothing to prefill: runners reject the call before any model work, so
    // there is nothing for rank 1 to join.
    return inner_->Prefill(mirrored.inner(), prompt, offset, max_input_tokens);
  }
  // A budget beyond the remaining prompt means the same as the remaining
  // prompt, and fits the wire; both ranks prefill with the clamped value.
  const std::size_t count = std::min(max_input_tokens, prompt.size() - offset);
  // The pool's lookahead continues the request prompt past this frontier, as
  // rank 1's copy of it does, so its length is all rank 1 needs of it. The
  // prompt end goes as it is: the lookahead may stop short of it.
  const auto lookahead = state.prefill_lookahead();
  const auto prompt_end = state.prefill_prompt_end();
  mirrored.inner().SetPrefillPromptEnd(prompt_end);
  struct ClearLookahead {
    TextRunnerState& state;
    ~ClearLookahead() { state.SetPrefillLookahead({}); }
  } clear_lookahead{mirrored.inner()};
  mirrored.inner().SetPrefillLookahead(lookahead);
  // Whatever of the pass's shape the runner derives from this host (its free
  // memory) is rank 0's to choose: rank 1 runs the pass with the same plan.
  const auto plan =
      tp_ != nullptr && boundaries.empty()
          ? tp_->PlanPrefill(mirrored.inner(), prompt, offset, count)
          : std::nullopt;
  TpInstruction instruction{
      .op = TpInstructionOp::kPrefill,
      .state = mirrored.id(),
      .offset = ToWire(offset, "offset"),
      .count = ToWire(count, "budget"),
      .prompt_size = ToWire(prompt.size(), "prompt"),
      .lookahead = ToWire(lookahead.size(), "lookahead"),
      .prompt_end = ToWire(prompt_end, "prompt end"),
      .prefill_plan = plan.has_value()
                          ? ToWire(std::size_t{*plan} + 1, "prefill plan")
                          : 0};
  const bool lora_shared = LoraShared(state);
  for (const auto boundary : boundaries) {
    instruction.positions.emplace_back(0U, boundary);
  }
  // While rank 0 copies kept checkpoint `index`, its stashes name it, so
  // rank 1 copies its half of the same one.
  const auto expose = [&](std::size_t index) {
    const auto set = [&](std::optional<Exposed> exposed) {
      const std::lock_guard<std::mutex> lock(mutex_);
      exposed_ = exposed;
    };
    struct Clear {
      const decltype(set)& to;
      ~Clear() { to(std::nullopt); }
    } clear{set};
    set(Exposed{mirrored.id(), static_cast<std::uint32_t>(index)});
    consume(index);
  };
  const auto sent = Send(mirrored.id(), instruction, prompt);
  TextPrefillStep step;
  try {
    CallScope scope(*this, sent.index, false, lora_shared);
    step = scope.Run([&] {
      if (!boundaries.empty()) {
        return inner_->PrefillThrough(mirrored.inner(), prompt, offset, count,
                                      boundaries, expose);
      }
      return plan.has_value()
                 ? tp_->PrefillPlanned(mirrored.inner(), prompt, offset, count,
                                       *plan)
                 : inner_->Prefill(mirrored.inner(), prompt, offset, count);
    });
  } catch (...) {
    Record(sent.sequence, DigestTpFailure);
    throw;
  }
  Record(sent.sequence, [&](TpExecutionDigest& digest) {
    DigestTpPrefill(digest, step, inner_->CheckpointPosition(mirrored.inner()));
  });
  return step;
}

TextDecodeSelection TpMirroredRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  return inner_->SelectNext(Mirrored(state).inner(), sampler);
}

void TpMirroredRunner::Advance(TextRunnerState& state,
                               TextRunnerToken token) const {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  auto& mirrored = Mirrored(state);
  const bool lora_shared = LoraShared(state);
  const auto sent = Send(mirrored.id(), {.op = TpInstructionOp::kAdvance,
                                         .state = mirrored.id(),
                                         .token = TokenToWire(token)});
  try {
    CallScope scope(*this, sent.index, false, lora_shared);
    scope.Run([&] { inner_->Advance(mirrored.inner(), token); });
  } catch (...) {
    Record(sent.sequence, DigestTpFailure);
    throw;
  }
  Record(sent.sequence, [&](TpExecutionDigest& digest) {
    DigestTpAdvance(digest, inner_->CheckpointPosition(mirrored.inner()));
  });
}

TextDecodeStep TpMirroredRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  // A multi-token cycle is one instruction. It carries the sampler's draw
  // state, so rank 1, whose sampler otherwise matches, draws what rank 0 draws
  // and makes the same draft and acceptance decisions. A one-token budget runs
  // through the base implementation instead, which selects here, on rank 0
  // only, and mirrors the `Advance`; forwarding it to the wrapped runner would
  // let that `Advance` bypass this wrapper.
  // A constrained request (structured output, tool calls) whose constraint
  // rank 1 could not rebuild also runs one token at a time: rank 1 could not
  // make a cycle's draft and acceptance decisions.
  if (max_tokens < 2 || !multi_token_decode_ ||
      !CyclesMirrored(state, sampler)) {
    return TextModelRunner::DecodeStep(state, max_tokens, sampler);
  }
  auto& mirrored = Mirrored(state);
  const auto count = ToWire(max_tokens, "decode budget");
  // Rank 0's draft count fixes the cycle width on both ranks: rank 1's own
  // acceptance history, cost tables or occupancy could choose another and
  // meet the trunk forward with a different all-reduce size. A runner that
  // plans nothing would let each rank choose its own, so its step runs one
  // token at a time instead.
  const auto plan = tp_ != nullptr
                        ? tp_->PlanDecodeStep(mirrored.inner(), count, sampler)
                        : std::nullopt;
  if (!plan.has_value()) {
    return TextModelRunner::DecodeStep(state, max_tokens, sampler);
  }
  const auto draw = sampler.SaveDrawState();
  // Asked before the send, as in DecodeBatch: it takes mutex_, which a cache
  // capture holds while it waits for a channel slot. Once rank 1 has the
  // decode it frees no slot until this rank joins the forward, so taking the
  // lock in between can deadlock the pair.
  const bool constraint_shared = ConstraintShared(state, sampler);
  const bool lora_shared = LoraShared(state);
  const auto sent = Send(
      mirrored.id(), {.op = TpInstructionOp::kDecode,
                      .state = mirrored.id(),
                      .count = count,
                      .rng = draw.rng,
                      .pending = PendingToWire(draw),
                      .drafts = ToWire(std::size_t{*plan} + 1, "draft count")});
  TextDecodeStep step;
  try {
    CallScope scope(*this, sent.index, constraint_shared, lora_shared);
    step = scope.Run([&] {
      return tp_->DecodeStepPlanned(mirrored.inner(), count, sampler, *plan);
    });
  } catch (...) {
    Record(sent.sequence, DigestTpFailure);
    throw;
  }
  Record(sent.sequence, [&](TpExecutionDigest& digest) {
    DigestTpDecode(digest, step, inner_->CheckpointPosition(mirrored.inner()));
  });
  return step;
}

std::vector<TextDecodeStep> TpMirroredRunner::DecodeBatch(
    std::span<const TextRunnerDecode> decodes) const {
  if (decodes.size() < 2) {
    return TextModelRunner::DecodeBatch(decodes);
  }
  if (!multi_token_decode_ ||
      std::ranges::any_of(decodes, [this](const TextRunnerDecode& decode) {
        return !CyclesMirrored(decode.state.get(), decode.sampler.get());
      })) {
    // Members with an unmirrored constraint run one token at a time.
    return DecodeOneTokenBatch(decodes);
  }
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  // One instruction carries every member's budget and draw state, like the
  // decode each replaces, and the batch's draft count: rank 0 chooses it from
  // its own cycle timings, which rank 1 cannot reproduce.
  TpInstruction instruction{.op = TpInstructionOp::kDecodeBatch};
  std::vector<TextRunnerDecode> inner;
  inner.reserve(decodes.size());
  std::vector<std::uint32_t> member_plans;
  for (const auto& decode : decodes) {
    auto& mirrored = Mirrored(decode.state.get());
    const auto draw = decode.sampler.get().SaveDrawState();
    instruction.batch.push_back(
        {.state = mirrored.id(),
         .count = ToWire(decode.max_tokens, "decode budget"),
         .rng = draw.rng,
         .pending = PendingToWire(draw)});
    inner.push_back({.state = mirrored.inner(),
                     .max_tokens = decode.max_tokens,
                     .sampler = decode.sampler});
  }
  const auto plan = tp_ != nullptr ? tp_->PlanDecodeBatch(inner) : std::nullopt;
  instruction.batch_drafts =
      plan.has_value() ? ToWire(std::size_t{*plan} + 1, "draft count") : 0;
  if (!plan.has_value()) {
    // A batch without a shared plan (a sampled one) takes each member's own
    // draft count; rank 0 chooses them and both ranks run the same widths. A
    // member without one would let each rank choose its own width, so then
    // the batch runs one token at a time.
    for (std::size_t index = 0; index < inner.size(); ++index) {
      const auto member_plan =
          tp_ != nullptr
              ? tp_->PlanDecodeStep(inner[index].state.get(),
                                    inner[index].max_tokens,
                                    inner[index].sampler.get(), inner.size())
              : std::nullopt;
      if (!member_plan.has_value()) {
        return DecodeOneTokenBatch(decodes);
      }
      instruction.batch[index].drafts =
          ToWire(std::size_t{*member_plan} + 1, "draft count");
      member_plans.push_back(*member_plan);
    }
  }
  // Every member's constraint is shared or absent (checked above).
  std::vector<std::uint8_t> shared;
  std::vector<std::uint8_t> lora_shared;
  shared.reserve(decodes.size());
  lora_shared.reserve(decodes.size());
  for (const auto& decode : decodes) {
    shared.push_back(
        ConstraintShared(decode.state.get(), decode.sampler.get()) ? 1 : 0);
    lora_shared.push_back(LoraShared(decode.state.get()) ? 1 : 0);
  }
  const bool constraint_shared =
      std::ranges::find(shared, std::uint8_t{1}) != shared.end();
  const bool any_lora_shared =
      std::ranges::find(lora_shared, std::uint8_t{1}) != lora_shared.end();
  const auto sent = SendBatch(instruction);
  std::vector<TextDecodeStep> steps;
  try {
    CallScope scope(*this, sent.index, constraint_shared, any_lora_shared);
    steps = scope.Run([&] {
      auto result = tp_->DecodeBatchPlanned(inner, plan, member_plans);
      if (result.size() != decodes.size()) {
        throw std::runtime_error(
            "text runner returned an invalid decode batch size");
      }
      // A member's failure rank 1 may not share breaks the pair, as a
      // failure of the whole batch does.
      for (std::size_t index = 0; index < result.size(); ++index) {
        const auto unshared =
            UnsharedMemberFailure(index, result[index].failure,
                                  shared[index] != 0, lora_shared[index] != 0);
        if (!unshared.empty())
          throw std::runtime_error(unshared);
      }
      return result;
    });
  } catch (...) {
    // The batch failed as a whole, including members it had decoded.
    const auto failure = std::current_exception();
    steps.assign(decodes.size(), TextDecodeStep{});
    for (auto& step : steps) {
      step.failure = failure;
    }
  }
  for (std::size_t index = 0; index < decodes.size(); ++index) {
    const auto sequence = instruction.batch[index].sequence;
    if (steps[index].failure) {
      Record(sequence, DigestTpFailure);
      continue;
    }
    Record(sequence, [&](TpExecutionDigest& digest) {
      DigestTpDecode(digest, steps[index],
                     inner_->CheckpointPosition(inner[index].state.get()));
    });
  }
  return steps;
}

std::vector<TextDecodeStep> TpMirroredRunner::DecodeOneTokenBatch(
    std::span<const TextRunnerDecode> decodes) const {
  // As the base DecodeStep does for each member, but the advances go as one
  // mirrored batch: selection stays on rank 0.
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  std::vector<TextDecodeStep> steps(decodes.size());
  std::vector<std::exception_ptr> failures(decodes.size());
  std::vector<TextRunnerAdvance> advances;
  std::vector<std::size_t> advanced;
  for (std::size_t index = 0; index < decodes.size(); ++index) {
    const auto& decode = decodes[index];
    if (decode.max_tokens == 0) {
      continue;
    }
    try {
      auto selection = SelectNext(decode.state.get(), decode.sampler.get());
      auto& step = steps[index];
      step.stop = selection.stop;
      if (selection.stop) {
        step.stop_token = selection.token;
        step.terminal_logprobs = std::move(selection.logprobs);
        continue;
      }
      const auto token = selection.token;
      step.selections.push_back(std::move(selection));
      advances.push_back(
          {.state = decode.state, .token = token, .failure = &failures[index]});
      advanced.push_back(index);
    } catch (...) {
      steps[index] = TextDecodeStep{};
      steps[index].failure = std::current_exception();
    }
  }
  if (advances.size() == 1) {
    try {
      Advance(advances.front().state.get(), advances.front().token);
    } catch (...) {
      failures[advanced.front()] = std::current_exception();
    }
  } else if (!advances.empty()) {
    try {
      AdvanceBatch(advances);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto index : advanced) {
        if (!failures[index]) {
          failures[index] = failure;
        }
      }
    }
  }
  for (const auto index : advanced) {
    if (failures[index]) {
      steps[index] = TextDecodeStep{};
      steps[index].failure = failures[index];
    }
  }
  return steps;
}

void TpMirroredRunner::AdvanceBatch(
    std::span<const TextRunnerAdvance> advances) const {
  if (advances.size() < 2) {
    TextModelRunner::AdvanceBatch(advances);
    return;
  }
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  TpInstruction instruction{.op = TpInstructionOp::kAdvanceBatch};
  std::vector<std::exception_ptr> failures(advances.size());
  std::vector<TextRunnerAdvance> inner;
  inner.reserve(advances.size());
  for (std::size_t index = 0; index < advances.size(); ++index) {
    auto& mirrored = Mirrored(advances[index].state.get());
    instruction.batch.push_back(
        {.state = mirrored.id(), .token = TokenToWire(advances[index].token)});
    inner.push_back({.state = mirrored.inner(),
                     .token = advances[index].token,
                     .failure = &failures[index]});
  }
  std::vector<std::uint8_t> lora_shared;
  lora_shared.reserve(advances.size());
  for (const auto& advance : advances)
    lora_shared.push_back(LoraShared(advance.state.get()) ? 1 : 0);
  const bool any_lora_shared =
      std::ranges::find(lora_shared, std::uint8_t{1}) != lora_shared.end();
  const auto sent = SendBatch(instruction);
  try {
    CallScope scope(*this, sent.index, false, any_lora_shared);
    scope.Run([&] {
      inner_->AdvanceBatch(inner);
      // An advance samples nothing; only nonfinite logits on an adapted member
      // are shared between both ranks.
      for (std::size_t index = 0; index < failures.size(); ++index) {
        const auto unshared = UnsharedMemberFailure(
            index, failures[index], false, lora_shared[index] != 0);
        if (!unshared.empty())
          throw std::runtime_error(unshared);
      }
    });
  } catch (...) {
    // The batch failed as a whole, including members it had advanced.
    const auto failure = std::current_exception();
    for (auto& member : failures) {
      if (!member) {
        member = failure;
      }
    }
  }
  std::exception_ptr unreported;
  for (std::size_t index = 0; index < advances.size(); ++index) {
    const auto sequence = instruction.batch[index].sequence;
    if (failures[index]) {
      Record(sequence, DigestTpFailure);
      if (advances[index].failure != nullptr) {
        *advances[index].failure = failures[index];
      } else if (!unreported) {
        unreported = failures[index];
      }
      continue;
    }
    Record(sequence, [&](TpExecutionDigest& digest) {
      DigestTpAdvance(digest,
                      inner_->CheckpointPosition(inner[index].state.get()));
    });
  }
  if (unreported) {
    std::rethrow_exception(unreported);
  }
}

std::string TpMirroredRunner::HeldText(
    const TextRunnerState& state,
    std::optional<TextRunnerToken> unadvanced) const {
  return inner_->HeldText(Mirrored(state).inner(), unadvanced);
}

std::size_t TpMirroredRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return inner_->CheckpointPosition(Mirrored(state).inner());
}

void TpMirroredRunner::Idle() const {
  inner_->Idle();
}

ext::TextLoraCapability* TpMirroredRunner::TextLora() {
  return inner_->TextLora() != nullptr ? &lora_ : nullptr;
}

ext::TextLoraRegistration TpMirroredRunner::MirroredLora::Register(
    const std::string& path) {
  return owner_.inner_->TextLora()->Register(path);
}

ext::TextLoraRegistration TpMirroredRunner::MirroredLora::RegisterSteering(
    const std::string& path, ext::TextAdapterKind kind) {
  return owner_.inner_->TextLora()->RegisterSteering(path, kind);
}

void TpMirroredRunner::MirroredLora::FinalizeRegistration(
    std::size_t sessions) {
  owner_.inner_->TextLora()->FinalizeRegistration(sessions);
}

void TpMirroredRunner::MirroredLora::Install(
    TextRunnerState& state,
    std::shared_ptr<const ext::TextLoraSelection> selection) const {
  auto* capability = owner_.inner_->TextLora();
  if (capability == nullptr) {
    throw std::logic_error("TP mirrored runner has no LoRA capability");
  }
  auto& mirrored = Mirrored(state);
  const bool active = selection != nullptr && !selection->empty();
  const std::lock_guard<std::recursive_mutex> call_lock(owner_.call_mutex_);
  std::uint64_t sequence = 0;
  {
    const std::lock_guard<std::mutex> lock(owner_.mutex_);
    if (!owner_.failure_.empty()) {
      throw std::runtime_error("TP instruction channel failed: " +
                               owner_.failure_);
    }
    // A stock request on a stock state has nothing to clear on either rank.
    const auto last = owner_.lora_installs_.find(mirrored.id());
    if (!active && (last == owner_.lora_installs_.end() ||
                    (!last->second.active &&
                     !owner_.rejected_.contains(last->second.sequence)))) {
      return;
    }
    const auto lease = owner_.leases_.find(mirrored.id());
    if (lease == owner_.leases_.end()) {
      if (active) {
        throw std::logic_error("TP LoRA install outside a request");
      }
    } else {
      sequence = lease->second;
    }
    const TpInstruction instruction{.op = TpInstructionOp::kInstallLora,
                                    .state = mirrored.id()};
    if (sequence != 0) {
      auto& open = owner_.requests_.at(sequence);
      open.lora_mirrored = active;
      DigestTpCall(open.digest, instruction);
      DigestTpLora(open.digest, selection);
      ++open.count;
    }
    // Adapted until both ranks have installed a stock selection.
    owner_.lora_installs_[mirrored.id()] = {.sequence = sequence,
                                            .active = true};
    std::string error;
    if (!owner_.sink_->Send(sequence, instruction, nullptr, &error)) {
      owner_.FailLocked(error.empty() ? "send failed" : error);
      throw std::runtime_error("TP instruction send failed: " +
                               owner_.failure_);
    }
  }
  capability->Install(mirrored.inner(), std::move(selection));
  const std::lock_guard<std::mutex> lock(owner_.mutex_);
  owner_.lora_installs_[mirrored.id()].active = active;
}

void TpMirroredRunner::PrepareCancellation(TextRunnerState& state) const {
  const std::lock_guard<std::recursive_mutex> call_lock(call_mutex_);
  auto& mirrored = Mirrored(state);
  (void)CacheCall(
      mirrored.id(),
      {.op = TpInstructionOp::kCancelPrepare, .state = mirrored.id()},
      [&] { inner_->PrepareCancellation(mirrored.inner()); });
}

std::uint64_t TpMirroredRunner::CacheCall(
    std::uint32_t state, const TpInstruction& instruction,
    const std::function<void()>& local) const {
  std::uint64_t sequence = 0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto lease = leases_.find(state);
    if (lease == leases_.end() || !failure_.empty()) {
      throw std::logic_error("TP cache call outside a healthy request");
    }
    sequence = lease->second;
    auto& request = requests_.at(sequence);
    DigestTpCall(request.digest, instruction);
    ++request.count;
    producers_[state] = sequence;
  }
  try {
    sink_->Synchronize(sequence, instruction, local);
  } catch (...) {
    Record(sequence, DigestTpFailure);
    throw;
  }
  return sequence;
}

}  // namespace gufo::server

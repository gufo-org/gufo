#pragma once

// Fakes and helpers shared by the component_text_cache_test sources.

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <semaphore>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/prefix_index.hpp"
#include "src/runtime/cache/retention.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/component_text_cache.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"
#include "tests/serving/text/fake_expert_cache.hpp"
#include "tests/support/temporary_directory.hpp"
// Thread state the operator new replacement (component_text_cache_test.cpp)
// and the cases of every source share, so it has external linkage.
namespace component_text_cache_test {
// Heap allocations while set (another selection's entries add none), refused
// past `allocation_limit`.
inline thread_local std::size_t* counted_allocations = nullptr;
inline thread_local std::size_t allocation_limit = SIZE_MAX;
// Set while the test thread runs a foreground transfer.
inline thread_local bool transfer_foreground_caller{};
}  // namespace component_text_cache_test
using component_text_cache_test::allocation_limit;
using component_text_cache_test::counted_allocations;
using component_text_cache_test::transfer_foreground_caller;

using namespace gufo;
using namespace gufo::server;
using namespace gufo::cache::testing;
namespace {

// Bounds a wait for a disk write to finish. It guards a hang only: a write
// publishes after one syncfs, which waits for every dirty page on the
// filesystem, other processes' included, and can take seconds under load.
constexpr std::chrono::seconds kDiskWriteHang{120};
struct State final : TextRunnerState {
  FakeAdapter& adapter;
  cache::Slot& slot;
  // Shared session state (#715), when a test gives sessions accounts.
  std::shared_ptr<mem::StateAccount> account;
  State(FakeAdapter& adapter, cache::Slot& slot)
      : adapter(adapter), slot(slot) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
  std::shared_ptr<mem::StateAccount> state_account() const override {
    return account;
  }
};
class Runner : public TextModelRunner {
public:
  mutable FakeAdapter* adapter{};
  mutable cache::ResourceLedger* ledger{};
  mutable std::size_t captures{};
  std::function<void()> on_bind;
  // Installed as the resources' release_host when set (#932).
  std::function<std::size_t(std::size_t)> release_host;
  bool defer_idle{};
  bool check_capacity{};
  bool in_pass{};
  bool partial{};
  std::size_t alignment{1};
  /// Every prefill step's end and in-pass checkpoint, in order.
  mutable std::vector<std::size_t> pass_ends;
  mutable std::vector<std::size_t> in_pass_points;
  std::size_t private_blocks{128};
  // Nonzero: the adapter adds a ring-backed window component, and the next
  // token also depends on the window rows, so a wrong restore changes it.
  cache::Rows window_rows{}, ring_rows{};
  bool private_state{true};
  cache::Rows rows_per_chunk{4};
  std::size_t row_backing_bytes{16};
  // Wide rows (see FakeAdapter) and the fake backing's row pool.
  std::size_t row_bytes{sizeof(cache::Token)};
  cache::Rows max_rows{8192};
  std::size_t total_row_bytes{2048 * 16};
  mutable std::size_t through_calls{};
  // The adapter's prefill and restore costs (FakeAdapter::cost).
  std::optional<cache::CostEstimate> cost;
  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "component-fake",
            .state_abi = "component-fake-v1",
            .max_context = 4096,
            .capabilities = {.incremental_prefill = true,
                             .final_token_advance_required = false,
                             .prefix_reuse = true,
                             .in_pass_checkpoint = in_pass,
                             .partial_prefill_retention = partial,
                             .prefill_alignment = alignment,
                             .max_in_pass_checkpoints = 64U}};
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    // A 4 MiB budget; the ceiling also holds disk staging beyond its first
    // MiB, so a disk cache keeps 3 MiB of RAM as with one staging piece.
    return {.state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .retained_snapshot_capacity_bytes = 1ULL << 22,
            .retained_snapshot_ceiling_bytes =
                (1ULL << 22) + cache::kDefaultDiskStagingBytes - (1ULL << 20)};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{TextExecutionPlanKind::kSerial, 1},
            {TextExecutionPlanKind::kBatched, 2}};
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view) const override {
    return {1};
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  // Image prompts carry their cache identity in the context.
  void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext>) const override {}
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    auto owned =
        window_rows ? std::make_unique<FakeAdapter>(window_rows, ring_rows,
                                                    private_state)
        : row_bytes != sizeof(cache::Token)
            ? std::make_unique<FakeAdapter>(rows_per_chunk, row_bytes, max_rows)
            : std::make_unique<FakeAdapter>(rows_per_chunk);
    owned->cost = cost;
    adapter = owned.get();
    this->ledger = &ledger;
    auto resources = server::testing::MakeFakeCacheResources(
        ledger, std::move(owned),
        {.private_blocks = private_blocks,
         .row_backing_bytes = row_backing_bytes,
         .total_row_bytes = total_row_bytes,
         .defer_idle = &defer_idle,
         .captures = &captures,
         .check_capacity = check_capacity});
    if (release_host)
      resources->release_host = release_host;
    return resources;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    if (on_bind)
      on_bind();
    return std::make_unique<State>(dynamic_cast<FakeAdapter&>(adapter), slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    const auto& s = dynamic_cast<State&>(state);
    assert(s.adapter.Positions(s.slot).front().valid_rows == position);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    s.adapter.Append(s.slot, prompt.subspan(offset, count),
                     prompt.subspan(offset, count));
    pass_ends.push_back(offset + count);
    return {count, offset + count == prompt.size()};
  }
  /// Longest prefill tail an in-pass checkpoint may leave after it.
  std::size_t max_in_pass_tail{8};
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary > offset && boundary < end &&
                   end - boundary <= max_in_pass_tail
               ? std::optional<std::size_t>(1)
               : std::nullopt;
  }
  TextPrefillStep PrefillThrough(TextRunnerState& state,
                                 std::span<const TextRunnerToken> prompt,
                                 std::size_t offset, std::size_t budget,
                                 std::span<const std::size_t> boundaries,
                                 const InPassConsumer& consume) const override {
    ++through_calls;
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    auto at = offset;
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      const auto head = prompt.subspan(at, boundaries[i] - at);
      s.adapter.Append(s.slot, head, head);
      at = boundaries[i];
      consume(i);
      in_pass_points.push_back(boundaries[i]);
    }
    const auto tail = prompt.subspan(at, offset + count - at);
    s.adapter.Append(s.slot, tail, tail);
    pass_ends.push_back(offset + count);
    return {count, offset + count == prompt.size()};
  }
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    auto hash = s.adapter.RecurrentHash(s.slot);
    if (window_rows)
      for (const auto token : s.adapter.WindowTokens(s.slot))
        hash = (hash ^ token) * 0x100000001b3ULL;
    return {.token = static_cast<TextRunnerToken>(hash % 100000), .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    const auto& s = dynamic_cast<const State&>(state);
    return s.adapter.Positions(s.slot).front().valid_rows;
  }
};

// Counts real serving acquisitions, without pretending that FakeStream models
// native HIP memory. The physical pool and its fences have separate fake-HIP
// regressions; this fixture exercises the production consumer bound.
struct BoundedTransfers : std::enable_shared_from_this<BoundedTransfers> {
  explicit BoundedTransfers(std::size_t capacity) : capacity(capacity) {}
  struct Owner {
    std::shared_ptr<BoundedTransfers> pool;
    ~Owner() {
      const std::lock_guard lock(pool->mutex);
      assert(pool->live);
      --pool->live;
    }
  };
  const std::size_t capacity;
  const std::thread::id main{std::this_thread::get_id()};
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t live{}, peak{}, refused{};
  std::size_t rendezvous_width{}, participants{}, entered{};
  std::map<std::thread::id, std::size_t> thread_acquisitions;
  bool hold_background{}, background_submitted{};

  struct Usage {
    std::size_t live, peak, refused;
  };
  Usage Snapshot() {
    const std::lock_guard lock(mutex);
    return {live, peak, refused};
  }

  std::unique_ptr<cache::Stream> Acquire() {
    const bool foreground =
        std::this_thread::get_id() == main || transfer_foreground_caller;
    std::shared_ptr<Owner> owner;
    {
      std::unique_lock lock(mutex);
      if (live == capacity) {
        ++refused;
        return {};
      }
      owner = std::make_shared<Owner>(shared_from_this());
      peak = std::max(peak, ++live);
      if (transfer_foreground_caller && rendezvous_width &&
          ++thread_acquisitions[std::this_thread::get_id()] ==
              rendezvous_width) {
        ++entered;
        changed.notify_all();
        assert(changed.wait_for(lock, std::chrono::seconds(5),
                                [&] { return entered == participants; }));
      }
    }
    return std::make_unique<FakeStream>(
        true, std::move(owner),
        foreground ? std::function<void()>{} : [self = shared_from_this()] {
          std::unique_lock lock(self->mutex);
          if (!self->hold_background)
            return;
          self->background_submitted = true;
          self->changed.notify_all();
          self->changed.wait(lock, [&] { return !self->hold_background; });
        });
  }
  void Rendezvous(std::size_t count, std::size_t width) {
    const std::lock_guard lock(mutex);
    participants = count;
    rendezvous_width = width;
    entered = 0;
    thread_acquisitions.clear();
  }
  void BlockBackground() {
    const std::lock_guard lock(mutex);
    hold_background = true;
    background_submitted = false;
  }
  void WaitForBackground() {
    std::unique_lock lock(mutex);
    assert(changed.wait_for(lock, kDiskWriteHang,
                            [&] { return background_submitted; }));
  }
  void ReleaseBackground() {
    const std::lock_guard lock(mutex);
    hold_background = false;
    changed.notify_all();
  }
};

class TransferRunner final : public Runner {
public:
  mutable std::size_t sessions{};
  mutable std::shared_ptr<BoundedTransfers> transfers;
  bool copy_chunks{true};
  std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram,
                                           std::size_t count) const override {
    sessions = count;
    const auto plan = hip::PlanComponentTransfers(count);
    transfers = std::make_shared<BoundedTransfers>(plan.leases);
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->stream = [pool = transfers] { return pool->Acquire(); };
    resources->transfer_batch_size = 16;
    const auto allocations = std::make_shared<std::mutex>();
    resources->allocate =
        [allocate = resources->allocate, allocations,
         copy = copy_chunks](const cache::PayloadRequest& request) {
          const std::lock_guard lock(*allocations);
          auto buffer = allocate(request);
          if (copy) {
            buffer.borrow = {};
            buffer.allocation = nullptr;
          }
          return buffer;
        };
    return resources;
  }
};

inline void Prefill(TextRunnerPool::Request& request) {
  while (!request.prefill_complete())
    (void)request.Prefill(8);
}
inline TextRunnerToken Generate(TextRunnerPool::Request& request) {
  const auto token = request.SelectNext().token;
  request.Advance();
  return token;
}

inline void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}
inline void Finish(TextRunnerPool::Request& request, std::size_t budget = 64) {
  while (!request.prefill_complete())
    (void)request.Prefill(budget);
}

// A log sink that hands each write, a whole line (Logger::Log), to `watch`.
// `watch` runs under the logger's lock, so it must not log.
class WatchedLog final : public std::stringbuf {
public:
  explicit WatchedLog(std::function<void(std::string_view)> watch)
      : watch_(std::move(watch)) {}

protected:
  std::streamsize xsputn(const char* text, std::streamsize count) override {
    if (watch_)
      watch_(std::string_view(text, static_cast<std::size_t>(count)));
    return std::stringbuf::xsputn(text, count);
  }

private:
  std::function<void(std::string_view)> watch_;
};
// Runs `run` with the cache log captured at info level and returns the log.
// `watch` sees each line as it is logged.
template<typename Run>
std::string CaptureCacheLog(const Run& run,
                            std::function<void(std::string_view)> watch = {}) {
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  WatchedLog output(std::move(watch));
  auto* previous_sink = std::clog.rdbuf(&output);
  try {
    run();
  } catch (...) {
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    throw;
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  return output.str();
}
// The log lines that contain `needle`.
inline std::vector<std::string> LogLines(const std::string& log,
                                         std::string_view needle) {
  std::vector<std::string> lines;
  std::istringstream input(log);
  for (std::string line; std::getline(input, line);)
    if (line.find(needle) != std::string::npos)
      lines.push_back(line);
  return lines;
}

// A runner whose capture allocations or streams can be refused on demand, to
// reach each refusal site.
class RefusingRunner final : public Runner {
public:
  mutable bool refuse_allocations{}, refuse_streams{};
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->allocate = [this, allocate = std::move(resources->allocate)](
                              const cache::PayloadRequest& request) {
      if (refuse_allocations)
        throw cache::ResourceExhausted();
      return allocate(request);
    };
    resources->stream = [this, stream = std::move(resources->stream)] {
      if (refuse_streams)
        throw cache::ResourceExhausted();
      return stream();
    };
    // A backing that cannot grow: the refusal names it (#1898).
    resources->committed_backing_bytes = [] { return std::size_t{4096}; };
    // Part of it given back to the host, below a capacity of 8192 bytes.
    resources->surrendered_backing_bytes = [] { return std::size_t{1024}; };
    // Part of it borrowed by sessions.
    resources->lent_backing_bytes = [] { return std::size_t{2048}; };
    resources->backing_capacity_bytes = [] { return std::size_t{8192}; };
    resources->backing_limit = [this]() -> const char* {
      return refuse_allocations ? "host_reserve" : nullptr;
    };
    return resources;
  }
};

/// Bytes a disk cache holds in its managed files.
[[maybe_unused]] std::uintmax_t ManagedBytes(
    const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::recursive_directory_iterator(directory / "v2"))
    if (file.is_regular_file())
      bytes += file.file_size();
  return bytes;
}

// Process-wide outstanding session state for one test: removes it and
// restores the lending flag when the scope ends.
class OutstandingStateScope final {
public:
  explicit OutstandingStateScope(std::size_t bytes)
      : ledger_(mem::StateLedger::Process()),
        bytes_(bytes),
        lending_(ledger_.LendingEnabled()) {
    ledger_.AddReserved(bytes_);
    ledger_.EnableLending();
  }
  ~OutstandingStateScope() {
    ledger_.RemoveReserved(bytes_);
    if (lending_)
      ledger_.EnableLending();
    else
      ledger_.DisableLending();
  }
  OutstandingStateScope(const OutstandingStateScope&) = delete;
  OutstandingStateScope& operator=(const OutstandingStateScope&) = delete;

private:
  mem::StateLedger& ledger_;
  std::size_t bytes_;
  bool lending_;
};
}  // namespace

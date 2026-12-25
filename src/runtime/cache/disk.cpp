#include "src/runtime/cache/disk.hpp"

#include <gufo/cache_manifest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/fs.hpp"

namespace gufo::cache {
namespace detail {
struct DiskAvailability {
  ResourceCharge metadata;
  std::atomic<bool> quarantined{false};
};
}  // namespace detail
namespace {
// New payloads are synchronized in batches by concurrent threads.
constexpr std::size_t kPayloadSyncBatch = 128;
constexpr std::size_t kPayloadSyncThreads = 32;
#ifdef GUFO_CACHE_TESTING
thread_local void (*reference_validation_hook)(bool) noexcept {};
#endif
template<class F>
struct Finally {
  F action;
  ~Finally() { action(); }
};
DiskPublicationStats Difference(const DiskPublicationStats& after,
                                const DiskPublicationStats& before) {
  return {after.fsync_calls - before.fsync_calls,
          after.fsync_ns - before.fsync_ns,
          after.filesystem_ns - before.filesystem_ns,
          after.checksum_ns - before.checksum_ns,
          after.metadata_lock_ns - before.metadata_lock_ns,
          after.io_lock_ns - before.io_lock_ns};
}
class CostTimer {
public:
  explicit CostTimer(std::uint64_t& cost)
      : cost_(cost), start_(std::chrono::steady_clock::now()) {}
  ~CostTimer() {
    cost_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now() - start_)
                 .count();
  }

private:
  std::uint64_t& cost_;
  std::chrono::steady_clock::time_point start_;
};
[[noreturn]] void Invalid() {
  throw std::invalid_argument("invalid cache v2 manifest");
}
std::uint64_t Add(std::uint64_t a, std::uint64_t b) {
  if (b > UINT64_MAX - a)
    Invalid();
  return a + b;
}
std::uint64_t Multiply(std::uint64_t a, std::uint64_t b) {
  if (a && b > UINT64_MAX / a)
    Invalid();
  return a * b;
}
// The C interface mirrors these definitions.
static_assert(GUFO_CACHE_APPEND_ROWS ==
              static_cast<int>(ComponentKind::kAppendRows));
static_assert(GUFO_CACHE_PRIVATE_STATE ==
              static_cast<int>(ComponentKind::kPrivateState));
static_assert(GUFO_CACHE_WINDOW_ROWS ==
              static_cast<int>(ComponentKind::kWindowRows));
static_assert(GUFO_CACHE_MAX_PURPOSE ==
              static_cast<int>(CheckpointPurpose::kLearned));
static_assert(GUFO_CACHE_FORMAT_VERSION == kDiskFormatVersion);
static_assert(GUFO_CACHE_WINDOW_FORMAT_VERSION == kDiskWindowFormatVersion);
static_assert(GUFO_CACHE_MAX_MANIFEST_BYTES == kMaxManifestBytes);
static_assert(std::is_same_v<Token, std::uint32_t> &&
              sizeof(DiskFileId) == sizeof(GufoCachePayload::file));
// Throws for a failed codec call: a rejected manifest as before, memory
// exhaustion as std::bad_alloc, and an exception of a callback as itself.
void Check(GufoCacheStatus status,
           const core::ffi::CallbackFailure* failure = nullptr) {
  if (failure)
    failure->Rethrow();
  switch (status) {
    case GUFO_CACHE_COMPLETE:
      return;
    case GUFO_CACHE_REJECTED:
      Invalid();
    case GUFO_CACHE_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_CACHE_STOPPED:
    case GUFO_CACHE_INTERNAL:
      break;
  }
  throw std::logic_error("disk manifest codec failed");
}
GufoCachePayload CodecPayload(const DiskPayload& p) {
  GufoCachePayload c{};
  std::copy(p.file.begin(), p.file.end(), c.file);
  c.bytes = p.bytes;
  c.checksum = p.checksum;
  return c;
}
DiskPayload FromCodec(const GufoCachePayload& c) {
  DiskPayload p;
  std::copy(std::begin(c.file), std::end(c.file), p.file.begin());
  p.bytes = c.bytes;
  p.checksum = c.checksum;
  return p;
}
std::optional<DiskPayload> OptionalPayload(int present,
                                           const GufoCachePayload& c) {
  if (!present)
    return {};
  return FromCodec(c);
}
struct MetadataPlan {
  // `retained` includes the token bytes, `tokens` counts them.
  std::size_t retained{}, references{}, tokens{};
};
MetadataPlan RetainedMetadata(const GufoCacheManifestPlan& plan) {
  auto retained = Add(plan.input_bytes, plan.tokens * sizeof(Token));
  retained = Add(retained, plan.components * sizeof(DiskComponent));
  retained = Add(retained, plan.chunks * sizeof(DiskPayload));
  return {retained, plan.references, plan.tokens};
}
MetadataPlan PlanMetadata(std::span<const std::uint8_t> bytes) {
  GufoCacheManifestPlan plan{};
  Check(gufo_cache_manifest_plan(bytes.data(), bytes.size(), &plan));
  return RetainedMetadata(plan);
}
class Fd {
public:
  explicit Fd(platform::PlatformFile value = platform::kInvalidFile)
      : value_(value) {}
  ~Fd() { platform::CloseFile(value_); }
  Fd(Fd&& o) noexcept : value_(o.value_) { o.value_ = platform::kInvalidFile; }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd& operator=(Fd&&) = delete;
  platform::PlatformFile Get() const { return value_; }
  void Swap(Fd& other) { std::swap(value_, other.value_); }

private:
  platform::PlatformFile value_;
};
[[noreturn]] void IoError(const std::string& message,
                          const std::error_code& ec) {
  throw std::runtime_error(message + ": " + ec.message());
}
// Synchronizes files on helper threads while the caller continues; Wait()
// helps finish them. File systems commit concurrent synchronizations together,
// while one at a time each small file waits for its own commit (#1180).
class ConcurrentSync {
public:
  ConcurrentSync(std::span<const platform::PlatformFile> files,
                 std::size_t threads)
      : files_(files), begin_(std::chrono::steady_clock::now()) {
    threads = std::min(threads, files.size());
    workers_.reserve(threads);
    for (std::size_t i = 0; i < threads; ++i) {
      try {
        workers_.emplace_back([this] { Work(); });
      } catch (const std::system_error&) {
        break;  // Wait() completes the remaining files.
      }
    }
  }
  ConcurrentSync(const ConcurrentSync&) = delete;
  ConcurrentSync& operator=(const ConcurrentSync&) = delete;
  ~ConcurrentSync() { Stop(); }
  // Returns the first failure once every file has been attempted.
  std::error_code Wait() {
    Work();
    Stop();
    return failure_;
  }
  [[nodiscard]] std::size_t Files() const { return files_.size(); }
  [[nodiscard]] std::uint64_t ElapsedNs() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end_ - begin_)
        .count();
  }

private:
  void Work() {
    for (std::size_t i; (i = next_.fetch_add(1)) < files_.size();) {
      std::error_code ec;
      if (!platform::SyncFile(files_[i], ec)) {
        std::lock_guard guard(failure_mutex_);
        if (!failure_)
          failure_ = ec ? ec : std::make_error_code(std::errc::io_error);
      }
    }
  }
  void Stop() {
    // Joining also orders the workers' failure writes before Wait() reads.
    workers_.clear();
    end_ = std::chrono::steady_clock::now();
  }
  std::span<const platform::PlatformFile> files_;
  std::chrono::steady_clock::time_point begin_, end_;
  std::atomic<std::size_t> next_{};
  std::mutex failure_mutex_;
  std::error_code failure_;
  std::vector<std::jthread> workers_;
};
void SyncDirectoryFd(const platform::Directory& directory) {
  std::error_code ec;
  if (!platform::SyncDirectory(directory, ec))
    IoError("sync cache file/directory", ec);
}
platform::Directory DirectoryAt(const platform::Directory& parent,
                                const char* name) {
  std::error_code ec;
  if (!platform::MakeDirectoryAt(parent, name, ec))
    IoError("create cache directory", ec);
  auto directory = platform::OpenDirectoryAt(parent, name, ec);
  if (!directory.valid())
    IoError(std::string("open cache directory ") + name, ec);
  return directory;
}
template<typename F>
void Scan(const platform::Directory& directory, F visit) {
  std::error_code ec;
  if (!platform::ListDirectory(
          directory,
          [&](std::string_view name, const platform::FileInfo& info) {
            // ListDirectory reports every entry; callers expect regular
            // files only.
            if (info.regular)
              visit(std::string(name), info);
          },
          ec))
    IoError("scan cache directory", ec);
}
std::optional<DiskFileId> ParseName(const std::string& name) {
  if (name.size() != 36 || name.substr(32) != ".bin")
    return {};
  DiskFileId id;
  for (std::size_t i = 0; i < 16; ++i) {
    auto hex = [](char c) -> int {
      if (c >= '0' && c <= '9')
        return c - '0';
      if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
      return -1;
    };
    const int a = hex(name[2 * i]), b = hex(name[2 * i + 1]);
    if (a < 0 || b < 0)
      return {};
    id[i] = (a << 4) | b;
  }
  return id;
}
// The set of file ids one directory must keep.
//
// The manifest set is a DAG: a descendant inherits its ancestor's chunks, so
// one id appears once per manifest that carries it. A vector of every
// reference therefore holds a copy per manifest -- a million copies over a
// thousand checkpoints that share a thousand chunks -- and sorting it orders
// all of them to answer questions about a thousand distinct ids. Open
// addressing costs one probe per reference and one slot per distinct id, and
// the sweep's answers are the same; only the order it visits them in differs.
class IdSet {
public:
  // Holds `expected` ids below the load factor in one allocation, for a caller
  // that knows how many distinct ids it will insert. Sizing for anything larger
  // is worse than growing: doubling rehashes only the ids already present,
  // while an oversized table pays in the pages it touches.
  void Reserve(std::size_t expected) {
    auto wanted = kInitialSlots;
    while (wanted < MinSlots(expected))
      wanted *= 2;
    if (wanted > slots_.size())
      Rehash(wanted);
  }
  void Insert(const DiskFileId& id) {
    if (size_ + 1 > Capacity())
      Rehash(slots_.size() * 2);
    auto slot = Probe(id);
    if (state_[slot] & kUsed)
      return;
    slots_[slot] = id;
    state_[slot] = kUsed;
    ++size_;
  }
  [[nodiscard]] bool Contains(const DiskFileId& id) const {
    return state_[Probe(id)] & kUsed;
  }

private:
  // An all-zero id is a legal file id, so the state byte, not the key, tells
  // a free slot from an occupied one.
  static constexpr std::uint8_t kUsed = 1;
  static constexpr std::size_t kMaxLoadPercent = 70;
  // Ids the table holds at the load factor. Both the growth test and the
  // reserve arithmetic read the percent through a helper, so the two cannot
  // disagree about its scale: an insert past the capacity would leave no free
  // slot to end a probe run, which is a spin, not a wrong answer.
  [[nodiscard]] std::size_t Capacity() const noexcept {
    return slots_.size() * kMaxLoadPercent / 100;
  }
  static std::size_t MinSlots(std::size_t ids) {
    return (ids * 100 + kMaxLoadPercent - 1) / kMaxLoadPercent;
  }
  // Returns the slot holding id, or the free slot its probe run ends on.
  [[nodiscard]] std::size_t Probe(const DiskFileId& id) const {
    const auto mask = slots_.size() - 1;
    std::size_t slot = DiskFileHash(id) & mask;
    while ((state_[slot] & kUsed) && slots_[slot] != id)
      slot = (slot + 1) & mask;
    return slot;
  }
  void Rehash(std::size_t wider) {
    std::vector<DiskFileId> ids(wider, DiskFileId{});
    std::vector<std::uint8_t> state(wider, 0);
    for (std::size_t slot = 0; slot < state_.size(); ++slot) {
      if (!(state_[slot] & kUsed))
        continue;
      std::size_t target = DiskFileHash(slots_[slot]) & (wider - 1);
      while (state[target] & kUsed)
        target = (target + 1) & (wider - 1);
      ids[target] = slots_[slot];
      state[target] = state_[slot];
    }
    slots_.swap(ids);
    state_.swap(state);
  }
  static constexpr std::size_t kInitialSlots = 16;
  std::vector<DiskFileId> slots_ =
      std::vector<DiskFileId>(kInitialSlots, DiskFileId{});
  std::vector<std::uint8_t> state_ =
      std::vector<std::uint8_t>(kInitialSlots, 0);
  std::size_t size_{};
};
// What recovery knows about one payload file a manifest references: how the
// directory listing saw it, and the first complete manifest's claim on it.
struct RecoveredClaim {
  DiskFileId file{};
  const DiskManifest* manifest{};
  const ComponentDescriptor* descriptor{};
  const DiskPayload* payload{};
  Rows first{};
  std::uint64_t observed_bytes{};
  bool used{}, regular{}, conflict{};
};
// One directory's claims, a cache line each, in an open-addressing table. A
// node per claim made recovery of a million-file cache spend most of its time
// allocating and chasing them. The table's bytes are charged as it grows, so
// the charge follows distinct files rather than a worst case per reference.
class RecoveredClaims {
public:
  explicit RecoveredClaims(ResourceLedger& ledger) : ledger_(&ledger) {}
  RecoveredClaim& Insert(const DiskFileId& id) {
    if ((size_ + 1) * 4 > slots_.size() * 3)
      Grow(std::max<std::size_t>(16, slots_.size() * 2));
    auto& slot = slots_[Probe(slots_, id)];
    if (!slot.used) {
      slot.used = true;
      slot.file = id;
      ++size_;
    }
    return slot;
  }
  [[nodiscard]] RecoveredClaim* Find(const DiskFileId& id) {
    if (slots_.empty())
      return nullptr;
    auto& slot = slots_[Probe(slots_, id)];
    return slot.used ? &slot : nullptr;
  }
  [[nodiscard]] std::size_t Size() const noexcept { return size_; }

private:
  // The slot holding id, or the free slot its probe run ends on. The load
  // stays under three quarters, so a run always ends.
  static std::size_t Probe(const std::vector<RecoveredClaim>& slots,
                           const DiskFileId& id) {
    const auto mask = slots.size() - 1;
    std::size_t slot = DiskFileHash(id) & mask;
    while (slots[slot].used && slots[slot].file != id)
      slot = (slot + 1) & mask;
    return slot;
  }
  void Grow(std::size_t wider) {
    auto charge = ledger_->Reserve(ResourceCategory::kMetadata,
                                   Multiply(wider, sizeof(RecoveredClaim)));
    std::vector<RecoveredClaim> next(wider);
    for (const auto& slot : slots_)
      if (slot.used)
        next[Probe(next, slot.file)] = slot;
    slots_.swap(next);
    // The old table goes before its charge.
    std::vector<RecoveredClaim>().swap(next);
    charge_ = std::move(charge);
  }
  ResourceLedger* ledger_;
  ResourceReservation charge_;
  std::vector<RecoveredClaim> slots_;
  std::size_t size_{};
};
bool Regular(const platform::FileInfo& info) {
  return info.regular && info.links == 1;
}
bool Contains(const DiskManifest& manifest, bool private_file,
              const DiskPayload& payload) {
  for (const auto& c : manifest.components)
    if (private_file ? c.tail == payload || c.private_state == payload
                     : std::find(c.chunks.begin(), c.chunks.end(), payload) !=
                           c.chunks.end())
      return true;
  return false;
}
// The nine values that must agree before two manifests may share one payload
// file: one lineage, one component layout, the same rows, bytes and checksum.
// Recovery checks them between every pair already on disk and publication
// checks them against the candidate, so the rule has exactly one definition;
// comparison is defaulted, which compares members in order and stops at the
// first difference.
struct Geometry {
  std::uint64_t lineage{}, descriptor{}, layout_version{}, row_bytes{},
      rows_per_chunk{}, first{}, bytes{}, checksum{}, window_rows{};
  friend bool operator==(const Geometry&, const Geometry&) = default;
};
[[nodiscard]] inline Geometry GeometryOf(const DiskManifest& manifest,
                                         const ComponentDescriptor& descriptor,
                                         const DiskPayload& payload,
                                         Rows first) noexcept {
  return {manifest.lineage.value,
          descriptor.id.value,
          descriptor.layout_version,
          descriptor.row_bytes,
          descriptor.rows_per_chunk,
          first,
          payload.bytes,
          payload.checksum,
          descriptor.window_rows};
}
}  // namespace
std::uint64_t DiskChecksum(std::span<const std::uint8_t> bytes,
                           std::uint64_t crc) {
  Check(gufo_cache_checksum(bytes.data(), bytes.size(), crc, &crc));
  return crc;
}
namespace {
// The codec's C view of `m` with `tokens` in place of m.tokens. The chunks
// and components vectors own what the view points to and must outlive the
// codec call.
struct CodecView {
  CodecView(const DiskManifest& m, std::span<const Token> tokens);
  CodecView(const CodecView&) = delete;
  CodecView& operator=(const CodecView&) = delete;
  std::vector<GufoCachePayload> chunks;
  std::vector<GufoCacheComponent> components;
  GufoCacheManifest manifest{};
};
CodecView::CodecView(const DiskManifest& m, std::span<const Token> tokens) {
  // Reject oversized manifests before allocating the C view.
  if (m.components.size() > GUFO_CACHE_MAX_COMPONENTS)
    Invalid();
  std::size_t chunk_count{};
  for (const auto& c : m.components) {
    chunk_count += c.chunks.size();
    if (chunk_count > GUFO_CACHE_MAX_REFERENCES)
      Invalid();
  }
  chunks.reserve(chunk_count);
  components.reserve(m.components.size());
  for (const auto& c : m.components) {
    const auto& d = c.descriptor;
    const auto first = chunks.size();
    for (const auto& p : c.chunks)
      chunks.push_back(CodecPayload(p));
    components.push_back({
        .id = d.id.value,
        .layout_version = d.layout_version,
        .kind = static_cast<std::uint8_t>(d.kind),
        .row_bytes = d.row_bytes,
        .rows_per_chunk = d.rows_per_chunk,
        .state_bytes = d.state_bytes,
        .window_rows = d.window_rows,
        .position_id = c.position.id.value,
        .valid_rows = c.position.valid_rows,
        .chunks = c.chunks.empty() ? nullptr : chunks.data() + first,
        .chunk_count = c.chunks.size(),
        .has_tail = c.tail.has_value(),
        .tail = c.tail ? CodecPayload(*c.tail) : GufoCachePayload{},
        .has_private_state = c.private_state.has_value(),
        .private_state = c.private_state ? CodecPayload(*c.private_state)
                                         : GufoCachePayload{},
    });
  }
  manifest = GufoCacheManifest{
      .checkpoint = m.checkpoint.value,
      .lineage = m.lineage.value,
      .compatibility = {},
      .purpose = static_cast<std::uint8_t>(m.purpose),
      .rank = m.rank,
      .input = m.input.data(),
      .input_len = m.input.size(),
      .tokens = tokens.data(),
      .token_count = tokens.size(),
      .components = components.data(),
      .component_count = components.size(),
  };
  std::copy(m.compatibility.begin(), m.compatibility.end(),
            manifest.compatibility);
}
// Encodes `m` with `tokens` in place of m.tokens, so a store that holds an
// entry's tokens beside its manifest writes the same bytes.
void Encode(const DiskManifest& m, std::span<const Token> tokens,
            std::vector<std::uint8_t>& bytes) {
  const CodecView view(m, tokens);
  struct Output {
    std::vector<std::uint8_t>& bytes;
    core::ffi::CallbackFailure failure;
  } out{bytes, {}};
  const auto status = gufo_cache_manifest_encode(
      &view.manifest,
      [](void* context, std::size_t len) noexcept -> std::uint8_t* {
        auto& out = *static_cast<Output*>(context);
        return out.failure.Guard<std::uint8_t*>(nullptr, [&] {
          out.bytes.resize(len);
          return out.bytes.data();
        });
      },
      &out);
  Check(status, &out.failure);
}
}  // namespace
std::vector<std::uint8_t> EncodeManifest(const DiskManifest& m) {
  std::vector<std::uint8_t> bytes;
  Encode(m, m.tokens, bytes);
  return bytes;
}
DiskManifest DecodeManifest(std::span<const std::uint8_t> bytes) {
  // Reserves the exact capacities PlanMetadata accounts for.
  struct Decoder {
    DiskManifest m;
    core::ffi::CallbackFailure failure;
  } decoder;
  const GufoCacheManifestSink sink{
      .context = &decoder,
      .begin =
          [](void* context, const GufoCacheManifest* view) noexcept {
            auto& decoder = *static_cast<Decoder*>(context);
            return decoder.failure.Guard(1, [&] {
              auto& m = decoder.m;
              m.checkpoint.value = view->checkpoint;
              m.lineage.value = view->lineage;
              std::copy(std::begin(view->compatibility),
                        std::end(view->compatibility), m.compatibility.begin());
              m.purpose = static_cast<CheckpointPurpose>(view->purpose);
              m.rank = view->rank;
              m.input.assign(view->input, view->input + view->input_len);
              m.tokens.reserve(view->token_count);
              m.components.reserve(view->component_count);
              return 0;
            });
          },
      .tokens =
          [](void* context, const std::uint32_t* tokens,
             std::size_t count) noexcept {
            auto& decoder = *static_cast<Decoder*>(context);
            return decoder.failure.Guard(1, [&] {
              decoder.m.tokens.insert(decoder.m.tokens.end(), tokens,
                                      tokens + count);
              return 0;
            });
          },
      .component =
          [](void* context, const GufoCacheComponent* c) noexcept {
            auto& decoder = *static_cast<Decoder*>(context);
            return decoder.failure.Guard(1, [&] {
              DiskComponent component;
              auto& d = component.descriptor;
              d.id.value = c->id;
              d.layout_version = c->layout_version;
              d.kind = static_cast<ComponentKind>(c->kind);
              d.row_bytes = c->row_bytes;
              d.rows_per_chunk = c->rows_per_chunk;
              d.state_bytes = c->state_bytes;
              d.window_rows = c->window_rows;
              component.position = {{c->position_id}, c->valid_rows};
              component.chunks.reserve(c->chunk_count);
              component.tail = OptionalPayload(c->has_tail, c->tail);
              component.private_state =
                  OptionalPayload(c->has_private_state, c->private_state);
              decoder.m.components.push_back(std::move(component));
              return 0;
            });
          },
      .chunks =
          [](void* context, const GufoCachePayload* chunks,
             std::size_t count) noexcept {
            auto& decoder = *static_cast<Decoder*>(context);
            return decoder.failure.Guard(1, [&] {
              auto& target = decoder.m.components.back().chunks;
              for (std::size_t i = 0; i < count; ++i)
                target.push_back(FromCodec(chunks[i]));
              return 0;
            });
          },
  };
  Check(gufo_cache_manifest_decode(bytes.data(), bytes.size(), &sink),
        &decoder.failure);
  return std::move(decoder.m);
}
std::string DiskFileName(DiskFileId id) {
  constexpr char hex[] = "0123456789abcdef";
  std::string name;
  for (auto b : id) {
    name += hex[b >> 4];
    name += hex[b & 15];
  }
  return name + ".bin";
}
// An index slot also pays for its entry's shared manifest object: the
// DiskManifest header and the shared_ptr control block beside it.
constexpr std::size_t kEntrySlotBytes =
    sizeof(DurableEntry) + sizeof(DiskManifest) + 64;
struct DiskStore::Impl {
  // A uses/ record: last use, admitted bytes, reuse flag and position, the
  // wall-clock use time, then the checksum. Shorter records from earlier
  // versions still read; they lack the later fields.
  static constexpr std::size_t kUseRecordBytes = 48;
  ResourceLedger* ledger;
  ResourceCharge metadata, entry_capacity;
  platform::Directory root;
  Fd lock;
  platform::Directory version, manifests, chunks, private_files, temporary,
      uses;
  DiskStartupStats stats;
  std::vector<DurableEntry> entries;
  std::uint64_t budget_bytes;
  DiskPublicationStats publication_stats;
  // The uses/ record `name` of checkpoint `id`; zero when absent or invalid.
  [[nodiscard]] DiskUseHistory ReadUseHistory(CheckpointId id,
                                              const std::string& name) const;
  // Only a failed durability barrier can be retried by a streamed writer.
  // Startup and inconsistent claim counts still need explicit recovery.
  enum class Recovery { kNone, kExplicit, kBeforeStream };
  Recovery recovery{Recovery::kNone};
  // Publications batch durability with one syncfs until it fails other than
  // with a writeback error; then they fsync each payload. Under the publish
  // lock.
  bool use_syncfs{true};
  std::uint64_t next_epoch{1};
  DiskTokenStorage token_storage;
  DiskRetireResult Retire(CheckpointId, std::uint64_t);
  mutable std::timed_mutex mutex;
  mutable std::mutex index_mutex;
  mutable std::mutex stats_mutex;
  struct FileIdentity {
    platform::FileInfo info;
    std::uint64_t checksum;
    bool operator==(const FileIdentity& b) const = default;
  };
  struct VerifiedFile {
    ResourceCharge charge;
    FileIdentity identity;
  };
  std::mutex verification_mutex;
  // One entry per payload file whose bytes matched its checksum, until the
  // file is removed. A matching identity skips the next re-read.
  std::map<std::pair<bool, DiskFileIdKey>, VerifiedFile> verified;
  using Key = std::pair<bool, DiskFileIdKey>;
  struct KeyHash {
    // Mixes the key's two words directly, with the finaliser DiskFileHash
    // applies to the id's bytes; the private flag keeps a private payload
    // and a chunk of the same id apart.
    std::size_t operator()(const Key& key) const noexcept {
      const auto finalise = [](std::uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
      };
      return static_cast<std::size_t>(
          finalise(key.second.high) ^
          finalise(key.second.low + 0x9e3779b97f4a7c15ULL) ^
          (key.first ? 0x9e3779b97f4a7c15ULL : 0));
    }
  };
  // What a later publication must agree with about one payload file, held
  // for every indexed entry so publication and retirement answer from the
  // index instead of walking the tier. Geometry and digest are single-valued
  // per file: sharing requires equal geometry and equal digest, enforced at
  // every commit and by recovery, so one row describes every owner.
  struct ClaimEntry {
    // Geometry carries the payload's bytes and checksum: sharing requires
    // equal geometry, so one row answers reuse without extra fields.
    Geometry geometry{};
    CompatibilityDigest compatibility{};
    std::uint32_t owners{};
    // Charged per row (kClaimBytes): one row per distinct payload file, held
    // until its last owner goes. Not in the catalog's metadata allowance;
    // opening a store admits one row per file its manifests reference.
    ResourceCharge charge;
  };
  // Slot, links and allocator overhead per claim, derived like the catalog's
  // per-reference constant.
  static constexpr std::size_t kClaimBytes =
      sizeof(std::unordered_map<Key, ClaimEntry, KeyHash>::value_type) + 64;
  std::unordered_map<Key, ClaimEntry, KeyHash> claims;
  // Visits (private?, file, geometry, payload) for every reference of `m`.
  template<typename F>
  static void ForEachReference(const DiskManifest& m, F visit) {
    for (const auto& c : m.components) {
      const auto& d = c.descriptor;
      Rows first = FirstChunkRow(d, c.position.valid_rows);
      for (const auto& p : c.chunks) {
        visit(false, p.file, GeometryOf(m, d, p, first), p);
        first = Add(first, d.rows_per_chunk);
      }
      for (auto p : {c.tail, c.private_state})
        if (p)
          visit(true, p->file, GeometryOf(m, d, *p, first), *p);
    }
  }
  // Registers one manifest's references; called with the index lock held.
  // With `changed`, every key this call touched is reported newest-last, so
  // an unwinding publication can give back exactly what it took: the per-
  // claim ledger admission can fail partway, and a charge held as a claim
  // cannot fund another Reserve.
  void IndexClaimRefs(const DiskManifest& m, std::vector<Key>* changed) {
    ForEachReference(m, [&](bool is_private, const DiskFileId& file,
                            const Geometry& geometry, const DiskPayload&) {
      const Key key{is_private, DiskFileKey(file)};
      auto it = claims.find(key);
      if (it != claims.end()) {
        // Disagreement cannot be a legal store state: every earlier commit
        // validated its geometry and digest against this row. The payload's
        // bytes and checksum are part of the geometry.
        if (it->second.geometry != geometry ||
            it->second.compatibility != m.compatibility)
          Invalid();
        ++it->second.owners;
        if (changed)
          changed->push_back(key);
        return;
      }
      auto reservation =
          ledger->Reserve(ResourceCategory::kMetadata, kClaimBytes);
      auto [inserted, added] =
          claims.emplace(key, ClaimEntry{geometry, m.compatibility, 1, {}});
      try {
        inserted->second.charge = reservation.Convert();
      } catch (...) {
        claims.erase(inserted);
        throw;
      }
      if (changed)
        changed->push_back(key);
    });
  }
  // Gives back what IndexClaimRefs reported as changed. Validation refuses a
  // manifest that references one file at two positions, so a publication
  // registers each distinct key at most once.
  void RollbackClaims(const std::vector<Key>& changed) {
    for (const auto& key : changed) {
      auto it = claims.find(key);
      if (it == claims.end())
        continue;
      if (--it->second.owners == 0)
        EraseClaim(it);
    }
  }
  // Frees the row before its charge, as the catalog releases its records.
  void EraseClaim(decltype(claims)::iterator it) noexcept {
    auto charge = std::move(it->second.charge);
    auto node = claims.extract(it);
  }
  // Retires one manifest's references; called with the index lock held
  // together with the entry's removal, and reports which payload files lost
  // their last owner. Distinct ids per manifest make one decrement each.
  std::vector<std::pair<bool, DiskFileId>> UnlinkClaimRefs(
      const DiskManifest& m) {
    std::vector<std::pair<bool, DiskFileId>> gone;
    ForEachReference(m, [&](bool is_private, const DiskFileId& file,
                            const Geometry&, const DiskPayload&) {
      auto it = claims.find(Key{is_private, DiskFileKey(file)});
      if (it == claims.end()) {
        // A live entry's reference missing from the index means table and
        // entries disagree: hand the store to recovery rather than unlink
        // payload on a count that cannot be trusted.
        recovery = Recovery::kExplicit;
        return;
      }
      if (--it->second.owners == 0) {
        gone.emplace_back(is_private, file);
        EraseClaim(it);
      }
    });
    return gone;
  }
#ifdef GUFO_CACHE_TESTING
  // Cross-checks the claim index against a full walk of the indexed entries.
  void CheckClaims() const {
    std::unordered_map<Key, std::uint32_t, KeyHash> walked;
    for (const auto& entry : entries)
      ForEachReference(*entry.manifest_,
                       [&](bool is_private, const DiskFileId& file,
                           const Geometry&, const DiskPayload&) {
                         ++walked[Key{is_private, DiskFileKey(file)}];
                       });
    if (walked.size() != claims.size())
      throw std::logic_error("claim index size drifted from the tier");
    for (const auto& [key, owners] : walked) {
      auto it = claims.find(key);
      if (it == claims.end() || it->second.owners != owners)
        throw std::logic_error("claim index owners drifted from the tier");
    }
  }
#endif
  bool VerificationCached(std::pair<bool, DiskFileIdKey> key,
                          const FileIdentity& identity) {
    std::lock_guard guard(verification_mutex);
    auto it = verified.find(key);
    return it != verified.end() && it->second.identity == identity;
  }
  void RememberVerified(std::pair<bool, DiskFileIdKey> key,
                        const FileIdentity& identity) {
    std::lock_guard guard(verification_mutex);
    auto it = verified.find(key);
    if (it != verified.end()) {
      it->second.identity = identity;
      return;
    }
    try {
      auto reservation = ledger->Reserve(ResourceCategory::kMetadata, 256);
      auto [inserted, added] =
          verified.emplace(key, VerifiedFile{{}, identity});
      try {
        inserted->second.charge = reservation.Convert();
      } catch (...) {
        verified.erase(inserted);
        throw;
      }
    } catch (const std::bad_alloc&) {
      // Verification caching is optional; the completed read remains valid.
    }
  }
  // Told of every chunk or private file unlinked; see SetRemovalObserver.
  std::function<void(bool, DiskFileId)> removal_observer;
  void ForgetVerified(std::pair<bool, DiskFileIdKey> key) {
    std::unique_lock guard(verification_mutex);
    auto node = verified.extract(key);
    guard.unlock();
    // The charge returns to the ledger outside the verification lock.
    node = {};
  }
#ifdef GUFO_CACHE_TESTING
  std::function<void(DiskPublicationStep)> crash_hook;
#define DISK_STEP(step)                      \
  do {                                       \
    if (crash_hook)                          \
      crash_hook(DiskPublicationStep::step); \
  } while (false)
#else
#define DISK_STEP(step) \
  do {                  \
  } while (false)
#endif
  // Serializes scheduling and waiting on `reclamation`; `reclamation_error`
  // keeps its failure for every later waiter until the next ReclaimOrphans,
  // which reports it unless a waiter has (`reclamation_error_reported`).
  std::mutex reclamation_mutex;
  std::exception_ptr reclamation_error;
  bool reclamation_error_reported{};
  // The orphans the constructor's one listing of the cache found: what the
  // first sweep must remove, so a restart does not list the cache again.
  // Dropped (the sweep then lists everything) once it is no longer the whole
  // answer: past kListedOrphans, when recovery rejected a manifest whose
  // payload files it does not name, or when a publication or retirement ran
  // first and may have changed what is referenced.
  struct ListedOrphan {
    std::uint8_t directory;  // index into SweepOrder()
    DiskFileId file;
    std::uint64_t bytes;
  };
  static constexpr std::size_t kListedOrphans = 1 << 16;
  std::optional<std::vector<ListedOrphan>> listed_orphans;
  enum : std::uint8_t { kManifests, kChunks, kPrivate, kUses, kTemporary };
  // Manifests go first, and that removal is made durable before dependencies:
  // a crash must never resurrect a manifest with deleted bytes.
  std::array<const platform::Directory*, 5> SweepOrder() const {
    return {&manifests, &chunks, &private_files, &uses, &temporary};
  }
  void ListOrphan(std::uint8_t directory, const DiskFileId& file,
                  const platform::FileInfo& st) {
    // Removal skips anything but a singly linked regular file.
    if (!listed_orphans || !Regular(st))
      return;
    if (listed_orphans->size() == kListedOrphans)
      listed_orphans.reset();
    else
      listed_orphans->push_back({directory, file, st.size});
  }
  // Declared last: future joins before state/FDs/lock are destroyed.
  std::future<void> reclamation;

  Impl(ResourceLedger& l, const std::filesystem::path& path,
       std::uint64_t budget, ResourceReservation reservation,
       DiskTokenStorage storage, const DiskRecoveredTokens& recovered)
      : ledger(&l),
        metadata(reservation.Convert()),
        root(OpenRoot(path)),
        lock(OpenLock(root, path)),
        version(DirectoryAt(root, "v2")),
        manifests(DirectoryAt(version, "manifests")),
        chunks(DirectoryAt(version, "chunks")),
        private_files(DirectoryAt(version, "private")),
        temporary(DirectoryAt(version, "tmp")),
        uses(DirectoryAt(version, "uses")),
        budget_bytes(budget),
        token_storage(storage) {
    // Persist the layout, including a newly created root and ancestors, before
    // any checkpoint can rely on these directory entries.
    SyncDirectoryFd(version);
    SyncDirectoryFd(root);
    std::error_code ec;
    if (!platform::SyncAncestors(root, ec))
      IoError("sync cache ancestors", ec);
    // Every managed directory is listed once. The listing gives the managed
    // bytes, each dependency's size for ValidateReferences and the orphans
    // for the first sweep; a file is stat'd once per start.
    listed_orphans.emplace();
    using Listed = std::pair<DiskFileId, platform::FileInfo>;
    std::vector<Listed> manifest_files, use_files;
    const auto list = [&](const platform::Directory& directory,
                          std::vector<Listed>& files) {
      Scan(directory,
           [&](const std::string& name, const platform::FileInfo& st) {
             if (auto id = ParseName(name)) {
               stats.managed_bytes = Add(stats.managed_bytes, st.size);
               files.emplace_back(*id, st);
             }
           });
    };
    list(manifests, manifest_files);
    list(uses, use_files);
    Scan(temporary, [&](const std::string& name, const platform::FileInfo& st) {
      if (auto id = ParseName(name)) {
        stats.managed_bytes = Add(stats.managed_bytes, st.size);
        // No manifest references a temporary: each is a publication that
        // never renamed.
        ListOrphan(kTemporary, *id, st);
      }
    });
    if (const auto manifest_count = manifest_files.size()) {
      auto entry_reservation =
          ledger->Reserve(ResourceCategory::kMetadata,
                          Multiply(manifest_count, kEntrySlotBytes));
      std::vector<DurableEntry> allocated;
      allocated.reserve(manifest_count);
      if (allocated.capacity() != manifest_count)
        throw std::logic_error("unexpected disk index capacity");
      entry_capacity = entry_reservation.Convert();
      entries.swap(allocated);
    }
    for (const auto& [id, st] : manifest_files) {
      DurableEntry entry;
      try {
        entry = ReadManifest(DiskFileName(id), st);
      } catch (const std::invalid_argument&) {
        ++stats.rejected_manifests;
        continue;
      }
      entry.file_ = id;
      entry.epoch_ = next_epoch++;
      if (recovered) {
        // Hand the tokens off now, so recovery holds one manifest's tokens
        // at a time rather than every checkpoint's. The sink's failures are
        // its own, never a rejected manifest.
        recovered(entry, entry.tokens_);
        ReleaseTokens(entry);
      }
      entries.push_back(std::move(entry));
    }
    const auto undecoded = stats.rejected_manifests;
    ValidateReferences();
    // A manifest that did not decode names no payload, so the listing already
    // knows its orphans. One rejected for its references leaves payload files
    // only it named: the full sweep finds those.
    if (stats.rejected_manifests != undecoded)
      listed_orphans.reset();
    if (listed_orphans) {
      IdSet live;
      live.Reserve(entries.size());
      for (const auto& entry : entries)
        live.Insert(entry.file_);
      // uses/ is keyed by the manifest file id.
      for (const auto& [id, st] : manifest_files)
        if (!live.Contains(id))
          ListOrphan(kManifests, id, st);
      for (const auto& [id, st] : use_files)
        if (!live.Contains(id))
          ListOrphan(kUses, id, st);
    }
    // Rejected manifests still own on-disk claims until durably reclaimed. A
    // new write could otherwise fill their missing dependencies and resurrect
    // conflicting checkpoint identities on the next restart.
    if (stats.rejected_manifests != 0)
      recovery = Recovery::kExplicit;
    // A process abort can leave unsynced renames or deletions in any managed
    // namespace. Persist the discovered namespace before exposing entries or
    // spending deletion credits; no payload reads or orphan cleanup are needed.
    for (const platform::Directory* directory :
         {&manifests, &chunks, &private_files, &temporary})
      SyncDirectoryFd(*directory);
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
      return DiskFileLess{}(a.file_, b.file_);
    });
  }
  ~Impl() {
    if (reclamation.valid())
      reclamation.wait();
    while (!verified.empty()) {
      auto node = verified.extract(verified.begin());
      auto charge = std::move(node.mapped().charge);
      node = {};
    }
    while (!claims.empty())
      EraseClaim(claims.begin());
  }
  // The charge a decoded manifest of `plan` keeps beside its tokens, and the
  // tokens' own, which kSeparate holds apart: retained = manifest + tokens.
  std::pair<ResourceReservation, ResourceReservation> ReserveRetained(
      const MetadataPlan& plan) {
    const auto tokens = token_storage == DiskTokenStorage::kSeparate
                            ? Multiply(plan.tokens, sizeof(Token))
                            : 0;
    auto manifest =
        ledger->Reserve(ResourceCategory::kMetadata, plan.retained - tokens);
    auto separate = tokens
                        ? ledger->Reserve(ResourceCategory::kMetadata, tokens)
                        : ResourceReservation{};
    return {std::move(manifest), std::move(separate)};
  }
  // Records the token count and, under kSeparate, moves the decoded tokens
  // out of the not yet shared manifest, under their own charge.
  void SeparateTokens(DurableEntry& entry, ResourceReservation& tokens) {
    entry.token_count_ = entry.manifest_->tokens.size();
    if (token_storage != DiskTokenStorage::kSeparate)
      return;
    entry.tokens_ = std::move(entry.manifest_->tokens);
    if (tokens)
      entry.tokens_metadata_ = tokens.Convert();
  }
  // Pins the publication described at position `described`. Retirements only
  // move an entry toward the front, so it is there or before, usually close;
  // an epoch names one publication.
  DiskReadPin Pin(std::size_t described, std::uint64_t epoch) const {
    const std::lock_guard guard(index_mutex);
    DiskReadPin pin;
    for (auto i = std::min(described + 1, entries.size()); i-- > 0;) {
      const auto& entry = entries[i];
      if (entry.epoch_ != epoch)
        continue;
      if (entry.durable_ && entry.available_) {
        pin.token_ = entry.pin_;
        pin.epoch_ = epoch;
      }
      break;
    }
    return pin;
  }
  std::span<const Token> Held(const DurableEntry& entry) const {
    return token_storage == DiskTokenStorage::kSeparate
               ? std::span<const Token>(entry.tokens_)
               : std::span<const Token>(entry.manifest_->tokens);
  }
  // Frees the vector before its charge.
  static void ReleaseTokens(DurableEntry& entry) noexcept {
    std::vector<Token>().swap(entry.tokens_);
    entry.tokens_metadata_ = {};
  }
  // Lists one payload directory: charges every file, and hands each to
  // `referenced`, which says whether a manifest names it.
  template<typename F>
  void ListPayloads(bool is_private, F referenced) {
    Scan(is_private ? private_files : chunks,
         [&](const std::string& name, const platform::FileInfo& st) {
           const auto id = ParseName(name);
           if (!id)
             return;
           stats.managed_bytes = Add(stats.managed_bytes, st.size);
           if (!referenced(*id, st))
             ListOrphan(is_private ? kPrivate : kChunks, *id, st);
         });
  }
  void ValidateReferences() {
    if (entries.empty()) {
      for (const bool is_private : {false, true})
        ListPayloads(is_private,
                     [](const auto&, const auto&) { return false; });
      return;
    }
#ifdef GUFO_CACHE_TESTING
    const auto hook = reference_validation_hook;
    if (hook)
      hook(true);
    const Finally leave_scope{[hook] {
      if (hook)
        hook(false);
    }};
#endif
    std::size_t references{};
    for (const auto& entry : entries)
      for (const auto& c : entry.manifest_->components)
        references = Add(
            references, c.chunks.size() + bool(c.tail) + bool(c.private_state));
    stats.dependency_references = references;
    // One temporary row per distinct dependency: first its filesystem
    // observation, then its borrowed canonical claim. Do not index orphan
    // directory entries or retain another metadata cache after recovery.
    // The tables charge themselves; this covers the two compact arrays. It is
    // temporary working capacity, never evidence of retained physical backing.
    auto working = ledger->Reserve(
        ResourceCategory::kMetadata,
        Add(Multiply(entries.size(), sizeof(std::size_t) + 1), 2 * 64));
    // Chunks, then private files: the two id namespaces.
    std::optional<std::array<RecoveredClaims, 2>> recovered_claims;
    recovered_claims.emplace(std::array<RecoveredClaims, 2>{
        RecoveredClaims(*ledger), RecoveredClaims(*ledger)});
    auto& table = *recovered_claims;
    std::vector<std::size_t> checkpoints(entries.size());
    std::vector<std::uint8_t> rejected(entries.size());
    if (checkpoints.capacity() != entries.size() ||
        rejected.capacity() != entries.size())
      throw std::logic_error("unexpected disk validation capacity");
    // Visits (private?, payload, descriptor, first row) for every reference.
    const auto each = [](const DiskManifest& m, auto visit) {
      for (const auto& c : m.components) {
        Rows first = FirstChunkRow(c.descriptor, c.position.valid_rows);
        for (const auto& p : c.chunks) {
          visit(false, p, c.descriptor, first);
          first = Add(first, c.descriptor.rows_per_chunk);
        }
        for (const auto* p : {&c.tail, &c.private_state})
          if (*p)
            visit(true, p->value(), c.descriptor, first);
      }
    };
    for (const auto& entry : entries)
      each(*entry.manifest_, [&](bool is_private, const DiskPayload& p,
                                 const ComponentDescriptor&,
                                 Rows) { table[is_private].Insert(p.file); });
    // The directory listing is the observation: one per file, with no stat
    // per dependency. A dependency the listing does not show as a regular
    // file stays unobserved, and rejects its owners below.
    for (const bool is_private : {false, true})
      ListPayloads(is_private,
                   [&](const DiskFileId& file, const platform::FileInfo& st) {
                     auto* const observed = table[is_private].Find(file);
                     if (!observed)
                       return false;
                     observed->regular = Regular(st);
                     observed->observed_bytes = st.size;
                     return true;
                   });
    stats.distinct_dependency_files = table[0].Size() + table[1].Size();
    stats.dependency_stats = stats.distinct_dependency_files;
    // Shared files must describe the same immutable lineage/range/layout.
    // Private bytes cannot be aliased across checkpoints. Reject every side
    // of a conflict, independent of filesystem enumeration order.
    // Only complete manifests participate in geometry/alias and checkpoint-ID
    // conflicts, preserving the previous filter-before-conflict behavior.
    // Reuse observations only within this exclusive-ownership recovery. An
    // external writer ignoring LOCK is not made safe by repeated stat calls;
    // restore must still check its opened file, identity and payload checksum.
    const auto geometry = [](const RecoveredClaim& c) {
      return GeometryOf(*c.manifest, *c.descriptor, *c.payload, c.first);
    };
    std::size_t available{};
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const auto& m = *entries[i].manifest_;
      // Compare each reference with the actual size, not with whether a
      // different owner's first claim passed. Bad claims cannot poison
      // later compatible owners of the same file.
      each(m, [&](bool is_private, const DiskPayload& p,
                  const ComponentDescriptor&, Rows) {
        const auto& observed = *table[is_private].Find(p.file);
        rejected[i] |= !observed.regular || observed.observed_bytes != p.bytes;
      });
      if (rejected[i])
        continue;
      checkpoints[available++] = i;
      each(m, [&](bool is_private, const DiskPayload& p,
                  const ComponentDescriptor& d, Rows first) {
        auto& previous = *table[is_private].Find(p.file);
        if (!previous.manifest) {
          previous.manifest = &m;
          previous.descriptor = &d;
          previous.payload = &p;
          previous.first = first;
        } else if (is_private ||
                   previous.manifest->compatibility != m.compatibility ||
                   geometry(previous) != GeometryOf(m, d, p, first)) {
          previous.conflict = true;
        }
      });
    }
    checkpoints.resize(available);
    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (rejected[i])
        continue;
      each(*entries[i].manifest_, [&](bool is_private, const DiskPayload& p,
                                      const ComponentDescriptor&, Rows) {
        rejected[i] |= table[is_private].Find(p.file)->conflict;
      });
    }
    const auto checkpoint = [&](std::size_t i) {
      return entries[i].manifest_->checkpoint.value;
    };
    std::sort(checkpoints.begin(), checkpoints.end(),
              [&](auto a, auto b) { return checkpoint(a) < checkpoint(b); });
    for (std::size_t first = 0; first < checkpoints.size();) {
      auto end = first + 1;
      while (end < checkpoints.size() &&
             checkpoint(checkpoints[end]) == checkpoint(checkpoints[first]))
        ++end;
      if (end - first > 1)
        for (auto i = first; i < end; ++i)
          rejected[checkpoints[i]] = true;
      first = end;
    }
    std::size_t i{};
    std::erase_if(entries, [&](const auto&) {
      const bool remove = rejected[i++];
      if (remove)
        ++stats.rejected_manifests;
      return remove;
    });
    // Rebuild the claim index from the surviving entries only: the working
    // tables above saw every entry, rejected ones included, and a rejected
    // first claim must not become the row later publications agree with. The
    // working tables and their charges go first, so the rows do not stack on
    // their peak.
    const auto distinct = stats.distinct_dependency_files;
    recovered_claims.reset();
    working = {};
    claims.clear();
    claims.reserve(distinct);
    for (const auto& entry : entries)
      IndexClaimRefs(*entry.manifest_, nullptr);
  }
  // Applies ValidateReferences' rules to the publication candidate, the last
  // entry. Indexed entries were already validated against each other, so only
  // pairs involving the candidate can conflict, and the claim index carries
  // the other side of every pair. Its catalog is sized by the candidate
  // rather than by every reference on disk: a full catalog grows with the
  // tier and, charged while the RAM cache fills its share of the ledger,
  // would refuse every later publication (#1030).
  void ValidateCandidate() {
    const auto& candidate = *entries.back().manifest_;
    std::size_t references{};
    for (const auto& c : candidate.components)
      references = Add(references,
                       c.chunks.size() + bool(c.tail) + bool(c.private_state));
    using CandidateClaims = std::map<Key, Geometry>;
    // Map records plus tree links and allocator overhead per reference.
    auto working = ledger->Reserve(
        ResourceCategory::kMetadata,
        Multiply(references, sizeof(CandidateClaims::value_type) + 64));
    CandidateClaims candidate_claims;
    ForEachReference(candidate,
                     [&](bool is_private, const DiskFileId& file,
                         const Geometry& geometry, const DiskPayload&) {
                       auto [it, inserted] = candidate_claims.try_emplace(
                           {is_private, DiskFileKey(file)}, geometry);
                       if (!inserted && (is_private || it->second != geometry))
                         Invalid();
                     });
    // Shared payload files require equal digest and equal geometry; a private
    // file hit is an alias because the candidate is not indexed yet.
    for (const auto& [key, geometry] : candidate_claims) {
      auto owner = claims.find(key);
      if (owner == claims.end())
        continue;
      if (key.first || owner->second.compatibility != candidate.compatibility ||
          owner->second.geometry != geometry)
        Invalid();
    }
    for (std::size_t i = 0; i + 1 < entries.size(); ++i)
      if (entries[i].manifest_->checkpoint == candidate.checkpoint)
        Invalid();
  }
  void Sync(platform::PlatformFile file) {
    auto begin = std::chrono::steady_clock::now();
    std::error_code ec;
    const bool synced = platform::SyncFile(file, ec);
    ++publication_stats.fsync_calls;
    publication_stats.fsync_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin)
            .count();
    if (!synced)
      IoError("sync cache file/directory", ec);
  }
  // Waits for a concurrent sync and records its wall time from the start.
  void Wait(ConcurrentSync& sync) {
    const auto failure = sync.Wait();
    publication_stats.fsync_calls += sync.Files();
    publication_stats.fsync_ns += sync.ElapsedNs();
    if (failure)
      IoError("sync cache file/directory", failure);
  }
  void Sync(const platform::Directory& directory) {
    auto begin = std::chrono::steady_clock::now();
    std::error_code ec;
    const bool synced = platform::SyncDirectory(directory, ec);
    ++publication_stats.fsync_calls;
    publication_stats.fsync_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin)
            .count();
    if (!synced)
      IoError("sync cache file/directory", ec);
  }
  // `known` carries the observation from a directory listing in progress.
  // No path rewrites a file in place - even a uses/ record is replaced by
  // unlinking and renaming a new one under the store lock - so a listing's
  // metadata stays true until the unlink; passing it drops the second stat
  // per removal.
  bool Remove(const platform::Directory& directory, const std::string& name,
              const platform::FileInfo* known = nullptr) {
    platform::FileInfo st{};
    std::error_code ec;
    if (known)
      st = *known;
    else if (!platform::StatAt(directory, name, false, &st, ec)) {
      if (ec == std::errc::no_such_file_or_directory)
        return false;
      IoError("stat cache removal", ec);
    }
    if (!Regular(st))
      return false;
    if (&directory == &chunks || &directory == &private_files)
      if (auto id = ParseName(name))
        ForgetVerified({&directory == &private_files, DiskFileKey(*id)});
    if (!platform::Unlink(directory, name, ec)) {
      if (known && ec == std::errc::no_such_file_or_directory)
        return false;
      IoError("remove cache file", ec);
    }
    {
      std::lock_guard guard(stats_mutex);
      stats.managed_bytes -= st.size;
    }
    if (removal_observer &&
        (&directory == &chunks || &directory == &private_files))
      if (auto id = ParseName(name))
        try {
          removal_observer(&directory == &private_files, *id);
        } catch (...) {
          // Observation is advisory; the removal already happened.
        }
    return true;
  }
  // The ids one directory keeps, built once per sweep: asking the question per
  // file, as Referenced() did, costs O(files x references) and a full cache
  // held the store lock for hours.
  void IndexLiveIds(IdSet& live_manifests, IdSet& live_chunks,
                    IdSet& live_private) const {
    // The manifest set knows its own size. The payload sets are not sized:
    // how many distinct ids they hold depends on how much the checkpoints
    // share, and reserving for every reference would size the table for the
    // duplicates the set exists to drop. Growing by doubling rehashes only
    // the distinct ids, so the sweeps pay for what they keep.
    live_manifests.Reserve(entries.size());
    for (const auto& entry : entries) {
      live_manifests.Insert(entry.file_);
      for (const auto& c : entry.manifest_->components) {
        for (const auto& p : c.chunks)
          live_chunks.Insert(p.file);
        if (c.tail)
          live_private.Insert(c.tail->file);
        if (c.private_state)
          live_private.Insert(c.private_state->file);
      }
    }
  }
  void RequireRecovered() const {
    if (recovery != Recovery::kNone)
      throw std::runtime_error(
          "cache durability outcome uncertain; run orphan recovery before "
          "publication or retirement");
  }
  void Reclaim() {
    // Any incomplete cleanup must establish deletion durability before its
    // released byte capacity can fund another publication.
    if (recovery == Recovery::kNone)
      recovery = Recovery::kExplicit;
    if (const auto listed = std::exchange(listed_orphans, std::nullopt)) {
      // The constructor listed the cache and nothing has changed it since:
      // remove what it found. The managed bytes it counted stay exact.
      const auto order = SweepOrder();
      for (std::uint8_t d = 0; d < order.size(); ++d) {
        for (const auto& orphan : *listed) {
          if (orphan.directory != d)
            continue;
          platform::FileInfo known{};
          known.size = orphan.bytes;
          known.regular = true;
          known.links = 1;
          Remove(*order[d], DiskFileName(orphan.file), &known);
        }
        Sync(*order[d]);
      }
      recovery = Recovery::kNone;
      return;
    }
    // One pass over the manifests, then every directory sweep below is a
    // lookup. The per-file query was O(entries x references): a 700k-file
    // cache over 1.8k manifests spent ~5e11 comparisons and was still running
    // after 15 minutes, holding the store lock the publisher waits for.
    IdSet live_manifests, live_chunks, live_private;
    IndexLiveIds(live_manifests, live_chunks, live_private);
    // A failed unlink syscall can leave its outcome uncertain. The sweep's own
    // listing, taken under the store lock, gives the bytes that remain:
    // everything it visits and does not remove.
    std::uint64_t managed{};
    // uses/ is keyed by the manifest file id; no manifest references a
    // temporary, so each is an orphan and needs no lookup.
    const IdSet* const live[] = {&live_manifests, &live_chunks, &live_private,
                                 &live_manifests, nullptr};
    const auto order = SweepOrder();
    for (std::size_t d = 0; d < order.size(); ++d) {
      const auto& directory = *order[d];
      Scan(directory, [&](const auto& name, const auto& entry) {
        const auto id = ParseName(name);
        if (!id)
          return;
        if ((live[d] && live[d]->Contains(*id)) || !Regular(entry))
          managed = Add(managed, entry.size);
        else
          Remove(directory, name, &entry);
      });
      Sync(directory);
    }
    {
      std::lock_guard guard(stats_mutex);
      stats.managed_bytes = managed;
    }
    recovery = Recovery::kNone;
  }
  void Rename(const platform::Directory& target, const std::string& name) {
    CostTimer timer(publication_stats.filesystem_ns);
    std::error_code ec;
    if (platform::RenameNoReplace(temporary, name, target, name, ec) !=
        platform::RenameResult::kRenamed)
      IoError("publish cache file", ec);
  }
  void WriteFile(platform::PlatformFile fd,
                 std::span<const std::uint8_t> bytes) {
    while (!bytes.empty()) {
      std::size_t n;
      {
        CostTimer timer(publication_stats.filesystem_ns);
        std::error_code ec;
        n = platform::Write(fd, bytes.data(), bytes.size(), ec);
        if (n == 0) {
          if (ec == std::errc::interrupted)
            continue;
          IoError("write cache file", ec);
        }
      }
      {
        std::unique_lock guard(stats_mutex, std::defer_lock);
        {
          CostTimer timer(publication_stats.metadata_lock_ns);
          guard.lock();
        }
        stats.managed_bytes += n;
      }
      bytes = bytes.subspan(n);
    }
  }
  Fd Create(const std::string& name) {
    CostTimer timer(publication_stats.filesystem_ns);
    std::error_code ec;
    Fd fd(
        platform::OpenAt(temporary, name, platform::FileMode::kCreateNew, ec));
    if (!platform::FileValid(fd.Get()))
      IoError("create temporary cache file", ec);
    return fd;
  }
  bool Exists(const platform::Directory& directory, const std::string& name) {
    CostTimer timer(publication_stats.filesystem_ns);
    platform::FileInfo st{};
    std::error_code ec;
    if (platform::StatAt(directory, name, false, &st, ec))
      return true;
    if (ec == std::errc::no_such_file_or_directory)
      return false;
    IoError("stat publication destination", ec);
  }
  void Quarantine(bool private_file, DiskFileId file) {
    std::lock_guard guard(index_mutex);
    for (auto& entry : entries)
      for (const auto& component : entry.manifest_->components) {
        bool matches{};
        if (private_file) {
          for (const auto& payload : {component.tail, component.private_state})
            matches |= payload && payload->file == file;
        } else {
          for (const auto& payload : component.chunks)
            matches |= payload.file == file;
        }
        if (matches) {
          entry.available_ = false;
          entry.availability_->quarantined.store(true);
        }
      }
  }
  [[noreturn]] void DependencyFailure(bool private_file, DiskFileId file) {
    Quarantine(private_file, file);
    throw DiskDependencyError(private_file, file);
  }
  std::shared_ptr<detail::DiskAvailability> NewAvailability() {
    auto admission = ledger->Reserve(ResourceCategory::kMetadata,
                                     sizeof(detail::DiskAvailability) + 64);
    auto result = std::make_shared<detail::DiskAvailability>();
    result->metadata = admission.Convert();
    return result;
  }
  void Verify(const platform::Directory& directory, const DiskPayload& payload,
              std::span<std::uint8_t> staging = {},
              const DiskStagingAccess* access = nullptr) {
    std::error_code ec;
    platform::PlatformFile descriptor;
    {
      CostTimer timer(publication_stats.filesystem_ns);
      descriptor = platform::OpenAt(directory, DiskFileName(payload.file),
                                    platform::FileMode::kRead, ec);
    }
    Fd fd(descriptor);
    platform::FileInfo st{};
    int status;
    {
      CostTimer timer(publication_stats.filesystem_ns);
      status = platform::Stat(fd.Get(), &st, ec) ? 0 : -1;
    }
    const bool private_file = &directory == &private_files;
    if (!platform::FileValid(fd.Get()) || status < 0 || !Regular(st) ||
        st.size != payload.bytes)
      DependencyFailure(private_file, payload.file);
    // Each publication inherits the chunks of earlier checkpoints. Re-read
    // only those whose identity changed since this store last verified them.
    const auto key = std::make_pair(private_file, DiskFileKey(payload.file));
    const FileIdentity identity{st, payload.checksum};
    if (VerificationCached(key, identity))
      return;
    ResourceReservation charge;
    std::vector<std::uint8_t> allocated;
    if (staging.empty()) {
      charge = ledger->Reserve(ResourceCategory::kMetadata, 65536);
      allocated.resize(65536);
      staging = allocated;
    }
    std::uint64_t remaining = payload.bytes, crc{};
    while (remaining) {
      Finally release{[&] {
        if (access)
          access->release();
      }};
      if (access)
        access->acquire();
      std::size_t n;
      {
        CostTimer timer(publication_stats.filesystem_ns);
        n = platform::Read(fd.Get(), staging.data(),
                           std::min<std::uint64_t>(remaining, staging.size()),
                           ec);
      }
      if (n == 0 && ec == std::errc::interrupted)
        continue;
      if (n == 0)
        DependencyFailure(&directory == &private_files, payload.file);
      {
        CostTimer timer(publication_stats.checksum_ns);
        crc = DiskChecksum(staging.first(n), crc);
      }
      remaining -= n;
    }
    platform::FileInfo after{};
    int final_status;
    {
      CostTimer timer(publication_stats.filesystem_ns);
      final_status = platform::Stat(fd.Get(), &after, ec) ? 0 : -1;
    }
    if (crc != payload.checksum || final_status < 0 || !Regular(after) ||
        !(st == after))
      DependencyFailure(private_file, payload.file);
    RememberVerified(key, identity);
    {
      // Verified; drop the pages this re-read brought in.
      CostTimer timer(publication_stats.filesystem_ns);
      platform::Advise(fd.Get(), platform::AdviseHint::kDontNeed, 0, 0);
    }
  }
  void Publish(DiskFileId file, const DiskManifest& m,
               std::span<const DiskWriteBuffer> buffers,
               std::span<const DiskWriteSource> sources = {},
               std::span<std::uint8_t> staging = {},
               const DiskStagingAccess* access = nullptr) {
    RequireRecovered();
    listed_orphans.reset();
    // Admission covers vector growth, encoding, validation and dependency map
    // before allocating them. Host buffers remain caller-owned.
    std::uint64_t estimate =
        Add(128, Add(m.input.size(), Multiply(m.tokens.size(), 4)));
    GufoCacheManifestPlan counts{.input_bytes = m.input.size(),
                                 .tokens = m.tokens.size(),
                                 .components = m.components.size(),
                                 .chunks = 0,
                                 .references = 0};
    for (const auto& c : m.components) {
      estimate = Add(estimate, Add(128, Multiply(c.chunks.size(), 32)));
      counts.chunks = Add(counts.chunks, c.chunks.size());
      counts.references =
          Add(counts.references,
              c.chunks.size() + bool(c.tail) + bool(c.private_state));
    }
    auto working = ledger->Reserve(
        ResourceCategory::kMetadata,
        Add(Multiply(estimate, 2), Multiply(counts.references, 256)));

    // Streamed checksums are final only after writing the payloads. Validate
    // and reserve the encoder's output before admitting any disk writes.
    const bool streamed = !staging.empty();
    std::vector<std::uint8_t> bytes;
    std::size_t manifest_bytes{};
    if (streamed) {
      const CodecView view(m, m.tokens);
      Check(gufo_cache_manifest_validate(&view.manifest, &manifest_bytes));
      bytes.reserve(manifest_bytes);
    } else {
      Encode(m, m.tokens, bytes);
      manifest_bytes = bytes.size();
    }
    auto [retained, tokens] = ReserveRetained(RetainedMetadata(counts));
    DurableEntry candidate;
    candidate.manifest_ = std::make_shared<DiskManifest>(m);
    SeparateTokens(candidate, tokens);
    candidate.file_ = file;
    candidate.durable_ = false;
    candidate.availability_ = NewAvailability();
    auto pin_reservation =
        ledger->Reserve(ResourceCategory::kMetadata, sizeof(ResourceCharge));
    candidate.pin_ =
        std::make_shared<const ResourceCharge>(pin_reservation.Convert());
    candidate.metadata_ = retained.Convert();
    auto name = DiskFileName(file);
    if (Exists(manifests, name) || Exists(temporary, name))
      Invalid();
    struct Dependency {
      DiskPayload payload;
      const DiskWriteBuffer* buffer{};
      const DiskWriteSource* source{};
      std::optional<DiskPayload> attested{};
      bool inherited_checksum{};
    };
    std::map<std::pair<bool, DiskFileIdKey>, Dependency> dependencies;
    for (const auto& c : m.components) {
      for (const auto& p : c.chunks)
        dependencies.try_emplace({false, DiskFileKey(p.file)}, Dependency{p});
      for (auto p : {c.tail, c.private_state})
        if (p)
          dependencies.try_emplace({true, DiskFileKey(p->file)},
                                   Dependency{*p});
    }
    // Reject surplus/duplicate buffers; a reused chunk may have a supplied
    // buffer, but its existing immutable file is still independently verified.
    for (const auto& b : buffers) {
      auto it = dependencies.find({b.private_file, DiskFileKey(b.file)});
      if (it == dependencies.end() || it->second.buffer ||
          b.bytes.size() != it->second.payload.bytes ||
          DiskChecksum(b.bytes) != it->second.payload.checksum)
        Invalid();
      it->second.buffer = &b;
    }
    for (const auto& source : sources) {
      auto it =
          dependencies.find({source.private_file, DiskFileKey(source.file)});
      if (it == dependencies.end() || it->second.source ||
          source.bytes != it->second.payload.bytes || !source.read ||
          !source.alignment || staging.size() < source.alignment ||
          source.bytes % source.alignment)
        Invalid();
      it->second.source = &source;
    }
    // Look this publication's claims up in the index: the row of a claimed
    // file holds the payload every owner shares, so reuse and new bytes are
    // known per candidate reference without walking the tier. The I/O lock
    // keeps ownership stable until publication ends; the index lock here
    // guards the table.
    if (!dependencies.empty()) {
      std::lock_guard guard(index_mutex);
      for (auto& [key, dependency] : dependencies) {
        auto claimed = claims.find(key);
        if (claimed == claims.end())
          continue;
        // Key equality carries the file id: owners agree on it as on every
        // value of the row.
        dependency.attested =
            DiskPayload{dependency.payload.file, claimed->second.geometry.bytes,
                        claimed->second.geometry.checksum};
      }
    }
    const auto apply_checksums = [&](DiskManifest& manifest,
                                     bool inherited_only) {
      const auto apply = [&](bool is_private, DiskPayload& payload) {
        const auto& dependency =
            dependencies.at({is_private, DiskFileKey(payload.file)});
        if (!inherited_only || dependency.inherited_checksum)
          payload.checksum = dependency.payload.checksum;
      };
      for (auto& component : manifest.components) {
        for (auto& payload : component.chunks)
          apply(false, payload);
        for (auto* payload : {&component.tail, &component.private_state})
          if (*payload)
            apply(true, **payload);
      }
    };
    // Most writes fit even if every payload were new. Use that upper bound
    // to skip calculating the exact new bytes when capacity is sufficient.
    auto remaining = stats.managed_bytes > budget_bytes
                         ? 0
                         : budget_bytes - stats.managed_bytes;
    bool check_capacity = manifest_bytes > remaining;
    if (!check_capacity) {
      remaining -= manifest_bytes;
      for (const auto& [key, dependency] : dependencies) {
        if (dependency.payload.bytes > remaining) {
          check_capacity = true;
          break;
        }
        remaining -= dependency.payload.bytes;
      }
    }
    if (check_capacity) {
      std::uint64_t required = manifest_bytes;
      for (const auto& [key, dependency] : dependencies)
        if (!dependency.attested)
          required = Add(required, dependency.payload.bytes);
      // Eviction can retry this publication many times. Refuse it before
      // reading and checksumming the shared prefix on every failed attempt.
      if (stats.managed_bytes > budget_bytes ||
          required > budget_bytes - stats.managed_bytes)
        throw DiskCapacityExhausted();
    }
    std::uint64_t additional = manifest_bytes;
    for (auto& [key, dependency] : dependencies) {
      auto& p = dependency.payload;
      const platform::Directory& dir = key.first ? private_files : chunks;
      if (dependency.attested) {
        // Streamed captures do not hash their immutable sources up front.
        // A queued continuation may reuse a chunk published by an earlier
        // job. Resolve its unspecified checksum from the store's attestation,
        // then verify the file against that attestation before reusing it.
        if (!p.checksum && streamed) {
          p.checksum = dependency.attested->checksum;
          dependency.inherited_checksum = true;
        }
        // Reject a claim the index disagrees with before I/O can quarantine
        // a valid owner.
        if (p != *dependency.attested)
          Invalid();
        Verify(dir, p, staging, access);
        continue;
      }
      if (Exists(dir, DiskFileName(p.file)) ||
          Exists(temporary, DiskFileName(p.file)))
        Invalid();
      if (p.file == file)
        Invalid();  // temporary namespace is shared
      if (!dependency.buffer && !dependency.source)
        Invalid();
      additional = Add(additional, p.bytes);
    }
    // A directory opened above its budget admits nothing until retirement or
    // reclamation brings it back within the budget.
    if (stats.managed_bytes > budget_bytes ||
        additional > budget_bytes - stats.managed_bytes)
      throw DiskCapacityExhausted();
    if (streamed)
      apply_checksums(*candidate.manifest_, true);
    std::unique_lock index_guard(index_mutex, std::defer_lock);
    {
      CostTimer timer(publication_stats.metadata_lock_ns);
      index_guard.lock();
    }
    for (const auto& entry : entries) {
      if (entry.available_)
        continue;
      for (const auto& component : entry.manifest_->components) {
        for (const auto& chunk : component.chunks)
          if (dependencies.contains({false, DiskFileKey(chunk.file)}))
            throw DiskDependencyError(false, chunk.file);
        for (const auto& payload : {component.tail, component.private_state})
          if (payload &&
              dependencies.contains({true, DiskFileKey(payload->file)}))
            throw DiskDependencyError(true, payload->file);
      }
    }
    if (entries.size() == entries.capacity()) {
      auto reserve =
          ledger->Reserve(ResourceCategory::kMetadata,
                          Multiply(entries.size() + 1, kEntrySlotBytes));
      std::vector<DurableEntry> replacement;
      replacement.reserve(entries.size() + 1);
      auto charge = reserve.Convert();
      for (auto& e : entries)
        replacement.push_back(std::move(e));
      entries.swap(replacement);
      // Release the old allocation while its capacity charge is still live.
      std::vector<DurableEntry>().swap(replacement);
      entry_capacity = std::move(charge);
    }
    if (next_epoch == UINT64_MAX)
      throw std::overflow_error("disk publication epochs exhausted");
    candidate.epoch_ = next_epoch++;
    entries.push_back(std::move(candidate));
    bool manifest_attempted{};
    std::vector<Key> claims_registered;
    try {
      ValidateCandidate();
      index_guard.unlock();
      // Candidate is invisible to pinned snapshots until committed. Reuse from
      // filesystem existence after validating claims, never from this
      // candidate.
      // Each payload is renamed into place only after its own sync. A batch
      // syncs on helper threads while the next one is written.
      struct Written {
        Fd fd;
        const platform::Directory* directory;
        std::string name;
      };
      std::vector<Written> written, syncing;
      std::vector<platform::PlatformFile> syncing_files;
      written.reserve(kPayloadSyncBatch);
      syncing.reserve(kPayloadSyncBatch);
      syncing_files.reserve(kPayloadSyncBatch);
      // Declared after its files: destruction joins its threads first.
      std::optional<ConcurrentSync> sync;
      std::error_code syncfs_error;
      std::uint64_t syncfs_ns{};
      // Declared after syncfs_error and syncfs_ns so it joins before they
      // unwind on an exception.
      std::optional<std::jthread> syncfs_worker;
      // A failed syncfs may have reported, and so consumed, the writeback
      // error of a payload written beside it: fsync each payload from then
      // on, which reports each file's own errors.
      bool syncfs_failed = false;
      const auto finish_written = [&](std::vector<Written>& batch) {
        for (auto& w : batch) {
          {
            // The payload is durable; drop its clean pages so multi-GB
            // snapshots don't accumulate in the page cache.
            CostTimer timer(publication_stats.filesystem_ns);
            platform::Advise(w.fd.Get(), platform::AdviseHint::kDontNeed, 0, 0);
          }
          DISK_STEP(kPayloadSynced);
          Rename(*w.directory, w.name);
          DISK_STEP(kPayloadRenamed);
        }
        batch.clear();
      };
      const auto finish_sync = [&] {
        if (syncfs_worker) {
          // Not joinable when the sync ran inline.
          if (syncfs_worker->joinable())
            syncfs_worker->join();
          syncfs_worker.reset();
          publication_stats.fsync_ns += syncfs_ns;
          syncfs_ns = 0;
          if (!syncfs_error) {
            ++publication_stats.fsync_calls;
            finish_written(syncing);
            return;
          }
          // syncfs also reports other files' writeback errors on this
          // filesystem, and sandboxes or filesystems may refuse it. Settle
          // this batch with per-file fsync, which reports only its own
          // errors. An I/O error may not recur; anything else means syncfs
          // does not work here.
          if (syncfs_error != std::errc::io_error &&
              syncfs_error != std::errc::no_space_on_device)
            use_syncfs = false;
          syncfs_failed = true;
          syncfs_error.clear();
          syncing_files.clear();
          for (const auto& w : syncing)
            syncing_files.push_back(w.fd.Get());
          if (!syncing_files.empty())
            sync.emplace(syncing_files, kPayloadSyncThreads);
        }
        if (!sync)
          return;
        Wait(*sync);
        sync.reset();
        finish_written(syncing);
      };
      const auto start_sync = [&] {
        finish_sync();
        if (written.empty())
          return;
        syncing.swap(written);
        if (use_syncfs && !syncfs_failed) {
          syncfs_error.clear();
          syncfs_ns = 0;
          const auto sync_filesystem = [&] {
            CostTimer timer(syncfs_ns);
            std::error_code ec;
            if (!platform::SyncFilesystem(temporary, ec))
              syncfs_error = ec;
          };
          try {
            syncfs_worker.emplace(sync_filesystem);
          } catch (const std::exception&) {
            // No thread to spare: sync here, without the overlap.
            sync_filesystem();
            syncfs_worker.emplace();
          }
          return;
        }
        syncing_files.clear();
        for (const auto& w : syncing)
          syncing_files.push_back(w.fd.Get());
        if (!syncing.empty())
          sync.emplace(syncing_files, kPayloadSyncThreads);
      };
      // One reusable helper thread for double-buffered checksum + WriteFile
      // across the entire publication, avoiding per-payload thread churn.
      std::mutex handoff_mutex;
      std::condition_variable handoff_cv;
      platform::PlatformFile handoff_fd{};
      std::span<std::uint8_t> handoff_piece;
      std::uint64_t* handoff_crc{};
      bool handoff_has_work = false;
      bool handoff_stop = false;
      std::exception_ptr handoff_error;
      std::jthread double_buf_writer;
      const auto ensure_writer = [&]() -> bool {
        if (double_buf_writer.joinable())
          return true;
        try {
          double_buf_writer = std::jthread([&] {
            std::unique_lock lk(handoff_mutex);
            for (;;) {
              handoff_cv.wait(lk,
                              [&] { return handoff_has_work || handoff_stop; });
              if (handoff_stop && !handoff_has_work)
                return;
              const auto fd_val = handoff_fd;
              const auto piece = handoff_piece;
              auto* crc_ptr = handoff_crc;
              lk.unlock();
              std::exception_ptr err;
              try {
                {
                  CostTimer timer(publication_stats.checksum_ns);
                  *crc_ptr = DiskChecksum(piece, *crc_ptr);
                }
                WriteFile(fd_val, piece);
              } catch (...) {
                err = std::current_exception();
              }
              lk.lock();
              if (err && !handoff_error)
                handoff_error = err;
              handoff_has_work = false;
              handoff_cv.notify_one();
            }
          });
        } catch (const std::system_error&) {
          return false;
        } catch (const std::bad_alloc&) {
          return false;
        }
        return true;
      };
      const auto wait_writer = [&] {
        std::unique_lock lk(handoff_mutex);
        handoff_cv.wait(lk, [&] { return !handoff_has_work; });
        if (handoff_error) {
          auto err = handoff_error;
          handoff_error = nullptr;
          std::rethrow_exception(err);
        }
      };
      Finally stop_helper{[&] {
        if (!double_buf_writer.joinable())
          return;
        {
          std::lock_guard lk(handoff_mutex);
          handoff_stop = true;
        }
        handoff_cv.notify_one();
        double_buf_writer.join();
      }};
      for (auto& [key, dependency] : dependencies) {
        auto& p = dependency.payload;
        const platform::Directory& dir = key.first ? private_files : chunks;
        auto payload_name = DiskFileName(p.file);
        if (Exists(dir, payload_name))
          continue;
        auto fd = Create(payload_name);
        if (dependency.buffer) {
          WriteFile(fd.Get(), dependency.buffer->bytes);
        } else {
          auto* source = dependency.source;
          std::uint64_t offset{}, crc{};
          const auto half =
              (staging.size() / 2) / source->alignment * source->alignment;
          // Without a helper thread to spare, write one piece at a time.
          if (half >= (std::size_t{64} << 10) && p.bytes > half &&
              ensure_writer()) {
            std::array<std::span<std::uint8_t>, 2> lanes{
                staging.subspan(0, half), staging.subspan(half, half)};
            std::size_t current = 0;
            while (offset < p.bytes) {
              Finally release{[&] {
                {
                  std::unique_lock lk(handoff_mutex);
                  handoff_cv.wait(lk, [&] { return !handoff_has_work; });
                }
                if (access)
                  access->release();
              }};
              if (access)
                access->acquire();
              while (offset < p.bytes) {
                auto piece = lanes[current].first(
                    std::min<std::uint64_t>(half, p.bytes - offset));
                source->read(offset, piece);
                offset += piece.size();
                wait_writer();
                {
                  std::lock_guard lk(handoff_mutex);
                  handoff_fd = fd.Get();
                  handoff_piece = piece;
                  handoff_crc = &crc;
                  handoff_has_work = true;
                }
                handoff_cv.notify_one();
                current ^= 1;
                if (current == 0)
                  break;
              }
              wait_writer();
            }
          } else {
            const auto piece_bytes =
                staging.size() / source->alignment * source->alignment;
            while (offset < p.bytes) {
              Finally release{[&] {
                if (access)
                  access->release();
              }};
              if (access)
                access->acquire();
              auto piece = staging.first(
                  std::min<std::uint64_t>(piece_bytes, p.bytes - offset));
              source->read(offset, piece);
              {
                CostTimer timer(publication_stats.checksum_ns);
                crc = DiskChecksum(piece, crc);
              }
              WriteFile(fd.Get(), piece);
              offset += piece.size();
            }
          }
          if (p.checksum && p.checksum != crc)
            Invalid();
          p.checksum = crc;
        }
        DISK_STEP(kPayloadWritten);
        written.push_back({std::move(fd), &dir, std::move(payload_name)});
        if (written.size() == kPayloadSyncBatch)
          start_sync();
      }
      start_sync();
      finish_sync();
      Sync(temporary);
      DISK_STEP(kTemporaryDirectorySynced);
      Sync(chunks);
      DISK_STEP(kChunkDirectorySynced);
      Sync(private_files);
      DISK_STEP(kDependenciesSynced);
      index_guard.lock();
      if (!entries.back().available_)
        throw std::runtime_error("checkpoint dependency quarantined");
      if (streamed)
        apply_checksums(*entries.back().manifest_, false);
      // The payload bytes are durable and their checksums final; the claim
      // index joins them before the manifest names them. A failure from here
      // on rolls the registration back, and a store that had already started
      // writing its manifest recovers from disk either way.
      IndexClaimRefs(*entries.back().manifest_, &claims_registered);
      index_guard.unlock();
      if (streamed) {
        // The payload bytes are durable and their checksums final: encode
        // the one manifest. ReleaseTokens skips the candidate until it is
        // durable.
        Encode(*entries.back().manifest_, Held(entries.back()), bytes);
      }
      auto fd = Create(name);
      WriteFile(fd.Get(), bytes);
      DISK_STEP(kManifestWritten);
      Sync(fd.Get());
      DISK_STEP(kManifestSynced);
      manifest_attempted = true;
      Rename(manifests, name);
      DISK_STEP(kManifestRenamed);
      Sync(manifests);
      DISK_STEP(kManifestDirectorySynced);
      Sync(temporary);
      DISK_STEP(kFinalTemporaryDirectorySynced);
      index_guard.lock();
      if (!entries.back().available_)
        throw std::runtime_error("checkpoint dependency quarantined");
      entries.back().payload_verified_ = true;
      entries.back().durable_ = true;
      DISK_STEP(kIndexed);
    } catch (...) {
      if (!index_guard.owns_lock())
        index_guard.lock();
      if (manifest_attempted)
        recovery = Recovery::kBeforeStream;
      entries.pop_back();
      RollbackClaims(claims_registered);
      // Conservatively retain every byte as an orphan once the manifest may
      // be durable. Recovery removes manifests durably before payloads.
      // Before that, no manifest refers to the payloads this publication
      // created, nor to its temporary manifest (existing files were refused
      // above, and publications are serialized): remove them, so a later
      // write of the same shared chunk, which the persistence queue hands to
      // a dependent, does not find it taken. Outside the index lock, as
      // retirement removes files. Best effort: what stays is reclaimed as an
      // orphan at startup.
      index_guard.unlock();
      if (!manifest_attempted) {
        const auto remove = [&](const platform::Directory& dir, DiskFileId id) {
          try {
            (void)Remove(dir, DiskFileName(id));
          } catch (...) {
          }
        };
        remove(temporary, file);
        for (const auto& [key, dependency] : dependencies) {
          if (dependency.attested || (!dependency.buffer && !dependency.source))
            continue;
          remove(temporary, dependency.payload.file);
          remove(key.first ? private_files : chunks, dependency.payload.file);
        }
      }
      throw;
    }
  }
  static platform::Directory OpenRoot(const std::filesystem::path& path) {
    // Do not collapse '..': an earlier component may be a symlink and the
    // kernel's configured-directory resolution must remain authoritative.
    auto root_path = path;
    while (root_path.has_relative_path() &&
           (root_path.filename().empty() || root_path.filename() == "."))
      root_path = root_path.parent_path();
    if (root_path.empty())
      root_path = ".";
    std::filesystem::create_directories(root_path);
    platform::Directory directory;
    std::error_code ec;
    if (!directory.Open(root_path, ec))
      IoError("open cache directory " + path.string(), ec);
    return directory;
  }
  static Fd OpenLock(const platform::Directory& root,
                     const std::filesystem::path& path) {
    std::error_code ec;
    Fd lock(
        platform::OpenAt(root, "LOCK", platform::FileMode::kOpenOrCreate, ec));
    platform::FileInfo st{};
    if (!platform::FileValid(lock.Get()) ||
        !platform::Stat(lock.Get(), &st, ec) || !Regular(st))
      throw std::runtime_error("invalid cache ownership lock in " +
                               path.string());
    if (!platform::TryLockExclusive(lock.Get(), ec))
      throw std::runtime_error(
          "cache directory ownership unavailable (another process may own "
          "it): " +
          path.string());
    return lock;
  }
  DurableEntry ReadManifest(const std::string& name,
                            const platform::FileInfo& found) {
    if (!Regular(found) || found.size < 20 || found.size > kMaxManifestBytes)
      Invalid();
    std::error_code ec;
    const Fd file(
        platform::OpenAt(manifests, name, platform::FileMode::kRead, ec));
    platform::FileInfo st{};
    if (!platform::FileValid(file.Get()) ||
        !platform::Stat(file.Get(), &st, ec) || !Regular(st) ||
        st.size != found.size)
      Invalid();
    auto read_reservation =
        ledger->Reserve(ResourceCategory::kMetadata, st.size);
    std::vector<std::uint8_t> bytes(st.size);
    std::size_t offset{};
    while (offset < bytes.size()) {
      std::error_code read_ec;
      const auto n = platform::Read(file.Get(), bytes.data() + offset,
                                    bytes.size() - offset, read_ec);
      if (n == 0 && read_ec == std::errc::interrupted)
        continue;
      if (n == 0)
        Invalid();
      offset += n;
      stats.manifest_bytes_read += n;
    }
    const auto plan = PlanMetadata(bytes);
    auto [retained, tokens] = ReserveRetained(plan);
    auto validation =
        plan.references
            ? ledger->Reserve(ResourceCategory::kMetadata,
                              Multiply(plan.references,
                                       sizeof(DiskFileId) + 4 * sizeof(void*)))
            : ResourceReservation{};
    DurableEntry entry;
    entry.manifest_ = std::make_shared<DiskManifest>(DecodeManifest(bytes));
    entry.availability_ = NewAvailability();
    // Decoding explicitly reserves exact capacities with the pinned library.
    std::size_t actual =
        entry.manifest_->input.capacity() +
        entry.manifest_->tokens.capacity() * sizeof(Token) +
        entry.manifest_->components.capacity() * sizeof(DiskComponent);
    for (const auto& c : entry.manifest_->components)
      actual = Add(actual, c.chunks.capacity() * sizeof(DiskPayload));
    if (actual != plan.retained)
      throw std::logic_error("unexpected disk manifest capacity");
    auto pin_reservation =
        ledger->Reserve(ResourceCategory::kMetadata, sizeof(ResourceCharge));
    entry.pin_ =
        std::make_shared<const ResourceCharge>(pin_reservation.Convert());
    if (retained)
      entry.metadata_ = retained.Convert();
    SeparateTokens(entry, tokens);
    return entry;
  }
};
DurableEntry& DurableEntry::operator=(DurableEntry&& other) noexcept {
  if (this != &other) {
    // Free the replaced vectors while their previous accounting is live.
    auto previous = std::move(metadata_);
    auto previous_tokens = std::move(tokens_metadata_);
    manifest_ = std::move(other.manifest_);
    tokens_ = std::move(other.tokens_);
    tokens_metadata_ = std::move(other.tokens_metadata_);
    token_count_ = other.token_count_;
    file_ = other.file_;
    durable_ = other.durable_;
    payload_verified_ = other.payload_verified_;
    available_ = other.available_;
    availability_ = std::move(other.availability_);
    epoch_ = other.epoch_;
    metadata_ = std::move(other.metadata_);
    pin_ = std::move(other.pin_);
  }
  return *this;
}
// Spans into an entry's tokens rely on moves keeping the buffer, including
// when the entries vector grows.
static_assert(std::is_nothrow_move_constructible_v<DurableEntry>);
namespace {
DiskTokenStorage CheckRecoveredTokens(DiskTokenStorage storage,
                                      const DiskRecoveredTokens& recovered) {
  if (recovered && storage != DiskTokenStorage::kSeparate)
    throw std::invalid_argument(
        "recovered disk tokens require separate token storage");
  return storage;
}
}  // namespace
DiskStore::DiskStore(ResourceLedger& ledger,
                     const std::filesystem::path& directory,
                     std::uint64_t budget, DiskTokenStorage storage,
                     const DiskRecoveredTokens& recovered)
    : impl_(std::make_unique<Impl>(
          ledger, directory, budget,
          ledger.Reserve(ResourceCategory::kMetadata, sizeof(Impl)),
          CheckRecoveredTokens(storage, recovered), recovered)) {}
DiskStore::~DiskStore() = default;
std::span<const DurableEntry> DiskStore::Entries() const {
  return impl_->entries;
}
std::size_t DiskStore::OwnedManifestBytes() const {
  const std::lock_guard guard(impl_->index_mutex);
  std::size_t owned{};
  for (const auto& entry : impl_->entries) {
    const auto& manifest = *entry.manifest_;
    auto bytes = Add(manifest.input.size(),
                     Multiply(manifest.tokens.size(), sizeof(Token)));
    bytes =
        Add(bytes, Multiply(manifest.components.size(), sizeof(DiskComponent)));
    for (const auto& component : manifest.components)
      bytes =
          Add(bytes, Multiply(component.chunks.size(), sizeof(DiskPayload)));
    // Decode initialized these elements before converting their admission.
    // A converted estimate elsewhere in the ledger proves no such backing.
    if (!entry.metadata_ || bytes > entry.metadata_.Info().bytes)
      throw std::logic_error("manifest storage exceeds retained charge");
    if (!entry.tokens_.empty()) {
      const auto held = Multiply(entry.tokens_.size(), sizeof(Token));
      if (!entry.tokens_metadata_ || held > entry.tokens_metadata_.Info().bytes)
        throw std::logic_error("held tokens exceed their retained charge");
      bytes = Add(bytes, held);
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - owned)
      throw std::overflow_error("owned manifest storage overflows");
    owned += bytes;
  }
  return owned;
}
DiskStartupStats DiskStore::Stats() const {
  std::lock_guard guard(impl_->stats_mutex);
  return impl_->stats;
}
DiskPublicationStats DiskStore::PublicationStats() const {
  std::lock_guard guard(impl_->mutex);
  return impl_->publication_stats;
}
void DiskStore::Publish(DiskFileId file, const DiskManifest& manifest,
                        std::span<const DiskWriteBuffer> buffers) {
  std::lock_guard guard(impl_->mutex);
  impl_->Publish(file, manifest, buffers);
}
DiskPublicationStats DiskStore::PublishStream(
    DiskFileId file, const DiskManifest& manifest,
    std::span<const DiskWriteSource> sources, std::span<std::uint8_t> staging,
    DiskPublicationStats* observation, const DiskStagingAccess* access,
    std::stop_token stop) {
  if (staging.empty())
    throw std::invalid_argument("empty streamed publication staging");
  if (access && (!access->acquire || !access->release))
    throw std::invalid_argument("incomplete disk staging lease");
  auto begin = std::chrono::steady_clock::now();
  std::unique_lock guard(impl_->mutex, std::defer_lock);
  Finally wait_observation{[&] {
    if (!guard.owns_lock() && observation)
      observation->io_lock_ns +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - begin)
              .count();
  }};
  do {
    if (stop.stop_requested())
      throw std::runtime_error("cache publication cancelled");
  } while (!guard.try_lock_for(std::chrono::milliseconds(2)));
  const auto before = impl_->publication_stats;
  Finally observe{[&] {
    if (observation)
      *observation = Difference(impl_->publication_stats, before);
  }};
  impl_->publication_stats.io_lock_ns +=
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - begin)
          .count();
  if (stop.stop_requested())
    throw std::runtime_error("cache publication cancelled");
  if (impl_->recovery == Impl::Recovery::kBeforeStream) {
    // The failed job may have consumed its sources. Sweep under the store
    // lock before reading any of this new job's sources. A failed sweep
    // leaves the barrier in place for the next job.
    impl_->Reclaim();
    if (stop.stop_requested())
      throw std::runtime_error("cache publication cancelled");
  }
  impl_->Publish(file, manifest, {}, sources, staging, access);
  return Difference(impl_->publication_stats, before);
}
std::optional<DiskSnapshot> DiskStore::Open(CheckpointId id) const {
  std::lock_guard guard(impl_->index_mutex);
  for (const auto& entry : impl_->entries) {
    if (!entry.durable_ || !entry.available_ ||
        entry.manifest_->checkpoint != id)
      continue;
    DiskSnapshot snapshot;
    snapshot.manifest_ = entry.manifest_;
    snapshot.metadata_ = entry.metadata_;
    snapshot.pin_.token_ = entry.pin_;
    snapshot.pin_.epoch_ = entry.epoch_;
    snapshot.store_ = impl_.get();
    snapshot.token_count_ = entry.token_count_;
    return snapshot;
  }
  return {};
}
void DiskStore::PrefetchPayload(const DiskSnapshot& snapshot, bool private_file,
                                const DiskPayload& payload,
                                std::uint64_t bytes) const {
  if (snapshot.store_ != impl_.get() || !snapshot.pin_ ||
      !Contains(*snapshot.manifest_, private_file, payload))
    throw std::invalid_argument("invalid disk prefetch dependency");
  bytes = std::min(bytes, payload.bytes);
  if (!bytes)
    return;
  const auto& directory = private_file ? impl_->private_files : impl_->chunks;
  std::error_code ec;
  Fd file(platform::OpenAt(directory, DiskFileName(payload.file),
                           platform::FileMode::kRead, ec));
  platform::FileInfo status{};
  if (platform::FileValid(file.Get()) &&
      platform::Stat(file.Get(), &status, ec) && Regular(status))
    platform::Advise(file.Get(), platform::AdviseHint::kWillNeed, 0, bytes);
}
std::uint64_t DiskStore::WarmPayload(const DiskSnapshot& snapshot,
                                     bool private_file,
                                     const DiskPayload& payload,
                                     std::span<std::uint8_t> buffer,
                                     std::stop_token stop) const {
  if (snapshot.store_ != impl_.get() || !snapshot.pin_ || buffer.empty() ||
      !Contains(*snapshot.manifest_, private_file, payload))
    throw std::invalid_argument("invalid disk warm-up dependency");
  const auto& directory = private_file ? impl_->private_files : impl_->chunks;
  std::error_code ec;
  Fd file(platform::OpenAt(directory, DiskFileName(payload.file),
                           platform::FileMode::kRead, ec));
  if (!platform::FileValid(file.Get()))
    return 0;
  std::uint64_t read{};
  while (read < payload.bytes && !stop.stop_requested()) {
    const auto n = platform::Read(
        file.Get(), buffer.data(),
        std::min<std::uint64_t>(buffer.size(), payload.bytes - read), ec);
    if (n == 0 && ec == std::errc::interrupted)
      continue;
    if (n == 0)
      break;
    read += n;
  }
  return read;
}
DiskReadStats DiskStore::ReadPayload(
    const DiskSnapshot& snapshot, bool private_file, const DiskPayload& payload,
    std::span<std::uint8_t> staging,
    const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>&
        consume,
    DiskReadStats* observation) {
  if (staging.empty())
    throw std::invalid_argument("invalid disk read lease or staging");
  return ReadPayload(
      snapshot, private_file, payload,
      [staging](std::uint64_t) { return staging; }, consume, observation);
}
DiskReadStats DiskStore::ReadPayload(
    const DiskSnapshot& snapshot, bool private_file, const DiskPayload& payload,
    const std::function<std::span<std::uint8_t>(std::uint64_t)>& buffer,
    const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>&
        consume,
    DiskReadStats* observation) {
  if (snapshot.store_ != impl_.get() || !snapshot.pin_ || !buffer || !consume)
    throw std::invalid_argument("invalid disk read lease or staging");
  if (!Contains(*snapshot.manifest_, private_file, payload))
    throw std::invalid_argument("payload outside disk snapshot");
  using Clock = std::chrono::steady_clock;
  const auto elapsed = [](auto start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                start)
        .count();
  };
  DiskReadStats stats;
  Finally observe{[&] {
    if (observation)
      *observation = stats;
  }};
  auto begin = Clock::now();
  const auto& directory = private_file ? impl_->private_files : impl_->chunks;
  std::error_code ec;
  Fd file(platform::OpenAt(directory, DiskFileName(payload.file),
                           platform::FileMode::kRead, ec));
  platform::FileInfo before{}, after{};
  if (!platform::FileValid(file.Get()) ||
      !platform::Stat(file.Get(), &before, ec) || !Regular(before) ||
      before.size != payload.bytes)
    impl_->DependencyFailure(private_file, payload.file);
  const Impl::FileIdentity identity{before, payload.checksum};
  stats.filesystem_ns += elapsed(begin);
  const auto key = std::make_pair(private_file, DiskFileKey(payload.file));
  stats.verification_cached = impl_->VerificationCached(key, identity);
  std::uint64_t offset{}, checksum{};
  while (offset < payload.bytes) {
    const auto staging = buffer(offset);
    if (staging.empty())
      throw std::invalid_argument("invalid disk read staging");
    auto piece = staging.first(
        std::min<std::uint64_t>(staging.size(), payload.bytes - offset));
    begin = Clock::now();
    std::size_t filled{};
    while (filled < piece.size()) {
      const auto n = platform::Read(file.Get(), piece.data() + filled,
                                    piece.size() - filled, ec);
      if (n == 0 && ec == std::errc::interrupted)
        continue;
      if (n == 0)
        impl_->DependencyFailure(private_file, payload.file);
      filled += n;
    }
    stats.filesystem_ns += elapsed(begin);
    if (!stats.verification_cached) {
      begin = Clock::now();
      checksum = DiskChecksum(piece, checksum);
      stats.checksum_ns += elapsed(begin);
    }
    stats.bytes += piece.size();
    consume(offset, piece);
    offset += piece.size();
  }
  begin = Clock::now();
  if (!platform::Stat(file.Get(), &after, ec) || !Regular(after) ||
      identity.info != after ||
      (!stats.verification_cached && checksum != payload.checksum))
    impl_->DependencyFailure(private_file, payload.file);
  // The consumer holds the bytes now; drop the page-cache copy.
  platform::Advise(file.Get(), platform::AdviseHint::kDontNeed, 0, 0);
  stats.filesystem_ns += elapsed(begin);
  if (!stats.verification_cached)
    impl_->RememberVerified(key, identity);
  return stats;
}
DiskUseHistory DiskStore::UseHistory(CheckpointId id) const {
  std::lock_guard guard(impl_->mutex);
  const auto it = std::find_if(
      impl_->entries.begin(), impl_->entries.end(),
      [&](const auto& e) { return e.manifest_->checkpoint == id; });
  if (it == impl_->entries.end())
    return {};
  const auto name = DiskFileName(it->file_);
  auto history = impl_->ReadUseHistory(id, name);
  if (!history.used_at_seconds) {
    // Records written before the wall-clock field, or lost to a crash: the
    // manifest was written once, at publication.
    std::error_code ec;
    platform::FileInfo manifest{};
    if (platform::StatAt(impl_->manifests, name, false, &manifest, ec) &&
        Regular(manifest))
      history.used_at_seconds =
          std::max<std::int64_t>(manifest.modified_ns / 1'000'000'000, 1);
  }
  return history;
}
DiskUseHistory DiskStore::Impl::ReadUseHistory(CheckpointId id,
                                               const std::string& name) const {
  std::error_code ec;
  const Fd file(platform::OpenAt(uses, name, platform::FileMode::kRead, ec));
  platform::FileInfo info{};
  std::array<std::uint8_t, kUseRecordBytes> bytes{};
  if (!platform::FileValid(file.Get()) ||
      !platform::Stat(file.Get(), &info, ec) || !Regular(info) ||
      (info.size != 16 && info.size != 40 && info.size != bytes.size()))
    return {};
  std::size_t offset = 0;
  while (offset < info.size) {
    const auto read = platform::Read(file.Get(), bytes.data() + offset,
                                     info.size - offset, ec);
    if (!read) {
      if (ec == std::errc::interrupted)
        continue;
      return {};
    }
    offset += read;
  }
  const auto word = [&](std::size_t offset) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i)
      value |= std::uint64_t(bytes[offset + i]) << (8 * i);
    return value;
  };
  const auto payload = static_cast<std::size_t>(info.size) - 8;
  if (word(payload) != DiskChecksum(std::span(bytes).first(payload), id.value))
    return {};
  if (info.size == 16)
    return {word(0), 0, {}};
  if (word(16) > 1 || (word(16) && word(24) > word(8)))
    return {};
  const auto used_at = info.size == bytes.size() ? word(32) : 0;
  if (used_at > static_cast<std::uint64_t>(INT64_MAX))
    return {};
  return {word(0), word(8), word(16) ? std::optional(word(24)) : std::nullopt,
          static_cast<std::int64_t>(used_at)};
}
std::uint64_t DiskStore::LastUse(CheckpointId id) const {
  return UseHistory(id).last_used;
}
bool DiskStore::TryRecordUse(CheckpointId id, std::uint64_t used) {
  return TryRecordUse(id, DiskUseHistory{used, 0, {}});
}
bool DiskStore::TryRecordUse(CheckpointId id, const DiskUseHistory& history) {
  return TryRecordUseAt(id, history, nullptr);
}
bool DiskDescription::TryRecordUse(const DiskUseHistory& history) const {
  return store_->TryRecordUseAt(manifest_->checkpoint, history, this);
}
bool DiskStore::TryRecordUseAt(CheckpointId id, const DiskUseHistory& history,
                               const DiskDescription* description) {
  if (history.reused_at && *history.reused_at > history.admitted_bytes)
    return false;
  std::unique_lock guard(impl_->mutex, std::try_to_lock);
  if (!guard.owns_lock() || impl_->recovery != Impl::Recovery::kNone)
    return false;
  std::unique_lock index_guard(impl_->index_mutex);
  const auto& entries = impl_->entries;
  const auto hint = description ? description->entry_index_ : entries.size();
  const auto matches = [&](const auto& e) {
    return e.durable_ && e.available_ &&
           (!description || e.epoch_ == description->epoch_) &&
           e.manifest_->checkpoint == id;
  };
  // Retirement can move the entry. Validate the remembered position under
  // the index lock and fall back to the same lookup as an ID-only caller.
  const auto it = hint < entries.size() && matches(entries[hint])
                      ? entries.begin() + hint
                      : std::ranges::find_if(entries, matches);
  if (it == entries.end())
    return false;
  const auto name = DiskFileName(it->file_);
  index_guard.unlock();
  platform::FileInfo prior{};
  std::error_code ec;
  const auto released =
      platform::StatAt(impl_->uses, name, false, &prior, ec) && Regular(prior)
          ? prior.size
          : 0;
  {
    const std::lock_guard stats_guard(impl_->stats_mutex);
    const auto after_removal = impl_->stats.managed_bytes -
                               std::min(impl_->stats.managed_bytes, released);
    if (after_removal > impl_->budget_bytes ||
        impl_->budget_bytes - after_removal < Impl::kUseRecordBytes)
      return false;
  }
  std::array<std::uint8_t, Impl::kUseRecordBytes> bytes{};
  const std::array<std::uint64_t, 5> words{
      history.last_used, history.admitted_bytes,
      history.reused_at.has_value() ? 1U : 0U, history.reused_at.value_or(0),
      static_cast<std::uint64_t>(
          std::max<std::int64_t>(history.used_at_seconds, 0))};
  for (std::size_t word = 0; word < words.size(); ++word)
    for (unsigned i = 0; i < 8; ++i)
      bytes[word * 8 + i] = words[word] >> (8 * i);
  constexpr auto kPayload = Impl::kUseRecordBytes - 8;
  const auto checksum =
      DiskChecksum(std::span(bytes).first(kPayload), id.value);
  for (unsigned i = 0; i < 8; ++i)
    bytes[kPayload + i] = checksum >> (8 * i);
  try {
    // Use history is advisory: unlinking an old record before replacement may
    // lose recency on a crash, but never changes restore eligibility.
    impl_->Remove(impl_->uses, name);
    impl_->Remove(impl_->temporary, name);
    auto file = impl_->Create(name);
    impl_->WriteFile(file.Get(), bytes);
    impl_->Sync(file.Get());
    impl_->Rename(impl_->uses, name);
    impl_->Sync(impl_->uses);
    return true;
  } catch (...) {
    // Account partial files as orphans; normal recovery reclaims them.
    return false;
  }
}
DiskReadPin DiskStore::Pin(CheckpointId id, std::uint64_t epoch) const {
  std::lock_guard guard(impl_->index_mutex);
  DiskReadPin pin;
  for (const auto& entry : impl_->entries)
    if (entry.durable_ && entry.available_ &&
        entry.manifest_->checkpoint == id &&
        (!epoch || epoch == entry.epoch_)) {
      pin.token_ = entry.pin_;
      pin.epoch_ = entry.epoch_;
      break;
    }
  return pin;
}
DiskRetireResult DiskStore::Impl::Retire(CheckpointId id, std::uint64_t epoch) {
  RequireRecovered();
  listed_orphans.reset();
  std::unique_lock index_guard(index_mutex);
  auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& e) {
    return e.manifest_->checkpoint == id;
  });
  if (it == entries.end() || (epoch && it->epoch_ != epoch))
    return DiskRetireResult::kMissing;
  if (it->pin_.use_count() > 1)
    return DiskRetireResult::kPinned;
  // Remove the index claim before attempting unlink: an I/O error can report
  // an uncertain outcome even when the directory entry has disappeared. Keep
  // dependencies untouched until the manifest-directory barrier succeeds.
  auto retired = std::move(*it);
  entries.erase(it);
  std::vector<std::pair<bool, DiskFileId>> gone_claims;
  try {
    gone_claims = UnlinkClaimRefs(*retired.manifest_);
  } catch (...) {
    // The entry left the index but its counts did not all follow.
    recovery = Recovery::kExplicit;
    throw;
  }
  index_guard.unlock();
  try {
    Remove(manifests, DiskFileName(retired.file_));
    Sync(manifests);
    // A payload file is free when its last owner leaves: the claim index
    // counted the remaining owners as the entry came out of the index, so a
    // retirement answers from its own reference list instead of consulting
    // the rest of the tier. A descendant inherits its ancestors' chunks, and
    // their claims have been holding the files.
    std::vector<DiskFileId> gone_chunks, gone_private;
    for (const auto& [is_private, file] : gone_claims)
      (is_private ? gone_private : gone_chunks).push_back(file);
    // Unlinked in id order, as before: the order is what the filesystem sees.
    const auto unlink_gone = [this](std::vector<DiskFileId>& gone,
                                    const platform::Directory& directory) {
      std::sort(gone.begin(), gone.end(), DiskFileLess{});
      for (const auto& file : gone)
        Remove(directory, DiskFileName(file));
    };
    unlink_gone(gone_chunks, chunks);
    unlink_gone(gone_private, private_files);
    if (Remove(uses, DiskFileName(retired.file_)))
      Sync(uses);
    Sync(chunks);
    Sync(private_files);
    return DiskRetireResult::kRetired;
  } catch (...) {
    // Both checkpoint identities and freed payload capacity remain uncertain
    // until every deletion has crossed its directory durability barrier.
    if (recovery == Recovery::kNone)
      recovery = Recovery::kBeforeStream;
    throw;
  }
}

bool DiskStore::Retire(CheckpointId id) {
  std::lock_guard guard(impl_->mutex);
  return impl_->Retire(id, 0) == DiskRetireResult::kRetired;
}
DiskRetireResult DiskStore::TryRetire(CheckpointId id, std::uint64_t epoch) {
  std::unique_lock guard(impl_->mutex, std::try_to_lock);
  if (!guard.owns_lock())
    return DiskRetireResult::kBusy;
  return impl_->Retire(id, epoch);
}
void DiskStore::Invalidate(CheckpointId id, std::uint64_t epoch) {
  std::lock_guard guard(impl_->index_mutex);
  for (auto& entry : impl_->entries)
    if (entry.manifest_->checkpoint == id && entry.epoch_ == epoch) {
      entry.available_ = false;
      entry.availability_->quarantined.store(true);
    }
}
void DiskStore::InvalidateDependency(bool private_file, DiskFileId file) {
  impl_->Quarantine(private_file, file);
}
std::shared_ptr<const DiskDescription> DiskStore::Describe(CheckpointId id) {
  std::lock_guard guard(impl_->index_mutex);
  for (const auto& entry : impl_->entries) {
    if (!entry.durable_ || !entry.available_ ||
        entry.manifest_->checkpoint != id)
      continue;
    auto reservation = impl_->ledger->Reserve(ResourceCategory::kMetadata,
                                              sizeof(DiskDescription) + 64);
    auto description = std::make_shared<DiskDescription>();
    description->manifest_metadata_ = entry.metadata_;
    description->manifest_ = entry.manifest_;
    description->store_ = this;
    description->entry_index_ = &entry - impl_->entries.data();
    description->epoch_ = entry.epoch_;
    description->token_count_ = entry.token_count_;
    description->availability_ = entry.availability_;
    description->metadata_ = reservation.Convert();
    return description;
  }
  return {};
}
DiskTokenStorage DiskStore::TokenStorage() const {
  return impl_->token_storage;
}
std::span<const Token> DiskStore::Tokens(CheckpointId id,
                                         std::uint64_t epoch) const {
  std::lock_guard guard(impl_->index_mutex);
  for (const auto& entry : impl_->entries)
    if (entry.durable_ && entry.manifest_->checkpoint == id &&
        (!epoch || epoch == entry.epoch_))
      return impl_->Held(entry);
  return {};
}
void DiskStore::ReleaseTokens(CheckpointId id) noexcept {
  std::lock_guard guard(impl_->index_mutex);
  // An in-flight publication still encodes its tokens into its manifest.
  for (auto& entry : impl_->entries)
    if (entry.durable_ && entry.manifest_->checkpoint == id)
      Impl::ReleaseTokens(entry);
}
void DiskStore::ReleaseTokens() noexcept {
  std::lock_guard guard(impl_->index_mutex);
  for (auto& entry : impl_->entries)
    if (entry.durable_)
      Impl::ReleaseTokens(entry);
}
std::span<const Token> DiskDescription::Tokens() const {
  return store_->Tokens(manifest_->checkpoint, epoch_);
}
bool DiskDescription::Quarantined() const {
  return availability_->quarantined.load();
}
DiskReadPin DiskDescription::Pin() const {
  return store_->impl_->Pin(entry_index_, epoch_);
}

void DiskStore::ReclaimOrphans() {
  // Waiting is serialized with scheduling, independent of worker store
  // locking. A previous run's failure is reported here, then replaced.
  std::lock_guard guard(impl_->reclamation_mutex);
  if (impl_->reclamation.valid()) {
    auto future = std::move(impl_->reclamation);
    try {
      future.get();
    } catch (...) {
      impl_->reclamation_error = std::current_exception();
    }
  }
  if (const auto error = std::exchange(impl_->reclamation_error, nullptr);
      error && !std::exchange(impl_->reclamation_error_reported, false))
    std::rethrow_exception(error);
  impl_->reclamation = std::async(std::launch::async, [state = impl_.get()] {
    std::lock_guard lock(state->mutex);
    state->Reclaim();
  });
}
void DiskStore::WaitForReclamation() {
  std::lock_guard guard(impl_->reclamation_mutex);
  if (impl_->reclamation.valid()) {
    auto future = std::move(impl_->reclamation);
    try {
      future.get();
    } catch (...) {
      impl_->reclamation_error = std::current_exception();
    }
  }
  if (impl_->reclamation_error) {
    impl_->reclamation_error_reported = true;
    std::rethrow_exception(impl_->reclamation_error);
  }
}
void DiskStore::SetRemovalObserver(
    std::function<void(bool private_file, DiskFileId)> observer) {
  std::lock_guard guard(impl_->mutex);
  impl_->removal_observer = std::move(observer);
}
#ifdef GUFO_CACHE_TESTING
void DiskStore::SetReferenceValidationHook(void (*hook)(bool) noexcept) {
  reference_validation_hook = hook;
}
void DiskStore::SetCrashHook(std::function<void(DiskPublicationStep)> hook) {
  std::lock_guard guard(impl_->mutex);
  impl_->crash_hook = std::move(hook);
}
void DiskStore::CheckClaimsForTesting() const {
  std::lock_guard guard(impl_->mutex);
  std::lock_guard index_guard(impl_->index_mutex);
  impl_->CheckClaims();
}
#endif
}  // namespace gufo::cache

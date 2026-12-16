#ifndef GUFO_CACHE_DISK_HPP_
#define GUFO_CACHE_DISK_HPP_

#include <array>
#include <bit>
#include <compare>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#include "src/runtime/cache/checkpoint.hpp"

namespace gufo::cache {
inline constexpr std::uint32_t kDiskFormatVersion = 2;
// Written only by manifests with window components, which also encode the
// window size; version 2 manifests remain readable.
inline constexpr std::uint32_t kDiskWindowFormatVersion = 3;
inline constexpr std::size_t kMaxManifestBytes = std::size_t{16} * 1024 * 1024;
class DiskCapacityExhausted : public ResourceExhausted {};
using DiskFileId = std::array<std::uint8_t, 16>;
// SHA-256 of the adapter's canonical compatibility identity, supplied by the
// caller. Display names never participate in the persistent compatibility key.
using CompatibilityDigest = std::array<std::uint8_t, 32>;

// CRC-64/ECMA-182, initial value zero, no reflection or final xor. Incremental
// so card 12 can verify arbitrarily large payloads using bounded buffers.
[[nodiscard]] std::uint64_t DiskChecksum(std::span<const std::uint8_t>,
                                         std::uint64_t previous = 0);
struct DiskPayload {
  DiskFileId file{};
  std::uint64_t bytes{}, checksum{};
  bool operator==(const DiskPayload&) const = default;
};
struct DiskComponent {
  ComponentDescriptor descriptor;
  ComponentPosition position;
  std::vector<DiskPayload> chunks;
  std::optional<DiskPayload> tail, private_state;
};
struct DiskManifest {
  CheckpointId checkpoint;
  LineageId lineage;
  CompatibilityDigest compatibility{};
  Identity input;
  std::vector<Token> tokens;
  std::vector<DiskComponent> components;
  CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
  std::uint32_t rank{};
};
// Explicit little-endian, length-delimited binary encoding with CRC-64 over
// every preceding byte, including the magic/version. No native struct images.
// Both operations reject incoherent geometry and excessive metadata. Encoding
// is a pure metadata operation, not publication (card 11).
[[nodiscard]] std::vector<std::uint8_t> EncodeManifest(const DiskManifest&);
[[nodiscard]] DiskManifest DecodeManifest(std::span<const std::uint8_t>);
[[nodiscard]] std::string DiskFileName(DiskFileId);
// The hash for any container keyed by a file id: the reverse index, and the
// sets the maintenance sweeps build. Ids are digests or counters, so the two
// words are finalised rather than merely combined -- a family of sequential
// counters must not land in neighbouring buckets. Ordering is a separate
// question, so this reads the words as they are stored.
[[nodiscard]] inline std::uint64_t DiskFileHash(const DiskFileId& id) noexcept {
  std::uint64_t words[2];
  std::memcpy(words, id.data(), sizeof words);
  const auto finalise = [](std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  };
  return finalise(words[0]) ^ finalise(words[1] + 0x9e3779b97f4a7c15ULL);
}
// The two 64-bit words of a file id, each read big-endian, so that comparing
// the pair as integers orders ids exactly as their sixteen bytes do. Ordered
// containers keyed by this pay two register compares instead of a memcmp call
// per node. Used only in memory: the id itself stays std::array and remains
// what the manifest codec and the C ABI carry.
struct DiskFileIdKey {
  std::uint64_t high{}, low{};
  friend bool operator==(const DiskFileIdKey&, const DiskFileIdKey&) = default;
  friend std::strong_ordering operator<=>(const DiskFileIdKey&,
                                          const DiskFileIdKey&) = default;
};
// One eight-byte half of an id at `offset`, read big-endian. Loading the word
// and swapping it is what keeps the comparison to two loads; assembling it a
// byte at a time compiles to eight dependent loads and measured slower than
// the memcmp this replaces.
[[nodiscard]] inline std::uint64_t DiskFileWord(const DiskFileId& id,
                                                std::size_t offset) noexcept {
  std::uint64_t word{};
  std::memcpy(&word, id.data() + offset, sizeof word);
  if constexpr (std::endian::native == std::endian::little) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(word);
#else
    std::uint64_t swapped{};
    for (std::uint64_t byte{}; byte < 8; ++byte)
      swapped |= ((word >> (8 * byte)) & 0xffU) << (8 * (7 - byte));
    return swapped;
#endif
  } else {
    return word;
  }
}
[[nodiscard]] inline DiskFileIdKey DiskFileKey(const DiskFileId& id) noexcept {
  return {DiskFileWord(id, 0), DiskFileWord(id, 8)};
}
// Function objects rather than free functions: a free function passed to
// std::sort or std::binary_search decays to a pointer and costs an indirect
// call per comparison, which measured slower than the memcmp it replaced.
struct DiskFileLess {
  [[nodiscard]] bool operator()(const DiskFileId& a,
                                const DiskFileId& b) const noexcept {
    return DiskFileKey(a) < DiskFileKey(b);
  }
};

namespace detail {
struct DiskAvailability;
}
// Where a store keeps the tokens of the checkpoints it decodes. kManifest
// keeps them in Manifest().tokens for the entry's lifetime. kSeparate keeps
// every entry's, description's and snapshot's Manifest().tokens empty from the
// start: the tokens are held beside the manifest, charged to the ledger
// separately, until DiskStore::ReleaseTokens, or are handed to the recovery
// sink at startup and never held. TokenCount() reports them in both modes.
enum class DiskTokenStorage : std::uint8_t { kManifest, kSeparate };
class DurableEntry {
public:
  DurableEntry() = default;
  DurableEntry(DurableEntry&&) noexcept = default;
  DurableEntry& operator=(DurableEntry&&) noexcept;
  DurableEntry(const DurableEntry&) = delete;
  DurableEntry& operator=(const DurableEntry&) = delete;
  ~DurableEntry() = default;
  [[nodiscard]] DiskFileId File() const { return file_; }
  [[nodiscard]] const DiskManifest& Manifest() const { return *manifest_; }
  // Startup attests metadata and dependency sizes only. Streaming restore must
  // validate payload checksums before making a destination executable.
  [[nodiscard]] bool Durable() const { return durable_; }
  [[nodiscard]] bool PayloadVerified() const { return payload_verified_; }
  [[nodiscard]] std::uint64_t Epoch() const { return epoch_; }
  [[nodiscard]] std::uint64_t TokenCount() const { return token_count_; }

private:
  friend class DiskStore;
  ResourceCharge metadata_;
  std::shared_ptr<const ResourceCharge> pin_;
  DiskFileId file_{};
  // Immutable once durable, then shared by descriptions and snapshots, which
  // also share metadata_: the manifest is stored and charged once.
  std::shared_ptr<DiskManifest> manifest_;
  bool durable_{true};
  bool payload_verified_{false};
  bool available_{true};
  std::shared_ptr<detail::DiskAvailability> availability_;
  std::uint64_t epoch_{};
  // kSeparate only: the tokens until released, and their charge. Moving an
  // entry moves the buffer, so spans into it survive the entries vector
  // growing and other entries retiring.
  std::vector<Token> tokens_;
  ResourceCharge tokens_metadata_;
  std::uint64_t token_count_{};
};
// Receives each recovered entry's tokens once while a kSeparate store opens,
// right after its manifest is decoded; the span is valid only during the
// call, and the store holds none of these tokens afterwards. Entries that
// recovery rejects later are passed too: keep only what Entries() lists.
using DiskRecoveredTokens =
    std::function<void(const DurableEntry&, std::span<const Token>)>;
struct DiskStartupStats {
  std::uint64_t manifest_bytes_read{};
  std::uint64_t dependency_stats{}, rejected_manifests{};
  std::uint64_t managed_bytes{};
  // Decoded references versus unique (namespace, file ID) observations during
  // cold recovery. dependency_stats counts the observations taken, one per
  // distinct file, all read from the one directory enumeration at open.
  std::uint64_t dependency_references{}, distinct_dependency_files{};
};
// Host-buffer publication only; caller retains and admits immutable buffers
// until Publish returns. Full chunks already referenced by a checkpoint can be
// omitted.
struct DiskWriteBuffer {
  bool private_file{};
  DiskFileId file{};
  std::span<const std::uint8_t> bytes;
};
// Produces exactly one requested piece, settling device work before return.
// Source ownership and immutability remain the caller's responsibility. New
// payload checksums may be zero in the manifest and are computed during write.
struct DiskWriteSource {
  bool private_file{};
  DiskFileId file{};
  std::uint64_t bytes{};
  std::function<void(std::uint64_t, std::span<std::uint8_t>)> read;
  std::size_t alignment{1};
};
struct DiskReadStats {
  std::uint64_t bytes{}, filesystem_ns{}, checksum_ns{};
  bool verification_cached{};
};
// Optional staging lease, held over up to two pieces at once (writes and
// verification fill one while checksumming the other). acquire runs before
// touching staging; release runs on every exit, including acquire/read
// failure, and must not throw. Neither runs under index locks.
struct DiskStagingAccess {
  std::function<void()> acquire, release;
};
struct DiskPublicationStats {
  std::uint64_t fsync_calls{}, fsync_ns{};
  std::uint64_t filesystem_ns{}, checksum_ns{}, metadata_lock_ns{};
  std::uint64_t io_lock_ns{};
};
// Retains a checkpoint's dependency pin while the store is alive.
class DiskReadPin {
public:
  explicit operator bool() const { return bool(token_); }
  [[nodiscard]] std::uint64_t Epoch() const { return epoch_; }

private:
  friend class DiskStore;
  std::shared_ptr<const ResourceCharge> token_;
  std::uint64_t epoch_{};
};
class DiskStore;
struct DiskUseHistory;
// Admitted immutable metadata without a dependency pin or any RAM payload.
// Store and ledger outlive descriptions and candidates. Epochs prevent an old
// description from acquiring a replacement publication with the same ID.
class DiskDescription {
public:
  [[nodiscard]] const DiskManifest& Manifest() const { return *manifest_; }
  [[nodiscard]] std::uint64_t Epoch() const { return epoch_; }
  [[nodiscard]] std::uint64_t TokenCount() const { return token_count_; }
  // DiskStore::Tokens for this publication's ID and epoch, with the same
  // lifetime.
  [[nodiscard]] std::span<const Token> Tokens() const;
  [[nodiscard]] DiskStore& Store() const { return *store_; }
  [[nodiscard]] DiskReadPin Pin() const;
  // Quarantine survives physical retirement; ordinary eviction does not poison
  // a coherent RAM copy bound to this publication. Safe on worker threads.
  [[nodiscard]] bool Quarantined() const;
  // Records use only while this publication remains available.
  [[nodiscard]] bool TryRecordUse(const DiskUseHistory&) const;

private:
  friend class DiskStore;
  ResourceCharge metadata_;
  // The entry's manifest charge, released after the shared manifest.
  ResourceCharge manifest_metadata_;
  std::shared_ptr<const DiskManifest> manifest_;
  std::shared_ptr<detail::DiskAvailability> availability_;
  DiskStore* store_{};
  std::size_t entry_index_{};
  std::uint64_t epoch_{};
  std::uint64_t token_count_{};
};
class DiskDependencyError : public std::runtime_error {
public:
  DiskDependencyError(bool private_file, DiskFileId file)
      : std::runtime_error("invalid disk checkpoint dependency"),
        private_file(private_file),
        file(file) {}
  bool private_file;
  DiskFileId file;
};
enum class DiskRetireResult { kRetired, kMissing, kPinned, kBusy };
// The entry's manifest, shared with its charge, plus a dependency pin. The
// store must outlive this snapshot and every read using it. It remains stable
// across concurrent index changes.
class DiskSnapshot {
public:
  DiskSnapshot(DiskSnapshot&&) noexcept = default;
  DiskSnapshot& operator=(DiskSnapshot&&) = delete;
  DiskSnapshot(const DiskSnapshot&) = delete;
  [[nodiscard]] const DiskManifest& Manifest() const { return *manifest_; }
  [[nodiscard]] std::uint64_t TokenCount() const { return token_count_; }

private:
  friend class DiskStore;
  DiskSnapshot() = default;
  ResourceCharge metadata_;
  DiskReadPin pin_;
  std::shared_ptr<const DiskManifest> manifest_;
  const void* store_{};
  std::uint64_t token_count_{};
};
#ifdef GUFO_CACHE_TESTING
enum class DiskPublicationStep {
  kPayloadWritten,
  kPayloadSynced,
  kPayloadRenamed,
  kTemporaryDirectorySynced,
  kChunkDirectorySynced,
  kDependenciesSynced,
  kManifestWritten,
  kManifestSynced,
  kManifestRenamed,
  kManifestDirectorySynced,
  kFinalTemporaryDirectorySynced,
  kIndexed,
};
#endif
// Linux directory ownership; no payload reads or reclamation at startup.
// Mutating operations serialize through one I/O lock (including writers),
// protecting their dependencies from eviction. Pin/Open/Stats use short locks
// without waiting for I/O, streams or optional-write yielding.
// Entries() is a quiescent view:
// do not retain it across publication/retirement or background reclamation.
// Pin() is thread-safe and blocks retirement until all copies are released.
// The supplied ledger must outlive the store and its worker.
// The budget counts every managed file: referenced, temporary and orphaned.
// A directory above the budget (for example after lowering it) still opens;
// publication refuses until retirement or orphan reclamation brings
// Stats().managed_bytes back within the budget.
struct DiskUseHistory {
  std::uint64_t last_used{}, admitted_bytes{};
  std::optional<std::uint64_t> reused_at;
  // Wall-clock time of the last store or restore, in seconds since the Unix
  // epoch; 0 when unknown.
  std::int64_t used_at_seconds{};
};
// Under kSeparate, a span from Tokens or DiskDescription::Tokens is valid
// until ReleaseTokens for that checkpoint, its retirement or the store's
// destruction, whichever comes first; the caller serializes those against its
// use of the span. Afterwards Tokens returns an empty span, never a dangling
// one, and TokenCount() is unchanged.
class DiskStore {
public:
  // `recovered` requires kSeparate: recovered entries then hand their tokens
  // to it instead of holding them.
  DiskStore(ResourceLedger&, const std::filesystem::path& directory,
            std::uint64_t budget_bytes,
            DiskTokenStorage = DiskTokenStorage::kManifest,
            const DiskRecoveredTokens& recovered = {});
  ~DiskStore();
  DiskStore(const DiskStore&) = delete;
  DiskStore& operator=(const DiskStore&) = delete;
  DiskStore(DiskStore&&) = delete;
  DiskStore& operator=(DiskStore&&) = delete;
  [[nodiscard]] std::span<const DurableEntry> Entries() const;
  // Initialized, retained manifest vector storage included in the RAM ledger,
  // including tokens a kSeparate store holds beside its manifests.
  // For startup remaining-allocation accounting, not an RSS measurement.
  // Excludes spare capacity, owner/index estimates, temporary validation,
  // payloads and reservations. Use at quiescence with the host observation.
  [[nodiscard]] std::size_t OwnedManifestBytes() const;
  [[nodiscard]] DiskStartupStats Stats() const;
  [[nodiscard]] DiskPublicationStats PublicationStats() const;
  void Publish(DiskFileId manifest_file, const DiskManifest&,
               std::span<const DiskWriteBuffer>);
  // Reuses caller-admitted staging, holding `access` across the pieces it
  // fills at once: with room for two pieces of 64 KiB or more, it reads one
  // while checksumming and writing the other. No payload-sized allocation.
  [[nodiscard]] DiskPublicationStats PublishStream(
      DiskFileId, const DiskManifest&, std::span<const DiskWriteSource>,
      std::span<std::uint8_t> staging,
      DiskPublicationStats* observation = nullptr,
      const DiskStagingAccess* access = nullptr, std::stop_token stop = {});
  [[nodiscard]] std::optional<DiskSnapshot> Open(CheckpointId) const;
  [[nodiscard]] std::shared_ptr<const DiskDescription> Describe(CheckpointId);
  [[nodiscard]] DiskTokenStorage TokenStorage() const;
  // The tokens of the durable publication with this ID (and this epoch when
  // nonzero): its Manifest().tokens under kManifest, the held tokens under
  // kSeparate. Empty when missing, retired, in flight or released. A linear
  // scan of the entries under a short lock, like Describe.
  [[nodiscard]] std::span<const Token> Tokens(CheckpointId,
                                              std::uint64_t epoch = 0) const;
  // kSeparate: free the held tokens of that durable publication, or of every
  // durable one. Idempotent; an in-flight publication keeps its tokens until
  // it is durable. A no-op under kManifest.
  void ReleaseTokens(CheckpointId) noexcept;
  void ReleaseTokens() noexcept;
  // Optional bounded page-cache hint for an owned dependency. Does not attest
  // bytes or identity; ReadPayload must still validate the actual read.
  void PrefetchPayload(const DiskSnapshot&, bool private_file,
                       const DiskPayload&, std::uint64_t bytes) const;
  // Reads an owned dependency through `buffer` so a later ReadPayload finds
  // it in the page cache, without validating it. A hint like PrefetchPayload,
  // but complete on return. Returns the bytes read; stops early on a short
  // file or when `stop` is requested.
  std::uint64_t WarmPayload(const DiskSnapshot&, bool private_file,
                            const DiskPayload&, std::span<std::uint8_t> buffer,
                            std::stop_token stop = {}) const;
  // Reads one dependency, invokes consume only with complete pieces, and
  // checks its CRC and stable file identity before returning. Consumers must
  // keep their destination non-executable until every dependency has passed.
  [[nodiscard]] DiskReadStats ReadPayload(
      const DiskSnapshot&, bool private_file, const DiskPayload&,
      std::span<std::uint8_t> staging,
      const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>&
          consume,
      DiskReadStats* observation = nullptr);
  // The same, reading each piece into `buffer(offset)`, which may differ per
  // piece: a reader can fill one staging piece while another is copied out.
  [[nodiscard]] DiskReadStats ReadPayload(
      const DiskSnapshot&, bool private_file, const DiskPayload&,
      const std::function<std::span<std::uint8_t>(std::uint64_t offset)>&
          buffer,
      const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>&
          consume,
      DiskReadStats* observation = nullptr);
  [[nodiscard]] DiskReadPin Pin(CheckpointId, std::uint64_t epoch = 0) const;
  // Advisory use history, independently checksummed and budgeted. Invalid or
  // absent history returns zero, except used_at_seconds: a record without it
  // gives the manifest's modification time, the publication's. Writing never
  // waits for a busy store; failure leaves the checkpoint and its immutable
  // dependencies unchanged.
  [[nodiscard]] DiskUseHistory UseHistory(CheckpointId) const;
  [[nodiscard]] std::uint64_t LastUse(CheckpointId) const;
  [[nodiscard]] bool TryRecordUse(CheckpointId, std::uint64_t);
  [[nodiscard]] bool TryRecordUse(CheckpointId, const DiskUseHistory&);
  // Short logical quarantine; keeps filesystem references until retirement.
  void Invalidate(CheckpointId, std::uint64_t epoch);
  // Includes provisional writers, without acquiring the I/O lock. New claims
  // cannot reuse dependencies of quarantined entries before reclamation.
  void InvalidateDependency(bool private_file, DiskFileId);
  // Returns false for a missing or pinned checkpoint. Unlinks and fsyncs its
  // manifest before releasing any dependency; shared chunks remain referenced.
  bool Retire(CheckpointId);
  [[nodiscard]] DiskRetireResult TryRetire(CheckpointId, std::uint64_t epoch);
  // Explicitly schedule a worker after complete startup discovery. The first
  // run after opening removes the orphans the constructor's listing found,
  // unless a publication or retirement ran first; other runs list every
  // managed directory. A run's
  // failure is reported by every WaitForReclamation() until the next
  // ReclaimOrphans(), which clears it and schedules a new run; if no wait has
  // reported it, that call reports it instead of scheduling. Destruction
  // joins the worker. Both are safe to call concurrently and wait for a
  // running worker.
  void ReclaimOrphans();
  void WaitForReclamation();
  // Optional. Runs after each chunk or private file is unlinked, by any path
  // (retirement, reclamation), under the store's locks: it must be quick and
  // must not call back into the store. Set before ReclaimOrphans.
  void SetRemovalObserver(
      std::function<void(bool private_file, DiskFileId)> observer);
#ifdef GUFO_CACHE_TESTING
  void SetCrashHook(std::function<void(DiskPublicationStep)>);
  // Throws if the claim index drifted from a full walk of the tier.
  void CheckClaimsForTesting() const;
  // Current-thread scope around reference validation, after filesystem
  // discovery. Both notifications are nonthrowing, including during unwind.
  static void SetReferenceValidationHook(void (*)(bool entering) noexcept);
#endif

private:
  friend class DiskDescription;
  bool TryRecordUseAt(CheckpointId, const DiskUseHistory&,
                      const DiskDescription*);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::cache
#endif

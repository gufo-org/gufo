#include "src/runtime/cache/tp_peer_store.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "src/platform/os/fs.hpp"
#include "src/platform/os/publish.hpp"
#include "src/runtime/cache/disk.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::cache {
namespace {

constexpr std::uint32_t kFileMagic = 0x31535054U;  // "TPS1"
constexpr std::uint32_t kFileVersion = 1;
constexpr std::string_view kFileSuffix = ".tps";
// Recover reads the file headers on up to this many threads, each taking at
// least this many files.
constexpr std::size_t kRecoverThreads = 16;
constexpr std::size_t kRecoverPerThread = 256;
constexpr std::string_view kIndexName = "files.idx";
/// Held by the store that owns the directory.
constexpr std::string_view kLockName = "LOCK";
/// Index records are op, private flag, file id, key count, keys, checksum.
constexpr std::size_t kMaxIndexKeys = std::size_t{1} << 24;
/// The index is rewritten from the live files once it passes twice their
/// records, and at least this many bytes.
constexpr std::uint64_t kIndexFloor = std::uint64_t{64} << 10;
/// After a failed write, no copies are written ahead of RAM pressure for this
/// long: a full or failing device is not fed speculative writes.
constexpr auto kSpillBackoff = std::chrono::seconds(10);

[[nodiscard]] constexpr std::uint64_t IndexRecordBytes(std::size_t keys) {
  return 1 + 1 + 16 + sizeof(std::uint32_t) + keys * sizeof(std::uint64_t) +
         sizeof(std::uint64_t);
}

/// The fixed header in front of every disk entry's bytes.
struct FileHeader {
  std::uint32_t magic{kFileMagic};
  std::uint32_t version{kFileVersion};
  std::uint64_t key{0};
  std::uint32_t component{0};
  std::uint32_t is_private{0};
  std::uint64_t rows{0};
  std::uint64_t bytes{0};
  std::uint64_t checksum{0};
  std::array<std::uint8_t, 16> reserved{};
};
static_assert(sizeof(FileHeader) == 64);

[[nodiscard]] std::string Hex(std::uint64_t value) {
  std::array<char, 17> text{};
  std::snprintf(text.data(), text.size(), "%016llx",
                static_cast<unsigned long long>(value));
  return text.data();
}

[[nodiscard]] std::uint64_t Checksum(std::span<const std::byte> bytes) {
  return DiskChecksum(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

[[nodiscard]] std::vector<std::byte> IndexRecord(
    char op, const TpDiskFile& file, std::span<const std::uint64_t> keys) {
  std::vector<std::byte> record;
  const auto append = [&](const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::byte*>(data);
    record.insert(record.end(), bytes, bytes + size);
  };
  const auto flag = static_cast<std::uint8_t>(file.first ? 1 : 0);
  const auto count = static_cast<std::uint32_t>(keys.size());
  append(&op, 1);
  append(&flag, 1);
  append(file.second.data(), file.second.size());
  append(&count, sizeof(count));
  append(keys.data(), keys.size_bytes());
  const auto checksum = Checksum(record);
  append(&checksum, sizeof(checksum));
  return record;
}

}  // namespace

TpPeerStore::TpPeerStore(Allocate allocate, TpPeerStoreOptions options)
    : allocate_(std::move(allocate)), options_(std::move(options)) {
  if (!allocate_) {
    throw std::invalid_argument("TP peer store needs an allocator");
  }
  if (!options_.disk_directory.empty()) {
    if (options_.disk_bytes == 0) {
      throw std::invalid_argument("TP peer store disk tier needs a size");
    }
    lock_ = options_.lock != nullptr
                ? std::move(options_.lock)
                : TpPeerStoreLock::Acquire(options_.disk_directory,
                                           options_.lock_wait);
    options_.disk_directory /= "tp2-peer";
    if (lock_->directory() != options_.disk_directory) {
      throw std::invalid_argument(
          "TP peer store lock is for another directory");
    }
    try {
      Recover();
      writer_ = std::thread([this] { Writer(); });
    } catch (...) {
      if (index_ != platform::kInvalidFile) {
        platform::CloseFile(index_);
      }
      throw;
    }
  }
}

std::shared_ptr<const TpPeerStoreLock> TpPeerStoreLock::Acquire(
    const std::filesystem::path& disk_directory, std::chrono::milliseconds wait,
    const std::function<void()>& on_wait) {
  const auto path = disk_directory / "tp2-peer";
  std::error_code error;
  std::filesystem::create_directories(path, error);
  platform::Directory directory;
  if (error || !directory.Open(path, error)) {
    throw std::runtime_error("cannot open TP peer store directory " +
                             path.string() + ": " + error.message());
  }
  auto file = platform::OpenAt(directory, kLockName,
                               platform::FileMode::kOpenOrCreate, error);
  if (file == platform::kInvalidFile) {
    throw std::runtime_error("cannot open TP peer store lock in " +
                             path.string() + ": " + error.message());
  }
  const auto deadline = std::chrono::steady_clock::now() + wait;
  bool logged = false;
  while (!platform::TryLockExclusive(file, error)) {
    if (error == std::errc::interrupted) {
      continue;
    }
    // Only another holder is worth waiting for; ENOLCK and the like fail now.
    if (error != std::errc::resource_unavailable_try_again &&
        error != std::errc::operation_would_block) {
      platform::CloseFile(file);
      throw std::runtime_error("cannot lock TP peer store directory " +
                               path.string() + ": " + error.message());
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      platform::CloseFile(file);
      throw std::runtime_error(
          "TP peer store directory " + path.string() +
          " is in use by another process (a previous rank 1 still writing?)");
    }
    if (!logged) {
      // Once: the previous store's writes may take minutes.
      server::Logger::Info("tp",
                           "event=tp_peer_store_waiting reason=locked "
                           "directory=\"" +
                               path.string() + "\"");
      logged = true;
      if (on_wait) {
        on_wait();
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (logged) {
    server::Logger::Info("tp", "event=tp_peer_store_locked");
  }
  return std::shared_ptr<const TpPeerStoreLock>(
      new TpPeerStoreLock(path, file));
}

TpPeerStoreLock::~TpPeerStoreLock() {
  platform::CloseFile(file_);
}

TpPeerStore::~TpPeerStore() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  written_.notify_all();
  if (writer_.joinable()) {
    writer_.join();
  }
  if (index_ != platform::kInvalidFile) {
    platform::CloseFile(index_);
  }
  // Last: a store waiting for the directory finds every write done. A lock
  // its caller holds too stays held.
  lock_.reset();
}

std::filesystem::path TpPeerStore::PathOf(std::uint64_t key) const {
  return options_.disk_directory / (Hex(key) + std::string(kFileSuffix));
}

void TpPeerStore::Stash(std::uint64_t key, const PayloadRequest& request,
                        std::size_t rows, const Fill& fill) {
  if (key == 0 || rows == 0 || request.bytes == 0 ||
      request.bytes % rows != 0) {
    throw std::invalid_argument("TP stash request is invalid");
  }
  // Admit the bytes under the RAM bound first; room comes from RAM copies,
  // never from a disk write on this thread.
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    // Before any room is made or backing filled: a duplicate costs nothing.
    if (const auto held = entries_.find(key);
        held != entries_.end() && HeldLocked(held->second)) {
      throw std::logic_error("TP stash key " + Hex(key) + " is already held");
    }
    if (options_.ram_bytes != 0) {
      if (request.bytes > options_.ram_bytes) {
        throw std::runtime_error("TP stash of " +
                                 std::to_string(request.bytes) +
                                 " bytes exceeds the peer store's RAM");
      }
      while (ram_bytes_ + reserved_bytes_ + request.bytes >
             options_.ram_bytes) {
        if (!MakeRoomLocked()) {
          throw std::runtime_error("TP peer store RAM is full");
        }
      }
    }
    reserved_bytes_ += request.bytes;
  }
  struct Reservation {
    TpPeerStore& store;
    std::size_t bytes;
    ~Reservation() {
      const std::lock_guard<std::mutex> lock(store.mutex_);
      store.reserved_bytes_ -= bytes;
    }
  } reservation{*this, request.bytes};
  for (;;) {
    ComponentCaptureBuffer buffer;
    std::exception_ptr exhausted;
    try {
      buffer = allocate_(request);
    } catch (const ResourceExhausted&) {
      exhausted = std::current_exception();
    } catch (const std::bad_alloc&) {
      exhausted = std::current_exception();
    }
    if (exhausted) {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (!MakeRoomLocked()) {
        std::rethrow_exception(exhausted);
      }
      continue;
    }
    if (buffer.bytes.size() < request.bytes || !buffer.finish) {
      throw std::logic_error("TP stash backing is smaller than its request");
    }
    const auto bytes = buffer.bytes.first(request.bytes);
    fill(bytes);
    auto ram = std::make_shared<Ram>(Ram{buffer.finish(), bytes});
    const std::lock_guard<std::mutex> lock(mutex_);
    // A concurrent stash of the key may have won since the check above.
    std::uint32_t files = 0;
    if (const auto held = entries_.find(key); held != entries_.end()) {
      if (HeldLocked(held->second)) {
        throw std::logic_error("TP stash key " + Hex(key) + " is already held");
      }
      // Only a disk copy (recovered, or released): the stash replaces it,
      // and the files that refer to the key now refer to the new bytes.
      files = held->second.files;
      if (held->second.on_disk) {
        UnlinkLocked(key, held->second);
      }
      entries_.erase(held);
    }
    Entry entry{
        .component = request.component.value,
        .is_private = request.category == ResourceCategory::kPrivateState,
        .rows = rows,
        .bytes = request.bytes,
        .ram = std::move(ram),
        .files = files,
        .used = ++tick_};
    // Notices travel on another connection and may have come first.
    if (const auto early = early_.find(key); early != early_.end()) {
      entry.released = early->second.released;
      entry.files += early->second.files;
      early_.erase(early);
    }
    ram_bytes_ += request.bytes;
    entries_.emplace(key, std::move(entry));
    SettleLocked(key);
    QueueSpillsLocked();
    return;
  }
}

bool TpPeerStore::QueueWriteLocked(std::uint64_t key, Entry& entry) {
  if (entry.failed) {
    return false;  // its write failed once: it stays in RAM while it lasts
  }
  if (disk_bytes_ + pending_disk_bytes_ + entry.bytes > options_.disk_bytes &&
      (entry.files == 0 || !DisplaceSpillsLocked(entry.bytes))) {
    ++counters_.disk_full;
    return false;
  }
  writes_.emplace_back(key, entry.bytes);
  entry.writing = true;
  pending_disk_bytes_ += entry.bytes;
  wake_.notify_one();
  return true;
}

bool TpPeerStore::DisplaceSpillsLocked(std::size_t bytes) {
  const std::uint64_t used = disk_bytes_ + pending_disk_bytes_;
  const std::uint64_t needed = used + bytes - options_.disk_bytes;
  // Spill-only copies: on disk with no file referring to them. Those whose
  // RAM copy is still there go first, at no cost; then the least recently
  // used of the others, whose loads will miss.
  std::vector<std::tuple<bool, std::uint64_t, std::uint64_t>> spills;
  std::uint64_t available = 0;
  for (const auto& [key, entry] : entries_) {
    if (entry.on_disk && entry.files == 0) {
      spills.emplace_back(entry.ram == nullptr, entry.used, key);
      available += entry.bytes;
    }
  }
  if (bytes > options_.disk_bytes || available < needed) {
    return false;  // displacing them all would not make the room
  }
  std::ranges::sort(spills);
  std::uint64_t freed = 0;
  for (const auto& [dropped, used_at, key] : spills) {
    if (freed >= needed) {
      break;
    }
    const auto found = entries_.find(key);
    auto& entry = found->second;
    freed += entry.bytes;
    UnlinkLocked(key, entry);
    entry.spill = false;
    if (dropped) {
      entries_.erase(found);
      ++counters_.dropped;
    }
  }
  return true;
}

void TpPeerStore::QueueSpillsLocked() {
  if (options_.disk_directory.empty() || options_.ram_bytes == 0 ||
      spills_stopped_ || ram_bytes_ <= options_.ram_bytes / 2 ||
      std::chrono::steady_clock::now() < spill_backoff_until_) {
    return;
  }
  std::size_t unwritten = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> candidates;
  for (const auto& [key, entry] : entries_) {
    if (entry.ram != nullptr && !entry.on_disk && !entry.writing &&
        !entry.failed) {
      unwritten += entry.bytes;
      candidates.emplace_back(entry.used, key);
    }
  }
  if (unwritten <= options_.ram_bytes / 2) {
    return;
  }
  std::ranges::sort(candidates);
  for (const auto& [used, key] : candidates) {
    auto& entry = entries_.at(key);
    if (!QueueWriteLocked(key, entry)) {
      return;
    }
    entry.spill = true;
    unwritten -= entry.bytes;
    if (unwritten <= options_.ram_bytes / 2) {
      return;
    }
  }
}

// Every queue allocation comes before the state it changes: an allocation
// failure leaves the entry as it was, to be settled by its next notice (or,
// on disk, dropped by the next Recover as unreferenced).
void TpPeerStore::SettleLocked(std::uint64_t key) noexcept try {
  const auto found = entries_.find(key);
  if (found == entries_.end()) {
    return;
  }
  auto& entry = found->second;
  if (entry.writing) {
    return;  // the write settles it when done
  }
  const bool disk = !options_.disk_directory.empty();
  // Rank 0 refers to the key from RAM, or (with a disk tier) from a file.
  const bool referred = !entry.released || (disk && entry.files != 0);
  if (!referred) {
    if (entry.on_disk) {
      UnlinkLocked(key, entry);
    }
    if (entry.ram != nullptr) {
      ram_bytes_ -= entry.bytes;
    }
    entries_.erase(found);
    return;
  }
  // A file refers to it, or its disk copy stands in for its RAM copy.
  const bool wants_disk =
      disk && (entry.files != 0 || entry.ram == nullptr || entry.spill);
  if (wants_disk && !entry.on_disk) {
    if (entry.ram == nullptr) {
      entries_.erase(found);  // lost: its loads will miss
      ++counters_.dropped;
      return;
    }
    // A full disk tier keeps the RAM copy as long as that lasts.
    (void)QueueWriteLocked(key, entry);
    return;
  }
  if (!wants_disk && entry.on_disk) {
    UnlinkLocked(key, entry);
  }
  if (entry.released && entry.ram != nullptr && entry.on_disk) {
    ram_bytes_ -= entry.bytes;
    entry.ram.reset();
  }
} catch (const std::bad_alloc&) {
}

void TpPeerStore::UnlinkLocked(std::uint64_t key, Entry& entry) {
  // The writer removes the file before its next write, so the tier's files
  // stay within the bound; the lock is never held over the unlink.
  unlinks_.push_back(key);
  wake_.notify_one();
  disk_bytes_ -= entry.bytes;
  entry.on_disk = false;
}

bool TpPeerStore::MakeRoomLocked() {
  std::uint64_t victim = 0;
  std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
  bool written = false;
  // Written entries' RAM copies first, then the least recently used. A copy
  // being written is skipped: the writer still reads it.
  for (const auto& [key, entry] : entries_) {
    if (entry.ram == nullptr || entry.writing) {
      continue;
    }
    if (std::pair{!entry.on_disk, entry.used} < std::pair{!written, oldest}) {
      written = entry.on_disk;
      oldest = entry.used;
      victim = key;
    }
  }
  if (victim == 0) {
    return false;
  }
  auto& entry = entries_.at(victim);
  ram_bytes_ -= entry.bytes;
  if (entry.on_disk) {
    entry.ram.reset();
    ++counters_.spilled;
    return true;
  }
  entries_.erase(victim);
  ++counters_.dropped;
  return true;
}

bool TpPeerStore::FinishWriteLocked(std::uint64_t key, std::size_t bytes,
                                    bool written) {
  pending_disk_bytes_ -= bytes;
  const auto found = entries_.find(key);
  if (found == entries_.end()) {
    return written;  // the caller removes the file nothing refers to
  }
  auto& entry = found->second;
  entry.writing = false;
  if (written) {
    entry.on_disk = true;
    disk_bytes_ += entry.bytes;
    SettleLocked(key);
  } else if (entry.ram == nullptr || entry.released) {
    // Nothing more to try: a later load of it misses.
    if (entry.ram != nullptr) {
      ram_bytes_ -= entry.bytes;
    }
    entries_.erase(found);
    ++counters_.dropped;
  } else {
    // Never queued again: a failing device is not retried in a loop.
    entry.spill = false;
    entry.failed = true;
  }
  return false;
}

bool TpPeerStore::WriteFile(std::uint64_t key, const Entry& entry,
                            std::span<const std::byte> bytes,
                            std::string* error) const {
  const auto path = PathOf(key);
  FileHeader header{.key = key,
                    .component = entry.component,
                    .is_private = entry.is_private ? 1U : 0U,
                    .rows = entry.rows,
                    .bytes = entry.bytes,
                    .checksum = Checksum(bytes)};
  // Flushed and renamed into place, with the directory flushed after: a
  // crash leaves the whole entry or none of it.
  auto file = platform::AtomicPublishedFile::Create(path, error);
  return file.valid() && file.Write(&header, sizeof(header), error) &&
         file.Write(bytes.data(), bytes.size(), error) &&
         file.Commit(path, error);
}

void TpPeerStore::Load(std::uint64_t key, ComponentId component,
                       bool is_private, std::size_t first, std::size_t end,
                       const Scratch& scratch, const Consume& consume) {
  std::shared_ptr<Ram> ram;
  Entry header;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(key);
    if (found == entries_.end()) {
      ++counters_.missed;
      throw std::runtime_error("TP stash key " + Hex(key) +
                               " is no longer stored");
    }
    auto& entry = found->second;
    if (entry.component != component.value || entry.is_private != is_private ||
        (!is_private && (first >= end || end > entry.rows))) {
      throw std::runtime_error("TP stash key " + Hex(key) +
                               " does not match the load");
    }
    entry.used = ++tick_;
    ram = entry.ram;
    header = entry;
  }
  const std::size_t row_bytes = header.bytes / header.rows;
  const std::size_t offset = is_private ? 0 : first * row_bytes;
  const std::size_t length =
      is_private ? header.bytes : (end - first) * row_bytes;
  if (ram != nullptr) {
    consume(std::span<const std::byte>(ram->bytes).subspan(offset, length));
    return;
  }
  if (!header.on_disk) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++counters_.missed;
    }
    throw std::runtime_error("TP stash key " + Hex(key) + " has no copy");
  }
  // Read and verify the whole entry: a partial load still checks every byte
  // its checksum covers.
  const auto bytes = scratch(header.bytes);
  if (bytes.size() < header.bytes) {
    throw std::runtime_error(
        "TP stash key " + Hex(key) + " needs " + std::to_string(header.bytes) +
        " bytes of scratch, given " + std::to_string(bytes.size()));
  }
  FileHeader file{};
  std::ifstream in(PathOf(key), std::ios::binary);
  in.read(reinterpret_cast<char*>(&file), sizeof(file));
  in.read(reinterpret_cast<char*>(bytes.data()),
          static_cast<std::streamsize>(header.bytes));
  if (!in || file.magic != kFileMagic || file.version != kFileVersion ||
      file.key != key || file.bytes != header.bytes ||
      file.checksum != Checksum(bytes.first(header.bytes))) {
    // Closed before the writer is told to remove it: Windows refuses to
    // delete a file the stream still holds open.
    in.close();
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      const auto found = entries_.find(key);
      if (found != entries_.end() && found->second.on_disk &&
          found->second.ram == nullptr && !found->second.writing) {
        UnlinkLocked(key, found->second);
        entries_.erase(found);
      }
      ++counters_.missed;
    }
    throw std::runtime_error("TP stash key " + Hex(key) +
                             " failed its disk check");
  }
  consume(std::span<const std::byte>(bytes).subspan(offset, length));
}

bool TpPeerStore::InRam(std::uint64_t key) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = entries_.find(key);
  return found != entries_.end() && found->second.ram != nullptr;
}

TpPeerStore::Early& TpPeerStore::EarlyLocked(std::uint64_t key) {
  auto [found, inserted] = early_.try_emplace(key);
  if (inserted) {
    // A key whose stash never comes (it failed) ages out.
    early_order_.push_back(key);
    if (early_order_.size() > kEarly) {
      early_.erase(early_order_.front());
      early_order_.pop_front();
    }
  }
  return early_.at(key);
}

void TpPeerStore::Release(std::uint64_t key) noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = entries_.find(key);
  if (found == entries_.end()) {
    try {
      EarlyLocked(key).released = true;
    } catch (...) {
    }
    return;
  }
  found->second.released = true;
  SettleLocked(key);
}

void TpPeerStore::Published(const TpDiskFile& file,
                            std::span<const std::uint64_t> keys) {
  std::vector<std::uint64_t> distinct(keys.begin(), keys.end());
  std::ranges::sort(distinct);
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  const std::lock_guard<std::mutex> lock(mutex_);
  if (options_.disk_directory.empty() || files_.contains(file)) {
    return;
  }
  // In memory first, so a rewrite of the index includes the file.
  AddFileLocked(file, std::move(distinct));
  QueueIndexLocked('P', file, files_.at(file));
}

void TpPeerStore::AddFileLocked(const TpDiskFile& file,
                                std::vector<std::uint64_t> keys) {
  for (const auto key : keys) {
    if (const auto found = entries_.find(key); found != entries_.end()) {
      ++found->second.files;
      SettleLocked(key);
    } else {
      ++EarlyLocked(key).files;
    }
  }
  live_index_bytes_ += IndexRecordBytes(keys.size());
  files_.emplace(file, std::move(keys));
}

void TpPeerStore::Removed(const TpDiskFile& file) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!files_.contains(file)) {
    return;
  }
  RemoveFileLocked(file);
  QueueIndexLocked('R', file, {});
}

void TpPeerStore::RemoveFileLocked(const TpDiskFile& file) {
  const auto found = files_.find(file);
  if (found == files_.end()) {
    return;
  }
  const auto keys = std::move(found->second);
  files_.erase(found);
  live_index_bytes_ -= IndexRecordBytes(keys.size());
  for (const auto key : keys) {
    if (const auto entry = entries_.find(key); entry != entries_.end()) {
      if (entry->second.files != 0) {
        --entry->second.files;
      }
      SettleLocked(key);
    } else if (const auto early = early_.find(key); early != early_.end()) {
      if (early->second.files != 0) {
        --early->second.files;
      }
    }
  }
}

void TpPeerStore::Live(std::span<const TpDiskFile> files) {
  const std::unordered_set<TpDiskFile, TpDiskFileHash> live(files.begin(),
                                                            files.end());
  const std::lock_guard<std::mutex> lock(mutex_);
  std::vector<TpDiskFile> gone;
  for (const auto& [file, keys] : files_) {
    if (!live.contains(file)) {
      gone.push_back(file);
    }
  }
  for (const auto& file : gone) {
    RemoveFileLocked(file);
  }
  if (!gone.empty()) {
    // One rewrite from the live files instead of a record per gone file.
    index_rewrite_ = true;
    index_pending_ = true;
    wake_.notify_one();
  }
  server::Logger::Info("tp",
                       "event=tp_peer_store_reconciled live_files=" +
                           std::to_string(live.size()) +
                           " dropped_files=" + std::to_string(gone.size()) +
                           " entries=" + std::to_string(entries_.size()));
}

void TpPeerStore::QueueIndexLocked(char op, const TpDiskFile& file,
                                   std::span<const std::uint64_t> keys) {
  const auto record = IndexRecord(op, file, keys);
  index_records_.insert(index_records_.end(), record.begin(), record.end());
  index_pending_ = true;
  wake_.notify_one();
}

std::vector<std::byte> TpPeerStore::IndexSnapshotLocked() const {
  std::vector<std::byte> records;
  for (const auto& [live, keys] : files_) {
    const auto record = IndexRecord('P', live, keys);
    records.insert(records.end(), record.begin(), record.end());
  }
  return records;
}

bool TpPeerStore::AppendIndex(std::span<const std::byte> records) {
  // A lost record costs a miss after a crash, never a wrong restore: the
  // halves carry their own checksums and rank 0 validates what it restores.
  // A torn one would end the index at recovery and lose every later record,
  // so a failed append is cut back, and the caller has the next batch
  // rewrite the index whole: the records are already applied in memory.
  std::error_code code;
  std::size_t written = 0;
  while (written < records.size()) {
    const auto count = platform::Write(index_, records.data() + written,
                                       records.size() - written, code);
    if (count == 0) {
      break;
    }
    written += count;
  }
  if (written == records.size() && platform::SyncFile(index_, code)) {
    index_size_ += records.size();
    return true;
  }
  const std::string reason = code ? code.message() : std::string("short write");
  if (!platform::Truncate(index_, index_size_, code)) {
    platform::CloseFile(index_);
    index_ = platform::kInvalidFile;
  }
  server::Logger::Warn(
      "tp", "event=tp_peer_store_index_write_failed error=\"" + reason + "\"");
  return false;
}

bool TpPeerStore::RewriteIndex(std::span<const std::byte> records,
                               std::string* error) {
  const auto path = options_.disk_directory / kIndexName;
  if (index_ != platform::kInvalidFile) {
    platform::CloseFile(index_);
    index_ = platform::kInvalidFile;
  }
  auto file = platform::AtomicPublishedFile::Create(path, error);
  if (!file.valid() || !file.Write(records.data(), records.size(), error) ||
      !file.Commit(path, error)) {
    return false;
  }
  std::error_code code;
  index_ = platform::OpenForAppend(path, code);
  if (index_ == platform::kInvalidFile) {
    *error = code.message();
    return false;
  }
  index_size_ = records.size();
  return true;
}

bool TpPeerStore::Flush(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  return written_.wait_for(lock, timeout, [&] {
    return writes_.empty() && unlinks_.empty() && !index_pending_ && !busy_;
  });
}

std::size_t TpPeerStore::DropSpillWrites() {
  const std::lock_guard<std::mutex> lock(mutex_);
  spills_stopped_ = true;
  std::size_t dropped = 0;
  std::deque<std::pair<std::uint64_t, std::size_t>> kept;
  for (const auto& [key, bytes] : writes_) {
    const auto found = entries_.find(key);
    if (found != entries_.end() && found->second.files != 0) {
      kept.emplace_back(key, bytes);
      continue;
    }
    // As the writer settles a queued write whose entry went or lost its RAM
    // copy: the entry keeps its RAM copy while rank 0's RAM holds it.
    pending_disk_bytes_ -= bytes;
    ++dropped;
    if (found != entries_.end()) {
      found->second.writing = false;
      found->second.spill = false;
      SettleLocked(key);
    }
  }
  writes_ = std::move(kept);
  written_.notify_all();
  return dropped;
}

void TpPeerStore::Writer() {
  // A failed index gets one more rewrite at the stop.
  bool stop_rewrite = false;
  for (;;) {
    std::vector<std::uint64_t> unlinks;
    std::optional<std::vector<std::byte>> index;
    bool rewrite = false;
    std::optional<std::uint64_t> key;
    std::shared_ptr<Ram> ram;
    Entry header;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [&] {
        return stopping_ || !writes_.empty() || !unlinks_.empty() ||
               index_pending_;
      });
      // Queued work finishes before the store goes: rank 0's disk entries
      // may refer to it after a restart.
      if (writes_.empty() && unlinks_.empty() && !index_pending_) {
        if (!index_rewrite_ || stop_rewrite) {
          return;
        }
        stop_rewrite = true;
        index_pending_ = true;
      }
      unlinks.swap(unlinks_);
      if (index_pending_) {
        // The notices' records in one batch: the store's lock is never held
        // over the index's writes or flushes.
        index_pending_ = false;
        // Compaction: removed files' records would grow it without bound.
        rewrite = index_rewrite_ || index_ == platform::kInvalidFile ||
                  index_size_ + index_records_.size() >
                      std::max(2 * live_index_bytes_, kIndexFloor);
        if (rewrite) {
          index_rewrite_ = false;
          index_records_.clear();
          index = IndexSnapshotLocked();
        } else {
          index = std::move(index_records_);
          index_records_.clear();
        }
      }
      if (!writes_.empty()) {
        const auto [next, bytes] = writes_.front();
        writes_.pop_front();
        const auto found = entries_.find(next);
        if (found == entries_.end() || found->second.ram == nullptr) {
          pending_disk_bytes_ -= bytes;
          if (found != entries_.end()) {
            found->second.writing = false;
            SettleLocked(next);
          }
        } else {
          key = next;
          // Only `ram` holds the bytes while they are written: a copy in the
          // header would keep the block allocated after Flush reports the
          // write done.
          ram = found->second.ram;
          header = found->second;
          header.ram.reset();
          header.bytes = bytes;
        }
      }
      busy_ = true;
    }
    for (const auto unlinked : unlinks) {
      std::error_code ignored;
      std::filesystem::remove(PathOf(unlinked), ignored);
    }
    bool indexed = true;
    if (index) {
      std::string error;
      indexed = rewrite ? RewriteIndex(*index, &error) : AppendIndex(*index);
      if (rewrite && !indexed) {
        server::Logger::Warn(
            "tp",
            "event=tp_peer_store_index_write_failed error=\"" + error + "\"");
      }
    }
    std::string write_error;
    const bool written =
        key && WriteFile(*key, header, ram->bytes, &write_error);
    ram.reset();
    bool orphan = false;
    bool first_failure = false;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      busy_ = false;
      if (key && !written) {
        ++counters_.write_failed;
        spill_backoff_until_ = std::chrono::steady_clock::now() + kSpillBackoff;
        first_failure = !write_failing_;
        write_failing_ = true;
      } else if (key) {
        write_failing_ = false;
      }
      if (!indexed) {
        index_rewrite_ = true;  // the next notice rewrites it whole
      }
      if (key) {
        orphan = FinishWriteLocked(*key, header.bytes, written);
      }
    }
    if (first_failure) {
      // Once per run of failures; Stats counts every one.
      server::Logger::Warn("tp",
                           "event=tp_peer_store_write_failed key=" + Hex(*key) +
                               " error=\"" + write_error + "\"");
    }
    if (orphan) {
      // Written for an entry that went meanwhile; a new entry of the key
      // only writes after this.
      std::error_code ignored;
      std::filesystem::remove(PathOf(*key), ignored);
    }
    written_.notify_all();
  }
}

std::size_t TpPeerStore::WarmDisk(const std::filesystem::path& disk_directory,
                                  std::stop_token stop, std::size_t threads) {
  try {
    std::error_code error;
    std::vector<std::filesystem::path> paths;
    for (const auto& item : std::filesystem::directory_iterator(
             disk_directory / "tp2-peer", error)) {
      if (stop.stop_requested()) {
        return 0;
      }
      if (item.path().extension() == kFileSuffix) {
        paths.push_back(item.path());
      }
    }
    // The same reads Recover makes: the inode and the header block.
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> read{0};
    const auto work = [&] {
      for (std::size_t i = next++; i < paths.size() && !stop.stop_requested();
           i = next++) {
        std::error_code file_error;
        (void)std::filesystem::file_size(paths[i], file_error);
        FileHeader header{};
        std::ifstream in(paths[i], std::ios::binary);
        if (in.read(reinterpret_cast<char*>(&header), sizeof(header))) {
          ++read;
        }
      }
    };
    const std::size_t workers = std::clamp<std::size_t>(
        (paths.size() + kRecoverPerThread - 1) / kRecoverPerThread, 1,
        std::max<std::size_t>(threads, 1));
    std::vector<std::jthread> pool;
    for (std::size_t t = 1; t < workers; ++t) {
      pool.emplace_back(work);
    }
    work();
    pool.clear();
    return read.load();
  } catch (...) {
    // Only a hint for the page cache: Recover reports real failures.
    return 0;
  }
}

void TpPeerStore::Recover() {
  std::error_code error;
  std::filesystem::create_directories(options_.disk_directory, error);
  if (error) {
    throw std::runtime_error("cannot create TP peer store directory " +
                             options_.disk_directory.string() + ": " +
                             error.message());
  }
  // The file index first: which keys rank 0's files still refer to.
  const auto index_path = options_.disk_directory / kIndexName;
  std::size_t records = 0;
  {
    std::ifstream in(index_path, std::ios::binary);
    std::error_code size_error;
    const auto index_bytes = std::filesystem::file_size(index_path, size_error);
    std::uint64_t offset = 0;
    for (;;) {
      std::array<char, 2> head{};
      TpDiskFile file;
      std::uint32_t count = 0;
      if (!in.read(head.data(), 2) ||
          !in.read(reinterpret_cast<char*>(file.second.data()),
                   file.second.size()) ||
          !in.read(reinterpret_cast<char*>(&count), sizeof(count)) ||
          count > kMaxIndexKeys || size_error ||
          offset + IndexRecordBytes(count) > index_bytes) {
        break;  // a torn or corrupt count allocates nothing
      }
      offset += IndexRecordBytes(count);
      std::vector<std::uint64_t> keys(count);
      std::uint64_t checksum = 0;
      if (!in.read(
              reinterpret_cast<char*>(keys.data()),
              static_cast<std::streamsize>(count * sizeof(std::uint64_t))) ||
          !in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum))) {
        break;
      }
      file.first = head[1] != 0;
      const auto record = IndexRecord(head[0], file, keys);
      std::uint64_t expected = 0;
      std::memcpy(&expected, record.data() + record.size() - sizeof(expected),
                  sizeof(expected));
      // A torn tail ends the index.
      if (expected != checksum || (head[0] != 'P' && head[0] != 'R')) {
        break;
      }
      ++records;
      if (head[0] == 'P') {
        files_[file] = std::move(keys);
      } else {
        files_.erase(file);
      }
    }
  }
  std::unordered_map<std::uint64_t, std::uint32_t> referred;
  for (const auto& [file, keys] : files_) {
    live_index_bytes_ += IndexRecordBytes(keys.size());
    for (const auto key : keys) {
      ++referred[key];
    }
  }
  // Then the halves those keys name; any other file is unreferenced. A full
  // disk tier holds one file per half (a hundred thousand or more), and
  // rank 0's first request waits for this scan, so the header reads run on
  // several threads: on a cold page cache each one is a separate device read.
  struct Found {
    std::uint64_t key;
    Entry entry;
    std::filesystem::file_time_type time;
  };
  std::vector<std::filesystem::path> paths;
  std::size_t discarded = 0;
  for (const auto& item :
       std::filesystem::directory_iterator(options_.disk_directory, error)) {
    const auto& path = item.path();
    if (path.filename() == kIndexName || path.filename() == kLockName) {
      continue;
    }
    paths.push_back(path);
  }
  std::vector<std::optional<Found>> scanned(paths.size());
  const auto scan = [&](std::size_t i) {
    const auto& path = paths[i];
    std::error_code file_error;
    FileHeader header{};
    bool valid = false;
    if (path.extension() == kFileSuffix &&
        std::filesystem::is_regular_file(path, file_error)) {
      std::ifstream in(path, std::ios::binary);
      in.read(reinterpret_cast<char*>(&header), sizeof(header));
      valid = static_cast<bool>(in) && header.magic == kFileMagic &&
              header.version == kFileVersion && header.key != 0 &&
              header.rows != 0 && header.bytes % header.rows == 0 &&
              std::filesystem::file_size(path, file_error) ==
                  sizeof(header) + header.bytes &&
              !file_error && path.stem() == Hex(header.key) &&
              referred.contains(header.key);
    }
    if (!valid) {
      std::filesystem::remove(path, file_error);
      return;
    }
    const auto time = std::filesystem::last_write_time(path, file_error);
    scanned[i] = Found{header.key,
                       Entry{.component = header.component,
                             .is_private = header.is_private != 0,
                             .rows = header.rows,
                             .bytes = header.bytes,
                             .on_disk = true,
                             .released = true,
                             .files = referred.at(header.key)},
                       time};
  };
  {
    const std::size_t workers = std::min<std::size_t>(
        kRecoverThreads,
        (paths.size() + kRecoverPerThread - 1) / kRecoverPerThread);
    std::atomic<std::size_t> next{0};
    std::mutex failure_mutex;
    std::exception_ptr failure;
    const auto work = [&] {
      try {
        for (std::size_t i = next++; i < paths.size(); i = next++) {
          scan(i);
        }
      } catch (...) {
        next = paths.size();
        const std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure) {
          failure = std::current_exception();
        }
      }
    };
    {
      // Joined on every exit, also when a later thread fails to start.
      std::vector<std::jthread> threads;
      for (std::size_t t = 1; t < workers; ++t) {
        threads.emplace_back(work);
      }
      work();
    }
    if (failure) {
      std::rethrow_exception(failure);
    }
  }
  std::vector<Found> found;
  found.reserve(paths.size());
  for (auto& item : scanned) {
    if (item) {
      found.push_back(std::move(*item));
    } else {
      ++discarded;
    }
  }
  std::ranges::sort(found, {}, &Found::time);
  // A smaller disk bound than the last run's: the oldest halves go.
  std::uint64_t total = 0;
  for (const auto& item : found) {
    total += item.entry.bytes;
  }
  std::size_t over = 0;
  while (over < found.size() && total > options_.disk_bytes) {
    total -= found[over].entry.bytes;
    std::filesystem::remove(PathOf(found[over].key), error);
    ++over;
  }
  discarded += over;
  found.erase(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(over));
  for (auto& item : found) {
    item.entry.used = ++tick_;
    disk_bytes_ += item.entry.bytes;
    entries_.emplace(item.key, std::move(item.entry));
  }
  // Rewrite the index whole, then append to it.
  std::string index_error;
  if (!RewriteIndex(IndexSnapshotLocked(), &index_error)) {
    throw std::runtime_error("cannot write TP peer store index " +
                             index_path.string() + ": " + index_error);
  }
  server::Logger::Info("tp", "event=tp_peer_store_recovered entries=" +
                                 std::to_string(entries_.size()) +
                                 " bytes=" + std::to_string(disk_bytes_) +
                                 " files=" + std::to_string(files_.size()) +
                                 " records=" + std::to_string(records) +
                                 " discarded=" + std::to_string(discarded));
}

TpPeerStore::Stats TpPeerStore::Snapshot() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  Stats stats = counters_;
  for (const auto& [key, entry] : entries_) {
    if (entry.ram != nullptr) {
      ++stats.ram_entries;
    }
    if (entry.on_disk) {
      ++stats.disk_entries;
    }
  }
  stats.ram_bytes = ram_bytes_;
  stats.disk_bytes = disk_bytes_;
  stats.files = files_.size();
  stats.queued_writes = writes_.size();
  for (const auto& [key, bytes] : writes_) {
    stats.queued_write_bytes += bytes;
  }
  return stats;
}

}  // namespace gufo::cache

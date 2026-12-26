#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_NGRAM_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_NGRAM_HPP_

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/storage_medium.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp {

/// Newest-first tail of the previous tokens of one sequence, the complete
/// hash state of the PLE window. Copying it snapshots the state.
struct NgramHistory {
  static constexpr std::int32_t kNone = -1;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> prev{kNone, kNone};

  void Reset() noexcept { prev.fill(kNone); }
  bool operator==(const NgramHistory&) const = default;
};

/// Computes the table rows every token gathers: `ple_heads` rows per token,
/// head-major, exactly as the reference hashes them. An EOS anywhere in the
/// window cuts every older token; a missing predecessor also reads as EOS.
/// `history` is advanced past `tokens`.
void HashNgramRows(const Config& config, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows);

/// Rows a sequence gathered. Every row is a deduplicated copy of another row
/// in the same gather, a row-cache hit or a read from the shard file, so
/// rows == dedup_rows + cache_hits + disk_reads once its gathers complete.
/// `disk_reads` counts file reads, which the OS page cache may serve.
struct NgramTotals {
  std::uint64_t rows{0};
  std::uint64_t dedup_rows{0};
  std::uint64_t cache_hits{0};
  std::uint64_t disk_reads{0};
};

/// Per-sequence counters. Gathers and table readers update them concurrently.
class NgramCounters {
public:
  [[nodiscard]] NgramTotals Load() const noexcept {
    return {rows_.load(std::memory_order_relaxed),
            dedup_rows_.load(std::memory_order_relaxed),
            cache_hits_.load(std::memory_order_relaxed),
            disk_reads_.load(std::memory_order_relaxed)};
  }

private:
  friend class NgramTable;
  std::atomic<std::uint64_t> rows_{0};
  std::atomic<std::uint64_t> dedup_rows_{0};
  std::atomic<std::uint64_t> cache_hits_{0};
  std::atomic<std::uint64_t> disk_reads_{0};
};

/// The next `rows` rows of a gather belong to the sequence counted by
/// `counters`, which may be null.
struct NgramGatherOwner {
  std::size_t rows{0};
  NgramCounters* counters{nullptr};
};

/// Decodes the rows of an n-gram table in a format other than GGUF's (a
/// WeightSource's own encoding, such as EXL3's trellis rows): `src` holds
/// RowBytes() encoded bytes of table row `row`, `dst` receives RowDim()
/// floats. Called concurrently from the table's reader threads, so it must
/// be thread-safe and must not throw; the row cache keeps the encoded bytes.
using NgramRowDecoder =
    std::function<void(const std::uint8_t* src, std::uint32_t row, float* dst)>;

/// Reads RowBytes() encoded bytes of table row `row` from `file`, the
/// table's own handle, into `dst`, for rows that are not stored contiguously
/// (split or sharded across the file). Returns false on a failed read.
/// Called concurrently from the table's reader threads, so it must be
/// thread-safe and must not throw.
using NgramRowReader =
    std::function<bool(platform::PlatformFile file, std::uint32_t row,
                       std::uint8_t* dst, std::size_t row_bytes)>;

/// Median random-read latency at or above which a table's storage counts as
/// slow. Spinning disks take 4-15 ms per random 4 KiB read; SATA SSDs about
/// 0.1-0.3 ms and NVMe drives under 0.1 ms once awake, so a decode token's
/// few row reads cost one device round trip on flash and a large share of
/// the token on a disk.
inline constexpr std::chrono::microseconds kSlowNgramStorageLatency{2000};
/// Timed reads and time budget of the latency probe, run only when the OS
/// cannot say what holds the table: under 10 ms on flash, at most about
/// 250 ms on a disk.
inline constexpr std::size_t kNgramProbeReads = 32;
inline constexpr std::chrono::milliseconds kNgramProbeBudget{250};

/// What holds an n-gram table's rows.
struct NgramStorage {
  platform::FileStorage storage;
  /// The measured random-read latency; set only when the medium is unknown
  /// and the rows could be read past the OS cache.
  std::optional<platform::ReadLatency> probe;
};

/// Where a table's rows are served from, and why.
struct NgramPlacement {
  bool resident{false};
  /// "solid_state", "unknown_storage", "probe_fast", "rotational",
  /// "probe_slow", "env_forced", or "no_room" when residency cannot fit.
  std::string_view reason;
};

/// Result of parsing `GUFO_PLE_RESIDENT`.
/// Unset, empty or `"0"` selects default automatic placement; `"1"` requests
/// resident placement subject to the host headroom guard; any other value is
/// reported invalid and falls back to automatic placement.
enum class PleResidentSetting { kAuto, kForceResident, kInvalid };

/// Parses a `GUFO_PLE_RESIDENT` value string without reading the environment.
[[nodiscard]] PleResidentSetting ParsePleResidentEnv(
    const char* value) noexcept;

/// Reads `GUFO_PLE_RESIDENT` from the process environment.
[[nodiscard]] PleResidentSetting PleResidentFromEnv() noexcept;

/// Keeps the table resident when `force_resident` is set, or when its storage
/// is rotational or measured slow (median at or above `slow`), provided
/// `table_bytes` fit in `host_available` beyond `host_needed`, the memory the
/// host keeps free plus what the server's sessions still claim. Anything else
/// reads rows on demand, as on flash, where the page cache and the row cache
/// serve repeated rows.
[[nodiscard]] NgramPlacement ChooseNgramPlacement(
    const NgramStorage& storage, std::uint64_t table_bytes,
    std::uint64_t host_available, std::uint64_t host_needed,
    std::chrono::microseconds slow = kSlowNgramStorageLatency,
    bool force_resident = false) noexcept;

/// Reads n-gram embedding rows from the model file through the OS cache, with
/// a bounded cache of encoded rows; or, once resident, from a copy of every
/// row in memory, keeping no file handle.
/// Rows are dequantized to F32 and laid out [token][head][ple_head_dim].
class NgramTable {
public:
  ~NgramTable();
  NgramTable(const NgramTable&) = delete;
  NgramTable& operator=(const NgramTable&) = delete;

  /// Borrows the bound GGUF descriptor during Open; retains its own handle,
  /// unbuffered where the platform allows it and a buffered duplicate
  /// otherwise. `resident` reads every row into memory during Open and
  /// fails the Open when any row cannot be read; the table then serves its
  /// gathers from RAM and keeps no file handle.
  [[nodiscard]] static std::unique_ptr<NgramTable> Open(
      platform::PlatformFile file, std::uint64_t file_offset,
      std::uint64_t rows, std::uint32_t row_dim, core::GgmlType type,
      std::string* error_msg = nullptr, bool resident = false);
  /// The same reader over rows of `row_bytes` encoded bytes each, which
  /// `decoder` turns into row_dim floats. Rows lie contiguously from
  /// `file_offset` unless `read_row` is given; it then fetches each row, and
  /// `file_offset` only places the idle device warm-up read.
  [[nodiscard]] static std::unique_ptr<NgramTable> OpenEncoded(
      platform::PlatformFile file, std::uint64_t file_offset,
      std::uint64_t rows, std::uint32_t row_dim, std::size_t row_bytes,
      NgramRowDecoder decode, std::string* error_msg = nullptr,
      NgramRowReader read_row = {}, bool resident = false);

  /// Gathers `rows.size()` rows into `out` (rows.size() * row_dim floats).
  /// Duplicate ids are read once. Returns false on any failed read.
  [[nodiscard]] bool Read(std::span<const std::uint32_t> rows,
                          std::span<float> out);

  /// Prepare scratch before serving requests; does not read table rows.
  /// Only valid while no gather is outstanding.
  void ReserveGather(std::size_t rows);

  /// Starts a gather on the resident readers. The output must stay alive
  /// until WaitRead; only one gather may be outstanding on this table.
  /// `owners` partitions `rows` in order; empty leaves the gather uncounted.
  [[nodiscard]] bool StartRead(std::span<const std::uint32_t> rows,
                               std::span<float> out,
                               std::span<const NgramGatherOwner> owners = {});
  [[nodiscard]] bool WaitRead();

  /// The storage holding the rows; probes their read latency only when the
  /// OS does not say and the rows are contiguous (split rows have no single
  /// range to sample, so they stay unknown). Call before serving: the probe
  /// reads the device.
  [[nodiscard]] NgramStorage DescribeStorage() const;
  /// Reads every row into memory, then serves gathers from it with no file
  /// handle, row cache or device warm-up. Only valid before the first
  /// gather. On failure (a read error, no memory) the table keeps reading on
  /// demand and `error_msg` says why.
  [[nodiscard]] bool LoadResident(std::string* error_msg);
  [[nodiscard]] bool Resident() const noexcept { return resident_; }
  /// Encoded bytes of the whole table: the memory LoadResident takes.
  [[nodiscard]] std::uint64_t EncodedBytes() const noexcept;

  [[nodiscard]] std::uint32_t RowDim() const noexcept { return row_dim_; }
  [[nodiscard]] std::uint64_t Rows() const noexcept { return rows_; }
  [[nodiscard]] std::size_t RowBytes() const noexcept { return row_bytes_; }

private:
  NgramTable() = default;

  struct Job {
    std::uint32_t row;
    float* dst;
    NgramCounters* owner;
  };
  struct Copy {
    const float* src;
    float* dst;
  };
  // Reuse deduplication storage across gathers. Entries index the first
  // occurrence in the current input, so no row-cache state is retained here.
  std::vector<std::size_t> first_rows_;
  void DecodeRow(const std::uint8_t* src, float* dst, std::uint32_t row) const;
  [[nodiscard]] static std::unique_ptr<NgramTable> OpenRows(
      platform::PlatformFile file, std::uint64_t file_offset,
      std::uint64_t rows, std::uint32_t row_dim, std::size_t row_bytes,
      core::GgmlType type, NgramRowDecoder decode, NgramRowReader read_row,
      bool resident, std::string* error_msg);
  /// Reads every encoded row into `rows`.
  bool ReadAllRows(std::vector<std::uint8_t>& rows, std::string* error_msg);
  bool ReadCached(std::uint32_t row, float* dst);
  bool ReadOne(std::uint32_t row, float* dst, std::vector<std::uint8_t>& buf,
               NgramCounters* owner);
  void Worker();
  /// Reads one table page at a short interval while decode gathers arrive.
  void KeepWarm();

  struct CacheEntry {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::uint32_t row{0};
    bool valid{false};
  };
  std::unique_ptr<CacheEntry[]> cache_entries_;
  std::vector<std::uint8_t> cache_rows_;
  std::size_t cache_count_{0};
  /// Resident mode: every encoded row, indexed by row number. Set before the
  /// first gather and never cleared.
  bool resident_{false};
  std::vector<std::uint8_t> resident_rows_;

  platform::PlatformFile file_{platform::kInvalidFile};
  /// Direct I/O for KeepWarm, whose reads must reach the device.
  platform::PlatformFile warm_file_{platform::kInvalidFile};
  std::uint64_t base_offset_{0};
  std::uint64_t rows_{0};
  std::uint32_t row_dim_{0};
  std::size_t row_bytes_{0};
  core::GgmlType type_{core::GgmlType::kIQ4_NL};
  /// OpenEncoded's decoder; empty for GGUF rows.
  NgramRowDecoder decode_;
  /// OpenEncoded's row reader; empty for contiguous rows.
  NgramRowReader read_row_;

  // A small resident pool keeps decode-time reads from paying thread
  // creation; prefill batches fan out over the same workers.
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  std::vector<Job> jobs_;
  std::vector<Copy> copies_;
  std::size_t next_job_{0};
  std::size_t pending_{0};
  bool active_{false};
  bool failed_{false};
  bool stop_{false};
  std::thread warmer_;
  std::condition_variable warm_;
  std::chrono::steady_clock::time_point warm_until_{};
  bool warm_armed_{false};
  /// Set by LoadResident: the warmer exits and never rearms.
  bool warm_stop_{false};
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_NGRAM_HPP_

#include "src/families/qwen/qwen4exp_model/ngram.hpp"

#include "src/families/qwen/qwen4exp_model/ngram_remainder.hpp"

#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace gufo::models::qwen4exp {
namespace {

constexpr std::size_t kPage = 4096;
// Next-chunk prefetch hides later gathers behind the current transformer
// pass, but a prefill's first chunk waits for its own gather. Readers block
// in `pread`, so the pool sets that gather's queue depth.
constexpr std::size_t kWorkers = 128;
constexpr std::size_t kReadBatch = 8;
constexpr std::size_t kBatchJobs = 1024;
constexpr std::size_t kCacheBytes = 128 * 1024 * 1024;
// An idle SSD leaves its active power state: on a WD SN7100 a 4 KiB direct
// read took 0.15 ms up to 24 ms after the previous one and 0.95 ms from
// 33 ms on. A decode step is longer than that, so every token's gather paid
// the wake-up while the GPU had already finished the layers before the PLE
// (about 0.4 ms idle per token). While decode-sized gathers keep arriving,
// one page is read at this interval; the reads stop kWarmWindow after the
// last gather.
constexpr auto kWarmInterval = std::chrono::milliseconds(10);
constexpr auto kWarmWindow = std::chrono::milliseconds(250);
// A resident load reads contiguous rows in chunks this large and drops each
// chunk from the OS cache once copied, so the load never holds the table
// twice.
constexpr std::size_t kResidentChunk = 8 * 1024 * 1024;

#if defined(__GNUC__) && defined(__x86_64__)
// bf16 -> f32 is a 16-bit shift of the raw bits, so the widening needs no
// float conversions: zero-extend, shift, reinterpret each 16-lane group.
__attribute__((target("avx512f"))) void DecodeBf16Avx512(
    const std::uint8_t* src, float* dst, std::uint32_t dim) noexcept {
  std::uint32_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512i bits = _mm512_cvtepu16_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i)));
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16)));
  }
  if (i < dim) {
    for (; i < dim; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(dst + i, &f, sizeof(float));
    }
  }
}

#endif

}  // namespace

void HashNgramRows(const Config& c, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows) {
  const std::uint32_t n = c.ple_ngram_size;
  const std::int64_t eos = c.ple_eos_token;
  std::array<std::uint64_t, Config::kMaxPleNgram> ctx{};
#if defined(__SIZEOF_INT128__)
  // Cache by divisor value, so mutation or address reuse of Config is safe.
  thread_local std::array<detail::HeadRemainder, Config::kMaxPleHeads>
      remainders;
  for (std::uint32_t h = 0; h < c.ple_heads; ++h)
    remainders[h].SetDivisor(c.ple_head_vocab[h]);
#endif
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    // The token's own EOS does not cut its context, only an older one does.
    ctx[0] = static_cast<std::uint64_t>(tokens[i]);
    bool cut = false;
    for (std::uint32_t s = 1; s < n; ++s) {
      const std::int32_t t = cut ? NgramHistory::kNone : history.prev[s - 1];
      cut = cut || t < 0 || t == eos;
      ctx[s] = static_cast<std::uint64_t>(cut ? eos : t);
    }
    std::uint32_t* out = rows.data() + i * c.ple_heads;
    for (std::uint32_t order = 2; order <= n; ++order) {
      std::uint64_t mixed = ctx[0] * c.ple_multipliers[0];
      for (std::uint32_t j = 1; j < order; ++j) {
        mixed ^= ctx[j] * c.ple_multipliers[j];
      }
      const std::uint32_t base = (order - 2) * c.ple_heads_per_ngram;
      for (std::uint32_t g = 0; g < c.ple_heads_per_ngram; ++g) {
        const std::uint32_t h = base + g;
#if defined(__SIZEOF_INT128__)
        out[h] = remainders[h](mixed) + c.ple_head_offsets[h];
#else
        out[h] = static_cast<std::uint32_t>(mixed % c.ple_head_vocab[h]) +
                 c.ple_head_offsets[h];
#endif
      }
    }
    for (std::size_t s = history.prev.size(); s-- > 1;) {
      history.prev[s] = history.prev[s - 1];
    }
    history.prev[0] = tokens[i];
  }
}

NgramTable::~NgramTable() {
  (void)WaitRead();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  warm_.notify_all();
  for (auto& w : workers_) {
    w.join();
  }
  if (warmer_.joinable()) {
    warmer_.join();
  }
  if (file_ != platform::kInvalidFile) {
    platform::CloseFile(file_);
  }
  if (warm_file_ != platform::kInvalidFile) {
    platform::CloseFile(warm_file_);
  }
#if defined(__linux__)
  if (resident_mmap_ != nullptr) {
    ::munmap(resident_mmap_, resident_mmap_bytes_);
    resident_mmap_ = nullptr;
    resident_mmap_bytes_ = 0;
  }
#endif
}

std::unique_ptr<NgramTable> NgramTable::Open(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::GgmlType type, std::string* error_msg,
    bool resident) {
  const bool blocked =
      type == core::GgmlType::kIQ4_NL || type == core::GgmlType::kQ8_0;
  const std::size_t block = blocked ? 32 : 1;
  const std::size_t block_bytes = type == core::GgmlType::kIQ4_NL ? 18
                                  : type == core::GgmlType::kQ8_0 ? 34
                                                                  : 2;
  if ((!blocked && type != core::GgmlType::kBF16) || row_dim == 0 ||
      row_dim % block != 0) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported n-gram table format";
    }
    return nullptr;
  }
  return OpenRows(file, file_offset, rows, row_dim,
                  row_dim / block * block_bytes, type, {}, {}, resident,
                  error_msg);
}

std::unique_ptr<NgramTable> NgramTable::OpenEncoded(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, std::size_t row_bytes, NgramRowDecoder decode,
    std::string* error_msg, NgramRowReader read_row, bool resident) {
  if (!decode || row_dim == 0 || row_bytes == 0 ||
      (!resident && row_bytes > kCacheBytes)) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported encoded n-gram table";
    }
    return nullptr;
  }
  return OpenRows(file, file_offset, rows, row_dim, row_bytes,
                  core::GgmlType::kI32, std::move(decode), std::move(read_row),
                  resident, error_msg);
}

std::unique_ptr<NgramTable> NgramTable::OpenRows(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, std::size_t row_bytes, core::GgmlType type,
    NgramRowDecoder decode, NgramRowReader read_row, bool resident,
    std::string* error_msg) {
  std::unique_ptr<NgramTable> t(new NgramTable());
  t->type_ = type;
  t->row_dim_ = row_dim;
  t->row_bytes_ = row_bytes;
  // Set before the resident load, which reads split rows through read_row.
  t->decode_ = std::move(decode);
  t->read_row_ = std::move(read_row);
  if (!resident) {
    t->cache_count_ = std::bit_floor(kCacheBytes / t->row_bytes_);
    t->cache_entries_ = std::make_unique<CacheEntry[]>(t->cache_count_);
    t->cache_rows_.resize(t->cache_count_ * t->row_bytes_);
  }
  t->rows_ = rows;
  t->base_offset_ = file_offset;
  // Rows read through the OS cache, so rows earlier prompts read cost no
  // disk read; the cached pages stay reclaimable. Failing that, rows read
  // through a duplicate: the table always owns the handle it closes.
  t->file_ = platform::ReopenCachedRandomReadFile(file);
  if (!platform::FileValid(t->file_)) {
    t->file_ = platform::DuplicateFile(file);
  }
  if (t->file_ == platform::kInvalidFile) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open bound n-gram table";
    }
    return nullptr;
  }
  for (std::size_t i = 0; i < kWorkers; ++i) {
    t->workers_.emplace_back([raw = t.get()] { raw->Worker(); });
  }
  if (resident) {
    // Every later gather decodes from memory; the table needs no row cache
    // and no device warm-up.
    if (!t->LoadResident(error_msg)) {
      return nullptr;
    }
    return t;
  }
  // Only a direct-I/O handle (Linux) has a device wake-up for KeepWarm to
  // hide; elsewhere rows keep their cached reads and no warmer runs.
  bool direct = false;
  t->warm_file_ = platform::ReopenRandomReadFile(file, direct);
  if (!direct && platform::FileValid(t->warm_file_)) {
    platform::CloseFile(t->warm_file_);
    t->warm_file_ = platform::kInvalidFile;
  }
  if (platform::FileValid(t->warm_file_)) {
    t->warmer_ = std::thread([raw = t.get()] { raw->KeepWarm(); });
  }
  return t;
}

NgramPlacement ChooseNgramPlacement(const NgramStorage& storage,
                                    std::uint64_t table_bytes,
                                    std::uint64_t host_available,
                                    std::uint64_t host_needed,
                                    std::chrono::microseconds slow) noexcept {
  std::string_view slow_reason;
  switch (storage.storage.medium) {
    case platform::StorageMedium::kSolidState:
      return {false, "solid_state"};
    case platform::StorageMedium::kRotational:
      slow_reason = "rotational";
      break;
    case platform::StorageMedium::kUnknown:
      if (!storage.probe.has_value())
        return {false, "unknown_storage"};
      if (storage.probe->median < slow)
        return {false, "probe_fast"};
      slow_reason = "probe_slow";
      break;
  }
  if (host_available < host_needed ||
      host_available - host_needed < table_bytes)
    return {false, "no_room"};
  return {true, slow_reason};
}

std::uint64_t NgramTable::EncodedBytes() const noexcept {
  if (row_bytes_ != 0 &&
      rows_ > std::numeric_limits<std::uint64_t>::max() / row_bytes_)
    return std::numeric_limits<std::uint64_t>::max();
  return rows_ * row_bytes_;
}

NgramStorage NgramTable::DescribeStorage() const {
  NgramStorage out;
  if (!platform::FileValid(file_))
    return out;
  out.storage = platform::DescribeFileStorage(file_);
  // Split rows have no single range to sample.
  if (out.storage.medium == platform::StorageMedium::kUnknown && !read_row_)
    out.probe =
        platform::ProbeRandomReadLatency(file_, base_offset_, EncodedBytes(),
                                         kNgramProbeReads, kNgramProbeBudget);
  return out;
}

bool NgramTable::ReadAllRows(std::vector<std::uint8_t>& rows,
                             std::string* error_msg) {
  const auto fail = [error_msg](const char* why) {
    if (error_msg != nullptr) {
      *error_msg = why;
    }
    return false;
  };
  const std::uint64_t bytes = EncodedBytes();
  if (bytes > std::numeric_limits<std::size_t>::max() ||
      rows_ > std::numeric_limits<std::uint32_t>::max()) {
    return fail("the n-gram table exceeds the address space");
  }
  const auto total = static_cast<std::size_t>(bytes);
  try {
    rows.resize(total);
  } catch (const std::bad_alloc&) {
    return fail("cannot allocate the resident n-gram table");
  }
  if (read_row_) {
    // Rows split or sharded across the file: fetch each through the
    // source's own reader.
    for (std::uint64_t row = 0; row < rows_; ++row) {
      if (!read_row_(file_, static_cast<std::uint32_t>(row),
                     rows.data() + static_cast<std::size_t>(row) * row_bytes_,
                     row_bytes_)) {
        return fail("cannot read the n-gram table into memory");
      }
    }
    return true;
  }
  std::size_t got = 0;
  std::size_t dropped = 0;
  std::error_code ec;
  while (got < total) {
    const std::size_t want = std::min(kResidentChunk, total - got);
    const std::size_t n = platform::ReadAt(file_, base_offset_ + got,
                                           rows.data() + got, want, ec);
    if (n == 0 && ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      return fail("cannot read the n-gram table into memory");
    }
    got += n;
    if (got - dropped >= kResidentChunk || got == total) {
      platform::Advise(file_, platform::AdviseHint::kDontNeed,
                       base_offset_ + dropped, got - dropped);
      dropped = got;
    }
  }
  return true;
}

bool NgramTable::LoadResident(std::string* error_msg) {
  if (resident_) {
    return true;
  }
  void* mapped_base = nullptr;
  std::size_t mapped_bytes = 0;
  const std::uint8_t* mapped_data = nullptr;
  std::vector<std::uint8_t> rows;
#if defined(__linux__)
  // For contiguous tables on Linux, map read-only MAP_SHARED so multiple TP
  // ranks share a single physical copy in the OS page cache instead of
  // duplicating the multi-gigabyte Engram table across processes.
  if (!read_row_ && platform::FileValid(file_)) {
    const std::uint64_t bytes = EncodedBytes();
    struct stat st{};
    const bool file_covers_table =
        bytes > 0 && bytes <= std::numeric_limits<std::size_t>::max() &&
        ::fstat(file_, &st) == 0 && st.st_size >= 0 &&
        base_offset_ <= static_cast<std::uint64_t>(st.st_size) &&
        bytes <= static_cast<std::uint64_t>(st.st_size) - base_offset_;
    if (file_covers_table) {
      const long ps = ::sysconf(_SC_PAGESIZE);
      const std::size_t page_size =
          ps > 0 ? static_cast<std::size_t>(ps) : 4096;
      const std::uint64_t aligned_off =
          base_offset_ & ~static_cast<std::uint64_t>(page_size - 1);
      const std::size_t delta =
          static_cast<std::size_t>(base_offset_ - aligned_off);
      const std::size_t map_len = static_cast<std::size_t>(bytes) + delta;
      void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, file_,
                       static_cast<off_t>(aligned_off));
      if (p != MAP_FAILED) {
        (void)::madvise(p, map_len, MADV_WILLNEED);
        const auto* ptr = static_cast<const volatile std::uint8_t*>(p);
        constexpr std::size_t kChunk = std::size_t{8} << 20;
        std::atomic<std::size_t> next_off{0};
        const unsigned nthreads = std::min<unsigned>(
            8U, std::max<unsigned>(1U, std::thread::hardware_concurrency()));
        std::vector<std::thread> touchers;
        touchers.reserve(nthreads);
        for (unsigned ti = 0; ti < nthreads; ++ti) {
          touchers.emplace_back([&] {
            std::uint8_t sink = 0;
            for (;;) {
              const std::size_t start =
                  next_off.fetch_add(kChunk, std::memory_order_relaxed);
              if (start >= map_len) {
                break;
              }
              const std::size_t end = std::min(map_len, start + kChunk);
              for (std::size_t off = start; off < end; off += page_size) {
                sink ^= ptr[off];
              }
            }
            (void)sink;
          });
        }
        for (auto& th : touchers) {
          th.join();
        }
        mapped_base = p;
        mapped_bytes = map_len;
        mapped_data = static_cast<const std::uint8_t*>(p) + delta;
      }
    }
  }
#endif
  if (mapped_data == nullptr) {
    if (!ReadAllRows(rows, error_msg)) {
      return false;
    }
  }
  platform::PlatformFile file = platform::kInvalidFile;
  platform::PlatformFile warm_file = platform::kInvalidFile;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_) {
#if defined(__linux__)
      if (mapped_base != nullptr) {
        ::munmap(mapped_base, mapped_bytes);
      }
#endif
      if (error_msg != nullptr) {
        *error_msg = "cannot load an n-gram table with a gather outstanding";
      }
      return false;
    }
    if (mapped_data != nullptr) {
      resident_mmap_ = mapped_base;
      resident_mmap_bytes_ = mapped_bytes;
      resident_data_ = mapped_data;
    } else {
      resident_rows_ = std::move(rows);
      resident_data_ = resident_rows_.data();
    }
    resident_ = true;
    warm_stop_ = true;
    warm_armed_ = false;
    // StartRead reads the handles and the row cache under the lock; a
    // resident table never touches them again.
    file = std::exchange(file_, platform::kInvalidFile);
    warm_file = std::exchange(warm_file_, platform::kInvalidFile);
    cache_count_ = 0;
    cache_entries_.reset();
    cache_rows_ = {};
  }
  warm_.notify_all();
  // The warmer reads its handle outside the lock: close it once it exits.
  if (warmer_.joinable()) {
    warmer_.join();
  }
  if (platform::FileValid(warm_file)) {
    platform::CloseFile(warm_file);
  }
  platform::CloseFile(file);
  return true;
}

void NgramTable::DecodeRow(const std::uint8_t* src, float* dst,
                           std::uint32_t row) const {
  if (decode_) {
    decode_(src, row, dst);
    return;
  }
  if (type_ == core::GgmlType::kIQ4_NL) {
    gufo::quant::DequantizeIQ4_NL(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kQ8_0) {
    gufo::quant::DequantizeQ8_0(src, dst, row_dim_);
  } else {
#if defined(__GNUC__) && defined(__x86_64__)
    static const bool has_avx512f = __builtin_cpu_supports("avx512f");
    if (has_avx512f) {
      DecodeBf16Avx512(src, dst, row_dim_);
      return;
    }
#endif
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(dst + i, &f, sizeof(float));
    }
  }
}

bool NgramTable::ReadCached(std::uint32_t row, float* dst) {
  if (resident_) {
    if (row >= rows_) {
      return false;
    }
    DecodeRow(resident_data_ + static_cast<std::size_t>(row) * row_bytes_, dst,
              row);
    return true;
  }
  if (cache_count_ == 0) {
    return false;
  }
  const std::size_t slot = (row * 2654435761U) & (cache_count_ - 1);
  CacheEntry& entry = cache_entries_[slot];
  if (entry.busy.test_and_set(std::memory_order_acquire)) {
    return false;
  }
  const bool hit = entry.valid && entry.row == row;
  if (hit) {
    DecodeRow(cache_rows_.data() + slot * row_bytes_, dst, row);
  }
  entry.busy.clear(std::memory_order_release);
  return hit;
}

bool NgramTable::ReadOne(std::uint32_t row, float* dst,
                         std::vector<std::uint8_t>& buf, NgramCounters* owner) {
  if (row >= rows_) {
    return false;
  }
  if (ReadCached(row, dst)) {
    if (owner != nullptr)
      owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  if (buf.size() < row_bytes_) {
    buf.resize(row_bytes_);
  }
  auto* base = buf.data();
  const std::size_t slot =
      cache_count_ != 0 ? (row * 2654435761U) & (cache_count_ - 1) : 0;
  CacheEntry* entry = cache_count_ != 0 ? &cache_entries_[slot] : nullptr;
  std::uint8_t* cached =
      entry != nullptr ? cache_rows_.data() + slot * row_bytes_ : nullptr;
  if (read_row_) {
    if (!read_row_(file_, row, base, row_bytes_)) {
      return false;
    }
  } else {
    const std::uint64_t offset = base_offset_ + row * row_bytes_;
    std::size_t got = 0;
    std::error_code ec;
    while (got < row_bytes_) {
      const std::size_t n = platform::ReadAt(file_, offset + got, base + got,
                                             row_bytes_ - got, ec);
      if (n == 0 && ec == std::errc::interrupted) {
        continue;
      }
      if (n == 0) {
        return false;
      }
      got += n;
    }
  }
  if (owner != nullptr)
    owner->disk_reads_.fetch_add(1, std::memory_order_relaxed);
  // Cache only a complete row, still in its original quantized format.
  // A busy slot is skipped; readers never wait for another row's I/O.
  if (entry != nullptr &&
      !entry->busy.test_and_set(std::memory_order_acquire)) {
    std::memcpy(cached, base, row_bytes_);
    entry->row = row;
    entry->valid = true;
    entry->busy.clear(std::memory_order_release);
  }
  DecodeRow(base, dst, row);
  return true;
}

void NgramTable::Worker() {
  std::vector<std::uint8_t> buf;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock,
               [&] { return stop_ || (active_ && next_job_ < jobs_.size()); });
    if (stop_) {
      return;
    }
    // Large gathers amortize the queue lock. Small gathers keep one read
    // per worker, so decode does not serialize its few rows into a batch.
    std::array<Job, kReadBatch> batch;
    const std::size_t count = std::min(
        jobs_.size() >= kBatchJobs ? kReadBatch : 1, jobs_.size() - next_job_);
    std::copy_n(jobs_.data() + next_job_, count, batch.data());
    next_job_ += count;
    lock.unlock();
    bool ok = true;
    for (std::size_t i = 0; i < count; ++i) {
      ok = ReadOne(batch[i].row, batch[i].dst, buf, batch[i].owner) && ok;
    }
    lock.lock();
    failed_ = failed_ || !ok;
    pending_ -= count;
    if (pending_ == 0) {
      done_.notify_all();
    }
  }
}

void NgramTable::KeepWarm() {
  std::vector<std::uint8_t> buf(2 * kPage);
  auto* page =
      buf.data() +
      (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage) % kPage;
  const std::uint64_t offset = base_offset_ & ~(kPage - 1);
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    warm_.wait(lock, [&] { return stop_ || warm_stop_ || warm_armed_; });
    while (!stop_ && !warm_stop_ && warm_armed_) {
      if (warm_.wait_for(lock, kWarmInterval,
                         [&] { return stop_ || warm_stop_; }))
        break;
      if (std::chrono::steady_clock::now() >= warm_until_) {
        warm_armed_ = false;
        break;
      }
      // A gather in flight already keeps the device busy.
      if (active_ && pending_ != 0)
        continue;
      lock.unlock();
      std::error_code ec;
      (void)platform::ReadAt(warm_file_, offset, page, kPage, ec);
      lock.lock();
    }
    if (stop_ || warm_stop_)
      return;
  }
}

bool NgramTable::Read(std::span<const std::uint32_t> rows,
                      std::span<float> out) {
  return StartRead(rows, out) && WaitRead();
}

void NgramTable::ReserveGather(std::size_t rows) {
  const std::lock_guard lock(mutex_);
  if (active_)
    throw std::logic_error("cannot reserve an outstanding n-gram gather");
  if (rows > std::numeric_limits<std::size_t>::max() / 4)
    throw std::length_error("n-gram gather is too large");
  const auto capacity = std::bit_ceil(std::max<std::size_t>(2, rows * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  // Touch the reserved pages too: later, larger prefills should not fault
  // their scratch while cache backing is being populated.
  jobs_.resize(rows);
  jobs_.clear();
  copies_.resize(rows);
  copies_.clear();
}

bool NgramTable::StartRead(std::span<const std::uint32_t> rows,
                           std::span<float> out,
                           std::span<const NgramGatherOwner> owners) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t owned = 0;
  for (const auto& owner : owners)
    owned += owner.rows;
  if (active_ || rows.size() > out.size() / row_dim_ ||
      rows.size() > std::numeric_limits<std::size_t>::max() / 4 ||
      (!owners.empty() && owned != rows.size()) ||
      std::any_of(rows.begin(), rows.end(),
                  [this](std::uint32_t row) { return row >= rows_; })) {
    return false;
  }
  for (const auto& owner : owners) {
    if (owner.counters != nullptr)
      owner.counters->rows_.fetch_add(owner.rows, std::memory_order_relaxed);
  }
  // A node-based map allocates on every gather. Those allocations can wait
  // behind background cache page registration before any GPU work is queued.
  // Keep a flat table at most half full and clear only this gather's size;
  // decode after a large prefill must not scan the whole retained capacity.
  constexpr auto empty = std::numeric_limits<std::size_t>::max();
  const auto capacity =
      std::bit_ceil(std::max<std::size_t>(2, rows.size() * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  auto first = std::span(first_rows_).first(capacity);
  std::ranges::fill(first, empty);
  jobs_.clear();
  copies_.clear();
  jobs_.reserve(rows.size());
  copies_.reserve(rows.size());
  auto owner = owners.begin();
  std::size_t owner_end = owner != owners.end() ? owner->rows : rows.size();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    while (i == owner_end) {
      ++owner;
      owner_end += owner->rows;
    }
    NgramCounters* const counters =
        owner != owners.end() ? owner->counters : nullptr;
    const auto hash = std::uint64_t{rows[i]} * 0x9e3779b97f4a7c15ULL;
    auto slot = static_cast<std::size_t>(hash ^ (hash >> 32)) & (capacity - 1);
    while (first[slot] != empty && rows[first[slot]] != rows[i])
      slot = (slot + 1) & (capacity - 1);
    if (first[slot] == empty) {
      first[slot] = i;
      jobs_.push_back({rows[i], out.data() + i * row_dim_, counters});
    } else {
      copies_.push_back(
          {out.data() + first[slot] * row_dim_, out.data() + i * row_dim_});
      if (counters != nullptr)
        counters->dedup_rows_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (jobs_.size() >= kBatchJobs) {
    std::sort(jobs_.begin(), jobs_.end(),
              [](const Job& a, const Job& b) { return a.row < b.row; });
  } else {
    // Small cached gathers avoid waking the I/O pool for every decode
    // token. Large prefills still parallelize their row conversions.
    std::erase_if(jobs_, [this](const Job& job) {
      if (!ReadCached(job.row, job.dst))
        return false;
      if (job.owner != nullptr)
        job.owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    });
  }
  next_job_ = 0;
  pending_ = jobs_.size();
  failed_ = false;
  active_ = true;
  if (platform::FileValid(warm_file_) && rows.size() < kBatchJobs) {
    warm_until_ = std::chrono::steady_clock::now() + kWarmWindow;
    if (!warm_armed_) {
      warm_armed_ = true;
      warm_.notify_one();
    }
  }
  // A decode gather has a handful of reads: wake one reader per read, not
  // the whole pool. Readers keep taking jobs until the queue is empty.
  if (pending_ >= workers_.size()) {
    wake_.notify_all();
  } else {
    for (std::size_t i = 0; i < pending_; ++i)
      wake_.notify_one();
  }
  return true;
}

bool NgramTable::WaitRead() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!active_) {
    return false;
  }
  done_.wait(lock, [&] { return pending_ == 0; });
  if (!failed_) {
    for (const Copy& copy : copies_) {
      std::copy_n(copy.src, row_dim_, copy.dst);
    }
  }
  jobs_.clear();
  copies_.clear();
  active_ = false;
  return !failed_;
}

}  // namespace gufo::models::qwen4exp

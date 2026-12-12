#include "src/runtime/hip/scratch_arena.hpp"

#include <algorithm>

#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace gufo::mem {
namespace {

void SetError(std::string* error, std::string message) {
  if (error)
    *error = std::move(message);
}

[[nodiscard]] std::size_t Pages(std::size_t bytes) {
  return (bytes + ScratchArena::kPage - 1) / ScratchArena::kPage;
}

}  // namespace

std::unique_ptr<ScratchArena> ScratchArena::Reserve(std::size_t capacity,
                                                    std::string* error) {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  // Demand mapping is on exactly where the state pool is: the same
  // allocation properties, and device pages that are host RAM.
  const auto pool = PagePool::ForDevice(device);
  if (!pool || capacity == 0)
    return nullptr;
  std::unique_ptr<ScratchArena> arena(new ScratchArena());
  arena->prop_ = pool->prop();
  arena->access_ = pool->access();
  arena->capacity_ = Pages(capacity) * kPage;
  std::uint64_t freed_at = 0;
  void* const base = ReserveAddresses(arena->capacity_, &freed_at);
  if (base == nullptr) {
    SetError(error, "scratch address reservation failed");
    return nullptr;
  }
  // The addresses may have had another owner's pages, which the device
  // reaches until a barrier: the first pages mapped here settle first.
  arena->released_at_ = freed_at;
  arena->base_ = static_cast<std::uint8_t*>(base);
  arena->resident_.assign(arena->capacity_ / kPage, false);
  return arena;
}

ScratchArena::~ScratchArena() {
  if (base_ == nullptr)
    return;
  ReleaseTransient();
  FinishRelease();
  for (const Run& run : resident_runs_)
    UnmapRun(run);
  // After the unmaps, as in ReleaseTransient().
  FreeAddresses(base_, capacity_,
                resident_runs_.empty() ? released_at_ : RemapBarrier::Stamp());
}

bool ScratchArena::MapRun(std::size_t first, std::size_t pages, Run* run,
                          std::string* error) {
  const std::size_t bytes = pages * kPage;
  if (hipMemCreate(&run->handle, bytes, &prop_, 0) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "scratch page allocation failed");
    return false;
  }
  void* at = base_ + first * kPage;
  if (hipMemMap(at, bytes, 0, run->handle, 0) != hipSuccess) {
    (void)hipGetLastError();
    (void)hipMemRelease(run->handle);
    SetError(error, "scratch page map failed");
    return false;
  }
  if (hipMemSetAccess(at, bytes, &access_, 1) != hipSuccess) {
    (void)hipGetLastError();
    (void)hipMemUnmap(at, bytes);
    (void)hipMemRelease(run->handle);
    SetError(error, "scratch page access failed");
    return false;
  }
  run->first = first;
  run->pages = pages;
  return true;
}

void ScratchArena::UnmapRun(const Run& run) noexcept {
  (void)hipMemUnmap(base_ + run.first * kPage, run.pages * kPage);
  (void)hipMemRelease(run.handle);
  (void)hipGetLastError();
}

void* ScratchArena::Take(std::size_t bytes, std::size_t resident,
                         std::string* error) {
  const std::size_t pages = Pages(std::max<std::size_t>(bytes, 1));
  if (transient_mapped_ || pages > resident_.size() - used_pages_) {
    SetError(error, "scratch arena exhausted");
    return nullptr;
  }
  void* pointer = base_ + used_pages_ * kPage;
  used_pages_ += pages;
  if (resident != 0 &&
      !MapResident(pointer, std::min(resident, pages * kPage), error))
    return nullptr;
  return pointer;
}

bool ScratchArena::MapResident(const void* pointer, std::size_t bytes,
                               std::string* error) {
  const auto* at = static_cast<const std::uint8_t*>(pointer);
  if (bytes == 0)
    return true;
  if (transient_mapped_ || at < base_ ||
      at + bytes > base_ + used_pages_ * kPage) {
    SetError(error, "scratch resident range is outside the arena");
    return false;
  }
  const std::size_t first = static_cast<std::size_t>(at - base_) / kPage;
  const std::size_t end =
      (static_cast<std::size_t>(at - base_) + bytes + kPage - 1) / kPage;
  // Pages mapped where another owner or a wide pass left pages reach the
  // device only after a barrier. At load.
  const auto from = resident_.begin() + static_cast<std::ptrdiff_t>(first);
  const auto to = resident_.begin() + static_cast<std::ptrdiff_t>(end);
  if (std::find(from, to, false) != to && !RemapBarrier::Clean(released_at_) &&
      !RemapBarrier::Settle()) {
    SetError(error, "scratch pages not settled: the remap barrier failed");
    return false;
  }
  for (std::size_t p = first; p < end;) {
    if (resident_[p]) {
      ++p;
      continue;
    }
    std::size_t q = p;
    while (q < end && !resident_[q])
      ++q;
    Run run;
    if (!MapRun(p, q - p, &run, error))
      return false;
    resident_runs_.push_back(run);
    std::fill(resident_.begin() + static_cast<std::ptrdiff_t>(p),
              resident_.begin() + static_cast<std::ptrdiff_t>(q), true);
    resident_pages_ += q - p;
    p = q;
  }
  return true;
}

std::size_t ScratchArena::StartSet() {
  if (set_first_.back() != used_pages_)
    set_first_.push_back(used_pages_);
  return set_first_.size() - 1;
}

std::size_t ScratchArena::transient_bytes(std::size_t set) const noexcept {
  if (set >= set_first_.size())
    return 0;
  const std::size_t end =
      set + 1 < set_first_.size() ? set_first_[set + 1] : used_pages_;
  const auto from =
      resident_.begin() + static_cast<std::ptrdiff_t>(set_first_[set]);
  const auto to = resident_.begin() + static_cast<std::ptrdiff_t>(end);
  return static_cast<std::size_t>(std::count(from, to, false)) * kPage;
}

std::size_t ScratchArena::transient_bytes() const noexcept {
  std::size_t most = 0;
  for (std::size_t set = 0; set < set_first_.size(); ++set)
    most = std::max(most, transient_bytes(set));
  return most;
}

bool ScratchArena::MapTransient(std::string* error, std::size_t set) {
  if (transient_mapped_) {
    if (mapped_set_ == set)
      return true;
    SetError(error, "another scratch set is mapped");
    return false;
  }
  if (set >= set_first_.size()) {
    SetError(error, "scratch set out of range");
    return false;
  }
  // The driver creates no page while it frees the last set's.
  FinishRelease();
  const std::size_t end =
      set + 1 < set_first_.size() ? set_first_[set + 1] : used_pages_;
  for (std::size_t p = set_first_[set]; p < end;) {
    if (resident_[p]) {
      ++p;
      continue;
    }
    std::size_t q = p;
    while (q < end && !resident_[q])
      ++q;
    Run run;
    if (!MapRun(p, q - p, &run, error)) {
      ReleaseTransient();
      return false;
    }
    transient_runs_.push_back(run);
    p = q;
  }
  transient_mapped_ = true;
  mapped_set_ = set;
  // The addresses had other pages until the last pass released them (or
  // another owner, before the arena), and the device goes on reaching
  // those, which the driver has freed, until its translations are flushed
  // (RemapBarrier): settle before the pass uses the rows. About 0.16 ms,
  // once per wide pass.
  if (!transient_runs_.empty() && !RemapBarrier::Clean(released_at_) &&
      !RemapBarrier::Settle()) {
    SetError(error, "scratch pages not settled: the remap barrier failed");
    ReleaseTransient();
    return false;
  }
  return true;
}

void ScratchArena::ReleaseTransient() noexcept {
  std::vector<hipMemGenericAllocationHandle_t> handles;
  handles.reserve(transient_runs_.size());
  for (const Run& run : transient_runs_) {
    (void)hipMemUnmap(base_ + run.first * kPage, run.pages * kPage);
    handles.push_back(run.handle);
  }
  (void)hipGetLastError();
  // After the unmaps: a barrier that began before them may have flushed
  // before the page tables changed.
  if (!transient_runs_.empty())
    released_at_ = RemapBarrier::Stamp();
  transient_runs_.clear();
  transient_mapped_ = false;
  if (handles.empty())
    return;
  FinishRelease();
  releasing_ = std::move(handles);
  int device = 0;
  const bool have_device = hipGetDevice(&device) == hipSuccess;
  try {
    releaser_ = std::thread([this, device, have_device] {
      if (have_device)
        (void)hipSetDevice(device);
      for (const auto handle : releasing_)
        (void)hipMemRelease(handle);
      (void)hipGetLastError();
    });
  } catch (...) {
    // No thread: free them here.
    for (const auto handle : releasing_)
      (void)hipMemRelease(handle);
    (void)hipGetLastError();
    releasing_.clear();
  }
}

void ScratchArena::FinishRelease() noexcept {
  if (releaser_.joinable())
    releaser_.join();
  releasing_.clear();
}

}  // namespace gufo::mem

#include "src/runtime/cache/ledger.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <utility>
#include <vector>

using namespace gufo::cache;

namespace {
constexpr auto Free = ResourceCategory::kBackingFree;
constexpr auto Spill = ResourceCategory::kBackingAssigned;
constexpr auto Chunk = ResourceCategory::kBackingMaterialized;
constexpr auto Private = ResourceCategory::kPrivateState;
constexpr auto Tail = ResourceCategory::kPrivateTail;
constexpr auto Metadata = ResourceCategory::kMetadata;
constexpr auto Staging = ResourceCategory::kTransferStaging;
constexpr std::size_t Index(ResourceCategory category) {
  return static_cast<std::size_t>(category);
}
template<class Exception, class F>
void Throws(F&& function) {
  bool caught = false;
  try {
    function();
  } catch (const Exception&) {
    caught = true;
  }
  assert(caught);
}
void Empty(const ResourceLedger& ledger) {
  const auto snapshot = ledger.Snapshot();
  assert(snapshot.total_bytes == 0);
  assert(snapshot.ram_bytes == 0);
  assert(snapshot.persistence_pinned_bytes == 0);
  for (auto bytes : snapshot.bytes)
    assert(bytes == 0);
  for (auto bytes : snapshot.reserved_bytes)
    assert(bytes == 0);
}
void BackingAndPins() {
  ResourceLedger ledger({128, 128, 32, 64});
  auto reservation = ledger.Reserve(Free, 64);
  assert(ledger.Snapshot().reserved_bytes[Index(Free)] == 64);
  auto pool = reservation.Convert();  // caller has committed physical pages
  auto spill = pool.ReserveBacking(
      ResourceCategory::kBackingAssigned);  // borrower admission, whole pool
                                            // block
  assert(ledger.Snapshot().bytes[Index(Free)] == 0);
  assert(ledger.Snapshot().bytes[Index(Spill)] == 64);
  Throws<std::bad_alloc>([&] {
    auto duplicate = pool.ReserveBacking(ResourceCategory::kBackingAssigned);
  });
  auto chunk = spill.Convert();  // caller has completed preservation
  auto child = chunk;
  auto pin = chunk.PinPersistence();
  auto second_pin = child.PinPersistence();
  auto job_reference = pin;
  assert(ledger.Snapshot().persistence_pinned_bytes == 64);
  assert(ledger.Snapshot().total_bytes == 64);
  chunk = {};
  child = {};
  pool = {};
  pin = {};
  second_pin = {};
  assert(ledger.Snapshot().bytes[Index(Chunk)] == 64);
  job_reference = {};
  Empty(ledger);
  assert(ledger.Snapshot().peak_total_bytes == 64);

  auto block = ledger.Reserve(Free, 64).Convert();
  {
    auto cancelled = block.ReserveBacking(ResourceCategory::kBackingAssigned);
  }
  assert(ledger.Snapshot().bytes[Index(Free)] == 64);
  {
    auto materialized =
        block.ReserveBacking(ResourceCategory::kBackingAssigned).Convert();
  }
  assert(ledger.Snapshot().bytes[Index(Free)] == 64);
  Throws<std::logic_error>([&] { auto pin_free = block.PinPersistence(); });
  block = {};
  Empty(ledger);

  block = ledger.Reserve(Free, 64).Convert();
  auto borrowed = block.ReserveBacking(ResourceCategory::kBackingAssigned);
  auto queued = borrowed.PinPersistence();
  assert(ledger.Snapshot().persistence_pinned_bytes == 64);
  borrowed = {};
  assert(ledger.Snapshot().bytes[Index(Spill)] == 64);
  Throws<std::bad_alloc>([&] {
    auto reuse = block.ReserveBacking(ResourceCategory::kBackingAssigned);
  });
  queued = {};
  assert(ledger.Snapshot().bytes[Index(Free)] == 64);
  borrowed = block.ReserveBacking(ResourceCategory::kBackingAssigned);
  queued = borrowed.PinPersistence();
  auto preserved = borrowed.Convert();
  assert(ledger.Snapshot().bytes[Index(Chunk)] == 64);
  assert(ledger.Snapshot().persistence_pinned_bytes == 64);
  preserved = {};
  block = {};
  queued = {};
  Empty(ledger);
}
void GroupedBacking() {
  ResourceLedger ledger({256, 256, 0, 128});
  std::array<ResourceCharge, 4> pages;
  for (auto& page : pages)
    page = ledger.Reserve(Free, 64).Convert();
  const auto free = ledger.Snapshot();
  ledger.FailAfter(LedgerStep::kReserve, 0);
  Throws<std::bad_alloc>(
      [&] { (void)ResourceCharge::ReserveBacking(pages, Private); });
  assert(ledger.Snapshot() == free);
  ledger.ClearFaults();
  auto group = ResourceCharge::ReserveBacking(std::span(pages).first(2), Spill);
  assert(group.Info().bytes == 128 && group.Info().reserved);
  auto occupied = ledger.Snapshot();
  Throws<ResourceExhausted>(
      [&] { (void)ResourceCharge::ReserveBacking(pages, Private); });
  assert(ledger.Snapshot() == occupied);
  ledger.FailAfter(LedgerStep::kConvert, 0);
  Throws<std::bad_alloc>([&] { (void)group.Convert(); });
  assert(ledger.Snapshot() == occupied && group.Info().reserved);
  ledger.ClearFaults();
  auto first_pin = group.PinPersistence();
  auto payload = group.Convert();
  auto second_pin = payload.PinPersistence();
  assert(payload.Info().bytes == 128 && !payload.Info().reserved);
  assert(ledger.Snapshot().persistence_pinned_bytes == 128);
  auto other =
      ResourceCharge::ReserveBacking(std::span(pages).last(2), Private);
  Throws<std::logic_error>([&] { (void)other.PinPersistence(); });
  auto other_payload = other.Convert();
  occupied = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { (void)other_payload.PinPersistence(); });
  assert(ledger.Snapshot() == occupied);
  payload = {};
  first_pin = {};
  assert(ledger.Snapshot().bytes[Index(Chunk)] == 128);
  second_pin = {};
  assert(ledger.Snapshot().bytes[Index(Free)] == 128);
  other_payload = {};
  auto duplicate = std::array{pages[0], pages[0]};
  Throws<std::invalid_argument>(
      [&] { (void)ResourceCharge::ReserveBacking(duplicate, Spill); });
  ResourceLedger foreign({64, 64, 0, 64});
  auto mixed = std::array{pages[0], foreign.Reserve(Free, 64).Convert()};
  Throws<std::invalid_argument>(
      [&] { (void)ResourceCharge::ReserveBacking(mixed, Spill); });
  mixed = {};
  duplicate = {};
  auto retained = ResourceCharge::ReserveBacking(pages, Tail);
  ledger.FailAfter(LedgerStep::kPin, 0);
  occupied = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { (void)retained.PinPersistence(); });
  assert(ledger.Snapshot() == occupied);
  ledger.ClearFaults();
  retained = {};
  assert(ledger.Snapshot().bytes[Index(Free)] == 256);
  pages = {};
  Empty(ledger);
  Empty(foreign);
}
// A private state as large as #1317's (15.7 GB of 64 KiB blocks is 240k
// blocks) reserves its run in linear time. The pairwise duplicate check took
// 20 s for it; this bound is far above the linear cost, even with sanitizers.
void LargeBackingGroup() {
  constexpr std::size_t count = std::size_t{1} << 18;
  ResourceLedger ledger({count * 64, count * 64, 0, count * 64});
  std::vector<ResourceCharge> pages(count);
  for (auto& page : pages)
    page = ledger.Reserve(Free, 64).Convert();
  const auto started = std::chrono::steady_clock::now();
  auto group = ResourceCharge::ReserveBacking(pages, Private);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  assert(elapsed < std::chrono::seconds(2));
  assert(group.Info().bytes == count * 64 && group.Info().reserved);
  group = {};
  // A repeat anywhere in a large run is still refused, leaving it free.
  const auto free = ledger.Snapshot();
  auto repeated = pages;
  repeated.back() = pages[count / 2];
  Throws<std::invalid_argument>(
      [&] { (void)ResourceCharge::ReserveBacking(repeated, Spill); });
  assert(ledger.Snapshot() == free);
  repeated = {};
  pages = {};
  Empty(ledger);
}
void FreeBackingSearch() {
  constexpr std::size_t count = 9;
  ResourceLedger ledger({count * 64, count * 64, 0, count * 64});
  std::array<ResourceCharge, count> pages;
  for (auto& page : pages)
    page = ledger.Reserve(Free, 64).Convert();
  // Exhaust independent occupied/free layouts and subspans, including runs
  // ending at a segment boundary and requests larger than the whole span.
  for (unsigned mask = 0; mask < (1U << count); ++mask) {
    std::array<ResourceCharge, count> owners;
    for (std::size_t i = 0; i < count; ++i)
      if (mask & (1U << i))
        owners[i] = pages[i].ReserveBacking(Spill).Convert();
    const auto before = ledger.Snapshot();
    for (std::size_t begin = 0; begin <= count; ++begin) {
      const auto range = std::span(pages).subspan(begin);
      for (std::size_t wanted = 1; wanted <= count + 1; ++wanted) {
        auto expected = range.size();
        for (std::size_t first = 0; first + wanted <= range.size(); ++first) {
          bool free = true;
          for (std::size_t j = 0; j < wanted; ++j)
            free &= (mask & (1U << (begin + first + j))) == 0;
          if (free) {
            expected = first;
            break;
          }
        }
        assert(ResourceCharge::FindFreeBacking(range, wanted) == expected);
        auto reverse_expected = range.size();
        for (std::size_t end = range.size(); end >= wanted; --end) {
          bool free = true;
          for (std::size_t j = end - wanted; j < end; ++j)
            free &= (mask & (1U << (begin + j))) == 0;
          if (free) {
            reverse_expected = end - wanted;
            break;
          }
        }
        assert(ResourceCharge::FindFreeBacking(range, wanted, true) ==
               reverse_expected);
      }
    }
    assert(ledger.Snapshot() == before);
  }
  auto reservation = pages[0].ReserveBacking(Spill);
  auto pin = reservation.PinPersistence();
  assert(ResourceCharge::FindFreeBacking(pages, count) == count);
  assert(ResourceCharge::FindFreeBacking(pages, count, true) == count);
  reservation = {};
  assert(ResourceCharge::FindFreeBacking(pages, count) == count);
  assert(ResourceCharge::FindFreeBacking(pages, count, true) == count);
  pin = {};
  assert(ResourceCharge::FindFreeBacking(pages, count) == 0);
  assert(ResourceCharge::FindFreeBacking(pages, count, true) == 0);
  Throws<std::invalid_argument>(
      [&] { (void)ResourceCharge::FindFreeBacking(pages, 0); });
  std::array<ResourceCharge, 1> invalid;
  Throws<std::logic_error>(
      [&] { (void)ResourceCharge::FindFreeBacking(invalid, 1); });
  auto owner = pages[0].ReserveBacking(Private).Convert();
  invalid[0] = owner;
  Throws<std::logic_error>(
      [&] { (void)ResourceCharge::FindFreeBacking(invalid, 1); });
  ResourceLedger foreign({64, 64, 0, 0});
  auto mixed = std::array{pages[0], foreign.Reserve(Free, 64).Convert()};
  Throws<std::invalid_argument>(
      [&] { (void)ResourceCharge::FindFreeBacking(mixed, 1); });
}
void LimitsAndFaults() {
  ResourceLedger ledger({100, 80, 30, 20});
  auto retained = ledger.Reserve(Private, 70).Convert();
  auto staging = ledger.Reserve(Staging, 30).Convert();
  auto unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { auto r = ledger.Reserve(Metadata, 1); });
  Throws<std::bad_alloc>([&] { auto r = ledger.Reserve(Staging, 1); });
  Throws<std::bad_alloc>([&] { auto p = retained.PinPersistence(); });
  assert(ledger.Snapshot() == unchanged);
  retained = {};
  staging = {};
  for (auto category : {Free, Private, Tail, Metadata, Staging}) {
    ledger.FailAfter(LedgerStep::kReserve, 0);
    unchanged = ledger.Snapshot();
    Throws<std::bad_alloc>([&] { auto r = ledger.Reserve(category, 10); });
    assert(ledger.Snapshot() == unchanged);
    auto r = ledger.Reserve(category, 10);
    ledger.FailAfter(LedgerStep::kConvert, 0);
    unchanged = ledger.Snapshot();
    Throws<std::bad_alloc>([&] { auto c = r.Convert(); });
    assert(ledger.Snapshot() == unchanged);
    auto c = r.Convert();  // failed conversion retains its reservation
    Throws<std::logic_error>([&] { auto again = r.Convert(); });
  }
  auto pool = ledger.Reserve(Free, 20).Convert();
  ledger.FailAfter(LedgerStep::kReserve, 0);
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] {
    auto r = pool.ReserveBacking(ResourceCategory::kBackingAssigned);
  });
  assert(ledger.Snapshot() == unchanged);
  auto spill = pool.ReserveBacking(ResourceCategory::kBackingAssigned);
  ledger.FailAfter(LedgerStep::kConvert, 0);
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { auto c = spill.Convert(); });
  assert(ledger.Snapshot() == unchanged);
  auto chunk = spill.Convert();
  ledger.FailAfter(LedgerStep::kPin, 0);
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { auto p = chunk.PinPersistence(); });
  assert(ledger.Snapshot() == unchanged);
  chunk = {};
  pool = {};
  Empty(ledger);

  ResourceLedger huge({std::numeric_limits<std::size_t>::max(),
                       std::numeric_limits<std::size_t>::max(),
                       std::numeric_limits<std::size_t>::max(), 0});
  auto all = huge.Reserve(Private, std::numeric_limits<std::size_t>::max());
  unchanged = huge.Snapshot();
  Throws<std::bad_alloc>([&] { auto overflow = huge.Reserve(Staging, 1); });
  assert(huge.Snapshot() == unchanged);
  for (auto invalid : {Spill, Chunk, static_cast<ResourceCategory>(255)})
    Throws<std::invalid_argument>([&] { auto r = ledger.Reserve(invalid, 1); });
  Throws<std::invalid_argument>([&] { auto r = ledger.Reserve(Private, 0); });
  // Shared rows are charged like a copied chunk, outside the pool.
  Throws<std::invalid_argument>([&] { auto r = ledger.ReserveShared(0); });
  {
    const auto before = ledger.Snapshot();
    auto shared = ledger.ReserveShared(8);
    assert(shared.Info().category == Chunk && shared.Info().reserved &&
           !shared.Info().pool_backing);
    auto charge = shared.Convert();
    assert(ledger.Snapshot().bytes[Index(Chunk)] ==
           before.bytes[Index(Chunk)] + 8);
    assert(ledger.Snapshot().ram_bytes == before.ram_bytes + 8);
    {
      auto pin = charge.PinPersistence();
      assert(ledger.Snapshot().persistence_pinned_bytes ==
             before.persistence_pinned_bytes + 8);
    }
    charge = {};
    assert(ledger.Snapshot().bytes == before.bytes);
    assert(ledger.Snapshot().ram_bytes == before.ram_bytes);
    Throws<ResourceExhausted>(
        [&] { auto r = ledger.ReserveShared(ledger.Limits().ram_bytes + 1); });
  }

  ResourceLedger partitions({1000, 80, 30, 20});
  auto ram = partitions.Reserve(Metadata, 80).Convert();
  auto transfer = partitions.Reserve(Staging, 30).Convert();
  unchanged = partitions.Snapshot();
  Throws<std::bad_alloc>([&] { auto r = partitions.Reserve(Tail, 1); });
  Throws<std::bad_alloc>([&] { auto r = partitions.Reserve(Staging, 1); });
  assert(partitions.Snapshot() == unchanged);
  ram = {};
  auto small = partitions.Reserve(Tail, 20).Convert();
  auto pin = small.PinPersistence();
  auto same_allocation = small.PinPersistence();
  auto extra = partitions.Reserve(Private, 1).Convert();
  unchanged = partitions.Snapshot();
  Throws<std::bad_alloc>([&] { auto p = extra.PinPersistence(); });
  assert(partitions.Snapshot() == unchanged);
  assert(unchanged.peak_ram_bytes == 80);
  assert(unchanged.peak_bytes[Index(Staging)] == 30);
  assert(unchanged.peak_persistence_pinned_bytes == 20);

  {
    const auto full = ledger.Reserve(Private, ledger.Limits().ram_bytes);
    ledger.FailAfter(LedgerStep::kReserve, 1);
    unchanged = ledger.Snapshot();
    Throws<ResourceExhausted>([&] { (void)ledger.Reserve(Private, 1); });
    Throws<ResourceExhausted>([&] { (void)ledger.ReserveShared(1); });
    assert(ledger.Snapshot() == unchanged);
    // Both declined attempts leave the armed fault untouched.
    auto fitting = ledger.Reserve(Staging, 1);
    unchanged = ledger.Snapshot();
    Throws<std::bad_alloc>([&] { (void)ledger.Reserve(Staging, 1); });
    assert(ledger.Snapshot() == unchanged);
    assert(ledger.Reserve(Staging, 1));
  }

  ledger.FailAfter(LedgerStep::kReserve, 1);
  auto first = ledger.Reserve(Metadata, 1);
  Throws<std::logic_error>([&] { auto p = first.PinPersistence(); });
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { auto r = ledger.Reserve(Metadata, 1); });
  assert(ledger.Snapshot() == unchanged);
  auto moved = std::move(first);
  assert(!first);
  auto replacement = ledger.Reserve(Tail, 1);
  replacement = std::move(moved);  // releases replaced reservation
  assert(ledger.Snapshot().bytes[Index(Tail)] == 0);
  ledger.FailAfter(LedgerStep::kConvert, 1);
  auto charge = replacement.Convert();
  auto retry = ledger.Reserve(Metadata, 1);
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { auto c = retry.Convert(); });
  assert(ledger.Snapshot() == unchanged);
  auto succeeds = retry.Convert();
  auto other = ledger.Reserve(Tail, 1).Convert();
  charge = std::move(other);  // releases replaced ownership
  assert(ledger.Snapshot().bytes[Index(Metadata)] == 1);
  Throws<std::logic_error>([&] {
    auto r =
        ResourceCharge{}.ReserveBacking(ResourceCategory::kBackingAssigned);
  });
  Throws<std::logic_error>([&] { auto p = ResourceCharge{}.PinPersistence(); });
  Throws<std::logic_error>([&] {
    auto r = charge.ReserveBacking(ResourceCategory::kBackingAssigned);
  });
  Throws<std::invalid_argument>(
      [&] { ledger.FailAfter(LedgerStep::kRelease, 0); });
}
void ConstrainedStartupLimits() {
  ResourceLedger ledger({256, 192, 64, 128});
  auto metadata = ledger.Reserve(Metadata, 32).Convert();
  auto backing = ledger.Reserve(Free, 64).Convert();
  auto assigned = backing.ReserveBacking(Private).Convert();
  auto pin = assigned.PinPersistence();
  const auto snapshot = ledger.Snapshot();
  Throws<std::invalid_argument>(
      [&] { ledger.ConstrainLimits({257, 192, 64, 128}); });
  for (const auto limits :
       {ResourceLimits{95, 96, 64, 64}, ResourceLimits{160, 95, 64, 64},
        ResourceLimits{160, 96, 64, 63}})
    Throws<ResourceExhausted>([&] { ledger.ConstrainLimits(limits); });
  assert(ledger.Limits().total_bytes == 256);
  assert(ledger.Snapshot() == snapshot);
  ledger.ConstrainLimits({160, 96, 64, 64});
  assert(ledger.Limits().ram_bytes == 96);
  Throws<ResourceExhausted>([&] { (void)ledger.Reserve(Metadata, 1); });
  auto staging = ledger.Reserve(Staging, 64).Convert();
  Throws<ResourceExhausted>([&] { ledger.ConstrainLimits({160, 96, 63, 64}); });
}

// Independent model: each record represents one physical allocation, regardless
// of copied handles. Pin references overlay it; spill states partition backing.
struct Record {
  ResourceCategory category;
  std::size_t bytes;
  ResourceReservation reservation;
  std::vector<ResourceCharge> owners;
  std::vector<PersistencePin> pins;
  ResourceCharge pool;
  bool reserved{true};
};
void RandomSequences() {
  for (unsigned seed = 0; seed != 64; ++seed) {
    std::mt19937 random(seed);
    ResourceLedger ledger({1024, 900, 200, 400});
    std::vector<Record> records;
    std::size_t peak = 0;
    auto check = [&] {
      std::array<std::size_t, kResourceCategoryCount> bytes{}, reserved{};
      std::size_t pins = 0, total = 0;
      for (const auto& r : records) {
        bytes[Index(r.category)] += r.bytes;
        if (r.reserved)
          reserved[Index(r.category)] += r.bytes;
        if (!r.pins.empty())
          pins += r.bytes;
        total += r.bytes;
      }
      peak = std::max(peak, total);
      const auto actual = ledger.Snapshot();
      assert(actual.bytes == bytes);
      assert(actual.reserved_bytes == reserved);
      assert(actual.persistence_pinned_bytes == pins);
      assert(actual.total_bytes == total && total <= 1024);
      assert(actual.ram_bytes == total - bytes[Index(Staging)]);
      assert(actual.ram_bytes <= 900 && bytes[Index(Staging)] <= 200);
      assert(pins <= 400 && actual.peak_total_bytes == peak);
    };
    for (unsigned step = 0; step != 2000; ++step) {
      if (records.empty() || random() % 4 == 0) {
        const std::array categories{Free, Private, Tail, Metadata, Staging};
        const auto category = categories[random() % categories.size()];
        const std::size_t size = 1 + random() % 100;
        const auto before = ledger.Snapshot();
        if (random() % 5 == 0)
          ledger.FailAfter(LedgerStep::kReserve, 0);
        try {
          auto r = ledger.Reserve(category, size);
          records.push_back({category, size, std::move(r), {}, {}, {}, true});
        } catch (const std::bad_alloc&) {
          assert(ledger.Snapshot() == before);
        }
        ledger.ClearFaults();
      } else {
        auto& r = records[random() % records.size()];
        const auto before = ledger.Snapshot();
        const auto operation = random() % 7;
        try {
          if (operation == 0 && r.reservation) {
            if (random() % 4 == 0)
              ledger.FailAfter(LedgerStep::kConvert, 0);
            auto c = r.reservation.Convert();
            r.reserved = false;
            if (r.category == Free)
              r.pool = std::move(c);
            else {
              r.owners.push_back(std::move(c));
              if (r.category == Spill)
                r.category = Chunk;
            }
          } else if (operation == 1 && r.category == Free && !r.reserved) {
            if (random() % 4 == 0)
              ledger.FailAfter(LedgerStep::kReserve, 0);
            const std::array destinations{Spill, Private, Tail};
            const auto destination =
                destinations[random() % destinations.size()];
            r.reservation = r.pool.ReserveBacking(destination);
            r.category = destination;
            r.reserved = true;
          } else if (operation == 2 && !r.owners.empty()) {
            r.owners.push_back(r.owners.front());
          } else if (operation == 3 &&
                     ((!r.owners.empty() && r.category != Metadata &&
                       r.category != Staging) ||
                      ((r.category == Spill ||
                        (r.category == Tail && r.pool)) &&
                       r.reservation))) {
            if (random() % 4 == 0)
              ledger.FailAfter(LedgerStep::kPin, 0);
            r.pins.push_back(r.reservation ? r.reservation.PinPersistence()
                                           : r.owners.front().PinPersistence());
          } else if (operation == 4 && !r.pins.empty()) {
            if (random() % 2)
              r.pins.push_back(r.pins.front());
            else
              r.pins.pop_back();
          } else if (operation == 5) {
            if (r.reservation) {
              r.reservation = {};
              if (r.pins.empty())
                r.reserved = false;
            } else if (!r.owners.empty())
              r.owners.pop_back();
          } else if (operation == 6) {
            r.pins.clear();
            r.owners.clear();
            r.reservation = {};
            r.pool = {};
            r.reserved = false;
          }
        } catch (const std::bad_alloc&) {
          assert(ledger.Snapshot() == before);
        }
        ledger.ClearFaults();
        if (!r.reservation && r.owners.empty() && r.pins.empty()) {
          r.reserved = false;
          if (r.pool)
            r.category = Free;
          else
            records.erase(records.begin() + (&r - records.data()));
        }
      }
      check();
    }
    records.clear();
    Empty(ledger);
  }
}
void ContentionAndLifetime() {
  ResourceLedger ledger({4096, 4096, 0, 4096});
  auto common = ledger.Reserve(Private, 256).Convert();
  std::barrier start(8);
  std::vector<std::thread> threads;
  for (unsigned t = 0; t != 8; ++t)
    threads.emplace_back([&, common] {
      start.arrive_and_wait();
      for (unsigned i = 0; i != 4000; ++i) {
        auto reservation = ledger.Reserve(Metadata, 64);
        auto charge = reservation.Convert();
        auto reference = charge;
        auto pin = common.PinPersistence();
        assert(ledger.Snapshot().total_bytes <= 4096);
      }
    });
  for (auto& thread : threads)
    thread.join();
  assert(ledger.Snapshot().total_bytes == 256);
  common = {};
  Empty(ledger);
  PersistencePin survivor;
  {
    ResourceLedger short_lived({64, 64, 0, 64});
    survivor = short_lived.Reserve(Private, 64).Convert().PinPersistence();
  }
  survivor = {};  // shared ledger state outlives its public facade
}
void PrivateBackingAndPinCategories() {
  ResourceLedger ledger({128, 128, 0, 128});
  auto pool = ledger.Reserve(Free, 128).Convert();
  Throws<std::bad_alloc>([&] { auto extra = ledger.Reserve(Private, 1); });
  for (auto category : {Private, Tail}) {
    ledger.FailAfter(LedgerStep::kReserve, 0);
    auto before = ledger.Snapshot();
    Throws<std::bad_alloc>([&] { auto r = pool.ReserveBacking(category); });
    assert(ledger.Snapshot() == before);
    auto reservation = pool.ReserveBacking(category);
    assert(ledger.Snapshot().bytes[Index(Free)] == 0);
    assert(ledger.Snapshot().bytes[Index(category)] == 128);
    assert(ledger.Snapshot().reserved_bytes[Index(category)] == 128);
    assert(ledger.Snapshot().total_bytes == 128);
    Throws<std::bad_alloc>([&] { auto r = pool.ReserveBacking(Spill); });
    Throws<std::logic_error>([&] { auto p = pool.PinPersistence(); });
    PersistencePin queued;
    if (category == Private)
      Throws<std::logic_error>([&] { auto p = reservation.PinPersistence(); });
    else
      queued = reservation.PinPersistence();
    ledger.FailAfter(LedgerStep::kConvert, 0);
    before = ledger.Snapshot();
    Throws<std::bad_alloc>([&] { auto c = reservation.Convert(); });
    assert(ledger.Snapshot() == before);
    auto captured = reservation.Convert();
    assert(ledger.Snapshot().reserved_bytes[Index(category)] == 0);
    assert(ledger.Snapshot().bytes[Index(category)] == 128);
    Throws<std::logic_error>([&] { auto p = pool.PinPersistence(); });
    Throws<std::logic_error>([&] { auto r = captured.ReserveBacking(Spill); });
    auto shared = captured;
    auto pin = captured.PinPersistence();
    captured = {};
    shared = {};
    assert(ledger.Snapshot().bytes[Index(category)] == 128);
    pin = {};
    queued = {};
    assert(ledger.Snapshot().bytes[Index(Free)] == 128);
    {
      auto cancelled = pool.ReserveBacking(category);
    }
    assert(ledger.Snapshot().bytes[Index(Free)] == 128);
    {
      auto retry = pool.ReserveBacking(category).Convert();
    }
    assert(ledger.Snapshot().bytes[Index(Free)] == 128);
  }
  for (auto invalid :
       {Free, Chunk, Metadata, Staging, ResourceCategory::kCount})
    Throws<std::invalid_argument>(
        [&] { auto r = pool.ReserveBacking(invalid); });
  pool = {};
  Empty(ledger);

  ResourceLedger jobs({128, 64, 64, 0});
  auto metadata = jobs.Reserve(Metadata, 64).Convert();
  auto staging = jobs.Reserve(Staging, 64).Convert();
  const auto before = jobs.Snapshot();
  Throws<std::logic_error>([&] { auto p = metadata.PinPersistence(); });
  Throws<std::logic_error>([&] { auto p = staging.PinPersistence(); });
  assert(jobs.Snapshot() == before);
}
void PeakWindows() {
  ResourceLedger ledger({128, 128, 0, 128});
  auto pool = ledger.Reserve(Free, 64).Convert();
  {
    auto temporary = ledger.Reserve(Private, 64).Convert().PinPersistence();
  }
  const auto previous = ledger.Snapshot();
  assert(previous.peak_total_bytes == 128);
  assert(previous.peak_persistence_pinned_bytes == 64);
  assert(ledger.SnapshotAndResetPeaks() == previous);
  auto window = ledger.Snapshot();
  assert(window.peak_bytes == window.bytes);
  assert(window.peak_total_bytes == 64 && window.peak_ram_bytes == 64);
  assert(window.peak_persistence_pinned_bytes == 0);
  auto assigned = pool.ReserveBacking(Tail);
  auto tail = assigned.Convert();
  auto pin = tail.PinPersistence();
  const auto pinned = ledger.SnapshotAndResetPeaks();
  assert(pinned.peak_total_bytes == 64);
  assert(pinned.peak_bytes[Index(Free)] == 64);
  assert(pinned.peak_bytes[Index(Tail)] == 64);
  window = ledger.Snapshot();
  assert(window.peak_bytes[Index(Free)] == 0);
  assert(window.peak_bytes[Index(Tail)] == 64);
  assert(window.peak_persistence_pinned_bytes == 64);
  pin = {};
  tail = {};
  pool = {};
  Empty(ledger);
  const auto completed = ledger.SnapshotAndResetPeaks();
  assert(completed.peak_total_bytes == 64);
  assert(ledger.Snapshot().peak_total_bytes == 0);
  assert(ledger.Snapshot().peak_persistence_pinned_bytes == 0);
}
void AdmissionRace() {
  for (bool spill : {false, true}) {
    ResourceLedger ledger({64, 64, 0, 0});
    ResourceCharge pool;
    if (spill)
      pool = ledger.Reserve(Free, 64).Convert();
    std::barrier start(8), admitted(8);
    std::atomic<unsigned> successes{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t != 8; ++t)
      threads.emplace_back([&] {
        if (spill)
          assert(ResourceCharge::FindFreeBacking(std::span(&pool, 1), 1) == 0);
        start.arrive_and_wait();
        ResourceReservation reservation;
        try {
          reservation =
              spill ? pool.ReserveBacking(ResourceCategory::kBackingAssigned)
                    : ledger.Reserve(Private, 64);
          ++successes;
        } catch (const std::bad_alloc&) {
        }
        admitted.arrive_and_wait();
        assert(successes == 1);
        const auto snapshot = ledger.Snapshot();
        assert(snapshot.total_bytes == 64);
        assert(snapshot.bytes[Index(spill ? Spill : Private)] == 64);
        admitted
            .arrive_and_wait();  // keep the winner alive through every check
      });
    for (auto& thread : threads)
      thread.join();
    assert(ledger.Snapshot().bytes[Index(Free)] == (spill ? 64 : 0));
    pool = {};
    Empty(ledger);
  }
}
// Resize admits or releases the difference of a converted host charge in one
// step: growth meets the same limits and kReserve faults as Reserve and never
// shows as reserved bytes; a failure, injected or real, changes nothing.
void ResizeAdmitsAndReleasesTheDifference() {
  ResourceLedger ledger({256, 160, 64, 128});
  auto charge = ledger.Reserve(Metadata, 40).Convert();
  const auto copy = charge;
  charge.Resize(100);
  auto snapshot = ledger.Snapshot();
  assert(snapshot.bytes[Index(Metadata)] == 100);
  assert(snapshot.reserved_bytes[Index(Metadata)] == 0);
  assert(snapshot.total_bytes == 100 && snapshot.ram_bytes == 100);
  assert(snapshot.peak_bytes[Index(Metadata)] == 100);
  assert(snapshot.peak_ram_bytes == 100);
  // Copies share the accounting, so either one sees the new size.
  assert(copy.Info().bytes == 100 && !copy.Info().reserved);
  // RAM is the binding limit here: 60 more fit, 61 do not.
  auto unchanged = ledger.Snapshot();
  Throws<ResourceExhausted>([&] { charge.Resize(161); });
  assert(ledger.Snapshot() == unchanged && charge.Info().bytes == 100);
  // An injected growth failure counts kReserve attempts, like Reserve.
  ledger.FailAfter(LedgerStep::kReserve, 1);
  charge.Resize(120);
  unchanged = ledger.Snapshot();
  Throws<std::bad_alloc>([&] { charge.Resize(130); });
  assert(ledger.Snapshot() == unchanged && charge.Info().bytes == 120);
  // Convert faults do not reach it, and shrinking cannot fail.
  ledger.FailAfter(LedgerStep::kConvert, 0);
  ledger.FailAfter(LedgerStep::kReserve, 0);
  charge.Resize(30);
  snapshot = ledger.Snapshot();
  assert(snapshot.bytes[Index(Metadata)] == 30 && snapshot.total_bytes == 30);
  assert(snapshot.ram_bytes == 30 && snapshot.peak_ram_bytes == 120);
  Throws<std::bad_alloc>([&] { charge.Resize(31); });
  charge.Resize(160);
  ledger.ClearFaults();
  assert(ledger.Snapshot().ram_bytes == 160);
  // The copy still holds the resized charge after this handle drops.
  charge = {};
  assert(ledger.Snapshot().ram_bytes == 160);
}
// A resized charge releases its current size, once, with its last copy.
void ResizeReleasesWithTheLastCopy() {
  ResourceLedger ledger({256, 160, 64, 128});
  {
    auto charge = ledger.Reserve(Metadata, 40).Convert();
    auto copy = charge;
    charge.Resize(100);
    charge = {};
    assert(ledger.Snapshot().ram_bytes == 100);
    copy.Resize(8);
    assert(ledger.Snapshot().ram_bytes == 8);
  }
  Empty(ledger);
  // Staging grows against the staging limit and outside RAM.
  {
    auto staging = ledger.Reserve(Staging, 16).Convert();
    staging.Resize(64);
    const auto snapshot = ledger.Snapshot();
    assert(snapshot.bytes[Index(Staging)] == 64 && snapshot.ram_bytes == 0);
    assert(snapshot.total_bytes == 64);
    Throws<ResourceExhausted>([&] { staging.Resize(65); });
    staging.Resize(1);
    assert(ledger.Snapshot().total_bytes == 1);
  }
  Empty(ledger);
}
void ResizeRejectsOtherHandles() {
  ResourceLedger ledger({256, 256, 64, 128});
  ResourceCharge empty;
  Throws<std::logic_error>([&] { empty.Resize(8); });
  auto metadata = ledger.Reserve(Metadata, 8).Convert();
  Throws<std::invalid_argument>([&] { metadata.Resize(0); });
  // Pool backing and its assignments keep their block sizes.
  auto pool = ledger.Reserve(Free, 64).Convert();
  Throws<std::logic_error>([&] { pool.Resize(32); });
  auto tail = pool.ReserveBacking(Tail).Convert();
  Throws<std::logic_error>([&] { tail.Resize(32); });
  tail = {};
  // A pin holds the bytes it pinned until it releases them.
  auto shared = ledger.ReserveShared(16).Convert();
  {
    const auto pin = shared.PinPersistence();
    Throws<std::logic_error>([&] { shared.Resize(32); });
  }
  shared.Resize(32);
  assert(ledger.Snapshot().bytes[Index(Chunk)] == 32);
  const auto unchanged = ledger.Snapshot();
  assert(unchanged.bytes[Index(Metadata)] == 8 && pool.Info().bytes == 64);
  shared = {};
  metadata = {};
  pool = {};
  Empty(ledger);
}
void InspectFreeBackingSnapshot() {
  ResourceLedger ledger({512, 512, 64, 128});
  std::vector<ResourceCharge> blocks;
  for (int i = 0; i < 6; ++i)
    blocks.push_back(ledger.Reserve(Free, 32).Convert());
  auto held1 = blocks[1].ReserveBacking(Private).Convert();
  auto held34 =
      ResourceCharge::ReserveBacking(std::span(blocks).subspan(3, 2), Spill)
          .Convert();
  std::vector<std::uint8_t> mask(blocks.size(), 9);
  ResourceCharge::InspectFreeBacking(blocks, mask);
  const std::vector<std::uint8_t> expected{1, 0, 1, 0, 0, 1};
  assert(mask == expected);
  // Empty span is a no-op; mismatched output size throws invalid_argument.
  ResourceCharge::InspectFreeBacking({}, {});
  Throws<std::invalid_argument>([&] {
    ResourceCharge::InspectFreeBacking(blocks, std::span(mask).first(2));
  });
  // Non-pool handle throws logic_error; cross-ledger span throws
  // invalid_argument.
  std::vector<ResourceCharge> bad{held1};
  std::array<std::uint8_t, 1> one{};
  Throws<std::logic_error>(
      [&] { ResourceCharge::InspectFreeBacking(bad, one); });
  ResourceLedger other_ledger({128, 128, 64, 128});
  auto other_block = other_ledger.Reserve(Free, 32).Convert();
  std::vector<ResourceCharge> mixed{blocks[0], other_block};
  std::array<std::uint8_t, 2> two{};
  Throws<std::invalid_argument>(
      [&] { ResourceCharge::InspectFreeBacking(mixed, two); });
}
}  // namespace

int main() {
  BackingAndPins();
  GroupedBacking();
  LargeBackingGroup();
  FreeBackingSearch();
  InspectFreeBackingSnapshot();
  LimitsAndFaults();
  ConstrainedStartupLimits();
  RandomSequences();
  ContentionAndLifetime();
  AdmissionRace();
  PrivateBackingAndPinCategories();
  PeakWindows();
  ResizeAdmitsAndReleasesTheDifference();
  ResizeReleasesWithTheLastCopy();
  ResizeRejectsOtherHandles();
}

// CPU checks of the state ledger and host policy (src/runtime/mem).
#include "src/runtime/mem/ledger.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>

#include "src/runtime/mem/account.hpp"

namespace {

using gufo::mem::BackgroundFloorBytes;
using gufo::mem::kPageBytes;
using gufo::mem::ParseMeminfoAvailable;
using gufo::mem::RoundUpToPage;
using gufo::mem::StateLedger;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

void Totals() {
  StateLedger ledger;
  ledger.AddReserved(10 * kPageBytes);
  ledger.AddMapped(3 * kPageBytes);
  ledger.AddPooled(2 * kPageBytes);
  auto totals = ledger.Totals();
  assert(totals.reserved_bytes == 10 * kPageBytes);
  assert(totals.outstanding_bytes == 5 * kPageBytes);
  assert(ledger.UnmappedBytes() == 7 * kPageBytes);
  // Pages in dedicated GPU memory take host RAM only once that is full.
  assert(ledger.HostOutstandingBytes() == 5 * kPageBytes);
  ledger.SetDedicatedFree(
      +[]() noexcept -> std::uint64_t { return 4 * kPageBytes; });
  assert(ledger.OutstandingBytes() == 5 * kPageBytes);
  assert(ledger.HostOutstandingBytes() == kPageBytes);
  ledger.SetDedicatedFree(+[]() noexcept -> std::uint64_t { return kGiB; });
  assert(ledger.HostOutstandingBytes() == 0);
  // Pages pooled beyond the promise (a region was released) never make the
  // outstanding figure negative.
  ledger.RemoveReserved(10 * kPageBytes);
  ledger.RemoveMapped(3 * kPageBytes);
  totals = ledger.Totals();
  assert(totals.outstanding_bytes == 0);
  assert(ledger.UnmappedBytes() == 0);
}

void Meminfo() {
  assert(!ParseMeminfoAvailable("MemTotal: 100 kB\n"));
  assert(*ParseMeminfoAvailable("MemAvailable: 1000 kB\n") == 1000 * 1024);
  assert(*ParseMeminfoAvailable("MemAvailable: 1000 kB\nCmaFree: 400 kB\n") ==
         600 * 1024);
  assert(*ParseMeminfoAvailable("CmaFree: 4000 kB\nMemAvailable: 1000 kB\n") ==
         0);
  const char* both =
      "MemFree: 300 kB\nMemAvailable: 1000 kB\nCmaFree: 100 kB\n";
  assert(*gufo::mem::ParseMeminfoFree(both) == 200 * 1024);
  assert(*ParseMeminfoAvailable(both) == 900 * 1024);
  assert(!gufo::mem::ParseMeminfoFree("MemAvailable: 1000 kB\n"));
}

void Buddyinfo() {
  const char* text =
      "Node 0, zone      DMA      0      0      0      0      0      0      "
      "0      0      1      1      2 \n"
      "Node 0, zone   Normal   5971   9432   4910   5002   2927   3645   "
      "1580   1719   1871   3283  25372 \n";
  const std::uint64_t order9 = 4096ull << 9, order10 = 4096ull << 10;
  assert(*gufo::mem::ParseBuddyinfoPageBlocks(text) ==
         (1 + 3283) * order9 + (2 + 25372) * order10);
  assert(!gufo::mem::ParseBuddyinfoPageBlocks(""));
}

void Vmstat() {
  using gufo::mem::ParseVmstatCounter;
  const char* text =
      "workingset_refault_anon 7\n"
      "workingset_refault_file 1234\n"
      "workingset_refault_file_x 9\n";
  assert(*ParseVmstatCounter(text, "workingset_refault_file") == 1234);
  assert(*ParseVmstatCounter(text, "workingset_refault_anon") == 7);
  assert(!ParseVmstatCounter(text, "workingset_refault"));
  assert(!ParseVmstatCounter("workingset_refault_file x\n",
                             "workingset_refault_file"));
  assert(!ParseVmstatCounter("", "workingset_refault_file"));
}

void Floor() {
  assert(BackgroundFloorBytes(0) == 4 * kGiB);
  assert(BackgroundFloorBytes(32 * kGiB) == 4 * kGiB);
  assert(BackgroundFloorBytes(96 * kGiB) == 6 * kGiB);
  assert(BackgroundFloorBytes(128 * kGiB) == 8 * kGiB);
  assert(BackgroundFloorBytes(512 * kGiB) == 8 * kGiB);
}

void HeapCover() {
  using gufo::mem::HeapCoversHost;
  // 128 GiB host, 125 GiB visible: GTT at 124 GiB lends, at 100 GiB not.
  const std::uint64_t host = 125 * kGiB;
  assert(HeapCoversHost(124 * kGiB, host));
  assert(HeapCoversHost(118 * kGiB, host));
  assert(!HeapCoversHost(100 * kGiB, host));
  assert(!HeapCoversHost(64 * kGiB, host));
  assert(!HeapCoversHost(124 * kGiB, 0));
}

void Rounding() {
  assert(RoundUpToPage(0) == 0);
  assert(RoundUpToPage(1) == kPageBytes);
  assert(RoundUpToPage(kPageBytes) == kPageBytes);
  assert(RoundUpToPage(kPageBytes + 1) == 2 * kPageBytes);
}

void Outstanding() {
  auto& ledger = StateLedger::Process();
  const auto base = ledger.OutstandingBytes();
  ledger.AddReserved(4 * kPageBytes);
  assert(gufo::mem::LessOutstanding(base + 10 * kPageBytes) == 6 * kPageBytes);
  assert(gufo::mem::LessOutstanding(1) == 0);
  ledger.RemoveReserved(4 * kPageBytes);
}

// Cache pages beyond the cache's own grant stand for promised state: they are
// not outstanding a second time, so every other budget sees what it saw
// before the cache borrowed. Within its grant they are ordinary usage.
void Lending() {
  StateLedger ledger;
  ledger.AddReserved(10 * kPageBytes);
  ledger.AddMapped(2 * kPageBytes);
  assert(ledger.BorrowableBytes() == 0);
  ledger.EnableLending();
  assert(ledger.BorrowableBytes() == 8 * kPageBytes);
  ledger.AddLenderGrant(3 * kPageBytes);
  ledger.AddLendable(2 * kPageBytes);
  auto totals = ledger.Totals();
  assert(totals.borrowed_bytes == 0);
  assert(totals.outstanding_bytes == 8 * kPageBytes);
  ledger.AddLendable(4 * kPageBytes);
  totals = ledger.Totals();
  assert(totals.borrowed_bytes == 3 * kPageBytes);
  assert(totals.outstanding_bytes == 5 * kPageBytes);
  // A borrowed page lent to a region: one page leaves the cache and is
  // mapped, so the promise and the borrowing shrink together.
  ledger.RemoveLendable(kPageBytes);
  ledger.AddMapped(kPageBytes);
  totals = ledger.Totals();
  assert(totals.borrowed_bytes == 2 * kPageBytes);
  assert(totals.outstanding_bytes == 5 * kPageBytes);
  // Borrowing never exceeds the promise.
  ledger.AddLendable(20 * kPageBytes);
  totals = ledger.Totals();
  assert(totals.borrowed_bytes == 7 * kPageBytes);
  assert(totals.outstanding_bytes == 0);
}

void BorrowAboveFloor() {
  using gufo::mem::BorrowableAboveFreeFloor;
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  assert(BorrowableAboveFreeFloor(0, 10 * kPageBytes, 5 * kPageBytes) == 0);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, 4 * kPageBytes,
                                  5 * kPageBytes) == 0);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, 5 * kPageBytes,
                                  5 * kPageBytes) == 0);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, 6 * kPageBytes + 1,
                                  6 * kPageBytes) == 1);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, 10 * kPageBytes,
                                  6 * kPageBytes) == 4 * kPageBytes);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, 20 * kPageBytes,
                                  6 * kPageBytes) == 8 * kPageBytes);
  assert(BorrowableAboveFreeFloor(8 * kPageBytes, kMax, 0) == 8 * kPageBytes);
  assert(BorrowableAboveFreeFloor(std::numeric_limits<std::size_t>::max(),
                                  20 * kPageBytes,
                                  5 * kPageBytes) == 15 * kPageBytes);
}

void UsableBorrow() {
  auto& ledger = StateLedger::Process();
  const auto previous_lending = ledger.LendingEnabled();
  const auto previous_grant = ledger.LenderGrantBytes();
  const auto base = ledger.OutstandingBytes();
  const auto before_floor = gufo::mem::HostFreeFloorBytes();
  {
    gufo::mem::HostBudgetTesting outer(123, 45);
    assert(gufo::mem::HostAvailableBytes() == 123);
    assert(gufo::mem::HostFreeFloorBytes() == 45);
    {
      gufo::mem::HostBudgetTesting inner(999, 777);
      assert(gufo::mem::HostAvailableBytes() == 999);
      assert(gufo::mem::HostFreeFloorBytes() == 777);
    }
    assert(gufo::mem::HostAvailableBytes() == 123);
    assert(gufo::mem::HostFreeFloorBytes() == 45);
  }
  // MemAvailable moves between two reads; only check the override is gone.
  assert(gufo::mem::HostAvailableBytes() != 123);
  assert(gufo::mem::HostFreeFloorBytes() == before_floor);

  struct ReservedRestore {
    StateLedger& ledger;
    bool lending;
    ~ReservedRestore() {
      ledger.RemoveReserved(8 * kPageBytes);
      if (lending)
        ledger.EnableLending();
      else
        ledger.DisableLending();
    }
  } restore{ledger, previous_lending};
  assert(base == 0);
  ledger.AddReserved(8 * kPageBytes);
  ledger.DisableLending();
  const auto usable = [&ledger] {
    return gufo::mem::UsableBorrowForHost(ledger.BorrowableBytes());
  };
  assert(ledger.BorrowableBytes() == 0);
  assert(usable().bytes == 0);
  ledger.EnableLending();
  const auto raw = ledger.BorrowableBytes();
  assert(raw == 8 * kPageBytes);
  const auto floor = 100 * kPageBytes;
  {
    gufo::mem::HostBudgetTesting below(floor - 1, floor);
    assert(usable().bytes == 0);
    assert(usable().host_free_floor_bytes == floor);
  }
  {
    gufo::mem::HostBudgetTesting at_floor(floor, floor);
    assert(usable().bytes == 0);
  }
  {
    gufo::mem::HostBudgetTesting headroom(floor + 2 * kPageBytes, floor);
    assert(usable().bytes == 2 * kPageBytes);
    assert(usable().host_free_floor_bytes == floor);
    assert(ledger.BorrowableBytes() == raw);
    assert(ledger.OutstandingBytes() == 8 * kPageBytes);
  }
  {
    gufo::mem::HostBudgetTesting abundant(floor + 16 * kPageBytes, floor);
    assert(usable().bytes == 8 * kPageBytes);
    assert(usable().host_free_floor_bytes == floor);
    assert(ledger.BorrowableBytes() == raw);
    assert(ledger.OutstandingBytes() == 8 * kPageBytes);
  }
  {
    gufo::mem::HostBudgetTesting below_floor(7 * kGiB, 12 * kGiB);
    assert(usable().bytes == 0);
    assert(usable().host_free_floor_bytes == 12 * kGiB);
  }
  assert(ledger.LenderGrantBytes() == previous_grant);
}

void FitAutomatic() {
  using gufo::mem::FitAutomaticSessions;
  using Kind = gufo::mem::SessionFit::Kind;
  // Room for all 4 sessions of 10 (8 demand-mapped) at full context.
  auto automatic = FitAutomaticSessions(4, 10, 8, 40, 0);
  assert(automatic.sessions == 4 && automatic.fit.kind == Kind::kFits);
  // Room for one and the fixed state of the others: all 4 share its 8.
  automatic = FitAutomaticSessions(4, 10, 8, 16, 0);
  assert(automatic.sessions == 4 && automatic.fit.kind == Kind::kShared &&
         automatic.fit.cap_bytes == 8);
  // Less room opens fewer sessions rather than none.
  automatic = FitAutomaticSessions(4, 10, 8, 13, 0);
  assert(automatic.sessions == 2 && automatic.fit.cap_bytes == 8);
  automatic = FitAutomaticSessions(4, 10, 8, 11, 0);
  assert(automatic.sessions == 1 && automatic.fit.kind == Kind::kFits);
  // One session too large for the capacity is refused with that capacity.
  automatic = FitAutomaticSessions(4, 10, 8, 9, 0);
  assert(automatic.sessions == 1 && automatic.fit.kind == Kind::kRefused);
  // Nothing demand-mapped: every session would take its size at load.
  assert(FitAutomaticSessions(4, 10, 0, 100, 0).sessions == 1);
  // The room of other uses comes out of what the sessions share, down to one
  // full context: 40 - 15 holds 2 * 10, less 4 * 2 fixed.
  automatic = FitAutomaticSessions(4, 10, 8, 40, 15);
  assert(automatic.sessions == 4 && automatic.fit.kind == Kind::kShared &&
         automatic.fit.cap_bytes == 12);
  automatic = FitAutomaticSessions(4, 10, 8, 40, 100);
  assert(automatic.sessions == 4 && automatic.fit.kind == Kind::kShared &&
         automatic.fit.cap_bytes == 8);
  // What must stay in memory always does: 24 of 40 leave 16 for all 4, one
  // more leaves 3 sessions, and too much leaves one, which counts on the whole
  // capacity as if nobody asked for more.
  automatic = FitAutomaticSessions(4, 10, 8, 40, 0, 24);
  assert(automatic.sessions == 4 && automatic.fit.kind == Kind::kShared &&
         automatic.fit.cap_bytes == 8);
  assert(FitAutomaticSessions(4, 10, 8, 40, 100, 24).sessions == 4);
  assert(FitAutomaticSessions(4, 10, 8, 40, 0, 25).sessions == 3);
  for (const std::size_t kept : {29, 40, 1000}) {
    automatic = FitAutomaticSessions(4, 10, 8, 40, 0, kept);
    assert(automatic.sessions == 1 && automatic.fit.kind == Kind::kFits &&
           automatic.fit.full_sessions == 4);
  }
}

void Beside() {
  using gufo::mem::CapacityBeside;
  // 4 sessions of 10 (8 demand-mapped) in 40 leave up to 24 for other uses:
  // one full context and three fixed parts of 2 stay.
  assert(CapacityBeside(4, 10, 8, 40, 0) == 40);
  assert(CapacityBeside(4, 10, 8, 40, 15) == 25);
  assert(CapacityBeside(4, 10, 8, 40, 24) == 16);
  assert(CapacityBeside(4, 10, 8, 40, 100) == 16);
  // Without demand-mapped state, sessions leave only what they do not take.
  assert(CapacityBeside(3, 10, 0, 40, 100) == 30);
  // Sessions that do not fit are judged against the whole capacity.
  assert(CapacityBeside(4, 10, 8, 15, 5) == 15);
  assert(CapacityBeside(5, 10, 0, 40, 5) == 40);
  assert(CapacityBeside(1, 10, 8, 9, 5) == 9);
}

void Fit() {
  using gufo::mem::FitSessions;
  using Kind = gufo::mem::SessionFit::Kind;
  // 4 sessions of 10 (8 demand-mapped) in 25: 2 fit at full context;
  // the 4 share 2 * 10 - 4 * 2 = 12, at least one full session's 8, leaving
  // the 5-byte remainder untouched.
  auto fit = FitSessions(4, 10, 8, 25);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 2 &&
         fit.cap_bytes == 12);
  assert(FitSessions(2, 10, 8, 25).kind == Kind::kFits);
  // Nothing demand-mapped, or no session at full context: refused.
  assert(FitSessions(4, 10, 0, 25).kind == Kind::kRefused);
  assert(FitSessions(4, 10, 8, 9).kind == Kind::kRefused);
  // Fixed state of 9 sessions (18) leaves 7 of 25: less than one
  // full session's demand-mapped state (8).
  assert(FitSessions(9, 10, 8, 25).kind == Kind::kRefused);

  // Two sessions with nonzero fixed state and one full-context session (#2057):
  // held - fixed_all = 10 - 4 = 6 < 8, so share one full context (8) once
  // capacity holds both sessions' fixed state plus demand_bytes (12), without
  // consuming the remaining headroom above 12.
  assert(FitSessions(2, 10, 8, 10).kind == Kind::kRefused &&
         FitSessions(2, 10, 8, 10).full_sessions == 1);
  assert(FitSessions(2, 10, 8, 11).kind == Kind::kRefused);
  fit = FitSessions(2, 10, 8, 12);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == 8);
  fit = FitSessions(2, 10, 8, 19);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == 8);
  assert(FitSessions(2, 10, 8, 20).kind == Kind::kFits &&
         FitSessions(2, 10, 8, 20).full_sessions == 2);

  // Realistic #2057 Inkling-2-Mini 1M-context proportions (32 GiB demand +
  // ~2.66 GiB fixed per session, ~62.69 GiB free capacity): shares one 32 GiB
  // demand-mapped pool instead of refusing at 69.32 GiB.
  constexpr std::size_t kInklingDemand = std::size_t{32} << 30;
  constexpr std::size_t kInklingSession = 37216641000ULL;
  constexpr std::size_t kInklingCapacity = 67312874946ULL;
  fit = FitSessions(2, kInklingSession, kInklingDemand, kInklingCapacity);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == kInklingDemand);

  // 100% demand-mapped (and demand_bytes > session_bytes clamping) keeps the
  // existing full_sessions * demand_bytes cap and leaves remainder untouched.
  fit = FitSessions(2, 10, 10, 15);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == 10);
  fit = FitSessions(2, 10, 12, 15);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == 10);

  // Single-session configurations never enter kShared.
  assert(FitSessions(1, 10, 8, 9).kind == Kind::kRefused);
  assert(FitSessions(1, 10, 8, 10).kind == Kind::kFits);

  // Fallback with full_sessions >= 2 when held - fixed_all < demand_bytes.
  fit = FitSessions(8, 10, 8, 25);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 2 &&
         fit.cap_bytes == 8);
  fit = FitSessions(3, 10, 4, 24);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 2 &&
         fit.cap_bytes == 4);

  // Fallback when fixed_all > held (must not underflow held - fixed_all).
  fit = FitSessions(2, 10, 4, 17);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == 4);
  fit = FitSessions(6, 10, 3, 49);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 4 &&
         fit.cap_bytes == 3);

  // Overflow guards near SIZE_MAX: neither sessions * fixed nor
  // fixed_all + demand_bytes may wrap around.
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  assert(FitSessions(kMax, 10, 8, 25).kind == Kind::kRefused);
  constexpr std::size_t kThird = kMax / 3;
  // fixed = kThird + 1, fixed_all = 2*kThird + 2, fixed_all + demand wraps
  // past kMax, while capacity - fixed_all = kThird - 2 < demand.
  assert(FitSessions(2, 2 * kThird + 1, kThird, kMax).kind == Kind::kRefused);
  constexpr std::size_t kHalf = kMax / 2;
  fit = FitSessions(2, kHalf + 1, kHalf, kMax);
  assert(fit.kind == Kind::kShared && fit.full_sessions == 1 &&
         fit.cap_bytes == kHalf);
}

void CapAndAccounts() {
  using gufo::mem::RegionPageBytes;
  using gufo::mem::RegionShape;
  using gufo::mem::StateAccount;
  using gufo::mem::StateReservation;
  auto& ledger = StateLedger::Process();
  // Page union of segments: two 1 MiB segments share one page.
  const RegionShape pair{.row_bytes = 1 << 10, .rows = 1024, .segments = 2};
  assert(RegionPageBytes(pair, 1024) == kPageBytes);
  assert(RegionPageBytes(pair, 0) == 0);
  // One row in each of two 4 MiB segments: the first page of each.
  const RegionShape wide{.row_bytes = 1 << 12, .rows = 1024, .segments = 2};
  assert(RegionPageBytes(wide, 1) == 2 * kPageBytes);
  assert(RegionPageBytes(wide, 1024) == 4 * kPageBytes);

  // Without a cap every charge succeeds, as before accounts existed.
  const RegionShape kv{.row_bytes = 1 << 10, .rows = 64 * 1024};  // 64 MiB
  {
    StateAccount account(/*margin_tokens=*/1024);
    std::vector<std::size_t> trims;
    account.AddRegion(kv, 1, [&](std::size_t rows) { trims.push_back(rows); });
    assert(account.full_bytes() == 32 * kPageBytes);
    assert(account.BytesFor(0) == 0);
    // 1 token + 1024 margin rows of 1 KiB: one page.
    assert(account.BytesFor(1) == kPageBytes);
    assert(account.Claim(64 * 1024));
    assert(account.charged_bytes() == 32 * kPageBytes);
    assert(ledger.ChargedBytes() == 32 * kPageBytes);
    assert(account.SetNeed(0));
    assert(ledger.ChargedBytes() == 0);
    // Mapped pages stay charged past the need until trimmed.
    assert(account.OnMap(3 * kPageBytes));
    assert(account.charged_bytes() == 3 * kPageBytes);
    assert(account.tail_bytes() == 3 * kPageBytes);
    assert(account.Claim(1));
    assert(account.tail_bytes() == 2 * kPageBytes);
    // TrimTo asks each region for its rows: 1 token + margin.
    account.TrimTo(1);
    assert(trims.size() == 1 && trims[0] == 1025);
    account.OnUnmap(2 * kPageBytes);  // what the region would report
    assert(account.charged_bytes() == kPageBytes);
  }
  assert(ledger.ChargedBytes() == 0);

  // A parked session: its rows leave in pieces of any size and come back.
  {
    // Two segments of 1,024 4 KiB rows (4 MiB each) and one of 64 KiB rows.
    const RegionShape narrow{.row_bytes = 1 << 12, .rows = 1024, .segments = 2};
    const RegionShape coarse{.row_bytes = 1 << 16, .rows = 128};
    StateAccount account;
    std::vector<std::vector<std::byte>> device;
    std::vector<std::size_t> backed;
    const auto add = [&](const RegionShape& shape, std::size_t per_row) {
      const std::size_t i = device.size();
      device.emplace_back(shape.segments * SegmentStride(shape));
      backed.push_back(0);
      account.AddRegion(
          shape, per_row, [&, i](std::size_t rows) { backed[i] = rows; },
          {.backed_rows = [&, i] { return backed[i]; },
           .back =
               [&, i](std::size_t rows) {
                 backed[i] = std::max(backed[i], rows);
                 return true;
               },
           .start =
               [&, i](std::size_t offset, std::span<std::byte> host,
                      bool save) {
                 const auto bytes =
                     std::span(device[i]).subspan(offset, host.size());
                 if (save)
                   std::ranges::copy(bytes, host.begin());
                 else
                   std::ranges::copy(host, bytes.begin());
                 return true;
               },
           .wait = [] { return true; }});
    };
    device.reserve(2);
    add(narrow, 1);
    add(coarse, 8);
    assert(account.PlanSave().bytes == 0);  // nothing backed
    assert(account.Claim(300));
    backed = {512, 20};
    for (auto& region : device)
      for (std::size_t i = 0; i < region.size(); ++i)
        region[i] = static_cast<std::byte>(i * 31 + (i >> 12));
    const auto written = device;
    const auto saved = account.PlanSave();
    // 300 rows of the first; the second backs 20 of the 38 the need covers.
    assert(saved.tokens == 300 &&
           saved.rows == (std::vector<std::size_t>{300, 20}));
    assert(saved.bytes == 2 * 300 * 4096 + 20 * 65536);
    std::vector<std::byte> host(saved.bytes);
    std::vector<std::span<std::byte>> pieces;
    for (std::size_t at = 0; at < host.size(); at += 1000003)
      pieces.push_back(std::span(host).subspan(
          at, std::min<std::size_t>(1000003, host.size() - at)));
    assert(!account.Save(saved, std::span(pieces).first(1)));  // too small
    assert(account.Save(saved, pieces));
    (void)account.TrimTo(0);
    assert(account.need_tokens() == 0 && backed[0] == 0 && backed[1] == 0);
    for (auto& region : device)
      std::ranges::fill(region, std::byte{0xee});
    assert(account.Claim(saved.tokens));
    assert(account.Load(saved, pieces));
    assert(backed[0] == 300 && backed[1] == 20);
    const auto same = [&](std::size_t region, std::size_t offset,
                          std::size_t bytes) {
      return std::ranges::equal(
          std::span(device[region]).subspan(offset, bytes),
          std::span(written[region]).subspan(offset, bytes));
    };
    assert(same(0, 0, 300 * 4096));
    assert(same(0, SegmentStride(narrow), 300 * 4096));
    assert(same(1, 0, 20 * 65536));
    account.DisallowSave();
    assert(account.PlanSave().bytes == 0);
    // Pages backed ahead of the first request leave the need alone.
    backed = {0, 0};
    assert(account.SetNeed(0));
    account.Back(512);
    assert(backed[0] == 512 && backed[1] == 64);
    assert(account.need_tokens() == 0);
    // A region that cannot be copied keeps the whole session in place.
    StateAccount fixed;
    fixed.AddRegion(narrow, 1, {});
    assert(fixed.Claim(1) && fixed.PlanSave().bytes == 0);
  }
  assert(ledger.ChargedBytes() == 0);

  // With a cap, sessions together never charge more than it.
  ledger.SetPromiseCap(40 * kPageBytes);
  ledger.AddReserved(64 * kPageBytes);
  assert(ledger.Totals().reserved_bytes == 40 * kPageBytes);
  assert(ledger.UnmappedBytes() == 40 * kPageBytes);
  {
    StateAccount a, b;
    a.AddRegion(kv, 1, {});
    b.AddRegion(kv, 1, {});
    assert(a.Claim(64 * 1024));   // 32 pages
    assert(!b.Claim(32 * 1024));  // 16 more pages: over the cap
    assert(b.need_tokens() == 0);
    assert(b.Claim(16 * 1024));  // 8 pages fit
    assert(ledger.ChargeableBytes() == 0);
    assert(!b.OnMap(9 * kPageBytes));  // past its need and the cap
    assert(b.OnMap(8 * kPageBytes));   // within its need: no new charge
    // A reservation taken ahead of the session: the claim draws on it.
    assert(a.SetNeed(32 * 1024));
    assert(ledger.ChargeableBytes() == 16 * kPageBytes);
    StateReservation reservation(16 * kPageBytes);
    assert(reservation.ok());
    assert(ledger.ChargeableBytes() == 0);
    assert(!StateReservation(kPageBytes).ok());
    assert(a.Claim(64 * 1024, &reservation));
    assert(reservation.bytes() == 0);
    // A failed claim returns what it took.
    assert(a.SetNeed(48 * 1024));  // releases 8 pages
    assert(b.Claim(24 * 1024));    // takes 4 of them
    StateReservation some(2 * kPageBytes);
    assert(!a.Claim(64 * 1024, &some));  // needs 8: 2 + 2 left
    assert(some.bytes() == 2 * kPageBytes);
    assert(a.need_tokens() == 48 * 1024);
  }
  assert(ledger.ChargedBytes() == 0);
  ledger.RemoveReserved(64 * kPageBytes);
  ledger.SetPromiseCap(0);
}

}  // namespace

int main() {
  gufo::mem::SetHostReserveBytes(UINT64_MAX);
  assert(gufo::mem::HostReserveConfigured());
  assert(gufo::mem::HostFreeFloorBytes() == UINT64_MAX);
  assert(!gufo::mem::CanCreatePagesWithoutReclaim(1));
  gufo::mem::SetHostReserveBytes(std::nullopt);
  assert(!gufo::mem::HostReserveConfigured());
  BorrowAboveFloor();
  UsableBorrow();
  Fit();
  FitAutomatic();
  Beside();
  CapAndAccounts();
  Lending();
  Buddyinfo();
  Vmstat();
  Totals();
  Meminfo();
  Floor();
  HeapCover();
  Rounding();
  Outstanding();
  std::puts("mem_ledger_test: ok");
  return 0;
}

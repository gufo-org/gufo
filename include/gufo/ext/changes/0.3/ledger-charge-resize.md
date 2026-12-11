# Resizable ledger charges

Add `ResourceCharge::Resize(std::size_t)` to the cache resource ledger
(`src/runtime/cache/ledger.hpp`):
- It admits or releases the difference between a converted host charge's
  current size and a new nonzero size in one step under the ledger lock. Pool
  backing, backing assignments, unconverted reservations and pinned charges are
  rejected with `std::logic_error`; a zero size throws `std::invalid_argument`.
- Growth meets the same total, RAM and staging limits as `ResourceLedger::Reserve`
  and throws `ResourceExhausted` beyond them. It counts as a `LedgerStep::kReserve`
  attempt for `FailAfter`, never appears in `reserved_bytes`, and a failed growth
  leaves the charge and every snapshot unchanged. Shrinking cannot fail.
- Copies of the charge share the new size, and the last copy releases it.

The addition is source compatible; existing extensions rebuild unchanged.

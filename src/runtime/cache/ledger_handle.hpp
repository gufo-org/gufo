#ifndef GUFO_CACHE_LEDGER_HANDLE_HPP_
#define GUFO_CACHE_LEDGER_HANDLE_HPP_

#include "gufo/prompt_cache.h"

namespace gufo::cache {
class ResourceLedger;
namespace detail {
// The ledger the cache's other Rust parts charge. Borrowed from the facade.
const GufoLedger* LedgerHandle(const ResourceLedger&);
// Throws what the ledger's contract names for a refusal.
void CheckLedger(GufoLedgerStatus);
}  // namespace detail
}  // namespace gufo::cache
#endif

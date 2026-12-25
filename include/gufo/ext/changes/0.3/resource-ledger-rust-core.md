# Resource ledger over the Rust core

Additive and private: `ResourceLedger` (`src/runtime/cache/ledger.hpp`)
befriends `detail::LedgerHandle`, through which the cache's own sources reach
the ledger's Rust core. Its public declarations, limits, categories and
exceptions stay the same.

Migration: none.

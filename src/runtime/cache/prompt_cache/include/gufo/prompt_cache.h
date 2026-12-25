#ifndef GUFO_PROMPT_CACHE_H_
#define GUFO_PROMPT_CACHE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the prompt cache's Rust core: the resource ledger and
   the token index. The classes in src/runtime/cache own these handles; use
   those. Every handle is freed once with its _free function, and a null
   handle or missing pointer returns GUFO_LEDGER_INTERNAL. */
typedef enum GufoLedgerStatus {
  GUFO_LEDGER_OK = 0,
  /* The budget is full; eviction may help. */
  GUFO_LEDGER_EXHAUSTED = 1,
  /* An allocation failed, a pin exceeds its budget, or a test's fault. */
  GUFO_LEDGER_NO_MEMORY = 2,
  /* Caller errors. */
  GUFO_LEDGER_LIMIT_INCREASE = 3,
  GUFO_LEDGER_ZERO_RESIZE = 4,
  GUFO_LEDGER_NOT_HOST_CHARGE = 5,
  GUFO_LEDGER_RESIZE_PINNED = 6,
  GUFO_LEDGER_NOT_POOL_BACKING = 7,
  GUFO_LEDGER_SPANS_LEDGERS = 8,
  GUFO_LEDGER_DUPLICATE_BLOCK = 9,
  GUFO_LEDGER_NOT_PINNABLE = 10,
  /* A null argument or a bug here. */
  GUFO_LEDGER_INTERNAL = 11,
} GufoLedgerStatus;

/* ResourceLimits, ResourceSnapshot and LedgerLockCost of ledger.hpp. */
typedef struct GufoLedgerLimits {
  size_t total_bytes;
  size_t ram_bytes;
  size_t staging_bytes;
  size_t persistence_pinned_bytes;
} GufoLedgerLimits;

typedef struct GufoLedgerSnapshot {
  size_t bytes[7];
  size_t reserved_bytes[7];
  size_t total_bytes;
  size_t ram_bytes;
  size_t persistence_pinned_bytes;
  size_t peak_bytes[7];
  size_t peak_total_bytes;
  size_t peak_ram_bytes;
  size_t peak_persistence_pinned_bytes;
} GufoLedgerSnapshot;

typedef struct GufoLedgerLockCost {
  uint64_t calls;
  uint64_t wait_ns;
  uint64_t hold_ns;
  uint64_t max_hold_ns;
} GufoLedgerLockCost;

/* ResourceAllocationInfo; the flags are 0 or 1. */
typedef struct GufoChargeInfo {
  uint8_t category;
  size_t bytes;
  int reserved;
  int pool_backing;
  int assigned_backing;
  int persistence_pinned;
} GufoChargeInfo;

typedef struct GufoLedger GufoLedger;
typedef struct GufoCharge GufoCharge;
typedef struct GufoChargePin GufoChargePin;

/* The ledger lives until its handle and every charge of it are freed. Its
   functions and those of charges may be called from any thread. */
const GufoLedger* gufo_ledger_new(const GufoLedgerLimits* limits, int timing);
void gufo_ledger_free(const GufoLedger* ledger);
GufoLedgerStatus gufo_ledger_constrain(const GufoLedger* ledger,
                                       const GufoLedgerLimits* limits);
GufoLedgerStatus gufo_ledger_limits(const GufoLedger* ledger,
                                    GufoLedgerLimits* limits);
/* With reset_peaks, the next peaks start at the current values. */
GufoLedgerStatus gufo_ledger_snapshot(const GufoLedger* ledger, int reset_peaks,
                                      GufoLedgerSnapshot* snapshot);
/* Writes one cost for each of the 4 steps. */
GufoLedgerStatus gufo_ledger_lock_costs(const GufoLedger* ledger,
                                        GufoLedgerLockCost* costs);
/* Fails `step` (0 to 2) once after `count` attempts; a negative step clears
   every fault. */
GufoLedgerStatus gufo_ledger_fail_after(const GufoLedger* ledger, int step,
                                        size_t count);

/* Each writes *charge only on success. */
GufoLedgerStatus gufo_ledger_reserve(const GufoLedger* ledger, uint8_t category,
                                     size_t bytes, const GufoCharge** charge);
GufoLedgerStatus gufo_charge_assign(const GufoCharge* const* blocks,
                                    size_t count, uint8_t category,
                                    const GufoCharge** charge);
void gufo_charge_free(const GufoCharge* charge);
GufoLedgerStatus gufo_charge_convert(const GufoCharge* charge);
GufoLedgerStatus gufo_charge_resize(const GufoCharge* charge, size_t bytes);
GufoLedgerStatus gufo_charge_info(const GufoCharge* charge,
                                  GufoChargeInfo* info);
/* Continues a search for `wanted` adjacent free blocks. *run holds the free
   blocks that ended the previous call's; start with 0. *visited is how many
   blocks completed the run, or 0. */
GufoLedgerStatus gufo_charge_find_free(const GufoCharge* const* blocks,
                                       size_t count, size_t wanted, size_t* run,
                                       size_t* visited);
GufoLedgerStatus gufo_charge_pin(const GufoCharge* charge, GufoChargePin** pin);
void gufo_charge_pin_free(GufoChargePin* pin);

/* Entries at the ends of token lists, in one compressed trie per tree. The
   caller serializes all calls. An owner is the caller's pointer: the index
   returns it and never reads it. */
typedef struct GufoCacheIndex GufoCacheIndex;

GufoCacheIndex* gufo_cache_index_new(const GufoLedger* ledger,
                                     size_t node_bytes);
void gufo_cache_index_free(GufoCacheIndex* index);
GufoLedgerStatus gufo_cache_index_add_tree(GufoCacheIndex* index,
                                           uint32_t* tree);
/* 1 when the tree had no entries and is gone. */
int gufo_cache_index_remove_tree(GufoCacheIndex* index, uint32_t tree);
/* Charges record_bytes and the nodes it adds. Ids start at 1 and grow. */
GufoLedgerStatus gufo_cache_index_insert(GufoCacheIndex* index, uint32_t tree,
                                         const uint32_t* tokens, size_t count,
                                         void* owner, size_t record_bytes,
                                         uint64_t* id);
/* The owner, or null for an unknown id. */
void* gufo_cache_index_find(const GufoCacheIndex* index, uint64_t id);
/* Removes the entry, if known. Free what its owner holds first: compacting the
   path can need the room. */
void gufo_cache_index_erase(GufoCacheIndex* index, uint64_t id);
/* The owner of the first id after *id, which it becomes, or null. */
void* gufo_cache_index_next(const GufoCacheIndex* index, uint64_t* id);
/* The entries whose tokens are a prefix of `tokens`, shortest first, then by
   id. Returns their number, of which the first `capacity` are written. */
size_t gufo_cache_index_prefixes(const GufoCacheIndex* index, uint32_t tree,
                                 const uint32_t* tokens, size_t count,
                                 void** owners, size_t capacity);
/* The most tokens an accepted entry shares with `tokens`. `accepts` returns 0
   or 1 and must not call back into the index or throw. */
typedef int (*GufoCacheAcceptsFn)(void* context, void* owner);
GufoLedgerStatus gufo_cache_index_agreement(
    const GufoCacheIndex* index, uint32_t tree, const uint32_t* tokens,
    size_t count, GufoCacheAcceptsFn accepts, void* context, size_t* shared);
/* Writes the entry's tokens; 0 unless they are exactly `count`. */
int gufo_cache_index_tokens(const GufoCacheIndex* index, uint64_t id,
                            uint32_t* tokens, size_t count);
/* Ledger bytes of the nodes and records. */
size_t gufo_cache_index_bytes(const GufoCacheIndex* index);

#ifdef __cplusplus
}
#endif

#endif

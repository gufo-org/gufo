#ifndef GUFO_PROMPT_CACHE_H_
#define GUFO_PROMPT_CACHE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the prompt cache's Rust core: the resource ledger, the
   token index, the RAM retention rules and the disk catalog. The classes in
   src/runtime/cache own these handles; use those. Every handle is freed once
   with its _free function, and a null handle or missing pointer returns
   GUFO_LEDGER_INTERNAL. */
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

/* Which RAM checkpoint leaves. Records live in slots below the limit; the
   caller owns their checkpoints and serializes all calls. */
typedef struct GufoRetention GufoRetention;

/* The tokens and identities of a checkpoint or request. */
typedef struct GufoCacheSequence {
  const uint32_t* tokens;
  size_t token_count;
  const uint8_t* compatibility;
  size_t compatibility_len;
  const uint8_t* input;
  size_t input_len;
} GufoCacheSequence;

typedef struct GufoRetentionRequest {
  GufoCacheSequence sequence;
  uint8_t purpose; /* RetentionPurpose */
  uint64_t source; /* checkpoint id */
  const uint64_t* protected_ids;
  size_t protected_count;
  int preserve_source;
  int reused;
  uint64_t reused_tokens;
  int optional_frontier;
  int supersedes_prefixes;
} GufoRetentionRequest;

/* A chunk's id is equal exactly for the same live chunk. */
typedef struct GufoRetentionChunk {
  size_t id;
  size_t bytes;
} GufoRetentionChunk;

/* The next chunk_count chunks of the admission's, the first of which is
   number first_chunk of its component. */
typedef struct GufoRetentionComponent {
  uint32_t id;
  size_t first_chunk;
  size_t chunk_count;
} GufoRetentionComponent;

typedef struct GufoRetentionAdmission {
  uint64_t id;
  int generated;
  int persistable;
  uint8_t purpose;
  uint64_t stable;
  uint64_t turn;
  int reused;
  uint64_t reused_tokens;
  /* What the record keeps of the one it replaces. */
  int inherits_reuse;
  uint64_t inherited_reused_at;
  int inherited_frontier_used;
  int inherited_turn_reused;
  size_t row_bytes;
  size_t state_bytes;
  size_t own_bytes;
  const GufoRetentionComponent* components;
  size_t component_count;
  const GufoRetentionChunk* chunks;
  size_t chunk_count;
} GufoRetentionAdmission;

typedef struct GufoRetentionRecord {
  uint64_t id;
  uint64_t boundary;
  uint8_t purpose;
  int persistable;
  uint64_t last_used;
  int was_reused;
  uint64_t reused_at;
  int frontier_used;
  int turn_reused;
} GufoRetentionRecord;

/* Questions for GufoRetentionAskFn about the record in a slot. */
enum {
  /* A disk job pins its payload. */
  GUFO_RETENTION_PERSISTING = 0,
  /* Removing it returns memory the request can use. */
  GUFO_RETENTION_RETURNS_MEMORY = 1,
  /* The record itself, or any entry at its boundary, is complete on disk. */
  GUFO_RETENTION_DURABLE = 2,
  GUFO_RETENTION_DURABLE_COPY = 3,
};
/* Returns 0 or 1; must not call back into the policy or throw. */
typedef int (*GufoRetentionAskFn)(void* context, uint8_t question, size_t slot);

/* `limit` is 1 to 128. Every slot result is `limit` for none, and every
   `sequences` holds one value for each slot, empty for free ones. */
GufoRetention* gufo_retention_new(const GufoLedger* ledger, size_t limit);
void gufo_retention_free(GufoRetention* policy);
size_t gufo_retention_find(const GufoRetention* policy, uint64_t id);
int gufo_retention_record(const GufoRetention* policy, size_t slot,
                          GufoRetentionRecord* record);
size_t gufo_retention_payload_bytes(const GufoRetention* policy);
/* The rank in general, or for `request` when it is not null. */
uint32_t gufo_retention_rank(const GufoRetention* policy, size_t slot,
                             const GufoCacheSequence* sequences,
                             const GufoRetentionRequest* request);
int gufo_retention_is_unused_frontier(const GufoRetention* policy, size_t slot);
/* The record at exactly this boundary; *branch says it is a branch point. */
size_t gufo_retention_exact(const GufoRetention* policy,
                            const GufoCacheSequence* sequences,
                            const GufoCacheSequence* sequence, int* branch);
/* Whether `victim` is an edited tail of the request's source. */
int gufo_retention_edited(const GufoRetention* policy,
                          const GufoCacheSequence* sequences,
                          const GufoRetentionRequest* request, size_t victim);
/* The record that leaves for the request. A failure gives none. */
size_t gufo_retention_victim(const GufoRetention* policy,
                             const GufoCacheSequence* sequences,
                             const GufoRetentionRequest* request,
                             int record_pressure, GufoRetentionAskFn ask,
                             void* context);
/* The slot the next admission takes. */
size_t gufo_retention_free_slot(const GufoRetention* policy);
/* Admits into the free slot, whose sequence `sequences` already holds. */
GufoLedgerStatus gufo_retention_admit(GufoRetention* policy,
                                      const GufoRetentionAdmission* admission,
                                      const GufoCacheSequence* sequences,
                                      uint32_t* rank);
void gufo_retention_erase(GufoRetention* policy, size_t slot);
void gufo_retention_touch(GufoRetention* policy, size_t slot);

/* The disk checkpoints a server tracks, by checkpoint id. The caller owns the
   store's descriptions and serializes all calls. */
typedef struct GufoCatalog GufoCatalog;

typedef struct GufoCatalogPayload {
  uint8_t file[16];
  uint64_t bytes;
  int private_file;
} GufoCatalogPayload;

enum {
  GUFO_CATALOG_PROMPT = 0,
  GUFO_CATALOG_LEARNED = 1,
  GUFO_CATALOG_GENERATED = 2,
};

typedef struct GufoCatalogPublication {
  uint64_t id;
  uint64_t epoch;
  uint8_t digest[32];
  uint64_t lineage;
  uint8_t purpose;
  const uint8_t* input;
  size_t input_len;
  const uint32_t* tokens;
  size_t token_count;
  /* Take the tokens gufo_catalog_add_pending holds for the epoch. */
  int take_pending;
  const GufoCatalogPayload* payloads;
  size_t payload_count;
  size_t store_bytes; /* RAM the store holds for it */
  uint64_t used;
  int64_t used_at; /* wall-clock seconds */
  int has_reuse;
  uint64_t reused_at;
  int recovered; /* found at startup, not published now */
} GufoCatalogPublication;

typedef struct GufoCatalogRecord {
  uint64_t used;
  uint64_t published;
  int64_t used_at;
  int has_reuse;
  uint64_t reused_at;
  int invalid;
  int use_dirty; /* the use history changed since it was written */
  size_t tokens;
  size_t branch;
  uint64_t order[5];
  uint64_t unique_bytes;
} GufoCatalogRecord;

GufoCatalog* gufo_catalog_new(const GufoLedger* ledger);
void gufo_catalog_free(GufoCatalog* catalog);
void gufo_catalog_set_turnover(GufoCatalog* catalog, uint64_t bytes);
/* Recovered tokens wait here for their records. */
GufoLedgerStatus gufo_catalog_add_pending(GufoCatalog* catalog, uint64_t epoch,
                                          const uint8_t* digest, uint64_t id,
                                          const uint32_t* tokens, size_t count);
/* 1 when tokens wait for this entry, 0 when none do, -1 when those of its
   epoch belong to another one. */
int gufo_catalog_pending(const GufoCatalog* catalog, uint64_t epoch,
                         const uint8_t* digest, uint64_t id, size_t count);
void gufo_catalog_release_pending(GufoCatalog* catalog);
/* The next use tick, 0 once exhausted, and the byte clock use history is
   written with. */
uint64_t gufo_catalog_tick(GufoCatalog* catalog);
uint64_t gufo_catalog_admitted_bytes(const GufoCatalog* catalog);
void gufo_catalog_restore_admitted_bytes(GufoCatalog* catalog, uint64_t bytes);
/* What adding would add to gufo_catalog_metadata_bytes. */
size_t gufo_catalog_preview(const GufoCatalog* catalog,
                            const GufoCatalogPublication* publication);
/* Adds a record with an unknown id, or changes nothing but the clocks. */
GufoLedgerStatus gufo_catalog_add(GufoCatalog* catalog,
                                  const GufoCatalogPublication* publication);
void gufo_catalog_erase(GufoCatalog* catalog, uint64_t id);
/* 0 when the id is unknown. */
int gufo_catalog_record(const GufoCatalog* catalog, uint64_t id,
                        GufoCatalogRecord* record);
/* 1 when the record's tokens start `tokens`. */
int gufo_catalog_is_prefix(const GufoCatalog* catalog, uint64_t id,
                           uint64_t epoch, const uint32_t* tokens,
                           size_t count);
/* Writes the record's tokens; 0 unless they are exactly `count`. */
int gufo_catalog_tokens(const GufoCatalog* catalog, uint64_t id,
                        uint32_t* tokens, size_t count);
/* The records that need a file. Returns their number, of which the first
   `capacity` ids are written. */
size_t gufo_catalog_references(const GufoCatalog* catalog, int private_file,
                               const uint8_t* file, uint64_t* ids,
                               size_t capacity);
void gufo_catalog_invalidate(GufoCatalog* catalog, uint64_t id);
/* A restore; 0 for an unknown or invalid record, -1 once the clock is
   exhausted. */
int gufo_catalog_touch(GufoCatalog* catalog, uint64_t id, int64_t used_at);
void gufo_catalog_use_flushed(GufoCatalog* catalog, uint64_t id);
/* Orders every record for the following gufo_catalog_next_victim calls. */
GufoLedgerStatus gufo_catalog_rank(GufoCatalog* catalog);
/* The best record not tried since the ranking; 0 when none is left. With a
   digest, a record that these tokens just extended stays. The tier is 0 for a
   superseded and 2 for a reused record. */
int gufo_catalog_next_victim(GufoCatalog* catalog, const uint8_t* digest,
                             const uint32_t* tokens, size_t count, uint64_t* id,
                             uint64_t* tier);
size_t gufo_catalog_metadata_bytes(const GufoCatalog* catalog);
size_t gufo_catalog_token_bytes(const GufoCatalog* catalog);
/* Whether every total equals its recomputation, for tests. */
int gufo_catalog_is_consistent(const GufoCatalog* catalog);

#ifdef __cplusplus
}
#endif

#endif

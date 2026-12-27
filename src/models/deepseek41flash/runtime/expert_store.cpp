/* DeepSeek V4.1 Flash's use of Gufo's experimental expert store
 * (gufo/ext/experimental/expert_stream.hpp): where the routed experts are in
 * the GGUF shards, the memory the engine keeps for itself, the built-in
 * ranking that warms the cache and histogram files. */
#include "expert_store.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/host_budget.hpp>
#include <memory>
#include <string>
#include <vector>

#include "model.h"
#include "model_data_internal.h"

namespace {

constexpr uint64_t kGiB = 1ull << 30;
/* Headroom kept above the cache for everything allocated after it, when the
 * cache is sized before the sessions exist (tools, benches): the shared batch
 * scratch (~1.4 GiB at 1M context), one session's FP4 state (~0.9 GiB at 1M)
 * and transient prefill peaks. The server sizes the cache after its sessions
 * instead (gufo::ext::TextRunnerExpertCacheClaim). */
constexpr uint64_t kReserve = 4 * kGiB;
/* The batch scratch grows with the prefill batch: 0.55 GiB measured from
 * 2,048 to 4,096 tokens. Left out of the headroom of the seed the server once
 * ran at load, a 4,096-token batch took the device heap under the reserve the
 * prompt cache's backing must keep, and the server ran without a prompt cache
 * (E113). */
constexpr uint64_t kReserveBatch = 2048;
constexpr uint64_t kReservePerToken = 320 << 10;

constexpr std::array<uint16_t, DS41_N_LAYER * DS41_MAX_EXPERT>
    kDefaultExpertRank = {
#include "expert_rank.inc"
};
constexpr bool valid_default_rank() {
  std::array<bool, DS41_N_LAYER * DS41_MAX_EXPERT> seen{};
  for (uint32_t index : kDefaultExpertRank) {
    if (index >= seen.size() || seen[index])
      return false;
    seen[index] = true;
  }
  return true;
}
static_assert(valid_default_rank());

}  // namespace

struct ds41_expert_store {
  std::unique_ptr<gufo::expert_stream::Store> store;
  uint32_t n_expert = DS41_MAX_EXPERT;  // routed experts per layer in the GGUF
  /* Free memory ds41_expert_store_fit_available leaves for the sessions. */
  uint64_t headroom = 0;
};

namespace {

using gufo::expert_stream::Ranked;

/* The built-in V4.1 ranking; an expert-pruned build has none. */
std::vector<Ranked> default_ranking(const ds41_expert_store& store,
                                    const char** source) {
  std::vector<Ranked> ranked;
  if (store.n_expert == DS41_MAX_EXPERT)
    ranked = gufo::expert_stream::RankingFromOrder(
        kDefaultExpertRank.data(), kDefaultExpertRank.size(), DS41_MAX_EXPERT);
  *source = ranked.empty() ? "no ranking for this expert-pruned build"
                           : "built-in V4.1 ranking";
  return ranked;
}

/* A DS41_EXPERT_HISTOGRAM_V1 text file
 * (tools/models/deepseek41flash/expert_histogram.py), most counted first; false
 * when it is malformed. */
bool histogram_ranking(const ds41_expert_store& store, const char* path,
                       std::vector<Ranked>* out) {
  return gufo::expert_stream::ReadHistogramRanking(
      path, "DS41_EXPERT_HISTOGRAM_V1", DS41_N_LAYER, store.n_expert, out);
}

/* Each layer's gate, up and down expert tensors, found in the shard that holds
 * them. A TP2 rank's rows are a part of every expert. False when one is
 * missing. */
bool expert_layout(const ds41_model* model, const ds41_weights* weights,
                   gufo::expert_stream::Layout* out) {
  gufo::expert_stream::Layout& layout = *out;
  layout.experts = weights->n_expert;
  layout.top_k = DS41_N_EXPERT_USED;
  layout.pieces = 3;
  layout.max_batch_tokens = DS41_WIDE_PREFILL_BATCH;
  layout.table_experts = DS41_MAX_EXPERT;  // kernels index a fixed-width table
  layout.layers.resize(DS41_N_LAYER);
  std::array<gufo::expert_stream::Shard, DS41_MAX_SHARDS> shards{};
  for (uint32_t s = 0; s < model->n_shards; ++s)
    shards[s] = {model->shard_fd[s], model->shard_offset[s],
                 model->shard_size[s]};
  for (uint32_t layer = 0; layer < DS41_N_LAYER; ++layer) {
    const auto& w = weights->layer[layer];
    const ds41_tensor* tensors[] = {w.ffn_gate_exps, w.ffn_up_exps,
                                    w.ffn_down_exps};
    for (const ds41_tensor* t : tensors) {
      gufo::expert_stream::Piece piece;
      if (!t || !gufo::expert_stream::FindPiece(
                    shards.data(), model->n_shards, t->abs_offset, t->bytes,
                    weights->n_expert, &piece,
                    ds41_tensor_is_slice(t) ? ds41_tensor_expert_stride(t) : 0))
        return false;
      layout.layers[layer].push_back(piece);
    }
  }
  return true;
}

}  // namespace

uint64_t ds41_expert_available_memory() {
  return gufo::ext::HostAvailableBytes();
}

uint64_t ds41_expert_store_stage_bytes(const ds41_model* model,
                                       const ds41_weights* weights) {
  gufo::expert_stream::Layout layout;
  return expert_layout(model, weights, &layout)
             ? gufo::expert_stream::StageBytes(layout, {})
             : 0;
}

ds41_expert_store* ds41_expert_store_create(const ds41_model* model,
                                            const ds41_weights* weights,
                                            uint64_t cache_limit_bytes,
                                            uint32_t prefill_batch,
                                            const char* histogram_path) {
  if (!model || !weights || model->n_shards > DS41_MAX_SHARDS ||
      weights->n_expert < DS41_N_EXPERT_USED ||
      weights->n_expert > DS41_MAX_EXPERT)
    return nullptr;
  auto owner = std::make_unique<ds41_expert_store>();
  owner->n_expert = weights->n_expert;
  gufo::expert_stream::Layout layout;
  if (!expert_layout(model, weights, &layout))
    return nullptr;
  gufo::expert_stream::Policy policy;
  policy.cache_limit_bytes = cache_limit_bytes;
  /* The default prompt passes feed the narrow counters wide prefill
   * measures by, and scale prefill admission. */
  if (prefill_batch)
    policy.narrow_rows = prefill_batch;
  owner->headroom = kReserve;
  if (prefill_batch > kReserveBatch)
    owner->headroom += (prefill_batch - kReserveBatch) * kReservePerToken;
  /* The histogram when it parses, otherwise the built-in ranking. */
  const char* source = nullptr;
  std::error_code exists_error;
  if (histogram_path && std::filesystem::exists(histogram_path, exists_error)) {
    if (histogram_ranking(*owner, histogram_path, &policy.ranking))
      source = histogram_path;
    else
      fprintf(stderr,
              "ds41: failed to load expert histogram %s; using the built-in "
              "ranking\n",
              histogram_path);
  }
  if (!source)
    policy.ranking = default_ranking(*owner, &source);
  policy.ranking_source = source;
  if (const char* path = std::getenv("DS41_EXPERT_TRACE"); path && *path)
    policy.trace_path = path;
  policy.log_tag = "ds41";
  owner->store = gufo::expert_stream::Store::Create(layout, policy);
  if (!owner->store)
    return nullptr;
  return owner.release();
}

void ds41_expert_store_destroy(ds41_expert_store* store) {
  delete store;
}

bool ds41_expert_store_attach_tails(ds41_expert_store* store,
                                    const char* path) {
  if (!store || !path)
    return false;
  if (store->store->AttachTails(path))
    return true;
  fprintf(stderr,
          "ds41: expert tails files are built by "
          "tools/models/deepseek41flash/pack_expert_tails.py\n");
  return false;
}

bool ds41_expert_store_decode_prefetch(const ds41_expert_store* store) {
  return store && store->store->DecodePrefetchTasks() > 0;
}

gufo::expert_stream::Store* ds41_expert_store_handle(ds41_expert_store* store) {
  return store ? store->store.get() : nullptr;
}

bool ds41_expert_store_fit_available(ds41_expert_store* store) {
  return store && gufo::expert_stream::FitAvailable(
                      store->store.get(), store->store->AvailableBytes(),
                      store->headroom);
}

bool ds41_expert_store_prepare(
    ds41_expert_store* store, uint32_t layer, const int32_t* routes,
    uint32_t n_tokens, const void** gate, const void** up, const void** down,
    bool (*overlap)(void*, const ds41_expert_overlap*), void* overlap_context,
    hipEvent_t routes_ready, uint32_t route_width,
    const gufo::expert_stream::LandingRoutes* landing) {
  if (!store || !gate || !up || !down)
    return false;
  const void* tables[3] = {};
  if (!store->store->Prepare(layer, routes, n_tokens, tables, overlap,
                             overlap_context, routes_ready, nullptr,
                             route_width, landing))
    return false;
  *gate = tables[0];
  *up = tables[1];
  *down = tables[2];
  return true;
}

const void* const* ds41_expert_store_last_table(const ds41_expert_store* store,
                                                uint32_t layer,
                                                uint32_t piece) {
  return store ? store->store->LastTable(layer, piece) : nullptr;
}

bool ds41_expert_store_prefetch(ds41_expert_store* store, uint32_t layer,
                                const int32_t* experts, uint32_t count,
                                bool wide) {
  return store && store->store->Prefetch(layer, experts, count, wide);
}

bool ds41_expert_store_predict(ds41_expert_store* store, uint32_t layer,
                               hipEvent_t done, const int32_t* ids,
                               uint32_t count, bool wide, bool decode) {
  return store && store->store->Predict(layer, done, ids, count, wide, decode);
}

void ds41_expert_store_expect(ds41_expert_store* store, uint32_t layer) {
  if (store)
    store->store->Expect(layer);
}

void ds41_expert_store_predict_flush(ds41_expert_store* store) {
  if (store)
    store->store->PredictFlush();
}

bool ds41_expert_store_tracing(const ds41_expert_store* store) {
  return store && store->store->Tracing();
}

void ds41_expert_store_trace_prediction(ds41_expert_store* store,
                                        uint32_t layer, uint32_t lead,
                                        const int32_t* ids, uint32_t n_tokens,
                                        uint32_t k) {
  if (store)
    store->store->TracePrediction(layer, lead, ids, n_tokens, k);
}

bool ds41_expert_store_prefetch_idle(const ds41_expert_store* store) {
  return store ? store->store->PrefetchIdle() : true;
}

ds41_expert_store_stats ds41_expert_store_get_stats(
    const ds41_expert_store* store) {
  return store ? store->store->GetStats() : ds41_expert_store_stats{};
}

void ds41_expert_store_log(const ds41_expert_store* store) {
  if (store)
    store->store->Log();
}

double ds41_expert_store_read_rate(const ds41_expert_store_stats& stats) {
  constexpr double kDefaultReadBytesPerNs = 2.0;
  return stats.seed_read_ns ? static_cast<double>(stats.seed_read_bytes) /
                                  static_cast<double>(stats.seed_read_ns)
                            : kDefaultReadBytesPerNs;
}

ds41_expert_pass_wait ds41_expert_store_pass_wait(
    const ds41_expert_store_stats& stats) {
  if (stats.narrow_passes)
    return {true, static_cast<double>(stats.narrow_read_wait_ns) /
                      static_cast<double>(stats.narrow_passes)};
  /* The ranking seeds the most routed experts first, so a pass reads about a
   * quarter of the bytes the cache misses (UD-IQ2_XXS missing 37%: 13.5 GiB
   * estimated, 13 measured; UD-Q2_K_XL missing 5%: 2.2 and 1.8). */
  constexpr double kPassShare = 0.25;
  if (stats.cache_bytes >= stats.total_expert_bytes)
    return {};
  return {false, kPassShare *
                     static_cast<double>(stats.total_expert_bytes -
                                         stats.cache_bytes) /
                     ds41_expert_store_read_rate(stats)};
}

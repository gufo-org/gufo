// Exercise streaming from two synthetic shards with a deliberately small
// cache. Verify the bytes consumed by kernels, eviction and I/O failure.
#include "runtime/expert_store.h"

#include <hip/hip_runtime_api.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "runtime/model_data_internal.h"

namespace {

constexpr std::array<uint64_t, 3> kSizes{512, 768, 1024};

/* Expert bytes of one projection; the mixed fixture halves odd layers, as
 * the real builds mix quantization types of different block sizes. */
uint64_t Size(bool mixed, uint32_t layer, uint32_t projection) {
  return mixed && layer % 2 ? kSizes[projection] / 2 : kSizes[projection];
}

uint8_t Byte(uint32_t layer, uint32_t projection, uint32_t expert,
             uint64_t index) {
  return static_cast<uint8_t>(layer * 13 + projection * 31 + expert * 7 +
                              index * 3);
}

/* The rows of every expert a TP2 rank holds. */
struct Rows {
  static constexpr uint32_t kAll = 8;
  uint32_t first = 0;
  uint32_t count = kAll;
};

struct Fixture {
  ds41_model model{};
  ds41_weights weights{};
  std::array<std::array<ds41_tensor, 3>, DS41_N_LAYER> tensors{};
  std::array<int, 2> fds{-1, -1};
  bool ok = true;

  explicit Fixture(bool mixed = false, uint32_t experts = DS41_MAX_EXPERT) {
    weights.n_expert = experts;
    for (int& fd : fds) {
      char path[] = "/tmp/gufo-ds41-experts-XXXXXX";
      fd = mkstemp(path);
      if (fd < 0) {
        ok = false;
        return;
      }
      (void)unlink(path);
    }
    model.n_shards = 2;
    model.shard_fd[0] = fds[0];
    model.shard_fd[1] = fds[1];
    // A gap between virtual shard ranges, as in the real loader.
    model.shard_offset[1] = 1ull << 28;
    // Deliberately unaligned shard data makes the last expert end at an
    // unaligned EOF, exercising direct reads that cover an aligned superset.
    std::array<uint64_t, 2> offsets{64, 64};
    for (uint32_t layer = 0; layer < DS41_N_LAYER && ok; ++layer) {
      const uint32_t shard = layer >= DS41_N_LAYER / 2 ? 1 : 0;
      auto& w = weights.layer[layer];
      w.ffn_gate_exps = &tensors[layer][0];
      w.ffn_up_exps = &tensors[layer][1];
      w.ffn_down_exps = &tensors[layer][2];
      for (uint32_t p = 0; p < 3 && ok; ++p) {
        auto& tensor = tensors[layer][p];
        tensor.abs_offset = model.shard_offset[shard] + offsets[shard];
        const uint64_t size = Size(mixed, layer, p);
        tensor.bytes = size * experts;
        std::vector<uint8_t> bytes(tensor.bytes);
        for (uint32_t e = 0; e < experts; ++e)
          for (uint64_t i = 0; i < size; ++i)
            bytes[e * size + i] = Byte(layer, p, e, i);
        ok = pwrite(fds[shard], bytes.data(), bytes.size(),
                    static_cast<off_t>(offsets[shard])) ==
             static_cast<ssize_t>(bytes.size());
        offsets[shard] += tensor.bytes;
      }
    }
    model.shard_size[0] = offsets[0];
    model.shard_size[1] = offsets[1];
  }

  /* Narrows every expert tensor to `rows`, as ds41_tensor_take_rank_rows
   * does: the experts' parts then lie a whole expert apart in the file. */
  void Take(const Rows& rows) {
    for (auto& layer : tensors)
      for (ds41_tensor& t : layer) {
        const uint64_t row_bytes = t.bytes / weights.n_expert / Rows::kAll;
        t.dim[1] = rows.count;
        t.dim[2] = weights.n_expert;
        t.full_rows = Rows::kAll;
        t.first_row = rows.first;
        t.abs_offset += rows.first * row_bytes;
        t.bytes = row_bytes * rows.count * weights.n_expert;
      }
  }

  ~Fixture() {
    for (int fd : fds)
      if (fd >= 0)
        (void)close(fd);
  }
};

bool CheckStage(uint32_t layer, const std::vector<int32_t>& ids,
                const std::array<const void*, 3>& table, bool mixed = false,
                const Rows& part = {}) {
  for (uint32_t p = 0; p < 3; ++p) {
    const auto* const* entries = static_cast<const uint8_t* const*>(table[p]);
    std::vector<const uint8_t*> rows(DS41_MAX_EXPERT);
    if (hipMemcpy(rows.data(), entries, rows.size() * sizeof(rows[0]),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return false;
    const uint64_t row_bytes = Size(mixed, layer, p) / Rows::kAll;
    std::vector<uint8_t> bytes(row_bytes * part.count);
    for (int32_t e : ids) {
      if (hipMemcpy(bytes.data(), rows[e], bytes.size(),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return false;
      for (uint64_t i = 0; i < bytes.size(); ++i)
        if (bytes[i] != Byte(layer, p, static_cast<uint32_t>(e),
                             part.first * row_bytes + i))
          return false;
    }
  }
  return true;
}

/* Copy of the device hit/miss rows of the last overlap. */
bool ReadRows(const int32_t* device, uint32_t rows, std::vector<int32_t>& out) {
  out.resize(rows);
  return hipMemcpy(out.data(), device, rows * sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
}

/* The read wait of a default pass: estimated from what the cache misses until
 * a pass was measured. It stays between 0.4 and 1.3 of the builds' waits:
 * low for UD-Q4_K_XL, whose passes read nearly all the encoder's misses. */
bool PassWait() {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0, kRate = 3.6;  // bytes/ns
  struct Case {
    const char* name;
    double cache_gib, total_gib, seconds;
  };
  constexpr Case kCases[] = {
      {"UD-IQ2_XXS, 92 GiB cached", 92, 146.1, 3.8},
      {"UD-Q2_K_XL, 169 GiB cached", 169, 178, 0.6},
      {"UD-Q4_K_XL, 160 GiB cached", 160, 268.9, 13.0},
      {"every expert cached", 146.1, 146.1, 0},
  };
  bool ok = true;
  for (const Case& c : kCases) {
    ds41_expert_store_stats stats;
    stats.cache_bytes = static_cast<uint64_t>(c.cache_gib * kGiB);
    stats.total_expert_bytes = static_cast<uint64_t>(c.total_gib * kGiB);
    stats.seed_read_ns = 1000000000;
    stats.seed_read_bytes = static_cast<uint64_t>(kRate * 1e9);
    const auto cold = ds41_expert_store_pass_wait(stats);
    /* Measured passes replace the estimate, whatever their width. */
    stats.narrow_passes = 3;
    stats.narrow_tokens = 3 * 2048;
    stats.narrow_read_wait_ns = 6000000000;
    const auto measured = ds41_expert_store_pass_wait(stats);
    if (cold.measured || cold.ns < 0.4e9 * c.seconds ||
        cold.ns > 1.3e9 * c.seconds || !measured.measured ||
        measured.ns != 2e9) {
      std::fprintf(stderr, "pass wait: %s: cold %.2f s, measured %.2f s\n",
                   c.name, cold.ns / 1e9, c.seconds);
      ok = false;
    }
  }
  return ok;
}

/* A TP2 rank's store reads and caches its rows of each expert alone: seeded,
 * as a run of neighbouring misses, as misses taken into cache slots, and
 * prefetched, in both shards and with layers of different sizes. */
bool RankRows() {
  constexpr uint32_t kExperts = 16;
  constexpr uint64_t kExpertBytes = 512 + 768 + 1024;
  bool ok = true;
  const auto check = [&](bool pass, const char* label, const Rows& rows) {
    if (!pass)
      std::fprintf(stderr, "rank rows [%u, +%u) check failed: %s\n", rows.first,
                   rows.count, label);
    ok = pass && ok;
  };
  int32_t* routes = nullptr;
  if (hipMalloc(&routes, 16 * 6 * sizeof(int32_t)) != hipSuccess)
    return false;
  for (const Rows rows : {Rows{0, 3}, Rows{3, 5}})
    for (const bool seeded : {false, true}) {
      Fixture f(true, kExperts);
      f.Take(rows);
      const uint64_t own = kExpertBytes / Rows::kAll * rows.count;
      ds41_expert_store* store =
          f.ok ? ds41_expert_store_create(&f.model, &f.weights,
                                          seeded ? 0 : 4 * own)
               : nullptr;
      auto* handle = ds41_expert_store_handle(store);
      if (!store || !handle->Fit(uint64_t{1} << 30)) {
        check(false, "create and fit", rows);
        ds41_expert_store_destroy(store);
        continue;
      }
      if (!seeded) {
        (void)handle->Release(UINT64_MAX);
        (void)handle->Restore();
      }
      const auto run = [&](uint32_t layer, const std::vector<int32_t>& ids) {
        std::array<const void*, 3> table{};
        return hipMemcpy(routes, ids.data(), ids.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice) == hipSuccess &&
               ds41_expert_store_prepare(store, layer, routes,
                                         static_cast<uint32_t>(ids.size() / 6),
                                         &table[0], &table[1], &table[2]) &&
               CheckStage(layer, ids, table, true, rows);
      };
      std::vector<int32_t> all(kExperts * 6);
      for (size_t i = 0; i < all.size(); ++i)
        all[i] = static_cast<int32_t>(i % kExperts);
      for (const uint32_t layer : {0u, 1u, DS41_N_LAYER - 1})
        check(run(layer, all), "every expert of a layer", rows);
      for (int i = 0; i < 3; ++i)
        check(run(2, {5, 6, 7, 5, 6, 7}), "neighbouring experts", rows);
      const int32_t next[]{4, 5, 15};
      const bool submitted = ds41_expert_store_prefetch(store, 3, next, 3);
      for (int i = 0; i < 2000 && !ds41_expert_store_prefetch_idle(store); ++i)
        usleep(1000);
      check(submitted != seeded, "prefetch of uncached experts", rows);
      check(run(3, {4, 5, 15, 4, 5, 15}), "prefetched experts", rows);
      const auto stats = ds41_expert_store_get_stats(store);
      check(stats.total_expert_bytes ==
                (DS41_N_LAYER / 2 * 3) * kExperts * own / 2,
            "the rank's bytes alone", rows);
      check(seeded ? stats.bytes_read == 0 : stats.bytes_read > 0,
            "reads only what is not cached", rows);
      ds41_expert_store_destroy(store);
    }
  (void)hipFree(routes);
  return ok;
}

/* A part of each expert must lie inside its expert and the last part inside
 * the shard. */
bool PieceBounds() {
  using gufo::expert_stream::FindPiece;
  gufo::expert_stream::Shard shard;
  shard.file = 0;
  shard.offset = 1000;
  shard.size = 400;
  gufo::expert_stream::Piece piece;
  const auto found = [&](uint64_t at, uint64_t bytes, uint64_t stride) {
    return FindPiece(&shard, 1, at, bytes, 4, &piece, stride);
  };
  return found(1000, 400, 0) && piece.bytes == 100 && piece.stride == 100 &&
         found(1060, 160, 100) && piece.offset == 60 && piece.bytes == 40 &&
         piece.stride == 100 &&
         !found(1061, 160, 100) &&  // ends past the shard
         !found(1000, 400, 99) && !found(1000, 401, 0);
}

}  // namespace

int main() {
  if (!PassWait() || !PieceBounds())
    return 1;
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  if (!RankRows())
    return 1;
  Fixture f;
  if (!f.ok)
    return 1;
  constexpr uint64_t kSlot = 512 + 768 + 1024;
  ds41_expert_store* store =
      ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  int32_t* routes = nullptr;
  if (!store || hipMalloc(&routes, 1024 * 6 * sizeof(int32_t)) != hipSuccess)
    return 1;
  std::array<const void*, 3> stage{};
  const auto run = [&](uint32_t layer, const std::vector<int32_t>& ids) {
    if (ids.empty() || ids.size() % 6 || ids.size() > 1024 * 6 ||
        hipMemcpy(routes, ids.data(), ids.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice) != hipSuccess)
      return false;
    return ds41_expert_store_prepare(store, layer, routes,
                                     static_cast<uint32_t>(ids.size() / 6),
                                     &stage[0], &stage[1], &stage[2]) &&
           CheckStage(layer, ids, stage);
  };
  bool ok = true;
  const auto check = [&](bool pass, const char* label) {
    if (!pass)
      std::fprintf(stderr, "expert store check failed: %s\n", label);
    ok = pass && ok;
  };
  // Fit fills the cache within the limit; most checks start from an empty
  // one that misses refill.
  constexpr uint64_t kAmpleGrant = uint64_t{1} << 40;
  const auto fit = [&](ds41_expert_store* s) {
    return s && ds41_expert_store_handle(s)->Fit(kAmpleGrant);
  };
  const auto fit_empty = [&](ds41_expert_store* s) {
    if (!fit(s))
      return false;
    auto* handle = ds41_expert_store_handle(s);
    (void)handle->Release(UINT64_MAX);
    return handle->Restore() > 0 && handle->GetStats().cache_bytes == 0;
  };
  check(fit_empty(store), "fit, then empty");
  check(run(0, {0, 1, 2, 3, 1, 2}), "cold stage bytes");
  const auto cold = ds41_expert_store_get_stats(store);
  check(cold.uses == 6 && cold.hits == 0 && cold.bytes_read == 4 * kSlot,
        "cold stats");
  check(run(0, {2, 3, 0, 1, 2, 1}), "warm stage bytes");
  const auto warm = ds41_expert_store_get_stats(store);
  check(warm.hits == 6 && warm.bytes_read == cold.bytes_read, "warm stats");
  int overlaps = 0;
  const auto overlap = [](void* context, const ds41_expert_overlap*) {
    ++*static_cast<int*>(context);
    return true;
  };
  const std::vector<int32_t> hot{0, 1, 2, 3, 1, 2};
  (void)hipMemcpy(routes, hot.data(), hot.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  check(ds41_expert_store_prepare(store, 0, routes, 1, &stage[0], &stage[1],
                                  &stage[2], overlap, &overlaps) &&
            overlaps == 1 && CheckStage(0, hot, stage),
        "overlap with cache hits");
  const auto fail_overlap = [](void* context, const ds41_expert_overlap*) {
    ++*static_cast<int*>(context);
    return false;
  };
  const std::vector<int32_t> cold_overlap{7, 7, 7, 7, 7, 7};
  (void)hipMemcpy(routes, cold_overlap.data(),
                  cold_overlap.size() * sizeof(int32_t), hipMemcpyHostToDevice);
  check(!ds41_expert_store_prepare(store, 1, routes, 1, &stage[0], &stage[1],
                                   &stage[2], fail_overlap, &overlaps) &&
            overlaps == 2 && run(1, cold_overlap),
        "failed overlap drains reads");
  // Repeated use of a new expert must eventually evict a colder entry, and
  // its three matrices must remain correct when read from the second shard.
  for (int i = 0; i < 3; ++i)
    check(run(25, {9, 9, 9, 9, 9, 9}), "eviction stage bytes");
  const auto evicted = ds41_expert_store_get_stats(store);
  check(evicted.hits > warm.hits && evicted.cache_bytes == 4 * kSlot,
        "eviction stats");
  // A mixed batch reports the hit and miss rows of a split launch.
  {
    ds41_expert_overlap info{};
    const auto capture = [](void* context, const ds41_expert_overlap* seen) {
      if (seen)
        *static_cast<ds41_expert_overlap*>(context) = *seen;
      return true;
    };
    const std::vector<int32_t> mixed{9, 9, 9, 20, 20, 21};
    (void)hipMemcpy(routes, mixed.data(), mixed.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice);
    std::array<const void*, 3> split_stage{};
    check(ds41_expert_store_prepare(store, 25, routes, 1, &split_stage[0],
                                    &split_stage[1], &split_stage[2], capture,
                                    &info) &&
              CheckStage(25, mixed, split_stage),
          "split stage bytes");
    std::vector<int32_t> hit, miss;
    check(info.miss_rows == 3 && info.rows == 6 && info.hit_ids &&
              info.miss_ids && ReadRows(info.hit_ids, 6, hit) &&
              ReadRows(info.miss_ids, 6, miss) &&
              hit == std::vector<int32_t>{9, 9, 9, -1, -1, -1} &&
              miss == std::vector<int32_t>{-1, -1, -1, 20, 20, 21},
          "split rows");
  }
  const std::vector<int32_t> invalid{0, 1, 2, 3, 4, 384};
  (void)hipMemcpy(routes, invalid.data(), invalid.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  check(!ds41_expert_store_prepare(store, 0, routes, 1, &stage[0], &stage[1],
                                   &stage[2]),
        "invalid route");
  // A prefill scan fills empty slots and promotes its final rows. Once full,
  // another scan does not displace the working set for one-use experts.
  ds41_expert_store_destroy(store);
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit_empty(store), "fit, then empty");
  std::vector<int32_t> scan(32 * 6);
  for (int i = 0; i < 16 * 6; ++i)
    scan[i] = i;
  for (int i = 16 * 6; i < 32 * 6; ++i)
    scan[i] = 200;
  check(store && run(5, scan), "first scan stage bytes");
  auto before = ds41_expert_store_get_stats(store);
  check(run(5, {200, 200, 200, 200, 200, 200}), "promoted stage bytes");
  auto after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 6, "last-row promotion");
  for (int i = 0; i < 16 * 6; ++i)
    scan[i] = 100 + i;
  check(run(6, scan), "second scan stage bytes");
  before = ds41_expert_store_get_stats(store);
  check(run(6, {100, 100, 100, 100, 100, 100}), "one-use stage bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits == before.hits, "scan-resistant admission");
  ds41_expert_store_destroy(store);
  // A batch's own hits are never evicted for its misses: the admission copy
  // lands before the batch's kernels read the table. Expert 0 of layer 10
  // decays to the lowest score while layer 15 stays hot, then a batch routes
  // it with a new expert that outscores it.
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit_empty(store), "fit, then empty");
  check(store && run(10, {0, 0, 0, 0, 0, 0}) && run(15, {1, 1, 2, 2, 3, 3}),
        "routed victim setup");
  const std::vector<int32_t> hot15{1, 1, 2, 2, 3, 3};
  bool aged = true;
  for (int i = 0; i < 4000 && aged; ++i)
    aged = hipMemcpy(routes, hot15.data(), hot15.size() * sizeof(int32_t),
                     hipMemcpyHostToDevice) == hipSuccess &&
           ds41_expert_store_prepare(store, 15, routes, 1, &stage[0], &stage[1],
                                     &stage[2]);
  check(aged, "routed victim aging");
  check(run(10, {0, 9, 9, 9, 9, 9}), "routed hit kept with an admitted miss");
  ds41_expert_store_destroy(store);
  // Frequency classes: expert 0, routed in eight batches, outlasts expert 9,
  // routed once and more recently (LRU would evict expert 0).
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit_empty(store), "fit, then empty");
  bool frequent = store != nullptr;
  for (int i = 0; i < 8 && frequent; ++i)
    frequent = run(5, {0, 0, 0, 0, 0, 0});
  frequent = frequent && run(5, {9, 9, 9, 9, 9, 9});
  for (int i = 0; i < 6 && frequent; ++i)
    frequent = run(5, {1, 1, 1, 2, 2, 2});
  check(frequent && run(5, {3, 3, 3, 3, 3, 3}), "frequency class setup");
  before = ds41_expert_store_get_stats(store);
  check(run(5, {0, 0, 0, 0, 0, 0}), "frequent expert stage bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 6, "frequent expert kept");
  check(run(5, {9, 9, 9, 9, 9, 9}), "one-batch expert stage bytes");
  check(ds41_expert_store_get_stats(store).hits == after.hits,
        "one-batch expert evicted first");
  ds41_expert_store_destroy(store);
  // Background prefetch: the listed experts stage without a prepare, the
  // next prepare of that layer adopts them without re-reading, and any other
  // layer drops the job and reads its own experts again.
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit_empty(store), "fit, then empty");
  check(store && run(0, {0, 1, 2, 3, 1, 2}), "prefetch setup stage bytes");
  const auto sweep_base = ds41_expert_store_get_stats(store);
  const auto idle = [](const ds41_expert_store* s) {
    for (int i = 0; i < 2000 && !ds41_expert_store_prefetch_idle(s); ++i)
      usleep(1000);
    return ds41_expert_store_prefetch_idle(s);
  };
  const int32_t none[]{7};
  const int32_t first[]{5, 9};
  const int32_t second[]{7, 8};
  check(ds41_expert_store_prefetch(store, 3, none, 1) == false,
        "prefetch before the layer is expected");
  check(ds41_expert_store_prefetch(store, 1, first, 2) && idle(store),
        "prefetch submits and drains");
  auto stats = ds41_expert_store_get_stats(store);
  check(stats.bytes_read == sweep_base.bytes_read,
        "drained prefetch not folded yet");
  check(run(1, {5, 9, 5, 9, 5, 9}), "adopted prefetch stage bytes");
  stats = ds41_expert_store_get_stats(store);
  check(stats.bytes_read - sweep_base.bytes_read == 2 * kSlot &&
            stats.prefetch_bytes - sweep_base.prefetch_bytes == 2 * kSlot,
        "adoption reads each expert once");
  check(run(2, {30, 30, 30, 30, 30, 30}), "unrelated layer stage bytes");
  stats = ds41_expert_store_get_stats(store);
  const uint64_t after_two = stats.bytes_read;
  check(ds41_expert_store_prefetch(store, 3, second, 2) && idle(store),
        "second prefetch submits and drains");
  check(run(4, {11, 11, 11, 11, 11, 11}), "overtaking layer stage bytes");
  stats = ds41_expert_store_get_stats(store);
  check(stats.prefetch_dropped_bytes == 2 * kSlot &&
            stats.bytes_read - after_two == 2 * kSlot + kSlot,
        "overtaken prefetch dropped and reread");
  check(run(3, {7, 7, 7, 7, 7, 7}), "dropped prefetch expert stage bytes");
  stats = ds41_expert_store_get_stats(store);
  check(stats.prefetch_dropped_bytes == 2 * kSlot &&
            stats.prefetch_bytes == 2 * kSlot,
        "dropped bytes never counted as consumed");
  ds41_expert_store_destroy(store);
  // A prefill-scale (wide) prefetch stages a large expert set that a
  // batch-scale prepare adopts without rereading; a small batch drops it. A
  // set wider than the stage half keeps the experts with the most predicted
  // routes: 100-147 twice, the rest once, and the batch routes 100-107.
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit_empty(store), "fit, then empty");
  {
    std::vector<int32_t> all(DS41_MAX_EXPERT);
    for (uint32_t e = 0; e < DS41_MAX_EXPERT; ++e)
      all[e] = static_cast<int32_t>(e);
    std::vector<int32_t> heavy = all;
    for (int32_t e = 100; e < 148; ++e)
      heavy.push_back(e);
    std::vector<int32_t> scan(1024 * 6);
    for (uint32_t i = 0; i < scan.size(); ++i)
      scan[i] = static_cast<int32_t>(100 + i % 8);
    check(store && run(0, scan), "wide source layer stage bytes");
    check(
        ds41_expert_store_prefetch(store, 1, heavy.data(),
                                   static_cast<uint32_t>(heavy.size()), true) &&
            idle(store),
        "wide prefetch submits and drains");
    stats = ds41_expert_store_get_stats(store);
    const uint64_t demand_only = stats.bytes_read;
    constexpr uint32_t kHalf = 48;  // one parity half of the compact stage
    check(run(1, scan), "wide adoption stage bytes");
    stats = ds41_expert_store_get_stats(store);
    check(stats.bytes_read - demand_only == kHalf * kSlot &&
              stats.prefetch_bytes == kHalf * kSlot,
          "batch-scale prepare adopts the most-routed experts of a truncated "
          "wide prefetch");
    check(run(2, scan), "wide drop source layer stage bytes");
    check(ds41_expert_store_prefetch(store, 3, all.data(), DS41_MAX_EXPERT,
                                     true) &&
              idle(store),
          "second wide prefetch submits and drains");
    stats = ds41_expert_store_get_stats(store);
    const uint64_t reswept = stats.bytes_read;
    const std::vector<int32_t> one{40, 40, 40, 40, 40, 40};
    check(run(3, one), "small batch after wide stage bytes");
    stats = ds41_expert_store_get_stats(store);
    check(stats.bytes_read == reswept + kSlot + kHalf * kSlot &&
              stats.prefetch_dropped_bytes == kHalf * kSlot,
          "small batch drops the wide prefetch");
  }
  ds41_expert_store_destroy(store);
  char histogram_path[] = "/tmp/gufo-ds41-histogram-XXXXXX";
  const int histogram = mkstemp(histogram_path);
  const char data[] =
      "DS41_EXPERT_HISTOGRAM_V1\n4 12 50\n4 13 10\n5 14 40\n6 15 1\n";
  check(histogram >= 0 &&
            write(histogram, data, sizeof(data) - 1) == sizeof(data) - 1,
        "write histogram");
  if (histogram >= 0)
    (void)close(histogram);
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot, 0,
                                   histogram_path);
  check(fit(store), "seed histogram");
  (void)unlink(histogram_path);
  before = ds41_expert_store_get_stats(store);
  check(before.uses == 0 && before.bytes_read == 0,
        "seed excluded from inference statistics");
  check(run(4, {12, 13, 12, 13, 12, 13}), "seeded stage bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits == 6 && after.bytes_read == 0, "seeded cache hits");
  before = after;
  check(run(5, {14, 14, 14, 14, 14, 14}), "global ranked seed bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 6, "higher ranked layer seeded first");
  before = after;
  check(run(6, {15, 15, 15, 15, 15, 15}), "last ranked expert bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 6, "seed fills the whole cache");
  ds41_expert_store_destroy(store);
  // Experts the ranking leaves out fill the rest of the seed, interleaved
  // across layers: expert 0 of layers 0 and 1 after the one ranked expert.
  char partial_path[] = "/tmp/gufo-ds41-histogram-XXXXXX";
  const int partial = mkstemp(partial_path);
  const char partial_data[] = "DS41_EXPERT_HISTOGRAM_V1\n4 12 50\n";
  check(
      partial >= 0 && write(partial, partial_data, sizeof(partial_data) - 1) ==
                          sizeof(partial_data) - 1,
      "write partial histogram");
  if (partial >= 0)
    (void)close(partial);
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot, 0,
                                   partial_path);
  check(fit(store), "seed partial histogram");
  (void)unlink(partial_path);
  before = ds41_expert_store_get_stats(store);
  check(run(4, {12, 12, 12, 12, 12, 12}) && run(0, {0, 0, 0, 0, 0, 0}) &&
            run(1, {0, 0, 0, 0, 0, 0}),
        "unranked seeded stage bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 18 && after.bytes_read == before.bytes_read,
        "seed fills the cache past the ranking");
  ds41_expert_store_destroy(store);
  store = ds41_expert_store_create(&f.model, &f.weights, 4 * kSlot);
  check(fit(store), "seed built-in ranking");
  before = ds41_expert_store_get_stats(store);
  check(run(26, {116, 116, 116, 116, 116, 116}), "built-in seeded stage bytes");
  after = ds41_expert_store_get_stats(store);
  check(after.hits - before.hits == 6 && after.bytes_read == before.bytes_read,
        "built-in ranked expert is resident");
  check(run(39, {383, 383, 383, 383, 383, 383}), "unaligned EOF stage bytes");
  ds41_expert_store_log(store);
  // A short read must fail the evaluation, not admit uninitialized bytes.
  check(ftruncate(f.fds[1], 0) == 0, "truncate fixture");
  const std::vector<int32_t> absent{20, 21, 22, 23, 24, 25};
  (void)hipMemcpy(routes, absent.data(), absent.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  check(!ds41_expert_store_prepare(store, 30, routes, 1, &stage[0], &stage[1],
                                   &stage[2]),
        "short read");
  ds41_expert_store_destroy(store);
  // Layers with different expert sizes share the compact prefetch stage. A
  // wide job for the next layer must leave the rows this layer adopted
  // intact, so rows are strided by the largest expert of any layer.
  {
    Fixture m(true);
    check(m.ok, "mixed-size fixture");
    store = ds41_expert_store_create(&m.model, &m.weights, 4 * kSlot);
    check(fit_empty(store), "fit, then empty");
    std::vector<int32_t> all(DS41_MAX_EXPERT);
    for (uint32_t e = 0; e < DS41_MAX_EXPERT; ++e)
      all[e] = static_cast<int32_t>(e);
    std::vector<int32_t> adopted(1024 * 6);
    for (uint32_t i = 0; i < adopted.size(); ++i)
      adopted[i] = static_cast<int32_t>(i % 96);  // one parity half
    const auto prepare = [&](uint32_t layer, const std::vector<int32_t>& ids) {
      return hipMemcpy(routes, ids.data(), ids.size() * sizeof(int32_t),
                       hipMemcpyHostToDevice) == hipSuccess &&
             ds41_expert_store_prepare(store, layer, routes,
                                       static_cast<uint32_t>(ids.size() / 6),
                                       &stage[0], &stage[1], &stage[2]);
    };
    check(store && prepare(1, adopted), "mixed source layer");
    check(ds41_expert_store_prefetch(store, 2, all.data(), DS41_MAX_EXPERT,
                                     true) &&
              idle(store),
          "mixed wide prefetch of the larger layer");
    check(prepare(2, adopted) && CheckStage(2, adopted, stage, true),
          "mixed wide adoption stage bytes");
    check(ds41_expert_store_prefetch(store, 3, all.data(), DS41_MAX_EXPERT,
                                     true) &&
              idle(store),
          "mixed wide prefetch of the smaller next layer");
    check(CheckStage(2, adopted, stage, true),
          "next layer's prefetch keeps the adopted rows");
    ds41_expert_store_destroy(store);
    // Half-size experts take half-size slots (1,280 bytes after alignment):
    // the cache of four large experts holds seven of them, and a large
    // expert never takes a small slot.
    store = ds41_expert_store_create(&m.model, &m.weights, 4 * kSlot);
    check(fit_empty(store), "fit, then empty");
    const std::vector<int32_t> seven{0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4};
    check(store && prepare(1, seven) && CheckStage(1, seven, stage, true),
          "small experts cold");
    auto sized = ds41_expert_store_get_stats(store);
    check(prepare(1, seven) && CheckStage(1, seven, stage, true),
          "small experts warm");
    auto resized = ds41_expert_store_get_stats(store);
    check(resized.hits - sized.hits == seven.size() &&
              resized.bytes_read == sized.bytes_read &&
              resized.cache_bytes == 7 * 1280,
          "small slots hold more experts");
    const std::vector<int32_t> large{0, 0, 0, 0, 0, 0};
    check(prepare(0, large) && prepare(0, large) &&
              CheckStage(0, large, stage, true),
          "large expert stage bytes");
    sized = resized;
    resized = ds41_expert_store_get_stats(store);
    check(resized.hits == sized.hits && resized.cache_bytes == 7 * 1280,
          "large expert streams instead of taking a small slot");
    ds41_expert_store_destroy(store);
  }
  // An expert-pruned build reads its own expert spans, rejects ids past its
  // count, and seeds without a ranking when its kept experts are unknown.
  {
    Fixture pruned(false, 192);
    check(pruned.ok, "pruned fixture");
    store = ds41_expert_store_create(&pruned.model, &pruned.weights, 4 * kSlot);
    check(fit(store), "pruned seed");
    check(run(0, {0, 0, 0, 0, 0, 0}), "pruned seeded stage bytes");
    check(ds41_expert_store_get_stats(store).hits == 6,
          "pruned seed interleaves layers");
    check(run(39, {191, 100, 191, 100, 191, 100}),
          "pruned last expert stage bytes");
    const std::vector<int32_t> past{192, 0, 0, 0, 0, 0};
    (void)hipMemcpy(routes, past.data(), past.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice);
    check(!ds41_expert_store_prepare(store, 2, routes, 1, &stage[0], &stage[1],
                                     &stage[2]),
          "pruned rejects experts past its count");
    ds41_expert_store_destroy(store);
  }
  (void)hipFree(routes);
  std::printf("expert store: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

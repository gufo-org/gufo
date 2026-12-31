// Exercise the model-neutral expert store on shapes DeepSeek V4.1 does not
// have: a fused gate_up + down layout (two pieces) and a one-piece layout,
// with layer sizes that differ, through the store's own API only.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"
#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/releasable.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace {

using gufo::expert_stream::Layout;
using gufo::expert_stream::Overlap;
using gufo::expert_stream::Piece;
using gufo::expert_stream::Policy;
using gufo::expert_stream::Ranked;
using gufo::expert_stream::Store;

uint8_t Byte(uint32_t layer, uint32_t piece, uint32_t expert, uint64_t index) {
  return static_cast<uint8_t>(layer * 13 + piece * 31 + expert * 7 + index * 3);
}

/* `layers` layers of `experts` experts, each with pieces of `sizes[layer]`
 * bytes, written to two files (even layers to the first, odd to the second)
 * at unaligned offsets. */
struct Model {
  Layout layout;
  std::vector<std::vector<uint64_t>> sizes;  // [layer][piece]
  std::filesystem::path paths[2];
  gufo::platform::PlatformFile files[2] = {gufo::platform::kInvalidFile,
                                           gufo::platform::kInvalidFile};
  bool ok = true;

  Model(uint32_t experts, uint32_t top_k,
        std::vector<std::vector<uint64_t>> piece_sizes)
      : sizes(std::move(piece_sizes)) {
    layout.experts = experts;
    layout.top_k = top_k;
    layout.pieces = static_cast<uint32_t>(sizes[0].size());
    layout.max_batch_tokens = 64;
    static int models = 0;
    const std::string stem = "gufo-expert-stream-" +
                             std::to_string(gufo::platform::ProcessId()) + "-" +
                             std::to_string(models++);
    std::ofstream out[2];
    for (int f = 0; f < 2; ++f) {
      paths[f] = std::filesystem::temp_directory_path() /
                 (stem + "-" + std::to_string(f));
      out[f].open(paths[f], std::ios::binary | std::ios::trunc);
      ok = ok && out[f].good();
    }
    uint64_t offsets[2] = {96, 96};
    for (int f = 0; f < 2 && ok; ++f)
      out[f].write(std::string(offsets[f], '\0').data(), offsets[f]);
    for (uint32_t l = 0; l < sizes.size() && ok; ++l) {
      const uint32_t file = l % 2;
      std::vector<Piece> pieces;
      for (uint32_t p = 0; p < layout.pieces && ok; ++p) {
        const uint64_t size = sizes[l][p];
        std::vector<char> bytes(size * experts + 8);  // a gap between tensors
        for (uint32_t e = 0; e < experts; ++e)
          for (uint64_t i = 0; i < size; ++i)
            bytes[e * size + i] = static_cast<char>(Byte(l, p, e, i));
        ok = static_cast<bool>(out[file].write(
            bytes.data(), static_cast<std::streamsize>(bytes.size())));
        pieces.push_back({gufo::platform::kInvalidFile, offsets[file], size});
        offsets[file] += bytes.size();
      }
      layout.layers.push_back(pieces);
    }
    for (int f = 0; f < 2 && ok; ++f) {
      out[f].close();
      files[f] = gufo::platform::OpenReadFile(paths[f]);
      ok = gufo::platform::FileValid(files[f]);
    }
    for (uint32_t l = 0; l < layout.layers.size() && ok; ++l)
      for (Piece& piece : layout.layers[l])
        piece.file = files[l % 2];
  }
  ~Model() {
    for (int f = 0; f < 2; ++f) {
      if (gufo::platform::FileValid(files[f]))
        gufo::platform::CloseFile(files[f]);
      std::error_code ec;
      std::filesystem::remove(paths[f], ec);
    }
  }
  uint64_t Slot(uint32_t layer) const {
    uint64_t bytes = 0;
    for (uint64_t size : sizes[layer])
      bytes += size;
    return (bytes + 255) / 256 * 256;
  }
};

/* Every routed expert's pieces read back through the tables equal the
 * file's bytes. */
bool CheckTables(const Model& m, uint32_t layer,
                 const std::vector<int32_t>& ids, const void* const* tables) {
  for (uint32_t p = 0; p < m.layout.pieces; ++p) {
    std::vector<const uint8_t*> rows(m.layout.experts);
    if (!tables[p] ||
        hipMemcpy(rows.data(), tables[p], rows.size() * sizeof(rows[0]),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return false;
    std::vector<uint8_t> bytes(m.sizes[layer][p]);
    for (int32_t e : ids) {
      if (e < 0)
        continue;
      if (hipMemcpy(bytes.data(), rows[e], bytes.size(),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return false;
      for (uint64_t i = 0; i < bytes.size(); ++i)
        if (bytes[i] != Byte(layer, p, static_cast<uint32_t>(e), i))
          return false;
    }
  }
  return true;
}

bool ok = true;
void Check(bool pass, const char* label) {
  if (!pass)
    std::fprintf(stderr, "expert stream check failed: %s\n", label);
  ok = pass && ok;
}

struct Runner {
  const Model& m;
  Store& store;
  int32_t* routes = nullptr;
  const void* tables[gufo::expert_stream::kMaxPieces] = {};
  hipStream_t stream = nullptr;
  uint32_t width = 0;  // Prepare's route_width; 0 = top_k

  bool Run(uint32_t layer, const std::vector<int32_t>& rows,
           bool (*overlap)(void*, const Overlap*) = nullptr,
           void* context = nullptr) {
    const uint32_t top_k = m.layout.top_k;
    const uint32_t row = width ? width : top_k;
    if (rows.empty() || rows.size() % row ||
        hipMemcpyAsync(routes, rows.data(), rows.size() * sizeof(int32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        !store.Prepare(layer, routes, static_cast<uint32_t>(rows.size() / row),
                       tables, overlap, context, nullptr, stream, width))
      return false;
    // Only the first top_k of each row are routed and have table rows.
    std::vector<int32_t> ids;
    for (size_t i = 0; i < rows.size(); ++i)
      if (i % row < top_k)
        ids.push_back(rows[i]);
    if (!stream)
      return CheckTables(m, layer, ids, tables);
    // Read the tables back on the caller's stream, ordered after Prepare's
    // copies, and through the margin past every routed expert.
    for (uint32_t p = 0; p < m.layout.pieces; ++p) {
      std::vector<const uint8_t*> rows(m.layout.experts);
      if (hipMemcpyAsync(rows.data(), tables[p], rows.size() * sizeof(rows[0]),
                         hipMemcpyDeviceToHost, stream) != hipSuccess ||
          hipStreamSynchronize(stream) != hipSuccess)
        return false;
      std::vector<uint8_t> bytes(m.sizes[layer][p] +
                                 m.layout.read_margin_bytes);
      for (int32_t e : ids) {
        if (e < 0)
          continue;
        const uint64_t size =
            p + 1 == m.layout.pieces ? bytes.size() : m.sizes[layer][p];
        if (hipMemcpyAsync(bytes.data(), rows[e], size, hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
          return false;
        for (uint64_t i = 0; i < m.sizes[layer][p]; ++i)
          if (bytes[i] != Byte(layer, p, static_cast<uint32_t>(e), i))
            return false;
      }
    }
    return true;
  }
};

// Whether the store keeps its cache in device pages here, as it decides:
// virtual memory management and a device heap that covers host memory.
bool DevicePages() {
  int device = 0, vmm = 0;
  size_t heap_free = 0, heap_total = 0;
  const auto host = gufo::platform::QueryHostMemory();
  return hipGetDevice(&device) == hipSuccess &&
         hipDeviceGetAttribute(
             &vmm, hipDeviceAttributeVirtualMemoryManagementSupported,
             device) == hipSuccess &&
         vmm && hipMemGetInfo(&heap_free, &heap_total) == hipSuccess &&
         gufo::mem::HeapCoversHost(heap_total, host ? host->total_bytes : 0);
}

// A grant large enough that cache_limit_bytes alone bounds the cache.
constexpr uint64_t kAmpleGrant = uint64_t{1} << 40;

// Fit fills the cache; the checks of cold misses, admission and eviction
// start from an empty one that misses refill.
bool FitEmpty(Store& store) {
  const uint64_t stage = store.PendingStageBytes();
  if (!store.Fit(kAmpleGrant))
    return false;
  Check(stage > 0 && store.PendingStageBytes() == 0,
        "Fit buys the prefetch stage it reported");
  (void)store.Release(UINT64_MAX);
  return store.Restore() > 0 && store.GetStats().cache_bytes == 0;
}

void FusedLayout(int32_t* routes) {
  // Five layers of 100 experts, top 8, gate_up and down pieces; odd layers
  // are smaller, as a build mixing block types would be.
  std::vector<std::vector<uint64_t>> sizes;
  for (uint32_t l = 0; l < 5; ++l)
    sizes.push_back(l % 2 ? std::vector<uint64_t>{640, 320}
                          : std::vector<uint64_t>{1280, 640});
  Model m(100, 8, sizes);
  Check(m.ok, "fused fixture");
  if (!m.ok)
    return;
  const uint64_t slot = m.Slot(0);
  Policy policy;
  policy.cache_limit_bytes = 8 * slot;
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "fused create");
  if (!store)
    return;
  // What a load announces before there is a store: the prefetch rows are what
  // the store says is still to come, the demand rows are bounded by the layer.
  Policy demand = policy;
  demand.prefetch_stage_rows = 0;
  Check(gufo::expert_stream::StageBytes(m.layout, policy) -
                gufo::expert_stream::StageBytes(m.layout, demand) ==
            store->PendingStageBytes(),
        "announced prefetch stage");
  demand.demand_stage_rows = 1000;
  Check(gufo::expert_stream::StageBytes(m.layout, demand) == 100 * (1280 + 640),
        "announced demand stage");
  Check(FitEmpty(*store), "fused fit, then empty");
  Runner run{m, *store, routes};
  const std::vector<int32_t> first{0, 1, 2, 3, 4, 5, 6, 7};
  Check(run.Run(0, first), "fused cold bytes");
  const auto cold = store->GetStats();
  Check(cold.uses == 8 && cold.hits == 0 && cold.bytes_read == 8 * (1280 + 640),
        "fused cold stats");
  Check(run.Run(0, {7, 6, 5, 4, 3, 2, 1, 0}), "fused warm bytes");
  const auto warm = store->GetStats();
  Check(warm.hits == 8 && warm.bytes_read == cold.bytes_read,
        "fused warm stats");
  // A cached expert's pieces sit back to back in its slot.
  {
    std::vector<const uint8_t*> gate_up(100), down(100);
    Check(hipMemcpy(gate_up.data(), run.tables[0], 100 * sizeof(void*),
                    hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(down.data(), run.tables[1], 100 * sizeof(void*),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              down[3] == gate_up[3] + 1280,
          "fused slot layout");
  }
  // The overlap sees both pieces' tables and the split hit and miss rows.
  {
    Overlap info{};
    const void* seen[2] = {};
    struct Capture {
      Overlap* info;
      const void** seen;
    } capture{&info, seen};
    const auto callback = [](void* context, const Overlap* overlap) {
      auto* c = static_cast<Capture*>(context);
      *c->info = *overlap;
      c->seen[0] = overlap->table[0];
      c->seen[1] = overlap->table[1];
      return true;
    };
    const std::vector<int32_t> mixed{0, 1, 2, 3, 50, 51, 52, -1};
    Check(run.Run(0, mixed, callback, &capture), "fused split bytes");
    std::vector<int32_t> hit(8), miss(8);
    Check(info.rows == 8 && info.miss_rows == 3 && info.hit_ids &&
              info.miss_ids &&
              hipMemcpy(hit.data(), info.hit_ids, 8 * sizeof(int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(miss.data(), info.miss_ids, 8 * sizeof(int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hit == std::vector<int32_t>{0, 1, 2, 3, -1, -1, -1, -1} &&
              miss == std::vector<int32_t>{-1, -1, -1, -1, 50, 51, 52, -1} &&
              seen[0] == run.tables[0] && seen[1] == run.tables[1],
          "fused split rows");
  }
  // A smaller layer's experts share the larger slots once the cache is full,
  // and every layer reads from its own file.
  for (uint32_t l = 1; l < 5; ++l)
    Check(run.Run(l, {10, 11, 12, 13, 14, 15, 16, 17}), "fused other layers");
  Check(store->GetStats().cache_bytes <= 8 * slot + 2 * m.Slot(1),
        "fused cache bound");
  // Repeated use of one expert eventually makes it resident.
  for (int i = 0; i < 4; ++i)
    Check(run.Run(4, {90, 90, 90, 90, 90, 90, 90, 90}), "fused eviction bytes");
  const auto before = store->GetStats();
  Check(run.Run(4, {90, 90, 90, 90, 90, 90, 90, 90}) &&
            store->GetStats().hits == before.hits + 8,
        "fused eviction admits");
  Check(!run.Run(0, {0, 1, 2, 3, 4, 5, 6, 100}), "fused invalid route");
  Check(!run.Run(5, {0, 1, 2, 3, 4, 5, 6, 7}), "fused invalid layer");
}

void OnePieceLayout(int32_t* routes) {
  // Three layers of 16 experts, top 2, one piece each (a format that stores
  // an expert's tensors back to back), with a ranking.
  Model m(16, 2, {{3000}, {2000}, {3000}});
  Check(m.ok, "one-piece fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{3, 0, 1}};
  Check(Store::Create(m.layout, policy) == nullptr,
        "one-piece create rejects a ranked layer");
  policy.ranking = {{0, 1, 1}, {0, 1, 2}};
  Check(Store::Create(m.layout, policy) == nullptr,
        "one-piece create rejects a duplicate");
  policy.ranking = {{1, 5, 10}, {2, 9, 8}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "one-piece create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  // Until Fit nothing is cached: misses read into the stage.
  Check(run.Run(1, {5, 5}) && store->GetStats().hits == 0 &&
            store->GetStats().cache_bytes == 0,
        "one-piece nothing cached before fit");
  Check(store->Release(1) == 0, "one-piece release needs a grant");
  // A grant takes the prefetch stage first, bounds the cache, and fills the
  // room left from the ranking, outside the statistics.
  const uint64_t stage = uint64_t{3000} * policy.prefetch_stage_rows;
  const auto before = store->GetStats();
  Check(store->Fit(stage + 4 * m.Slot(0)), "one-piece fit");
  Check(store->GetStats().cache_bytes > 0 &&
            store->GetStats().cache_bytes <= 4 * m.Slot(0),
        "one-piece fit bound");
  const auto fitted = store->GetStats();
  Check(store->InDeviceMemory() ||
            (fitted.map_bytes >= fitted.cache_bytes && fitted.map_ns > 0),
        "the cache's pages count with the time they took");
  Check(fitted.uses == before.uses && fitted.bytes_read == before.bytes_read,
        "one-piece fit reads stay out of the stats");
  Check(run.Run(1, {5, 5}) && store->GetStats().hits == fitted.hits + 2,
        "one-piece fit caches the ranking");
  Check(run.Run(2, {9, 3}), "one-piece bytes");
  Check(store->GetStats().cache_bytes <= 4 * m.Slot(0),
        "one-piece fit bounds growth");
  // Release frees whole chunks (here the only one) and holds the cache
  // there: misses still read correctly and nothing is cached.
  const uint64_t held = store->GetStats().cache_bytes;
  Check(store->Release(1) == held && store->GetStats().cache_bytes == 0 &&
            store->ReleasedBytes() == held,
        "one-piece release frees the chunk");
  for (int pass = 0; pass < 2; ++pass)
    Check(run.Run(1, {5, 7}), "one-piece bytes after release");
  const auto released = store->GetStats();
  Check(released.cache_bytes == 0, "one-piece release holds the cache");
  Check(store->Release(1) == 0, "one-piece release of an empty cache");
  // Restore lets misses refill it, within the grant.
  Check(store->Restore() > 0 && store->Restore() == 0 &&
            store->ReleasedBytes() == 0,
        "one-piece restore raises the limit once");
  // Misses refill both size classes, two experts each, within the grant,
  // so one class maps new pages where the released chunk had its own: the
  // device may still reach the freed pages there until a remap barrier
  // settles.
  const auto settles = gufo::mem::RemapBarrier::Stats().settles;
  Check(run.Run(0, {4, 6}) && run.Run(0, {4, 6}) && run.Run(1, {5, 7}) &&
            run.Run(1, {5, 7}) && store->GetStats().hits == released.hits + 4,
        "one-piece restore regrows");
  Check(!DevicePages() || gufo::mem::RemapBarrier::Stats().settles > settles,
        "one-piece regrowth settles the remap barrier");
  Check(store->GetStats().cache_bytes <= 4 * m.Slot(0),
        "one-piece restore stays within the grant");
}

void ReleaseKeepsHottest(int32_t* routes) {
  // One size class filled in two chunks: the older holds the two experts
  // ranked first, the newer the next two, which then take every route.
  Model m(16, 2, {{3000}, {3000}});
  Check(m.ok, "release-keep fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 4}, {0, 1, 3}, {0, 2, 2}, {0, 3, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "release-keep create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{3000} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 2 * m.Slot(0)) &&
            store->Fit(stage + 4 * m.Slot(0)) &&
            store->GetStats().cache_bytes == 4 * m.Slot(0),
        "release-keep fit in two chunks");
  for (int i = 0; i < 4; ++i)
    Check(run.Run(0, {2, 3}), "release-keep bytes");
  // Release frees the newer chunk; its experts are the ones in use, so they
  // move into the older chunk and the two ranked first are evicted.
  const uint64_t held = store->GetStats().cache_bytes;
  Check(store->Release(1) == 2 * m.Slot(0) &&
            store->GetStats().cache_bytes == held - 2 * m.Slot(0),
        "release-keep frees the newer chunk");
  const auto released = store->GetStats();
  Check(run.Run(0, {2, 3}) && store->GetStats().hits == released.hits + 2,
        "release keeps the experts in use");
  const auto kept = store->GetStats();
  Check(run.Run(0, {0, 1}) && store->GetStats().hits == kept.hits,
        "release evicts the coldest");
}

void EvictionKeepsClass(int32_t* routes) {
  // Two layers in two size classes, each class filled in its own chunk of two
  // slots. The larger class's coldest expert is colder than every smaller
  // one, yet a smaller layer's miss evicts a slot of its own class.
  Model m(16, 2, {{3072}, {2048}});
  Check(m.ok, "eviction-class fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 2 * m.Slot(0) + 2 * m.Slot(1);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{1, 0, 1}, {1, 1, 1}, {0, 0, 1}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "eviction-class create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{3072} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 2 * m.Slot(1)) &&
            store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "eviction-class fit fills both classes");
  // Layer 0's expert 1 ages on its layer's clock; layer 1's experts do not.
  for (int i = 0; i < 8; ++i)
    Check(run.Run(0, {0, 0}), "eviction-class ageing bytes");
  const auto aged = store->GetStats();
  Check(aged.hits == aged.uses, "eviction-class seeded experts hit");
  Check(run.Run(1, {2, 2}), "eviction-class miss bytes");
  const auto admitted = store->GetStats();
  Check(run.Run(1, {2, 2}) && store->GetStats().hits == admitted.hits + 2,
        "eviction-class admits the miss");
  const auto kept = store->GetStats();
  Check(run.Run(0, {1, 1}) && store->GetStats().hits == kept.hits + 2,
        "eviction-class keeps the larger class's expert");
}

void EvictionFollowsBatch(int32_t* routes) {
  // The same two classes. A prompt batch whose own class is all hits takes
  // the larger class's coldest slot, though it is shorter than sweep_tokens
  // (a long prompt's last pass); decode then evicts within the class by keep
  // value per byte, so the prompt's expert, as used as the class's own but
  // holding a larger slot than it fills, goes first.
  Model m(16, 2, {{3072}, {2048}});
  Check(m.ok, "eviction-batch fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 2 * m.Slot(0) + 2 * m.Slot(1);
  policy.recent_rows = 1;  // two-token batches are prompt batches
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{1, 0, 1}, {1, 1, 1}, {0, 0, 1}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "eviction-batch create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{3072} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 2 * m.Slot(1)) &&
            store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "eviction-batch fit fills both classes");
  for (int i = 0; i < 8; ++i)
    Check(run.Run(0, {1, 1}), "eviction-batch ageing layer 0's expert 0");
  const auto hits = [&] { return store->GetStats().hits; };
  // Layer 1's resident experts are this batch's hits: its miss can only
  // take layer 0's expert 0.
  Check(run.Run(1, {0, 1, 3, 3}), "eviction-batch prompt");
  uint64_t before = hits();
  bool hot = true;  // as often as layer 0's expert 1
  for (int i = 0; i < 8; ++i)
    hot = run.Run(1, {3, 3}) && hot;
  Check(hot && hits() == before + 16,
        "eviction-batch prompt admits into the larger class");
  // One more step on layer 1's clock: the prompt's expert stays older than
  // layer 0's own once the cycle shift (layer 1 is the pass's next work)
  // takes a step off its age.
  Check(run.Run(1, {-1, -1}), "eviction-batch ageing the prompt's expert");
  Check(run.Run(0, {0, 0}), "eviction-batch decode miss");
  before = hits();
  Check(run.Run(0, {1, 1}) && hits() == before + 2,
        "eviction-batch decode keeps the class's own expert");
  before = hits();
  Check(run.Run(1, {3, 3}) && hits() == before,
        "eviction-batch decode evicts the prompt's larger-slot expert");
}

void EvictionWeighsBytes(int32_t* routes) {
  // As EvictionFollowsBatch, but the class's own expert has aged well past
  // the prompt's expert in its larger slot: decode keeps the prompt's expert,
  // whose keep value per byte stays higher, and evicts the colder one.
  Model m(16, 2, {{3072}, {2048}});
  Check(m.ok, "eviction-bytes fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 2 * m.Slot(0) + 2 * m.Slot(1);
  policy.recent_rows = 1;  // two-token batches are prompt batches
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{1, 0, 1}, {1, 1, 1}, {0, 0, 1}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "eviction-bytes create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{3072} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 2 * m.Slot(1)) &&
            store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "eviction-bytes fit fills both classes");
  for (int i = 0; i < 8; ++i)
    Check(run.Run(0, {1, 1}), "eviction-bytes ageing layer 0's expert 0");
  Check(run.Run(1, {0, 1, 3, 3}), "eviction-bytes prompt");
  // Dropped rows advance layer 0's clock alone: its expert 1 ages.
  for (int i = 0; i < 64; ++i)
    Check(run.Run(0, {-1, -1}), "eviction-bytes ageing layer 0's expert 1");
  const auto hits = [&] { return store->GetStats().hits; };
  uint64_t before = hits();
  Check(run.Run(1, {3, 3}) && hits() == before + 2,
        "eviction-bytes prompt's expert resident");
  Check(run.Run(0, {0, 0}), "eviction-bytes decode miss");
  before = hits();
  Check(run.Run(1, {3, 3}) && hits() == before + 2,
        "eviction-bytes decode keeps the prompt's hotter expert");
  before = hits();
  Check(run.Run(0, {1, 1}) && hits() == before,
        "eviction-bytes decode evicts the class's colder expert");
}

void ColdTiesAdmitMisses(int32_t* routes) {
  // Right after the seed every cached expert has age 0, so a victim list (the
  // kVictims lowest keep values, ties kept in slot order) holds the lowest
  // slots. Experts this size fill a 128 MiB chunk with 130 slots, so those
  // are layer 0's seeded experts, as with DeepSeek V4.1 Flash's 18 MiB
  // UD-Q4_K_XL experts. A first prompt batch on layer 0 that hits all of
  // them still admits its misses, taking layer 1's slots, instead of reading
  // them into emergency rows it never caches.
  constexpr uint64_t kPiece = 1032192;  // 128 MiB / 130, a 256-byte multiple
  constexpr uint32_t kHits = 130, kOther = 30;
  Model m(160, 8, {{kPiece}, {kPiece}});
  Check(m.ok, "cold-ties fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = (kHits + kOther) * m.Slot(0);
  policy.recent_rows = 1;        // the 18-row batch is a prompt batch
  policy.demand_stage_rows = 4;  // its 8 misses take slots, not stage rows
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  for (uint32_t e = 0; e < kHits; ++e)
    policy.ranking.push_back({0, e, 1000u - e});
  for (uint32_t e = 0; e < kOther; ++e)
    policy.ranking.push_back({1, e, 100u - e});
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "cold-ties create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  Check(store->Fit(kAmpleGrant) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "cold-ties fit seeds both layers");
  // 17 rows hit every seeded expert of layer 0 (the first six twice); the
  // final row misses experts 130-137, which the batch admits.
  std::vector<int32_t> rows;
  for (uint32_t i = 0; i < 17 * 8; ++i)
    rows.push_back(static_cast<int32_t>(i % kHits));
  for (uint32_t e = kHits; e < kHits + 8; ++e)
    rows.push_back(static_cast<int32_t>(e));
  Check(run.Run(0, rows), "cold-ties prompt");
  const uint64_t before = store->GetStats().hits;
  Check(run.Run(0, rows) && store->GetStats().hits == before + rows.size(),
        "cold-ties prompt admits its misses");
}

void CycleShiftKeepsLaterLayer(int32_t* routes) {
  // Two layers in one size class and two slots, each holding one layer's
  // expert 0, equally used. Layer 1's expert is one clock step older, so
  // plain ClassLRU would evict it for layer 0's miss. A two-row pass on
  // layer 0 counts layer 1's experts two steps younger (the pass reaches
  // layer 1 next): layer 0's own expert goes instead.
  Model m(16, 2, {{2048}, {2048}});
  Check(m.ok, "cycle-shift fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 2 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 1}, {1, 0, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "cycle-shift create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{2048} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "cycle-shift fit fills the class");
  const auto hits = [&] { return store->GetStats().hits; };
  uint64_t before = hits();
  Check(run.Run(0, {0, 0, 0, 0}) && run.Run(1, {0, 0, 0, 0}) &&
            hits() == before + 8,
        "cycle-shift seeded experts hit");
  // A dropped row advances layer 1's clock alone: its expert is older.
  Check(run.Run(1, {-1, -1}), "cycle-shift ageing layer 1's expert");
  Check(run.Run(0, {1, 1, 1, 1}), "cycle-shift miss");
  before = hits();
  Check(run.Run(1, {0, 0, 0, 0}) && hits() == before + 4,
        "cycle-shift keeps the later layer's expert");
  before = hits();
  Check(run.Run(0, {0, 0, 0, 0}) && hits() == before,
        "cycle-shift evicts the earlier layer's expert");
}

void CycleShiftRebuildsPerLayer(int32_t* routes) {
  // Three layers in one size class and three slots, each holding its layer's
  // expert 0, equally used. Prompt passes (more than recent_rows tokens) on
  // layer 0, then layer 1, each miss. Layer 0's pass shifts layers 1 and 2
  // and evicts its own expert. On layer 1, layer 1's expert is no longer
  // next work: it is the oldest and goes. A victim list kept from layer 0's
  // pass still scores it as shifted and would evict layer 2's expert.
  Model m(16, 2, {{2048}, {2048}, {2048}});
  Check(m.ok, "cycle-rebuild fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 3 * m.Slot(0);
  policy.recent_rows = 1;
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 1}, {1, 0, 1}, {2, 0, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "cycle-rebuild create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{2048} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "cycle-rebuild fit fills the class");
  const auto hits = [&] { return store->GetStats().hits; };
  uint64_t before = hits();
  Check(run.Run(0, {0, 0, 0, 0}) && run.Run(1, {0, 0, 0, 0}) &&
            run.Run(2, {0, 0, 0, 0}) && hits() == before + 12,
        "cycle-rebuild seeded experts hit");
  // Dropped one-row passes age the experts: layer 0's by 3 clock steps,
  // layer 2's by 2 and layer 1's by 1.
  bool aged = run.Run(1, {-1, -1});
  for (int i = 0; i < 2; ++i)
    aged = run.Run(2, {-1, -1}) && aged;
  for (int i = 0; i < 3; ++i)
    aged = run.Run(0, {-1, -1}) && aged;
  Check(aged, "cycle-rebuild ageing");
  Check(run.Run(0, {1, 1, 1, 1}) && run.Run(1, {1, 1, 1, 1}),
        "cycle-rebuild prompt misses");
  before = hits();
  Check(run.Run(2, {0, 0, 0, 0}) && hits() == before + 4,
        "cycle-rebuild keeps the next layer's expert");
}

void RankedExpertSurvives(int32_t* routes) {
  // One layer, two slots holding experts 0 and 1, equally used; expert 1 was
  // used last, so plain ClassLRU would evict expert 0 for a miss. A decode
  // pass that ranks expert 0 just below its routes (route_width 4, top 2)
  // restarts its age: the miss takes expert 1 instead.
  Model m(16, 2, {{2048}});
  Check(m.ok, "ranked fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 2 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 1}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "ranked create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{2048} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + policy.cache_limit_bytes) &&
            store->GetStats().cache_bytes == policy.cache_limit_bytes,
        "ranked fit fills the class");
  const auto hits = [&] { return store->GetStats().hits; };
  uint64_t before = hits();
  Check(run.Run(0, {0, 0}) && run.Run(0, {1, 1}) && hits() == before + 4,
        "ranked seeded experts hit");
  run.width = 4;
  before = hits();
  Check(run.Run(0, {-1, -1, 0, -1}) && hits() == before,
        "ranked expert is not routed");
  run.width = 0;
  Check(run.Run(0, {2, 2}), "ranked miss");
  before = hits();
  Check(run.Run(0, {0, 0}) && hits() == before + 2,
        "ranked expert survives the eviction");
  before = hits();
  Check(run.Run(0, {1, 1}) && hits() == before,
        "ranked eviction takes the older routed expert");
  // A rank below -1 or past the experts fails the call; so does a width
  // below top_k.
  run.width = 3;
  Check(!run.Run(0, {0, 1, 16}) && !run.Run(0, {0, 1, -2}),
        "ranked out-of-range rank fails");
  const void* tables[gufo::expert_stream::kMaxPieces] = {};
  Check(!store->Prepare(0, routes, 1, tables, nullptr, nullptr, nullptr,
                        nullptr, 1),
        "ranked width below top_k fails");
}

void RouteWidthZeroUnchanged(int32_t* routes) {
  // The same pseudo-random passes through three stores: routes top_k wide
  // (route_width 0), route_width == top_k, and route_width top_k + 2 whose
  // extra ranks are -1 in decode passes and real experts in prompt passes
  // (more than recent_rows tokens, where ranks are ignored). Every pass hits
  // the same experts in all three.
  Model m(16, 2, {{2048, 1024}, {2048, 1024}, {2048, 1024}});
  Check(m.ok, "route-width fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 6 * m.Slot(0);
  policy.recent_rows = 2;
  policy.log_tag = "expert_stream_test";
  std::unique_ptr<Store> stores[3];
  for (auto& store : stores) {
    store = Store::Create(m.layout, policy);
    Check(store != nullptr && FitEmpty(*store), "route-width create");
    if (!store)
      return;
  }
  uint32_t state = 12345;
  const auto next = [&] {
    state = state * 1103515245u + 12345u;
    return (state >> 16) % 16;
  };
  bool same = true, ran = true;
  for (uint32_t step = 0; step < 96 && ran; ++step) {
    const uint32_t layer = step % 3;
    const uint32_t tokens = step % 7 == 6 ? 4 : 1;
    std::vector<int32_t> narrow, wide;
    for (uint32_t t = 0; t < tokens; ++t) {
      const int32_t a = static_cast<int32_t>(next());
      const int32_t b = static_cast<int32_t>((a + 1 + next() % 15) % 16);
      const int32_t c = static_cast<int32_t>(next());
      narrow.insert(narrow.end(), {a, b});
      const bool prompt = tokens > policy.recent_rows;
      wide.insert(wide.end(),
                  {a, b, prompt ? c : -1, prompt ? (c + 1) % 16 : -1});
    }
    uint64_t gained[3];
    for (uint32_t s = 0; s < 3; ++s) {
      Runner run{m, *stores[s], routes};
      run.width = s == 0 ? 0 : s == 1 ? 2 : 4;
      const uint64_t before = stores[s]->GetStats().hits;
      ran = run.Run(layer, s == 2 ? wide : narrow) && ran;
      gained[s] = stores[s]->GetStats().hits - before;
    }
    same = same && gained[0] == gained[1] && gained[0] == gained[2];
  }
  Check(ran, "route-width passes");
  Check(same, "route-width hits match route_width 0");
  const auto a = stores[0]->GetStats();
  for (uint32_t s = 1; s < 3; ++s) {
    const auto b = stores[s]->GetStats();
    Check(a.uses == b.uses && a.hits == b.hits && a.tokens == b.tokens &&
              a.cache_bytes == b.cache_bytes,
          "route-width totals match route_width 0");
  }
}

void CallerStream(int32_t* routes) {
  // Two pieces, a read margin, and every call on a non-blocking stream: each
  // miss is staged and admitted through copies on that stream.
  Model m(16, 2, {{1000, 700}, {1200, 500}});
  m.layout.read_margin_bytes = 4096;
  Check(m.ok, "caller-stream fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 6 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "caller-stream create");
  if (!store)
    return;
  Check(FitEmpty(*store), "caller-stream fit, then empty");
  Runner run{m, *store, routes};
  Check(
      hipStreamCreateWithFlags(&run.stream, hipStreamNonBlocking) == hipSuccess,
      "caller-stream stream");
  for (uint32_t step = 0; step < 24; ++step) {
    // Mostly two experts per layer, the cache holds them; every fourth step
    // a cold one.
    const int32_t a = static_cast<int32_t>(step % 2);
    const int32_t b = step % 4 == 3 ? static_cast<int32_t>(4 + step % 12) : 1;
    Check(run.Run(step % 2, {a, b, b, a == b ? -1 : a}),
          "caller-stream bytes and margin");
  }
  const auto stats = store->GetStats();
  Check(stats.bytes_read > 0 && stats.hits > 0 && stats.hits < stats.uses,
        "caller-stream hits and misses");
  // The prefetch stage: each piece's widest layer, plus its margin.
  const uint64_t stage = uint64_t{1200 + 700} * policy.prefetch_stage_rows +
                         2 * uint64_t{m.layout.read_margin_bytes};
  Check(store->Fit(stage + 2 * m.Slot(0)), "caller-stream refit");
  Check(store->GetStats().cache_bytes <= 2 * m.Slot(0),
        "caller-stream fit counts the margin");
  Check(run.Run(1, {3, 4}), "caller-stream after fit");
  (void)hipStreamDestroy(run.stream);
}

void FailedPrepareCachesNothing(int32_t* routes) {
  // More misses than the demand stage holds, in a batch that admits them
  // all: they are read straight into cache slots. When the call fails (here
  // its overlapped work), none of them may stay cached.
  Model m(100, 8, {{1280, 640}});
  Check(m.ok, "failed-prepare fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 128 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "failed-prepare create");
  if (!store)
    return;
  Check(FitEmpty(*store), "failed-prepare fit, then empty");
  Runner run{m, *store, routes};
  std::vector<int32_t> ids(72);
  for (int32_t e = 0; e < 72; ++e)
    ids[e] = e;
  const auto refuse = [](void*, const Overlap*) { return false; };
  Check(!run.Run(0, ids, refuse), "failed-prepare fails");
  const auto failed = store->GetStats();
  Check(run.Run(0, ids) && store->GetStats().hits == failed.hits,
        "failed-prepare caches none of its reads");
  Check(run.Run(0, ids) && store->GetStats().hits == failed.hits + 72,
        "failed-prepare then caches them");
}

bool WaitForPrefetch(const Store& store) {
  const auto until =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!store.PrefetchIdle()) {
    if (std::chrono::steady_clock::now() > until)
      return false;
    std::this_thread::yield();
  }
  return true;
}

void PrefetchWindowWraps(int32_t* routes) {
  // Three layers, so the last and the first share their parity: a prefetch
  // for layer 0 submitted after the last layer's call must not write the
  // stage rows that call's table names. Nothing is cached (no Fit), so the
  // adopted experts stay in the prefetch stage. The table is wider than the
  // experts; its extra entries stay null.
  Model m(16, 2, {{3000}, {2000}, {3000}});
  m.layout.table_experts = 32;
  Check(m.ok, "prefetch-wrap fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "prefetch-wrap create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  Check(run.Run(0, {0, 1}) && run.Run(1, {0, 1}), "prefetch-wrap first layers");
  const int32_t last[] = {4, 5};
  Check(store->Prefetch(2, last, 2) && WaitForPrefetch(*store),
        "prefetch-wrap last layer prefetch");
  const auto before = store->GetStats();
  Check(run.Run(2, {4, 5}) &&
            store->GetStats().prefetch_bytes == before.prefetch_bytes + 6000,
        "prefetch-wrap last layer adopts");
  const void* const table = run.tables[0];
  std::vector<const void*> wide(32, &run);
  Check(hipMemcpy(wide.data(), table, wide.size() * sizeof(void*),
                  hipMemcpyDeviceToHost) == hipSuccess &&
            std::all_of(wide.begin() + 16, wide.end(),
                        [](const void* p) { return p == nullptr; }),
        "prefetch-wrap table entries past the experts are null");
  const int32_t first[] = {6, 7};
  Check(store->Prefetch(0, first, 2) && WaitForPrefetch(*store),
        "prefetch-wrap first layer prefetch");
  Check(CheckTables(m, 2, {4, 5}, &table),
        "prefetch-wrap keeps the last layer's rows");
  const auto wrapped = store->GetStats();
  Check(run.Run(0, {6, 7}) &&
            store->GetStats().prefetch_bytes == wrapped.prefetch_bytes + 6000,
        "prefetch-wrap first layer adopts");
}

// A decode batch's prediction: the store reads its best ranks only, the next
// Prepare adopts what it routes whether or not the reads landed, and wrong
// guesses never reach a table or hold a half that later guesses reuse.
void DecodePrefetch(int32_t* routes) {
  Model m(16, 2, {{300000, 500000}, {300000, 500000}, {300000, 500000}});
  Check(m.ok, "decode-prefetch fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  hipEvent_t done = nullptr;
  Check(store && hipEventCreate(&done) == hipSuccess &&
            hipEventRecord(done, nullptr) == hipSuccess,
        "decode-prefetch create");
  if (!store || !done)
    return;
  // No seed has measured the drives: decode predictions read nothing.
  const int32_t first[] = {4, 6};
  Check(store->ReadBytesPerSecond() == 0 && !store->DecodePrefetchTasks() &&
            !store->Predict(1, done, first, 2, false, true),
        "decode-prefetch needs a measured rate");
  policy.decode_prefetch_tasks = 24;
  store = Store::Create(m.layout, policy);
  Check(store && store->DecodePrefetchTasks() == 24,
        "decode-prefetch fixed reads in flight");
  if (!store)
    return;
  Runner run{m, *store, routes};
  Check(run.Run(0, {0, 1}), "decode-prefetch first layer");
  // Rows {4, 6} and {5, 7}: rank 0 is 4 and 5, which fill the limit of two.
  const int32_t ranked[] = {4, 6, 5, 7};
  Check(store->Predict(1, done, ranked, 4, false, true),
        "decode-prefetch predict");
  store->PredictFlush();
  Check(WaitForPrefetch(*store), "decode-prefetch lands");
  const auto before = store->GetStats();
  Check(run.Run(1, {4, 6, 5, 7}) && store->GetStats().prefetch_bytes ==
                                        before.prefetch_bytes + 2 * 800000,
        "decode-prefetch adopts the best ranks");
  // Right, half right and wrong guesses, settled at whatever point their
  // reads have reached.
  bool read = true;
  for (int i = 0; i < 300 && read; ++i) {
    const uint32_t layer = (2 + i) % 3;
    const int32_t a = (i * 5) % 16, b = (a + 3) % 16;
    const int32_t guess[] = {i % 3 == 2 ? (a + 7) % 16 : a,
                             i % 3 == 0 ? b : (b + 7) % 16};
    (void)store->Predict(layer, done, guess, 2, false, true);
    if (i % 2)
      store->PredictFlush();
    if (i % 5 == 0)
      std::this_thread::sleep_for(std::chrono::microseconds(50 * (i % 7)));
    read = run.Run(layer, {a, b});
  }
  Check(read, "decode-prefetch reads back under any timing");
  // A prompt-scale prefetch that replaces a running decode job for the same
  // layer writes the same half: it must not start before the dropped reads
  // land.
  for (int i = 0; i < 300 && read; ++i) {
    const uint32_t layer = i % 3;
    const int32_t a = (i * 5) % 16, b = (a + 3) % 16;
    const int32_t wrong[] = {(a + 7) % 16, (b + 7) % 16};
    const int32_t right[] = {a, b};
    (void)store->Predict(layer, done, wrong, 2, false, true);
    store->PredictFlush();
    (void)store->Prefetch(layer, right, 2, false);
    if (i % 2)
      (void)WaitForPrefetch(*store);
    read = run.Run(layer, {a, b});
  }
  Check(read, "decode-prefetch replaced within its window reads back");
  store->PredictFlush();
  Check(WaitForPrefetch(*store), "decode-prefetch settles");
  store.reset();
  (void)hipEventDestroy(done);
}

void InvalidLayouts() {
  Policy policy;
  policy.log_tag = "expert_stream_test";
  Model m(16, 2, {{256, 256}});
  Layout too_many = m.layout;
  too_many.pieces = gufo::expert_stream::kMaxPieces + 1;
  Check(!Store::Create(too_many, policy), "rejects too many pieces");
  Layout mismatch = m.layout;
  mismatch.layers[0].pop_back();
  Check(!Store::Create(mismatch, policy), "rejects a layer with fewer pieces");
  Layout top_k = m.layout;
  top_k.top_k = 17;
  Check(!Store::Create(top_k, policy), "rejects top-k above the experts");
  Layout narrow = m.layout;
  narrow.table_experts = 15;
  Check(!Store::Create(narrow, policy),
        "rejects a table narrower than experts");
}

}  // namespace

// A store whose cache was released whole still settles the addresses it
// gave back before it returns them to the runtime: their next owner maps
// there at once.
void TeardownSettlesReleasedRanges() {
  Model m(16, 2, {{3000}, {3000}});
  Check(m.ok, "teardown fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 2}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "teardown create");
  if (!store)
    return;
  const uint64_t stage = uint64_t{3000} * policy.prefetch_stage_rows;
  const uint64_t managed = gufo::hip::ManagedBytes();
  Check(store->Fit(stage + 2 * m.Slot(0)) && store->GetStats().cache_bytes > 0,
        "teardown fit");
  // What the servers tell each other follows the cached experts.
  const auto& releasable = gufo::mem::ReleasableMemory::Process();
  Check(releasable.bytes() >= store->GetStats().cache_bytes,
        "the cached experts count as releasable");
  Check(DevicePages() || store->InDeviceMemory() ||
            gufo::hip::ManagedBytes() == managed,
        "the cached experts are no managed memory of the need");
  Check(store->Release(1) > 0 && store->GetStats().cache_bytes == 0,
        "teardown release frees the cache");
  Check(releasable.bytes() == 0, "a released cache is not releasable again");
  const auto settles = gufo::mem::RemapBarrier::Stats().settles;
  store.reset();
  Check(!DevicePages() || gufo::mem::RemapBarrier::Stats().settles > settles,
        "teardown settles the released ranges");
}

// A class range reserved where another range gave back pages the device may
// still reach (a region that ended) runs the remap barrier before its
// first pages, as a state region does.
void NewRangeSettlesFirst() {
  if (!DevicePages())
    return;
  Model m(16, 2, {{3000}, {3000}});
  Check(m.ok, "new range fixture");
  if (!m.ok)
    return;
  uint64_t freed_at = 0;
  void* const range =
      gufo::mem::ReserveAddresses(gufo::mem::kPageBytes, &freed_at);
  Check(range != nullptr, "new range reservation");
  if (!range)
    return;
  gufo::mem::FreeAddresses(range, gufo::mem::kPageBytes,
                           gufo::mem::RemapBarrier::Stamp());
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 2}, {0, 1, 1}};
  const auto settles = gufo::mem::RemapBarrier::Stats().settles;
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "new range create");
  if (!store)
    return;
  const uint64_t stage = uint64_t{3000} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 2 * m.Slot(0)) && store->GetStats().cache_bytes > 0,
        "new range fit");
  Check(gufo::mem::RemapBarrier::Stats().settles > settles,
        "a range reserved after pages were given back settles first");
}

// Regrowth whose remap barrier fails tries the barrier again only after a
// back-off, not on every miss, and misses read correctly meanwhile.
void FailedRegrowthBacksOff(int32_t* routes) {
  if (!DevicePages())
    return;
  Model m(16, 2, {{3000}, {3000}});
  Check(m.ok, "back-off fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  policy.ranking = {{0, 0, 2}, {0, 1, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "back-off create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const uint64_t stage = uint64_t{3000} * policy.prefetch_stage_rows;
  Check(store->Fit(stage + 4 * m.Slot(0)) && store->Release(1) > 0 &&
            store->Restore() > 0,
        "back-off release and restore");
  using gufo::mem::RemapBarrier;
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  const auto before = RemapBarrier::Stats();
  bool read = true;
  for (int pass = 0; pass < 4; ++pass)
    read = read && run.Run(0, {4, 6}) && run.Run(1, {5, 7});
  Check(read && store->GetStats().cache_bytes == 0,
        "back-off misses read without growth");
  // Each of the 8 calls tries to grow; the barrier runs on the first and
  // then only once a back-off ended (100 ms, twice as long after each).
  const uint64_t tries = RemapBarrier::Stats().unflushed - before.unflushed;
  Check(tries >= 1 && tries < 8, "back-off skips the barrier on most misses");
  gufo::mem::InstallRemapBarrierDevice();
  // Past the last back-off.
  std::this_thread::sleep_for(std::chrono::milliseconds(
      50 + (100 << std::min<uint64_t>(tries > 0 ? tries - 1 : 0, 7))));
  const auto hits = store->GetStats().hits;
  Check(
      run.Run(0, {4, 6}) && run.Run(0, {4, 6}) && store->GetStats().hits > hits,
      "back-off regrows once it ends");
}

// While a back-off runs, a size class whose range is not reserved yet waits
// as well: its range may need the barrier too.
void NewClassWaitsForBackOff() {
  if (!DevicePages())
    return;
  Model m(16, 2, {{3000}, {5000}});
  Check(m.ok, "new class fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 64 * m.Slot(1);
  policy.log_tag = "expert_stream_test";
  policy.ranking_source = "test ranking";
  // One expert of each layer, and so of each size class.
  policy.ranking = {{0, 0, 2}, {1, 0, 1}};
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "new class create");
  if (!store)
    return;
  using gufo::mem::RemapBarrier;
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  // Pages given back before either class has its range.
  uint64_t freed_at = 0;
  void* const range =
      gufo::mem::ReserveAddresses(gufo::mem::kPageBytes, &freed_at);
  Check(range != nullptr, "new class reservation");
  if (range)
    gufo::mem::FreeAddresses(range, gufo::mem::kPageBytes,
                             RemapBarrier::Stamp());
  const auto before = RemapBarrier::Stats().unflushed;
  const uint64_t stage = uint64_t{5000} * policy.prefetch_stage_rows;
  (void)store->Fit(stage + 4 * m.Slot(1));
  Check(store->GetStats().cache_bytes == 0, "new class fit maps nothing");
  Check(RemapBarrier::Stats().unflushed - before == 1,
        "a class without its range waits for the back-off");
  gufo::mem::InstallRemapBarrierDevice();
}

// Experts of several MiB fill chunks of many device pages: the seed, a
// release that moves survivors and the regrowth after it read back every
// expert's bytes, whatever handle sizes the heap grants a chunk.
void LargeChunksReadBack(int32_t* routes) {
  Model m(48, 2, {{1ull << 20, 2ull << 20}, {1ull << 20, 2ull << 20}});
  Check(m.ok, "large chunk fixture");
  if (!m.ok)
    return;
  Policy policy;
  policy.cache_limit_bytes = 80 * m.Slot(0);
  policy.log_tag = "expert_stream_test";
  auto store = Store::Create(m.layout, policy);
  Check(store != nullptr, "large chunk create");
  if (!store)
    return;
  Runner run{m, *store, routes};
  const auto all = [&](const char* label) {
    bool read = true;
    for (uint32_t l = 0; l < 2; ++l)
      for (int32_t e = 0; e < 48 && read; e += 8) {
        std::vector<int32_t> ids;
        for (int32_t i = e; i < e + 8; ++i)
          ids.push_back(i);
        read = run.Run(l, ids);
      }
    Check(read, label);
  };
  Check(store->Fit(kAmpleGrant) &&
            store->GetStats().cache_bytes >= 60 * m.Slot(0),
        "large chunk seed fills the cache");
  std::fprintf(stderr, "large chunks: seeded %.1f MiB\n",
               store->GetStats().cache_bytes / 1048576.0);
  const uint64_t hits = store->GetStats().hits;
  all("large chunk seed reads back");
  Check(store->GetStats().hits > hits, "large chunk seed is resident");
  Check(store->Release(1) > 0, "large chunk release frees a chunk");
  all("large chunk survivors read back after release");
  Check(store->Restore() > 0, "large chunk restore");
  for (int pass = 0; pass < 3; ++pass)
    all("large chunk regrowth reads back");
  std::fprintf(stderr, "large chunks: regrown %.1f MiB\n",
               store->GetStats().cache_bytes / 1048576.0);
}

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  int32_t* routes = nullptr;
  if (hipMalloc(&routes, 64 * 8 * sizeof(int32_t)) != hipSuccess)
    return 1;
  Check(!DevicePages() || !gufo::expert_stream::SmallHeapFreeBytes(),
        "a heap that holds the cache is not a small one");
  FusedLayout(routes);
  OnePieceLayout(routes);
  ReleaseKeepsHottest(routes);
  EvictionKeepsClass(routes);
  EvictionFollowsBatch(routes);
  EvictionWeighsBytes(routes);
  ColdTiesAdmitMisses(routes);
  CycleShiftKeepsLaterLayer(routes);
  CycleShiftRebuildsPerLayer(routes);
  RankedExpertSurvives(routes);
  RouteWidthZeroUnchanged(routes);
  CallerStream(routes);
  FailedPrepareCachesNothing(routes);
  PrefetchWindowWraps(routes);
  DecodePrefetch(routes);
  TeardownSettlesReleasedRanges();
  NewRangeSettlesFirst();
  FailedRegrowthBacksOff(routes);
  NewClassWaitsForBackOff();
  LargeChunksReadBack(routes);
  InvalidLayouts();
  (void)hipFree(routes);
  return ok ? 0 : 1;
}

#include "src/families/qwen/qwen4exp_engine/rocm/expert_store.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/host_budget.hpp>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;
// Must match kTailMargin in device_model.cpp so quantized GEMM/MMVQ kernels
// reading whole 256-element k-iterations stay within each expert's readable
// margin in cache chunks and stage buffers.
constexpr std::uint32_t kExpertReadMarginBytes = 4096;
// Default host headroom left free by FitAvailable() for CLI bench/prompt
// scratch, sessions and runtime reserves.
constexpr std::uint64_t kDefaultCliHeadroomBytes = 3ULL * kGiB;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

// Parses a QWEN4EXP_EXPERT_HISTOGRAM_V1 text file (`layer expert count` per
// line) into `out`, sorted by descending count.
bool LoadHistogramRanking(const std::string& path, std::uint32_t num_layers,
                          std::uint32_t num_experts,
                          std::vector<expert_stream::Ranked>* out) {
  std::ifstream in(path);
  std::string magic;
  if (!std::getline(in, magic) || magic != "QWEN4EXP_EXPERT_HISTOGRAM_V1") {
    return false;
  }
  std::vector<std::uint8_t> seen(
      static_cast<std::size_t>(num_layers) * num_experts, 0);
  std::vector<expert_stream::Ranked> ranked;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    std::uint64_t count = 0;
    std::string extra;
    std::istringstream row(line);
    if (!(row >> layer >> expert >> count) || (row >> extra)) {
      return false;
    }
    if (layer >= num_layers || expert >= num_experts || count == 0) {
      return false;
    }
    const std::size_t idx =
        static_cast<std::size_t>(layer) * num_experts + expert;
    if (seen[idx] != 0) {
      return false;
    }
    seen[idx] = 1;
    ranked.push_back({layer, expert, count});
  }
  if (!in.eof()) {
    return false;
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const expert_stream::Ranked& a, const expert_stream::Ranked& b) {
              if (a.count != b.count) {
                return a.count > b.count;
              }
              return a.layer != b.layer ? a.layer < b.layer
                                        : a.expert < b.expert;
            });
  *out = std::move(ranked);
  return true;
}

}  // namespace

ExpertStore::ExpertStore(std::unique_ptr<expert_stream::Store> store,
                         std::uint64_t default_headroom_bytes)
    : store_(std::move(store)),
      default_headroom_bytes_(default_headroom_bytes) {}

ExpertStore::~ExpertStore() = default;

std::unique_ptr<ExpertStore> ExpertStore::Create(
    const ModelWeights& weights,
    std::span<const core::GgufMappedRegion> trunk_shards,
    std::uint64_t cache_limit_bytes, std::uint32_t max_batch_tokens,
    std::string_view histogram_path, std::string_view tails_path,
    std::string* error_msg) {
  const Config& c = weights.config;
  if (weights.layers.empty() || c.num_experts == 0 || c.num_experts_used == 0 ||
      c.num_experts_used > c.num_experts) {
    AssignError(error_msg,
                "invalid qwen4exp MoE geometry for expert streaming");
    return nullptr;
  }
  if (trunk_shards.empty()) {
    AssignError(error_msg, "expert streaming requires file-backed GGUF shards");
    return nullptr;
  }

  expert_stream::Layout layout;
  layout.experts = c.num_experts;
  layout.top_k = c.num_experts_used;
  layout.pieces = 3;  // gate, up, down
  layout.max_batch_tokens = std::max<std::uint32_t>(max_batch_tokens, 1);
  layout.table_experts = c.num_experts;
  layout.read_margin_bytes = kExpertReadMarginBytes;
  layout.layers.resize(weights.layers.size());

  for (std::size_t il = 0; il < weights.layers.size(); ++il) {
    const LayerWeights& l = weights.layers[il];
    const TensorRef* tensors[3] = {&l.ffn_gate_exps, &l.ffn_up_exps,
                                   &l.ffn_down_exps};
    layout.layers[il].reserve(3);
    for (const TensorRef* t : tensors) {
      if (t->empty() || t->format_state != nullptr || t->shard == kHostShard ||
          t->shard >= trunk_shards.size()) {
        AssignError(error_msg,
                    "routed expert tensors must reside in file-backed GGUF "
                    "shards for --stream-experts");
        return nullptr;
      }
      const std::uint64_t total_bytes = t->SizeBytes();
      if (total_bytes == 0 || total_bytes % c.num_experts != 0) {
        AssignError(
            error_msg,
            "routed expert tensor size is not divisible by expert count");
        return nullptr;
      }
      const auto& region = trunk_shards[t->shard];
      if (region.file_descriptor == platform::kInvalidFile ||
          t->file_offset > region.size ||
          total_bytes > region.size - t->file_offset) {
        AssignError(error_msg,
                    "routed expert tensor lies outside its GGUF shard");
        return nullptr;
      }
      expert_stream::Piece piece;
      piece.file = region.file_descriptor;
      piece.offset = t->file_offset;
      piece.bytes = total_bytes / c.num_experts;
      layout.layers[il].push_back(piece);
    }
  }

  expert_stream::Policy policy;
  policy.cache_limit_bytes = cache_limit_bytes;
  policy.sweep_tokens = 128;
  policy.log_tag = "qwen4exp";
  if (!histogram_path.empty()) {
    std::error_code ec;
    const std::string hist_str(histogram_path);
    if (std::filesystem::exists(hist_str, ec) && !ec) {
      if (LoadHistogramRanking(
              hist_str, static_cast<std::uint32_t>(weights.layers.size()),
              c.num_experts, &policy.ranking)) {
        policy.ranking_source = hist_str;
      } else {
        std::fprintf(stderr,
                     "qwen4exp: failed to load expert histogram %s; seeding "
                     "experts interleaved\n",
                     hist_str.c_str());
      }
    }
  }
  if (const char* trace = std::getenv("QWEN4EXP_EXPERT_TRACE");
      trace != nullptr && *trace != '\0') {
    policy.trace_path = trace;
  }

  auto store = expert_stream::Store::Create(layout, policy);
  if (!store) {
    AssignError(error_msg, "failed to create routed expert stream store");
    return nullptr;
  }
  if (!tails_path.empty()) {
    std::error_code ec;
    const std::string tails_str(tails_path);
    if (std::filesystem::exists(tails_str, ec) && !ec) {
      if (!store->AttachTails(tails_str.c_str())) {
        std::fprintf(stderr,
                     "qwen4exp: ignoring mismatched expert tails file %s\n",
                     tails_str.c_str());
      }
    }
  }
  return std::unique_ptr<ExpertStore>(
      new ExpertStore(std::move(store), kDefaultCliHeadroomBytes));
}

bool ExpertStore::FitAvailable(std::uint64_t headroom_bytes) const {
  if (!store_) {
    return false;
  }
  const std::uint64_t headroom =
      headroom_bytes != 0 ? headroom_bytes : default_headroom_bytes_;
  const std::uint64_t available = ext::HostAvailableBytes();
  const std::uint64_t cached = store_->GetStats().cache_bytes;
  const std::uint64_t grant =
      cached + (available > headroom ? available - headroom : 0);
  return store_->Fit(grant);
}

bool ExpertStore::Prepare(std::uint32_t layer, const std::int32_t* routes,
                          std::uint32_t n_tokens, const void* const** gate,
                          const void* const** up, const void* const** down,
                          bool (*overlap)(void*, const expert_stream::Overlap*),
                          void* overlap_context, hipEvent_t routes_ready,
                          hipStream_t stream) const {
  if (!store_ || gate == nullptr || up == nullptr || down == nullptr) {
    return false;
  }
  const void* tables[3] = {};
  if (!store_->Prepare(layer, routes, n_tokens, tables, overlap,
                       overlap_context, routes_ready, stream)) {
    return false;
  }
  *gate = static_cast<const void* const*>(tables[0]);
  *up = static_cast<const void* const*>(tables[1]);
  *down = static_cast<const void* const*>(tables[2]);
  return true;
}

bool ExpertStore::Predict(std::uint32_t layer, hipEvent_t done,
                          const std::int32_t* ids, std::uint32_t count,
                          bool wide) const {
  return store_ && store_->Predict(layer, done, ids, count, wide);
}

void ExpertStore::Expect(std::uint32_t layer) const {
  if (store_) {
    store_->Expect(layer);
  }
}

void ExpertStore::PredictFlush() const {
  if (store_) {
    store_->PredictFlush();
  }
}

bool ExpertStore::Tracing() const {
  return store_ && store_->Tracing();
}

void ExpertStore::TracePrediction(std::uint32_t layer, std::uint32_t lead,
                                  const std::int32_t* ids,
                                  std::uint32_t n_tokens,
                                  std::uint32_t k) const {
  if (store_) {
    store_->TracePrediction(layer, lead, ids, n_tokens, k);
  }
}

expert_stream::Stats ExpertStore::GetStats() const {
  return store_ ? store_->GetStats() : expert_stream::Stats{};
}

void ExpertStore::Log() const {
  if (store_) {
    store_->Log();
  }
}

}  // namespace gufo::models::qwen4exp::rocm

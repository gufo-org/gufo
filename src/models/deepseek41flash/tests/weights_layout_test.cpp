// DeepSeek V4.1 Flash weight layout: the loader binds the tensor table of each
// supported Unsloth build and refuses a routed expert type its kernels lack.
// The tables in tests/fixtures come from the builds' shard headers. Every
// build that `gufo model install` fetches (models.lock.json) must have one.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/native_internal.h"
#include "tests/support/source_path.hpp"

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

uint32_t TypeId(const std::string& name) {
  static const std::map<std::string, uint32_t> kTypes = {
      {"F32", DS41_TENSOR_F32},         {"BF16", DS41_TENSOR_BF16},
      {"Q8_0", DS41_TENSOR_Q8_0},       {"Q5_K", DS41_TENSOR_Q5_K},
      {"Q6_K", DS41_TENSOR_Q6_K},       {"Q2_K", DS41_TENSOR_Q2_K},
      {"Q4_K", DS41_TENSOR_Q4_K},       {"IQ1_S", DS41_TENSOR_IQ1_S},
      {"IQ2_XXS", DS41_TENSOR_IQ2_XXS}, {"IQ2_XS", DS41_TENSOR_IQ2_XS},
      {"IQ2_S", DS41_TENSOR_IQ2_S},     {"IQ3_XXS", DS41_TENSOR_IQ3_XXS},
      {"IQ3_S", DS41_TENSOR_IQ3_S},     {"MXFP4", DS41_TENSOR_MXFP4},
  };
  const auto it = kTypes.find(name);
  if (it == kTypes.end()) {
    std::fprintf(stderr, "weights_layout_test: unknown type %s\n",
                 name.c_str());
    std::exit(1);
  }
  return it->second;
}

struct Entry {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> dims;
};

std::vector<Entry> ReadTable(const std::string& file) {
  const std::string path =
      gufo::testing::SourcePath(GUFO_DS41_FIXTURES) + "/" + file;
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "weights_layout_test: cannot read %s\n", path.c_str());
    std::exit(1);
  }
  std::vector<Entry> table;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream row(line);
    std::string layers, name, type;
    row >> layers >> name >> type;
    Entry entry{name, TypeId(type), {}};
    for (uint64_t dim; row >> dim;)
      entry.dims.push_back(dim);
    if (layers == "-") {
      table.push_back(entry);
      continue;
    }
    const size_t dash = layers.find('-');
    for (int layer = std::stoi(layers.substr(0, dash));
         layer <= std::stoi(layers.substr(dash + 1)); ++layer) {
      Entry layered = entry;
      layered.name = "blk." + std::to_string(layer) + "." + name;
      table.push_back(layered);
    }
  }
  return table;
}

// A tensor directory as ds41_model_open builds it, with no file behind it.
struct Directory {
  std::vector<Entry> table;
  std::vector<ds41_tensor> tensors;
  ds41_model model{};

  explicit Directory(std::vector<Entry> entries) : table(std::move(entries)) {
    for (const Entry& entry : table) {
      ds41_tensor tensor{};
      tensor.name = {entry.name.data(), entry.name.size()};
      tensor.type = entry.type;
      tensor.ndim = static_cast<uint32_t>(entry.dims.size());
      for (size_t i = 0; i < entry.dims.size(); ++i)
        tensor.dim[i] = entry.dims[i];
      tensors.push_back(tensor);
    }
    model.n_tensors = tensors.size();
    model.tensors = tensors.data();
  }

  ds41_tensor* Find(const std::string& name) {
    for (ds41_tensor& tensor : tensors)
      if (std::string(tensor.name.ptr, tensor.name.len) == name)
        return &tensor;
    return nullptr;
  }
};

std::string Bind(Directory& directory, ds41_weights* weights) {
  try {
    ds41_weights_bind_tensors(weights, &directory.model, 384);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void CheckBuild(const std::string& file,
                const std::vector<std::vector<uint32_t>>& by_layer) {
  auto weights = std::make_unique<ds41_weights>();
  Directory directory(ReadTable(file));
  const std::string error = Bind(directory, weights.get());
  Expect(error.empty(), file + " binds: " + error);
  if (!error.empty())
    return;
  // Each row is {layer, gate and up type, down type}: the table was read, not
  // skipped.
  for (const auto& expect : by_layer) {
    const ds41_layer_weights& layer = weights->layer[expect[0]];
    const std::string at = file + " layer " + std::to_string(expect[0]);
    Expect(layer.ffn_gate_exps->type == expect[1], at + " gate type");
    Expect(layer.ffn_up_exps->type == expect[1], at + " up type");
    Expect(layer.ffn_down_exps->type == expect[2], at + " down type");
  }

  const uint32_t gate = directory.Find("blk.7.ffn_gate_exps.weight")->type;
  const auto refuses = [&](const std::string& what, const std::string& tensor,
                           uint32_t type) {
    Directory changed(ReadTable(file));
    changed.Find(tensor)->type = type;
    auto scratch = std::make_unique<ds41_weights>();
    Expect(!Bind(changed, scratch.get()).empty(), file + " refuses " + what);
  };
  refuses("an IQ3_S gate", "blk.7.ffn_gate_exps.weight", DS41_TENSOR_IQ3_S);
  refuses("an IQ3_S up", "blk.7.ffn_up_exps.weight", DS41_TENSOR_IQ3_S);
  refuses("a Q2_K gate", "blk.7.ffn_gate_exps.weight", DS41_TENSOR_Q2_K);
  refuses("a Q4_K down", "blk.7.ffn_down_exps.weight", DS41_TENSOR_Q4_K);
  refuses(
      "a gate that differs from its up", "blk.7.ffn_gate_exps.weight",
      gate == DS41_TENSOR_IQ2_XXS ? DS41_TENSOR_IQ2_S : DS41_TENSOR_IQ2_XXS);
  refuses("an MXFP4 shared expert", "blk.7.ffn_up_shexp.weight",
          DS41_TENSOR_MXFP4);
}

// The fixture of each build the lock installs: the weights directory of a
// model's files, lower-cased, e.g. UD-Q2_K_XL/... is ud-q2_k_xl.tensors.
std::map<std::string, std::set<std::string>> InstalledBuilds() {
  const std::string path = gufo::testing::SourcePath(GUFO_DS41_MODELS_LOCK);
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "weights_layout_test: cannot read %s\n", path.c_str());
    std::exit(1);
  }
  const std::string text{std::istreambuf_iterator<char>(in), {}};
  const gufo::json::Value lock = gufo::json::parse(text);
  std::map<std::string, std::set<std::string>> builds;
  const gufo::json::Value* models = lock.find("models");
  Expect(models != nullptr && !models->empty(), "the lock lists models");
  if (models == nullptr)
    return builds;
  for (const auto& [id, model] : models->members()) {
    const gufo::json::Value* weights = model.find("weights");
    const gufo::json::Value* files =
        weights == nullptr ? nullptr : weights->find("files");
    Expect(files != nullptr && !files->empty(), id + " locks weights");
    if (files == nullptr)
      continue;
    for (const auto& file : files->items()) {
      const std::string& name = file.member_str("path");
      const size_t slash = name.find('/');
      Expect(slash != std::string::npos, id + " weights sit in a directory");
      std::string build = name.substr(0, slash);
      std::transform(build.begin(), build.end(), build.begin(),
                     [](unsigned char c) { return std::tolower(c); });
      builds[build + ".tensors"].insert(id);
    }
  }
  return builds;
}

/* A resident engine widens its passes only into memory the load check leaves:
 * a host that just fits the model keeps 2,048 rows. */
void CheckResidentBatch() {
  constexpr uint64_t kGiB = 1ull << 30, kNeeded = 148 * kGiB;
  struct Case {
    uint64_t available;
    uint32_t rows;
  };
  constexpr Case kCases[] = {
      {0, 8192},  // unknown
      {kNeeded, 2048},
      {kNeeded + kGiB, 2048},
      {kNeeded + 2 * kGiB, 4096},
      {kNeeded + 4 * kGiB, 4096},
      {kNeeded + 5 * kGiB, 8192},
      {kNeeded + 40 * kGiB, 8192},
  };
  for (const Case& c : kCases) {
    const uint32_t rows = ds41_resident_prefill_batch(c.available, kNeeded);
    Expect(rows == c.rows, std::to_string(c.available >> 30) +
                               " GiB available for 148: " +
                               std::to_string(rows) + "-row passes");
  }
}

void CheckRouterResidency() {
  constexpr uint64_t kRouterBytes = DS41_N_EMBD * 384ull * 4,
                     kOutputBytes = 4096;
  const auto resident = [&](bool exact) {
    Directory directory(ReadTable("ud-q2_k_xl.tensors"));
    auto weights = std::make_unique<ds41_weights>();
    Expect(Bind(directory, weights.get()).empty(), "the routers' build binds");
    std::vector<uint8_t> file(kRouterBytes);
    directory.Find("output.weight")->bytes = kOutputBytes;
    for (uint32_t il = 0; il < DS41_N_LAYER; ++il)
      weights->layer[il].ffn_gate_inp->bytes = kRouterBytes;
    if (!exact) {
      const uint32_t bits = 0x3f800001u;
      std::memcpy(file.data(), &bits, sizeof(bits));
    }
    directory.model.n_shards = 1;
    directory.model.shard_data[0] = file.data();
    const std::vector<uint16_t> narrow =
        ds41_narrow_f32_routers(weights.get(), &directory.model);
    Expect(narrow.empty() != exact,
           std::string(exact ? "narrowable" : "unnarrowable") +
               " routers narrow as BF16 holds them");
    return ds41_model_resident_bytes(&directory.model, weights.get(), false);
  };
  const uint64_t narrowed = resident(true);
  Expect(
      narrowed == kOutputBytes + DS41_N_LAYER * kRouterBytes / 2,
      "narrowed routers count as their BF16 copy, not their F32 tensors, got " +
          std::to_string(narrowed));
  const uint64_t widened = resident(false);
  Expect(widened == kOutputBytes + DS41_N_LAYER * kRouterBytes,
         "routers BF16 cannot hold stay resident as F32, got " +
             std::to_string(widened));
}

}  // namespace

/* A TP2 rank's row slice of a tensor: its offset, rows and bytes, and for
 * an expert tensor the stride between experts, for an even split and the
 * uneven 256-row-aligned splits; a split off whole rows is refused. */
void CheckRankRows() {
  // Q8_0: 34 bytes per 32 elements, so a 5120-wide row is 5440 bytes.
  const uint64_t row = 5120 / 32 * 34;
  const auto make = [&](std::vector<uint64_t> dims) {
    ds41_tensor t{};
    t.type = DS41_TENSOR_Q8_0;
    t.ndim = static_cast<uint32_t>(dims.size());
    t.elements = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
      t.dim[i] = dims[i];
      t.elements *= dims[i];
    }
    t.bytes = t.elements / 32 * 34;
    t.abs_offset = 1000;
    t.rel_offset = 100;
    return t;
  };
  for (uint32_t rank = 0; rank < 2; ++rank) {
    ds41_tensor dense = make({5120, 2304});
    ds41_tensor_take_rank_rows(&dense, rank, 1280);
    const uint64_t first = rank == 0 ? 0 : 1280;
    const uint64_t rows = rank == 0 ? 1280 : 1024;
    Expect(
        dense.abs_offset == 1000 + first * row &&
            dense.rel_offset == 100 + first * row && dense.dim[1] == rows &&
            dense.bytes == rows * row && dense.elements == rows * 5120 &&
            dense.first_row == first && ds41_tensor_full_rows(&dense) == 2304 &&
            ds41_tensor_is_slice(&dense),
        "an uneven dense split takes rank " + std::to_string(rank) + "'s rows");
    ds41_tensor experts = make({5120, 2304, 384});
    ds41_tensor_take_rank_rows(&experts, rank, 1152);
    Expect(experts.abs_offset == 1000 + rank * 1152 * row &&
               experts.dim[1] == 1152 && experts.bytes == 1152 * row * 384 &&
               ds41_tensor_expert_stride(&experts) == 2304 * row,
           "an expert split takes each expert's rows of rank " +
               std::to_string(rank));
  }
  ds41_tensor whole = make({5120, 2304});
  Expect(!ds41_tensor_is_slice(&whole) && ds41_tensor_full_rows(&whole) == 2304,
         "a whole tensor is no slice");
  for (uint32_t rank = 0; rank < 2; ++rank) {
    ds41_tensor none = make({5120, 2304}), all = none;
    ds41_tensor_take_rank_rows(&none, rank, rank == 0 ? 0 : 2304);
    ds41_tensor_take_rank_rows(&all, rank, rank == 0 ? 2304 : 0);
    Expect(none.dim[1] == 0 && none.bytes == 0 && none.elements == 0 &&
               ds41_tensor_full_rows(&none) == 2304 && all.dim[1] == 2304 &&
               all.bytes == 2304 * row && all.abs_offset == 1000,
           "rank " + std::to_string(rank) + " may take no row or all");
  }
  {
    ds41_tensor t = make({5120, 2304});
    bool refused = false;
    try {
      ds41_tensor_take_rank_rows(&t, 0, 2305);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    Expect(refused, "a split of more rows than there are is refused");
  }
  ds41_tensor twice = make({5120, 2304});
  ds41_tensor_take_rank_rows(&twice, 1, 1152);
  bool refused = false;
  try {
    ds41_tensor_take_rank_rows(&twice, 1, 576);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Expect(refused, "a slice is not split again");
}

int main() {
  CheckRankRows();
  CheckResidentBatch();
  CheckRouterResidency();
  // {layer, gate and up type, down type} rows to check in each build.
  const std::map<std::string, std::vector<std::vector<uint32_t>>> kBuilds = {
      {"ud-iq2_xxs.tensors",
       {{0, DS41_TENSOR_IQ1_S, DS41_TENSOR_Q2_K},
        {12, DS41_TENSOR_IQ2_XXS, DS41_TENSOR_IQ2_S},
        {39, DS41_TENSOR_IQ2_S, DS41_TENSOR_IQ2_S}}},
      {"ud-q2_k_xl.tensors",
       {{0, DS41_TENSOR_IQ2_XS, DS41_TENSOR_MXFP4},
        {3, DS41_TENSOR_IQ2_XXS, DS41_TENSOR_IQ2_XXS},
        {7, DS41_TENSOR_IQ2_XXS, DS41_TENSOR_IQ3_XXS},
        {17, DS41_TENSOR_IQ2_S, DS41_TENSOR_MXFP4},
        {22, DS41_TENSOR_IQ2_S, DS41_TENSOR_IQ3_S},
        {25, DS41_TENSOR_IQ3_XXS, DS41_TENSOR_IQ3_S},
        {39, DS41_TENSOR_IQ3_XXS, DS41_TENSOR_IQ3_XXS}}},
      {"ud-q4_k_xl.tensors",
       {{0, DS41_TENSOR_MXFP4, DS41_TENSOR_MXFP4},
        {20, DS41_TENSOR_MXFP4, DS41_TENSOR_MXFP4},
        {39, DS41_TENSOR_MXFP4, DS41_TENSOR_MXFP4}}},
  };
  for (const auto& [fixture, ids] : InstalledBuilds()) {
    Expect(kBuilds.count(fixture) != 0,
           *ids.begin() + " installs a build with no " + fixture + " check");
  }
  for (const auto& [fixture, by_layer] : kBuilds)
    CheckBuild(fixture, by_layer);
  if (failures == 0)
    std::printf("PASS\n");
  return failures == 0 ? 0 : 1;
}

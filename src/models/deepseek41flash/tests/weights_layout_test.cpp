// DeepSeek V4.1 Flash weight layout: the loader binds the tensor table of each
// supported Unsloth build and refuses a routed expert type its kernels lack.
// The tables in tests/fixtures come from the builds' shard headers. Every
// build that `gufo model install` fetches (models.lock.json) must have one.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

}  // namespace

int main() {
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

#include "src/models/nemochonk_nano/nemochonk_lora_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <gufo/ext/experimental/lora_adapter.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace gufo::models::nemochonk {
using namespace ::gufo::lora;
namespace {
// GGUF declarations repeat the same projection in each block. List it once,
// in declaration order, alongside any unprefixed site such as token_embd.
std::string SupportedSitesHint(std::span<const TextSite> sites) {
  std::vector<std::string_view> names;
  for (const auto& site : sites) {
    std::string_view name = site.name;
    if (name.ends_with(".weight"))
      name.remove_suffix(std::string_view(".weight").size());
    if (auto dot = name.rfind('.'); dot != name.npos)
      name.remove_prefix(dot + 1);
    if (std::ranges::find(names, name) == names.end())
      names.push_back(name);
  }
  if (names.empty())
    return {};
  std::string hint = " (this model accepts factors only for ";
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i)
      hint += i + 1 == names.size() ? " and " : ", ";
    hint += names[i];
  }
  return hint + ")";
}

bool FactorDims(const std::vector<std::uint64_t>& dims, std::size_t expected) {
  return dims.size() >= expected &&
         std::ranges::all_of(dims.begin() + expected, dims.end(),
                             [](std::uint64_t d) { return d == 1; });
}

std::vector<float> Factor(const core::GgufTensorInfo& info) {
  Tensor view{.data = info.data, .shape = {}};
  switch (info.type) {
    case core::GgmlType::kF32:
      view.dtype = Dtype::kF32;
      break;
    case core::GgmlType::kF16:
      view.dtype = Dtype::kF16;
      break;
    case core::GgmlType::kBF16:
      view.dtype = Dtype::kBf16;
      break;
    default:
      throw std::invalid_argument(std::string(info.name) +
                                  " requires F32, F16 or BF16 factors");
  }
  const auto count = info.ElementCount();
  const auto width = view.dtype == Dtype::kF32 ? 4u : 2u;
  if (!info.sized || !info.data || count == 0 ||
      count > std::vector<float>{}.max_size() || info.size_bytes % width ||
      info.size_bytes / width != count)
    throw std::invalid_argument(std::string(info.name) +
                                " has an invalid factor byte extent");
  for (auto dim : info.dimensions) {
    if (dim > std::numeric_limits<int>::max())
      throw std::invalid_argument(std::string(info.name) +
                                  " dimension exceeds supported range");
    view.shape.push_back(static_cast<int>(dim));
  }
  auto values = Floats(view, 0, count);
  if (!std::ranges::all_of(values, [](float v) { return std::isfinite(v); }))
    throw std::invalid_argument(std::string(info.name) +
                                " contains a nonfinite factor");
  return values;
}
}  // namespace

TextAdapter ReadLoraAdapter(
    const std::filesystem::path& path, std::string_view architecture,
    std::span<const TextSite> sites, const core::GgufReader* base,
    std::size_t staging_budget,
    std::span<const std::string_view> unsupported_metadata) try {
  std::string error;
  // Binding and hashing must observe the same bytes, even during an in-place
  // rewrite. Only the widened factors survive registration.
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = file.tellg();
  if (size < 0 || !std::in_range<std::size_t>(size) ||
      !std::in_range<std::streamsize>(size))
    throw std::invalid_argument("cannot read adapter file size");
  if (static_cast<std::size_t>(size) > staging_budget)
    throw std::invalid_argument(
        "file exceeds available registration staging memory");
  staging_budget -= static_cast<std::size_t>(size);
  const auto bytes =
      std::make_unique_for_overwrite<char[]>(static_cast<std::size_t>(size));
  if (!file.seekg(0) || !file.read(bytes.get(), size))
    throw std::invalid_argument("cannot read complete adapter file");
  auto reader = core::GgufReader::OpenMemory(
      bytes.get(), size, &error,
      {.single_file = true, .descriptor_allowance = &staging_budget});
  if (!reader)
    throw std::invalid_argument(error);
  auto require = [&](std::string_view key, std::string_view expected) {
    if (reader->GetMetadataString(key) != expected)
      throw std::invalid_argument(std::string(key) + " must be " +
                                  std::string(expected));
  };
  require("general.type", "adapter");
  require("general.architecture", architecture);
  require("adapter.type", "lora");
  // A projection extracted from quantized W is specific to those weights.
  // Check the optional pin in the same snapshot as the factors. Ordinary
  // unpinned LoRAs do not pay for a full model hash.
  constexpr std::string_view pin = "adapter.nemochonk.gguf_sha256_v1";
  if (reader->FindMetadata(pin)) {
    const auto expected = reader->GetMetadataString(pin);
    if (!expected || expected->size() != 64 ||
        expected->find_first_not_of("0123456789abcdef") !=
            std::string_view::npos)
      throw std::invalid_argument("invalid NemoChonk base identity");
    if (!base || *expected != core::GgufIdentityHex(*base))
      throw std::invalid_argument(
          "adapter needs a different base model; check the GGUF and "
          "quantization");
  }
  const auto reject_metadata = [&](std::string_view key) {
    if (reader->FindMetadata(key))
      throw std::invalid_argument(std::string(key) + " is unsupported");
  };
  reject_metadata("adapter.alora.invocation_tokens");
  reject_metadata("adapter.lora.use_dora");
  for (auto key : unsupported_metadata)
    reject_metadata(key);
  std::optional<float> alpha;
  for (auto key : {"adapter.lora.alpha", "adapter.lora_alpha"}) {
    const auto* meta = reader->FindMetadata(key);
    if (!meta)
      continue;
    auto value = reader->GetMetadataFloat32(key);
    if (meta->type != core::GgufValueType::kFloat32 || !value ||
        !std::isfinite(*value))
      throw std::invalid_argument(std::string(key) + " requires a finite F32");
    if (alpha && alpha != value)
      throw std::invalid_argument(
          "conflicting adapter.lora.alpha and adapter.lora_alpha");
    alpha = value;
  }
  if (reader->GetTensors().empty())
    throw std::invalid_argument("no factor pairs");
  const auto charge = [&](std::size_t count, std::size_t width,
                          std::string_view what) {
    if (count > staging_budget / width)
      throw std::invalid_argument(
          std::string(what) + " exceeds available registration staging memory");
    staging_budget -= count * width;
  };
  // Reserve the binder's live index nodes, including tree links and padding.
  constexpr auto node_overhead = 6 * sizeof(void*);
  charge(sites.size(),
         sizeof(std::string_view) + sizeof(TextSite*) + node_overhead,
         "site index");
  charge(reader->GetTensorCount(),
         3 * (sizeof(std::string_view) + 2 * sizeof(void*) + node_overhead),
         "factor index");
  std::map<std::string_view, const TextSite*> declared;
  for (const auto& site : sites) {
    // UploadDeviceLora accepts a pre-parsed adapter. Enforce the same
    // device constraints here as RegisterDeviceLora does for other models.
    if (!std::in_range<std::uint32_t>(site.inputs) ||
        !std::in_range<std::uint32_t>(site.outputs) ||
        !std::in_range<std::uint32_t>(site.experts) ||
        (site.layout != TextLayout::Embedding && site.inputs % 4 != 0))
      throw std::invalid_argument(site.name +
                                  ": unsupported HIP factor dimensions");
    if (!declared.emplace(site.name, &site).second)
      throw std::invalid_argument(site.name + " is declared twice");
  }

  struct Halves {
    const core::GgufTensorInfo *a{}, *b{};
  };
  std::map<std::uint64_t, const core::GgufTensorInfo*> extents;
  std::map<std::string_view, Halves> halves;
  for (const auto& info : reader->GetTensors()) {
    if (!extents.emplace(info.offset, &info).second)
      throw std::invalid_argument(std::string(info.name) +
                                  " overlaps another factor");
    const bool a = info.name.ends_with(".lora_a");
    if (!a && !info.name.ends_with(".lora_b"))
      throw std::invalid_argument(std::string(info.name) +
                                  " requires .lora_a or .lora_b");
    auto& pair = halves[info.name.substr(0, info.name.size() - 7)];
    auto& half = a ? pair.a : pair.b;
    if (half)
      throw std::invalid_argument(std::string(info.name) + " is duplicated");
    half = &info;
  }
  std::uint64_t end = 0;
  for (const auto& [offset, tensor] : extents) {
    if (offset < end)
      throw std::invalid_argument(std::string(tensor->name) +
                                  " overlaps another factor");
    end = offset +
          tensor->size_bytes;  // Core bounded the extent by the mapped file.
  }
  TextAdapter adapter;
  adapter.alpha = alpha.value_or(0);
  const auto optional_text = [&](std::string_view key) {
    const auto text = reader->GetMetadataString(key);
    if (!text && reader->FindMetadata(key))
      throw std::invalid_argument(std::string(key) + " requires a string");
    if (text)
      charge(text->size() + 1, 1, key);
    return std::string(text.value_or(""));
  };
  adapter.task_name = optional_text("adapter.lora.task_name");
  adapter.prompt_prefix = optional_text("adapter.lora.prompt_prefix");
  charge(halves.size(), sizeof(TextPair), "factor pairs");
  adapter.pairs.reserve(halves.size());
  std::set<std::uint32_t> bound;
  for (const auto& [name, pair] : halves) {
    if (!pair.a || !pair.b)
      throw std::invalid_argument(
          std::string(name) + (pair.a ? ".lora_b" : ".lora_a") + " is missing");
    auto found = declared.find(name);
    if (found == declared.end())
      throw std::invalid_argument(std::string(name) + " has no declared site" +
                                  SupportedSitesHint(sites));
    const auto& site = *found->second;
    if (!bound.insert(site.id).second)
      throw std::invalid_argument(site.name +
                                  " overlaps an already bound site");
    const bool experts = site.layout == TextLayout::ExpertStack;
    const bool embedding = site.layout == TextLayout::Embedding;
    auto dims = experts ? 3u : 2u;
    auto a = pair.a->dimensions;
    // GGML writers before December 2026 dropped trailing ones, so a rank-1
    // lora_a can be stored as [inputs].
    if (a.size() == 1)
      a.push_back(1);
    const auto& b = pair.b->dimensions;
    if (!FactorDims(a, dims) || a[embedding ? 1 : 0] != site.inputs ||
        (experts && a[2] != site.experts))
      throw std::invalid_argument(std::string(pair.a->name) +
                                  " dimensions disagree with declared site");
    const auto rank = a[embedding ? 0 : 1];
    if (rank < 1 || rank > kTextLoraMaxRank)
      throw std::invalid_argument(std::string(pair.a->name) +
                                  " rank must be 1.." +
                                  std::to_string(kTextLoraMaxRank));
    if (!FactorDims(b, dims) || b[0] != rank || b[1] != site.outputs ||
        (experts && b[2] != site.experts))
      throw std::invalid_argument(
          std::string(pair.b->name) +
          " dimensions disagree with rank or declared site");
    for (const auto* tensor : {pair.a, pair.b}) {
      const auto count = tensor->ElementCount();
      if (count > staging_budget / sizeof(float))
        throw std::invalid_argument(std::string(tensor->name) +
                                    " exceeds available FP32 staging memory");
      staging_budget -= static_cast<std::size_t>(count) * sizeof(float);
    }
    adapter.pairs.push_back({static_cast<std::size_t>(&site - sites.data()),
                             static_cast<std::uint32_t>(rank), Factor(*pair.a),
                             Factor(*pair.b)});
  }
  adapter.fingerprint = core::GgufIdentityHex(*reader);
  return adapter;
} catch (const std::runtime_error& e) {
  throw std::invalid_argument(path.string() + ": " + e.what());
} catch (const std::invalid_argument& e) {
  throw std::invalid_argument(path.string() + ": " + e.what());
}
}  // namespace gufo::models::nemochonk

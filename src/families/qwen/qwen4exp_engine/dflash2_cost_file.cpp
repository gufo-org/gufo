#include "src/families/qwen/qwen4exp_engine/dflash2_cost_file.hpp"

#include <array>
#include <cmath>
#include <exception>
#include <fstream>
#include <sstream>
#include <system_error>

#include "gufo/ext/json.hpp"

namespace gufo::models::qwen4exp {
namespace {

template<std::size_t N>
bool ReadArray(const json::Value& table, const char* key,
               std::array<double, N>* out) {
  const json::Value* v = table.find(key);
  if (v == nullptr || !v->is_array() || v->size() != N)
    return false;
  for (std::size_t i = 0; i < N; ++i) {
    const json::Value& item = v->items()[i];
    if (!item.is_number())
      return false;
    (*out)[i] = item.as_double();
  }
  return true;
}

bool ReadNumber(const json::Value& table, const char* key, double* out) {
  const json::Value* v = table.find(key);
  if (v == nullptr || !v->is_number())
    return false;
  *out = v->as_double();
  return true;
}

bool Valid(const Dflash2CostTable& t) {
  bool valid = std::isfinite(t.draft) && t.draft >= 0 &&
               std::isfinite(t.draft_per_session) && t.draft_per_session >= 0;
  for (double v : t.one)
    valid = valid && std::isfinite(v) && v >= 0;
  for (double v : t.base)
    valid = valid && std::isfinite(v) && v >= 0;
  for (double v : t.slope)
    valid = valid && std::isfinite(v) && v >= 0;
  return valid;
}

// The DFlash2 costs `entry` holds ({"dflash2": {...}}); `name` names it in
// errors.
std::optional<Dflash2CostTable> ParseEntry(const json::Value& entry,
                                           const std::string& name,
                                           std::string* error) {
  const json::Value* d = entry.find("dflash2");
  if (d == nullptr || !d->is_object()) {
    *error = "no DFlash2 costs for " + name;
    return std::nullopt;
  }
  Dflash2CostTable t{};
  if (!ReadArray(*d, "one", &t.one) || !ReadArray(*d, "base", &t.base) ||
      !ReadArray(*d, "slope", &t.slope) || !ReadNumber(*d, "draft", &t.draft) ||
      !ReadNumber(*d, "draft_per_session", &t.draft_per_session) || !Valid(t)) {
    *error = "invalid DFlash2 costs for " + name;
    return std::nullopt;
  }
  return t;
}

// The file's root, refusing other formats.
std::optional<json::Value> ParseRoot(std::string_view json,
                                     std::string* error) {
  json::Value root;
  try {
    root = json::parse(json);
  } catch (const std::exception& e) {
    *error = std::string("not valid JSON (") + e.what() + ")";
    return std::nullopt;
  }
  const json::Value* format = root.find("format");
  if (format == nullptr || !format->is_number() ||
      format->as_double() != kMachineCostsFormat) {
    *error = "unknown format";
    return std::nullopt;
  }
  return root;
}

}  // namespace

std::optional<Dflash2CostTable> ParseDflash2Costs(std::string_view json,
                                                  std::string_view architecture,
                                                  std::string* error) {
  const auto root = ParseRoot(json, error);
  if (!root)
    return std::nullopt;
  const json::Value* architectures = root->find("architectures");
  if (architectures == nullptr || !architectures->is_object()) {
    *error = "no architectures";
    return std::nullopt;
  }
  const json::Value* entry =
      architecture.empty() ? nullptr
                           : architectures->find(std::string(architecture));
  const std::string name =
      entry != nullptr ? std::string(architecture) : std::string("default");
  if (entry == nullptr)
    entry = architectures->find(name);
  if (entry == nullptr) {
    *error = "no " + name + " architecture";
    return std::nullopt;
  }
  return ParseEntry(*entry, name, error);
}

std::optional<Dflash2CostTable> BuiltinDflash2Costs(const ModelTraits& traits,
                                                    std::string* error) {
  std::string why;
  auto costs = ParseDflash2Costs(traits.dflash2_machine_costs(), {}, &why);
  if (!costs && error != nullptr)
    *error =
        std::string(traits.display_name()) + " built-in DFlash2 costs: " + why;
  return costs;
}

std::filesystem::path Dflash2CostOverridePath(
    const std::filesystem::path& data_directory) {
  return data_directory / "gufo" / "machine-costs.json";
}

Dflash2CostsResult LoadDflash2Costs(std::string_view builtin,
                                    const std::filesystem::path& override_file,
                                    std::string_view model,
                                    std::string_view architecture) {
  Dflash2CostsResult result;
  std::string error;
  result.costs = ParseDflash2Costs(builtin, architecture, &error);
  if (!result.costs) {
    result.message = "the built-in DFlash2 costs do not read: " + error;
    return result;
  }
  std::error_code ec;
  if (override_file.empty() || !std::filesystem::exists(override_file, ec))
    return result;
  const auto ignored = [&](const std::string& why) {
    result.message = override_file.string() + ": " + why + "; using " +
                     std::string(model) + "'s built-in DFlash2 costs";
    result.warning = true;
    return result;
  };
  std::ifstream in(override_file, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  if (!in)
    return ignored("could not be read");
  const auto root = ParseRoot(text.str(), &error);
  if (!root)
    return ignored(error);
  const json::Value* models = root->find("models");
  if (models == nullptr || !models->is_object())
    return ignored("no models");
  const json::Value* entry = models->find(std::string(model));
  if (entry == nullptr)
    return result;
  const auto costs = ParseEntry(*entry, std::string(model), &error);
  if (!costs)
    return ignored(error);
  result.costs = costs;
  result.message = "using " + std::string(model) + "'s DFlash2 costs in " +
                   override_file.string();
  return result;
}

}  // namespace gufo::models::qwen4exp

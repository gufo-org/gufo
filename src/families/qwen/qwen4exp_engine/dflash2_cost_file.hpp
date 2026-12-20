// Machine costs files: a model's DFlash2 cycle costs as data.
//
// Every model ships one, src/models/<model>/machine-costs.json, embedded at
// build time (ModelTraits::dflash2_machine_costs); maintainers update it:
//
//   {
//     "note": "...",
//     "format": 1,
//     "model": "qwen38-flash-next",
//     "architectures": {
//       "default": {"dflash2": {"one": [...], "base": [...], "slope": [...],
//                               "draft": 2.2, "draft_per_session": 0.6}}
//     }
//   }
//
// "architectures" maps a GPU architecture ("gfx1150") to its costs; a GPU
// without its own entry uses "default", which every file needs.
//
// A user overrides them in one file for every model,
// `<data>/gufo/machine-costs.json` (Dflash2CostOverridePath), which gufo
// reads but never writes. A user's file describes their own machine, so each
// "models" entry holds the costs directly, without architectures:
//
//   {"format": 1, "models": {"qwen38-flash-next": {"dflash2": {...}}}}
//
// A model without an entry keeps its built-in costs. An entry that does not
// read is ignored with a warning, and that model's built-in costs apply.
//
// The costs are fixed for a server's life and never come from request
// timings, so a seeded sampled request replays the same widths.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

/// The file layout version; a reader refuses other versions.
inline constexpr int kMachineCostsFormat = 1;

/// The DFlash2 costs a machine costs file gives `architecture` (an empty or
/// unlisted architecture takes "default"), or nothing with `error` set.
[[nodiscard]] std::optional<Dflash2CostTable> ParseDflash2Costs(
    std::string_view json, std::string_view architecture, std::string* error);

/// The model's built-in costs for the default architecture, or nothing with
/// `error` (if given) saying why its file does not read.
[[nodiscard]] std::optional<Dflash2CostTable> BuiltinDflash2Costs(
    const ModelTraits& traits, std::string* error);

/// `<data_directory>/gufo/machine-costs.json`.
[[nodiscard]] std::filesystem::path Dflash2CostOverridePath(
    const std::filesystem::path& data_directory);

/// The costs to use and what to log about them.
struct Dflash2CostsResult {
  /// Empty only when the built-in file does not read (`message` says why).
  std::optional<Dflash2CostTable> costs;
  /// One line for the log; empty when the built-in costs apply as usual.
  std::string message;
  /// Whether `message` is a warning (an override entry that does not read).
  bool warning = false;
};

/// `model`'s entry in the override file when the file has one that reads,
/// else the built-in file's costs.
[[nodiscard]] Dflash2CostsResult LoadDflash2Costs(
    std::string_view builtin, const std::filesystem::path& override_file,
    std::string_view model, std::string_view architecture);

}  // namespace gufo::models::qwen4exp

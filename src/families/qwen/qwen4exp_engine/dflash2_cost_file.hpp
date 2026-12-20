// The machine costs file: a model's DFlash2 cycle costs as data, in the user's
// cache, so the costs a server prices widths with live outside the executable.
//
// One JSON file per model, `<cache>/machine-costs/<model>.json`:
//
//   {
//     "note": "...",
//     "format": 1,
//     "model": "qwen38-flash-next",
//     "release": "0.44.0",
//     "version_hash": "sha256:...",
//     "architectures": {
//       "default": {"dflash2": {"one": [...], "base": [...], "slope": [...],
//                               "draft": 2.2, "draft_per_session": 0.6}}
//     }
//   }
//
// "architectures" maps a GPU architecture ("gfx1150") to its costs; a GPU
// without its own entry uses "default". Gufo writes only "default", from the
// model's built-in table (ModelTraits::dflash2_default_costs).
//
// "version_hash" is "sha256:" and the SHA-256 of the format, release, model
// and every cost (Dflash2CostFileHash) when gufo wrote the file, or "custom".
// Gufo replaces a file only when the hash matches its contents, that is a
// file it wrote and nobody edited, and the file's release or costs differ
// from this build's. A file whose hash is "custom", missing or does not
// match (hand edits) is never written; it is used as long as it reads. A
// file that does not read (unknown format, bad values) is left alone and
// the built-in table is used.
//
// The costs are fixed for a server's life and never come from request
// timings, so a seeded sampled request replays the same widths.
#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

/// The file's layout version; a reader refuses other versions.
inline constexpr int kDflash2CostFileFormat = 1;

/// `<cache_directory>/machine-costs/<model>.json`.
[[nodiscard]] std::filesystem::path Dflash2CostFilePath(
    const std::filesystem::path& cache_directory, std::string_view model);

/// One "architectures" entry.
struct Dflash2ArchitectureCosts {
  std::string architecture;
  Dflash2CostTable costs;
};

/// "sha256:<hex>" over the format, `release`, `model` and the architectures'
/// costs, in sorted architecture order.
[[nodiscard]] std::string Dflash2CostFileHash(
    std::string_view release, std::string_view model,
    std::span<const Dflash2ArchitectureCosts> architectures);

/// The costs to use and what to log about them.
struct Dflash2CostFileResult {
  Dflash2CostTable costs;
  /// One line for the log; empty when the file matched this build.
  std::string message;
  /// Whether `message` is a warning (a file that does not read, or one
  /// gufo could not write).
  bool warning = false;
};

/// Reads `file` for `architecture` (an empty or unknown architecture uses
/// "default"), writing it from `defaults` when it is missing or is an
/// unedited file from another release or build.
[[nodiscard]] Dflash2CostFileResult LoadDflash2CostFile(
    const std::filesystem::path& file, std::string_view model,
    std::string_view release, std::string_view architecture,
    const Dflash2CostTable& defaults);

}  // namespace gufo::models::qwen4exp

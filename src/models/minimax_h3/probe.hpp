#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "src/ext/video.hpp"
#include "src/models/minimax_h3/generation.hpp"

namespace gufo::models::minimax_h3 {

[[nodiscard]] bool ProbeMinimaxH3(std::string_view model_root);
[[nodiscard]] bool ResolveMinimaxH3Artifacts(
    std::string_view model_root, std::string_view source_manifest = {},
    std::string* error = nullptr);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::VideoRunner> CreateMinimaxH3Runner(
    const std::string& model_root, std::string* error = nullptr);
#endif

[[nodiscard]] std::optional<ext::VideoParameters> ResolvePreset(
    std::string_view name, std::string* error = nullptr);
[[nodiscard]] std::optional<int> ResolveDuration(std::string_view seconds,
                                                 std::string* error = nullptr);
[[nodiscard]] gufo::minimax_h3::GenerationParameters GenerationParametersOf(
    const ext::VideoParameters& parameters);
[[nodiscard]] bool ValidateParameters(const ext::VideoParameters& parameters,
                                      std::string* error = nullptr);
[[nodiscard]] bool CheckLoras(std::span<const ext::VideoLora> loras,
                              std::string* error = nullptr);
// Whether the model can condition on the request's references: the Ref2VA
// transformer is installed, and every file is one that MiniMax takes.
[[nodiscard]] bool CheckReferences(const ext::VideoRequest& request,
                                   std::string* error = nullptr);
// The length of a video that follows the files and names none; empty when they
// leave it open.
[[nodiscard]] std::optional<std::string> ReferenceSeconds(
    std::span<const std::filesystem::path> paths, std::string* error = nullptr);
[[nodiscard]] std::string ParametersJson(const ext::VideoParameters& parameters,
                                         std::uint64_t seed,
                                         std::string_view prompt_sha256);
[[nodiscard]] std::string TelemetryJson(const ext::VideoTelemetry& telemetry);

/// The provider without its runner, which only a HIP build has.
[[nodiscard]] ext::VideoProvider Provider();

}  // namespace gufo::models::minimax_h3

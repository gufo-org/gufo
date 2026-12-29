#ifndef GUFO_CLI_VIDEO_HPP_
#define GUFO_CLI_VIDEO_HPP_

#include <cstdint>
#include <filesystem>

#include "gufo/cli.h"

namespace gufo::cli {

[[nodiscard]] std::filesystem::path DefaultH3SourceManifest();

// What `gufo video` asks the MiniMax H3 provider for; the Rust command
// (src/cli/src/video/mod.rs) applies the overrides and writes the
// reports. See GufoCliHost.
void VideoPreset(GufoCliBytes name, void* context,
                 GufoCliVideoParametersFn parameters, GufoCliOut out) noexcept;
void VideoReferenceFrames(const GufoCliBytes* references,
                          std::size_t reference_count, std::int32_t* frames,
                          GufoCliOut out) noexcept;
void VideoDescribe(const GufoVideoParameters* parameters, std::uint64_t seed,
                   GufoCliBytes prompt_sha256, GufoCliOut out) noexcept;
void VideoGenerate(const GufoCliVideoRequest* request, GufoCliOut out) noexcept;

}  // namespace gufo::cli

#endif  // GUFO_CLI_VIDEO_HPP_

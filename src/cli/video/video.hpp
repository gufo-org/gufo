#ifndef GUFO_CLI_VIDEO_HPP_
#define GUFO_CLI_VIDEO_HPP_

#include <filesystem>
#include <optional>
#include <string>

#include "src/ext/video.hpp"

namespace gufo::cli {

struct VideoCliOptions {
  ext::VideoRequest request;
  std::filesystem::path parameters_path;
  std::filesystem::path telemetry_path;
  bool profile{false};
};

/// What the command line sets on top of the selected preset.
struct VideoOverrides {
  std::string preset = "exact";
  std::optional<std::string> selected_frames;
  std::string kernel = "row-parallel";
  std::optional<int> width, height, output_width, output_height;
  std::optional<int> frames, steps, blocks, reuse;
  bool no_audio = false;
  bool no_mux = false;
};

/// `gufo video` after its command line was read (src/cli/dispatch).
struct VideoArguments {
  VideoCliOptions options;
  VideoOverrides overrides;
};

[[nodiscard]] std::filesystem::path DefaultH3SourceManifest();
/// The defaults before the command line: seed 42 and the pinned manifest.
[[nodiscard]] VideoArguments DefaultVideoArguments();
/// Applies the preset and the overrides and validates the request; on
/// failure sets `error`, which may stay empty.
[[nodiscard]] std::optional<VideoCliOptions> ResolveVideoOptions(
    VideoArguments arguments, std::string* error = nullptr);
/// Resolves and generates the video; returns the exit code. Sets
/// `print_usage` when the usage follows what it printed.
[[nodiscard]] int RunVideo(VideoArguments arguments, bool* print_usage);

}  // namespace gufo::cli

#endif  // GUFO_CLI_VIDEO_HPP_

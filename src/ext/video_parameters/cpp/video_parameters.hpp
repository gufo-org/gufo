#pragma once

#include <cstdint>
#include <string>

#include "gufo/video_parameters.h"
#include "src/ext/video.hpp"

namespace gufo::ext {

/// `parameters` for Rust, valid while it is.
[[nodiscard]] inline GufoVideoParameters LendVideoParameters(
    const VideoParameters& parameters) {
  // Naming every member makes a new one a compile error here.
  const auto& [preset, internal_width, internal_height, output_width,
               output_height, frames, evaluations, active_blocks,
               reuse_interval, row_parallel_attention, decode_audio, mux,
               selected_frames, aspect_ratio] = parameters;
  return {
      .preset = {reinterpret_cast<const std::uint8_t*>(preset.data()),
                 preset.size()},
      .internal_width = internal_width,
      .internal_height = internal_height,
      .output_width = output_width,
      .output_height = output_height,
      .frames = frames,
      .evaluations = evaluations,
      .active_blocks = active_blocks,
      .reuse_interval = reuse_interval,
      .row_parallel_attention = row_parallel_attention,
      .decode_audio = decode_audio,
      .mux = mux,
      .selected_frames = selected_frames.data(),
      .selected_frame_count = selected_frames.size(),
      .aspect_ratio = {reinterpret_cast<const std::uint8_t*>(
                           aspect_ratio.data()),
                       aspect_ratio.size()},
  };
}

/// A copy of what Rust lends.
[[nodiscard]] inline VideoParameters ReadVideoParameters(
    const GufoVideoParameters& parameters) {
  VideoParameters read{
      .preset = {},
      .internal_width = parameters.internal_width,
      .internal_height = parameters.internal_height,
      .output_width = parameters.output_width,
      .output_height = parameters.output_height,
      .frames = parameters.frames,
      .evaluations = parameters.evaluations,
      .active_blocks = parameters.active_blocks,
      .reuse_interval = parameters.reuse_interval,
      .row_parallel_attention = parameters.row_parallel_attention,
      .decode_audio = parameters.decode_audio,
      .mux = parameters.mux,
      .selected_frames = {},
      .aspect_ratio = {},
  };
  if (parameters.preset.len != 0)
    read.preset.assign(reinterpret_cast<const char*>(parameters.preset.data),
                       parameters.preset.len);
  if (parameters.selected_frame_count != 0)
    read.selected_frames.assign(
        parameters.selected_frames,
        parameters.selected_frames + parameters.selected_frame_count);
  if (parameters.aspect_ratio.len != 0)
    read.aspect_ratio.assign(
        reinterpret_cast<const char*>(parameters.aspect_ratio.data),
        parameters.aspect_ratio.len);
  return read;
}

}  // namespace gufo::ext

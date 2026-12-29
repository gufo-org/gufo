#ifndef GUFO_MODELS_MINIMAX_H3_MEDIA_HPP_
#define GUFO_MODELS_MINIMAX_H3_MEDIA_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

struct MediaMuxTelemetry {
  std::uint64_t video_bytes{0};
  std::uint64_t audio_bytes{0};
  std::size_t maximum_audio_staging_bytes{0};
  int child_status{-1};
  bool cancelled{false};
};

struct MediaProbe {
  std::string video_codec;
  int width{0};
  int height{0};
  double video_frame_rate{0.0};
  double video_start_seconds{0.0};
  double video_duration_seconds{0.0};

  std::string audio_codec;
  int audio_channels{0};
  int audio_sample_rate{0};
  double audio_start_seconds{0.0};
  double audio_duration_seconds{0.0};
};

struct MediaVideoOptions {
  int input_width{0};
  int input_height{0};
  int output_width{0};
  int output_height{0};
  int fps{0};
};

// RGB is frame-major, row-major, interleaved RGB24. PCM is channel-major F32.
// Both streams are written concurrently in bounded chunks; no second complete
// uncompressed media buffer or temporary media file is created.
[[nodiscard]] bool WriteSynchronizedMp4(
    const std::filesystem::path& path, std::span<const std::uint8_t> rgb24,
    int frame_count, const MediaVideoOptions& video,
    std::span<const float> channel_major_pcm, int samples, int channels,
    int sample_rate, const CancellationToken* cancellation,
    MediaMuxTelemetry* telemetry, std::string* error = nullptr);

[[nodiscard]] bool WriteSynchronizedMp4(
    const std::filesystem::path& path, std::span<const std::uint8_t> rgb24,
    int frame_count, int width, int height, int fps,
    std::span<const float> channel_major_pcm, int samples, int channels,
    int sample_rate, const CancellationToken* cancellation,
    MediaMuxTelemetry* telemetry, std::string* error = nullptr);

[[nodiscard]] bool ProbeMediaFile(const std::filesystem::path& path,
                                  MediaProbe* probe,
                                  std::string* error = nullptr);

// What a clip that conditions a generation holds. Only plain files of the
// containers the released pipeline takes are opened: MP4, MOV, Matroska, WebM,
// WAV, MP3, FLAC and Ogg.
struct ClipProbe {
  // Indexes of the first moving-picture and the first sound stream, or -1.
  // Cover art is not a moving picture.
  int video_stream{-1};
  int audio_stream{-1};
  // Size as displayed: with square pixels, after the rotation the file asks
  // for.
  double display_width{0.0};
  double display_height{0.0};
  double video_seconds{0.0};
  double audio_seconds{0.0};
  int audio_sample_rate{0};
};
[[nodiscard]] bool ProbeClip(const std::filesystem::path& path,
                             ClipProbe* probe, std::string* error = nullptr);

// The first `maximum_frames` frames at 24 per second, scaled to width x height
// RGB24 as the released pipeline does. `rgb24` holds *frames of them.
[[nodiscard]] bool DecodeClipFrames(const std::filesystem::path& path,
                                    int video_stream, int width, int height,
                                    int maximum_frames,
                                    const CancellationToken* cancellation,
                                    std::string* rgb24, int* frames,
                                    std::string* error = nullptr);

// The first `maximum_seconds` of sound as channel-major stereo F32 at
// `sample_rate`; none if the stream is empty there. `convert_rate` tells that
// the file has another rate.
[[nodiscard]] bool DecodeClipSound(const std::filesystem::path& path,
                                   int audio_stream, int sample_rate,
                                   bool convert_rate, double maximum_seconds,
                                   const CancellationToken* cancellation,
                                   std::vector<float>* channel_major_pcm,
                                   std::string* error = nullptr);

// torchaudio.transforms.Resample with its defaults, channel by channel.
[[nodiscard]] std::vector<float> ResampleSound(
    std::span<const float> channel_major_pcm, int channels, int from_rate,
    int to_rate);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_MEDIA_HPP_

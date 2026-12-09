#ifndef GUFO_SERVING_MEDIA_MEDIA_VIDEO_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_VIDEO_HPP_

// Video containers for the media routes. Frames travel between the codec and
// the runner as a file of packed RGBA8 frames ("raw" below), so a job holds
// at most a few frames in memory. `MediaVideoIo` is the seam: the FFmpeg
// implementation runs the `ffmpeg` and `ffprobe` executables, and tests
// inject their own.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "src/ext/image.hpp"

namespace gufo::server {

/// Upper bounds on what a media job decodes or writes.
struct MediaVideoLimits {
  std::size_t max_frames{3600};
  /// Width times height of one decoded or produced frame.
  std::uint64_t max_frame_pixels{std::uint64_t{3840} * 2160};
  /// Frames times pixels over a whole output: 8 GiB of raw RGBA.
  std::uint64_t max_total_pixels{std::uint64_t{2} * 1024 * 1024 * 1024};
};

struct MediaVideoInfo {
  int width{0};
  int height{0};
  double fps{0.0};
  std::size_t frames{0};
  bool has_audio{false};
};

struct MediaVideoDecodeOptions {
  /// Frames per second to sample; 0 keeps the source rate.
  double fps{0.0};
  /// Scale down to fit, keeping the aspect ratio; 0 leaves that axis.
  int max_width{0};
  int max_height{0};
  MediaVideoLimits limits;
};

class MediaVideoIo {
public:
  virtual ~MediaVideoIo() = default;
  /// Decodes the first video stream of `input` into `raw`. Fails with an
  /// English message for an unreadable input or one over the limits.
  [[nodiscard]] virtual bool Decode(const std::filesystem::path& input,
                                    const MediaVideoDecodeOptions& options,
                                    const std::filesystem::path& raw,
                                    MediaVideoInfo* info,
                                    std::string* error) = 0;
  /// Encodes `raw` frames of `width` x `height` at `fps` as an H.264 MP4 in
  /// `output`, copying the first audio stream of `audio_source` when it is
  /// not empty.
  [[nodiscard]] virtual bool Encode(const std::filesystem::path& raw, int width,
                                    int height, double fps,
                                    const std::filesystem::path& audio_source,
                                    const std::filesystem::path& output,
                                    std::string* error) = 0;
  /// Writes `video` to `output` with its audio replaced by `audio_wav`,
  /// trimmed to the shorter of the two.
  [[nodiscard]] virtual bool ReplaceAudio(
      const std::filesystem::path& video,
      const std::filesystem::path& audio_wav,
      const std::filesystem::path& output, std::string* error) = 0;
};

/// The `ffmpeg`/`ffprobe` subprocess implementation.
[[nodiscard]] std::shared_ptr<MediaVideoIo> MakeFfmpegVideoIo();

/// Reads packed RGBA8 frames of one size in order.
class RawFrameReader {
public:
  RawFrameReader(const std::filesystem::path& path, int width, int height);
  /// False at the end or on a short frame.
  [[nodiscard]] bool Next(ext::ImageBuffer* frame);

private:
  std::ifstream input_;
  int width_;
  int height_;
};

/// Appends packed RGBA8 frames of one size.
class RawFrameWriter {
public:
  explicit RawFrameWriter(const std::filesystem::path& path);
  [[nodiscard]] bool Write(const ext::ImageBuffer& frame);
  [[nodiscard]] bool Close();
  [[nodiscard]] std::size_t frames() const noexcept { return frames_; }

private:
  std::ofstream output_;
  std::size_t frames_{0};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_VIDEO_HPP_

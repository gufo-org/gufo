#include "src/serving/media/media_video.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/process.hpp"

namespace gufo::server {
namespace {

constexpr double kMinFps = 0.1;
constexpr double kMaxFps = 1000.0;

std::string Number(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.6g", value);
  return buffer;
}

// "30000/1001" or "25".
double ParseRate(std::string_view text) {
  const auto slash = text.find('/');
  const auto parse = [](std::string_view part) {
    double value = 0.0;
    const auto [end, error] =
        std::from_chars(part.data(), part.data() + part.size(), value);
    return error == std::errc{} && end == part.data() + part.size() ? value
                                                                    : 0.0;
  };
  if (slash == std::string_view::npos)
    return parse(text);
  const double denominator = parse(text.substr(slash + 1));
  return denominator > 0.0 ? parse(text.substr(0, slash)) / denominator : 0.0;
}

bool RunFfmpeg(const std::vector<std::string>& arguments, std::string* error) {
  std::string start_error;
  const int status = platform::RunInherited(platform::FfmpegProgram(),
                                            arguments, &start_error);
  if (status == 0)
    return true;
  if (error)
    *error = status < 0 ? "ffmpeg is not available: " + start_error
                        : "ffmpeg exited with status " + std::to_string(status);
  return false;
}

struct Probed {
  int width{0};
  int height{0};
  double fps{0.0};
  double duration{0.0};
  bool has_audio{false};
};

bool Probe(const std::filesystem::path& input, Probed* probed,
           std::string* error) {
  const std::vector<std::string> arguments = {
      "-v",
      "error",
      "-show_entries",
      "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,duration:"
      "stream_side_data=rotation:format=duration",
      "-of",
      "json",
      input.string(),
  };
  std::string output;
  std::string run_error;
  if (!platform::RunCapture(platform::FfprobeProgram(), arguments, &output,
                            &run_error)) {
    if (error)
      *error = "the video cannot be read: " + run_error;
    return false;
  }
  json::Value root;
  try {
    root = json::parse(output);
  } catch (const std::exception&) {
    if (error)
      *error = "the video cannot be read";
    return false;
  }
  bool video = false;
  if (const auto* streams = root.find("streams");
      streams && streams->is_array()) {
    for (const auto& stream : streams->items()) {
      const std::string type = stream.member_str("codec_type", "");
      if (type == "audio") {
        probed->has_audio = true;
      } else if (type == "video" && !video) {
        video = true;
        probed->width = static_cast<int>(stream.member_size("width"));
        probed->height = static_cast<int>(stream.member_size("height"));
        // The video stream's own length: a longer audio track must not make
        // a short clip look too long.
        probed->duration = ParseRate(stream.member_str("duration", "0"));
        probed->fps = ParseRate(stream.member_str("avg_frame_rate", ""));
        if (!(probed->fps > 0.0))
          probed->fps = ParseRate(stream.member_str("r_frame_rate", ""));
        if (const auto* side = stream.find("side_data_list");
            side && side->is_array()) {
          for (const auto& entry : side->items()) {
            const auto rotation =
                std::lround(std::fabs(entry.member_double("rotation")));
            if (rotation % 180 == 90)
              std::swap(probed->width, probed->height);
          }
        }
      }
    }
  }
  if (const auto* format = root.find("format");
      format && !(probed->duration > 0.0))
    probed->duration = ParseRate(format->member_str("duration", "0"));
  if (!video || probed->width <= 0 || probed->height <= 0 ||
      !(probed->fps > 0.0)) {
    if (error)
      *error = "the upload has no readable video stream";
    return false;
  }
  // Rates outside this range are corrupt or adversarial headers; they would
  // turn a short clip into millions of scheduled frames.
  if (probed->fps < kMinFps || probed->fps > kMaxFps) {
    if (error)
      *error = "the video frame rate must be between 0.1 and 1000 fps";
    return false;
  }
  return true;
}

class FfmpegVideoIo final : public MediaVideoIo {
public:
  bool Decode(const std::filesystem::path& input,
              const MediaVideoDecodeOptions& options,
              const std::filesystem::path& raw, MediaVideoInfo* info,
              std::string* error) override {
    Probed probed;
    if (!Probe(input, &probed, error))
      return false;
    double scale = 1.0;
    if (options.max_width > 0 && probed.width > options.max_width)
      scale = std::min(scale,
                       static_cast<double>(options.max_width) / probed.width);
    if (options.max_height > 0 && probed.height > options.max_height)
      scale = std::min(scale,
                       static_cast<double>(options.max_height) / probed.height);
    const int width =
        std::max(1, static_cast<int>(std::lround(probed.width * scale)));
    const int height =
        std::max(1, static_cast<int>(std::lround(probed.height * scale)));
    const double fps = options.fps > 0.0 ? options.fps : probed.fps;
    const auto pixels = static_cast<std::uint64_t>(width) * height;
    if (pixels > options.limits.max_frame_pixels) {
      if (error)
        *error = "the video frames are too large";
      return false;
    }
    // The total pixel bound caps the frames as well, so the raw file stays
    // within it however long the clip is.
    const std::size_t max_frames = static_cast<std::size_t>(
        std::min<std::uint64_t>(options.limits.max_frames,
                                options.limits.max_total_pixels / pixels));
    if (max_frames == 0) {
      if (error)
        *error = "the video frames are too large";
      return false;
    }
    if (probed.duration > 0.0 &&
        probed.duration * fps > static_cast<double>(max_frames) + 1) {
      if (error)
        *error = "the video has more than " + std::to_string(max_frames) +
                 " frames at this size";
      return false;
    }
    // Always resample to `fps`: without the filter a variable-rate source
    // comes out at its nominal rate, with duplicated frames that no longer
    // match `info.fps` or the audio track.
    std::string filters = "fps=" + Number(fps) + ",";
    filters += "scale=" + std::to_string(width) + ":" + std::to_string(height) +
               ":flags=lanczos";
    if (!RunFfmpeg({"-nostdin", "-v", "error", "-y", "-i", input.string(),
                    "-map", "0:v:0", "-vf", filters, "-frames:v",
                    std::to_string(max_frames + 1), "-f", "rawvideo",
                    "-pix_fmt", "rgba", raw.string()},
                   error))
      return false;
    std::error_code size_error;
    const auto bytes = std::filesystem::file_size(raw, size_error);
    const std::uint64_t frame_bytes = pixels * 4;
    if (size_error || bytes == 0 || bytes % frame_bytes != 0) {
      if (error)
        *error = "the video decoded to no whole frames";
      return false;
    }
    const auto frames = static_cast<std::size_t>(bytes / frame_bytes);
    if (frames > max_frames) {
      if (error)
        *error = "the video has more than " + std::to_string(max_frames) +
                 " frames at this size";
      return false;
    }
    *info = {.width = width,
             .height = height,
             .fps = fps,
             .frames = frames,
             .has_audio = probed.has_audio};
    return true;
  }

  bool Encode(const std::filesystem::path& raw, int width, int height,
              double fps, const std::filesystem::path& audio_source,
              const std::filesystem::path& output,
              std::string* error) override {
    std::vector<std::string> arguments = {
        "-nostdin",   "-v",
        "error",      "-y",
        "-f",         "rawvideo",
        "-pix_fmt",   "rgba",
        "-s",         std::to_string(width) + "x" + std::to_string(height),
        "-framerate", Number(fps),
        "-i",         raw.string()};
    if (!audio_source.empty()) {
      arguments.insert(arguments.end(),
                       {"-i", audio_source.string(), "-map", "0:v:0", "-map",
                        "1:a:0?", "-c:a", "aac", "-b:a", "192k"});
    }
    // H.264 in 4:2:0 needs even dimensions; pad one edge pixel when odd.
    arguments.insert(arguments.end(),
                     {"-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                      "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                      "-movflags", "+faststart", "-f", "mp4", output.string()});
    return RunFfmpeg(arguments, error);
  }

  bool ReplaceAudio(const std::filesystem::path& video,
                    const std::filesystem::path& audio_wav,
                    const std::filesystem::path& output,
                    std::string* error) override {
    return RunFfmpeg(
        {"-nostdin",   "-v",           "error",     "-y",
         "-i",         video.string(), "-i",        audio_wav.string(),
         "-map",       "0:v:0",        "-map",      "1:a:0",
         "-c:v",       "copy",         "-c:a",      "aac",
         "-b:a",       "192k",         "-shortest", "-movflags",
         "+faststart", "-f",           "mp4",       output.string()},
        error);
  }
};

}  // namespace

std::shared_ptr<MediaVideoIo> MakeFfmpegVideoIo() {
  return std::make_shared<FfmpegVideoIo>();
}

RawFrameReader::RawFrameReader(const std::filesystem::path& path, int width,
                               int height)
    : input_(path, std::ios::binary), width_(width), height_(height) {}

bool RawFrameReader::Next(ext::ImageBuffer* frame) {
  frame->width = width_;
  frame->height = height_;
  frame->rgba.resize(static_cast<std::size_t>(width_) *
                     static_cast<std::size_t>(height_) * 4);
  input_.read(reinterpret_cast<char*>(frame->rgba.data()),
              static_cast<std::streamsize>(frame->rgba.size()));
  return input_.gcount() == static_cast<std::streamsize>(frame->rgba.size());
}

RawFrameWriter::RawFrameWriter(const std::filesystem::path& path)
    : output_(path, std::ios::binary | std::ios::trunc) {}

bool RawFrameWriter::Write(const ext::ImageBuffer& frame) {
  output_.write(reinterpret_cast<const char*>(frame.rgba.data()),
                static_cast<std::streamsize>(frame.rgba.size()));
  if (!output_)
    return false;
  ++frames_;
  return true;
}

bool RawFrameWriter::Close() {
  output_.close();
  return !output_.fail();
}

}  // namespace gufo::server

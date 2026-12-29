#include "src/models/minimax_h3/media.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gufo/ext/platform/process.hpp>
#include <numbers>
#include <numeric>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {
namespace {

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

bool SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

using KeyValues = std::vector<std::pair<std::string, std::string>>;

std::string_view Trim(std::string_view value) {
  while (!value.empty() && (value.front() == ' ' || value.front() == '\t' ||
                            value.front() == '\r' || value.front() == '\n')) {
    value.remove_prefix(1);
  }
  while (!value.empty() && (value.back() == ' ' || value.back() == '\t' ||
                            value.back() == '\r' || value.back() == '\n')) {
    value.remove_suffix(1);
  }
  return value;
}

KeyValues ParseKeyValues(std::string_view output) {
  KeyValues entries;
  while (!output.empty()) {
    const std::size_t end = output.find('\n');
    std::string_view line = output.substr(0, end);
    output = end == std::string_view::npos ? std::string_view{}
                                           : output.substr(end + 1);
    line = Trim(line);
    if (line.empty()) {
      continue;
    }
    const std::size_t equal = line.find('=');
    if (equal == std::string_view::npos) {
      continue;
    }
    entries.emplace_back(std::string(Trim(line.substr(0, equal))),
                         std::string(Trim(line.substr(equal + 1))));
  }
  return entries;
}

const std::string* FindValue(const KeyValues& entries, std::string_view key) {
  for (const auto& [name, value] : entries) {
    if (name == key) {
      return &value;
    }
  }
  return nullptr;
}

bool ParseInteger(std::string_view text, int* output) {
  if (text.empty()) {
    return false;
  }
  int value = 0;
  const auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) {
    return false;
  }
  *output = value;
  return true;
}

bool ParseDouble(std::string_view text, double* output) {
  if (text.empty() || text == "N/A") {
    *output = 0.0;
    return true;
  }
  double value = 0.0;
  const auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size() ||
      !std::isfinite(value)) {
    return false;
  }
  *output = value;
  return true;
}

bool ParseRate(std::string_view text, double* output) {
  const std::size_t slash = text.find('/');
  if (slash == std::string_view::npos) {
    return ParseDouble(text, output);
  }
  double numerator = 0.0;
  double denominator = 0.0;
  if (!ParseDouble(text.substr(0, slash), &numerator) ||
      !ParseDouble(text.substr(slash + 1), &denominator) ||
      denominator == 0.0) {
    return false;
  }
  *output = numerator / denominator;
  return std::isfinite(*output);
}

}  // namespace

bool WriteSynchronizedMp4(const std::filesystem::path& path,
                          std::span<const std::uint8_t> rgb24, int frame_count,
                          const MediaVideoOptions& video,
                          std::span<const float> channel_major_pcm, int samples,
                          int channels, int sample_rate,
                          const CancellationToken* cancellation,
                          MediaMuxTelemetry* telemetry, std::string* error) {
  if (path.empty() || frame_count <= 0 || video.input_width <= 0 ||
      video.input_height <= 0 || video.output_width <= 0 ||
      video.output_height <= 0 || video.fps <= 0 || samples <= 0 ||
      channels <= 0 || sample_rate <= 0) {
    return SetError(error, "invalid MiniMax H3 media multiplexing arguments");
  }

  std::error_code filesystem_error;
  const std::filesystem::path partial_path =
      gufo::platform::PartialMediaPath(path);
  std::filesystem::remove(partial_path, filesystem_error);

  gufo::platform::MuxProcessTelemetry mux_telemetry;
  const auto is_cancelled = [&] { return IsCancelled(cancellation); };
  const bool ok = gufo::platform::RunMediaMux(
      partial_path, rgb24, frame_count, video.input_width, video.input_height,
      video.output_width, video.output_height, video.fps, channel_major_pcm,
      samples, channels, sample_rate, is_cancelled, &mux_telemetry, error);

  if (telemetry != nullptr) {
    telemetry->video_bytes = mux_telemetry.video_bytes;
    telemetry->audio_bytes = mux_telemetry.audio_bytes;
    telemetry->maximum_audio_staging_bytes =
        mux_telemetry.maximum_audio_staging_bytes;
    telemetry->child_status = mux_telemetry.child_status;
    telemetry->cancelled = mux_telemetry.cancelled;
  }
  if (!ok) {
    std::filesystem::remove(partial_path, filesystem_error);
    return false;
  }

  MediaProbe probe;
  const double expected_video_duration =
      static_cast<double>(frame_count) / video.fps;
  const double expected_audio_duration =
      static_cast<double>(samples) / sample_rate;
  if (!ProbeMediaFile(partial_path, &probe, error) ||
      probe.video_codec != "h264" || probe.audio_codec != "aac" ||
      probe.width != video.output_width ||
      probe.height != video.output_height ||
      std::abs(probe.video_frame_rate - video.fps) > 1.0e-6 ||
      probe.audio_channels != channels ||
      probe.audio_sample_rate != sample_rate ||
      std::abs(probe.video_start_seconds - probe.audio_start_seconds) >
          1.0 / sample_rate ||
      std::abs(probe.video_duration_seconds - expected_video_duration) >
          1.0 / video.fps ||
      std::abs(probe.audio_duration_seconds - expected_audio_duration) >
          2048.0 / sample_rate ||
      std::abs(probe.video_duration_seconds - probe.audio_duration_seconds) >
          0.075) {
    std::filesystem::remove(partial_path, filesystem_error);
    if (error != nullptr && error->empty()) {
      *error = "generated MiniMax H3 media violates the delivery contract";
    }
    return false;
  }

  std::filesystem::rename(partial_path, path, filesystem_error);
  if (filesystem_error) {
    const std::string message = filesystem_error.message();
    std::filesystem::remove(partial_path, filesystem_error);
    SetError(error, "cannot publish generated media: " + message);
    return false;
  }
  return true;
}

bool WriteSynchronizedMp4(const std::filesystem::path& path,
                          std::span<const std::uint8_t> rgb24, int frame_count,
                          int width, int height, int fps,
                          std::span<const float> channel_major_pcm, int samples,
                          int channels, int sample_rate,
                          const CancellationToken* cancellation,
                          MediaMuxTelemetry* telemetry, std::string* error) {
  return WriteSynchronizedMp4(path, rgb24, frame_count,
                              {.input_width = width,
                               .input_height = height,
                               .output_width = width,
                               .output_height = height,
                               .fps = fps},
                              channel_major_pcm, samples, channels, sample_rate,
                              cancellation, telemetry, error);
}

bool ProbeMediaFile(const std::filesystem::path& path, MediaProbe* probe,
                    std::string* error) {
  if (path.empty() || probe == nullptr) {
    return SetError(error, "invalid MiniMax H3 media probe arguments");
  }
  *probe = {};
  const std::string path_text = path.string();
  std::string video_output;
  std::vector<std::string> video_arguments = {
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=codec_name,width,height,r_frame_rate,start_time,duration",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(),
                                  video_arguments, &video_output, error)) {
    return false;
  }
  const KeyValues video = ParseKeyValues(video_output);
  const std::string* video_codec = FindValue(video, "codec_name");
  const std::string* width = FindValue(video, "width");
  const std::string* height = FindValue(video, "height");
  const std::string* frame_rate = FindValue(video, "r_frame_rate");
  const std::string* video_start = FindValue(video, "start_time");
  const std::string* video_duration = FindValue(video, "duration");
  if (video_codec == nullptr || width == nullptr || height == nullptr ||
      frame_rate == nullptr || video_start == nullptr ||
      video_duration == nullptr || !ParseInteger(*width, &probe->width) ||
      !ParseInteger(*height, &probe->height) ||
      !ParseRate(*frame_rate, &probe->video_frame_rate) ||
      !ParseDouble(*video_start, &probe->video_start_seconds) ||
      !ParseDouble(*video_duration, &probe->video_duration_seconds)) {
    return SetError(error,
                    "FFprobe returned malformed MiniMax H3 video metadata");
  }
  probe->video_codec = *video_codec;

  std::string audio_output;
  std::vector<std::string> audio_arguments = {
      "-v",
      "error",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=codec_name,channels,sample_rate,start_time,duration",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(),
                                  audio_arguments, &audio_output, error)) {
    return false;
  }
  const KeyValues audio = ParseKeyValues(audio_output);
  const std::string* audio_codec = FindValue(audio, "codec_name");
  const std::string* audio_channels = FindValue(audio, "channels");
  const std::string* audio_rate = FindValue(audio, "sample_rate");
  const std::string* audio_start = FindValue(audio, "start_time");
  const std::string* audio_duration = FindValue(audio, "duration");
  if (audio_codec == nullptr || audio_channels == nullptr ||
      audio_rate == nullptr || audio_start == nullptr ||
      audio_duration == nullptr ||
      !ParseInteger(*audio_channels, &probe->audio_channels) ||
      !ParseInteger(*audio_rate, &probe->audio_sample_rate) ||
      !ParseDouble(*audio_start, &probe->audio_start_seconds) ||
      !ParseDouble(*audio_duration, &probe->audio_duration_seconds)) {
    return SetError(error,
                    "FFprobe returned malformed MiniMax H3 audio metadata");
  }
  probe->audio_codec = *audio_codec;
  return true;
}

namespace {

// Clips come from users: no container that opens other files or addresses.
const std::vector<std::string> kClipInput = {"-v",
                                             "error",
                                             "-protocol_whitelist",
                                             "file",
                                             "-format_whitelist",
                                             "mov,matroska,wav,mp3,flac,ogg"};

std::vector<std::string> ClipArguments(const std::filesystem::path& path) {
  std::vector<std::string> arguments = kClipInput;
  arguments.insert(arguments.end(), {"-i", "file:" + path.string()});
  return arguments;
}

double PositiveNumber(const json::Value* value) {
  double number = 0.0;
  if (value == nullptr) {
    return 0.0;
  }
  if (value->IsNumber()) {
    number = value->AsDouble();
  } else if (!value->IsString() || !ParseRate(value->AsString(), &number)) {
    return 0.0;
  }
  return std::isfinite(number) && number > 0.0 ? number : 0.0;
}

double PositiveNumber(const json::Value& object, std::string_view key) {
  return PositiveNumber(object.Find(key));
}

// "16:9"; 0 when unknown, which FFprobe writes as 0:1 or N/A.
double DisplayRatio(const json::Value* value) {
  if (value == nullptr || !value->IsString()) {
    return 0.0;
  }
  std::string text = value->AsString();
  std::ranges::replace(text, ':', '/');
  double ratio = 0.0;
  return ParseRate(text, &ratio) && ratio > 0.0 ? ratio : 0.0;
}

// Degrees, from the display matrix or the tag of older files.
double Rotation(const json::Value& stream) {
  const auto degrees = [](const json::Value* value) {
    double number = 0.0;
    if (value != nullptr && value->IsNumber()) {
      number = value->AsDouble();
    } else if (value != nullptr && value->IsString()) {
      (void)ParseDouble(value->AsString(), &number);
    }
    return number;
  };
  if (const json::Value* list = stream.Find("side_data_list");
      list != nullptr && list->IsArray()) {
    for (const json::Value& item : list->AsArray()) {
      if (item.IsObject() && item.Find("rotation") != nullptr) {
        return degrees(item.Find("rotation"));
      }
    }
  }
  const json::Value* tags = stream.Find("tags");
  return tags != nullptr && tags->IsObject() ? degrees(tags->Find("rotate"))
                                             : 0.0;
}

// The length of a stream, or 0. Matroska and WebM keep it in a tag, as
// hours:minutes:seconds.
double StreamSeconds(const json::Value& stream) {
  if (const double seconds = PositiveNumber(stream, "duration");
      seconds > 0.0) {
    return seconds;
  }
  const json::Value* tags = stream.Find("tags");
  const json::Value* tag =
      tags != nullptr && tags->IsObject() ? tags->Find("DURATION") : nullptr;
  if (tag == nullptr || !tag->IsString()) {
    return 0.0;
  }
  double total = 0.0;
  std::string_view rest = tag->AsString();
  for (int part = 0; part < 3; ++part) {
    const std::size_t end = part < 2 ? rest.find(':') : rest.size();
    double value = 0.0;
    if (end == std::string_view::npos ||
        !ParseDouble(rest.substr(0, end), &value) || !(value >= 0.0)) {
      return 0.0;
    }
    total = total * 60.0 + value;
    rest.remove_prefix(std::min(end + 1, rest.size()));
  }
  return std::isfinite(total) ? total : 0.0;
}

bool IsCoverArt(const json::Value& stream) {
  const json::Value* disposition = stream.Find("disposition");
  return disposition != nullptr && disposition->IsObject() &&
         PositiveNumber(*disposition, "attached_pic") > 0.0;
}

}  // namespace

bool ProbeClip(const std::filesystem::path& path, ClipProbe* probe,
               std::string* error) {
  if (path.empty() || probe == nullptr) {
    return SetError(error, "invalid MiniMax H3 clip probe arguments");
  }
  *probe = {};
  std::vector<std::string> arguments = ClipArguments(path);
  arguments.insert(
      arguments.end(),
      {"-show_entries",
       "stream=index,codec_type,width,height,duration,sample_rate,"
       "avg_frame_rate,r_frame_rate,nb_frames,sample_aspect_ratio,"
       "display_aspect_ratio:stream_disposition=attached_pic"
       ":stream_tags=rotate,DURATION:stream_side_data=rotation:format=duration",
       "-of", "json"});
  std::string output;
  if (!platform::RunCapture(platform::FfprobeProgram(), arguments, &output,
                            nullptr)) {
    return SetError(error,
                    "not a readable MP4, MOV, Matroska, WebM, WAV, MP3, FLAC "
                    "or Ogg file");
  }
  try {
    const json::Value root = json::Parse(output);
    const json::Value* streams = root.Find("streams");
    const json::Value* format = root.Find("format");
    const double container_seconds =
        format == nullptr ? 0.0 : PositiveNumber(*format, "duration");
    if (streams == nullptr) {
      return SetError(error, "it holds neither pictures nor sound");
    }
    // A container may only know the length of the whole file.
    double longest = container_seconds;
    for (const json::Value& stream : streams->AsArray()) {
      longest = std::max(longest, StreamSeconds(stream));
    }
    for (const json::Value& stream : streams->AsArray()) {
      const json::Value* type = stream.Find("codec_type");
      const json::Value* index = stream.Find("index");
      if (type == nullptr || !type->IsString() || index == nullptr) {
        continue;
      }
      const auto number = static_cast<int>(index->AsInt64());
      if (type->AsString() == "video" && probe->video_stream < 0 &&
          !IsCoverArt(stream)) {
        const double height = PositiveNumber(stream, "height");
        const double coded_width = PositiveNumber(stream, "width");
        const double ratio = DisplayRatio(stream.Find("display_aspect_ratio"));
        const double pixel = DisplayRatio(stream.Find("sample_aspect_ratio"));
        const double width = ratio > 0.0   ? ratio * height
                             : pixel > 0.0 ? coded_width * pixel
                                           : coded_width;
        double rate = PositiveNumber(stream, "avg_frame_rate");
        if (rate == 0.0) {
          rate = PositiveNumber(stream, "r_frame_rate");
        }
        if (width == 0.0 || height == 0.0 || rate == 0.0) {
          return SetError(error, "its pictures have no size or frame rate");
        }
        const double radians = Rotation(stream) * std::numbers::pi / 180.0;
        const double quarters = Rotation(stream) / 90.0;
        if (std::abs(quarters - std::round(quarters)) * 90.0 <= 1e-6) {
          const bool turned = std::fmod(std::round(quarters), 2.0) != 0.0;
          probe->display_width = turned ? height : width;
          probe->display_height = turned ? width : height;
        } else {
          const double cosine = std::abs(std::cos(radians));
          const double sine = std::abs(std::sin(radians));
          probe->display_width = width * cosine + height * sine;
          probe->display_height = width * sine + height * cosine;
        }
        probe->video_seconds = StreamSeconds(stream);
        if (probe->video_seconds == 0.0) {
          const double frames = PositiveNumber(stream, "nb_frames");
          probe->video_seconds = frames > 0.0 ? frames / rate : longest;
        }
        probe->video_stream = number;
      } else if (type->AsString() == "audio" && probe->audio_stream < 0) {
        const double rate = PositiveNumber(stream, "sample_rate");
        if (rate < 1.0 || rate > 768000.0) {
          return SetError(error, "its sound has no usable sample rate");
        }
        probe->audio_sample_rate = static_cast<int>(rate);
        probe->audio_seconds = StreamSeconds(stream);
        if (probe->audio_seconds == 0.0) {
          probe->audio_seconds = longest;
        }
        probe->audio_stream = number;
      }
    }
  } catch (const json::Error&) {
    return SetError(error, "FFprobe returned malformed metadata");
  }
  if (probe->video_stream < 0 && probe->audio_stream < 0) {
    return SetError(error, "it holds neither pictures nor sound");
  }
  return true;
}

bool DecodeClipFrames(const std::filesystem::path& path, int video_stream,
                      int width, int height, int maximum_frames,
                      const CancellationToken* cancellation, std::string* rgb24,
                      int* frames, std::string* error) {
  if (video_stream < 0 || width <= 0 || height <= 0 || maximum_frames <= 0 ||
      rgb24 == nullptr || frames == nullptr) {
    return SetError(error, "invalid MiniMax H3 clip decode arguments");
  }
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3U;
  std::vector<std::string> arguments = ClipArguments(path);
  arguments.insert(arguments.end(),
                   {"-map", "0:" + std::to_string(video_stream), "-an", "-vf",
                    "fps=" + std::to_string(kH3FramesPerSecond) +
                        ",scale=" + std::to_string(width) + ":" +
                        std::to_string(height) + ":flags=lanczos,setsar=1",
                    "-frames:v", std::to_string(maximum_frames), "-f",
                    "rawvideo", "-pix_fmt", "rgb24", "pipe:1"});
  const platform::CaptureOptions options{
      .max_bytes = frame_bytes * maximum_frames,
      .is_cancelled = [&] { return IsCancelled(cancellation); }};
  rgb24->reserve(options.max_bytes);
  if (!platform::RunCapture(platform::FfmpegProgram(), arguments, options,
                            rgb24, error)) {
    return false;
  }
  if (rgb24->empty() || rgb24->size() % frame_bytes != 0) {
    return SetError(error, "FFmpeg returned an incomplete frame");
  }
  *frames = static_cast<int>(rgb24->size() / frame_bytes);
  return true;
}

bool DecodeClipSound(const std::filesystem::path& path, int audio_stream,
                     int sample_rate, bool convert_rate, double maximum_seconds,
                     const CancellationToken* cancellation,
                     std::vector<float>* channel_major_pcm,
                     std::string* error) {
  constexpr std::size_t kFrameBytes = 2 * sizeof(float);
  if (audio_stream < 0 || sample_rate <= 0 || !(maximum_seconds > 0.0) ||
      channel_major_pcm == nullptr) {
    return SetError(error, "invalid MiniMax H3 clip sound arguments");
  }
  std::array<char, 32> seconds{};
  (void)std::snprintf(seconds.data(), seconds.size(), "%.9g", maximum_seconds);
  std::vector<std::string> arguments = ClipArguments(path);
  arguments.insert(
      arguments.end(),
      {"-map", "0:" + std::to_string(audio_stream), "-vn", "-ac", "2"});
  if (convert_rate) {
    arguments.insert(arguments.end(), {"-ar", std::to_string(sample_rate)});
  }
  arguments.insert(arguments.end(),
                   {"-t", seconds.data(), "-f", "f32le", "pipe:1"});
  std::string interleaved;
  // A second to spare: the container may round the end up to a whole packet.
  const auto samples_limit = static_cast<std::size_t>(
      std::ceil((maximum_seconds + 1.0) * sample_rate));
  if (!platform::RunCapture(
          platform::FfmpegProgram(), arguments,
          {.max_bytes = samples_limit * kFrameBytes,
           .is_cancelled = [&] { return IsCancelled(cancellation); }},
          &interleaved, error)) {
    return false;
  }
  if (interleaved.size() % kFrameBytes != 0) {
    return SetError(error, "FFmpeg returned no complete sound");
  }
  const std::size_t samples = interleaved.size() / kFrameBytes;
  channel_major_pcm->resize(samples * 2U);
  for (std::size_t sample = 0; sample < samples; ++sample) {
    std::array<float, 2> pair{};
    std::memcpy(pair.data(), interleaved.data() + sample * kFrameBytes,
                kFrameBytes);
    if (!std::isfinite(pair[0]) || !std::isfinite(pair[1])) {
      return SetError(error, "its sound is not finite");
    }
    (*channel_major_pcm)[sample] = pair[0];
    (*channel_major_pcm)[samples + sample] = pair[1];
  }
  return true;
}

std::vector<float> ResampleSound(std::span<const float> channel_major_pcm,
                                 int channels, int from_rate, int to_rate) {
  if (channels <= 0 || from_rate <= 0 || to_rate <= 0 || from_rate == to_rate) {
    return {channel_major_pcm.begin(), channel_major_pcm.end()};
  }
  // torchaudio's windowed sinc (functional.py _get_sinc_resample_kernel):
  // `up` filters, one for each output sample of a block of `down` input
  // samples. Only the taps inside the window are kept; it is zero elsewhere.
  constexpr double kWidth = 6.0, kRolloff = 0.99;
  const int divisor = std::gcd(from_rate, to_rate);
  const int down = from_rate / divisor, up = to_rate / divisor;
  const double base = std::min(down, up) * kRolloff;
  const auto reach = static_cast<int>(std::ceil(kWidth * down / base));
  const int taps = 2 * reach + 2;
  std::vector<float> filters(static_cast<std::size_t>(up) * taps);
  std::vector<int> first(up);
  for (int phase = 0; phase < up; ++phase) {
    // Its input position, in the float32 step of the reference.
    const double offset = static_cast<float>(-phase) / static_cast<float>(up);
    first[phase] = static_cast<int>(std::floor(-offset * down)) - reach;
    for (int tap = 0; tap < taps; ++tap) {
      const double index = static_cast<double>(first[phase] + tap) / down;
      const double t = (offset + index) * base;
      if (std::abs(t) >= kWidth) {
        continue;
      }
      const double window = std::cos(t * std::numbers::pi / kWidth / 2.0);
      const double x = t * std::numbers::pi;
      filters[static_cast<std::size_t>(phase) * taps + tap] =
          static_cast<float>((x == 0.0 ? 1.0 : std::sin(x) / x) *
                             (window * window * (base / down)));
    }
  }
  const std::size_t samples = channel_major_pcm.size() / channels;
  const auto output_samples = static_cast<std::size_t>(
      std::ceil(static_cast<float>(static_cast<double>(up) * samples / down)));
  std::vector<float> output(output_samples * channels);
  for (int channel = 0; channel < channels; ++channel) {
    const float* const input = channel_major_pcm.data() + channel * samples;
    float* const target = output.data() + channel * output_samples;
    for (std::size_t sample = 0; sample < output_samples; ++sample) {
      const auto phase = static_cast<int>(sample % up);
      const std::ptrdiff_t start =
          static_cast<std::ptrdiff_t>(sample / up) * down + first[phase];
      const float* const filter =
          filters.data() + static_cast<std::size_t>(phase) * taps;
      const std::ptrdiff_t begin = std::max<std::ptrdiff_t>(0, -start);
      const std::ptrdiff_t end = std::min<std::ptrdiff_t>(
          taps, static_cast<std::ptrdiff_t>(samples) - start);
      float sum = 0.0F;
      for (std::ptrdiff_t tap = begin; tap < end; ++tap) {
        sum += filter[tap] * input[start + tap];
      }
      target[sample] = sum;
    }
  }
  return output;
}

}  // namespace gufo::minimax_h3

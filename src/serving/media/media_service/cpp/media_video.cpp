#include "src/serving/media/media_service/cpp/media_video.hpp"

#include <gufo/media_service.h>

#include <chrono>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/os/process.hpp"
#include "src/platform/os/watched_process.hpp"
#include "src/serving/media/media_service/cpp/media_abi.hpp"

namespace gufo::server {
namespace {

std::vector<std::string> Arguments(const GufoServeBytes* arguments,
                                   std::size_t count) {
  std::vector<std::string> texts;
  texts.reserve(count);
  for (const auto& argument : std::span(arguments, count))
    texts.emplace_back(ServeText(argument));
  return texts;
}

/// The FFmpeg programs for one call into the library, and why it failed.
struct Programs {
  /// The file FFmpeg writes.
  const std::filesystem::path& output;
  const std::function<bool()>& is_cancelled;
  const platform::ProcessLimits& limits;
  ServeSink sink{};
  core::ffi::CallbackFailure failure{};

  /// Runs a program. Throws when it was ended, so that the job neither blames
  /// the input nor reads what the program left.
  platform::ProcessResult Run(const char* program, std::string_view name,
                              const std::vector<std::string>& arguments,
                              std::string* captured = nullptr) const {
    const platform::ProcessWatch watch{
        .output = output, .is_cancelled = is_cancelled, .limits = limits};
    auto result = platform::RunWatched(program, arguments, watch, captured);
    if (result.end == platform::ProcessEnd::kCancelled)
      throw std::runtime_error("the job was cancelled");
    if (result.end == platform::ProcessEnd::kStalled)
      throw std::runtime_error(
          std::string(name) + " made no progress for " +
          std::to_string(
              std::chrono::duration_cast<std::chrono::seconds>(limits.stall)
                  .count()) +
          " s");
    return result;
  }

  static int Ffmpeg(void* context, const GufoServeBytes* arguments,
                    std::size_t count, GufoServeWriteFn set_error,
                    void* error_ctx) noexcept {
    return core::ffi::Call<Programs>(context, -1, [&](Programs& self) {
      const auto result = self.Run(platform::FfmpegProgram(), "ffmpeg",
                                   Arguments(arguments, count));
      if (result.status < 0)
        WriteText(set_error, error_ctx, result.error);
      return result.status;
    });
  }

  static bool Ffprobe(void* context, const GufoServeBytes* arguments,
                      std::size_t count, GufoServeWriteFn write,
                      void* write_ctx, GufoServeWriteFn set_error,
                      void* error_ctx) noexcept {
    return core::ffi::Call<Programs>(context, false, [&](Programs& self) {
      const char* program = platform::FfprobeProgram();
      std::string output;
      auto result =
          self.Run(program, "ffprobe", Arguments(arguments, count), &output);
      if (result.status == 0) {
        WriteText(write, write_ctx, output);
        return true;
      }
      if (result.end == platform::ProcessEnd::kExited)
        result.error = std::string(program) + " exited with status " +
                       std::to_string(result.status);
      WriteText(set_error, error_ctx, result.error);
      return false;
    });
  }

  GufoMediaPrograms get() {
    return {.context = this, .ffmpeg = Ffmpeg, .ffprobe = Ffprobe};
  }

  bool Finish(bool ok, std::string* error) const {
    failure.Rethrow();
    sink.failure.Rethrow();
    if (!ok && error)
      *error = SinkText(sink);
    return ok;
  }
};

class FfmpegVideoIo final : public MediaVideoIo {
public:
  explicit FfmpegVideoIo(const platform::ProcessLimits& limits)
      : limits_(limits) {}

  bool Decode(const std::filesystem::path& input,
              const MediaVideoDecodeOptions& options,
              const std::filesystem::path& raw, MediaVideoInfo* info,
              std::string* error,
              const std::function<bool()>& is_cancelled) override {
    const std::string input_bytes = ServePathBytes(input);
    const std::string raw_bytes = ServePathBytes(raw);
    const GufoMediaDecodeOptions decode_options{
        .fps = options.fps,
        .max_width = options.max_width,
        .max_height = options.max_height,
        .limits = MediaLimits(options.limits),
    };
    GufoMediaVideoInfo decoded{};
    Programs programs{
        .output = raw, .is_cancelled = is_cancelled, .limits = limits_};
    const auto table = programs.get();
    if (!programs.Finish(gufo_media_ffmpeg_decode(
                             &table, ServeBytes(input_bytes), &decode_options,
                             ServeBytes(raw_bytes), &decoded, ServeSink::Write,
                             &programs.sink),
                         error))
      return false;
    *info = {.width = decoded.width,
             .height = decoded.height,
             .fps = decoded.fps,
             .frames = static_cast<std::size_t>(decoded.frames),
             .has_audio = decoded.has_audio};
    return true;
  }

  bool Encode(const std::filesystem::path& raw, int width, int height,
              double fps, const std::filesystem::path& audio_source,
              const std::filesystem::path& output, std::string* error,
              const std::function<bool()>& is_cancelled) override {
    const std::string raw_bytes = ServePathBytes(raw);
    const std::string audio_bytes = ServePathBytes(audio_source);
    const std::string output_bytes = ServePathBytes(output);
    Programs programs{
        .output = output, .is_cancelled = is_cancelled, .limits = limits_};
    const auto table = programs.get();
    return programs.Finish(
        gufo_media_ffmpeg_encode(&table, ServeBytes(raw_bytes), width, height,
                                 fps, ServeBytes(audio_bytes),
                                 ServeBytes(output_bytes), ServeSink::Write,
                                 &programs.sink),
        error);
  }

  bool ReplaceAudio(const std::filesystem::path& video,
                    const std::filesystem::path& audio_wav,
                    const std::filesystem::path& output, std::string* error,
                    const std::function<bool()>& is_cancelled) override {
    const std::string video_bytes = ServePathBytes(video);
    const std::string wav_bytes = ServePathBytes(audio_wav);
    const std::string output_bytes = ServePathBytes(output);
    Programs programs{
        .output = output, .is_cancelled = is_cancelled, .limits = limits_};
    const auto table = programs.get();
    return programs.Finish(
        gufo_media_ffmpeg_replace_audio(
            &table, ServeBytes(video_bytes), ServeBytes(wav_bytes),
            ServeBytes(output_bytes), ServeSink::Write, &programs.sink),
        error);
  }

private:
  platform::ProcessLimits limits_;
};

}  // namespace

std::shared_ptr<MediaVideoIo> MakeFfmpegVideoIo(
    const platform::ProcessLimits& limits) {
  return std::make_shared<FfmpegVideoIo>(limits);
}

}  // namespace gufo::server

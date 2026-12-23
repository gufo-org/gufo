#include "src/serving/media/media_service/cpp/media_video.hpp"

#include <gufo/media_service.h>

#include <span>
#include <vector>

#include "src/platform/os/process.hpp"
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
  ServeSink sink;
  core::ffi::CallbackFailure failure;

  static int Ffmpeg(void* context, const GufoServeBytes* arguments,
                    std::size_t count, GufoServeWriteFn set_error,
                    void* error_ctx) noexcept {
    return core::ffi::Call<Programs>(context, -1, [&](Programs&) {
      std::string error;
      const int status = platform::RunInherited(
          platform::FfmpegProgram(), Arguments(arguments, count), &error);
      if (status < 0)
        WriteText(set_error, error_ctx, error);
      return status;
    });
  }

  static bool Ffprobe(void* context, const GufoServeBytes* arguments,
                      std::size_t count, GufoServeWriteFn write,
                      void* write_ctx, GufoServeWriteFn set_error,
                      void* error_ctx) noexcept {
    return core::ffi::Call<Programs>(context, false, [&](Programs&) {
      std::string output;
      std::string error;
      const bool ran =
          platform::RunCapture(platform::FfprobeProgram(),
                               Arguments(arguments, count), &output, &error);
      WriteText(ran ? write : set_error, ran ? write_ctx : error_ctx,
                ran ? output : error);
      return ran;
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
  bool Decode(const std::filesystem::path& input,
              const MediaVideoDecodeOptions& options,
              const std::filesystem::path& raw, MediaVideoInfo* info,
              std::string* error) override {
    const std::string input_bytes = ServePathBytes(input);
    const std::string raw_bytes = ServePathBytes(raw);
    const GufoMediaDecodeOptions decode_options{
        .fps = options.fps,
        .max_width = options.max_width,
        .max_height = options.max_height,
        .limits = MediaLimits(options.limits),
    };
    GufoMediaVideoInfo decoded{};
    Programs programs;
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
              const std::filesystem::path& output,
              std::string* error) override {
    const std::string raw_bytes = ServePathBytes(raw);
    const std::string audio_bytes = ServePathBytes(audio_source);
    const std::string output_bytes = ServePathBytes(output);
    Programs programs;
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
                    const std::filesystem::path& output,
                    std::string* error) override {
    const std::string video_bytes = ServePathBytes(video);
    const std::string wav_bytes = ServePathBytes(audio_wav);
    const std::string output_bytes = ServePathBytes(output);
    Programs programs;
    const auto table = programs.get();
    return programs.Finish(
        gufo_media_ffmpeg_replace_audio(
            &table, ServeBytes(video_bytes), ServeBytes(wav_bytes),
            ServeBytes(output_bytes), ServeSink::Write, &programs.sink),
        error);
  }
};

}  // namespace

std::shared_ptr<MediaVideoIo> MakeFfmpegVideoIo() {
  return std::make_shared<FfmpegVideoIo>();
}

}  // namespace gufo::server

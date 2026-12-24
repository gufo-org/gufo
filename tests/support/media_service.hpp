#ifndef GUFO_TESTS_SUPPORT_MEDIA_SERVICE_HPP_
#define GUFO_TESTS_SUPPORT_MEDIA_SERVICE_HPP_

// The media service with a runner made up by a test, and a video codec in
// place of FFmpeg: what the serve command and its C++ side own together in a
// server.
#include <gufo/media_service.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/platform/os/watched_process.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/media/media_service/cpp/media_host.hpp"
#include "src/serving/media/media_service/cpp/media_model.hpp"

namespace gufo::server {

/// Upper bounds on what a media job decodes or writes.
struct MediaVideoLimits {
  std::size_t max_frames{3600};
  std::uint64_t max_frame_pixels{std::uint64_t{3840} * 2160};
  std::uint64_t max_total_pixels{std::uint64_t{2} * 1024 * 1024 * 1024};
};

struct MediaVideoInfo {
  int width{0};
  int height{0};
  double fps{0.0};
  std::size_t frames{0};
  bool has_audio{false};
};

/// Stands in for FFmpeg and FFprobe. A call that fails sets `error`.
class MediaVideoIo {
public:
  virtual ~MediaVideoIo() = default;
  /// Writes the frames of `input` to `raw` as packed RGBA8. Each video is
  /// decoded twice: once for FFprobe.
  [[nodiscard]] virtual bool Decode(const std::filesystem::path& input,
                                    const std::filesystem::path& raw,
                                    MediaVideoInfo* info,
                                    std::string* error) = 0;
  /// `audio_source` is empty without one.
  [[nodiscard]] virtual bool Encode(const std::filesystem::path& raw, int width,
                                    int height, double fps,
                                    const std::filesystem::path& audio_source,
                                    const std::filesystem::path& output,
                                    std::string* error) = 0;
  [[nodiscard]] virtual bool ReplaceAudio(
      const std::filesystem::path& video,
      const std::filesystem::path& audio_wav,
      const std::filesystem::path& output, std::string* error) = 0;
};

struct MediaServiceOptions {
  std::filesystem::path storage_root{"media-jobs"};
  std::chrono::seconds ttl{std::chrono::hours(1)};
  std::size_t queue_capacity{4};
  /// Public model ID; empty uses the runner's, then `default_model_id`.
  std::string model_id{};
  std::string default_model_id{};
  std::vector<std::string> model_aliases{};
  /// Null uses FFmpeg, within `process_limits`.
  std::shared_ptr<MediaVideoIo> video_io{};
  MediaVideoLimits video_limits{};
  platform::ProcessLimits process_limits{};
};

/// Runs what a job asks of FFmpeg and FFprobe with a MediaVideoIo.
class MediaPrograms {
public:
  /// For the jobs below `root`: the calls name no service, only their files.
  static void Register(const std::string& root,
                       std::shared_ptr<MediaVideoIo> io,
                       const platform::ProcessLimits& limits) {
    const std::lock_guard lock(Mutex());
    All()[root] = {.io = std::move(io), .limits = limits};
  }

  static int Run(const GufoMediaProgram* program, std::int32_t* status,
                 GufoServeWriteFn write, void* write_ctx,
                 GufoServeWriteFn set_error, void* error_ctx) noexcept {
    std::string error;
    int result = GUFO_MEDIA_RAISED;
    try {
      const auto [io, limits] = Of(*program);
      if (!io)
        return RunMediaProgram(program, status, write, write_ctx, set_error,
                               error_ctx, limits);
      std::vector<std::string> arguments;
      for (const auto& argument : std::span(program->arguments, program->count))
        arguments.emplace_back(ServeText(argument));
      std::string text;
      if (program->probe ? Probe(*io, arguments, &text, &error)
                         : Convert(*io, arguments, &error)) {
        *status = 0;
        write(write_ctx, ServeBytes(text).data, text.size());
        return GUFO_MEDIA_OK;
      }
      result = GUFO_MEDIA_FAILED;
    } catch (const std::exception& exception) {
      error = exception.what();
    }
    set_error(error_ctx, ServeBytes(error).data, error.size());
    return result;
  }

private:
  struct Entry {
    std::shared_ptr<MediaVideoIo> io;
    platform::ProcessLimits limits;
  };
  static std::mutex& Mutex() {
    static std::mutex mutex;
    return mutex;
  }
  static std::map<std::string, Entry>& All() {
    static std::map<std::string, Entry> all;
    return all;
  }
  static Entry Of(const GufoMediaProgram& program) {
    const auto file = ServeText(program.arguments[program.count - 1]);
    const std::lock_guard lock(Mutex());
    for (const auto& [root, entry] : All())
      if (file.starts_with(root))
        return entry;
    return {};
  }

  static std::filesystem::path Path(const std::string& text) {
    return ServePathOf(ServeBytes(text));
  }
  static double Number(std::string_view text) {
    double value = 0;
    std::from_chars(text.data(), text.data() + text.size(), value);
    return value;
  }

  static bool Probe(MediaVideoIo& io, const std::vector<std::string>& arguments,
                    std::string* text, std::string* error) {
    const auto input = Path(arguments.back());
    auto raw = input;
    raw += ".probe";
    MediaVideoInfo info;
    const bool ok = io.Decode(input, raw, &info, error);
    std::error_code ignored;
    std::filesystem::remove(raw, ignored);
    if (!ok)
      return false;
    std::array<char, 32> fps{};
    std::to_chars(fps.data(), fps.data() + fps.size() - 1, info.fps);
    *text = R"({"streams":[{"codec_type":"video","width":)" +
            std::to_string(info.width) + R"(,"height":)" +
            std::to_string(info.height) + R"(,"avg_frame_rate":")" +
            fps.data() + "\"}" +
            (info.has_audio ? R"(,{"codec_type":"audio"})" : "") + "]}";
    return true;
  }

  static bool Convert(MediaVideoIo& io,
                      const std::vector<std::string>& arguments,
                      std::string* error) {
    std::vector<std::filesystem::path> inputs;
    std::string size;
    std::string rate;
    bool copies_video = false;
    for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
      if (arguments[i] == "-i")
        inputs.push_back(Path(arguments[i + 1]));
      else if (arguments[i] == "-s")
        size = arguments[i + 1];
      else if (arguments[i] == "-framerate")
        rate = arguments[i + 1];
      else if (arguments[i] == "-c:v")
        copies_video = arguments[i + 1] == "copy";
    }
    const auto output = Path(arguments.back());
    if (copies_video)
      return io.ReplaceAudio(inputs.at(0), inputs.at(1), output, error);
    if (size.empty()) {
      MediaVideoInfo info;
      return io.Decode(inputs.at(0), output, &info, error);
    }
    return io.Encode(inputs.at(0), std::stoi(size),
                     std::stoi(size.substr(size.find('x') + 1)), Number(rate),
                     inputs.size() > 1 ? inputs[1] : std::filesystem::path(),
                     output, error);
  }
};

/// The Rust service around `runner`, which goes after it.
class MediaService {
public:
  /// Throws std::invalid_argument when the service does not start.
  template<typename Runner>
  MediaService(std::unique_ptr<Runner> runner,
               const MediaServiceOptions& options)
      : model_(std::move(runner)) {
    const std::string root = ServePathBytes(options.storage_root);
    MediaPrograms::Register(root, options.video_io, options.process_limits);
    auto host = MediaJobsHost();
    host.context = &model_;
    host.open_model = [](void* context, GufoMediaModelFn opened, void* out,
                         GufoServeWriteFn, void*) noexcept -> int {
      static_cast<MediaModel*>(context)->Pass(opened, out);
      return GUFO_MEDIA_OPENED;
    };
    host.select_provider = [](void*, GufoServeWriteFn, void*) noexcept -> int {
      return GUFO_MEDIA_OPENED;
    };
    host.run_program = MediaPrograms::Run;
    const auto names = ServedNameBytes(options.model_id, options.model_aliases);
    const GufoMediaServiceOptions service{
        .root = ServeBytes(root),
        .queue_capacity = options.queue_capacity,
        .ttl_seconds = options.ttl.count(),
        .names = names.data(),
        .names_len = names.size(),
        .default_name = ServeBytes(options.default_model_id),
        .max_frames = options.video_limits.max_frames,
        .max_frame_pixels = options.video_limits.max_frame_pixels,
        .max_total_pixels = options.video_limits.max_total_pixels};
    ServeSink error;
    service_.reset(
        gufo_media_service_new(&host, &service, ServeSink::Write, &error));
    if (!service_)
      throw std::invalid_argument(error.items.empty() ? "no reason"
                                                      : error.items.front());
  }

  /// What the routes use; valid while this object lives.
  [[nodiscard]] const GufoMediaService* get() const { return service_.get(); }

private:
  struct Free {
    void operator()(GufoMediaService* service) const noexcept {
      gufo_media_service_free(service);
    }
  };
  MediaModel model_;
  std::unique_ptr<GufoMediaService, Free> service_;
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_MEDIA_SERVICE_HPP_

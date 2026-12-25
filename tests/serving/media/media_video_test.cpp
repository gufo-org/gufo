// Media jobs on the real `ffmpeg` and `ffprobe`: probe, decode with resampling
// and scaling, the frame limit, encode with copied audio and audio
// replacement. Skips (77) when the executables are not on PATH.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/platform/os/process.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/media_service.hpp"

namespace {

namespace experimental = gufo::ext::experimental;
using gufo::server::MediaService;
using gufo::server::MediaServiceOptions;

int g_checks = 0;

void Check(bool condition, const std::string& message) {
  ++g_checks;
  if (!condition) {
    std::cerr << "FAIL media_video_test: " << message << '\n';
    std::exit(1);
  }
}

bool Run(const char* program, const std::vector<std::string>& args) {
  std::string output;
  return gufo::platform::RunCapture(program, args, &output);
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

/// Keeps the video a job decoded, and answers with a tone of 1 s.
struct ToneRunner final : experimental::AudioGenerationRunner {
  experimental::AudioVideoFormat format;
  std::shared_ptr<std::optional<experimental::MediaVideo>> seen;

  experimental::AudioGenerationCapabilities Capabilities() const override {
    experimental::AudioGenerationCapabilities can;
    can.prompt = experimental::MediaSupport::kOptional;
    can.video = experimental::MediaSupport::kOptional;
    can.video_format = format;
    return can;
  }
  std::uint32_t SampleRate() const override { return 16000; }
  std::uint32_t Channels() const override { return 1; }
  bool Generate(const experimental::AudioGenerationRequest& request,
                const gufo::ext::CancellationCheck&,
                const experimental::MediaProgress&,
                experimental::AudioGenerationResult* result,
                std::string*) override {
    *seen = request.video;
    result->audio = {.sample_rate = 16000,
                     .channels = 1,
                     .samples = std::vector<float>(16000, 0.1F)};
    return true;
  }
};

/// Doubles the size of a frame.
struct DoubleRunner final : experimental::FramePostprocessRunner {
  experimental::FramePostprocessCapabilities Capabilities() const override {
    return {.upscale_factors = {2},
            .interpolate = true,
            .max_interpolation_times = 1,
            .max_input_width = 0,
            .max_input_height = 0,
            .request_options = {}};
  }
  bool Upscale(const gufo::ext::ImageBuffer& input, int factor,
               const gufo::ext::ParsedOptions&,
               const gufo::ext::CancellationCheck&,
               gufo::ext::ImageBuffer* output, std::string*) override {
    output->width = input.width * factor;
    output->height = input.height * factor;
    output->rgba.assign(input.rgba.size() * 4, input.rgba[0]);
    return true;
  }
  bool Interpolate(const gufo::ext::ImageBuffer& first,
                   const gufo::ext::ImageBuffer&, std::span<const float> times,
                   const gufo::ext::ParsedOptions&,
                   const gufo::ext::CancellationCheck&,
                   std::vector<gufo::ext::ImageBuffer>* output,
                   std::string*) override {
    output->assign(times.size(), first);
    return true;
  }
};

/// The reply to a job on `video`, once it ended.
gufo::server::HttpResponse Job(const MediaService& service,
                               const std::string& path,
                               const std::filesystem::path& video,
                               const std::string& fields = {}) {
  gufo::server::HttpRequest request;
  request.method = "POST";
  request.path = path;
  request.body = "{" + fields + R"("video":"data:video/mp4;base64,)" +
                 gufo::core::EncodeBase64(ReadFile(video)) + R"("})";
  request.headers = {{"Content-Type", "application/json"}, {"Prefer", "wait"}};
  return gufo::test::HandleMediaRoute(request, service);
}

struct Clip {
  int width{0};
  int height{0};
  double fps{0};
  std::size_t frames{0};
};

}  // namespace

int main() {
  const char* ffmpeg = gufo::platform::FfmpegProgram();
  if (!Run(ffmpeg, {"-version"}) ||
      !Run(gufo::platform::FfprobeProgram(), {"-version"})) {
    std::cout << "media_video_test: ffmpeg or ffprobe not found; skipped\n";
    return 77;
  }
  const auto root =
      std::filesystem::temp_directory_path() /
      ("gufo-media-video-test-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(root);
  const auto source = root / "source.mp4";
  // 2 s of 64x32 at 10 fps with a stereo tone.
  Check(Run(ffmpeg, {"-v",
                     "error",
                     "-y",
                     "-f",
                     "lavfi",
                     "-i",
                     "testsrc=size=64x32:rate=10:duration=2",
                     "-f",
                     "lavfi",
                     "-i",
                     "sine=frequency=440:sample_rate=48000:duration=2",
                     "-ac",
                     "2",
                     "-c:v",
                     "libx264",
                     "-pix_fmt",
                     "yuv420p",
                     "-c:a",
                     "aac",
                     "-shortest",
                     source.string()}),
        "make the source clip");
  int services = 0;
  std::string error;
  // What a runner gets of `video`; nothing after an error.
  const auto decode = [&](const std::filesystem::path& video,
                          const experimental::AudioVideoFormat& format = {},
                          std::size_t max_frames =
                              3600) -> std::optional<Clip> {
    auto runner = std::make_unique<ToneRunner>();
    runner->format = format;
    const auto seen =
        std::make_shared<std::optional<experimental::MediaVideo>>();
    runner->seen = seen;
    MediaServiceOptions options{.storage_root =
                                    root / std::to_string(++services)};
    options.video_limits.max_frames = max_frames;
    const MediaService service(std::move(runner), options);
    const auto response = Job(service, "/v1/audio/music", video);
    error = response.status == 200 ? "" : response.body;
    if (response.status != 200 || !*seen || (*seen)->frames.empty())
      return std::nullopt;
    const auto& frames = (*seen)->frames;
    return Clip{.width = frames[0].width,
                .height = frames[0].height,
                .fps = (*seen)->fps,
                .frames = frames.size()};
  };
  const auto has_audio = [](const std::filesystem::path& video) {
    std::string output;
    const std::vector<std::string> arguments{
        "-v",  "error", "-show_entries", "stream=codec_type",
        "-of", "csv",   video.string()};
    return gufo::platform::RunCapture(gufo::platform::FfprobeProgram(),
                                      arguments, &output) &&
           output.find("audio") != std::string::npos;
  };

  const auto plain = decode(source);
  Check(plain.has_value(), "decode: " + error);
  Check(plain->width == 64 && plain->height == 32, "source size");
  Check(std::abs(plain->fps - 10.0) < 1e-6, "source rate");
  Check(plain->frames == 20, "20 frames, got " + std::to_string(plain->frames));

  const auto small =
      decode(source, {.fps = 5.0, .max_width = 32, .max_height = 32});
  Check(small.has_value(), "decode resampled: " + error);
  Check(small->width == 32 && small->height == 16, "scaled to fit, even");
  Check(std::abs(small->fps - 5.0) < 1e-6 && small->frames == 10,
        "resampled to 5 fps: " + std::to_string(small->frames));

  Check(!decode(source, {}, 5) &&
            error.find("more than 5 frames") != std::string::npos,
        "frame limit refuses a longer clip: " + error);
  const auto text = root / "text.mp4";
  std::ofstream(text) << "no video";
  Check(!decode(text) &&
            error.find("the video cannot be read") != std::string::npos,
        "not a video: " + error);

  // Variable rate: 5 frames in the first second, 50 in the next, nominally
  // 50 fps. Decoding resamples to the average rate, keeping the clip's 2 s,
  // instead of duplicating frames up to the nominal rate.
  const auto variable = root / "variable.mp4";
  Check(Run(ffmpeg,
            {"-v", "error", "-y", "-f", "lavfi", "-i",
             "testsrc=size=64x32:rate=50:duration=2", "-vf",
             "select=lt(mod(n\\,10)\\,1)+gte(n\\,50)", "-fps_mode", "vfr",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", variable.string()}),
        "make the variable-rate clip");
  const auto vfr = decode(variable);
  Check(vfr.has_value(), "decode variable rate: " + error);
  Check(std::abs(static_cast<double>(vfr->frames) / vfr->fps - 2.0) < 0.25,
        "variable rate keeps its length: " + std::to_string(vfr->frames) +
            " frames at " + std::to_string(vfr->fps) + " fps");
  // A 1 s clip with a 30 s audio track is a 1 s clip.
  const auto long_audio = root / "long-audio.mp4";
  Check(Run(ffmpeg, {"-v", "error", "-y", "-f", "lavfi", "-i",
                     "testsrc=size=64x32:rate=10:duration=1", "-f", "lavfi",
                     "-i", "sine=duration=30", "-c:v", "libx264", "-pix_fmt",
                     "yuv420p", "-c:a", "aac", long_audio.string()}),
        "make the long-audio clip");
  const auto clip = decode(long_audio, {}, 20);
  Check(clip && clip->frames == 10,
        "audio length does not count as video length: " + error);
  // Matroska has no stream duration; its file duration is the longest track.
  const auto long_audio_mkv = root / "long-audio.mkv";
  Check(Run(ffmpeg, {"-v", "error", "-y", "-i", long_audio.string(), "-c",
                     "copy", long_audio_mkv.string()}),
        "remux the long-audio clip");
  const auto mkv_clip = decode(long_audio_mkv, {}, 20);
  Check(mkv_clip && mkv_clip->frames == 10,
        "audio length does not count as video length in MKV: " + error);

  const auto save = [&](const char* name,
                        const gufo::server::HttpResponse& response) {
    Check(response.status == 200, std::string(name) + ": " + response.body);
    auto path = root / name;
    std::ofstream(path, std::ios::binary) << response.body;
    return path;
  };
  {
    const MediaService service(
        std::make_unique<DoubleRunner>(),
        MediaServiceOptions{.storage_root = root / "frames"});
    const auto larger =
        save("upscaled.mp4", Job(service, "/v1/videos/upscale", source));
    const auto upscaled = decode(larger);
    Check(upscaled && upscaled->width == 128 && upscaled->height == 64 &&
              upscaled->frames == 20 && std::abs(upscaled->fps - 10.0) < 1e-6,
          "encoded size, rate and frames: " + error);
    Check(has_audio(larger), "copied audio");
    const auto faster =
        decode(save("faster.mp4", Job(service, "/v1/videos/interpolate", source,
                                      R"("fps":20,)")));
    Check(faster && faster->frames == 39 && std::abs(faster->fps - 20.0) < 1e-6,
          "a changed rate: " + error);
  }
  {
    auto runner = std::make_unique<ToneRunner>();
    runner->seen = std::make_shared<std::optional<experimental::MediaVideo>>();
    const MediaService service(
        std::move(runner), MediaServiceOptions{.storage_root = root / "audio"});
    const auto dubbed = save(
        "dubbed.mp4",
        Job(service, "/v1/audio/music", source, R"("response_format":"mp4",)"));
    const auto shorter = decode(dubbed);
    Check(shorter && shorter->frames == 10 && has_audio(dubbed),
          "audio replaced, trimmed to the 1 s tone: " + error);
  }

  std::error_code cleanup;
  std::filesystem::remove_all(root, cleanup);
  std::cout << "media_video_test: " << g_checks << " checks passed\n";
  return 0;
}

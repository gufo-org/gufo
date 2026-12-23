// The FFmpeg video seam of the media routes against the real `ffmpeg` and
// `ffprobe`: probe, decode with resampling and scaling, the frame limit,
// encode with copied audio and audio replacement. Skips (77) when the
// executables are not on PATH.
#include "src/serving/media/media_service/cpp/media_video.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#include "src/platform/os/process.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"

namespace {

using gufo::server::MediaVideoDecodeOptions;
using gufo::server::MediaVideoInfo;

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
  const auto io = gufo::server::MakeFfmpegVideoIo();
  std::string error;

  MediaVideoInfo info;
  const auto raw = root / "frames.rgba";
  Check(io->Decode(source, {}, raw, &info, &error, {}), "decode: " + error);
  Check(info.width == 64 && info.height == 32, "source size");
  Check(std::abs(info.fps - 10.0) < 1e-6, "source rate");
  Check(info.frames == 20, "20 frames, got " + std::to_string(info.frames));
  Check(info.has_audio, "audio detected");
  Check(std::filesystem::file_size(raw) == 20u * 64 * 32 * 4, "raw size");

  MediaVideoInfo small;
  const auto resampled = root / "small.rgba";
  Check(io->Decode(
            source,
            MediaVideoDecodeOptions{
                .fps = 5.0, .max_width = 32, .max_height = 32, .limits = {}},
            resampled, &small, &error, {}),
        "decode resampled: " + error);
  Check(small.width == 32 && small.height == 16, "scaled to fit, even");
  Check(std::abs(small.fps - 5.0) < 1e-6 && small.frames == 10,
        "resampled to 5 fps: " + std::to_string(small.frames));

  MediaVideoDecodeOptions limited;
  limited.limits.max_frames = 5;
  MediaVideoInfo ignored;
  Check(
      !io->Decode(source, limited, root / "limited.rgba", &ignored, &error, {}),
      "frame limit refuses a longer clip");
  Check(!io->Decode(root / "frames.rgba", {}, root / "bad.rgba", &ignored,
                    &error, {}),
        "not a video");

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
  MediaVideoInfo vfr;
  Check(io->Decode(variable, {}, root / "variable.rgba", &vfr, &error, {}),
        "decode variable rate: " + error);
  Check(std::abs(static_cast<double>(vfr.frames) / vfr.fps - 2.0) < 0.25,
        "variable rate keeps its length: " + std::to_string(vfr.frames) +
            " frames at " + std::to_string(vfr.fps) + " fps");
  // A 1 s clip with a 30 s audio track is a 1 s clip.
  const auto long_audio = root / "long-audio.mp4";
  Check(Run(ffmpeg, {"-v", "error", "-y", "-f", "lavfi", "-i",
                     "testsrc=size=64x32:rate=10:duration=1", "-f", "lavfi",
                     "-i", "sine=duration=30", "-c:v", "libx264", "-pix_fmt",
                     "yuv420p", "-c:a", "aac", long_audio.string()}),
        "make the long-audio clip");
  MediaVideoDecodeOptions short_limit;
  short_limit.limits.max_frames = 20;
  MediaVideoInfo clip;
  Check(io->Decode(long_audio, short_limit, root / "long-audio.rgba", &clip,
                   &error, {}) &&
            clip.frames == 10,
        "audio length does not count as video length: " + error);
  // Matroska has no stream duration; its file duration is the longest track.
  const auto long_audio_mkv = root / "long-audio.mkv";
  Check(Run(ffmpeg, {"-v", "error", "-y", "-i", long_audio.string(), "-c",
                     "copy", long_audio_mkv.string()}),
        "remux the long-audio clip");
  MediaVideoInfo mkv_clip;
  Check(io->Decode(long_audio_mkv, short_limit, root / "long-audio-mkv.rgba",
                   &mkv_clip, &error, {}) &&
            mkv_clip.frames == 10,
        "audio length does not count as video length in MKV: " + error);

  const auto encoded = root / "encoded.mp4";
  Check(io->Encode(raw, 64, 32, 20.0, source, encoded, &error, {}),
        "encode: " + error);
  MediaVideoInfo round;
  Check(io->Decode(encoded, {}, root / "round.rgba", &round, &error, {}),
        "decode encoded: " + error);
  Check(round.width == 64 && round.height == 32 && round.frames == 20 &&
            std::abs(round.fps - 20.0) < 1e-6 && round.has_audio,
        "encoded size, rate, frames and copied audio");

  gufo::ext::experimental::MediaAudio tone{
      .sample_rate = 16000, .channels = 1, .samples = {}};
  tone.samples.assign(16000, 0.1F);
  const auto wav = root / "tone.wav";
  {
    const std::string bytes = gufo::server::EncodeMediaWav(tone);
    std::FILE* file = std::fopen(wav.string().c_str(), "wb");
    Check(file != nullptr, "open wav");
    std::fwrite(bytes.data(), 1, bytes.size(), file);
    std::fclose(file);
  }
  const auto dubbed = root / "dubbed.mp4";
  Check(io->ReplaceAudio(source, wav, dubbed, &error, {}),
        "replace audio: " + error);
  MediaVideoInfo dubbed_info;
  Check(io->Decode(dubbed, {}, root / "dubbed.rgba", &dubbed_info, &error, {}),
        "decode dubbed: " + error);
  Check(dubbed_info.has_audio && dubbed_info.frames == 10,
        "audio replaced, trimmed to the 1 s tone: " +
            std::to_string(dubbed_info.frames));

  std::error_code cleanup;
  std::filesystem::remove_all(root, cleanup);
  std::cout << "media_video_test: " << g_checks << " checks passed\n";
  return 0;
}

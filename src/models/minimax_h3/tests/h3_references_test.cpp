// The host rules of Ref2VA references: what files are taken, how videos are
// sampled and scaled, and the rows they become. Expected numbers come from
// Diffusers' MiniMax H3 pipeline, transformers' Qwen3VLVideoProcessor and
// torchvision.

#include "src/models/minimax_h3/h3_references.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/models/minimax_h3/audio_vae_encoder.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/reference_conditioning.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/process.hpp"

namespace {

namespace h3 = gufo::minimax_h3;
int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

static_assert(h3::VisualLatentFrames(1) == 1);
static_assert(h3::VisualLatentFrames(5) == 0);
static_assert(h3::VisualLatentFrames(22) == 7);
static_assert(h3::VisualLatentFrames(23) == 0);
static_assert(h3::VisualLatentFrames(362) == 107);
static_assert(h3::ReferenceVideoFrames(22) == 22);
static_assert(h3::ReferenceVideoFrames(38) == 22);
static_assert(h3::ReferenceVideoFrames(48) == 39);
static_assert(h3::ReferenceVideoFrames(362) == 362);
static_assert(h3::AudioLatentFrames(800) == 1);
static_assert(h3::AudioLatentFrames(801) == 2);

void CheckSampling() {
  const auto two = h3::SampleReferenceVideo(22);
  CHECK(two.first == std::vector<int>{0});
  CHECK(two.second == std::vector<int>{12});
  CHECK(two.seconds == std::vector<double>{0.25});
  // An odd count repeats its last frame.
  const auto nine = h3::SampleReferenceVideo(107);
  CHECK((nine.first == std::vector<int>{0, 24, 48, 72, 96}));
  CHECK((nine.second == std::vector<int>{12, 36, 60, 84, 96}));
  CHECK((nine.seconds == std::vector<double>{0.25, 1.25, 2.25, 3.25, 4.0}));
  const auto longest = h3::SampleReferenceVideo(362);
  CHECK(longest.first.size() == 16);
  CHECK(longest.first.back() == 360 && longest.second.back() == 360);
  CHECK(longest.seconds.back() == 15.0);
}

void CheckVisionSizes() {
  struct Case {
    int width, height, sampled, vision_width, vision_height;
  };
  for (const Case& c : {
           Case{1344, 768, 22, 1344, 768},
           {1344, 768, 26, 1280, 736},
           {768, 1344, 26, 736, 1280},
           {1568, 672, 26, 1472, 640},
           {1024, 1024, 26, 960, 960},
           {2048, 512, 26, 1952, 480},
           {1344, 768, 31, 1184, 672},
           {1568, 672, 31, 1376, 576},
           {1024, 1024, 31, 896, 896},
           {2048, 512, 31, 1792, 448},
       }) {
    const auto size =
        h3::ReferenceVideoVisionSize(c.width, c.height, c.sampled);
    CHECK(size.width == c.vision_width && size.height == c.vision_height);
  }
}

std::vector<std::uint8_t> Pattern(int width, int height) {
  std::vector<std::uint8_t> rgb;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        rgb.push_back(static_cast<std::uint8_t>(
            (x * 7 + y * 13 + c * 29 + x * y % 31 * 5) % 256));
      }
    }
  }
  return rgb;
}

void CheckResize() {
  struct Case {
    int width, height, to_width, to_height;
    const char* sha256;
  };
  for (const Case& c :
       {Case{96, 64, 84, 56,
             "f63da368fe03a521fb7f7471632f65da70519d30f2ff3cb0a6a8540c91a60e8"
             "9"},
        {97, 65, 40, 31,
         "5d1bab40d44b3da21f06c213ded0c436ba3a76b264ca22b77db1576c7fc03cd1"},
        {50, 40, 75, 61,
         "687d759e6338675ba2b00c240b9ca229e14f503fb050ee1de17d0c32668d2867"}}) {
    CHECK(gufo::crypto::Sha256Hex(h3::image_processor::ResizeBicubic(
              Pattern(c.width, c.height), c.width, c.height, c.to_width,
              c.to_height)) == c.sha256);
  }
}

void CheckRows() {
  std::vector<h3::ReferenceLatent> latents(3);
  latents[0].shape = {.video_latent_frames = 1,
                      .latent_height = 2,
                      .latent_width = 2,
                      .still = true};
  latents[0].visual.assign(96, 1.0F);
  latents[1].shape = {.audio_latent_frames = 1};
  latents[1].sound.assign(64, 2.0F);
  latents[2].shape = {.video_latent_frames = 2,
                      .latent_height = 2,
                      .latent_width = 2,
                      .audio_latent_frames = 1};
  latents[2].visual.assign(192, 3.0F);
  latents[2].sound.assign(64, 4.0F);
  const auto elements = h3::ReferenceNoiseElements(latents);
  CHECK((elements == std::vector<std::size_t>{96, 192}));
  std::vector<std::vector<float>> noise{std::vector<float>(96, 0.0F),
                                        std::vector<float>(192, 1.0F)};
  std::vector<float> visual;
  std::vector<float> sound;
  std::string error;
  CHECK(h3::BuildReferenceRows(latents, noise, &visual, &sound, &error));
  CHECK(visual.size() == 288 && sound.size() == 128);
  CHECK(visual.front() == 0.999F);
  CHECK(std::abs(visual.back() - 2.998F) < 1.0e-6F);
  // Sounds are never noised.
  CHECK(sound.front() == 2.0F && sound.back() == 4.0F);
  noise.pop_back();
  CHECK(!h3::BuildReferenceRows(latents, noise, &visual, &sound, &error));
  CHECK(!error.empty());
}

void Write(const std::filesystem::path& path,
           std::span<const std::uint8_t> bytes) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
}

// A stereo tone of 16-bit samples.
void WriteWav(const std::filesystem::path& path, int rate, double seconds) {
  std::vector<std::uint8_t> bytes;
  const auto put = [&](std::uint32_t value, int size) {
    for (int i = 0; i < size; ++i) {
      bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  const auto name = [&](const char* text) {
    bytes.insert(bytes.end(), text, text + 4);
  };
  const auto samples = static_cast<std::uint32_t>(rate * seconds);
  name("RIFF");
  put(36 + samples * 4, 4);
  name("WAVE");
  name("fmt ");
  put(16, 4);
  put(1, 2);
  put(2, 2);
  put(static_cast<std::uint32_t>(rate), 4);
  put(static_cast<std::uint32_t>(rate) * 4, 4);
  put(4, 2);
  put(16, 2);
  name("data");
  put(samples * 4, 4);
  for (std::uint32_t i = 0; i < samples; ++i) {
    const auto value = static_cast<std::int16_t>(
        8000.0 * std::sin(6.283185307179586 * 440.0 * i / rate));
    put(static_cast<std::uint16_t>(value), 2);
    put(static_cast<std::uint16_t>(-value), 2);
  }
  Write(path, bytes);
}

bool Refused(const std::vector<std::filesystem::path>& paths,
             std::string_view reason) {
  std::vector<h3::Reference> references;
  std::string error;
  if (h3::InspectReferences(paths, &references, &error)) {
    std::cerr << "accepted, not refused with: " << reason << '\n';
    return false;
  }
  if (error.find(reason) == std::string::npos) {
    std::cerr << "refused with: " << error << '\n';
    return false;
  }
  return true;
}

void CheckSequence() {
  const std::vector<h3::Reference> references = {
      {.kind = h3::ReferenceKind::kImage, .width = 3584, .height = 2048},
      {.kind = h3::ReferenceKind::kVideo,
       .width = 1568,
       .height = 672,
       .seconds = 2.5,
       .video_stream = 0,
       .audio_stream = 1},
      {.kind = h3::ReferenceKind::kSound, .seconds = 3.0, .audio_stream = 0}};
  // The request of h3_reference_golden.py: 8,197 rows of pictures in the
  // prompt, 14,371 of latents and 2 x 2 x 37 of sound.
  CHECK(h3::ReferenceRows(references, 22) == 8197U + 14371U + 148U);
  CHECK(h3::ReferenceRows(std::span(references).first(1), 362) == 14336U);
  auto parameters = h3::ResolveGenerationPreset("exact-1344x768");
  CHECK(parameters.has_value());
  parameters->frames = 362;
  const std::vector nine(9, references[0]);
  std::string error;
  CHECK(h3::CheckReferencedSequence(*parameters, nine, 1000, &error));
  std::vector<h3::Reference> all = nine;
  all.push_back(references[1]);
  all.back().seconds = 15.0;
  CHECK(!h3::CheckReferencedSequence(*parameters, all, 0, &error));
  CHECK(error.find("262144") != std::string::npos);
}

void CheckDuration() {
  const auto length = [](const std::vector<h3::Reference>& references) {
    std::string error;
    const auto seconds = h3::ReferenceDuration(references, &error);
    return seconds.has_value() ? *seconds : error;
  };
  const h3::Reference image{.kind = h3::ReferenceKind::kImage};
  const auto sound = [](double seconds) {
    return h3::Reference{.kind = h3::ReferenceKind::kSound,
                         .seconds = seconds,
                         .sound_seconds = seconds,
                         .audio_stream = 0};
  };
  const h3::Reference silent{
      .kind = h3::ReferenceKind::kVideo, .seconds = 6.0, .video_stream = 0};
  // The soundtrack counts, not the pictures beside it.
  h3::Reference clip = silent;
  clip.sound_seconds = 5.5;
  clip.audio_stream = 1;
  CHECK(length({image, sound(7.291667)}) == "7.291667");
  CHECK(length({image, sound(4.0)}) == "4");
  CHECK(length({clip}) == "5.5");
  CHECK(length({silent, sound(10.0)}) == "10");
  // As long as the longest video this model makes.
  CHECK(length({image, sound(362.0 / 24.0)}) == "15");
  CHECK(length({image}).empty());
  CHECK(length({silent}).empty());
  CHECK(length({clip, sound(5.0)}).empty());
  CHECK(length({image, sound(3.2)})
            .starts_with("the reference sound lasts 3.2 "));
  // Every length found is one a request may name.
  for (const double seconds : {4.0, 4.4583, 7.291667, 14.99, 15.08}) {
    CHECK(
        h3::ResolveDurationFrames(length({image, sound(seconds)})).has_value());
  }
}

// Returns false without FFmpeg.
bool CheckFiles(const std::filesystem::path& root) {
  const auto image = root / "still";
  const auto clip = root / "clip";
  const auto sound = root / "sound";
  constexpr int kWidth = 96;
  constexpr int kHeight = 64;
  constexpr int kFrames = 60;
  std::vector<std::uint8_t> rgba;
  std::vector<std::uint8_t> frames;
  const auto picture = Pattern(kWidth, kHeight);
  for (std::size_t i = 0; i < picture.size(); ++i) {
    rgba.push_back(picture[i]);
    if (i % 3U == 2U) {
      rgba.push_back(255);
    }
  }
  Write(image, gufo::core::EncodePngRgba(kWidth, kHeight, rgba));
  WriteWav(sound, 48000, 3.0);
  WriteWav(root / "short", 48000, 1.0);
  WriteWav(root / "long", 8000, 16.0);
  Write(root / "text", std::vector<std::uint8_t>(64, 'a'));
  for (int frame = 0; frame < kFrames; ++frame) {
    frames.insert(frames.end(), static_cast<std::size_t>(kWidth) * kHeight * 3U,
                  static_cast<std::uint8_t>(40 + 3 * frame));
  }
  const int samples = 32000 * kFrames / 24;
  std::vector<float> pcm(2U * static_cast<std::size_t>(samples), 0.25F);
  h3::MediaMuxTelemetry telemetry;
  std::string error;
  if (!h3::WriteSynchronizedMp4(clip, frames, kFrames,
                                {.input_width = kWidth,
                                 .input_height = kHeight,
                                 .output_width = kWidth,
                                 .output_height = kHeight,
                                 .fps = 24},
                                pcm, samples, 2, 32000, nullptr, &telemetry,
                                &error)) {
    std::cerr << error << '\n';
    return false;
  }

  // The kind comes from the content; none of the names has an extension.
  std::vector<h3::Reference> references;
  CHECK(h3::InspectReferences(std::vector{image, clip, sound}, &references,
                              &error));
  if (references.size() != 3) {
    std::cerr << error << '\n';
    return true;
  }
  CHECK(references[0].kind == h3::ReferenceKind::kImage);
  CHECK(!references[0].HasSound());
  CHECK(references[1].kind == h3::ReferenceKind::kVideo);
  CHECK(references[1].HasSound());
  CHECK(std::abs(references[1].seconds - 2.5) < 0.05);
  CHECK(std::abs(references[1].sound_seconds - 2.5) < 0.05);
  CHECK(references[2].kind == h3::ReferenceKind::kSound);
  CHECK(references[2].audio_sample_rate == 48000);
  CHECK(references[2].sound_seconds == 3.0);
  for (const auto& reference : std::span(references).first(2)) {
    CHECK(reference.width % 32 == 0 && reference.height % 32 == 0);
    CHECK(reference.width > reference.height);
  }

  CHECK(Refused({}, "1 to 12"));
  CHECK(Refused(std::vector(13, image), "1 to 12"));
  CHECK(Refused(std::vector(10, image), "at most 9 images"));
  CHECK(Refused({sound}, "needs an image or a video"));
  CHECK(Refused({image, root / "short"}, "reference 2: "));
  CHECK(Refused({image, root / "long"}, "reference 2: "));
  CHECK(Refused({image, root / "text"}, "reference 2: not a readable"));
  CHECK(Refused({image, root / "missing"}, "reference 2: cannot read"));
  CHECK(Refused({image, sound, sound, sound, sound}, "3 sounds"));

  // A WebM or Matroska file states the length of a stream only in a tag. This
  // one has 17 frames of video beside 3 seconds of sound.
  const auto brief = root / "brief";
  const auto silent = root / "silent";
  const auto remux = [&](std::vector<std::string> arguments,
                         const std::filesystem::path& output) {
    arguments.insert(arguments.begin(), {"-v", "error", "-y"});
    arguments.insert(arguments.end(),
                     {"-c", "copy", "-f", "matroska", output.string()});
    std::string text;
    return gufo::platform::RunCapture(gufo::platform::FfmpegProgram(),
                                      arguments, &text, &error);
  };
  CHECK(remux({"-i", clip.string(), "-i", sound.string(), "-map", "0:v", "-map",
               "1:a", "-frames:v", "17"},
              brief));
  CHECK(Refused({image, brief}, "reference 2: a clip must last"));
  h3::Reference declared = references[1];
  declared.path = brief;
  h3::PreparedReference unprepared;
  CHECK(!h3::PrepareReference(declared, 39, nullptr, &unprepared, &error));
  CHECK(error.find("at least 22 frames") != std::string::npos);
  // A soundtrack that starts after the part in use counts as none.
  CHECK(remux({"-i", clip.string(), "-itsoffset", "2", "-i", sound.string(),
               "-map", "0:v", "-map", "1:a"},
              silent));
  std::vector<h3::Reference> late;
  CHECK(h3::InspectReferences(std::vector{silent}, &late, &error));
  CHECK(late.size() == 1 && late[0].HasSound());
  CHECK(h3::PrepareReference(late[0], 22, nullptr, &unprepared, &error));
  CHECK(unprepared.frames == 22 && unprepared.sound.empty());

  // The generation's length bounds what is used of a clip.
  h3::PreparedReference prepared;
  CHECK(h3::PrepareReference(references[1], 39, nullptr, &prepared, &error));
  CHECK(prepared.frames == 39);
  CHECK(prepared.rgb24.size() ==
        39U * 3U * static_cast<std::size_t>(references[1].width) *
            references[1].height);
  // 1.625 s are 71663 samples at 44.1 kHz, which become 52001 at 32 kHz.
  CHECK(prepared.sound.size() == 2U * 52001U);
  // The frames come in order: each is three levels brighter.
  const std::size_t frame = prepared.rgb24.size() / 39U;
  for (int i = 0; i < 39; ++i) {
    const int level =
        static_cast<std::uint8_t>(prepared.rgb24[frame * i + frame / 2U]);
    CHECK(std::abs(level - (40 + 3 * i)) <= 3);
  }
  std::vector<h3::KeyframeVision> visions;
  CHECK(h3::BuildReferenceVision(references[1], prepared, &visions, &error));
  CHECK(visions.size() == 2);
  CHECK(h3::PrepareReference(references[2], 48, nullptr, &prepared, &error));
  CHECK(prepared.frames == 0 && prepared.sound.size() == 2U * 64000U);
  CHECK(std::ranges::max(prepared.sound) > 0.24F &&
        std::ranges::max(prepared.sound) < 0.25F);
  return true;
}

}  // namespace

int main() {
  CheckSampling();
  CheckVisionSizes();
  CheckResize();
  CheckRows();
  CheckSequence();
  CheckDuration();
  const auto root =
      std::filesystem::temp_directory_path() / "gufo-h3-references-test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const bool ran = CheckFiles(root);
  std::filesystem::remove_all(root);
  if (failures != 0) {
    return 1;
  }
  if (!ran) {
    std::cout << "SKIP: no FFmpeg\n";
    return 77;
  }
  std::cout << "minimax_h3_references_test passed\n";
  return 0;
}

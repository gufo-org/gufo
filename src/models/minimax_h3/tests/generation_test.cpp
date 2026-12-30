
#include "src/models/minimax_h3/generation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/minimax_h3/json.hpp"
#include "src/platform/os/os_info.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL minimax_h3_generation_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

void TestGateRankedBlocks() {
  constexpr std::size_t kRows = 1;
  constexpr std::size_t kModalities = 3;
  constexpr std::size_t kSlots = 6;
  constexpr std::size_t kWidth = 5376;
  std::vector<std::uint16_t> modulation(kRows * kModalities * kSlots * kWidth,
                                        ToBf16(64.0F));
  for (std::size_t modality = 0; modality < kModalities; ++modality) {
    for (const std::size_t slot : {std::size_t{2}, std::size_t{5}}) {
      const std::size_t base = (modality * kSlots + slot) * kWidth;
      for (std::size_t column = 0; column < kWidth; ++column) {
        modulation[base + column] = ToBf16((column & 1U) == 0U ? 2.0F : -2.0F);
      }
    }
  }
  std::string error;
  const auto score = h3::DenoiserGateScore(modulation, kRows, &error);
  Check(score.has_value() && *score == 2.0,
        "gate score averages only AdaLN slots 2 and 5");
  Check(!h3::DenoiserGateScore(std::span<const std::uint16_t>(modulation)
                                   .first(modulation.size() - 1),
                               kRows, &error)
             .has_value(),
        "gate score rejects malformed modulation");

  std::array<double, 50> scores{};
  for (std::size_t block = 0; block < scores.size(); ++block) {
    scores[block] = static_cast<double>(block);
  }
  const auto fast = h3::SelectGateRankedDenoiserBlocks(scores, 45, &error);
  Check(fast.has_value() && fast->size() == 45,
        "fast gate-ranked selection has 45 blocks");
  if (fast.has_value()) {
    Check(std::ranges::find(*fast, 0) != fast->end() &&
              std::ranges::find(*fast, 1) != fast->end() &&
              std::ranges::find(*fast, 49) != fast->end(),
          "gate ranking protects blocks 0, 1, and 49");
    for (std::size_t skipped = 2; skipped <= 6; ++skipped) {
      Check(std::ranges::find(*fast, skipped) == fast->end(),
            "fast gate ranking skips the five lowest candidate scores");
    }
  }

  scores.fill(1.0);
  scores[48] = 0.0;
  const auto tied = h3::SelectGateRankedDenoiserBlocks(scores, 48, &error);
  Check(tied.has_value() && std::ranges::find(*tied, 48) == tied->end() &&
            std::ranges::find(*tied, 3) == tied->end() &&
            std::ranges::find(*tied, 2) != tied->end(),
        "gate ranking reproduces h3.c selection-sort tie behavior");
  Check(!h3::SelectGateRankedDenoiserBlocks(scores, 2, &error).has_value(),
        "gate ranking rejects a count smaller than protected blocks");
}

void TestDurations() {
  // Expected frame counts from the pinned Diffusers align_num_frames rule.
  for (const auto& [seconds, frames] :
       std::vector<std::pair<std::string_view, int>>{{"1", 22},
                                                     {"4", 107},
                                                     {"4.02", 107},
                                                     {"4.48", 124},
                                                     {"5", 124},
                                                     {"6", 158},
                                                     {"7", 175},
                                                     {"8", 192},
                                                     {"9", 226},
                                                     {"10", 243},
                                                     {"11", 277},
                                                     {"12", 294},
                                                     {"13", 328},
                                                     {"14", 345},
                                                     {"14.375", 345},
                                                     {"14.376", 345},
                                                     {"15", 362}}) {
    Check(h3::ResolveDurationFrames(seconds) == frames,
          "duration uses the official 24-fps VAE grid");
    auto parameters = h3::ResolveGenerationPreset("exact-1344x768");
    parameters->frames = frames;
    std::string error;
    Check(h3::ValidateGenerationParameters(*parameters, &error), error);
  }
  for (const auto seconds :
       {"", "0", "2", "3.99", "15.01", "16", "nan", "inf", "5x"}) {
    Check(!h3::ResolveDurationFrames(seconds),
          "invalid or over-limit aligned duration is rejected");
  }
}

bool HasPartial(const std::filesystem::path& target) {
  const std::filesystem::path parent = target.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : target.parent_path();
  const std::string prefix = target.filename().string() + ".gufo-partial-";
  for (const auto& entry : std::filesystem::directory_iterator(parent)) {
    if (entry.path().filename().string().starts_with(prefix)) {
      return true;
    }
  }
  return false;
}

h3::VideoFrames SyntheticFrames() {
  h3::VideoFrames frames;
  frames.width = 2;
  frames.height = 2;
  frames.frame_indices = {0, 11, 21};
  frames.rgb.resize(3U * 2U * 2U * 3U);
  for (std::size_t index = 0; index < frames.rgb.size(); ++index) {
    frames.rgb[index] =
        static_cast<float>(index % 13U) / static_cast<float>(12U);
  }
  frames.rgb[0] = 0.5F / 255.0F;
  frames.rgb[1] = 1.5F / 255.0F;
  frames.rgb[2] = 2.5F / 255.0F;
  return frames;
}

void TestPresetsAndReports() {
  std::string error;
  const auto exact = h3::ResolveGenerationPreset("exact", &error);
  const auto fullres = h3::ResolveGenerationPreset("exact-1344x768", &error);
  const auto fast = h3::ResolveGenerationPreset("fast", &error);
  const auto aggressive = h3::ResolveGenerationPreset("aggressive", &error);
  const auto dev = h3::ResolveGenerationPreset("dev", &error);
  Check(exact && fullres && fast && aggressive && dev,
        "all frozen presets resolve");
  Check(exact->evaluations == 49 && exact->active_blocks == 50 &&
            exact->reuse_interval == 1,
        "exact preset contract");
  Check(fullres->internal_width == 1344 && fullres->internal_height == 768 &&
            fullres->frames == 124 && fullres->evaluations == 49 &&
            fullres->active_blocks == 50 && fullres->reuse_interval == 1,
        "released full-resolution exact preset contract");
  Check(fast->internal_width == 384 && fast->evaluations == 19 &&
            fast->active_blocks == 45 && fast->reuse_interval == 2,
        "fast preset contract");
  Check(aggressive->internal_width == 320 && aggressive->evaluations == 19 &&
            aggressive->active_blocks == 40 && aggressive->reuse_interval == 3,
        "aggressive preset contract");
  Check(!dev->mux && !dev->decode_audio &&
            dev->selected_frames == std::vector<int>({0, 11, 21}),
        "development preset contract");
  Check(h3::ValidateGenerationParameters(*dev, &error),
        "development preset is end-to-end decodable");
  auto too_short = *dev;
  too_short.frames = 5;
  too_short.selected_frames = {4};
  Check(!h3::ValidateGenerationParameters(too_short, &error) &&
            error.find("at least 22 aligned frames") != std::string::npos,
        "generation rejects geometry that the released VisualVAE cannot "
        "decode");
  const std::string report = h3::GenerationParametersJson(
      *fast, 42,
      "df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169");
  Check(report.find("gufo.minimax-h3-text-generation.v1") != std::string::npos,
        "parameter schema is versioned");
  Check(report.find("\"token_reduction\": false") != std::string::npos,
        "token reduction is frozen off");
  Check(report.find("\"attention_kernel\": \"row_parallel\"") !=
            std::string::npos,
        "parameter report declares the attention kernel");
  Check(report.find("42ed227ee7df40d41602854ae760620d6eb651fe") !=
            std::string::npos,
        "parameter report pins model revision");
  Check(report.find("8974cc055ea9c02fcd14cc27dfda3e1027c05153") !=
            std::string::npos,
        "parameter report pins implementation reference");
  Check(report.find("/var/") == std::string::npos,
        "parameter report contains no private model path");
  Check(h3::json::Parse(report).IsObject(), "parameter report is valid JSON");

  h3::GenerationTelemetry telemetry;
  telemetry.prompt_tokens = 6;
  telemetry.inventory.json_bytes_read = 10;
  telemetry.inventory.safetensors_header_bytes_read = 20;
  telemetry.prompt_encoder.layers.push_back({.layer = 0,
                                             .weight_bytes = 30,
                                             .load_ms = 1.0,
                                             .prefetch_wait_ms = 2.0,
                                             .submit_ms = 3.0,
                                             .gpu_ms = 4.0,
                                             .dispatches = 17});
  telemetry.denoiser.adaln_precompute_ms = 5.0;
  telemetry.denoiser.core_gemm_plan_validations = 4;
  telemetry.denoiser.setup_ms = 1234.5;
  telemetry.video_vae.tile_ms = {6.0};
  telemetry.audio_vae.stage_ms = {7.0};
  telemetry.first_preview_ms = 8.0;
  telemetry.denoiser.forward_ms = {12.5, 13.25};
  telemetry.denoiser.dispatches = 123;
  const std::string telemetry_json = h3::GenerationTelemetryJson(telemetry);
  Check(h3::json::Parse(telemetry_json).IsObject(),
        "telemetry report is valid JSON");
  Check(telemetry_json.find("\"denoiser_evaluations\": 2") != std::string::npos,
        "telemetry records fresh denoiser evaluations");
  Check(telemetry_json.find("\"prompt_weight_bytes\": 30") != std::string::npos,
        "telemetry records prompt weight traffic");
  Check(telemetry_json.find("\"prompt_layers\": [{\"layer\": 0") !=
            std::string::npos,
        "telemetry records per-layer prompt timings");
  Check(telemetry_json.find("\"denoiser_adaln_precompute_ms\": 5.000") !=
            std::string::npos,
        "telemetry records AdaLN precompute");
  Check(telemetry_json.find("\"denoiser_core_gemm_plan_validations\": 4") !=
            std::string::npos,
        "telemetry records unique core GEMM plan validations");
  Check(telemetry_json.find("\"denoiser_setup_ms\": 1234.500") !=
            std::string::npos,
        "telemetry records the overlapped denoiser setup wall time");
  Check(
      telemetry_json.find("\"denoiser_attention_kernel\": \"row_parallel\"") !=
          std::string::npos,
      "telemetry identifies the active attention kernel");
  Check(telemetry_json.find("\"first_preview_ms\": 8.000") != std::string::npos,
        "telemetry records preview latency");
}

void TestKeyframeCanvas() {
  // A 1664x928 keyframe (aspect 1.79) takes its own aspect at each preset's
  // budget; the full-resolution preset matches the released rule (1376x768).
  struct Case {
    const char* preset;
    int internal_width;
    int internal_height;
    int output_width;
    int output_height;
  };
  constexpr Case kCases[] = {
      {"exact", 672, 384, 672, 384}, {"exact-1344x768", 1376, 768, 1376, 768},
      {"fast", 512, 288, 682, 384},  {"aggressive", 416, 224, 666, 358},
      {"dev", 352, 192, 352, 192},
  };
  for (const Case& test : kCases) {
    std::string error;
    const auto preset = h3::ResolveGenerationPreset(test.preset, &error);
    Check(preset.has_value(), "preset resolves for keyframe canvas");
    if (!preset.has_value()) {
      continue;
    }
    const auto resolved =
        h3::ResolveKeyframeParameters(*preset, 1664, 928, &error);
    Check(resolved.has_value(), "keyframe canvas resolves");
    if (!resolved.has_value()) {
      continue;
    }
    Check(resolved->internal_width == test.internal_width &&
              resolved->internal_height == test.internal_height,
          std::string("keyframe aspect sets the internal canvas for ") +
              test.preset);
    Check(resolved->output_width == test.output_width &&
              resolved->output_height == test.output_height,
          std::string("keyframe canvas keeps the output scale for ") +
              test.preset);
    Check(resolved->preset == preset->preset &&
              resolved->frames == preset->frames &&
              resolved->evaluations == preset->evaluations &&
              resolved->active_blocks == preset->active_blocks &&
              resolved->reuse_interval == preset->reuse_interval &&
              resolved->mux == preset->mux &&
              resolved->selected_frames == preset->selected_frames,
          "keyframe canvas changes only the geometry");
    Check(h3::ValidateGenerationParameters(*resolved, &error),
          std::string("resolved keyframe canvas is a legal generation for ") +
              test.preset);
  }

  std::string error;
  const auto exact = h3::ResolveGenerationPreset("exact", &error);
  const auto square = h3::ResolveKeyframeParameters(*exact, 900, 900, &error);
  Check(square.has_value() && square->internal_width == 512 &&
            square->internal_height == 512 && square->output_width == 512 &&
            square->output_height == 512,
        "a square keyframe keeps the square preset canvas");
  const auto portrait =
      h3::ResolveKeyframeParameters(*exact, 928, 1664, &error);
  Check(portrait.has_value() && portrait->internal_width == 384 &&
            portrait->internal_height == 672,
        "a portrait keyframe resolves a portrait canvas");
  Check(!h3::ResolveKeyframeParameters(*exact, 5000, 1000, &error).has_value(),
        "keyframes beyond the released 4:1 aspect range are rejected");
  // dev's 256x256 budget resolves a 3.7:1 keyframe to 480x128, which the
  // released processor would upscale before the vision tower.
  const auto dev = h3::ResolveGenerationPreset("dev", &error);
  Check(!h3::ResolveKeyframeParameters(*dev, 1850, 500, &error).has_value(),
        "keyframe canvases below the vision minimum are rejected");
}

void TestAspectRatio() {
  // The shapes MiniMax lists, at the released 768-pixel budget; expected sizes
  // from the pinned Diffusers resolve_canvas_size.
  struct Case {
    const char* ratio;
    int width;
    int height;
  };
  constexpr Case kCases[] = {
      {"21:9", 1536, 672}, {"16:9", 1344, 768}, {"4:3", 1024, 768},
      {"1:1", 768, 768},   {"3:4", 768, 1024},  {"9:16", 768, 1344},
  };
  std::string error;
  for (const Case& test : kCases) {
    auto parameters = h3::ResolveGenerationPreset("exact-1344x768", &error);
    parameters->aspect_ratio = test.ratio;
    const auto resolved = h3::ResolveAspectRatioParameters(*parameters, &error);
    Check(resolved.has_value() && resolved->internal_width == test.width &&
              resolved->internal_height == test.height &&
              resolved->output_width == test.width &&
              resolved->output_height == test.height,
          std::string("released canvas for ") + test.ratio);
    Check(h3::ValidateGenerationParameters(*parameters, &error), error);
    Check(h3::GenerationParametersJson(*parameters, 1, "")
                  .find(std::string("\"aspect_ratio\": \"") + test.ratio) !=
              std::string::npos,
          "the parameter report names the aspect ratio");
  }
  auto parameters = h3::ResolveGenerationPreset("exact", &error);
  const auto unchanged = h3::ResolveAspectRatioParameters(*parameters, &error);
  Check(unchanged.has_value() && unchanged->internal_width == 512 &&
            unchanged->internal_height == 512,
        "without an aspect ratio the preset's canvas stays");
  for (const char* ratio : {"16", "16:", ":9", "16:9x", "0:1", "-16:9", "5:1",
                            "1:5", "16x9", "99999999999:1"}) {
    parameters->aspect_ratio = ratio;
    Check(!h3::ValidateGenerationParameters(*parameters, &error),
          std::string("invalid aspect ratio is rejected: ") + ratio);
  }
}

void TestAtomicFrames() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("gufo-h3-generation-test-" +
       std::to_string(gufo::platform::ProcessId()));
  const std::filesystem::path target = root / "frames";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  const h3::VideoFrames frames = SyntheticFrames();
  std::string error;

  h3::CancellationToken cancelled;
  cancelled.Cancel();
  Check(!h3::WriteDiagnosticFrames(target, frames, &cancelled, &error),
        "pre-cancelled frame publication fails");
  Check(!std::filesystem::exists(target) && !HasPartial(target),
        "cancelled frame publication leaves no output");

  Check(h3::WriteDiagnosticFrames(target, frames, nullptr, &error),
        "frame directory publishes");
  Check(std::filesystem::is_directory(target) && !HasPartial(target),
        "frame directory is complete and has no staging residue");
  for (const int frame : frames.frame_indices) {
    std::ostringstream name;
    name << "frame-" << std::setw(4) << std::setfill('0') << frame << ".ppm";
    std::ifstream input(target / name.str(), std::ios::binary);
    const std::string prefix(2, '\0');
    std::string magic = prefix;
    input.read(magic.data(), 2);
    Check(input.good() && magic == "P6", "PPM frame header");
    if (frame == 0) {
      input.seekg(0);
      const std::string ppm{std::istreambuf_iterator<char>(input),
                            std::istreambuf_iterator<char>()};
      const std::size_t payload = ppm.find("\n255\n");
      Check(payload != std::string::npos && ppm.size() >= payload + 8,
            "PPM frame payload");
      if (payload != std::string::npos && ppm.size() >= payload + 8) {
        const auto* pixels =
            reinterpret_cast<const unsigned char*>(ppm.data() + payload + 5);
        Check(pixels[0] == 0 && pixels[1] == 2 && pixels[2] == 2,
              "RGB halfway values use ties-to-even quantization");
      }
    }
  }

  Check(!h3::WriteDiagnosticFrames(target, frames, nullptr, &error),
        "existing frame directory is not replaced");
  Check(std::filesystem::is_directory(target) && !HasPartial(target),
        "existing complete output is preserved");
  std::filesystem::remove_all(root, ignored);
}

void TestAtomicLatents() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("gufo-h3-latent-test-" + std::to_string(gufo::platform::ProcessId()));
  const std::filesystem::path target = root / "latents";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  std::string error;
  const auto geometry = h3::ResolveGenerationGeometry(32, 32, 22, &error);
  Check(geometry.has_value(), "latent test geometry resolves");
  if (!geometry.has_value()) {
    return;
  }
  std::vector<float> video(
      h3::kH3VideoLatentChannels *
          static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
          static_cast<std::size_t>(geometry->latent_height) *
          static_cast<std::size_t>(geometry->latent_width),
      0.25F);
  std::vector<float> audio(
      h3::kH3AudioLatentChannels * h3::kH3AudioTracks *
          static_cast<std::size_t>(geometry->temporal.audio_latent_frames),
      -0.5F);
  h3::CancellationToken cancelled;
  cancelled.Cancel();
  Check(!h3::WriteDiagnosticLatents(target, *geometry, video, audio, &cancelled,
                                    &error),
        "pre-cancelled latent publication fails");
  Check(!std::filesystem::exists(target) && !HasPartial(target),
        "cancelled latent publication leaves no output");
  Check(h3::WriteDiagnosticLatents(target, *geometry, video, audio, nullptr,
                                   &error),
        "latent directory publishes");
  Check(std::filesystem::file_size(target / "video_final.f32") ==
            video.size() * sizeof(float),
        "video latent byte count");
  Check(std::filesystem::file_size(target / "audio_final.f32") ==
            audio.size() * sizeof(float),
        "audio latent byte count");
  std::ifstream manifest_stream(target / "manifest.json");
  const std::string manifest((std::istreambuf_iterator<char>(manifest_stream)),
                             std::istreambuf_iterator<char>());
  Check(h3::json::Parse(manifest).IsObject(), "latent manifest is valid JSON");
  Check(manifest.find("gufo.minimax-h3-final-latents.v1") != std::string::npos,
        "latent manifest is versioned");
  Check(!h3::WriteDiagnosticLatents(target, *geometry, video, audio, nullptr,
                                    &error),
        "existing latent directory is not replaced");
  std::filesystem::remove_all(root, ignored);
}

}  // namespace

int main() {
  TestDurations();
  TestGateRankedBlocks();
  TestPresetsAndReports();
  TestKeyframeCanvas();
  TestAspectRatio();
  TestAtomicFrames();
  TestAtomicLatents();
#if !defined(ENGINE_ENABLE_HIP)
  h3::GenerationTelemetry telemetry;
  std::string error;
  Check(
      !h3::GenerateTextVideo({}, nullptr, nullptr, nullptr, &telemetry, &error),
      "host-only build rejects inference");
  Check(error.find("no CPU inference fallback") != std::string::npos,
        "host-only rejection names the no-CPU contract");
#endif
  std::cout << "MiniMax H3 generation host contracts passed.\n";
  return 0;
}

// Compares every stage of Ref2VA with the tensors that
// tools/h3/h3_reference_golden.py took from Diffusers: the decoded references,
// the presentation, the vision tower, the text encoder, both VAE encoders, the
// packed sequence and one evaluation of the transformer. Name stages (media,
// vision, text, sound, visual, encoding, forward) to run only those. Skips with
// 77 without GUFO_H3_MODEL_ROOT and GUFO_H3_REFERENCE_GOLDEN.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/audio_vae_encoder.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/h3_references.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/reference_conditioning.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

namespace {

namespace h3 = gufo::minimax_h3;
using Clock = std::chrono::steady_clock;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

template<typename T>
std::vector<T> Read(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(input), {}};
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
  if (values.empty()) {
    std::cerr << "cannot read " << path << '\n';
    ++failures;
  }
  return values;
}

float FromBf16(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

struct Difference {
  double relative{1.0};    // L2 of the difference over L2 of the teacher
  double median_row{1.0};  // the same per row, median
  double worst_row{1.0};
  double maximum{0.0};  // largest absolute difference
};

Difference Compare(std::span<const float> actual,
                   std::span<const float> teacher, std::size_t width) {
  Difference result;
  if (actual.size() != teacher.size() || actual.empty()) {
    std::cerr << "size " << actual.size() << " against " << teacher.size()
              << '\n';
    ++failures;
    return result;
  }
  double total = 0.0;
  double total_teacher = 0.0;
  std::vector<double> rows;
  for (std::size_t first = 0; first < actual.size(); first += width) {
    double sum = 0.0;
    double norm = 0.0;
    for (std::size_t i = first; i < std::min(first + width, actual.size());
         ++i) {
      const double difference = static_cast<double>(actual[i]) - teacher[i];
      sum += difference * difference;
      norm += static_cast<double>(teacher[i]) * teacher[i];
      result.maximum = std::max(result.maximum, std::abs(difference));
    }
    total += sum;
    total_teacher += norm;
    rows.push_back(std::sqrt(sum / std::max(norm, 1.0e-30)));
  }
  std::ranges::sort(rows);
  result.relative = std::sqrt(total / std::max(total_teacher, 1.0e-30));
  result.median_row = rows[rows.size() / 2U];
  result.worst_row = rows.back();
  return result;
}

std::vector<float> Widen(std::span<const std::uint16_t> values) {
  std::vector<float> result(values.size());
  std::ranges::transform(values, result.begin(), FromBf16);
  return result;
}

void Report(std::string_view name, const Difference& difference,
            Clock::time_point begin) {
  // The engine's loaders leave their own number format behind.
  std::cout << std::defaultfloat << std::setprecision(6) << name
            << ": relative_l2=" << difference.relative
            << " median_row=" << difference.median_row
            << " worst_row=" << difference.worst_row
            << " maximum=" << difference.maximum << " seconds="
            << std::chrono::duration<double>(Clock::now() - begin).count()
            << '\n';
}

// The released model computes the prompt in BF16, whose rounding a few rows
// amplify. The engine may be no further from FP32 than the release is.
void CheckPrompt(std::string_view name, std::span<const std::uint16_t> actual,
                 const std::filesystem::path& root, Clock::time_point begin) {
  const std::string file{name};
  const auto exact = Read<float>(root / (file + ".f32"));
  const auto released =
      Compare(Widen(Read<std::uint16_t>(root / (file + ".bf16"))), exact,
              h3::kPromptEncoderHiddenSize);
  const auto engine =
      Compare(Widen(actual), exact, h3::kPromptEncoderHiddenSize);
  Report(file + " released", released, begin);
  Report(file + " engine", engine, begin);
  CHECK(engine.relative < 1.1 * released.relative);
  CHECK(engine.median_row < 1.1 * released.median_row);
}

struct Golden {
  std::filesystem::path root;
  std::string prompt;
  int frames{0};
  std::vector<h3::Reference> references;
  std::vector<h3::PreparedReference> prepared;
};

bool Prepare(Golden* golden) {
  const h3::json::Value metadata =
      h3::json::ParseFile(golden->root / "metadata.json", 1U << 20U);
  golden->prompt = metadata.Find("prompt")->AsString();
  golden->frames = static_cast<int>(metadata.Find("frames")->AsInt64());
  std::vector<std::filesystem::path> paths;
  for (const h3::json::Value& entry : metadata.Find("references")->AsArray()) {
    paths.push_back(golden->root / entry.Find("file")->AsString());
  }
  std::string error;
  if (!h3::InspectReferences(paths, &golden->references, &error)) {
    std::cerr << error << '\n';
    return false;
  }
  for (const h3::Reference& reference : golden->references) {
    if (!h3::PrepareReference(reference, golden->frames, nullptr,
                              &golden->prepared.emplace_back(), &error)) {
      std::cerr << error << '\n';
      return false;
    }
  }
  return true;
}

void CheckMedia(const Golden& golden) {
  for (std::size_t i = 0; i < golden.references.size(); ++i) {
    const h3::PreparedReference& prepared = golden.prepared[i];
    const std::string index = std::to_string(i);
    if (golden.references[i].kind != h3::ReferenceKind::kSound) {
      const auto teacher =
          Read<std::uint8_t>(golden.root / ("pixels_" + index + ".u8"));
      std::size_t different = 0;
      int largest = 0;
      CHECK(teacher.size() == prepared.rgb24.size());
      for (std::size_t j = 0;
           j < std::min(teacher.size(), prepared.rgb24.size()); ++j) {
        const int difference =
            std::abs(static_cast<int>(teacher[j]) -
                     static_cast<std::uint8_t>(prepared.rgb24[j]));
        different += difference != 0 ? 1U : 0U;
        largest = std::max(largest, difference);
      }
      std::cout << "reference " << i << " pixels: " << different << " of "
                << teacher.size() << " differ, by at most " << largest << '\n';
      CHECK(largest <= 1);
    }
    if (golden.references[i].HasSound()) {
      const Difference difference =
          Compare(prepared.sound,
                  Read<float>(golden.root / ("sound_" + index + ".f32")), 800);
      std::cout << "reference " << i
                << " sound: relative_l2=" << difference.relative
                << " maximum=" << difference.maximum << '\n';
      CHECK(difference.relative < 1.0e-5);
    }
  }
}

void CheckPrompt(const Golden& golden, const h3::ModelInventory& inventory,
                 bool vision_only) {
  std::string error;
  std::vector<h3::KeyframeVision> visions;
  std::vector<int> frames;
  for (std::size_t i = 0; i < golden.references.size(); ++i) {
    if (golden.references[i].kind == h3::ReferenceKind::kVideo) {
      frames.push_back(golden.prepared[i].frames);
    }
    if (golden.references[i].kind != h3::ReferenceKind::kSound &&
        !h3::BuildReferenceVision(golden.references[i], golden.prepared[i],
                                  &visions, &error)) {
      std::cerr << error << '\n';
      ++failures;
      return;
    }
  }
  std::vector<h3::PromptPiece> pieces;
  h3::PromptPresentation presentation;
  h3::Tokenizer tokenizer;
  if (!h3::Tokenizer::Load(
          inventory.model_root() / "FL2VA/tokenizer/tokenizer.json", &tokenizer,
          &error) ||
      !h3::ReferencePieces(golden.references, frames, visions, &pieces,
                           &error) ||
      !h3::BuildPresentation(tokenizer, golden.prompt, pieces, &presentation,
                             &error)) {
    std::cerr << error << '\n';
    ++failures;
    return;
  }
  CHECK(presentation.ids == Read<std::uint32_t>(golden.root / "ids.i32"));
  CHECK(presentation.tags == Read<std::uint8_t>(golden.root / "tags.u8"));
  CHECK(presentation.rope_positions ==
        Read<std::int32_t>(golden.root / "positions.i32"));
  std::cout << "presentation: " << presentation.ids.size() << " tokens, "
            << presentation.image_rows.size() << " of pictures\n";

  auto begin = Clock::now();
  if (vision_only) {
    const auto tower = h3::LoadVisionTower(inventory, nullptr, &error);
    CHECK(tower != nullptr);
    std::vector<std::uint16_t> embeddings;
    std::vector<std::vector<std::uint16_t>> taps(3);
    begin = Clock::now();
    for (const h3::KeyframeVision& vision : visions) {
      std::vector<std::uint16_t> rows;
      std::vector<std::uint16_t> deep;
      const auto start = Clock::now();
      CHECK(tower != nullptr &&
            h3::EncodeVision(*tower, vision, nullptr, &rows, &deep, &error));
      std::cout << "picture " << vision.grid_w << 'x' << vision.grid_h << ": "
                << std::chrono::duration<double>(Clock::now() - start).count()
                << " s\n";
      embeddings.insert(embeddings.end(), rows.begin(), rows.end());
      for (std::size_t tap = 0; tap < taps.size(); ++tap) {
        const auto at =
            deep.begin() + static_cast<std::ptrdiff_t>(tap * rows.size());
        taps[tap].insert(taps[tap].end(), at,
                         at + static_cast<std::ptrdiff_t>(rows.size()));
      }
    }
    CheckPrompt("vision", embeddings, golden.root, begin);
    std::vector<std::uint16_t> deep;
    for (const auto& tap : taps) {
      deep.insert(deep.end(), tap.begin(), tap.end());
    }
    CheckPrompt("deepstack", deep, golden.root, begin);
    return;
  }
  h3::PromptEmbedding embedding;
  h3::PromptEncoderTelemetry telemetry;
  if (!h3::EncodePromptMultimodal(inventory, tokenizer, golden.prompt, pieces,
                                  visions, nullptr, &embedding, &telemetry,
                                  &error)) {
    std::cerr << error << '\n';
    ++failures;
    return;
  }
  double gpu_ms = 0.0;
  for (const auto& layer : telemetry.layers) {
    gpu_ms += layer.gpu_ms;
  }
  std::cout << "text encoder: gpu_seconds=" << gpu_ms / 1000.0
            << " peak_device_gib="
            << static_cast<double>(telemetry.peak_device_bytes) / (1U << 30U)
            << '\n';
  CheckPrompt("embedding", embedding.values, golden.root, begin);
}

void CheckVisual(const Golden& golden, const h3::ModelInventory& inventory) {
  std::string error;
  auto begin = Clock::now();
  const auto encoder = h3::VideoVaeEncoder::Create(inventory, /*clips=*/true,
                                                   nullptr, nullptr, &error);
  if (encoder == nullptr) {
    std::cerr << error << '\n';
    ++failures;
    return;
  }
  std::cout << "VisualVAE encoder loaded in "
            << std::chrono::duration<double>(Clock::now() - begin).count()
            << " s\n";
  for (std::size_t i = 0; i < golden.references.size(); ++i) {
    const h3::Reference& reference = golden.references[i];
    if (reference.kind == h3::ReferenceKind::kSound) {
      continue;
    }
    const int frames =
        reference.kind == h3::ReferenceKind::kImage
            ? 1
            : h3::ReferenceVideoFrames(golden.prepared[i].frames);
    const std::string& rgb = golden.prepared[i].rgb24;
    std::vector<float> moments;
    begin = Clock::now();
    if (!encoder->EncodeMoments(
            {.rgb24 =
                 std::span(reinterpret_cast<const std::uint8_t*>(rgb.data()),
                           static_cast<std::size_t>(frames) * reference.height *
                               reference.width * 3U),
             .frames = frames,
             .height = reference.height,
             .width = reference.width},
            nullptr, &moments, &error)) {
      std::cerr << error << '\n';
      ++failures;
      continue;
    }
    const Difference difference = Compare(
        moments,
        Read<float>(golden.root / ("moments_" + std::to_string(i) + ".f32")),
        static_cast<std::size_t>(reference.width / 16));
    Report("reference " + std::to_string(i) + " moments", difference, begin);
    CHECK(difference.relative < 0.005);
  }
}

void CheckSound(const Golden& golden, const h3::ModelInventory& inventory) {
  std::string error;
  auto begin = Clock::now();
  const auto encoder = h3::AudioVaeEncoder::Create(inventory, nullptr, &error);
  if (encoder == nullptr) {
    std::cerr << error << '\n';
    ++failures;
    return;
  }
  std::cout << "AudioVAE encoder loaded in "
            << std::chrono::duration<double>(Clock::now() - begin).count()
            << " s\n";
  for (std::size_t i = 0; i < golden.references.size(); ++i) {
    if (golden.prepared[i].sound.empty()) {
      continue;
    }
    std::vector<float> rows;
    begin = Clock::now();
    if (!encoder->Encode(golden.prepared[i].sound, nullptr, &rows, &error)) {
      std::cerr << error << '\n';
      ++failures;
      continue;
    }
    const Difference difference = Compare(
        rows, Read<float>(golden.root / ("rows_" + std::to_string(i) + ".f32")),
        32);
    Report("reference " + std::to_string(i) + " sound rows", difference, begin);
    CHECK(difference.relative < 0.005);
  }
}

// What a generation calls for all of the above: the order, the shapes and which
// file goes where.
void CheckEncoding(const Golden& golden, const h3::ModelInventory& inventory) {
  std::string error;
  h3::EncodedReferences encoded;
  int completed = 0;
  const auto begin = Clock::now();
  if (!h3::EncodeReferences(
          inventory, golden.references, golden.frames, /*with_latents=*/true,
          nullptr, [&](int done) { completed = done; }, &encoded, &error)) {
    std::cerr << error << '\n';
    ++failures;
    return;
  }
  std::cout << "all references encoded in "
            << std::chrono::duration<double>(Clock::now() - begin).count()
            << " s\n";
  CHECK(completed == static_cast<int>(golden.references.size()));
  h3::PromptPresentation presentation;
  h3::Tokenizer tokenizer;
  CHECK(h3::Tokenizer::Load(
            inventory.model_root() / "FL2VA/tokenizer/tokenizer.json",
            &tokenizer, &error) &&
        h3::BuildPresentation(tokenizer, golden.prompt, encoded.pieces,
                              &presentation, &error));
  CHECK(presentation.ids == Read<std::uint32_t>(golden.root / "ids.i32"));
  std::size_t patches = 0;
  for (const h3::KeyframeVision& vision : encoded.visions) {
    patches += static_cast<std::size_t>(vision.grid_h) * vision.grid_w;
  }
  CHECK(patches / 4U == presentation.image_rows.size());
  CHECK(encoded.latents.size() == golden.references.size());
  for (std::size_t i = 0; i < encoded.latents.size(); ++i) {
    const h3::Reference& reference = golden.references[i];
    const h3::ReferenceLatent& latent = encoded.latents[i];
    const std::string index = std::to_string(i);
    CHECK(latent.visual.empty() ==
          (reference.kind == h3::ReferenceKind::kSound));
    CHECK(latent.sound.empty() == !reference.HasSound());
    if (!latent.visual.empty()) {
      CHECK(latent.visual.size() == 24U * latent.shape.video_latent_frames *
                                        latent.shape.latent_height *
                                        latent.shape.latent_width);
      // Samples of the same posterior, but of different random numbers.
      const Difference difference =
          Compare(latent.visual,
                  Read<float>(golden.root / ("latent_" + index + ".f32")),
                  static_cast<std::size_t>(latent.shape.latent_width));
      Report("reference " + index + " latent", difference, begin);
      CHECK(difference.relative < 0.1);
    }
    if (!latent.sound.empty()) {
      CHECK(latent.sound.size() == 64U * latent.shape.audio_latent_frames);
      CHECK(Compare(latent.sound,
                    Read<float>(golden.root / ("rows_" + index + ".f32")), 32)
                .relative < 0.005);
    }
  }
}

// One evaluation of the Ref2VA transformer over every reference. Its other
// inputs are the teacher's, so that only the transformer can differ.
// The released transformer computes in BF16. Over sequences this long, two ways
// of rounding differ by more than either does from FP32, so that FP32 is the
// reference, and the release's distance from it the limit.
void CheckAgainstRelease(const Golden& golden, const std::string& name,
                         std::span<const float> actual, std::size_t width,
                         Clock::time_point begin) {
  const auto last = [&](const std::vector<float>& values) {
    return std::span(values).last(std::min(values.size(), actual.size()));
  };
  const auto exact = Read<float>(golden.root / (name + ".f32"));
  const auto release = Read<float>(golden.root / (name + "_release.f32"));
  const Difference released = Compare(last(release), last(exact), width);
  const Difference engine = Compare(actual, last(exact), width);
  Report(name + " released", released, begin);
  Report(name + " engine", engine, begin);
  Report(name + " engine to released", Compare(actual, last(release), width),
         begin);
  CHECK(engine.relative < 1.1 * released.relative);
  CHECK(engine.median_row < 1.1 * released.median_row);
}

// The token refiner, with the prompt once and three times: its rows have no
// positions, so that every copy is refined to the same. Three copies exceed the
// 16,384 rows whose scores fit in shared memory.
void CheckRefiner(const Golden& golden, const h3::ModelInventory& inventory) {
  const auto embedding = Read<std::uint16_t>(golden.root / "embedding.bf16");
  const std::size_t rows = embedding.size() / h3::kH3TextConditionWidth;
  std::string error;
  const auto geometry =
      h3::ResolveGenerationGeometry(256, 256, golden.frames, &error);
  h3::DenoiserReuse reuse;
  for (const std::size_t copies : {1U, 3U}) {
    std::vector<std::uint16_t> prompt;
    for (std::size_t copy = 0; copy < copies; ++copy) {
      prompt.insert(prompt.end(), embedding.begin(), embedding.end());
    }
    h3::DenoiserTelemetry telemetry;
    const auto begin = Clock::now();
    const auto session =
        geometry ? h3::DenoiserSession::Create(inventory,
                                               {.geometry = *geometry,
                                                .evaluations = 4,
                                                .text_rows = copies * rows},
                                               {.layer50 = prompt}, nullptr,
                                               &telemetry, &error, &reuse)
                 : nullptr;
    if (session == nullptr) {
      std::cerr << error << '\n';
      ++failures;
      return;
    }
    const auto refined = Widen(session->refined_text());
    CHECK(refined.size() == copies * rows * h3::kDitHiddenSize);
    std::cout << "refined " << copies * rows << " rows in "
              << telemetry.text_refiner_ms << " ms\n";
    const std::size_t size = refined.size() / copies;
    for (std::size_t copy = 0; copy < copies; ++copy) {
      CheckAgainstRelease(golden, "refined",
                          std::span(refined).subspan(copy * size, size),
                          h3::kDitHiddenSize, begin);
    }
  }
}

void CheckForward(const Golden& golden, const h3::ModelInventory& inventory) {
  std::string error;
  const auto fail = [&] {
    std::cerr << error << '\n';
    ++failures;
  };
  std::vector<h3::ReferenceLatent> latents;
  std::vector<h3::ReferenceShape> shapes;
  for (std::size_t i = 0; i < golden.references.size(); ++i) {
    const h3::Reference& reference = golden.references[i];
    const std::string index = std::to_string(i);
    h3::ReferenceLatent& latent = latents.emplace_back();
    if (reference.kind != h3::ReferenceKind::kSound) {
      const bool still = reference.kind == h3::ReferenceKind::kImage;
      latent.visual = Read<float>(golden.root / ("latent_" + index + ".f32"));
      latent.shape = {
          .video_latent_frames =
              still ? 1
                    : h3::VisualLatentFrames(
                          h3::ReferenceVideoFrames(golden.prepared[i].frames)),
          .latent_height = reference.height / 16,
          .latent_width = reference.width / 16,
          .still = still};
    }
    if (reference.HasSound()) {
      latent.sound = Read<float>(golden.root / ("rows_" + index + ".f32"));
      latent.shape.audio_latent_frames =
          static_cast<int>(latent.sound.size() / 64U);
    }
    shapes.push_back(latent.shape);
  }
  const auto geometry =
      h3::ResolveGenerationGeometry(512, 512, golden.frames, &error);
  if (!geometry) {
    return fail();
  }
  const int frames = geometry->temporal.video_latent_frames;
  const int height = geometry->latent_height;
  const int width = geometry->latent_width;
  const int sound_frames = geometry->temporal.audio_latent_frames;
  // The engine draws other noise for the same seed.
  h3::InitialNoise noise{.video = Read<float>(golden.root / "noise_video.f32"),
                         .audio = {}};
  // The teacher's [stereo][channel][time] to the engine's [channel][stereo].
  const auto sound_noise = Read<float>(golden.root / "noise_audio.f32");
  noise.audio.resize(sound_noise.size());
  for (std::size_t i = 0; i < sound_noise.size(); ++i) {
    const std::size_t line = i / sound_frames;
    noise.audio[(line % 32U * 2U + line / 32U) * sound_frames +
                i % sound_frames] = sound_noise[i];
  }
  for (std::size_t i = 0; i < h3::ReferenceNoiseElements(latents).size(); ++i) {
    noise.conditions.push_back(Read<float>(
        golden.root / ("noise_condition_" + std::to_string(i) + ".f32")));
  }
  std::vector<float> rows;
  std::vector<float> sound_rows;
  if (!h3::BuildReferenceRows(latents, noise.conditions, &rows, &sound_rows,
                              &error)) {
    return fail();
  }
  // The rows as the transformer gets them: conditions, then noise.
  const std::size_t condition_elements = rows.size();
  const std::size_t sound_elements = sound_rows.size();
  std::vector<float> all_rows = rows;
  std::vector<float> all_sound = sound_rows;
  all_rows.resize(condition_elements + noise.video.size());
  all_sound.resize(sound_elements + noise.audio.size());
  if (!h3::PatchifyVideo(noise.video, 24, frames, height, width,
                         std::span(all_rows).subspan(condition_elements),
                         &error) ||
      !h3::PackAudio(noise.audio, 32, sound_frames,
                     std::span(all_sound).subspan(sound_elements), &error)) {
    return fail();
  }
  CHECK(all_rows == Read<float>(golden.root / "video_rows.f32"));
  CHECK(all_sound == Read<float>(golden.root / "audio_rows.f32"));

  const auto embedding = Read<std::uint16_t>(golden.root / "embedding.bf16");
  const auto tags = Read<std::uint8_t>(golden.root / "tags.u8");
  h3::DenoiserTelemetry telemetry;
  auto begin = Clock::now();
  const auto session = h3::DenoiserSession::Create(
      inventory,
      {.geometry = *geometry, .evaluations = 4, .text_rows = tags.size()},
      {.layer50 = embedding,
       .tags = tags,
       .references = shapes,
       .condition_rows = rows,
       .audio_condition_rows = sound_rows},
      nullptr, &telemetry, &error);
  if (session == nullptr) {
    return fail();
  }
  const auto positions = Read<double>(golden.root / "layout_position_ids.f64");
  const auto& layout = session->layout();
  CHECK(positions.size() == 3U * layout.rows());
  for (std::size_t i = 0; i < layout.rows() && positions.size() >= 3U * i + 3U;
       ++i) {
    if (layout.positions[i].temporal != positions[3U * i] ||
        layout.positions[i].height != positions[3U * i + 1U] ||
        layout.positions[i].width != positions[3U * i + 2U]) {
      std::cerr << "row " << i << " has another position\n";
      ++failures;
      break;
    }
  }
  std::cout << "Ref2VA transformer: " << layout.rows() << " rows, loaded in "
            << std::chrono::duration<double>(Clock::now() - begin).count()
            << " s\n";
  h3::DenoiserVelocity velocity;
  begin = Clock::now();
  if (!session->Forward(0, noise.video, noise.audio, nullptr, &velocity,
                        &telemetry, &error)) {
    return fail();
  }
  std::vector<float> video(noise.video.size());
  std::vector<float> audio(noise.audio.size());
  if (!h3::PatchifyVideo(velocity.video, 24, frames, height, width, video,
                         &error) ||
      !h3::PackAudio(velocity.audio, 32, sound_frames, audio, &error)) {
    return fail();
  }
  const auto last = [](const std::vector<float>& values, std::size_t count) {
    return std::span(values).last(std::min(values.size(), count));
  };
  const auto check = [&](const std::string& name,
                         const std::vector<float>& actual, std::size_t width) {
    CheckAgainstRelease(golden, name, actual, width, begin);
  };
  check("velocity_video", video, 96);
  check("velocity_audio", audio, 32);
  std::cout << "forward_ms=" << telemetry.forward_ms.front() << " peak_gib="
            << static_cast<double>(telemetry.peak_live_bytes) / (1ULL << 30U)
            << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = std::getenv("GUFO_H3_MODEL_ROOT");
  const char* root = std::getenv("GUFO_H3_REFERENCE_GOLDEN");
  if (model == nullptr || root == nullptr) {
    return 77;
  }
  const std::vector<std::string_view> stages(argv + 1, argv + argc);
  const auto wanted = [&](std::string_view stage) {
    return stages.empty() || std::ranges::find(stages, stage) != stages.end();
  };
  Golden golden;
  golden.root = root;
  std::string error;
  const auto inventory = h3::ModelInventory::Inspect(
      model, GUFO_H3_SOURCE_MANIFEST, {.transformer = h3::Transformer::kRef2va},
      &error);
  if (!inventory || !Prepare(&golden)) {
    std::cerr << error << '\n';
    return 1;
  }
  if (wanted("media")) {
    CheckMedia(golden);
  }
  if (wanted("vision")) {
    CheckPrompt(golden, *inventory, true);
  }
  if (wanted("text")) {
    CheckPrompt(golden, *inventory, false);
  }
  if (wanted("sound")) {
    CheckSound(golden, *inventory);
  }
  if (wanted("visual")) {
    CheckVisual(golden, *inventory);
  }
  if (wanted("encoding")) {
    CheckEncoding(golden, *inventory);
  }
  if (wanted("refine")) {
    CheckRefiner(golden, *inventory);
  }
  if (wanted("forward")) {
    CheckForward(golden, *inventory);
  }
  std::cout << (failures == 0 ? "references match\n" : "references differ\n");
  return failures == 0 ? 0 : 1;
}

#include "src/models/minimax_h3/reference_conditioning.hpp"

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <utility>

#include "src/models/minimax_h3/audio_vae_encoder.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/video_vae.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {
namespace {

struct DecodedReference {
  bool ok{false};
  PreparedReference prepared;
  std::vector<KeyframeVision> visions;
  std::string error;
};

DecodedReference Decode(const Reference& reference, int target_frames,
                        const CancellationToken* cancellation) {
  DecodedReference decoded;
  decoded.ok = PrepareReference(reference, target_frames, cancellation,
                                &decoded.prepared, &decoded.error) &&
               (reference.kind == ReferenceKind::kSound ||
                BuildReferenceVision(reference, decoded.prepared,
                                     &decoded.visions, &decoded.error));
  return decoded;
}

}  // namespace

bool EncodeReferences(const ModelInventory& inventory,
                      std::span<const Reference> references, int target_frames,
                      bool with_latents, const CancellationToken* cancellation,
                      const std::function<void(int)>& done,
                      EncodedReferences* output, std::string* error) {
  *output = {};
  bool videos = false;
  for (const Reference& reference : references) {
    videos = videos || reference.kind == ReferenceKind::kVideo;
  }
  std::unique_ptr<VideoVaeEncoder> visual_encoder;
  std::unique_ptr<AudioVaeEncoder> sound_encoder;
  std::vector<int> video_frames;
  // As the prompt presents them: without soundtracks that turn out to be empty.
  std::vector<Reference> presented(references.begin(), references.end());
  // The next file is decoded while this one is encoded.
  std::future<DecodedReference> next;
  const auto start = [&](std::size_t index) {
    if (index < references.size()) {
      next =
          std::async(std::launch::async, Decode, std::cref(references[index]),
                     target_frames, cancellation);
    }
  };
  start(0);
  for (std::size_t index = 0; index < references.size(); ++index) {
    const Reference& reference = references[index];
    DecodedReference decoded = next.get();
    if (!decoded.ok) {
      if (error != nullptr) {
        *error = std::move(decoded.error);
      }
      return false;
    }
    start(index + 1U);
    for (KeyframeVision& vision : decoded.visions) {
      output->visions.push_back(std::move(vision));
    }
    const PreparedReference& prepared = decoded.prepared;
    if (reference.kind == ReferenceKind::kVideo) {
      video_frames.push_back(prepared.frames);
    }
    if (prepared.sound.empty()) {
      presented[index].audio_stream = -1;
    }
    if (with_latents) {
      ReferenceLatent& latent = output->latents.emplace_back();
      if (reference.kind != ReferenceKind::kSound) {
        const bool still = reference.kind == ReferenceKind::kImage;
        const int frames = still ? 1 : ReferenceVideoFrames(prepared.frames);
        latent.shape = {
            .video_latent_frames = VisualLatentFrames(frames),
            .latent_height = reference.height / kH3VideoVaeSpatialRatio,
            .latent_width = reference.width / kH3VideoVaeSpatialRatio,
            .audio_latent_frames = 0,
            .still = still};
        if (visual_encoder == nullptr) {
          visual_encoder = VideoVaeEncoder::Create(
              inventory, videos, cancellation, nullptr, error);
        }
        const std::span pixels(
            reinterpret_cast<const std::uint8_t*>(prepared.rgb24.data()),
            static_cast<std::size_t>(frames) * reference.height *
                reference.width * 3U);
        if (visual_encoder == nullptr ||
            !EncodeVisualLatent(inventory, *visual_encoder,
                                {.rgb24 = pixels,
                                 .frames = frames,
                                 .height = reference.height,
                                 .width = reference.width},
                                cancellation, &latent.visual, error)) {
          return false;
        }
      }
      if (!prepared.sound.empty()) {
        latent.shape.audio_latent_frames = AudioLatentFrames(
            prepared.sound.size() / kH3AudioVaeStereoChannels);
        if (sound_encoder == nullptr) {
          sound_encoder =
              AudioVaeEncoder::Create(inventory, cancellation, error);
        }
        if (sound_encoder == nullptr ||
            !sound_encoder->Encode(prepared.sound, cancellation, &latent.sound,
                                   error)) {
          return false;
        }
      }
    }
    if (done) {
      done(static_cast<int>(index) + 1);
    }
  }
  return ReferencePieces(presented, video_frames, output->visions,
                         &output->pieces, error);
}

std::vector<std::size_t> ReferenceNoiseElements(
    std::span<const ReferenceLatent> latents) {
  std::vector<std::size_t> elements;
  for (const ReferenceLatent& latent : latents) {
    if (!latent.visual.empty()) {
      elements.push_back(latent.visual.size());
    }
  }
  return elements;
}

bool BuildReferenceRows(std::span<const ReferenceLatent> latents,
                        std::span<const std::vector<float>> noise,
                        std::vector<float>* visual_rows,
                        std::vector<float>* sound_rows, std::string* error) {
  visual_rows->clear();
  sound_rows->clear();
  std::size_t next = 0;
  std::vector<float> mixed;
  for (const ReferenceLatent& latent : latents) {
    sound_rows->insert(sound_rows->end(), latent.sound.begin(),
                       latent.sound.end());
    if (latent.visual.empty()) {
      continue;
    }
    if (next == noise.size()) {
      if (error != nullptr) {
        *error = "MiniMax H3 references do not match their noise";
      }
      return false;
    }
    if (!MixConditionNoise(latent.visual, noise[next++], &mixed, error)) {
      return false;
    }
    const std::size_t offset = visual_rows->size();
    visual_rows->resize(offset + mixed.size());
    if (!PatchifyVideo(mixed, kH3VideoVaeLatentChannels,
                       latent.shape.video_latent_frames,
                       latent.shape.latent_height, latent.shape.latent_width,
                       std::span<float>(*visual_rows).subspan(offset), error)) {
      return false;
    }
  }
  return true;
}

}  // namespace gufo::minimax_h3

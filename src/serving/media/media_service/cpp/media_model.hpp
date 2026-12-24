#ifndef GUFO_SERVING_MEDIA_MEDIA_MODEL_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_MODEL_HPP_

#include <gufo/media_service.h>

#include <cstdint>
#include <memory>

#include "src/ext/audio_generation.hpp"
#include "src/ext/frame_postprocess.hpp"
#include "src/ext/object_generation.hpp"

namespace gufo::server {

/// The runner of a media server, which its Rust service reaches through a
/// GufoMediaModel: it checks requests, keeps what they hold and runs them.
class MediaModel {
public:
  using AudioRunner = ext::experimental::AudioGenerationRunner;
  using FrameRunner = ext::experimental::FramePostprocessRunner;
  using ObjectRunner = ext::experimental::ObjectGenerationRunner;

  explicit MediaModel(std::unique_ptr<AudioRunner> runner);
  explicit MediaModel(std::unique_ptr<FrameRunner> runner);
  explicit MediaModel(std::unique_ptr<ObjectRunner> runner);

  /// Passes what the runner declared at load, and calls that are valid while
  /// this object lives.
  void Pass(GufoMediaModelFn opened, void* out);

private:
  GufoMediaModel Table();

  /// One of these is set, with its capabilities.
  std::unique_ptr<AudioRunner> audio_;
  std::unique_ptr<FrameRunner> frames_;
  std::unique_ptr<ObjectRunner> objects_;
  ext::experimental::AudioGenerationCapabilities audio_capabilities_;
  ext::experimental::FramePostprocessCapabilities frame_capabilities_;
  ext::experimental::ObjectGenerationCapabilities object_capabilities_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_MODEL_HPP_

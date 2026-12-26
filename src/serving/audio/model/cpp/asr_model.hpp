#ifndef GUFO_SERVING_AUDIO_ASR_MODEL_HPP_
#define GUFO_SERVING_AUDIO_ASR_MODEL_HPP_

#include <gufo/audio_model.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include "gufo/ext/asr.hpp"

namespace gufo::server {

struct AsrModelOptions {
  std::filesystem::path model_root;
  /// Explicit model sidecar, such as an audio mmproj GGUF.
  std::filesystem::path projector_path;
  /// Values of the options the selected provider declares for this command.
  ext::ParsedOptions provider_options;
  std::size_t native_context_tokens{1024};
  /// Whether a provider must recognize the model's files.
  bool validate_model{true};
  /// Names a provider for a model none recognizes.
  std::string model_id;
};

/// The provider of the model. Null when there is none, with why in `error` if
/// `options` ask for a valid model.
const ext::AsrProvider* SelectAsrProvider(const AsrModelOptions& options,
                                          std::string* error);

/// Finds the model's provider and loads its runner. Null with why, which may
/// be empty, in `error`.
std::unique_ptr<ext::AsrRunner> OpenAsrRunner(const AsrModelOptions& options,
                                              std::string* error);

/// `runner` as the Rust services call it. The table's `free` gives back only
/// its own reference. Its results are of type ext::TranscriptionResult.
GufoAsrModel AsrModelTable(std::shared_ptr<ext::AsrRunner> runner);

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_ASR_MODEL_HPP_

#include "src/cli/text/text_engine.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)
#include "src/serving/text/inference_backend.hpp"
#endif

namespace gufo::cli {

#if defined(ENGINE_ENABLE_HIP)

bool HasTextEngine() {
  return true;
}

std::unique_ptr<server::TextGenerationBackend> LoadTextEngine(
    const std::string& model_path, std::uint32_t max_context,
    const std::string& vision_model, const PrepareTextRunner& prepare,
    std::string* error) {
  auto backend = std::make_unique<server::InferenceBackend>();
  const bool loaded = backend->load(
      model_path, error, max_context, 1, {}, {}, {}, vision_model, {}, false,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* message) {
        return prepare(provider, options, message);
      });
  if (!loaded)
    return nullptr;
  return backend;
}

#else

bool HasTextEngine() {
  return false;
}

std::unique_ptr<server::TextGenerationBackend> LoadTextEngine(
    const std::string&, std::uint32_t, const std::string&,
    const PrepareTextRunner&, std::string* error) {
  *error = "HIP engine is disabled";
  return nullptr;
}

#endif

}  // namespace gufo::cli

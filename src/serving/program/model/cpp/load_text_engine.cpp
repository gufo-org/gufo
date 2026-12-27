#include "src/serving/program/model/cpp/load_text_engine.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)
#include "src/serving/text/model/cpp/text_model.hpp"
#endif

namespace gufo::cli {

#if defined(ENGINE_ENABLE_HIP)

bool HasTextEngine() {
  return true;
}

TextEngine LoadTextEngine(const std::string& model_path,
                          std::uint32_t max_context,
                          const std::string& vision_model,
                          const PrepareTextRunner& prepare,
                          std::string* error) {
  const auto model = std::make_shared<server::TextModel>();
  const bool loaded = model->load(
      model_path, error, max_context, 1, {}, {}, {}, vision_model, {}, false,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* message) {
        return prepare(provider, options, message);
      });
  if (!loaded)
    return {};
  return {
      .backend = {model, model->backend()},
      .new_chat =
          [model = model.get()](server::DecodedChatRequest request,
                                GufoTextModelChatFacts* facts) {
            return model->NewChat(std::move(request), facts);
          },
      .model_id = model->model_id(),
  };
}

#else

bool HasTextEngine() {
  return false;
}

TextEngine LoadTextEngine(const std::string&, std::uint32_t, const std::string&,
                          const PrepareTextRunner&, std::string* error) {
  *error = "HIP engine is disabled";
  return {};
}

#endif

}  // namespace gufo::cli

#include "src/serving/embed/embedding_serve_launch.hpp"

#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "src/serving/embed/embedding_service.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchEmbeddingServer(ServeLaunchContext& context,
                                                 EmbeddingServeConfig& config) {
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!context.PrepareServerOptions("embedding"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for embedding server\n";
    return ServeResult{.exit_code = 2};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  const auto& names = config.served_model_names;
  ModelLoadLog load_log("embedding_gemma2", config.model);
  std::map<std::string, std::string> prompts;
  std::string prompts_error;
  if (!LoadSentenceTransformerPrompts(config.model, &prompts, &prompts_error)) {
    std::cerr << "Error: " << prompts_error << '\n';
    return ServeResult{.exit_code = 1};
  }
  try {
    context.services().embeddings =
        std::make_shared<EmbeddingService>(EmbeddingServiceOptions{
            .model_root = config.model,
            .provider_options = std::move(*provider_options),
            .validate_model = true,
            .model_id = names.empty() ? "embeddinggemma-2" : names.front(),
            .model_aliases = ModelAliases(names),
            .prompts = std::move(prompts),
            .default_prompt_name = config.default_prompt_name,
            .runner = {},
        });
  } catch (const std::exception& error) {
    std::cerr << "Error loading EmbeddingGemma 2: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (!context.services().embeddings->ready()) {
    std::cerr << "Error enabling EmbeddingGemma 2 service: "
              << context.services().embeddings->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete(
      "model=" + context.services().embeddings->model_id() +
      " context_tokens=" + std::to_string(EmbeddingService::kMaxInputTokens));
  return std::nullopt;
}

}  // namespace gufo::server

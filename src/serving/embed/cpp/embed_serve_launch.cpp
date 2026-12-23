// The C++ side of a launch the gufo-embed crate runs: it opens the model's
// runner and puts the started service into the context.
#include "src/serving/embed/cpp/embed_serve_launch.hpp"

#include <gufo/embed.h>

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

namespace gufo::server {
namespace {

/// Runs the launch of `Service`. `open(model, provider options, error)`
/// loads the runner, and `name(runner)` is the runner's own model name.
template<typename Service, typename Runner, typename Open, typename Name>
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  GufoEmbedLaunch launch,
                                  const std::filesystem::path& model,
                                  const std::vector<std::string>& names,
                                  std::shared_ptr<Service>* started, Open open,
                                  Name name) {
  struct State {
    Open open;
    Name name;
    // Declared first: a failed launch logs event=load_failed, then unloads.
    std::unique_ptr<Runner> runner;
    ServeHost host;
  } state{std::move(open), std::move(name), nullptr, ServeHost(context)};
  const std::string model_bytes = ServePathBytes(model);
  std::vector<GufoServeBytes> name_bytes;
  for (const auto& served : names)
    name_bytes.push_back(ServeBytes(served));
  launch.model = ServeBytes(model_bytes);
  launch.served_model_names = name_bytes.data();
  launch.served_model_name_count = name_bytes.size();
  launch.open_context = &state;
  launch.open = [](void* open_context, GufoServeBytes model,
                   GufoServeWriteFn write,
                   void* write_context) noexcept -> GufoEmbedOpen {
    auto& state = *static_cast<State*>(open_context);
    return state.host.failure.Guard(GUFO_EMBED_REFUSED, [&] {
      std::string text;
      auto opened = GUFO_EMBED_REFUSED;
      try {
        state.runner = state.open(ServePathOf(model),
                                  state.host.TakeProviderOptions(), &text);
        if (state.runner) {
          text = state.name(*state.runner);
          opened = GUFO_EMBED_OPENED;
        }
      } catch (const std::exception& error) {
        text = error.what();
        opened = GUFO_EMBED_THREW;
      }
      const auto bytes = ServeBytes(text);
      write(write_context, bytes.data, bytes.len);
      return opened;
    });
  };
  const GufoServeHost host = state.host.host();
  GufoEmbedService* service = nullptr;
  const auto exit_code = gufo_embed_launch(&host, &launch, &service);
  if (service == nullptr) {
    state.host.Rethrow();
    if (exit_code < 0)
      throw std::logic_error("Rust serve launch failed internally");
    return ServeResult{.exit_code = exit_code};
  }
  EmbedServiceHandle handle(service);
  state.host.Rethrow();
  *started =
      std::make_shared<Service>(std::move(handle), std::move(state.runner));
  return std::nullopt;
}

}  // namespace

std::optional<ServeResult> LaunchEmbeddingServer(ServeLaunchContext& context,
                                                 EmbeddingServeConfig& config) {
  GufoEmbedLaunch launch{};
  launch.capability = GUFO_EMBED_EMBEDDING;
  launch.default_prompt_name = ServeBytes(config.default_prompt_name);
  return Launch<EmbeddingService, ext::EmbeddingRunner>(
      context, launch, config.model, config.served_model_names,
      &context.services().embeddings,
      [&](std::filesystem::path model, ext::ParsedOptions options,
          std::string* error) {
        EmbeddingServiceOptions service;
        service.model_root = std::move(model);
        service.provider_options = std::move(options);
        service.model_id = PrimaryModelName(config.served_model_names);
        return OpenEmbeddingRunner(std::move(service), error);
      },
      [](const ext::EmbeddingRunner&) { return std::string(); });
}

std::optional<ServeResult> LaunchRerankServer(ServeLaunchContext& context,
                                              RerankServeConfig& config) {
  GufoEmbedLaunch launch{};
  launch.capability = GUFO_EMBED_RERANK;
  return Launch<RerankService, ext::RerankRunner>(
      context, launch, config.model, config.served_model_names,
      &context.services().rerank,
      [](std::filesystem::path model, ext::ParsedOptions options,
         std::string* error) {
        RerankServiceOptions service;
        service.model_root = std::move(model);
        service.provider_options = std::move(options);
        return OpenRerankRunner(std::move(service), error);
      },
      [](const ext::RerankRunner& runner) { return runner.ModelId(); });
}

}  // namespace gufo::server

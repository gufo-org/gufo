#include "src/cli/text/text_model.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/cli/cli_host.hpp"
#include "src/cli/text/text_engine.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/speculative_settings.hpp"

namespace gufo::cli {
namespace {

using Model = GufoCliTextModel;
using Result = GufoCliTextResultFn;

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

/// Gives `result` a text, after what the model printed.
void Give(void* context, Result result, std::string_view text) {
  FlushOutput();
  result(context, Bytes(text));
}

/// Runs `call`; false after giving `result` what it threw.
template<typename Call>
bool Try(void* context, Result result, const Call& call) {
  try {
    call();
    return true;
  } catch (const std::exception& exception) {
    Give(context, result, exception.what());
    return false;
  }
}

template<typename Options>
Model* Create(GufoCliRegistry* registry, std::string command, Options options,
              std::vector<std::string> provider_tokens, void* context,
              Result result) {
  std::unique_ptr<Model> model(new Model{
      .provider_options = {registry->registry, std::move(command)},
      .options = std::move(options),
  });
  model->provider_options.SetTokens(std::move(provider_tokens));
  try {
    model->provider_options.Parse();
    const auto& sampling = std::get<Options>(model->options).sampling;
    sampling.Validate();
    if (std::is_same_v<Options, ext::TextBenchOptions> && sampling.seed < 0)
      throw std::invalid_argument("benchmark seed must be non-negative");
  } catch (const std::invalid_argument& exception) {
    Give(context, result, exception.what());
    return nullptr;
  }
  return model.release();
}

Model* CreateText(GufoCliRegistry* registry, GufoCliBytes command,
                  const GufoCliTextRequest* request, void* context,
                  Result result) noexcept {
  return Create(
      registry, std::string(View(command)), PromptOptionsOf(*request),
      Strings(request->provider_options, request->provider_option_count),
      context, result);
}

Model* CreateBench(GufoCliRegistry* registry,
                   const GufoCliBenchRequest* request,
                   GufoCliTextWorkload* workload, void* context,
                   Result result) noexcept {
  auto* model =
      Create(registry, "bench", BenchOptionsOf(*request),
             Strings(request->provider_options, request->provider_option_count),
             context, result);
  if (model != nullptr) {
    const auto& options = std::get<ext::TextBenchOptions>(model->options);
    *workload = {
        .prompts = options.n_prompts.data(),
        .prompt_count = options.n_prompts.size(),
        .generations = options.n_gens.data(),
        .generation_count = options.n_gens.size(),
        .depths = options.n_depths.data(),
        .depth_count = options.n_depths.size(),
        .repetitions = options.repetitions,
        .prefill_unit = sched::kPrefillUnitTokens,
    };
  }
  return model;
}

const std::string& ModelPath(const Model& model) {
  return std::visit(
      [](const auto& options) -> const std::string& {
        return options.model_path;
      },
      model.options);
}

bool HasDriver(const Model& model) {
  const auto& command = model.provider_options.command();
  if (command == "bench")
    return model.provider->bench_driver != nullptr;
  return (command == "chat" ? model.provider->chat_driver
                            : model.provider->prompt_driver) != nullptr;
}

bool Open(Model* model, GufoCliTextProvider* provider, void* context,
          Result result) noexcept {
  model->load_start = std::chrono::steady_clock::now();
  // A model directory belongs to the provider whose probe claims it.
  const bool directory =
      ext::ProbeModelDirectory(ModelPath(*model), &model->provider);
  if (!directory) {
    std::string error;
    model->reader = core::GgufReader::OpenFile(ModelPath(*model), &error,
                                               {.allow_unsized_tensors = true});
    if (!model->reader) {
      Give(context, result, error);
      return false;
    }
    model->provider = ext::ProbeTextProvider(*model->reader);
    if (model->provider == nullptr &&
        model->reader->FirstUnsizedTensor() != nullptr) {
      Give(context, result, model->reader->UnsizedTensorError());
      return false;
    }
  }
  *provider = {.directory = directory};
  if (model->provider != nullptr) {
    provider->known = true;
    provider->id = Bytes(model->provider->id);
    provider->has_runner = model->provider->create != nullptr;
    provider->has_driver = HasDriver(*model);
    provider->measures_concurrency = model->provider->bench_concurrency;
  }
  return true;
}

// The provider's own `driver` reads the draft model from the command line, so
// it needs one; a runner may carry its draft.
template<typename Options>
void PrepareOptions(const Model& model, bool driver, Options* options) {
  constexpr bool kBench = std::is_same_v<Options, ext::TextBenchOptions>;
  options->provider_options = model.provider_options.Select(model.provider->id);
  // A checkpoint with its own MTP block drafts from itself, as under
  // `gufo serve`. Adapted requests on the runner take the same default.
  if (model.reader && (driver || options->lora.Requested()))
    options->mtp_model_path = server::DefaultMtpModelPath(
        options->speculative_backend, *model.reader, options->model_path,
        options->mtp_model_path);
  if (driver) {
    // Model-specific drivers use an empty backend for autoregression.
    if (options->speculative_backend == "off")
      options->speculative_backend.clear();
    server::RequireDraftModel(
        options->speculative_backend, options->mtp_model_path,
        options->dflash_model_path, options->dspark_model_path);
    // The model's own driver sizes its context and never reads --context.
    if (!kBench && options->max_context != 0)
      throw std::invalid_argument("--context is not supported for " +
                                  model.provider->id +
                                  " models in prompt or chat");
  }
  // A benchmark's runner resolves them when it loads.
  if (driver || !kBench) {
    const auto settings = server::ResolveSpeculativeSettings(
        *model.provider, options->speculative_backend, {});
    options->draft_tokens = settings.max_draft_tokens;
    options->min_draft_tokens = settings.min_draft_tokens;
    options->draft_policy = settings.draft_policy;
  }
}

// The provider's recommended sampling defaults under the explicit
// command-line settings, with the thinking mode `--think` selects.
void ResolveSampling(const Model& model, ext::TextPromptOptions* options) {
  if (model.provider->sampling_defaults == nullptr)
    return;
  options->sampling = sampling::ResolveTextSampling(
      model.provider->sampling_defaults(*model.reader),
      options->thinking_mode(), options->sampling, options->sampling_supplied);
  options->sampling.Validate();
}

std::int32_t Prepare(Model* model, GufoCliBytes backend, bool driver,
                     GufoCliBytes prompt, void* context,
                     Result result) noexcept {
  try {
    std::visit(
        [&](auto& options) {
          options.speculative_backend = View(backend);
          PrepareOptions(*model, driver, &options);
        },
        model->options);
  } catch (const std::invalid_argument& exception) {
    Give(context, result, exception.what());
    return 2;
  }
  auto* text = std::get_if<ext::TextPromptOptions>(&model->options);
  if (text == nullptr)
    return 0;
  text->prompt_text = View(prompt);
  if (!model->reader || !(driver || text->lora.Requested()))
    return 0;
  try {
    ResolveSampling(*model, text);
  } catch (const std::invalid_argument& exception) {
    Give(context, result,
         std::string("invalid model sampling defaults: ") + exception.what());
    return 1;
  }
  return 0;
}

std::int32_t Drive(Model* model) noexcept {
  const auto& provider = *model->provider;
  int code = 0;
  if (const auto* bench = std::get_if<ext::TextBenchOptions>(&model->options)) {
    code = provider.bench_driver(*bench, model->reader, model->load_start);
  } else {
    const auto driver = model->provider_options.command() == "chat"
                            ? provider.chat_driver
                            : provider.prompt_driver;
    code = driver(std::get<ext::TextPromptOptions>(model->options),
                  *model->reader, model->load_start);
  }
  FlushOutput();
  return code;
}

bool HasEngine() noexcept {
  return HasTextEngine();
}

// The runner's options as `gufo serve` would complete them: the selected
// provider options and the command line's speculative backend and draft model,
// with the provider's draft settings.
template<typename Options>
bool PrepareRunner(const Options& command, const ext::TextProvider& provider,
                   ext::TextRunnerOptions* options, std::string* error) {
  try {
    options->lora = command.lora;
    options->provider_options = command.provider_options;
    options->speculative = server::SpeculativeConfigFor(
        command.speculative_backend, command.mtp_model_path,
        command.dflash_model_path, command.dspark_model_path);
    server::ApplySpeculativeSettings(
        server::ResolveSpeculativeSettings(provider,
                                           command.speculative_backend, {}),
        &options->speculative);
    return true;
  } catch (const std::invalid_argument& exception) {
    if (error != nullptr)
      *error = exception.what();
    return false;
  }
}

std::optional<ReasoningEffort> ParseReasoningEffort(std::string_view value) {
  if (value == "minimal")
    return ReasoningEffort::kMinimal;
  if (value == "low")
    return ReasoningEffort::kLow;
  if (value == "medium")
    return ReasoningEffort::kMedium;
  if (value == "high")
    return ReasoningEffort::kHigh;
  if (value == "xhigh")
    return ReasoningEffort::kXHigh;
  if (value == "max")
    return ReasoningEffort::kMax;
  return std::nullopt;
}

// Automatic choices stay unset, so the model supplies its defaults.
void Begin(const ext::TextPromptOptions& options,
           ext::ChatRequest* conversation) {
  auto& reasoning = conversation->reasoning;
  reasoning.enabled = options.thinking_mode();
  reasoning.effort = ParseReasoningEffort(options.reasoning_effort);
  if (options.preserve_thinking != "auto")
    reasoning.preserve_thinking = options.preserve_thinking == "on";
  conversation->add_vision_id = options.add_vision_id;
}

std::int32_t Load(Model* model, void* context, Result result) noexcept {
  std::string error;
  std::string vision_model;
  if (const auto* text = std::get_if<ext::TextPromptOptions>(&model->options)) {
    vision_model = text->vision_model_path;
    Begin(*text, &model->conversation);
  }
  const bool ended = Try(context, result, [&] {
    model->backend = std::visit(
        [&](const auto& command) {
          // The engine's informational log lines are for servers.
          if (!command.verbose)
            server::Logger::SetLevel(server::LogLevel::kWarn);
          return LoadTextEngine(
              command.model_path, command.max_context, vision_model,
              [&](const ext::TextProvider& provider,
                  ext::TextRunnerOptions* options, std::string* message) {
                return PrepareRunner(command, provider, options, message);
              },
              &error);
        },
        model->options);
    Give(context, result, model->backend ? model->backend->model_id() : error);
  });
  return !ended ? 2 : model->backend ? 0 : 1;
}

void AttachImages(const std::vector<std::string>& paths,
                  ext::ChatMessage* message) {
  for (const auto& path : paths) {
    std::string error;
    const auto image = platform::ReadOnlyMappedFile::Open(
        std::filesystem::path(std::u8string(path.begin(), path.end())), &error);
    if (!image.valid())
      throw std::runtime_error("Failed to read image '" + path + "': " + error);
    auto bytes = std::make_shared<const std::vector<std::uint8_t>>(
        image.data(), image.data() + image.size());
    message->images.push_back(
        {0, std::move(bytes), ext::ChatMessage::ImageDetail::kAuto});
  }
}

bool Message(Model* model, std::int32_t role, GufoCliBytes content,
             GufoCliBytes thought, bool with_images, void* context,
             Result result) noexcept {
  return Try(context, result, [&] {
    auto& message = model->conversation.messages.emplace_back(
        static_cast<ext::ChatRole>(role), std::string(View(content)),
        std::string(), std::string(View(thought)));
    if (with_images)
      AttachImages(std::get<ext::TextPromptOptions>(model->options).image_paths,
                   &message);
  });
}

server::TextGenerationBackend::TokenCallback Printer(void* context,
                                                     Result on_text) {
  return [context, on_text](const server::TokenPiece& piece) {
    Give(context, on_text, piece.text);
    return true;
  };
}

void SetAnswer(const Model& model, GufoCliTextAnswer* answer) {
  const auto& result = model.result;
  *answer = {
      .prompt_tokens = result.prompt_tokens,
      .cached_prompt_tokens = result.cached_prompt_tokens,
      .completion_tokens = result.completion_tokens,
      .prefill_ms = result.prefill_ms,
      .decode_ms = result.decode_ms,
      .draft_rounds = result.draft_rounds,
      .draft_tokens = result.draft_tokens,
      .draft_accepted_tokens = result.draft_accepted_tokens,
      .lookup_tokens = result.lookup_tokens,
      .lookup_accepted_tokens = result.lookup_accepted_tokens,
      .text = Bytes(result.text),
      .reasoning_open = Bytes(model.markup.open),
      .reasoning_close = Bytes(model.markup.close),
  };
}

bool Chat(Model* model, bool streamed, GufoCliTextAnswer* answer, void* context,
          Result on_text, Result result) noexcept {
  return Try(context, result, [&] {
    const auto& options = std::get<ext::TextPromptOptions>(model->options);
    auto& backend = *model->backend;
    if (streamed) {
      // Without streaming the scheduler hands Wait no pieces to print.
      const auto pending =
          backend.start_chat(model->conversation, options.max_tokens,
                             options.sampling, {}, /*stream_output=*/true);
      model->result = pending->Wait(Printer(context, on_text));
      model->markup = pending->ReasoningDelimiters();
    } else {
      model->result =
          backend.chat(model->conversation, options.max_tokens,
                       options.sampling, {}, Printer(context, on_text));
    }
    SetAnswer(*model, answer);
  });
}

bool Complete(Model* model, GufoCliBytes prompt, GufoCliTextAnswer* answer,
              void* context, Result on_text, Result result) noexcept {
  return Try(context, result, [&] {
    const auto& options = std::get<ext::TextPromptOptions>(model->options);
    model->result = model->backend->complete(View(prompt), options.max_tokens,
                                             options.sampling, {},
                                             Printer(context, on_text));
    SetAnswer(*model, answer);
  });
}

bool Measure(Model* model, GufoCliBytes prompt, std::size_t tokens, bool reuse,
             bool capture, GufoCliTextAnswer* answer, void* context,
             Result result) noexcept {
  return Try(context, result, [&] {
    const auto& options = std::get<ext::TextBenchOptions>(model->options);
    model->result =
        MeasureRun(*model->backend, View(prompt), tokens, options.sampling,
                   {.reuse = reuse, .capture = capture});
    SetAnswer(*model, answer);
  });
}

bool CountTokens(Model* model, GufoCliBytes text, std::size_t* count,
                 void* context, Result result) noexcept {
  return Try(context, result,
             [&] { *count = model->backend->count_tokens(View(text)); });
}

void Free(Model* model) noexcept {
  delete model;
  FlushOutput();
}

void NativeText(GufoCliBytes text, void* context, Result result) noexcept {
  Give(context, result, Native(text));
}

}  // namespace

server::TextGenerationBackend::Result MeasureRun(
    server::TextGenerationBackend& backend, std::string_view prompt,
    std::size_t tokens, const sampling::SamplingConfig& sampling,
    RunCache cache) {
  return backend
      .start_complete(prompt, tokens, sampling, {}, /*stream_output=*/false,
                      /*ignore_eos=*/true, "bench", {}, false,
                      /*cache_prompt=*/cache.reuse, /*cache_persist=*/false,
                      /*cache_capture=*/cache.capture)
      ->Wait();
}

// Exceptions the commands never caught escape as before: noexcept turns them
// into std::terminate.
const GufoCliTextHost kTextHost = {
    .create_text = CreateText,
    .create_bench = CreateBench,
    .open = Open,
    .prepare = Prepare,
    .drive = Drive,
    .has_engine = HasEngine,
    .load = Load,
    .message = Message,
    .chat = Chat,
    .complete = Complete,
    .measure = Measure,
    .count_tokens = CountTokens,
    .free = Free,
    .native = NativeText,
};

}  // namespace gufo::cli

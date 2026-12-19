#include "src/cli/cli_host.hpp"

#include <charconv>
#include <cstdio>
#include <iostream>
#include <span>
#include <system_error>
#include <utility>

#include "src/cli/provider_options.hpp"
#include "src/ext/image.hpp"

namespace gufo::cli {
namespace {

std::vector<std::size_t> Sizes(const GufoCliSizes& sizes) {
  if (sizes.count == 0)
    return {};
  const std::span values(sizes.values, sizes.count);
  return {values.begin(), values.end()};
}

}  // namespace

GufoCliRegistry* OpenRegistry() noexcept {
  auto* registry = new GufoCliRegistry;
  ext::RegisterBuiltExtensions(registry->registry);
  FlushOutput();
  return registry;
}

void CloseRegistry(GufoCliRegistry* registry) noexcept {
  delete registry;
  FlushOutput();
}

void ListProviderOptions(GufoCliRegistry* registry, GufoCliBytes command,
                         void* context, GufoCliProviderOptionFn add) noexcept {
  const std::string name(View(command));
  // The capability each command's ProviderOptions named.
  using ext::Capability;
  auto capability = Capability::kSpeechRecognition;
  if (name == "decide" || name == "serve decision")
    capability = Capability::kDecision;
  else if (name == "serve" || name == "prompt" || name == "chat" ||
           name == "bench")
    capability = Capability::kTextGeneration;
  else if (name == "serve rerank")
    capability = Capability::kRerank;
  else if (name == "serve embedding")
    capability = Capability::kEmbeddings;
  else if (name == ext::kImageServeCommand)
    capability = Capability::kImageGeneration;
  else if (name == "serve tts")
    capability = Capability::kSpeechSynthesis;
  else if (name == "serve audio-generation")
    capability = Capability::kAudioGeneration;
  else if (name == "serve frame-postprocess")
    capability = Capability::kFramePostprocess;
  else if (name == "serve object-generation")
    capability = Capability::kObjectGeneration;
  const ProviderOptions declared(registry->registry, name, capability);
  for (const auto& option : declared.Describe()) {
    const auto bytes = [](const std::string& text) {
      return GufoCliBytes{reinterpret_cast<const std::uint8_t*>(text.data()),
                          text.size()};
    };
    const GufoCliProviderOption described{
        .name = bytes(option.name),
        .boolean = option.boolean,
        .value_hint = bytes(option.value_hint),
        .description = bytes(option.description),
    };
    add(context, &described);
  }
}

bool ParseFloat(GufoCliBytes text, float* value) noexcept {
  try {
    const std::string native = Native(text);
    std::size_t end = 0;
    const float parsed = std::stof(native, &end);
    if (end != native.size())
      return false;
    *value = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseFloatChars(GufoCliBytes text, float* value) noexcept {
  try {
    const std::string native = Native(text);
    float parsed = 0;
    const auto [end, error] =
        std::from_chars(native.data(), native.data() + native.size(), parsed);
    if (error != std::errc{} || end != native.data() + native.size())
      return false;
    *value = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

void FlushOutput() {
  std::cout.flush();
  std::cerr.flush();
  std::fflush(stdout);
  std::fflush(stderr);
}

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

std::filesystem::path PathOf(GufoCliBytes bytes) {
  const auto text = View(bytes);
  return std::filesystem::path(std::u8string(
      reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

std::string Native(GufoCliBytes bytes) {
  return PathOf(bytes).string();
}

std::vector<std::string> Strings(const GufoCliBytes* items, std::size_t count) {
  std::vector<std::string> strings;
  if (count == 0)
    return strings;
  strings.reserve(count);
  for (const auto& item : std::span(items, count))
    strings.push_back(Native(item));
  return strings;
}

void Set(const GufoCliFloat& option, float* target) {
  if (option.set)
    *target = option.value;
}

void Set(const GufoCliString& option, std::string* target) {
  if (option.set)
    *target = Native(option.value);
}

void Set(const GufoCliString& option, std::filesystem::path* target) {
  if (option.set)
    *target = PathOf(option.value);
}

ext::TextLoraOptions TextLoraOf(const GufoCliLora& options) {
  ext::TextLoraOptions result;
  result.init_without_apply = options.init_without_apply;
  for (std::size_t i = 0; i < options.count; ++i)
    result.files.push_back(
        {Native(options.files[i].path), options.files[i].scale,
         static_cast<ext::TextAdapterKind>(options.files[i].kind)});
  return result;
}

void SetSampling(const GufoCliSampling& options,
                 sampling::SamplingConfig* config,
                 sampling::SamplingOverrides* supplied) {
  Set(options.temperature, &config->temperature);
  Set(options.top_k, &config->top_k);
  Set(options.top_p, &config->top_p);
  Set(options.min_p, &config->min_p);
  Set(options.min_keep, &config->min_keep);
  Set(options.seed, &config->seed);
  Set(options.repeat_penalty, &config->repeat_penalty);
  Set(options.repeat_last_n, &config->repeat_last_n);
  Set(options.frequency_penalty, &config->frequency_penalty);
  Set(options.presence_penalty, &config->presence_penalty);
  *supplied = {
      options.temperature.set,
      options.top_k.set,
      options.top_p.set,
      options.min_p.set,
      options.min_keep.set,
      options.seed.set,
      options.repeat_penalty.set,
      options.repeat_last_n.set,
      options.frequency_penalty.set,
      options.presence_penalty.set,
  };
}

namespace {

// The draft options both commands share; the deprecated values are kept as
// the C++ parser stored them.
template<typename Line, typename Options>
void SetDraft(const GufoCliDraft& draft, Line* line, Options* options) {
  line->speculative_given = draft.speculative.set;
  Set(draft.speculative, &options->speculative_backend);
  // The dispatcher encodes both "none" and "off" as a present, empty
  // backend. Runners need to distinguish that from an omitted option.
  if (line->speculative_given && options->speculative_backend.empty())
    options->speculative_backend = "off";
  options->mtp_model_path = Native(draft.mtp_model);
  options->dflash_model_path = Native(draft.dflash_model);
  options->dspark_model_path = Native(draft.dspark_model);
  line->draft_policy_given = draft.draft_policy.set;
  Set(draft.draft_policy, &options->draft_policy);
  line->draft_tokens_given = draft.draft_tokens.set;
  Set(draft.draft_tokens, &options->draft_tokens);
  line->min_draft_tokens_given = draft.min_draft_tokens.set;
  Set(draft.min_draft_tokens, &options->min_draft_tokens);
}

}  // namespace

TextCommandLine TextCommandLineOf(const GufoCliTextRequest& request) {
  TextCommandLine line;
  auto& options = line.options;
  options.model_path = Native(request.model);
  Set(request.max_context, &options.max_context);
  options.lora = TextLoraOf(request.lora);
  options.vision_model_path = Native(request.mmproj);
  options.image_paths = Strings(request.images, request.image_count);
  options.add_vision_id = request.add_vision_id;
  options.prompt_text = Native(request.prompt);
  options.prompt_file = Native(request.file);
  options.system_prompt = Native(request.system);
  Set(request.max_tokens, &options.max_tokens);
  SetSampling(request.sampling, &options.sampling, &options.sampling_supplied);
  Set(request.think, &options.reasoning_mode);
  Set(request.reasoning_effort, &options.reasoning_effort);
  Set(request.preserve_thinking, &options.preserve_thinking);
  if (request.raw)
    options.use_chat_template = false;
  if (request.no_display_prompt)
    options.display_prompt = false;
  SetDraft(request.draft, &line, &options);
  options.verbose = request.verbose;
  options.force_cpu = request.cpu;
  line.provider_tokens =
      Strings(request.provider_options, request.provider_option_count);
  return line;
}

BenchCommandLine BenchCommandLineOf(const GufoCliBenchRequest& request) {
  BenchCommandLine line;
  auto& options = line.options;
  options.model_path = Native(request.model);
  options.lora = TextLoraOf(request.lora);
  line.n_prompt_given = request.n_prompt.set;
  if (request.n_prompt.set)
    options.n_prompts = Sizes(request.n_prompt);
  line.n_gen_given = request.n_gen.set;
  if (request.n_gen.set)
    options.n_gens = Sizes(request.n_gen);
  if (request.n_depth.set)
    options.n_depths = Sizes(request.n_depth);
  if (request.concurrency.set)
    options.concurrency = Sizes(request.concurrency);
  Set(request.repetitions, &options.repetitions);
  Set(request.validate_prefill, &options.validate_prefill_tokens);
  SetDraft(request.draft, &line, &options);
  sampling::SamplingOverrides supplied;
  SetSampling(request.sampling, &options.sampling, &supplied);
  options.enable_yarn = request.enable_yarn;
  options.verbose = request.verbose;
  line.provider_tokens =
      Strings(request.provider_options, request.provider_option_count);
  return line;
}

}  // namespace gufo::cli

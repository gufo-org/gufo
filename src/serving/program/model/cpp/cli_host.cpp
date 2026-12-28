#include "src/serving/program/model/cpp/cli_host.hpp"

#include <cstdio>
#include <iostream>
#include <span>
#include <utility>

#include "src/ext/image.hpp"
#include "src/serving/program/model/cpp/provider_options.hpp"

namespace gufo::cli {
namespace {

void Set(const GufoCliSizes& option, std::vector<std::size_t>* target) {
  if (!option.set)
    return;
  const std::span values(option.values, option.count);
  target->assign(values.begin(), values.end());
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
  ReportProviderOptions(registry->registry, View(command), context, add);
}

void FlushOutput() {
  std::cout.flush();
  std::cerr.flush();
  std::fflush(stdout);
  std::fflush(stderr);
}

namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

void Give(const GufoCliOut& out, std::string_view text) {
  FlushOutput();
  out.text(out.out, Bytes(text));
}

bool Fail(const GufoCliOut& out, std::int32_t status,
          std::string_view message) {
  FlushOutput();
  out.failed(out.out, status, Bytes(message));
  return false;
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

std::vector<ext::VideoLora> VideoLorasOf(const GufoCliLoraFile* files,
                                         std::size_t count) {
  std::vector<ext::VideoLora> loras;
  loras.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    loras.push_back({PathOf(files[i].path), files[i].scale});
  return loras;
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

template<typename Options>
void SetDraft(const GufoCliDraft& draft, Options* options) {
  options->mtp_model_path = Native(draft.mtp_model);
  options->dflash_model_path = Native(draft.dflash_model);
  options->dspark_model_path = Native(draft.dspark_model);
}

}  // namespace

ext::TextPromptOptions PromptOptionsOf(const GufoCliTextRequest& request) {
  ext::TextPromptOptions options;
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
  options.use_chat_template = !request.raw;
  options.display_prompt = !request.no_display_prompt;
  SetDraft(request.draft, &options);
  options.verbose = request.verbose;
  options.force_cpu = request.cpu;
  return options;
}

ext::TextBenchOptions BenchOptionsOf(const GufoCliBenchRequest& request) {
  ext::TextBenchOptions options;
  options.model_path = Native(request.model);
  options.lora = TextLoraOf(request.lora);
  Set(request.n_prompt, &options.n_prompts);
  Set(request.n_gen, &options.n_gens);
  Set(request.n_depth, &options.n_depths);
  Set(request.concurrency, &options.concurrency);
  Set(request.repetitions, &options.repetitions);
  Set(request.validate_prefill, &options.validate_prefill_tokens);
  SetDraft(request.draft, &options);
  sampling::SamplingOverrides supplied;
  SetSampling(request.sampling, &options.sampling, &supplied);
  options.enable_yarn = request.enable_yarn;
  options.verbose = request.verbose;
  return options;
}

}  // namespace gufo::cli

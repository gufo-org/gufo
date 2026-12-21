#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/text/chat_template.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/runner.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "src/runtime/speculative/speculative_verifier.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "tests/models/qwen27b/sampling_cases.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using TokenId = gufo::tokenization::TokenId;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

bool LoadBackend(
    gufo::server::InferenceBackend& backend,
    std::shared_ptr<const gufo::hip::QwenGpuModel> model, std::string* error,
    std::uint32_t max_context = 0, std::size_t session_count = 1,
    // Zero keeps the scheduler's prompt unit.
    std::size_t prefill_unit_tokens = 0,
    gufo::server::TextSchedulerPolicy scheduler_policy = {},
    gufo::server::TextSpeculativeConfig speculative_config = {},
    gufo::server::TextDiskCacheConfig disk_cache_config = {},
    gufo::server::TextRunnerRamCacheOptions ram_cache_config = {}) {
  if (model == nullptr) {
    if (error)
      *error = "Qwen GPU model must not be null";
    return false;
  }
  if (max_context == 0)
    max_context = model->GetConfig().context_length;
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    if (error)
      *error = "HTTP context exceeds the loaded Qwen model context";
    return false;
  }
  if (speculative_config.backend ==
      gufo::server::TextSpeculativeBackend::kMtp) {
    if (error)
      *error = "Flash-Next MTP HTTP decoding requires --mtp-model";
    return false;
  }
  if (speculative_config.backend ==
          gufo::server::TextSpeculativeBackend::kDFlash &&
      speculative_config.min_draft_tokens != 1) {
    if (error)
      *error = "DFlash min-draft-tokens error";
    return false;
  }
  // The same DFlash setup as CreateQwenTextRunner's path-based overload, over
  // the target model this test already holds.
  std::shared_ptr<const gufo::hip::QwenDFlashGpuModel> dflash_model;
  gufo::speculative::SpeculativeOptions spec_opts;
  if (speculative_config.backend ==
      gufo::server::TextSpeculativeBackend::kDFlash) {
    std::string err;
    std::shared_ptr<const gufo::core::GgufReader> dflash_reader(
        gufo::core::GgufReader::OpenFile(speculative_config.draft_model_path,
                                         &err));
    if (dflash_reader != nullptr)
      dflash_model =
          gufo::hip::QwenDFlashGpuModel::Create(dflash_reader, model, &err);
    if (!dflash_model) {
      if (error)
        *error = "Failed to open DFlash model: " + err;
      return false;
    }
    spec_opts.max_draft_tokens = speculative_config.max_draft_tokens;
    spec_opts.min_draft_tokens = speculative_config.min_draft_tokens;
    spec_opts.initial_draft_tokens = speculative_config.max_draft_tokens;
    spec_opts.use_batched_verification = true;
    spec_opts.retain_frontier_logits = true;
    spec_opts.enable_adaptive_draft_length = false;
  }
  const auto dflash_policy =
      speculative_config.dflash_policy ==
              gufo::server::TextDFlashDraftPolicy::kFixed
          ? gufo::speculative::DFlashDraftPolicy::kFixed
          : gufo::speculative::DFlashDraftPolicy::kAdaptive;
  auto runner = gufo::models::qwen::CreateQwenTextRunner(
      model, max_context, dflash_model, spec_opts, dflash_policy,
      disk_cache_config.model_artifact_fingerprint,
      disk_cache_config.draft_model_artifact_fingerprint);
  if (prefill_unit_tokens != 0)
    scheduler_policy.prefill_unit_tokens = prefill_unit_tokens;
  return backend.load(std::move(runner), error, session_count, scheduler_policy,
                      disk_cache_config, ram_cache_config);
}

std::vector<TokenId> GenerateDirect(gufo::hip::QwenGpuExecutor& executor,
                                    std::span<const TokenId> prompt_tokens,
                                    std::size_t max_tokens) {
  gufo::models::GenerationOptions options;
  options.max_new_tokens = max_tokens;
  options.sampling.temperature = 0.0F;
  return executor.Generate(prompt_tokens, options);
}

void ExpectStableGpuMemory(std::size_t before, std::size_t after) {
  constexpr std::size_t tolerance = 16ULL * 1024ULL * 1024ULL;
  Expect(after + tolerance >= before,
         "request cleanup leaked more than 16 MiB of GPU memory");
}

void CheckLogprobs(const std::shared_ptr<const gufo::hip::QwenGpuModel>& model,
                   const char* draft_path) {
  std::string error;
  auto reference = gufo::hip::QwenGpuExecutor::Create(model, &error, 256);
  Expect(reference != nullptr, error);
  const std::string prompt =
      "Continue this list: red blue green red blue green red blue green";
  const auto input = model->GetTokenizer().Encode(prompt);
  for (const bool speculative : {false, true}) {
    if (speculative && draft_path == nullptr)
      continue;
    gufo::server::TextSpeculativeConfig mode;
    if (speculative) {
      mode.backend = gufo::server::TextSpeculativeBackend::kDFlash;
      mode.draft_model_path = draft_path;
    }
    gufo::server::InferenceBackend backend;
    Expect(LoadBackend(backend, model, &error, 256, 2, 8,
                       {.max_pending_requests_per_client = 2}, mode, {},
                       {.capacity_bytes = std::size_t{1} << 30}),
           error);
    for (const float temperature : {0.F, 0.7F}) {
      gufo::sampling::SamplingConfig config;
      config.temperature = temperature;
      config.top_k = 20;
      config.seed = 73;
      const auto plain =
          backend.start_complete(prompt, 32, config, {}, false, true)->Wait();
      Expect(plain.logprobs.empty(), "disabled requests collected logprobs");
      config.logprobs = 5;
      const auto actual =
          backend.start_complete(prompt, 32, config, {}, false, true)->Wait();
      Expect(actual.cache_hit && actual.tokens == plain.tokens &&
                 actual.draft_tokens == plain.draft_tokens &&
                 actual.draft_accepted_tokens == plain.draft_accepted_tokens,
             "logprobs changed cached tokens or speculative acceptance");
      Expect(actual.tokens.size() == 32 && actual.logprobs.size() == 32,
             "logprobs must cover every generated token");
      if (speculative)
        Expect(actual.draft_tokens > 0, "logprob fixture must execute drafts");
      reference->Reset();
      (void)reference->ForwardPromptBatch(input);
      double maximum_error = 0;
      for (std::size_t index = 0; index < actual.tokens.size(); ++index) {
        const auto logits = reference->CopyLastLogits();
        Expect(
            !logits.empty() &&
                std::ranges::all_of(
                    logits, [](float value) { return std::isfinite(value); }),
            "reference logits must be finite and nonempty");
        const double maximum = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (const float value : logits)
          sum += std::exp(double(value) - maximum);
        const auto& entries = actual.logprobs[index].entries;
        Expect(!entries.empty() && entries.front().id == actual.tokens[index],
               "logprob records lost sampled-token alignment");
        for (const auto& entry : entries) {
          Expect(static_cast<std::size_t>(entry.id) < logits.size() &&
                     std::isfinite(entry.logprob),
                 "invalid logprob token or nonfinite probability");
          const double expected =
              double(logits[entry.id]) - maximum - std::log(sum);
          maximum_error =
              std::max(maximum_error, std::abs(entry.logprob - expected));
        }
        (void)reference->ForwardToken(actual.tokens[index],
                                      input.size() + index);
      }
      Expect(
          maximum_error < 1e-5,
          "logprobs disagree with independent teacher-forced target logits: " +
              std::to_string(maximum_error));
      // Two cached requests share execution but retain private observation
      // settings. Neither may change the other's selected token sequence.
      const auto observed =
          backend.start_complete(prompt, 32, config, {}, false, true);
      config.logprobs.reset();
      const auto disabled =
          backend.start_complete(prompt, 32, config, {}, false, true);
      const auto replay = observed->Wait();
      const auto peer = disabled->Wait();
      Expect(replay.tokens == actual.tokens && peer.tokens == plain.tokens &&
                 peer.logprobs.empty() && replay.logprobs.size() == 32,
             "concurrent requests changed tokens or mixed logprob settings");
      for (std::size_t i = 0; i < actual.logprobs.size(); ++i) {
        const auto& a = actual.logprobs[i].entries;
        const auto& b = replay.logprobs[i].entries;
        Expect(a.size() == b.size(), "cached replay changed candidate count");
        for (std::size_t j = 0; j < a.size(); ++j)
          Expect(a[j].id == b[j].id &&
                     std::abs(a[j].logprob - b[j].logprob) < 1e-5,
                 "concurrent cached replay changed logprobs");
      }
      std::cout << "logprobs dflash2=" << speculative
                << " temperature=" << temperature
                << " tokens=32 drafted=" << actual.draft_tokens
                << " accepted=" << actual.draft_accepted_tokens
                << " max_error=" << maximum_error
                << " physical_width=" << replay.physical_execution_width << '\n'
                << std::flush;
    }
  }
}

void CheckSamplingStrategies(
    gufo::server::InferenceBackend& backend,
    gufo::server::InferenceBackend* speculative_backend = nullptr) {
  constexpr std::uint32_t token_count = 8;
  struct Reference {
    std::string prompt;
    gufo::sampling::SamplingConfig config;
    gufo::server::InferenceBackend::Result ar;
    gufo::server::InferenceBackend::Result speculative;
  };
  std::vector<Reference> references;
  for (const auto& test : gufo::test::QwenSamplingCases()) {
    const auto prompt = "Sampling " + std::string(test.name) +
                        ": Continue red, blue, blue, red,";
    const auto ar = backend.complete(prompt, token_count, test.config);
    const auto ar_replay = backend.complete(prompt, token_count, test.config);
    Expect(ar.completion_tokens == token_count && ar.draft_tokens == 0 &&
               ar_replay.cache_hit && ar.tokens == ar_replay.tokens,
           "AR strategy must reproduce all cold/cached token IDs");
    Reference reference{
        .prompt = prompt, .config = test.config, .ar = ar, .speculative = {}};
    if (speculative_backend != nullptr) {
      const auto spec =
          speculative_backend->complete(prompt, token_count, test.config);
      const auto replay =
          speculative_backend->complete(prompt, token_count, test.config);
      Expect(spec.completion_tokens == token_count && spec.draft_tokens > 0 &&
                 !spec.cache_hit && replay.cache_hit &&
                 spec.tokens == replay.tokens,
             "DFlash2 strategy must draft and reproduce cold/cached token IDs");
      Expect(ar.tokens.front() == spec.tokens.front(),
             "AR/DFlash2 first-token sampling differs");
      if (!test.config.uses_random_sampling())
        Expect(ar.tokens == spec.tokens,
               "deterministic DFlash2 strategy differs from AR");
      reference.speculative = spec;
    }
    references.push_back(std::move(reference));
    std::cout << "Sampling replay passed: " << test.name
              << (speculative_backend ? " (AR + DFlash2)" : " (AR)") << '\n';
  }
  const auto check_concurrent = [&](gufo::server::InferenceBackend& current,
                                    bool speculative, std::size_t width,
                                    std::size_t offset) {
    std::vector<std::future<gufo::server::InferenceBackend::Result>> pending;
    pending.reserve(width);
    for (std::size_t row = 0; row < width; ++row) {
      const auto* reference = &references[(offset + row) % references.size()];
      pending.push_back(std::async(std::launch::async, [&current, reference] {
        return current.complete(reference->prompt, token_count,
                                reference->config);
      }));
    }
    std::size_t physical_width = 1;
    for (std::size_t row = 0; row < width; ++row) {
      const auto result = pending[row].get();
      const auto& reference = references[(offset + row) % references.size()];
      const auto& expected = speculative ? reference.speculative : reference.ar;
      Expect(result.tokens == expected.tokens &&
                 result.draft_tokens == expected.draft_tokens &&
                 result.draft_accepted_tokens == expected.draft_accepted_tokens,
             "concurrent sampling changed isolated tokens or draft acceptance");
      physical_width =
          std::max(physical_width, result.physical_execution_width);
    }
    Expect(physical_width <= width,
           "concurrent sampling reported an invalid physical width");
    std::cout << "Sampling concurrency=" << width
              << " physical_width=" << physical_width
              << (speculative ? " DFlash2" : " AR") << " exact=1\n";
    return physical_width;
  };
  // Reuse the isolated oracles above. The final C8 group wraps around so all
  // 23 strategies participate, including greedy penalties and combined floors.
  std::size_t offset = 0;
  bool shared_ar = false;
  bool shared_speculative = false;
  for (const std::size_t width : {2U, 4U, 6U, 8U, 8U}) {
    shared_ar |= check_concurrent(backend, false, width, offset) > 1;
    if (speculative_backend != nullptr)
      shared_speculative |=
          check_concurrent(*speculative_backend, true, width, offset) > 1;
    offset += width;
  }
  Expect(shared_ar && (speculative_backend == nullptr || shared_speculative),
         "concurrent sampling did not exercise shared target execution");
}

void RunPromptReuseSmoke(
    const std::shared_ptr<const gufo::hip::QwenGpuModel>& model,
    gufo::server::InferenceBackend& backend) {
  // This fixture supplies a visible assistant answer, not a reasoning trace.
  // Match the full cache suite's template so it extends the original prefix.
  const gufo::tokenization::ChatTemplateOptions cache_template{
      .enable_thinking = false};
  const auto cache_request = [](const auto& messages) {
    gufo::server::ChatRequest request(messages);
    request.reasoning.enabled = false;
    return request;
  };
  const std::vector<gufo::tokenization::ChatMessage> messages = {
      {gufo::tokenization::ChatRole::kSystem, "Answer with one short sentence.",
       "", ""},
      {gufo::tokenization::ChatRole::kUser, "Name one primary color.", "", ""},
  };
  const auto rendered_chat =
      gufo::tokenization::QwenChatTemplate::Render(messages, cache_template);
  Expect(rendered_chat.has_value() && !rendered_chat->empty(),
         "prefix-reuse chat prompt rendering");
  const auto prompt = model->GetTokenizer().Encode(*rendered_chat);
  std::cout << "Prefix-reuse prompt tokens: " << prompt.size() << '\n';
  const auto root = backend.chat(cache_request(messages), 1, {});
  Expect(
      !root.tokens.empty() && !root.cache_hit && root.cache_snapshot_bytes > 0,
      "cold prefix-reuse chat must publish one prompt snapshot");

  const auto repeated = backend.chat(cache_request(messages), 1, {});
  Expect(repeated.cache_hit && repeated.cached_prompt_tokens == prompt.size() &&
             repeated.prefill_tokens == 0,
         "repeated chat must restore the complete prompt boundary");
  Expect(repeated.tokens == root.tokens,
         "repeated chat differs from the cold request");
  Expect(repeated.cache_snapshot_bytes == 0,
         "exact prompt reuse must avoid another full snapshot copy");

  auto continued_messages = messages;
  continued_messages.emplace_back(gufo::tokenization::ChatRole::kAssistant,
                                  "Blue.");
  continued_messages.emplace_back(gufo::tokenization::ChatRole::kUser,
                                  "Name a different primary color.");
  const auto rendered_continuation =
      gufo::tokenization::QwenChatTemplate::Render(continued_messages,
                                                   cache_template);
  Expect(rendered_continuation.has_value(),
         "prefix-reuse continuation prompt rendering");
  const auto continuation_prompt =
      model->GetTokenizer().Encode(*rendered_continuation);
  std::cout << "Prefix-reuse continuation tokens: "
            << continuation_prompt.size() << '\n';
  const auto continued = backend.chat(cache_request(continued_messages), 1, {});
  Expect(continued.cache_hit &&
             continued.cached_prompt_tokens == prompt.size() &&
             continued.prefill_tokens ==
                 continuation_prompt.size() - prompt.size(),
         "continuation must prefill only the suffix after the cached prompt");
  Expect(!continued.tokens.empty(),
         "cached continuation must generate at least one token");
}

void CheckGeneratedFrontierReuse(
    const std::shared_ptr<const gufo::hip::QwenGpuModel>& model,
    const char* draft_path) {
  using Backend = gufo::server::InferenceBackend;
  using Role = gufo::tokenization::ChatRole;
  const gufo::server::TextSpeculativeConfig draft{
      .backend = gufo::server::TextSpeculativeBackend::kDFlash,
      .draft_model_path = draft_path,
  };
  const auto request = [](const auto& messages) {
    gufo::server::ChatRequest result(messages);
    result.reasoning.enabled = false;
    return result;
  };
  std::string error;
  for (const std::size_t count : {1U, 8U}) {
    Backend ar, spec;
    Expect(LoadBackend(ar, model, &error, 256, 1), error);
    Expect(LoadBackend(spec, model, &error, 256, 1, 0, {}, draft), error);
    const std::vector<gufo::tokenization::ChatMessage> messages{
        {Role::kUser,
         "Explain why careful reasoning and clear examples make technical "
         "writing useful. Include several contrasting examples."}};
    const auto root_ar = ar.chat(request(messages), count, {});
    const auto root_spec = spec.chat(request(messages), count, {});
    Expect(root_ar.tokens.size() == count && root_ar.tokens == root_spec.tokens,
           "AR/DFlash2 generated root differs");
    auto continuation = messages;
    continuation.emplace_back(Role::kAssistant, root_ar.text);
    continuation.emplace_back(
        Role::kUser, "Continue the explanation with concrete examples.");
    const auto continued_ar = ar.chat(request(continuation), 24, {});
    const auto continued_spec = spec.chat(request(continuation), 24, {});
    Expect(continued_ar.cache_hit && continued_spec.cache_hit &&
               continued_spec.cached_prompt_tokens ==
                   root_spec.prompt_tokens + count - 1,
           "DFlash2 must retain its executed generation frontier");
    Expect(continued_ar.tokens == continued_spec.tokens,
           "AR/DFlash2 differ after resuming their generated frontier");

    const gufo::sampling::SamplingConfig sampling{
        .temperature = 0.8F, .top_k = 40, .top_p = 0.9F, .seed = 47};
    const auto sampled_ar = ar.chat(request(continuation), 8, sampling);
    const auto sampled_spec = spec.chat(request(continuation), 8, sampling);
    Expect(sampled_ar.tokens.front() == sampled_spec.tokens.front(),
           "resumed AR/DFlash2 first-token distribution differs");
    Expect(ar.chat(request(continuation), 8, sampling).tokens ==
                   sampled_ar.tokens &&
               spec.chat(request(continuation), 8, sampling).tokens ==
                   sampled_spec.tokens,
           "resumed sampled requests must replay their seed");
    Expect(
        ar.chat(request(continuation), 24, {}).tokens == continued_ar.tokens &&
            spec.chat(request(continuation), 24, {}).tokens ==
                continued_spec.tokens,
        "switching from sampled replay to greedy changed the frontier");

    if (count == 1) {
      // The prompt checkpoint has a published but unconsumed token. Persist
      // both AR and DFlash2 checkpoints, then restore into fresh sessions.
      for (const bool speculative : {false, true}) {
        TemporaryDirectory directory("gufo-qwen-disk-cache");
        const gufo::server::TextDiskCacheConfig disk{
            .directory = directory.path(),
            .model_artifact_fingerprint = std::string(64, 'a'),
            .draft_model_artifact_fingerprint =
                speculative ? std::string(64, 'b') : "",
        };
        const auto mode =
            speculative ? draft : gufo::server::TextSpeculativeConfig{};
        {
          Backend writer;
          Expect(LoadBackend(writer, model, &error, 256, 1, 0, {}, mode, disk),
                 error);
          const auto root = writer.chat(request(messages), 1, {});
          Expect(
              root.tokens == root_ar.tokens && root.cache_disk_queued_bytes > 0,
              "published-frontier checkpoint was not persisted");
        }
        Backend restored;
        Expect(LoadBackend(restored, model, &error, 256, 1, 0, {}, mode, disk),
               error);
        const auto replay = restored.chat(request(continuation), 24, {});
        Expect(replay.cache_disk_hit && replay.tokens == continued_ar.tokens,
               "disk restore changed pending-token continuation");
      }
    }
    std::cout << "Generated-frontier continuation length=" << count
              << " AR/DFlash2, sampling and restore exact\n";
  }

  for (const bool speculative : {false, true}) {
    Backend oracle, forks;
    const auto mode =
        speculative ? draft : gufo::server::TextSpeculativeConfig{};
    Expect(LoadBackend(oracle, model, &error, 256, 1, 0, {}, mode), error);
    Expect(LoadBackend(forks, model, &error, 256, 4, 0, {}, mode), error);
    const std::vector<gufo::tokenization::ChatMessage> messages{
        {Role::kUser,
         "Explain why careful reasoning and clear examples make technical "
         "writing useful. Include several contrasting examples."}};
    const auto root = oracle.chat(request(messages), 8, {});
    const auto shared_root = forks.chat(request(messages), 8, {});
    Expect(root.tokens.size() == 8 && root.tokens == shared_root.tokens,
           "independent and shared roots must have the same generated history");
    auto continuation = messages;
    continuation.emplace_back(Role::kAssistant, root.text);
    continuation.emplace_back(
        Role::kUser, "Continue the explanation with concrete examples.");
    for (const auto& sampling :
         {gufo::sampling::SamplingConfig{},
          gufo::sampling::SamplingConfig{
              .temperature = 0.8F, .top_k = 40, .top_p = 0.9F, .seed = 47}}) {
      const auto expected = oracle.chat(request(continuation), 24, sampling);
      std::vector<std::shared_ptr<Backend::GenerationRequest>> pending;
      for (std::size_t index = 0; index < 4; ++index) {
        auto branch = request(continuation);
        branch.client_id = "generated-frontier-" + std::to_string(index);
        pending.push_back(forks.start_chat(branch, 24, sampling));
      }
      for (const auto& branch : pending) {
        const auto result = branch->Wait();
        Expect(result.cache_hit &&
                   result.cached_prompt_tokens >= root.prompt_tokens + 7 &&
                   result.tokens == expected.tokens,
               "a concurrent fork re-prefilled generated tokens or changed "
               "the isolated replay: speculative=" +
                   std::to_string(speculative) +
                   " cached=" + std::to_string(result.cached_prompt_tokens) +
                   " required=" + std::to_string(root.prompt_tokens + 7) +
                   " tokens_equal=" +
                   std::to_string(result.tokens == expected.tokens));
        if (sampling.temperature > 0.0F)
          Expect(result.draft_tokens == expected.draft_tokens &&
                     result.draft_accepted_tokens ==
                         expected.draft_accepted_tokens,
                 "snapshot forks must retain private sampled policy/RNG");
      }
    }
    std::cout << "Generated-frontier C4 " << (speculative ? "DFlash2" : "AR")
              << " greedy and seeded forks exact\n";
  }

  for (const bool speculative : {false, true}) {
    Backend interrupted, reference;
    const auto mode =
        speculative ? draft : gufo::server::TextSpeculativeConfig{};
    Expect(LoadBackend(interrupted, model, &error, 256, 1, 0, {}, mode), error);
    Expect(LoadBackend(reference, model, &error, 256, 1), error);
    const std::vector<gufo::tokenization::ChatMessage> messages{
        {Role::kUser, "Describe a quiet mountain village in detail."}};
    std::size_t pieces = 0;
    const auto stopped = interrupted.chat(
        request(messages), 64, gufo::sampling::SamplingConfig{}, {},
        [&pieces](std::string_view) { return ++pieces < 24; });
    Expect(stopped.finish_reason == Backend::FinishReason::kCancelled &&
               !stopped.tokens.empty(),
           "frontier fixture must cancel during generation");
    const auto root =
        reference.chat(request(messages), stopped.tokens.size(), {});
    Expect(root.tokens == stopped.tokens,
           "cancelled output differs from the same AR history");
    auto continuation = messages;
    continuation.emplace_back(Role::kAssistant, stopped.text);
    continuation.emplace_back(Role::kUser, "Continue.");
    const auto resumed = interrupted.chat(request(continuation), 24, {});
    const auto expected = reference.chat(request(continuation), 24, {});
    // Cancellation may interrupt publication of one complete DFlash2 block.
    // Keep its pre-verification checkpoint and replay at most that block's
    // anchor, seven proposals and bonus through the original decode path.
    const std::size_t replay_limit = speculative ? 9 : 1;
    Expect(stopped.tokens.size() > replay_limit &&
               resumed.cached_prompt_tokens >=
                   stopped.prompt_tokens + stopped.tokens.size() - replay_limit,
           "cancellation discarded completed generation state: root=" +
               std::to_string(stopped.prompt_tokens) +
               " generated=" + std::to_string(stopped.tokens.size()) +
               " cached=" + std::to_string(resumed.cached_prompt_tokens));
    Expect(resumed.tokens == expected.tokens,
           "cancel/continue changed decode arithmetic");
    std::cout << "Cancelled frontier " << (speculative ? "DFlash2" : "AR")
              << " history replay exact\n";
  }
}

void CheckCompletedPrefillRetention(
    const std::shared_ptr<const gufo::hip::QwenGpuModel>& model,
    const char* draft_path) {
  using Backend = gufo::server::InferenceBackend;
  std::string error;
  for (const bool speculative : {false, true}) {
    if (speculative && draft_path == nullptr)
      continue;
    const gufo::server::TextSpeculativeConfig draft{
        .backend = speculative
                       ? gufo::server::TextSpeculativeBackend::kDFlash
                       : gufo::server::TextSpeculativeBackend::kDisabled,
        .draft_model_path = draft_path == nullptr ? "" : draft_path,
    };
    Backend backend;
    Expect(LoadBackend(backend, model, &error, 256, 2, 8, {}, draft), error);
    std::string prompt = "Cancelled prefill retention: ";
    while (backend.count_tokens(prompt) < 160)
      prompt += "red blue green orange violet. ";
    prompt += "Name the first color.";
    const auto tokens = model->GetTokenizer().Encode(prompt);
    gufo::hip::QwenGpuExecutor oracle(model, 256);
    const auto expected = GenerateDirect(oracle, tokens, 8);

    // An already decoding peer bounds the first prefill pass. Cancel from
    // actual completed-pass progress, rather than a timer or callback count.
    std::promise<void> decoding;
    auto started = decoding.get_future();
    const gufo::sampling::SamplingConfig greedy{.temperature = 0.0F};
    auto peer = backend.start_complete(
        "Count from one to one hundred, without stopping.", 64, greedy, {},
        true, true, "prefill-cancel-peer");
    auto peer_result = std::async(std::launch::async, [&] {
      bool signalled = false;
      return peer->Wait([&](std::string_view) {
        if (!signalled) {
          decoding.set_value();
          signalled = true;
        }
        return true;
      });
    });
    Expect(
        started.wait_for(std::chrono::seconds(30)) == std::future_status::ready,
        "prefill cancellation peer never reached decode");
    auto pending = backend.start_complete(prompt, 8, greedy, {}, true, false,
                                          "prefill-cancel-target", {}, true);
    std::size_t observed = 0;
    const auto cancelled =
        pending->Wait({}, [&](const Backend::PromptProgress& progress) {
          observed = progress.processed;
          return progress.processed == 0;
        });
    Expect(observed > 0 && cancelled.cancelled &&
               cancelled.completion_tokens == 0 &&
               cancelled.prefill_tokens >= observed &&
               cancelled.prefill_tokens < cancelled.prompt_tokens,
           "fixture must cancel after a completed partial prefill pass");
    peer->Cancel();
    (void)peer_result.get();
    const auto resumed = backend.complete(prompt, 8, 0.0F);
    Expect(resumed.cache_hit &&
               resumed.cached_prompt_tokens == cancelled.prefill_tokens &&
               resumed.prefill_tokens + resumed.cached_prompt_tokens ==
                   resumed.prompt_tokens,
           "cancelled prefill lost or recomputed its completed frontier");
    Expect(resumed.tokens == expected,
           "cancelled prefill resume differs from independent cold execution");
    if (speculative)
      Expect(resumed.draft_tokens > 0,
             "cancelled DFlash prefill resume bypassed drafting");
    std::cout << "Completed prefill cancel/resume "
              << (speculative ? "DFlash2" : "AR")
              << " retained=" << resumed.cached_prompt_tokens << " exact\n";
  }
}

}  // namespace

int main(int argc, const char* const* argv) {
  try {
    const std::string model_path_store =
        gufo::testing::ModelPath("qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                                 "GUFO_QWEN27B_MODEL")
            .string();
    const char* model_path =
        argc > 1
            ? argv[1]
            : (model_path_store.empty() ? nullptr : model_path_store.c_str());
    if (model_path == nullptr) {
      std::cout << "SKIP: pass a Qwen GGUF path for the gfx1151 server test; "
                   "append --full for the exhaustive suite\n";
      return 77;
    }

    const std::string draft_model_store =
        gufo::testing::ModelPath("qwen27-q4/Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                                 "GUFO_QWEN27B_DFLASH_MODEL")
            .string();
    const char* draft_model_path =
        draft_model_store.empty() ? nullptr : draft_model_store.c_str();
    bool run_full_suite = draft_model_path != nullptr;
    bool sampling_only = false;
    bool cache_only = false;
    bool continuation_only = false;
    bool prefill_cancel_only = false;
    bool logprobs_only = false;
    auto sampling_policy = gufo::server::TextDFlashDraftPolicy::kAdaptive;
    for (int index = 2; index < argc; ++index) {
      const std::string_view argument = argv[index];
      if (argument == "--full") {
        run_full_suite = true;
      } else if (argument == "--sampling-only") {
        run_full_suite = sampling_only = true;
      } else if (argument == "--cache-only") {
        run_full_suite = cache_only = true;
      } else if (argument == "--continuation-only") {
        continuation_only = true;
      } else if (argument == "--prefill-cancel-only") {
        prefill_cancel_only = true;
      } else if (argument == "--logprobs-only") {
        logprobs_only = true;
      } else if (argument == "--fixed") {
        sampling_policy = gufo::server::TextDFlashDraftPolicy::kFixed;
      } else if (argument.starts_with("--")) {
        throw std::invalid_argument("unknown Qwen GPU test option");
      } else if (draft_model_path == nullptr) {
        draft_model_path = argv[index];
        run_full_suite = true;
      } else {
        throw std::invalid_argument("multiple DFlash model paths provided");
      }
    }

    std::string error;
    auto reader_owner = gufo::core::GgufReader::OpenFile(model_path, &error);
    Expect(reader_owner != nullptr, error);
    const std::shared_ptr<const gufo::core::GgufReader> reader(
        std::move(reader_owner));
    auto model = gufo::hip::QwenGpuModel::CreateFromGguf(reader, &error);
    Expect(model != nullptr, error);
    Expect(model->GetWeightRegionCount() == reader->GetMappedRegions().size(),
           "every mapped GGUF shard must have one shared GPU region");

    if (logprobs_only) {
      CheckLogprobs(model, draft_model_path);
      return 0;
    }

    if (prefill_cancel_only) {
      CheckCompletedPrefillRetention(model, draft_model_path);
      return 0;
    }
    if (continuation_only ||
        (run_full_suite && draft_model_path != nullptr && !sampling_only)) {
      Expect(draft_model_path != nullptr,
             "continuation qualification requires a DFlash2 model");
      CheckGeneratedFrontierReuse(model, draft_model_path);
      CheckCompletedPrefillRetention(model, draft_model_path);
      if (continuation_only)
        return 0;
    }
    const std::uint32_t context = run_full_suite ? 256U : 64U;
    const std::size_t state_count = run_full_suite ? 8U : 1U;
    gufo::server::InferenceBackend backend;
    Expect(
        !LoadBackend(backend, model, &error, context, state_count, {}, {},
                     {.backend = gufo::server::TextSpeculativeBackend::kMtp}) &&
            error.find("Flash-Next") != std::string::npos,
        "Qwen27B must reject MTP instead of silently running AR");
    Expect(
        !LoadBackend(backend, model, &error, context, state_count, {}, {},
                     {.backend = gufo::server::TextSpeculativeBackend::kDFlash,
                      .min_draft_tokens = 2}) &&
            error.find("min-draft-tokens") != std::string::npos,
        "DFlash must reject an unused adaptive draft floor");
    Expect(LoadBackend(backend, model, &error, context, state_count, {},
                       {.max_pending_requests_per_client = 8}),
           error);
    Expect(backend.model_id() == model->GetConfig().model_name,
           "HTTP model identifier");

    if (sampling_only) {
      if (draft_model_path == nullptr) {
        CheckSamplingStrategies(backend);
      } else {
        gufo::server::InferenceBackend speculative_backend;
        Expect(LoadBackend(
                   speculative_backend, model, &error, context, state_count, 8,
                   {.max_pending_requests_per_client = 8},
                   {.backend = gufo::server::TextSpeculativeBackend::kDFlash,
                    .draft_model_path = draft_model_path,
                    .max_draft_tokens = 7,
                    .min_draft_tokens = 1,
                    .dflash_policy = sampling_policy}),
               error);
        CheckSamplingStrategies(backend, &speculative_backend);
      }
      std::cout << "All Qwen sampling strategy replays passed.\n";
      return 0;
    }

    if (!run_full_suite) {
      RunPromptReuseSmoke(model, backend);
      std::cout << "Qwen continuation prefix-reuse smoke test passed.\n";
      return 0;
    }

    auto direct = gufo::hip::QwenGpuExecutor::Create(model, &error, context);
    Expect(direct != nullptr, error);

    const std::string raw_prompt = "The capital of France is";
    const auto raw_prompt_tokens = model->GetTokenizer().Encode(raw_prompt);

    {
      auto snapshot_source =
          gufo::hip::QwenGpuExecutor::Create(model, &error, context);
      Expect(snapshot_source != nullptr, error);
      const auto frontier =
          snapshot_source->ForwardPromptBatch(raw_prompt_tokens);
      auto snapshot = snapshot_source->SaveSnapshot(
          static_cast<std::uint32_t>(raw_prompt_tokens.size()));
      Expect(snapshot != nullptr && snapshot->PayloadBytes() > 0,
             "Qwen snapshot must own an accounted payload");
      const auto uninterrupted = snapshot_source->ForwardToken(
          frontier, static_cast<std::uint32_t>(raw_prompt_tokens.size()));

      for (int fork_index = 0; fork_index < 2; ++fork_index) {
        auto fork = gufo::hip::QwenGpuExecutor::Create(model, &error, context);
        Expect(fork != nullptr, error);
        fork->RestoreSnapshot(*snapshot);
        const auto forked = fork->ForwardToken(
            frontier, static_cast<std::uint32_t>(raw_prompt_tokens.size()));
        Expect(forked == uninterrupted,
               "Qwen snapshot fork differs from uninterrupted execution");
      }
    }

    const auto direct_raw = GenerateDirect(*direct, raw_prompt_tokens, 2);
    const auto http_raw = backend.complete(raw_prompt, 2, 0.0F);
    Expect(http_raw.tokens == direct_raw,
           "raw HTTP and direct executor tokens differ");
    Expect(http_raw.text == model->GetTokenizer().Decode(direct_raw),
           "raw HTTP text must decode the exact generated tokens");
    Expect(http_raw.ttft_ms > 0.0, "raw HTTP TTFT must be reported");

    if (draft_model_path != nullptr) {
      gufo::server::InferenceBackend speculative_backend;
      Expect(LoadBackend(
                 speculative_backend, model, &error, context, state_count, 8,
                 {.max_pending_requests_per_client = 8},
                 gufo::server::TextSpeculativeConfig{
                     .backend = gufo::server::TextSpeculativeBackend::kDFlash,
                     .draft_model_path = draft_model_path,
                     .max_draft_tokens = 7,
                     .min_draft_tokens = 1,
                     .dflash_policy =
                         gufo::server::TextDFlashDraftPolicy::kAdaptive,
                 }),
             error);
      const auto direct_spec = GenerateDirect(*direct, raw_prompt_tokens, 8);
      const auto http_spec = speculative_backend.complete(raw_prompt, 8, 0.0F);
      Expect(http_spec.tokens == direct_spec,
             "DFlash HTTP and direct greedy tokens differ");
      Expect(http_spec.draft_tokens > 0,
             "DFlash HTTP request did not draft any tokens");
      Expect(http_spec.draft_accepted_tokens <= http_spec.draft_tokens,
             "DFlash HTTP acceptance metrics are invalid");
      Expect(!http_spec.cache_hit,
             "first DFlash HTTP request must be a cache miss");

      const gufo::sampling::SamplingConfig sampling{
          .temperature = 0.8F,
          .top_k = 40,
          .top_p = 0.9F,
          .min_p = 0.01F,
          .seed = 73,
          .repeat_penalty = 1.05F,
      };
      const auto sampled_spec = speculative_backend.complete(
          "Choose an unusual English noun:", 8, sampling);
      Expect(sampled_spec.completion_tokens > 0,
             "sampled DFlash-enabled request produced no tokens");
      Expect(sampled_spec.draft_tokens > 0,
             "nonzero-temperature DFlash request bypassed drafting");
      Expect(sampled_spec.draft_accepted_tokens <= sampled_spec.draft_tokens,
             "sampled DFlash acceptance metrics are invalid");
      const auto sampled_replay = speculative_backend.complete(
          "Choose an unusual English noun:", 8, sampling);
      Expect(sampled_replay.cache_hit &&
                 sampled_replay.tokens == sampled_spec.tokens,
             "seeded DFlash cached replay differs from the cold request");

      if (!cache_only)
        CheckSamplingStrategies(backend, &speculative_backend);

      // Before any proposal draws, AR and DFlash must use exactly the same
      // sampler, including when a saved host frontier replaces device logits.
      const std::string first_token_prompt =
          "Cobalt ribbons decorate the stage. Continue the sentence:";
      for (const bool filtered : {false, true}) {
        for (const auto seed : {1, 73, 808}) {
          auto first_token_sampling = sampling;
          first_token_sampling.seed = seed;
          if (!filtered) {
            first_token_sampling.top_k = 0;
            first_token_sampling.top_p = 1.0F;
            first_token_sampling.min_p = 0.0F;
            first_token_sampling.repeat_penalty = 1.0F;
          }
          const auto ar_first =
              backend.complete(first_token_prompt, 1, first_token_sampling);
          const auto spec_first = speculative_backend.complete(
              first_token_prompt, 1, first_token_sampling);
          Expect(ar_first.tokens == spec_first.tokens &&
                     spec_first.completion_tokens == 1 &&
                     spec_first.draft_tokens == 0,
                 "AR and speculative cold/cached first-token sampling differ");
        }
      }

      const gufo::sampling::SamplingConfig greedy_penalties{
          .temperature = 0.0F,
          .seed = 73,
          .repeat_penalty = 1.1F,
          .repeat_last_n = 8,
          .frequency_penalty = 0.15F,
          .presence_penalty = 0.1F,
      };
      const auto penalized_ar =
          backend.complete(raw_prompt, 16, greedy_penalties);
      const auto penalized_spec =
          speculative_backend.complete(raw_prompt, 16, greedy_penalties);
      Expect(penalized_spec.tokens == penalized_ar.tokens,
             "greedy penalized DFlash tokens differ from AR");
      Expect(penalized_spec.draft_tokens > 0,
             "greedy penalties bypassed DFlash drafting");
      const auto penalized_replay =
          speculative_backend.complete(raw_prompt, 16, greedy_penalties);
      Expect(penalized_replay.cache_hit &&
                 penalized_replay.tokens == penalized_spec.tokens,
             "greedy penalized DFlash cached replay changed tokens");

      const std::vector<gufo::tokenization::ChatMessage> spec_messages = {
          {gufo::tokenization::ChatRole::kSystem,
           "Answer with one short sentence.", "", ""},
          {gufo::tokenization::ChatRole::kUser, "Name one primary color.", "",
           ""},
      };
      // This fixture must actually reach EOS, rather than truncate the
      // now-default thinking trace at its 32-token budget.
      gufo::server::ChatRequest spec_request(spec_messages);
      spec_request.reasoning.enabled = false;
      const auto template_options =
          gufo::tokenization::ResolveQwenChatOptions(spec_request.reasoning);
      const auto first_spec_chat =
          speculative_backend.chat(spec_request, 32, {});
      const auto stop_prompt = gufo::tokenization::QwenChatTemplate::Render(
          spec_messages, template_options);
      Expect(stop_prompt.has_value(), "DFlash stop prompt rendering");
      const auto first_ar_tokens = GenerateDirect(
          *direct, model->GetTokenizer().Encode(*stop_prompt), 32);
      Expect(first_spec_chat.finish_reason ==
                     gufo::server::TextGenerationBackend::FinishReason::kStop &&
                 first_spec_chat.tokens == first_ar_tokens,
             "DFlash must reach EOS with the same published tokens as AR");
      Expect(!first_spec_chat.cache_hit,
             "first DFlash chat request must be a cache miss");
      Expect(first_spec_chat.cache_snapshot_bytes > 0,
             "DFlash root must retain target and draft snapshots");

      auto continued_spec_messages = spec_messages;
      continued_spec_messages.emplace_back(
          gufo::tokenization::ChatRole::kAssistant, first_spec_chat.text);
      continued_spec_messages.emplace_back(gufo::tokenization::ChatRole::kUser,
                                           "Name a different primary color.");
      auto forked_spec_messages = spec_messages;
      forked_spec_messages.emplace_back(
          gufo::tokenization::ChatRole::kAssistant, first_spec_chat.text);
      forked_spec_messages.emplace_back(gufo::tokenization::ChatRole::kUser,
                                        "Name one warm primary color.");
      const auto rendered_spec_continuation =
          gufo::tokenization::QwenChatTemplate::Render(continued_spec_messages,
                                                       template_options);
      Expect(rendered_spec_continuation.has_value(),
             "DFlash continuation prompt rendering");
      const auto rendered_spec_fork =
          gufo::tokenization::QwenChatTemplate::Render(forked_spec_messages,
                                                       template_options);
      Expect(rendered_spec_fork.has_value(), "DFlash fork prompt rendering");
      const auto direct_spec_continuation = GenerateDirect(
          *direct, model->GetTokenizer().Encode(*rendered_spec_continuation),
          2);
      const auto direct_spec_fork = GenerateDirect(
          *direct, model->GetTokenizer().Encode(*rendered_spec_fork), 2);

      gufo::server::ChatRequest continued_spec_request(continued_spec_messages);
      continued_spec_request.reasoning = spec_request.reasoning;
      continued_spec_request.client_id = "dflash-snapshot-branch-a";
      gufo::server::ChatRequest forked_spec_request(forked_spec_messages);
      forked_spec_request.reasoning = spec_request.reasoning;
      forked_spec_request.client_id = "dflash-snapshot-branch-b";
      auto pending_spec_continuation =
          speculative_backend.start_chat(continued_spec_request, 2, 0.0F);
      auto pending_spec_fork =
          speculative_backend.start_chat(forked_spec_request, 2, 0.0F);
      Expect(
          pending_spec_continuation != nullptr && pending_spec_fork != nullptr,
          "concurrent DFlash snapshot branches are admitted");
      const auto cached_spec_continuation = pending_spec_continuation->Wait();
      const auto cached_spec_fork = pending_spec_fork->Wait();
      for (const auto* result :
           {&cached_spec_continuation, &cached_spec_fork}) {
        std::cout << "DFlash branch: cached=" << result->cached_prompt_tokens
                  << " restore_bytes=" << result->cache_restore_bytes
                  << " snapshot_bytes=" << result->cache_snapshot_bytes << '\n';
        Expect(result->cache_hit,
               "DFlash branch must restore the retained root");
        Expect(result->cached_prompt_tokens > 0 &&
                   result->cached_prompt_tokens < result->prompt_tokens,
               "DFlash branch reports its reused prefix and cold suffix");
        Expect(
            result->cache_snapshot_bytes > 0 &&
                (result->cache_restore_bytes > 0 ||
                 result->cached_prompt_tokens >= first_spec_chat.prompt_tokens),
            "DFlash branch retains a snapshot or the completed live frontier");
      }
      Expect(cached_spec_continuation.cache_restore_bytes > 0 ||
                 cached_spec_fork.cache_restore_bytes > 0,
             "one divergent DFlash branch must restore its immutable snapshot");
      Expect(cached_spec_continuation.tokens == direct_spec_continuation,
             "cached DFlash continuation differs from cold target execution");
      Expect(cached_spec_fork.tokens == direct_spec_fork,
             "forked DFlash continuation differs from cold target execution");
    }

    // Cache-prefix fixtures disable thinking: reinserting an unfinished
    // reasoning trace as ordinary assistant content changes the template
    // prefix rather than extending the saved prompt.
    const gufo::tokenization::ChatTemplateOptions cache_template{
        .enable_thinking = false};
    const auto cache_request = [](const auto& messages) {
      gufo::server::ChatRequest request(messages);
      request.reasoning.enabled = false;
      return request;
    };
    const std::vector<gufo::tokenization::ChatMessage> messages = {
        {gufo::tokenization::ChatRole::kSystem,
         "Answer with one short sentence.", "", ""},
        {gufo::tokenization::ChatRole::kUser, "Name one primary color.", "",
         ""},
    };
    const auto rendered_chat =
        gufo::tokenization::QwenChatTemplate::Render(messages, cache_template);
    Expect(rendered_chat.has_value() && !rendered_chat->empty(),
           "CLI chat prompt rendering");
    const auto chat_prompt = model->GetTokenizer().Encode(*rendered_chat);
    // The rendered prompt opens with the system and user messages. Keep this
    // framing oracle independent of the renderer.
    const auto stable_chat_prompt = model->GetTokenizer().Encode(
        "<|im_start|>system\nAnswer with one short sentence.<|im_end|>\n"
        "<|im_start|>user\nName one primary color.<|im_end|>\n");
    Expect(stable_chat_prompt.size() < chat_prompt.size() &&
               std::equal(stable_chat_prompt.begin(), stable_chat_prompt.end(),
                          chat_prompt.begin()),
           "stable disk fixture is not the prompt's message prefix");
    const auto direct_chat = GenerateDirect(*direct, chat_prompt, 2);
    const auto http_chat = backend.chat(cache_request(messages), 2, {});
    Expect(http_chat.tokens == direct_chat,
           "chat HTTP and direct executor tokens differ");
    Expect(!http_chat.cache_hit, "first chat request must be a cache miss");
    const auto repeated_chat = backend.chat(cache_request(messages), 2, {});
    Expect(repeated_chat.cache_hit &&
               repeated_chat.cached_prompt_tokens == chat_prompt.size() &&
               repeated_chat.prefill_tokens == 0,
           "repeated Qwen chat restores the complete prompt boundary");
    Expect(repeated_chat.tokens == direct_chat,
           "repeated Qwen chat differs from cold target execution");
    Expect(repeated_chat.cache_snapshot_bytes == 0,
           "exact Qwen reuse avoids another full snapshot copy");

    auto continued_messages = messages;
    continued_messages.emplace_back(gufo::tokenization::ChatRole::kAssistant,
                                    http_chat.text);
    continued_messages.emplace_back(gufo::tokenization::ChatRole::kUser,
                                    "Name a different primary color.");
    auto forked_messages = messages;
    forked_messages.emplace_back(gufo::tokenization::ChatRole::kAssistant,
                                 http_chat.text);
    forked_messages.emplace_back(gufo::tokenization::ChatRole::kUser,
                                 "Name one warm primary color.");
    const auto rendered_continuation =
        gufo::tokenization::QwenChatTemplate::Render(continued_messages,
                                                     cache_template);
    const auto rendered_fork = gufo::tokenization::QwenChatTemplate::Render(
        forked_messages, cache_template);
    Expect(rendered_continuation.has_value(),
           "continued chat prompt rendering");
    Expect(rendered_fork.has_value(), "forked chat prompt rendering");
    const auto continuation_prompt =
        model->GetTokenizer().Encode(*rendered_continuation);
    const auto fork_prompt = model->GetTokenizer().Encode(*rendered_fork);

    {
      const auto snapshot_root = GenerateDirect(*direct, chat_prompt, 2);
      Expect(snapshot_root == direct_chat,
             "Qwen direct snapshot root is not deterministic");
      const auto root_tokens = chat_prompt.size() + snapshot_root.size();
      auto snapshot =
          direct->SaveSnapshot(static_cast<std::uint32_t>(root_tokens));
      Expect(
          snapshot->PayloadBytes() ==
                  direct->SnapshotPayloadBytes(root_tokens) &&
              snapshot->PayloadBytes() <
                  direct->GetMemoryUsage().request_state_bytes &&
              snapshot->CompactPayloadBytes() == snapshot->PayloadBytes() + 80,
          "Qwen snapshot retains only live KV and recurrent layers");
      gufo::models::GenerationOptions options;
      options.max_new_tokens = 2;
      options.sampling.temperature = 0.0F;
      // Direct prefix restoration takes exact executed IDs. Server transcript
      // rendering and prefix matching are exercised separately below.
      auto snapshot_continuation = chat_prompt;
      snapshot_continuation.insert(snapshot_continuation.end(),
                                   snapshot_root.begin(), snapshot_root.end());
      const auto suffix =
          model->GetTokenizer().Encode(" Name a different primary color.");
      snapshot_continuation.insert(snapshot_continuation.end(), suffix.begin(),
                                   suffix.end());
      const auto live_continuation = direct->GenerateFromPrefix(
          snapshot_continuation, root_tokens, options);
      const auto cold_continuation =
          GenerateDirect(*direct, snapshot_continuation, 2);
      Expect(live_continuation == cold_continuation,
             "Qwen live prefix plus divergent suffix differs from cold "
             "prefill");

      auto restored =
          gufo::hip::QwenGpuExecutor::Create(model, &error, context);
      Expect(restored != nullptr, error);
      // Restore over an unrelated, longer history. Rows after the snapshot
      // frontier may remain stale, but no attention path may read them.
      (void)GenerateDirect(*restored, fork_prompt, 4);
      restored->RestoreSnapshot(*snapshot);
      const auto restored_continuation = restored->GenerateFromPrefix(
          snapshot_continuation, root_tokens, options);
      const auto restored_cold_continuation =
          GenerateDirect(*direct, snapshot_continuation, 2);
      Expect(restored_continuation == restored_cold_continuation,
             "Qwen snapshot plus divergent suffix differs from cold prefill");
    }

    const auto direct_continuation =
        GenerateDirect(*direct, continuation_prompt, 2);
    const auto direct_fork = GenerateDirect(*direct, fork_prompt, 2);

    {
      TemporaryDirectory cache_directory("gufo-qwen-disk-cache");
      const gufo::server::TextDiskCacheConfig disk_cache{
          .directory = cache_directory.path(),
          .capacity_bytes = 1024ULL * 1024ULL * 1024ULL,
          .staging_capacity_bytes = 512ULL * 1024ULL * 1024ULL,
          .model_artifact_fingerprint = std::string(64, 'a'),
          .draft_model_artifact_fingerprint = {},
      };
      {
        gufo::server::InferenceBackend writer;
        Expect(LoadBackend(writer, model, &error, context, 1, 0, {}, {},
                           disk_cache),
               error);
        const auto persistent_root =
            writer.chat(cache_request(messages), 2, {});
        Expect(persistent_root.tokens == direct_chat,
               "Qwen disk writer differs from cold target execution");
        Expect(persistent_root.text == http_chat.text,
               "Qwen disk writer produced a different reusable root");
        Expect(persistent_root.cache_disk_queued_bytes > 0,
               "Qwen disk writer did not publish a compact snapshot");
      }

      {
        gufo::server::InferenceBackend restarted;
        Expect(LoadBackend(restarted, model, &error, context, 1, 0, {}, {},
                           disk_cache),
               error);
        const auto restored_continuation =
            restarted.chat(cache_request(continued_messages), 2, {});
        Expect(restored_continuation.cache_hit &&
                   restored_continuation.cache_disk_hit,
               "fresh Qwen backend did not restore its disk prefix");
        // The writer retained its decode-end frontier (#1183): the root
        // prompt and the reply that the continuation renders back.
        Expect(restored_continuation.cached_prompt_tokens ==
                       chat_prompt.size() + direct_chat.size() &&
                   restored_continuation.cached_prompt_tokens <
                       restored_continuation.prompt_tokens,
               "Qwen disk restore did not report its exact reusable prefix");
        Expect(restored_continuation.cache_restore_bytes > 0,
               "Qwen disk restore did not report restored bytes");
        Expect(restored_continuation.tokens == direct_continuation,
               "Qwen disk continuation differs from cold full prefill");
      }

      auto incompatible_cache = disk_cache;
      incompatible_cache.model_artifact_fingerprint = std::string(64, 'b');
      {
        gufo::server::InferenceBackend incompatible;
        Expect(LoadBackend(incompatible, model, &error, context, 1, 0, {}, {},
                           incompatible_cache),
               error);
        const auto incompatible_result =
            incompatible.chat(cache_request(continued_messages), 2, {});
        Expect(!incompatible_result.cache_hit &&
                   !incompatible_result.cache_disk_hit,
               "changed Qwen artifact fingerprint must be a cold miss");
        Expect(incompatible_result.tokens == direct_continuation,
               "Qwen compatibility miss changed cold execution");
      }

      if (draft_model_path != nullptr) {
        const gufo::server::TextSpeculativeConfig dflash_config{
            .backend = gufo::server::TextSpeculativeBackend::kDFlash,
            .draft_model_path = draft_model_path,
            .max_draft_tokens = 7,
            .min_draft_tokens = 1,
        };
        auto dflash_disk_cache = disk_cache;
        dflash_disk_cache.draft_model_artifact_fingerprint =
            std::string(64, 'c');
        const auto direct_dflash_continuation =
            GenerateDirect(*direct, continuation_prompt, 8);

        gufo::server::InferenceBackend warm_dflash;
        Expect(LoadBackend(warm_dflash, model, &error, context, 1, 0, {},
                           dflash_config),
               error);
        const auto warm_dflash_root =
            warm_dflash.chat(cache_request(messages), 2, {});
        const auto warm_dflash_continuation =
            warm_dflash.chat(cache_request(continued_messages), 8, {});
        Expect(warm_dflash_continuation.cache_hit &&
                   !warm_dflash_continuation.cache_disk_hit,
               "warm DFlash reference restores its in-memory prefix");
        Expect(warm_dflash_continuation.tokens == direct_dflash_continuation,
               "warm DFlash continuation differs from cold target execution");
        Expect(warm_dflash_continuation.draft_tokens > 0,
               "warm DFlash continuation did not exercise drafting");

        {
          gufo::server::InferenceBackend dflash_writer;
          Expect(LoadBackend(dflash_writer, model, &error, context, 1, 0, {},
                             dflash_config, dflash_disk_cache),
                 error);
          const auto persistent_dflash_root =
              dflash_writer.chat(cache_request(messages), 2, {});
          Expect(persistent_dflash_root.tokens == warm_dflash_root.tokens,
                 "DFlash disk writer root differs from warm execution");
          Expect(persistent_dflash_root.cache_disk_queued_bytes > 0,
                 "DFlash disk writer did not publish a compact snapshot");
        }

        {
          gufo::server::InferenceBackend restarted_dflash;
          Expect(LoadBackend(restarted_dflash, model, &error, context, 1, 0, {},
                             dflash_config, dflash_disk_cache),
                 error);
          const auto restored_dflash_continuation =
              restarted_dflash.chat(cache_request(continued_messages), 8, {});
          Expect(restored_dflash_continuation.cache_hit &&
                     restored_dflash_continuation.cache_disk_hit,
                 "fresh DFlash backend did not restore its disk prefix");
          // Disk restores the generated frontier that the warm backend reuses
          // from RAM, which covers the whole root prompt.
          Expect(restored_dflash_continuation.cached_prompt_tokens ==
                         warm_dflash_continuation.cached_prompt_tokens &&
                     restored_dflash_continuation.cached_prompt_tokens >=
                         chat_prompt.size() &&
                     restored_dflash_continuation.cached_prompt_tokens <
                         restored_dflash_continuation.prompt_tokens,
                 "DFlash disk restore did not report its exact prefix");
          Expect(restored_dflash_continuation.tokens ==
                     warm_dflash_continuation.tokens,
                 "DFlash disk restore changed continuation tokens");
          Expect(restored_dflash_continuation.draft_tokens ==
                         warm_dflash_continuation.draft_tokens &&
                     restored_dflash_continuation.draft_accepted_tokens ==
                         warm_dflash_continuation.draft_accepted_tokens,
                 "DFlash disk restore changed the speculative trajectory");
        }

        auto incompatible_dflash_cache = dflash_disk_cache;
        incompatible_dflash_cache.draft_model_artifact_fingerprint =
            std::string(64, 'd');
        gufo::server::InferenceBackend incompatible_dflash;
        Expect(LoadBackend(incompatible_dflash, model, &error, context, 1, 0,
                           {}, dflash_config, incompatible_dflash_cache),
               error);
        const auto incompatible_dflash_result =
            incompatible_dflash.chat(cache_request(continued_messages), 8, {});
        Expect(!incompatible_dflash_result.cache_hit &&
                   !incompatible_dflash_result.cache_disk_hit,
               "changed DFlash artifact fingerprint must be a cold miss");
        Expect(incompatible_dflash_result.tokens == direct_dflash_continuation,
               "DFlash compatibility miss changed cold execution");
      }
    }

    // Prime exactly one live frontier. Earlier repeated requests can leave
    // two equivalent live sessions, legitimately avoiding both restore copies.
    Expect(LoadBackend(backend, model, &error, context, 2), error);
    Expect(backend.chat(cache_request(messages), 2, {}).tokens == direct_chat,
           "fork fixture must start at the qualified root");
    auto continuation_request = cache_request(continued_messages);
    continuation_request.client_id = "qwen-snapshot-branch-a";
    auto fork_request = cache_request(forked_messages);
    fork_request.client_id = "qwen-snapshot-branch-b";
    auto pending_continuation =
        backend.start_chat(continuation_request, 2, 0.0F);
    auto pending_fork = backend.start_chat(fork_request, 2, 0.0F);
    Expect(pending_continuation != nullptr && pending_fork != nullptr,
           "concurrent Qwen snapshot branches are admitted");
    const auto http_continuation = pending_continuation->Wait();
    const auto http_fork = pending_fork->Wait();

    const auto root_tokens = chat_prompt.size();
    for (const auto* result : {&http_continuation, &http_fork}) {
      Expect(result->cache_hit,
             "concurrent Qwen branch must restore the retained root");
      Expect(result->cached_prompt_tokens >= root_tokens,
             "Qwen branches retain at least the shared prompt frontier");
      Expect(result->cached_prompt_tokens < result->prompt_tokens,
             "Qwen branches prefill only their suffix");
      Expect(result->cache_snapshot_bytes > 0,
             "Qwen branches account their new snapshot bytes");
      Expect((result->cache_restore_bytes == 0 ||
              result->cache_restore_ms > 0.0) &&
                 result->cache_snapshot_ms > 0.0,
             "Qwen branches account performed snapshot copies");
    }
    Expect(http_continuation.cache_restore_bytes > 0 ||
               http_fork.cache_restore_bytes > 0,
           "one Qwen branch must restore its immutable prompt snapshot");
    Expect(http_continuation.tokens == direct_continuation,
           "cached Qwen continuation differs from cold full prefill");
    Expect(http_fork.tokens == direct_fork,
           "forked Qwen continuation differs from cold full prefill");

    // The first request must still decode after its peer's bounded prefill
    // completes. Eight outputs can finish before that peer reaches decode.
    // Small chunks also cover bounded prefill before the concurrent decode.
    constexpr std::uint32_t concurrent_output_tokens = 32;
    Expect(LoadBackend(backend, model, &error, context, 2, 8), error);
    gufo::server::ChatRequest concurrent_a({
        {gufo::tokenization::ChatRole::kUser,
         "The quick brown fox jumps over the lazy dog. Explain why this "
         "sentence is commonly used.",
         "", ""},
    });
    concurrent_a.client_id = "batch-a";
    gufo::server::ChatRequest concurrent_b({
        {gufo::tokenization::ChatRole::kUser,
         "Write a concise C++20 implementation of a fixed-capacity ring buffer "
         "with push, pop, front, and size. Explain the invariants.",
         "", ""},
    });
    concurrent_b.client_id = "batch-b";
    const auto rendered_a =
        gufo::tokenization::QwenChatTemplate::Render(concurrent_a.messages);
    const auto rendered_b =
        gufo::tokenization::QwenChatTemplate::Render(concurrent_b.messages);
    Expect(rendered_a.has_value() && rendered_b.has_value(),
           "concurrent chat prompt rendering");
    const auto direct_a =
        GenerateDirect(*direct, model->GetTokenizer().Encode(*rendered_a),
                       concurrent_output_tokens);
    const auto direct_b =
        GenerateDirect(*direct, model->GetTokenizer().Encode(*rendered_b),
                       concurrent_output_tokens);
    Expect(direct_a.size() == concurrent_output_tokens &&
               direct_b.size() == concurrent_output_tokens,
           "concurrency fixtures must retain the complete output budget");

    auto pending_a =
        backend.start_chat(concurrent_a, concurrent_output_tokens, 0.0F);
    auto pending_b =
        backend.start_chat(concurrent_b, concurrent_output_tokens, 0.0F);
    const auto concurrent_result_a = pending_a->Wait();
    const auto concurrent_result_b = pending_b->Wait();
    Expect(concurrent_result_a.tokens == direct_a,
           "concurrent Qwen request A differs from isolated execution");
    Expect(concurrent_result_b.tokens == direct_b,
           "concurrent Qwen request B differs from isolated execution");
    // The first cold prefill uses its optimal geometry. Work overlapping a
    // decoder or its pending snapshot yields; it can grow after that peer ends.
    const auto snapshot_bounded = [](const auto& result) {
      return result.prefill_chunks > 1 && result.max_prefill_chunk_tokens <= 8;
    };
    Expect(concurrent_result_a.active_decode_prefill_chunks +
                       concurrent_result_b.active_decode_prefill_chunks >
                   0 ||
               snapshot_bounded(concurrent_result_a) ||
               snapshot_bounded(concurrent_result_b),
           "concurrent Qwen prefill must yield to decode or snapshot work");
    std::cout << "concurrency tokens=" << concurrent_result_a.tokens.size()
              << ',' << concurrent_result_b.tokens.size()
              << " widths=" << concurrent_result_a.physical_execution_width
              << ',' << concurrent_result_b.physical_execution_width
              << " plans=" << concurrent_result_a.execution_plan << ','
              << concurrent_result_b.execution_plan
              << " queue_ms=" << concurrent_result_a.queue_ms << ','
              << concurrent_result_b.queue_ms << '\n';
    Expect(concurrent_result_a.physical_execution_width == 2 &&
               concurrent_result_b.physical_execution_width == 2,
           "concurrent Qwen requests did not execute through W=2");
    Expect(concurrent_result_a.execution_plan == "batched-w2" &&
               concurrent_result_b.execution_plan == "batched-w2",
           "concurrent Qwen requests did not report the W=2 plan");

    // Retaining this new prompt legitimately allocates a full checkpoint.
    // Establish that retention before measuring cancellation/error cleanup.
    const auto cleanup_root = backend.complete(raw_prompt, 2, 0.0F);
    Expect(cleanup_root.tokens == direct_raw,
           "cleanup fixture must establish the exact reusable prompt");
    HIP_CHECK(hipDeviceSynchronize());
    std::size_t free_before = 0;
    std::size_t total_memory = 0;
    HIP_CHECK(hipMemGetInfo(&free_before, &total_memory));

    std::size_t cancel_checks = 0;
    const auto cancelled =
        backend.complete(raw_prompt, 4, 0.0F, [&cancel_checks] {
          ++cancel_checks;
          return cancel_checks > 2;
        });
    Expect(cancelled.cancelled, "request cancellation must be reported");
    Expect(cancelled.completion_tokens <= 1,
           "cancelled request emitted more than one token");

    bool callback_threw = false;
    std::size_t error_checks = 0;
    try {
      (void)backend.complete(raw_prompt, 4, 0.0F, [&error_checks] {
        ++error_checks;
        if (error_checks > 2) {
          throw std::runtime_error("injected request failure");
        }
        return false;
      });
    } catch (const std::runtime_error& exception) {
      callback_threw =
          std::string_view(exception.what()) == "injected request failure";
    }
    Expect(callback_threw, "injected request error must propagate");

    const auto recovered = backend.complete(raw_prompt, 2, 0.0F);
    Expect(recovered.tokens == direct_raw,
           "session was not reusable after cancellation and error");
    // A failed mutable frontier cannot be reused, but its immutable prompt
    // snapshot remains valid. Exact recovered tokens above qualify either path.

    HIP_CHECK(hipDeviceSynchronize());
    std::size_t free_after = 0;
    HIP_CHECK(hipMemGetInfo(&free_after, &total_memory));
    ExpectStableGpuMemory(free_before, free_after);

    std::cout << "HTTP HIP inference parity and cleanup tests passed.\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "FAIL: " << exception.what() << '\n';
    return 1;
  }
}

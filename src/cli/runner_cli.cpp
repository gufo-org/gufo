#include "src/cli/runner_cli.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/prompt/prompt.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/speculative_settings.hpp"
#include "src/serving/text/text_generation_backend.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/inference_backend.hpp"
#endif

namespace gufo::cli {
namespace {

// Keep automatic choices unset so the model supplies its defaults.
ReasoningOptions PromptReasoningOptions(const PromptOptions& options) {
  ReasoningOptions reasoning;
  reasoning.enabled = options.thinking_mode();
  reasoning.effort = ParseReasoningEffort(options.reasoning_effort);
  if (options.preserve_thinking != "auto")
    reasoning.preserve_thinking = options.preserve_thinking == "on";
  return reasoning;
}

double Seconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

template<typename Options>
bool PrepareFor(const Options& command, const ext::TextProvider& provider,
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

// Splits "<open>reasoning<close>answer" with the request's own delimiters,
// as the server's parsers do.
void SplitReasoning(const std::string& text, const ext::ReasoningMarkup& markup,
                    std::string* thought, std::string* content) {
  const auto close =
      markup.close.empty() ? std::string::npos : text.rfind(markup.close);
  if (close == std::string::npos) {
    *content = text;
    return;
  }
  auto open = markup.open.empty() ? std::string::npos : text.find(markup.open);
  open =
      open == std::string::npos || open > close ? 0 : open + markup.open.size();
  *thought = text.substr(open, close - open);
  *content = text.substr(close + markup.close.size());
  const auto first = content->find_first_not_of(" \t\r\n");
  *content =
      first == std::string::npos ? std::string() : content->substr(first);
}

void AttachImages(const ext::TextPromptOptions& options,
                  ext::ChatMessage& message) {
  for (const auto& path : options.image_paths) {
    std::string error;
    const auto image = platform::ReadOnlyMappedFile::Open(
        std::filesystem::path(std::u8string(path.begin(), path.end())), &error);
    if (!image.valid())
      throw std::runtime_error("Failed to read image '" + path + "': " + error);
    auto bytes = std::make_shared<const std::vector<std::uint8_t>>(
        image.data(), image.data() + image.size());
    message.images.push_back(
        {0, std::move(bytes), ext::ChatMessage::ImageDetail::kAuto});
  }
}

// The mean of `runs` and their sample standard deviation.
std::string FormatRate(const std::vector<double>& runs) {
  const double count = static_cast<double>(runs.size());
  const double mean = std::accumulate(runs.begin(), runs.end(), 0.0) / count;
  double squares = 0.0;
  for (const double run : runs)
    squares += (run - mean) * (run - mean);
  const double deviation =
      runs.size() > 1 ? std::sqrt(squares / (count - 1)) : 0.0;
  return std::format("{:.2f} ± {:.2f}", mean, deviation);
}

#if defined(ENGINE_ENABLE_HIP)
// The server's backend with one session, for the provider's runner. Its
// informational log lines are for servers: a command shows them with --verbose.
template<typename Options>
bool LoadBackend(server::InferenceBackend* backend, const Options& opt,
                 const std::string& vision_model,
                 std::chrono::steady_clock::time_point start) {
  if (!opt.verbose)
    server::Logger::SetLevel(server::LogLevel::kWarn);
  std::string error;
  const bool loaded = backend->load(
      opt.model_path, &error, opt.max_context, 1, {}, {}, {}, vision_model, {},
      false,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* message) {
        return PrepareRunnerOptions(opt, provider, options, message);
      });
  if (!loaded) {
    std::cerr << "Error loading model '" << opt.model_path << "': " << error
              << "\n";
    return false;
  }
  std::cerr << "Model loaded in " << Seconds(start) << " s\n";
  return true;
}

void PrintStats(const server::TextGenerationBackend::Result& result) {
  const double prefill = result.prefill_ms > 0
                             ? result.prompt_tokens / (result.prefill_ms / 1000)
                             : 0;
  const double decode =
      result.decode_ms > 0 && result.completion_tokens > 1
          ? (result.completion_tokens - 1) / (result.decode_ms / 1000)
          : 0;
  std::cerr << "\n[" << result.prompt_tokens << " prompt tokens, "
            << result.completion_tokens << " generated; prefill " << prefill
            << " tok/s, decode " << decode << " tok/s]\n";
  if (result.draft_rounds > 0) {
    std::cerr << "[Speculative]: cycles=" << result.draft_rounds
              << " drafted=" << result.draft_tokens
              << " accepted=" << result.draft_accepted_tokens
              << " lookup_proposed=" << result.lookup_tokens
              << " lookup_accepted=" << result.lookup_accepted_tokens << '\n';
  }
}

#endif

}  // namespace

bool PrepareRunnerOptions(const ext::TextPromptOptions& command,
                          const ext::TextProvider& provider,
                          ext::TextRunnerOptions* options, std::string* error) {
  return PrepareFor(command, provider, options, error);
}

bool PrepareRunnerOptions(const ext::TextBenchOptions& command,
                          const ext::TextProvider& provider,
                          ext::TextRunnerOptions* options, std::string* error) {
  return PrepareFor(command, provider, options, error);
}

server::TextGenerationBackend::Result RunPromptSession(
    server::TextGenerationBackend& backend, const ext::TextPromptOptions& opt,
    std::ostream& out) {
  const auto print = [&out](const server::TokenPiece& piece) {
    out << piece.text << std::flush;
    return true;
  };
  if (!opt.use_chat_template) {
    if (!opt.image_paths.empty())
      throw std::invalid_argument("--raw cannot be used with --image");
    return backend.complete(opt.prompt_text, opt.max_tokens, opt.sampling, {},
                            print);
  }
  server::ChatRequest request;
  if (!opt.system_prompt.empty())
    request.messages.emplace_back(ext::ChatRole::kSystem, opt.system_prompt);
  request.messages.emplace_back(ext::ChatRole::kUser, opt.prompt_text);
  AttachImages(opt, request.messages.back());
  request.add_vision_id = opt.add_vision_id;
  request.reasoning = PromptReasoningOptions(opt);
  return backend.chat(request, opt.max_tokens, opt.sampling, {}, print);
}

int RunChatSession(server::TextGenerationBackend& backend,
                   const ext::TextPromptOptions& opt, std::istream& in,
                   std::ostream& out, const ChatResultCallback& on_result) {
  server::ChatRequest request;
  request.reasoning = PromptReasoningOptions(opt);
  request.add_vision_id = opt.add_vision_id;
  if (!opt.system_prompt.empty())
    request.messages.emplace_back(ext::ChatRole::kSystem, opt.system_prompt);
  const auto print = [&out](const server::TokenPiece& piece) {
    out << piece.text << std::flush;
    return true;
  };
  bool first_turn = true;
  for (std::string line;;) {
    out << "\n> " << std::flush;
    if (!std::getline(in, line) || line == "/exit" || line == "/quit")
      break;
    if (line.empty())
      continue;
    request.messages.emplace_back(ext::ChatRole::kUser, line);
    if (first_turn)
      AttachImages(opt, request.messages.back());
    first_turn = false;
    // Streamed: without it the scheduler hands Wait no pieces to print.
    const auto pending =
        backend.start_chat(request, opt.max_tokens, opt.sampling, {},
                           /*stream_output=*/true);
    const auto result = pending->Wait(print);
    std::string thought, content;
    SplitReasoning(result.text, pending->ReasoningDelimiters(), &thought,
                   &content);
    request.messages.emplace_back(ext::ChatRole::kAssistant, content,
                                  std::string(), thought);
    out << "\n";
    if (on_result)
      on_result(result);
  }
  return 0;
}

int RunRunnerPrompt(const ext::TextPromptOptions& opt,
                    std::chrono::steady_clock::time_point start) {
#if defined(ENGINE_ENABLE_HIP)
  try {
    server::InferenceBackend backend;
    if (!LoadBackend(&backend, opt, opt.vision_model_path, start))
      return 1;
    const auto result = RunPromptSession(backend, opt, std::cout);
    std::cout << "\n";
    if (opt.verbose)
      PrintStats(result);
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "\nError: " << exception.what() << "\n";
    return 1;
  }
#else
  (void)opt;
  (void)start;
  std::cerr << "Error: this build has no GPU engine\n";
  return 1;
#endif
}

int RunRunnerChat(const ext::TextPromptOptions& opt,
                  std::chrono::steady_clock::time_point start) {
#if defined(ENGINE_ENABLE_HIP)
  try {
    server::InferenceBackend backend;
    if (!LoadBackend(&backend, opt, opt.vision_model_path, start))
      return 1;
    return RunChatSession(backend, opt, std::cin, std::cout,
                          [&](const server::TextGenerationBackend::Result& r) {
                            if (opt.verbose)
                              PrintStats(r);
                          });
  } catch (const std::exception& exception) {
    std::cerr << "\nError: " << exception.what() << "\n";
    return 1;
  }
#else
  (void)opt;
  (void)start;
  std::cerr << "Error: this build has no GPU engine\n";
  return 1;
#endif
}

void RunBenchSession(server::TextGenerationBackend& backend,
                     const ext::TextBenchOptions& opt, std::ostream& out) {
  // A prompt of exactly `tokens` tokens, from repeated text.
  const auto prompt_of = [&](std::size_t tokens) {
    if (backend.count_tokens({}) >= tokens)
      return std::string{};
    // Each count re-tokenizes the entire prefix. Bracket the number of
    // complete phrases by doubling, then trim just the last phrase as
    // before. A tokenizer can merge tokens as a word grows, so search at
    // phrase boundaries, not at arbitrary byte offsets.
    constexpr std::string_view phrase =
        " the quick brown fox jumps over the lazy dog";
    std::string text(phrase);
    std::size_t low = 0, high = 1;
    while (backend.count_tokens(text) < tokens) {
      low = high;
      text += text;
      high *= 2;
    }
    while (high - low > 1) {
      const auto mid = low + (high - low) / 2;
      if (backend.count_tokens(
              std::string_view(text).substr(0, mid * phrase.size())) < tokens)
        low = mid;
      else
        high = mid;
    }
    text.resize(high * phrase.size());
    while (!text.empty() && backend.count_tokens(text) > tokens)
      text.pop_back();
    return text;
  };

  const std::string model = backend.model_id();
  const std::size_t width = std::max<std::size_t>(model.size(), 5);
  const auto print_row = [&](std::string_view name, std::string_view test,
                             std::string_view rate) {
    out << std::format("| {:<{}} | {:>18} | {:>21} |\n", name, width, test,
                       rate)
        << std::flush;
  };
  print_row("model", "test", "t/s");
  print_row(std::string(width, '-'), std::string(18, '-'),
            std::string(21, '-'));

  const bool adapted = !opt.lora.files.empty();
  // Without `capture` a request takes no checkpoint, which could split a
  // prefill pass.
  const auto run = [&](const std::string& prompt, std::size_t generated,
                       bool reuse, bool capture) {
    return backend
        .start_complete(prompt, generated, opt.sampling, {}, false,
                        /*ignore_eos=*/true, "bench", {}, false,
                        /*cache_prompt=*/reuse, /*cache_persist=*/false,
                        /*cache_capture=*/capture)
        ->Wait();
  };
  const auto report = [&](std::string_view axis, std::size_t tokens,
                          std::size_t depth, const std::vector<double>& runs) {
    auto test = std::format("{}{}", axis, tokens);
    if (depth > 0)
      test += std::format(" @ d{}", depth);
    print_row(model, test,
              runs.empty() ? (adapted ? "n/a" : "0") : FormatRate(runs));
  };

  // Generation without a context continues a prompt this long.
  constexpr std::size_t kSeedTokens = 16;
  // Tokens every prompt starts with, such as a beginning-of-sequence token.
  const std::size_t framing = backend.count_tokens({});
  // The first pass of each test is not timed: it prepares the kernels of its
  // shape, and a draft model's calibration settles.
  const std::size_t passes = std::max<std::size_t>(opt.repetitions, 1) + 1;
  for (const auto depth : opt.n_depths) {
    const std::string context = depth > 0 ? prompt_of(depth) : std::string{};
    // Runs `prompt` after the context, which the session already holds: it is
    // prefilled here the first time and restored from the prompt cache later.
    const auto measure = [&](const std::string& prompt, std::size_t prompted,
                             std::size_t generated) {
      if (depth > 0)
        (void)run(context, 1, /*reuse=*/true, /*capture=*/true);
      auto result = run(context + prompt, generated, /*reuse=*/depth > 0,
                        /*capture=*/false);
      if (adapted && (result.prompt_tokens != depth + prompted ||
                      result.completion_tokens != generated))
        throw std::runtime_error(
            "benchmark requested " + std::to_string(depth + prompted) +
            " prompt and " + std::to_string(generated) +
            " generated tokens, ran " + std::to_string(result.prompt_tokens) +
            " and " + std::to_string(result.completion_tokens));
      return result;
    };

    for (const auto n_prompt : opt.n_prompts) {
      const std::string prompt =
          prompt_of(n_prompt + (depth > 0 ? framing : 0));
      std::vector<double> runs;
      for (std::size_t pass = 0; pass < passes; ++pass) {
        const auto result = measure(prompt, n_prompt, 1);
        const auto held = result.cached_prompt_tokens;
        // A model may continue from a boundary slightly before the context's
        // end. Anything less is another depth than the row's.
        if (depth > 0 &&
            (held == 0 || held + sched::kPrefillUnitTokens < depth))
          throw std::runtime_error(
              "benchmark needs " + std::to_string(depth) +
              " tokens of context, but the prompt cache held " +
              std::to_string(held));
        if (pass > 0 && result.prefill_ms > 0)
          runs.push_back((result.prompt_tokens - held) /
                         (result.prefill_ms / 1000));
      }
      report("pp", n_prompt, depth, runs);
    }
    for (const auto n_gen : opt.n_gens) {
      const std::size_t seed = depth > 0 ? 0 : kSeedTokens;
      const std::string prompt = depth > 0 ? std::string{} : prompt_of(seed);
      std::vector<double> runs;
      for (std::size_t pass = 0; pass < passes; ++pass) {
        const auto result = measure(prompt, seed, n_gen);
        if (pass > 0 && result.completion_tokens > 1 && result.decode_ms > 0)
          runs.push_back((result.completion_tokens - 1) /
                         (result.decode_ms / 1000));
      }
      report("tg", n_gen, depth, runs);
    }
  }
}

int RunRunnerBench(const ext::TextBenchOptions& opt,
                   std::chrono::steady_clock::time_point start) {
#if defined(ENGINE_ENABLE_HIP)
  try {
    server::InferenceBackend backend;
    if (!LoadBackend(&backend, opt, {}, start))
      return 1;
    RunBenchSession(backend, opt, std::cout);
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "\nError: " << exception.what() << "\n";
    return 1;
  }
#else
  (void)opt;
  (void)start;
  std::cerr << "Error: this build has no GPU engine\n";
  return 1;
#endif
}

}  // namespace gufo::cli

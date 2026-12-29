// `gufo prompt`, `gufo chat` and `gufo bench` with models that need no
// weights: the Rust `main` and dispatcher, the C++ side of the three commands,
// and this file in place of src/serving/program/model/cpp/program_host.cpp, the
// built extensions and the engine
// (src/serving/program/model/cpp/load_text_engine.cpp). program_test.py runs
// it.
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "gufo/extension_manager.h"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/load_text_engine.hpp"
#include "src/serving/program/model/cpp/loaded_text.hpp"
#include "src/serving/program/model/cpp/program_host.hpp"
#include "tests/support/text/scripted_text.hpp"

namespace {

using namespace gufo;
using server::TextGenerationBackend;

// What a driver, a runner's factory and the engine received, on stdout.
std::ostream& Log(std::string_view what) {
  return std::cout << "# " << what;
}

struct Quoted {
  std::string_view text;
};

std::ostream& operator<<(std::ostream& out, Quoted value) {
  out << '"';
  if (value.text.size() > 200)
    return out << value.text.substr(0, 60) << "\"... " << value.text.size()
               << " bytes";
  for (const char c : value.text) {
    if (c == '\n')
      out << "\\n";
    else
      out << c;
  }
  return out << '"';
}

void Print(const ext::ParsedOptions& options) {
  for (const auto& [name, value] : options) {
    Log("option ") << name << "=";
    std::visit([](const auto& v) { std::cout << v << "\n"; }, value);
  }
}

void Print(const ext::TextLoraOptions& lora) {
  for (const auto& file : lora.files)
    Log("lora ") << file.path << " scale=" << file.scale
                 << " kind=" << static_cast<int>(file.kind) << "\n";
  if (lora.init_without_apply)
    Log("lora without apply\n");
}

std::string Describe(const sampling::SamplingConfig& s) {
  std::ostringstream out;
  out << "temperature=" << s.temperature << " top_k=" << s.top_k
      << " top_p=" << s.top_p << " min_p=" << s.min_p
      << " min_keep=" << s.min_keep << " seed=" << s.seed
      << " repeat=" << s.repeat_penalty << "/" << s.repeat_last_n
      << " frequency=" << s.frequency_penalty
      << " presence=" << s.presence_penalty;
  return out.str();
}

// Only settings that are not the engine's own.
void Print(const sampling::SamplingConfig& sampling) {
  if (const auto text = Describe(sampling); text != Describe({}))
    Log("sampling ") << text << "\n";
}

template<typename Options>
void PrintDraft(const Options& o) {
  Log("draft backend=") << Quoted{o.speculative_backend}
                        << " mtp=" << Quoted{o.mtp_model_path}
                        << " dflash=" << Quoted{o.dflash_model_path}
                        << " dspark=" << Quoted{o.dspark_model_path}
                        << " tokens=" << o.min_draft_tokens << ".."
                        << o.draft_tokens
                        << " policy=" << Quoted{o.draft_policy} << "\n";
}

int Drive(const char* command, const ext::TextPromptOptions& o,
          const core::GgufReader& reader,
          std::chrono::steady_clock::time_point start) {
  const auto& given = o.sampling_supplied;
  Log(command) << " driver, model " << o.model_path << " of "
               << reader.GetMetadataString("general.architecture").value_or("")
               << (start > std::chrono::steady_clock::now() ? " from the future"
                                                            : "")
               << "\n";
  Log("context=") << o.max_context << " vision=" << Quoted{o.vision_model_path}
                  << " vision_id=" << o.add_vision_id
                  << " max_tokens=" << o.max_tokens
                  << " display=" << o.display_prompt
                  << " template=" << o.use_chat_template
                  << " verbose=" << o.verbose << " cpu=" << o.force_cpu << "\n";
  for (const auto& image : o.image_paths)
    Log("image ") << image << "\n";
  Log("prompt=") << Quoted{o.prompt_text} << " file=" << Quoted{o.prompt_file}
                 << " system=" << Quoted{o.system_prompt} << "\n";
  Log("think=") << o.reasoning_mode << " effort=" << o.reasoning_effort
                << " preserve=" << o.preserve_thinking << "\n";
  Print(o.sampling);
  Log("given ") << given.temperature << given.top_k << given.top_p
                << given.min_p << given.min_keep << given.seed
                << given.repeat_penalty << given.repeat_last_n
                << given.frequency_penalty << given.presence_penalty << "\n";
  PrintDraft(o);
  Print(o.provider_options);
  Print(o.lora);
  return 42;
}

int DrivePrompt(const ext::TextPromptOptions& options,
                const core::GgufReader& reader,
                std::chrono::steady_clock::time_point start) {
  return Drive("prompt", options, reader, start);
}

int DriveChat(const ext::TextPromptOptions& options,
              const core::GgufReader& reader,
              std::chrono::steady_clock::time_point start) {
  return Drive("chat", options, reader, start);
}

int DriveBench(const ext::TextBenchOptions& o,
               const std::shared_ptr<const core::GgufReader>& reader,
               std::chrono::steady_clock::time_point start) {
  Log("bench driver, model ")
      << o.model_path << " of "
      << reader->GetMetadataString("general.architecture").value_or("")
      << (start > std::chrono::steady_clock::now() ? " from the future" : "")
      << "\n";
  const auto list = [](const char* name,
                       const std::vector<std::size_t>& values) {
    Log(name);
    for (const auto value : values)
      std::cout << " " << value;
    std::cout << "\n";
  };
  list("prompts", o.n_prompts);
  list("generations", o.n_gens);
  list("depths", o.n_depths);
  list("concurrency", o.concurrency);
  Log("context=") << o.max_context << " repetitions=" << o.repetitions
                  << " validate=" << o.validate_prefill_tokens
                  << " yarn=" << o.enable_yarn << " verbose=" << o.verbose
                  << "\n";
  Print(o.sampling);
  PrintDraft(o);
  Print(o.provider_options);
  Print(o.lora);
  return 42;
}

// A GGUF belongs to the provider named as its architecture, a directory to
// the one whose name it holds as a file.
bool Is(const core::GgufReader& reader, std::string_view architecture) {
  return reader.GetMetadataString("general.architecture") == architecture;
}

bool Holds(std::string_view root, std::string_view name) {
  std::error_code error;
  return std::filesystem::is_regular_file(
      std::filesystem::path(root) / std::string(name), error);
}

std::shared_ptr<ext::TextModelRunner> NoRunner(const ext::TextRunnerOptions&,
                                               std::string*) {
  // The engine of this program answers itself.
  std::abort();
}

std::optional<sampling::TextSamplingDefaults> Defaults(
    const core::GgufReader& reader) {
  sampling::TextSamplingDefaults defaults;
  defaults.thinking_unspecified = {.temperature = 0.75F, .top_k = 7};
  defaults.thinking_enabled = {.temperature = 0.25F, .top_k = 5};
  defaults.thinking_disabled = {.temperature = 0.5F, .top_k = 6};
  if (reader.GetMetadataUint32("fixture.invalid"))
    defaults.thinking_unspecified.temperature = -1.0F;
  if (reader.GetMetadataUint32("fixture.silent"))
    return std::nullopt;
  return defaults;
}

// `prompt` or `chat`, from the program's arguments.
std::string command;

/// The model the engine loads. It logs every request and answers with a text
/// the request selects; its times are fixed.
class Toy final : public TextGenerationBackend {
public:
  // `capped` stops a run at 9 tokens. The prompt cache gives back `lost`
  // tokens fewer than it was given.
  Toy(bool capped, std::size_t lost) : capped_(capped), lost_(lost) {}
  Toy(const Toy&) = delete;
  Toy& operator=(const Toy&) = delete;
  ~Toy() override { std::cerr << "# freed\n"; }

  std::string model_id() const override { return "toy"; }
  bool ready() const override { return true; }
  // A start token, then one for each started four bytes.
  std::size_t count_tokens(std::string_view text) const override {
    if (++counted_ > 400)
      throw std::runtime_error("too many token counts");
    return 1 + (text.size() + 3) / 4;
  }
  std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override {
    return std::vector<std::uint32_t>(count_tokens(text));
  }

  Result complete(std::string_view, std::size_t,
                  const sampling::SamplingConfig&, const CancellationCheck&,
                  const TokenCallback&, std::string_view,
                  const std::vector<std::string>&, bool, bool, bool) override {
    // The commands start their requests.
    std::abort();
  }

  Result chat(const ext::ChatRequest&, std::size_t,
              const sampling::SamplingConfig&, const CancellationCheck&,
              const TokenCallback&) override {
    std::abort();
  }

  std::shared_ptr<GenerationRequest> start_chat(
      const ext::ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling, const CancellationCheck&,
      bool stream) override {
    // `gufo prompt` asks for one answer, `gufo chat` for each turn's.
    LogChat(!stream               ? "buffered chat"
            : command == "prompt" ? "chat"
                                  : "streamed chat",
            request, max_tokens, sampling);
    if (request.messages.back().content == "refuse")
      throw std::runtime_error("the toy model refused the request");
    return std::make_shared<Turn>(*this, request.messages.back().content);
  }

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling, const CancellationCheck&,
      bool stream, bool ignore_eos, std::string_view client,
      const std::vector<std::string>&, bool progress, bool cache, bool persist,
      bool capture, std::span<const ext::TextLoraScale>) override {
    if (stream && !ignore_eos) {
      Log("complete ") << Quoted{prompt} << " max_tokens=" << max_tokens
                       << " client=" << client << " cache=" << cache << persist
                       << "\n";
      Print(sampling);
      return std::make_shared<Turn>(*this, std::string(prompt));
    }
    Log("run ") << Quoted{prompt} << " max_tokens=" << max_tokens
                << " stream=" << stream << " ignore_eos=" << ignore_eos
                << " client=" << client << " progress=" << progress
                << " cache=" << cache << persist << capture << " after "
                << counted_ << " counts\n";
    Print(sampling);
    if (max_tokens == 99)
      (void)std::raise(SIGINT);
    // Runs of one workload take 30, 10 and 20 ms per token in turn.
    static constexpr double kTimes[] = {30, 10, 20};
    const double time = kTimes[runs_++ % 3];
    Result result;
    result.prompt_tokens = count_tokens(prompt);
    result.completion_tokens = capped_ && max_tokens > 9 ? 9 : max_tokens;
    if (cache && prompt.starts_with(context_)) {
      const auto held = 1 + (context_.size() + 3) / 4;
      result.cached_prompt_tokens = held > lost_ ? held - lost_ : 0;
    }
    if (capture)
      context_ = prompt;
    result.prefill_ms = time *
                        static_cast<double>(result.prompt_tokens -
                                            result.cached_prompt_tokens) /
                        100;
    result.decode_ms =
        time * static_cast<double>(result.completion_tokens - 1) / 3;
    return std::make_shared<Run>(result);
  }

private:
  class Run final : public GenerationRequest {
  public:
    explicit Run(Result result) : result_(std::move(result)) {}
    Result Wait(const TokenCallback& print, const ProgressCallback&,
                const StartCallback&) override {
      if (print)
        Log("this run has no reader\n");
      return result_;
    }
    void Cancel() noexcept override {}

  private:
    Result result_;
  };

  class Turn final : public GenerationRequest {
  public:
    Turn(const Toy& toy, std::string text)
        : toy_(toy), text_(std::move(text)) {}
    Result Wait(const TokenCallback& print, const ProgressCallback&,
                const StartCallback&) override {
      return toy_.Answer(text_, print);
    }
    void Cancel() noexcept override {}
    ext::ReasoningMarkup ReasoningDelimiters() const override {
      if (text_.starts_with("plain"))
        return {"", ""};
      if (text_.starts_with("unopened"))
        return {"", "</think>"};
      if (text_.starts_with("other"))
        return {"[why]", "[so]"};
      return {"<think>", "</think>"};
    }

  private:
    const Toy& toy_;
    std::string text_;
  };

  static void LogChat(const char* what, const ext::ChatRequest& request,
                      std::size_t max_tokens,
                      const sampling::SamplingConfig& sampling) {
    const auto& reasoning = request.reasoning;
    const auto flag = [](const std::optional<bool>& value) {
      return !value ? "unset" : *value ? "on" : "off";
    };
    Log(what) << " max_tokens=" << max_tokens
              << " think=" << flag(reasoning.enabled) << " effort="
              << (reasoning.effort ? static_cast<int>(*reasoning.effort) : -1)
              << " preserve=" << flag(reasoning.preserve_thinking)
              << " vision_id=" << request.add_vision_id << "\n";
    for (const auto& message : request.messages) {
      Log("  role ") << static_cast<int>(message.role) << " "
                     << Quoted{message.content} << " reasoning "
                     << Quoted{message.thought};
      for (const auto& image : message.images)
        std::cout << " image "
                  << Quoted{{reinterpret_cast<const char*>(image.bytes->data()),
                             image.bytes->size()}}
                  << " at " << image.offset << " detail "
                  << static_cast<int>(image.detail);
      std::cout << "\n";
    }
    Print(sampling);
  }

  Result Answer(std::string_view prompt, const TokenCallback& print) const {
    static const std::map<std::string, std::vector<std::string>, std::less<>>
        kAnswers = {
            {"think", {"<think>why", " so", "</think>", " \r\n\t", "Because"}},
            {"think split",
             {"<", "thi", "nk>w", "hy <", "/thi", "nk", ">\n", "Because",
              " <"}},
            {"think twice",
             {"<think>a</think>b", "<think>c</think>", "d<think>"}},
            {"only think", {"<think>why</think>", " \n"}},
            {"unfinished", {"<think>why"}},
            {"unopened", {"why</think>So."}},
            {"late", {"x</think>y<think>z"}},
            {"other", {"[why]a[so] b"}},
            {"plain", {"<think>a</think>b"}},
            {"nothing", {}},
            {"interrupt", {"half an", " answer", "never"}},
            {"bytes", {"caf\xc3", "\xa9 ", "\xff", std::string("\0.", 2)}},
        };
    if (prompt == "fail") {
      (void)print("half an ans");
      throw std::runtime_error("the toy model failed");
    }
    Result result;
    const auto found = kAnswers.find(prompt);
    const auto pieces =
        found != kAnswers.end()
            ? found->second
            : std::vector<std::string>{"You said ", std::string(prompt), "."};
    for (const auto& piece : pieces) {
      result.text += piece;
      if (!print(piece))
        std::abort();
      // Ctrl-C after the second piece.
      if (piece == " answer")
        (void)std::raise(SIGINT);
    }
    result.prompt_tokens = 1 + (prompt.size() + 3) / 4;
    result.completion_tokens = pieces.size();
    if (prompt != "nothing") {
      result.prefill_ms = 12.5;
      result.decode_ms = 0.3;
    }
    if (prompt == "large") {
      result.prompt_tokens = 123456789;
      result.prefill_ms = 7;
      result.decode_ms = 7e9;
    }
    if (prompt.starts_with("think")) {
      result.draft_rounds = 3;
      result.draft_tokens = 21;
      result.draft_accepted_tokens = 8;
      result.lookup_tokens = 5;
      result.lookup_accepted_tokens = 4;
    }
    return result;
  }

  bool capped_;
  std::size_t lost_;
  std::string context_;
  mutable std::size_t counted_ = 0;
  std::size_t runs_ = 0;
};

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// Callbacks of the other commands: the dispatcher asks for all of them.
template<typename Function>
struct Unused;
template<typename Result, typename... Arguments>
struct Unused<Result (*)(Arguments...)> {
  static Result Call(Arguments...) { std::abort(); }
};

template<typename Function>
void Fill(Function*& callback) {
  if (callback == nullptr)
    callback = &Unused<Function*>::Call;
}

template<typename... Callbacks>
void FillAll(Callbacks&... callbacks) {
  (Fill(callbacks), ...);
}

}  // namespace

bool gufo::cli::HasTextEngine() {
  return std::getenv("FIXTURE_NO_ENGINE") == nullptr;
}

gufo::cli::TextEngine gufo::cli::LoadTextEngine(
    const std::string& model_path, std::uint32_t max_context,
    const std::string& vision_model, const PrepareTextRunner& prepare,
    std::string* error) {
  std::shared_ptr<const core::GgufReader> reader;
  const ext::TextProvider* provider = nullptr;
  if (!ext::ProbeModelDirectory(model_path, &provider)) {
    reader = core::GgufReader::OpenFile(model_path, error,
                                        {.allow_unsized_tensors = true});
    provider = ext::ProbeTextProvider(*reader);
  }
  ext::TextRunnerOptions options{.model_path = model_path,
                                 .reader = reader,
                                 .max_context = max_context,
                                 .session_count = 1,
                                 .vision_model_path = vision_model};
  if (!prepare(*provider, &options, error))
    return {};
  const auto& draft = options.speculative;
  Log("load ") << model_path << " with " << provider->id
               << " context=" << max_context
               << " vision=" << Quoted{vision_model}
               << (server::Logger::Level() == server::LogLevel::kInfo
                       ? " with the server's log"
                       : "")
               << "\n";
  Log("draft backend=") << static_cast<int>(draft.backend)
                        << " off=" << draft.off
                        << " model=" << Quoted{draft.draft_model_path}
                        << " tokens=" << draft.min_draft_tokens << ".."
                        << draft.max_draft_tokens
                        << " policy=" << Quoted{draft.draft_policy} << "\n";
  Print(options.provider_options);
  Print(options.lora);
  if (reader && reader->GetMetadataUint32("fixture.refused")) {
    *error = "the toy model has no room";
    return {};
  }
  if (reader && reader->GetMetadataUint32("fixture.broken"))
    throw std::runtime_error("the toy model broke");
  const auto toy = std::make_shared<Toy>(
      reader && reader->GetMetadataUint32("fixture.capped").has_value(),
      reader ? reader->GetMetadataUint32("fixture.lost").value_or(0) : 0);
  const auto text = std::make_shared<server::ScriptedText>(toy);
  return {.backend = {text, text->get()},
          .new_chat = server::ScriptedText::NewChat,
          .model_id = toy->model_id()};
}

void gufo::ext::RegisterBuiltExtensions(gufo::ext::Registry& registry) {
  const std::vector<std::string> all = {"prompt", "chat", "bench"};
  registry.BeginExtension({.name = "fixture", .version = "1", .source = ""});
  registry.AddProvider({
      .id = "driven",
      .keys = {"gguf:driven"},
      .options =
          {{"--fixture-flag", OptionType::kBoolean, all, "A switch"},
           {"--fixture-count", OptionType::kInteger, all, ""},
           {"--fixture-scale", OptionType::kNumber, {"prompt", "chat"}, ""},
           {"--draft-tokens", OptionType::kInteger, all, "Core's"}},
  });
  registry.AddProvider({
      .id = "run",
      .keys = {"gguf:run"},
      .options = {{"--run-only", OptionType::kString, all, ""},
                  {"--fixture-count", OptionType::kInteger, all, ""}},
  });
  registry.AddTextProvider({
      .id = "driven",
      .probe_gguf = +[](const core::GgufReader& r) { return Is(r, "driven"); },
      .create = NoRunner,
      .bench_driver = DriveBench,
      .prompt_driver = DrivePrompt,
      .chat_driver = DriveChat,
      .sampling_defaults = Defaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 2,
                                .draft_policy = "calibrated",
                                .draft_policies = {"calibrated"}}},
  });
  // Without a runner; the only one that measures simultaneous requests.
  registry.AddTextProvider({
      .id = "drivers-only",
      .probe_gguf =
          +[](const core::GgufReader& r) { return Is(r, "drivers-only"); },
      .bench_driver = DriveBench,
      .prompt_driver = DrivePrompt,
      .chat_driver = DriveChat,
      .bench_concurrency = true,
  });
  registry.AddTextProvider({
      .id = "run",
      .probe = +[](std::string_view root) { return Holds(root, "run"); },
      .probe_gguf = +[](const core::GgufReader& r) { return Is(r, "run"); },
      .create = NoRunner,
      .sampling_defaults = Defaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 5,
                                .min_draft_tokens = 3,
                                .draft_policy = "calibrated",
                                .draft_policies = {"calibrated"}},
                               {.backend = "dspark",
                                .max_draft_tokens = 1,
                                .min_draft_tokens = 2}},
  });
  registry.AddTextProvider({
      .id = "nothing",
      .probe_gguf = +[](const core::GgufReader& r) { return Is(r, "nothing"); },
  });
  registry.AddTextProvider({
      .id = "unsized",
      .probe_gguf = +[](const core::GgufReader& r) { return Is(r, "unsized"); },
      .bench_driver = DriveBench,
      .prompt_driver = DrivePrompt,
      .chat_driver = DriveChat,
      .accepts_unsized_tensors = true,
  });
}

void GufoCliArgument(const char* argument, void* context,
                     GufoCliArgumentFn add) noexcept {
  const std::string_view given = argument;
  if (command.empty() && (given == "prompt" || given == "chat"))
    command = given;
  add(context, reinterpret_cast<const std::uint8_t*>(argument),
      std::string_view(argument).size());
}

std::int32_t GufoCliWithHost(void* context, GufoCliRunFn run) noexcept {
  // Rust writes to the same stream.
  std::cout << std::unitbuf;
  const GufoExtensionConfig config{};
  const GufoExtensionHost extensions{};
  GufoCliTranscribeHost transcribe{};
  auto& t = transcribe;
  FillAll(t.create, t.probe, t.find, t.load, t.run, t.facts, t.live_audio,
          t.live_open, t.live_push, t.live_finish, t.live_text, t.free,
          t.native);
  GufoCliHost host{
      .release_version = Bytes("test"),
      .revision = Bytes("test"),
      .text = &cli::kTextHost,
      .extension_config = &config,
      .extension_host = &extensions,
      .model = {
          .list_extensions =
              +[](void* list, GufoCliExtensionListingFn result) {
                const GufoCliExtensionListing none{};
                result(list, &none);
              },
          .open_registry = cli::OpenRegistry,
          .close_registry = cli::CloseRegistry,
          .provider_options = cli::ListProviderOptions,
          .transcribe = &transcribe,
          .stderr_is_terminal = +[] { return false; },
          .flush_output = cli::FlushOutput,
      },
  };
  FillAll(host.model.disable_extension_modules, host.model.video_preset,
          host.model.video_reference_frames, host.model.video_describe,
          host.model.video_generate, host.model.prepare_serve_process,
          host.model.open_server, host.model.close_server,
          host.model.exit_on_signal, host.model.probe_hip, host.model.decide,
          host.model.probe_speak, host.model.catch_interrupt,
          host.model.interrupted, host.model.speak_driver,
          host.model.read_memory, host.model.measure_bandwidth,
          host.model.measure_allocation, host.model.diagnose_machine);
  return run(context, &host);
}

// Host-sampling behavior of the Loom runner against a fake libloom_text_embed
// (fake_embed.cpp): no GPU.
#include <cmath>
#include <cstdlib>
#include <gufo/ext/platform/os_info.hpp>
#include <iostream>
#include <thread>

#include "../loom_runner.cpp"  // the runner's types live in an anonymous namespace
#include "fake_embed.hpp"

using namespace gufo;
using namespace gufo::loom;

static int g_failures = 0;
#define CHECK(...) CheckImpl(__FILE__, __LINE__, #__VA_ARGS__, __VA_ARGS__)
static void CheckImpl(const char* file, int line, const char* text, bool ok,
                      const std::string& note = {}) {
  if (ok)
    return;
  ++g_failures;
  std::cerr << "FAIL " << file << ":" << line << ": " << text << " " << note
            << "\n";
}

namespace {

// Top-level llm_config.json members the next Fixture writes beside "chat".
std::string g_llm_config_extra;
// Top-level model.json members the next Fixture writes, "presets" for one.
std::string g_card_extra;

struct Run {
  std::vector<int> tokens;
  std::vector<std::optional<sampling::TokenLogprobs>> logprobs;
  std::string text;
  std::vector<std::string> pieces;  // per selection, as Gufo streams them
  bool stopped{false};
  std::optional<TextRunnerToken> stop_token;
  std::size_t lookup{0}, lookup_accepted{0};
  std::size_t epochs_host{0}, epochs_device{0}, exported{0};
};

class Fixture {
public:
  explicit Fixture(bool logits = true, std::size_t rows = 2,
                   const std::string& chat = {}, bool speculative_off = false) {
    dir_ = std::filesystem::temp_directory_path() /
           ("loom_runner_test_" + std::to_string(gufo::platform::ProcessId()));
    std::filesystem::create_directories(dir_);
    // A package without "llm.logits" samples on the device.
    std::ofstream(dir_ / "model.json")
        << R"({"schema_version":1,"programs":{},"services":{"chat":{"kind":"text"}},)"
           R"("variants":{"v":{"services":{"chat":{"config":{"llm.card":true)"
        << (logits ? R"(,"llm.logits":false)" : "") << "}}}}}"
        << (g_card_extra.empty() ? "" : "," + g_card_extra) << "}";
    // The package's dialect (llm_config.json "chat", in a package built for
    // this SDK); Hermes JSON by default, no llm_config.json at all for "{}".
    if (chat != "{}")
      std::ofstream(dir_ / "llm_config.json")
          << R"({"sdk":{"hrx_loom":")" LOOM_TEXT_EMBED_HRX_LOOM R"("},"chat":)"
          << (chat.empty() ? R"({"call_format":"hermes"})" : chat)
          << (g_llm_config_extra.empty() ? "" : "," + g_llm_config_extra)
          << "}";
    fake::state().epochs.clear();
    ext::TextRunnerOptions options;
    options.model_path = dir_.string();
    options.session_count = rows;
    options.speculative.off = speculative_off;
    model = std::make_shared<LoomModel>(options);
    runner = std::make_unique<LoomRunner>(model, 0, false, 0);
    pool = std::make_shared<RowPool>();
    pool->used.assign(rows, false);
  }
  ~Fixture() { std::filesystem::remove_all(dir_); }

  // One request on `row`: prefill the prompt, then decode up to `max_tokens`
  // the way Gufo's pool does (Accept after each returned selection).
  Run Generate(std::uint32_t row, sampling::SamplingConfig config,
               std::size_t max_tokens,
               ext::ChatRequest request = DefaultRequest()) {
    auto slot = std::make_unique<LoomSlot>(row, pool);
    loom_text_embed_decoder_t* decoder = nullptr;
    loom_text_embed_decoder_open(model->embed(), &decoder);
    LoomState state(*slot, decoder);
    state.SetStopAtEos(true);
    auto prepared = runner->PreparePrompt(request);
    CHECK(prepared.has_value());
    runner->SetPromptContext(state, prepared->context);
    const auto& prompt = prepared->tokens;
    std::size_t offset = 0;
    while (true) {
      const auto step = runner->Prefill(state, prompt, offset, 64);
      offset += step.consumed_tokens;
      if (step.decode_ready)
        break;
    }
    const auto before = fake::state().epochs.size();
    sampling::SamplerState sampler(config,
                                   std::span<const sampling::TokenId>());
    Run run;
    for (std::size_t n = 0; n < max_tokens && !run.stopped;) {
      const ext::TextRunnerDecode decode{state, max_tokens - n, sampler};
      auto steps = runner->DecodeBatch(std::span(&decode, 1));
      auto& step = steps.front();
      if (step.failure)
        std::rethrow_exception(step.failure);
      for (auto& selection : step.selections) {
        try {
          sampler.Accept(selection.token);
        } catch (const std::exception& error) {
          std::cerr << "accept failed after '" << run.text << "' token "
                    << selection.token << " ('" << selection.piece
                    << "'): " << error.what() << "\n";
          throw;
        }
        run.tokens.push_back(static_cast<int>(selection.token));
        run.logprobs.push_back(selection.logprobs);
        run.text += selection.piece;
        run.pieces.push_back(selection.piece);
        ++n;
      }
      run.stopped = step.stop;
      run.stop_token = step.stop_token;
      run.lookup += step.lookup_tokens;
      run.lookup_accepted += step.lookup_accepted_tokens;
      if (step.selections.empty() && !step.stop)
        break;
    }
    const auto& epochs = fake::state().epochs;
    for (std::size_t i = before; i < epochs.size(); ++i) {
      (epochs[i].host_tokens ? run.epochs_host : run.epochs_device)++;
      for (const bool e : epochs[i].exported)
        run.exported += e;
    }
    return run;
  }

  static ext::ChatRequest DefaultRequest() {
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser, "Hi");
    return request;
  }

  std::filesystem::path dir_;
  std::shared_ptr<LoomModel> model;
  std::unique_ptr<LoomRunner> runner;
  std::shared_ptr<RowPool> pool;
};

// Row: a sharp peak at token (last*7 + position*3 + 11) % 200 + 32 (printable
// range), then a smoother falloff; EOS never wins.
void PeakScript(int last, int position, float* out) {
  const int target = (last * 7 + position * 3 + 11) % 90 + 32;
  for (int v = 0; v < fake::kBytes; ++v) {
    const float d = static_cast<float>(v - target);
    out[v] = -0.05F * d * d;
  }
  out[fake::kEos] = -50.0F;
}

int DevicePick(int last, int position) {
  std::vector<float> row(fake::kWidth, -3e38F);
  PeakScript(last, position, row.data());
  return fake::Argmax(row.data());
}

double LogSoftmax(const float* row, int token) {
  double m = -1e300;
  for (int i = 0; i < fake::kVocabulary; ++i)
    m = std::max<double>(m, row[i]);
  double sum = 0;
  for (int i = 0; i < fake::kVocabulary; ++i)
    sum += std::exp(static_cast<double>(row[i]) - m);
  return static_cast<double>(row[token]) - m - std::log(sum);
}

void TestDevicePathUnchanged() {
  std::cerr << "device path: no host need keeps the device sampler\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f;
  sampling::SamplingConfig config;
  const auto run = f.Generate(0, config, 8);
  CHECK(run.tokens.size() == 8);
  CHECK(run.epochs_host == 0, "no host tokens");
  CHECK(run.exported == 0, "no logits downloaded");
  CHECK(f.model->logits().enabled);
}

void TestLogprobs() {
  std::cerr << "logprobs: host path reports exact log-softmax\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f;
  sampling::SamplingConfig config;
  config.logprobs = 3;
  const auto run = f.Generate(0, config, 6);
  CHECK(run.tokens.size() == 6);
  CHECK(run.epochs_host >= 5, "host tokens used");
  // Reference: replay the greedy walk on the scripted rows.
  int last = 'H';  // the fake prompt ends at the last byte of "PROMPT:{"mod"
  (void)last;
  for (std::size_t i = 0; i < run.tokens.size(); ++i) {
    CHECK(run.logprobs[i].has_value(), "logprobs present");
    if (!run.logprobs[i])
      continue;
    const auto& lp = *run.logprobs[i];
    CHECK(lp.selected.token == static_cast<sampling::TokenId>(run.tokens[i]));
    CHECK(lp.top.size() == 3);
    CHECK(lp.top.front().token == lp.selected.token, "greedy token is top-1");
    CHECK(lp.selected.logprob <= 0.0);
    CHECK(lp.selected.logprob == lp.top.front().logprob,
          "selected is the top-1 entry");
    CHECK(lp.top[0].logprob >= lp.top[1].logprob &&
          lp.top[1].logprob >= lp.top[2].logprob);
    double mass = 0;
    for (const auto& t : lp.top)
      mass += std::exp(t.logprob);
    CHECK(mass <= 1.0 + 1e-9, "top-3 mass");
  }
  // The same tokens as the device path (temperature 0).
  Fixture g;
  sampling::SamplingConfig plain;
  const auto reference = g.Generate(0, plain, 6);
  CHECK(reference.tokens == run.tokens, "host greedy == device greedy");
}

void TestRepetitionPenalty() {
  std::cerr << "penalties: the host applies them (the device sampler cannot)\n";
  fake::reset();
  // Two tokens nearly tied: 'A' slightly ahead of 'B' every step.
  fake::state().script = [](int, int, float* out) {
    for (int v = 0; v < fake::kBytes; ++v)
      out[v] = -20.0F;
    out['A'] = 5.0F;
    out['B'] = 4.9F;
    out[fake::kEos] = -50.0F;
  };
  Fixture f;
  sampling::SamplingConfig plain;
  const auto device = f.Generate(0, plain, 6);
  CHECK(std::all_of(device.tokens.begin(), device.tokens.end(),
                    [](int t) { return t == 'A'; }),
        "device repeats A");
  sampling::SamplingConfig config;
  config.repeat_penalty = 2.0F;
  config.repeat_last_n = 64;
  const auto host = f.Generate(0, config, 6);
  CHECK(host.tokens.size() == 6);
  CHECK(host.tokens[0] == 'A');
  CHECK(host.tokens[1] == 'B', "penalty moves the second token to B");
  CHECK(host.epochs_host >= 5);
}

// A request for what the load cannot enforce is refused, and says why; what
// the package or the host can honor is not.
void TestUnsupportedRequests() {
  std::cerr << "unsupported: what the package cannot honor is refused\n";
  for (const bool logits : {false, true}) {
    fake::reset();
    Fixture f(logits, 1);
    const auto reason = [&](const ext::ChatRequest& request,
                            const sampling::SamplingConfig& sampling) {
      return f.runner->UnsupportedReason(request, sampling);
    };
    const auto refused = [&](const std::string& why, const char* what) {
      CHECK(why.empty() == logits, std::string(what) + ": " + why);
      CHECK(logits || why.find("returns no logits") != std::string::npos,
            std::string(what) + " names the cause: " + why);
    };
    const auto plain = Fixture::DefaultRequest();
    CHECK(reason(plain, {}).empty(), "a plain request");

    auto request = plain;
    request.response_format = sampling::JsonConstraint::Object();
    refused(reason(request, {}), "response_format");

    sampling::SamplingConfig config;
    config.logprobs = 0;
    refused(reason(plain, config), "logprobs");
    config = {};
    config.min_p = 0.1F;
    refused(reason(plain, config), "min_p");
    for (const auto penalty : {&sampling::SamplingConfig::repeat_penalty,
                               &sampling::SamplingConfig::frequency_penalty,
                               &sampling::SamplingConfig::presence_penalty}) {
      config = {};
      config.*penalty = 1.5F;
      refused(reason(plain, config), "a penalty");
    }
    config = {};
    config.temperature = 0.7F;
    config.top_p = 0.9F;
    config.top_k = 5;
    config.seed = 3;
    CHECK(reason(plain, config).empty(), "what the device samples");

    // Tools the model may use need no grammar; a call it must make does.
    request = plain;
    request.tools.emplace_back();
    request.tools.back().name = "get_weather";
    CHECK(reason(request, {}).empty(), "tool_choice auto");
    request.tool_choice = ext::ChatRequest::ToolChoice::kNone;
    CHECK(reason(request, {}).empty(), "tool_choice none");
    request.tool_choice = ext::ChatRequest::ToolChoice::kRequired;
    CHECK(logits || !reason(request, {}).empty(), "tool_choice required");
    CHECK(reason(request, {}).empty() == f.runner->NativeToolGrammar(),
          "a required call needs a grammar for the package's syntax");
    // The same grammar decides whether the parsers may refuse a value.
    CHECK(f.runner->EnforcesToolArguments(request) ==
              f.runner->NativeToolGrammar(),
          "a released grammar enforces no argument types");
  }

  // The package samples min_p itself, with and without logits.
  for (const bool logits : {false, true}) {
    fake::reset();
    g_card_extra =
        R"("presets":{"only":{"options":{"sampling":{"min_p":0.005}}}})";
    Fixture f(logits, 1);
    g_card_extra.clear();
    CHECK(
        f.runner->UnsupportedReason(Fixture::DefaultRequest(), {.min_p = 0.1F})
            .empty(),
        "min_p on the device");
  }

  // With logits, a format is refused where its grammar would be dropped:
  // beside tools whose syntax is undeclared, or whose optional calls stay on
  // the device.
  const auto format_beside_tools = [](const char* chat,
                                      ext::ChatRequest::ToolChoice choice) {
    fake::reset();
    Fixture f(true, 1, chat);
    auto request = Fixture::DefaultRequest();
    request.response_format = sampling::JsonConstraint::Object();
    const bool alone = f.runner->UnsupportedReason(request, {}).empty();
    CHECK(alone, "response_format without tools");
    request.tools.emplace_back();
    request.tools.back().name = "get_weather";
    request.tool_choice = choice;
    return f.runner->UnsupportedReason(request, {});
  };
  using Choice = ext::ChatRequest::ToolChoice;
  for (const auto choice : {Choice::kAuto, Choice::kNone, Choice::kRequired})
    CHECK(!format_beside_tools("{}", choice).empty(), "undeclared tool syntax");
  constexpr const char* kHarmony =
      R"({"call_format":"harmony","think_open":"<|channel|>analysis<|message|>","think_end":"<|end|>","thinking":"always"})";
  CHECK(!format_beside_tools(kHarmony, Choice::kAuto).empty(),
        "optional calls stay on the device");
  CHECK(format_beside_tools(kHarmony, Choice::kNone).empty());
  CHECK(format_beside_tools(kHarmony, Choice::kRequired).empty());

  // A reasoning budget needs the marker that ends the model's reasoning.
  const auto budget = [](const char* chat, std::optional<bool> enabled,
                         const char* close = "") {
    fake::reset();
    fake::state().reasoning_close = close;
    fake::state().script = PeakScript;
    Fixture f(false, 1, chat);
    auto request = Fixture::DefaultRequest();
    request.reasoning.budget_tokens = 16;
    request.reasoning.enabled = enabled;
    return f.runner->UnsupportedReason(request, {});
  };
  const auto unknown = budget(R"({"thinking":"toggle"})", std::nullopt);
  CHECK(unknown.find("reasoning budget") != std::string::npos, unknown);
  CHECK(budget(R"({"thinking":"toggle"})", false).empty(), "thinking off");
  constexpr const char* kOffByDefault =
      R"({"thinking":"toggle","thinking_default":false})";
  CHECK(budget(kOffByDefault, std::nullopt).empty(), "off by default");
  CHECK(!budget(kOffByDefault, true).empty(), "turned on");
  CHECK(!budget(R"({"thinking":"always"})", false).empty(),
        "reasons whatever the request says");
  CHECK(budget(R"({"thinking":"never"})", std::nullopt).empty(),
        "nothing to bound");
  CHECK(budget(R"({"thinking":"toggle"})", std::nullopt, "</think>").empty(),
        "a known marker bounds it");
  fake::reset();
}

void TestMinP() {
  std::cerr << "min_p: tokens below min_p * p_max are dropped\n";
  fake::reset();
  // Top token 'A' p~0.99; with min_p=0.5 only A can ever be sampled, even at
  // high temperature and any seed.
  fake::state().script = [](int, int, float* out) {
    for (int v = 0; v < fake::kBytes; ++v)
      out[v] = -2.0F;
    out['A'] = 6.0F;
    out[fake::kEos] = -50.0F;
  };
  Fixture f;
  sampling::SamplingConfig config;
  config.temperature = 1.5F;
  config.min_p = 0.5F;
  config.seed = 11;
  const auto run = f.Generate(0, config, 12);
  CHECK(std::all_of(run.tokens.begin(), run.tokens.end(),
                    [](int t) { return t == 'A'; }),
        "only the top token survives");
  config.min_p = 0.0F;
  config.logprobs = 1;  // host path, no min_p
  config.seed = 11;
  const auto loose = f.Generate(0, config, 40);
  CHECK(std::any_of(loose.tokens.begin(), loose.tokens.end(),
                    [](int t) { return t != 'A'; }),
        "without min_p others appear");
}

void TestSeedStream() {
  std::cerr << "seeded host sampling is deterministic across runs\n";
  fake::reset();
  fake::state().script = PeakScript;
  sampling::SamplingConfig config;
  config.temperature = 2.0F;
  config.seed = 5;
  config.logprobs = 1;
  Fixture f;
  const auto a = f.Generate(0, config, 16);
  const auto b = f.Generate(0, config, 16);
  CHECK(a.tokens == b.tokens);
  config.seed = 6;
  const auto c = f.Generate(0, config, 16);
  CHECK(a.tokens != c.tokens);
}

void TestJsonGrammar() {
  std::cerr << "grammar: json_schema enforced from the logits\n";
  fake::reset();
  // The model prefers garbage letters; the grammar must win.
  fake::state().script = [](int last, int position, float* out) {
    PeakScript(last, position, out);
    out[fake::kEos] = 0.0F;
  };
  Fixture f;
  json::Value schema = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"}},"required":["city","n"],"additionalProperties":false})");
  auto grammar = sampling::JsonConstraint::Compile(schema, true, false);
  sampling::SamplingConfig config;
  config.constraint = f.runner->BindConstraint(grammar);
  const auto run = f.Generate(0, config, 200);
  CHECK(run.stopped, "the grammar completes and EOS ends the response");
  json::Value parsed;
  bool ok = true;
  try {
    parsed = json::parse(run.text);
  } catch (...) {
    ok = false;
  }
  CHECK(ok, "output parses as JSON: " + run.text);
  if (ok) {
    CHECK(parsed.is_object() && parsed.contains("city") &&
          parsed.contains("n"));
  }
  CHECK(run.epochs_host > 0);
  // Without logits the same request is served unconstrained (status quo).
  Fixture g(false);
  sampling::SamplingConfig again;
  again.constraint = g.runner->BindConstraint(grammar);
  const auto plain = g.Generate(0, again, 12);
  CHECK(plain.epochs_host == 0, "device only without logits");
}

void TestToolChoiceRequired() {
  std::cerr << "tool_choice required: the call is forced\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f;
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  const auto syntax = f.runner->ToolGrammarSyntax(ext::ChatRequest{});
  CHECK(syntax.has_value(), "the package has a native call grammar");
  std::vector<sampling::JsonConstraint::Tool> tools;
  tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                        params, true, *syntax));
  auto grammar = sampling::JsonConstraint::WithTools(nullptr, std::move(tools),
                                                     true, false, *syntax);
  sampling::SamplingConfig config;
  config.constraint = f.runner->BindConstraint(grammar);
  ext::ChatRequest request = Fixture::DefaultRequest();
  request.tools.push_back(
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
  request.tool_choice = ext::ChatRequest::ToolChoice::kRequired;
  const auto run = f.Generate(0, config, 120, request);
  CHECK(run.text.rfind("<tool_call>", 0) == 0,
        "starts with the call marker: " + run.text);
  CHECK(run.text.find("get_weather") != std::string::npos);
  CHECK(run.epochs_host > 0);
}

void TestLazyGrammarStaysOnDevice() {
  std::cerr
      << "auto tools: device sampling until the call starts, then the host\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f;
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  const auto syntax = f.runner->ToolGrammarSyntax(ext::ChatRequest{});
  CHECK(syntax.has_value(), "the package has a native call grammar");
  std::vector<sampling::JsonConstraint::Tool> tools;
  tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                        params, true, *syntax));
  auto grammar = sampling::JsonConstraint::WithTools(nullptr, std::move(tools),
                                                     false, false, *syntax);
  sampling::SamplingConfig config;
  config.constraint = f.runner->BindConstraint(grammar);
  ext::ChatRequest request = Fixture::DefaultRequest();
  request.tools.push_back(
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
  const auto prompt = f.runner->PreparePrompt(request);
  CHECK(prompt.has_value());
  const int base = static_cast<int>(prompt->tokens.size());
  // The model writes "ok ", then the call marker; after it the script keeps
  // writing garbage that only the grammar can turn into a call.
  const std::string plan = "ok <tool_call>";
  fake::state().script = [plan, base](int last, int position, float* out) {
    const int index = position - base;
    PeakScript(last, position, out);
    if (index >= 0 && index < static_cast<int>(plan.size())) {
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[static_cast<unsigned char>(plan[index])] = 5.0F;
    }
  };
  const auto run = f.Generate(0, config, 60, request);
  CHECK(run.text.rfind("ok <tool_call>", 0) == 0,
        "the lazy prefix is untouched: " + run.text);
  CHECK(run.epochs_device >= 1, "device epochs before the call");
  CHECK(run.epochs_host >= 1, "host epochs once the grammar restricts");
  // After the marker the grammar owns the output: a name and JSON arguments.
  CHECK(run.text.find("\"name\"") != std::string::npos,
        "call body follows: " + run.text);
}

void TestRawCalls() {
  std::cerr << "raw calls: Gufo's parser reads Hermes and Qwen calls as they "
               "stream\n";
  // The model writes text, a native call, then stops.
  const auto scripted = [](int base, std::string plan) {
    return [base, plan](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0)
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[index < static_cast<int>(plan.size())
              ? static_cast<unsigned char>(plan[index])
              : fake::kEos] = 5.0F;
    };
  };
  const std::string call =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</"
      "parameter>\n</function>\n</tool_call>";
  for (const bool tools : {true, false}) {
    fake::reset();
    fake::state().withhold_calls = true;
    Fixture f(false, 2,
              R"({"call_format":"qwen_xml","call_marker":"<tool_call>",)"
              R"("think_open":"<think>\n","think_end":"</think>"})");
    CHECK(f.runner->ToolDialectId() == "qwen", "Qwen XML packages parse Qwen");
    ext::ChatRequest request = Fixture::DefaultRequest();
    if (tools)
      request.tools.push_back(
          {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    const auto prompt = f.runner->PreparePrompt(request);
    CHECK(prompt.has_value());
    fake::state().script =
        scripted(static_cast<int>(prompt->tokens.size()), "ok " + call);
    const auto run = f.Generate(0, {}, 200, request);
    if (!tools) {
      // Without tools the package's reader keeps its say: the call is
      // withheld to the end, where it stays text when no call parsed.
      CHECK(!run.pieces.empty() &&
                run.text.substr(
                    0, run.text.size() - run.pieces.back().size()) == "ok ",
            "no tools, no raw calls: " + run.text);
      continue;
    }
    CHECK(run.text == "ok " + call, "the call once, raw: " + run.text);
    // The call's arguments arrive while the model writes them, not at EOS.
    std::size_t city = 0;
    for (std::string streamed; city < run.pieces.size(); ++city) {
      streamed += run.pieces[city];
      if (streamed.find("Paris") != std::string::npos)
        break;
    }
    CHECK(city + 10 < run.pieces.size(),
          "arguments stream before the call ends");
  }
  // Hermes: two calls with text between them, after content that ends in
  // the marker's first byte. Each call streams raw exactly once.
  {
    fake::reset();
    fake::state().withhold_calls = true;
    Fixture f(false, 2,
              R"({"call_format":"hermes","call_marker":"<tool_call>",)"
              R"("think_open":"<think>\n","think_end":"</think>"})");
    CHECK(f.runner->ToolDialectId() == "json", "Hermes packages parse JSON");
    ext::ChatRequest request = Fixture::DefaultRequest();
    request.tools.push_back(
        {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    const std::string hermes =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
        "\"Oslo\"}}\n</tool_call>";
    const std::string plan = "x <" + hermes + "\nthen " + hermes;
    const auto prompt = f.runner->PreparePrompt(request);
    fake::state().script =
        scripted(static_cast<int>(prompt->tokens.size()), plan);
    const auto run = f.Generate(0, {}, 300, request);
    CHECK(run.text == plan, "both calls raw, the content intact: " + run.text);
  }
  // A call the package's reader returned at the end, for Qwen's parser.
  const auto markup = [](std::string_view arguments) {
    json::Value function = json::Value::object();
    function["name"] = "f";
    function["arguments"] = std::string(arguments);
    json::Value call = json::Value::object();
    call["function"] = function;
    json::Value calls = json::Value::array();
    calls.push_back(call);
    return ToolMarkup(calls.dump(), true);
  };
  CHECK(markup(R"({"city":"Paris","n":3})") ==
            "<tool_call>\n<function=f>\n<parameter=city>\nParis\n</"
            "parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</"
            "tool_call>",
        "Qwen markup of parsed calls");
  // What Qwen's tags cannot carry goes as the JSON body its parser also reads.
  CHECK(markup(R"("not json")") ==
            "<tool_call>\n{\"name\":\"f\",\"arguments\":\"not json\"}\n</"
            "tool_call>",
        "arguments that are not an object: " + markup(R"("not json")"));
  CHECK(markup(R"({"text":"a\n</parameter>\nb"})").find("<parameter=") ==
            std::string::npos,
        "a value holding the closing delimiter: " +
            markup(R"({"text":"a\n</parameter>\nb"})"));
  CHECK(markup(R"({"a>b":1})").find("<parameter=") == std::string::npos,
        "a key that would end its tag");
}

void TestDialectGating() {
  std::cerr
      << "dialect: a package that declares none keeps tool grammars off\n";
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().tool_call_text =
      "<tool_call>\n<function=qprobe>\n<parameter=zz>\n7\n</parameter>\n</"
      "function>\n</tool_call>";
  Fixture f(true, 2, "{}");  // no llm_config.json
  CHECK(!f.runner->NativeToolGrammar());
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  CHECK(!f.runner->ToolGrammarSyntax(ext::ChatRequest{}).has_value(),
        "no native grammar for an unknown syntax");
  std::vector<sampling::JsonConstraint::Tool> tools;
  tools.emplace_back(
      "get_weather",
      sampling::JsonConstraint::ToolParameters(
          params, true, sampling::JsonConstraint::ToolFormat::kJson));
  auto grammar = sampling::JsonConstraint::WithTools(
      nullptr, std::move(tools), true, false,
      sampling::JsonConstraint::ToolFormat::kJson);
  sampling::SamplingConfig config;
  config.constraint = f.runner->BindConstraint(grammar);
  ext::ChatRequest request = Fixture::DefaultRequest();
  request.tools.push_back(
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
  request.tool_choice = ext::ChatRequest::ToolChoice::kRequired;
  const auto run = f.Generate(0, config, 10, request);
  CHECK(run.epochs_host == 0, "unconstrained: the device path serves it");
  // The same package still honours logprobs on a tools request.
  sampling::SamplingConfig lp;
  lp.logprobs = 2;
  const auto with_lp = f.Generate(0, lp, 4, request);
  CHECK(with_lp.epochs_host > 0);
  // A reasoning marker that is not <think> turns every grammar off.
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().reasoning_close = "<|end|>";
  Fixture g(true, 2, "{}");
  sampling::SamplingConfig plain;
  plain.constraint =
      g.runner->BindConstraint(sampling::JsonConstraint::Object());
  const auto no_grammar = g.Generate(0, plain, 6);
  CHECK(no_grammar.epochs_host == 0, "reasoning markers differ: no grammar");
}

void TestBatchMix() {
  std::cerr << "batch: hosted and device rows share one DecodeBatch\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(true, 3);
  // Rows 0 (logprobs) and 1 (plain) decode together.
  struct One {
    std::unique_ptr<LoomSlot> slot;
    std::unique_ptr<LoomState> state;
    std::unique_ptr<sampling::SamplerState> sampler;
    std::vector<int> tokens;
  };
  std::vector<One> ones(2);
  for (std::uint32_t r = 0; r < 2; ++r) {
    ones[r].slot = std::make_unique<LoomSlot>(r, f.pool);
    loom_text_embed_decoder_t* decoder = nullptr;
    loom_text_embed_decoder_open(f.model->embed(), &decoder);
    ones[r].state = std::make_unique<LoomState>(*ones[r].slot, decoder);
    ones[r].state->SetStopAtEos(true);
    auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
    f.runner->SetPromptContext(*ones[r].state, prepared->context);
    std::size_t offset = 0;
    while (true) {
      const auto step =
          f.runner->Prefill(*ones[r].state, prepared->tokens, offset, 64);
      offset += step.consumed_tokens;
      if (step.decode_ready)
        break;
    }
    sampling::SamplingConfig config;
    if (r == 0)
      config.logprobs = 2;
    ones[r].sampler = std::make_unique<sampling::SamplerState>(
        config, std::span<const sampling::TokenId>());
  }
  for (int round = 0; round < 5; ++round) {
    const ext::TextRunnerDecode decodes[] = {
        {*ones[0].state, 1, *ones[0].sampler},
        {*ones[1].state, 1, *ones[1].sampler}};
    auto steps = f.runner->DecodeBatch(std::span(decodes, 2));
    for (std::size_t i = 0; i < 2; ++i) {
      if (steps[i].failure)
        std::rethrow_exception(steps[i].failure);
      for (auto& sel : steps[i].selections) {
        ones[i].sampler->Accept(sel.token);
        ones[i].tokens.push_back(static_cast<int>(sel.token));
        CHECK(sel.logprobs.has_value() == (i == 0),
              "logprobs only on the hosted row");
      }
    }
  }
  CHECK(ones[0].tokens.size() == 5 && ones[1].tokens.size() == 5);
  CHECK(ones[0].tokens == ones[1].tokens,
        "same prompt, same greedy tokens either way");
}

// Each row reports the native epoch it ran in (issue #1643): its width is
// the rows that epoch submitted, never the whole DecodeBatch, and a row that
// ran no epoch keeps the serial default.
void TestExecutionPlan() {
  std::cerr << "batch: each row reports the epoch it ran in\n";
  struct Row {
    std::unique_ptr<LoomSlot> slot;
    std::unique_ptr<LoomState> state;
    std::unique_ptr<sampling::SamplerState> sampler;
  };
  // Prefills `hosted` logprobs rows then `device` plain rows on a fresh
  // fixture; `depth` gives the package a drafter.
  const auto run = [](std::size_t hosted, std::size_t device,
                      std::uint32_t depth,
                      const std::vector<std::size_t>& budgets) {
    fake::reset();
    fake::state().script = PeakScript;
    fake::state().draft_depth = depth;
    const std::size_t n = hosted + device;
    Fixture f(true, n);
    std::vector<Row> rows(n);
    for (std::uint32_t r = 0; r < n; ++r) {
      rows[r].slot = std::make_unique<LoomSlot>(r, f.pool);
      loom_text_embed_decoder_t* decoder = nullptr;
      loom_text_embed_decoder_open(f.model->embed(), &decoder);
      rows[r].state = std::make_unique<LoomState>(*rows[r].slot, decoder);
      rows[r].state->SetStopAtEos(true);
      auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
      f.runner->SetPromptContext(*rows[r].state, prepared->context);
      std::size_t offset = 0;
      while (true) {
        const auto step =
            f.runner->Prefill(*rows[r].state, prepared->tokens, offset, 64);
        offset += step.consumed_tokens;
        if (step.decode_ready)
          break;
      }
      sampling::SamplingConfig config;
      if (r < hosted)
        config.logprobs = 2;
      rows[r].sampler = std::make_unique<sampling::SamplerState>(
          config, std::span<const sampling::TokenId>());
    }
    std::vector<ext::TextRunnerDecode> decodes;
    for (std::size_t r = 0; r < n; ++r)
      decodes.push_back(
          {*rows[r].state, budgets.empty() ? 4 : budgets[r], *rows[r].sampler});
    const auto before = fake::state().epochs.size();
    auto steps = f.runner->DecodeBatch(decodes);
    std::vector<std::size_t> widths;
    for (const auto& step : steps) {
      if (step.failure)
        std::rethrow_exception(step.failure);
      const auto& plan = step.execution_plan;
      CHECK((plan.kind == ext::TextExecutionPlanKind::kBatched) ==
                (plan.physical_width > 1),
            "batched exactly when wider than one");
      widths.push_back(plan.physical_width);
    }
    // Every width is the size of a recorded epoch holding that row.
    const auto& epochs = fake::state().epochs;
    for (std::size_t r = 0; r < n; ++r) {
      std::size_t in = 0;
      for (std::size_t e = before; e < epochs.size(); ++e) {
        if (epochs[e].prefill)
          continue;
        for (const auto row : epochs[e].rows)
          if (row == r) {
            ++in;
            CHECK(widths[r] == epochs[e].rows.size(), "width = epoch rows");
          }
      }
      CHECK(in <= 1, "one epoch per row");
      if (in == 0)
        CHECK(widths[r] == 1, "no epoch: serial default");
    }
    fake::state().draft_depth = 0;
    return widths;
  };
  using W = std::vector<std::size_t>;
  CHECK(run(0, 2, 0, {}) == W{2, 2}, "two device rows: one width-2 epoch");
  CHECK(run(2, 0, 0, {}) == W{2, 2}, "two hosted rows: one width-2 epoch");
  CHECK(run(2, 2, 0, {}) == W{4, 4, 4, 4},
        "mixed, undrafted: hosted and device rows in one width-4 epoch");
  CHECK(run(1, 1, 0, {}) == W{2, 2}, "one of each: one width-2 epoch");
  CHECK(run(0, 3, 0, {4, 0, 4}) == W{2, 1, 2},
        "an exhausted row neither runs nor widens the others");
  CHECK(run(0, 3, 3, {}) == W{3, 3, 3}, "drafted: width is rows, not depth");
  CHECK(run(1, 2, 3, {}) == W{1, 2, 2}, "drafted device epoch beside a host");
}

void TestSelectAdvance() {
  std::cerr << "SelectNext/Advance: the same tokens as DecodeBatch\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f;
  sampling::SamplingConfig config;
  config.logprobs = 2;
  const auto batch = f.Generate(0, config, 6);
  // Same request through SelectNext + Advance.
  auto slot = std::make_unique<LoomSlot>(0, f.pool);
  loom_text_embed_decoder_t* decoder = nullptr;
  loom_text_embed_decoder_open(f.model->embed(), &decoder);
  LoomState state(*slot, decoder);
  state.SetStopAtEos(true);
  auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
  f.runner->SetPromptContext(state, prepared->context);
  std::size_t offset = 0;
  while (true) {
    const auto step = f.runner->Prefill(state, prepared->tokens, offset, 64);
    offset += step.consumed_tokens;
    if (step.decode_ready)
      break;
  }
  sampling::SamplerState sampler(config, std::span<const sampling::TokenId>());
  std::vector<int> tokens;
  for (int i = 0; i < 6; ++i) {
    auto selection = f.runner->SelectNext(state, sampler);
    CHECK(!selection.stop);
    CHECK(selection.logprobs.has_value());
    sampler.Accept(selection.token);
    tokens.push_back(static_cast<int>(selection.token));
    f.runner->Advance(state, selection.token);
  }
  CHECK(tokens == batch.tokens, "select/advance == batch");
}

// ---------------------------------------------------------------- dialects ---

bool Accepts(const sampling::JsonConstraint& grammar, std::string_view text) {
  auto state = grammar.Start();
  for (const unsigned char byte : text) {
    state = grammar.Advance(state, byte);
    if (state.empty())
      return false;
  }
  return grammar.Complete(state);
}

struct DialectCase {
  const char* format;
  const char* chat;     // the "chat" object of llm_config.json
  const char* example;  // a call as the package's template writes it
  const char* open;     // what a required call must start with
};

// The grammar of a required call, built as Gufo's ConstrainChatRequest does.
std::shared_ptr<const sampling::JsonConstraint> RequiredCall(
    const sampling::JsonConstraint::ToolSyntax& syntax) {
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
  std::vector<sampling::JsonConstraint::Tool> tools;
  tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                        params, false, syntax));
  return sampling::JsonConstraint::WithTools(nullptr, std::move(tools), true,
                                             false, syntax);
}

void TestDialects() {
  std::cerr
      << "dialects: native call syntax per package, from llm_config.json\n";
  const DialectCase cases[] = {
      {"qwen_xml",
       R"({"call_format":"qwen_xml","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"})",
       "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</"
       "parameter>\n</function>\n</tool_call>",
       "<tool_call>"},
      {"hermes",
       R"({"call_format":"hermes","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"})",
       "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
       "\"Paris\"}}\n</tool_call>",
       "<tool_call>"},
      {"glm",
       R"({"call_format":"glm","think_open":"<think>","think_end":"</think>","thinking":"toggle"})",
       "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</"
       "arg_value></tool_call>",
       "<tool_call>"},
      {"gemma4",
       R"({"call_format":"gemma4","think_open":"<|channel>thought\n","think_end":"<channel|>","thinking":"toggle"})",
       "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
       "<|tool_call>"},
      {"harmony",
       R"({"call_format":"harmony","think_open":"<|channel|>analysis<|message|>","think_end":"<|end|>","thinking":"always"})",
       "<|channel|>commentary to=functions.get_weather "
       "<|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>",
       "<|channel|>commentary"},
      {"json",
       R"({"call_format":"json","call_arguments_key":"parameters","think_open":"","think_end":"</think>","thinking":"never"})",
       "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
       "{\"name\": \""},
      {"pythonic",
       R"({"call_format":"pythonic","calls_open":"<|tool_call_start|>[","call_separator":", ","calls_close":"]<|tool_call_end|>","think_open":"<think>","think_end":"</think>","thinking":"always"})",
       "<|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>",
       "<|tool_call_start|>["},
      {"inkling2",
       R"({"call_format":"inkling2","call_marker":"<|content_invoke_tool_json|>","think_open":"<|message_model|><|content_thinking|>","think_end":"<|end_message|>","thinking":"toggle"})",
       "<|message_model|>get_weather<|content_invoke_tool_json|>"
       "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"
       "<|end_message|>",
       "<|message_model|>"},
      {"atem",
       R"({"call_format":"atem","think_open":"<|start|>assistant to=self<|message|>","think_end":"<|start|>assistant to=user<|message|>","thinking":"always"})",
       " to=get_weather<|message|><atem:function_calls>\n<atem:invoke "
       "name=\"get_weather\">\n<atem:parameter "
       "name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</"
       "atem:function_calls>",
       " to="},
  };
  for (const auto& c : cases) {
    // Automatic tool use stays on the device only where a lazy grammar cannot
    // tell a call from other output by its start.
    const std::string format = c.format;
    CHECK(NativeDialectOf(json::parse(c.chat)).auto_on_device ==
              (format == "harmony" || format == "atem" || format == "inkling2"),
          format + ": auto tool use on the device");
    fake::reset();
    fake::state().script = PeakScript;
    // Formats Gufo parses raw: the package's reader withholds their calls.
    fake::state().withhold_calls = format == "qwen_xml" || format == "hermes" ||
                                   format == "gemma4" || format == "inkling2" ||
                                   format == "glm";
    fake::state().call_marker = c.open;
    Fixture f(true, 2, c.chat);
    const auto syntax = f.runner->ToolGrammarSyntax(ext::ChatRequest{});
    // A grammar admits any JSON where it cannot compile the schema (oneOf),
    // and GLM's calls have no types of their own: none may be refused.
    if (format == "glm")
      CHECK(!f.runner->EnforcesToolArguments(ext::ChatRequest{}),
            "glm calls keep every value");
    CHECK(syntax.has_value(),
          std::string(c.format) + ": a native grammar exists");
    if (!syntax)
      continue;
    const auto grammar = RequiredCall(*syntax);
    CHECK(Accepts(*grammar, c.example),
          std::string(c.format) + ": the template's call is accepted");
    CHECK(!Accepts(*grammar, "Plain text."),
          std::string(c.format) + ": required refuses prose");
    CHECK(syntax->open == c.open,
          std::string(c.format) + ": open marker " + syntax->open);
    // The host sampler writes a call in the dialect's spelling from a model
    // that would write something else.
    sampling::SamplingConfig config;
    config.constraint = f.runner->BindConstraint(grammar);
    ext::ChatRequest request = Fixture::DefaultRequest();
    request.tools.push_back(
        {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    request.tool_choice = ext::ChatRequest::ToolChoice::kRequired;
    // The model writes prose first; the grammar must turn it into the call.
    // After its first bytes the script follows the template's call, so the
    // run ends exactly when the grammar says the call is complete.
    const std::string example = c.example;
    const int base =
        static_cast<int>(f.runner->PreparePrompt(request)->tokens.size());
    fake::state().script = [example, base](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index >= 6 && index - 6 < static_cast<int>(example.size())) {
        for (int v = 0; v < fake::kBytes; ++v)
          out[v] = -20.0F;
        out[static_cast<unsigned char>(example[index - 6])] = 5.0F;
      } else if (index - 6 >= static_cast<int>(example.size())) {
        out[fake::kEos] = 50.0F;
      }
    };
    const auto run = f.Generate(0, config, 400, request);
    CHECK(run.text.find(c.open) != std::string::npos,
          std::string(c.format) + ": writes the call: " + run.text);
    CHECK(Accepts(*grammar, run.text),
          std::string(c.format) +
              ": the generated call is complete: " + run.text);
    CHECK(run.stopped, std::string(c.format) + ": ends at the stop token");
    // Reasoning markers of the grammar are the model's own.
    const auto markers = f.runner->ReasoningGrammarMarkers(request);
    CHECK(markers.has_value());
    if (markers && std::string(c.format) == "harmony") {
      CHECK(markers->open == "<|channel|>analysis<|message|>");
      CHECK(markers->close == "<|end|><|start|>assistant", markers->close);
      ext::ChatRequest with_format = request;
      with_format.response_format = sampling::JsonConstraint::Object();
      CHECK(f.runner->ReasoningGrammarMarkers(with_format)->close ==
            "<|end|><|start|>assistant<|channel|>final<|message|>");
    }
    if (markers && std::string(c.format) == "gemma4") {
      CHECK(markers->open == "<|channel>thought\n" &&
            markers->close == "<channel|>");
    }
    if (markers && std::string(c.format) == "pythonic") {
      CHECK(markers->open == "<think>" && markers->close == "</think>");
    }
    if (markers && std::string(c.format) == "atem") {
      // The prompt ends in <|start|>assistant: the output carries the rest of
      // the reasoning header, and reasoning ends where the next header starts
      // (a call continues it with " to=NAME", the answer with " to=user").
      CHECK(markers->open == " to=self<|message|>", markers->open);
      CHECK(markers->close == "<|start|>assistant", markers->close);
      ext::ChatRequest with_format = request;
      with_format.response_format = sampling::JsonConstraint::Object();
      CHECK(f.runner->ReasoningGrammarMarkers(with_format)->close ==
            "<|start|>assistant to=user<|message|>");
    }
    if (markers && std::string(c.format) == "json") {
      CHECK(markers->open.empty(),
            "a package that never reasons has no reasoning phase");
    }
  }
  // A package without tool calls has no grammar, and its requests keep being
  // served unconstrained.
  for (const char* format : {"none"}) {
    fake::reset();
    fake::state().script = PeakScript;
    Fixture f(
        true, 2,
        std::string(R"({"call_format":")") + format +
            R"(","think_open":"<think>","think_end":"</think>","thinking":"toggle"})");
    CHECK(!f.runner->ToolGrammarSyntax(ext::ChatRequest{}).has_value(),
          std::string(format) + ": no tool grammar");
    json::Value params = json::parse(R"({"type":"object"})");
    sampling::SamplingConfig config;
    config.constraint =
        f.runner->BindConstraint(sampling::JsonConstraint::Object());
    ext::ChatRequest request = Fixture::DefaultRequest();
    request.tools.push_back(
        {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    const auto with_tools = f.Generate(0, config, 6, request);
    CHECK(with_tools.epochs_host == 0,
          std::string(format) + ": tools requests run on the device");
    // A response format (no tools) still gets its grammar there.
    ext::ChatRequest plain = Fixture::DefaultRequest();
    const auto json_run = f.Generate(0, config, 6, plain);
    CHECK(json_run.epochs_host > 0,
          std::string(format) + ": response_format grammar runs");
  }
}

// Calls as the kit's chat_probe.render_call writes them for the packages'
// templates (the same text the model sees in its history), with every kind of
// argument: the grammar of each dialect must accept them.
void TestDialectRendering() {
  std::cerr << "dialects: the grammar accepts the template's own rendering\n";
  struct Case {
    const char* chat;
    const char* rendered;
  };
  const Case cases[] = {
      {R"({"call_format":"hermes"})",
       "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
       "\"Paris\", \"days\": 3, \"metric\": true, \"tags\": [\"a\", \"b\"], "
       "\"opts\": {\"x\": 1}}}\n</tool_call>"},
      {R"({"call_format":"qwen_xml"})",
       "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</"
       "parameter>\n<parameter=days>\n3\n</"
       "parameter>\n<parameter=metric>\ntrue\n</"
       "parameter>\n<parameter=tags>\n[\"a\",\"b\"]\n</"
       "parameter>\n<parameter=opts>\n{\"x\":1}\n</parameter>\n</function>\n</"
       "tool_call>"},
      {R"({"call_format":"glm"})",
       "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</"
       "arg_value><arg_key>days</arg_key><arg_value>3</"
       "arg_value><arg_key>metric</arg_key><arg_value>true</"
       "arg_value><arg_key>tags</arg_key><arg_value>[\"a\",\"b\"]</"
       "arg_value><arg_key>opts</arg_key><arg_value>{\"x\":1}</arg_value></"
       "tool_call>"},
      {R"({"call_format":"json","call_arguments_key":"parameters"})",
       "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", "
       "\"days\": 3, \"metric\": true, \"tags\": [\"a\", \"b\"], \"opts\": "
       "{\"x\": 1}}}"},
      {R"({"call_format":"gemma4"})",
       "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,metric:true,"
       "opts:{x:1},tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>]}<tool_call|>"},
      {R"({"call_format":"harmony"})",
       "<|channel|>commentary to=functions.get_weather "
       "<|constrain|>json<|message|>{\"city\":\"Paris\",\"days\":3,\"metric\":"
       "true,\"tags\":[\"a\",\"b\"],\"opts\":{\"x\":1}}<|call|>"},
      // Python keyword arguments as the template prints them: strings quoted
      // with ', True/False, containers as tojson.
      {R"({"call_format":"pythonic"})",
       "<|tool_call_start|>[get_weather(city='Paris', days=3, metric=True, "
       "tags=[\"a\", \"b\"], opts={\"x\": 1})]<|tool_call_end|>"},
      // The same call with JSON spellings of the scalars, and compactly.
      {R"({"call_format":"pythonic"})",
       "<|tool_call_start|>[get_weather(city=\"Paris\",days=3,metric=true,tags="
       "[\"a\",\"b\"],opts={\"x\":1})]<|tool_call_end|>"},
      // Optional parameters left out, the others in the schema's order.
      {R"({"call_format":"pythonic"})",
       "<|tool_call_start|>[get_weather(city='Paris', "
       "metric=False)]<|tool_call_end|>"},
      {R"({"call_format":"atem"})",
       " to=get_weather<|message|><atem:function_calls>\n<atem:invoke "
       "name=\"get_weather\">\n<atem:parameter "
       "name=\"city\">Paris</atem:parameter>\n<atem:parameter "
       "name=\"days\">3</atem:parameter>\n<atem:parameter "
       "name=\"metric\">true</atem:parameter>\n<atem:parameter "
       "name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n<atem:parameter "
       "name=\"opts\">{\"x\": "
       "1}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"},
  };
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}},"required":["city"],"additionalProperties":false})");
  for (const auto& c : cases) {
    const auto dialect = NativeDialectOf(json::parse(c.chat));
    CHECK(dialect.tools.has_value());
    if (!dialect.tools)
      continue;
    std::vector<sampling::JsonConstraint::Tool> tools;
    tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                          params, false, *dialect.tools));
    const auto grammar = sampling::JsonConstraint::WithTools(
        nullptr, std::move(tools), true, false, *dialect.tools);
    CHECK(Accepts(*grammar, c.rendered),
          dialect.call_format + ": rendering accepted: " + c.rendered);
  }
}

// Several calls in one turn, in each dialect's own joining: Python's one list,
// Glimmer's messages, and a call that has no parameters.
void TestDialectParallelAndEdges() {
  std::cerr << "dialects: parallel calls, empty arguments, argument failures\n";
  json::Value params = json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"],"additionalProperties":false})");
  json::Value none = json::parse(
      R"({"type":"object","properties":{},"additionalProperties":false})");
  auto build = [&](const sampling::JsonConstraint::ToolSyntax& syntax,
                   bool parallel, bool required = true, bool strict = false) {
    std::vector<sampling::JsonConstraint::Tool> tools;
    tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                          params, strict, syntax));
    tools.emplace_back("get_time", sampling::JsonConstraint::ToolParameters(
                                       none, strict, syntax));
    return sampling::JsonConstraint::WithTools(nullptr, std::move(tools),
                                               required, parallel, syntax);
  };
  const auto py =
      *NativeDialectOf(json::parse(R"({"call_format":"pythonic"})")).tools;
  const auto atem =
      *NativeDialectOf(json::parse(R"({"call_format":"atem"})")).tools;
  const std::string start = "<|tool_call_start|>[", end = "]<|tool_call_end|>";
  {
    const auto one = build(py, false);
    const auto many = build(py, true);
    CHECK(Accepts(*many, start + "get_weather(city='Paris'), get_time()" + end),
          "pythonic: two calls in one list");
    CHECK(Accepts(
        *many,
        start +
            "get_time(), get_weather(city='A', days=2, unit='c'), get_time()" +
            end));
    CHECK(Accepts(*many, start + "get_weather(city='Paris')" + end));
    CHECK(Accepts(*many, start + "get_time()" + end),
          "pythonic: a call with no arguments");
    CHECK(Accepts(*many, start + "get_weather(city=\"it's\")" + end),
          "pythonic: a double-quoted string may hold the quote");
    CHECK(!Accepts(*one, start + "get_weather(city='Paris'), get_time()" + end),
          "pythonic: one call when parallel is off");
    CHECK(Accepts(*one, start + "get_weather(city='Paris')" + end));
    CHECK(!Accepts(*many, start + "get_weather(days=2)" + end),
          "pythonic: a required argument is required");
    CHECK(
        !Accepts(*many, start + "get_weather(city='Paris', color='red')" + end),
        "pythonic: no unknown argument");
    CHECK(
        !Accepts(*many, start + "get_weather(city='Paris', city='Rome')" + end),
        "pythonic: no repeated argument");
    CHECK(!Accepts(*many, start + "get_weather(city='Paris', unit='k')" + end),
          "pythonic: enum respected");
    CHECK(!Accepts(*many, start + "get_weather(city='Paris', days='3')" + end),
          "pythonic: integer respected");
    CHECK(!Accepts(*many, start + "get_other()" + end),
          "pythonic: only the request's tools");
    CHECK(!Accepts(*many, start + "get_weather(city='Paris')"),
          "pythonic: the list must close");
    CHECK(!Accepts(*many, "get_weather(city='Paris')"),
          "pythonic: a required call has its markers");
    CHECK(!Accepts(*many, start + "get_weather(city='Paris')" + end + "Done."),
          "pythonic: calls end the output");
    // Strict tools need every argument written.
    const auto strict_params = json::parse(
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false})");
    std::vector<sampling::JsonConstraint::Tool> tools;
    tools.emplace_back("get_weather", sampling::JsonConstraint::ToolParameters(
                                          strict_params, true, py));
    const auto strict = sampling::JsonConstraint::WithTools(
        nullptr, std::move(tools), true, false, py);
    CHECK(Accepts(*strict, start + "get_weather(city='Paris', days=3)" + end),
          "pythonic strict: complete call");
    CHECK(!Accepts(*strict, start + "get_weather(city='Paris')" + end),
          "pythonic strict: missing argument");
    // A schema Python keywords cannot spell: a property named by a keyword
    // argument must be an identifier; best effort falls back to any keywords.
    const auto odd = json::parse(
        R"({"type":"object","properties":{"a-b":{"type":"string"}},"additionalProperties":false})");
    bool strict_refused = false;
    try {
      (void)sampling::JsonConstraint::ToolParameters(odd, true, py);
    } catch (const std::invalid_argument&) {
      strict_refused = true;
    }
    CHECK(strict_refused,
          "pythonic strict: a property that is no identifier cannot be "
          "constrained");
    std::vector<sampling::JsonConstraint::Tool> loose;
    loose.emplace_back(
        "f", sampling::JsonConstraint::ToolParameters(odd, false, py));
    const auto open = sampling::JsonConstraint::WithTools(
        nullptr, std::move(loose), true, false, py);
    CHECK(Accepts(*open, start + "f(x=1, y='z')" + end),
          "pythonic best effort: any keyword arguments");
    CHECK(Accepts(*open, start + "f()" + end));
    CHECK(!Accepts(*open, start + "f(1)" + end),
          "pythonic best effort: keywords only");
  }
  {
    const std::string head =
        " to=get_weather<|message|><atem:function_calls>\n<atem:invoke "
        "name=\"get_weather\">\n";
    const std::string weather = head +
                                "<atem:parameter "
                                "name=\"city\">Paris</atem:parameter>\n</"
                                "atem:invoke>\n</atem:function_calls>";
    const std::string time =
        " to=get_time<|message|><atem:function_calls>\n<atem:invoke "
        "name=\"get_time\">\n</atem:invoke>\n</atem:function_calls>";
    const std::string next = "<|eom|><|start|>assistant";
    const auto one = build(atem, false);
    const auto many = build(atem, true);
    CHECK(Accepts(*many, weather), "atem: a call");
    CHECK(Accepts(*many, time), "atem: a call with no arguments");
    CHECK(Accepts(*many, weather + next + time),
          "atem: the next call is a new message");
    CHECK(Accepts(*many, time + next + weather + next + time));
    CHECK(!Accepts(*one, weather + next + time),
          "atem: one call when parallel is off");
    CHECK(!Accepts(*many, weather + time), "atem: calls are separate messages");
    CHECK(!Accepts(
              *many,
              " to=get_time<|message|><atem:function_calls>\n<atem:invoke "
              "name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>"),
          "atem: the invoke names the function the message is addressed to");
    CHECK(!Accepts(*many, " to=user<|message|>Hello"),
          "atem: required refuses an answer");
    CHECK(!Accepts(*many, head + "</atem:invoke>\n</atem:function_calls>"),
          "atem: a required argument is required");
    CHECK(!Accepts(*many, head + "<atem:parameter "
                                 "name=\"color\">red</atem:parameter>\n</"
                                 "atem:invoke>\n</atem:function_calls>"),
          "atem: no unknown argument");
    CHECK(!Accepts(*many, weather + "<|eot|>"),
          "atem: the stop token is not text");
  }
  // Glimmer's call header starts like its answer header, so automatic tool
  // use is not constrained (it stays on the device).
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(
      true, 2,
      R"({"call_format":"atem","think_open":"<|start|>assistant to=self<|message|>","think_end":"<|start|>assistant to=user<|message|>","thinking":"always"})");
  sampling::SamplingConfig config;
  config.constraint = f.runner->BindConstraint(build(atem, true, false));
  ext::ChatRequest request = Fixture::DefaultRequest();
  request.tools.push_back(
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
  const auto automatic = f.Generate(0, config, 6, request);
  CHECK(automatic.epochs_host == 0,
        "atem: automatic tool use runs on the device");
  request.tool_choice = ext::ChatRequest::ToolChoice::kRequired;
  config.constraint = f.runner->BindConstraint(build(atem, true, true));
  const auto required = f.Generate(0, config, 6, request);
  CHECK(required.epochs_host > 0, "atem: a required call is constrained");
}

}  // namespace

// --speculative is refused, not ignored, for a package without a drafter; one
// with a drafter loads, and no speculation needs none.
void TestSpeculativeNeedsDrafter() {
  std::cerr << "speculative: a package without a drafter refuses it\n";
  const auto dir =
      std::filesystem::temp_directory_path() /
      ("loom_speculative_test_" + std::to_string(gufo::platform::ProcessId()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "model.json")
      << R"({"schema_version":1,"programs":{},"services":{"chat":{"kind":"text"}},)"
         R"("variants":{"v":{"services":{"chat":{"config":{"llm.card":true,)"
         R"("llm.logits":false}}}}}})";
  const auto create = [&](ext::TextSpeculativeBackend backend,
                          std::uint32_t depth, std::string* error) {
    fake::reset();
    fake::state().script = PeakScript;
    fake::state().draft_depth = depth;
    ext::TextRunnerOptions options;
    options.model_path = dir.string();
    options.speculative.backend = backend;
    return CreateLoomRunner(options, error) != nullptr;
  };
  std::string error;
  CHECK(!create(ext::TextSpeculativeBackend::kMtp, 0, &error));
  CHECK(error ==
            "loom: --speculative mtp needs a drafter, and this package has "
            "none; give one with --mtp-model",
        error);
  CHECK(!create(ext::TextSpeculativeBackend::kDFlash, 0, &error));
  CHECK(error.find("--speculative dflash2") != std::string::npos &&
            error.find("--dflash-model") != std::string::npos,
        error);
  error.clear();
  CHECK(create(ext::TextSpeculativeBackend::kMtp, 4, &error), error);
  CHECK(create(ext::TextSpeculativeBackend::kDisabled, 0, &error), error);
  fake::reset();
  std::filesystem::remove_all(dir);
}

// Copy drafts: a response repeating its prompt verifies copied proposals in
// place of the drafter's, and the text is the model's own.
void TestCopyDrafts() {
  std::cerr << "copy drafts: repeated context is verified as proposals\n";
  const std::string doc =
      "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu "
      "xi omicron pi rho sigma tau upsilon phi chi psi omega";
  for (const std::uint32_t depth : {3u, 0u}) {
    fake::reset();
    fake::state().draft_depth = depth;
    fake::state().copy_text = doc;
    Fixture f(false, 2);
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser, "Q7copy9");
    const int base =
        static_cast<int>(f.runner->PreparePrompt(request)->tokens.size());
    // The model writes the document again, then stops.
    fake::state().script = [doc, base](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0)
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[index < static_cast<int>(doc.size())
              ? static_cast<unsigned char>(doc[index])
              : fake::kEos] = 5.0F;
    };
    const auto run = f.Generate(0, {}, 400, request);
    CHECK(run.text == doc, "the model's own text: " + run.text);
    if (depth == 0) {
      CHECK(run.lookup == 0, "no drafter: nothing is verified");
      continue;
    }
    CHECK(run.lookup > 0 && 2 * run.lookup_accepted > run.lookup,
          "copies are proposed and mostly kept: " +
              std::to_string(run.lookup_accepted) + " of " +
              std::to_string(run.lookup));
  }
  // One batch: two rows that could copy their prompt's document, and a third
  // (another prompt, nothing to copy). While rows share an epoch none copies
  // (CopyGate); each row's text is what it writes alone.
  fake::reset();
  fake::state().draft_depth = 3;
  fake::state().copy_text = doc;
  Fixture f(false, 3);
  ext::ChatRequest copying;
  copying.messages.emplace_back(ext::ChatRole::kUser, "Q7copy9");
  const int base =
      static_cast<int>(f.runner->PreparePrompt(copying)->tokens.size());
  fake::state().script = [doc, base](int last, int position, float* out) {
    PeakScript(last, position, out);
    const int index = position - base;
    if (index < 0)
      return;
    for (int v = 0; v < fake::kBytes; ++v)
      out[v] = -20.0F;
    out[index < static_cast<int>(doc.size())
            ? static_cast<unsigned char>(doc[index])
            : fake::kEos] = 5.0F;
  };
  const ext::ChatRequest requests[] = {copying, copying,
                                       Fixture::DefaultRequest()};
  const auto alone = f.Generate(2, {}, 150, requests[2]).text;
  struct Row {
    std::unique_ptr<LoomSlot> slot;
    std::unique_ptr<LoomState> state;
    std::unique_ptr<sampling::SamplerState> sampler;
    std::string text;
    std::size_t left{150};
    bool done{false};
  };
  std::vector<Row> rows(3);
  for (std::uint32_t r = 0; r < 3; ++r) {
    rows[r].slot = std::make_unique<LoomSlot>(r, f.pool);
    loom_text_embed_decoder_t* decoder = nullptr;
    loom_text_embed_decoder_open(f.model->embed(), &decoder);
    rows[r].state = std::make_unique<LoomState>(*rows[r].slot, decoder);
    rows[r].state->SetStopAtEos(true);
    auto prepared = f.runner->PreparePrompt(requests[r]);
    f.runner->SetPromptContext(*rows[r].state, prepared->context);
    for (std::size_t offset = 0;;) {
      const auto step =
          f.runner->Prefill(*rows[r].state, prepared->tokens, offset, 64);
      offset += step.consumed_tokens;
      if (step.decode_ready)
        break;
    }
    rows[r].sampler = std::make_unique<sampling::SamplerState>(
        sampling::SamplingConfig{}, std::span<const sampling::TokenId>());
  }
  std::size_t copied = 0;
  for (int round = 0; round < 200; ++round) {
    std::vector<ext::TextRunnerDecode> decodes;
    std::vector<std::size_t> which;
    for (std::size_t r = 0; r < 3; ++r) {
      if (!rows[r].done) {
        decodes.push_back({*rows[r].state, rows[r].left, *rows[r].sampler});
        which.push_back(r);
      }
    }
    if (decodes.empty())
      break;
    auto steps = f.runner->DecodeBatch(decodes);
    for (std::size_t i = 0; i < steps.size(); ++i) {
      auto& row = rows[which[i]];
      if (steps[i].failure)
        std::rethrow_exception(steps[i].failure);
      if (steps.size() > 1)
        copied += steps[i].lookup_tokens;
      for (const auto& selection : steps[i].selections) {
        row.sampler->Accept(selection.token);
        row.text += selection.piece;
        --row.left;
      }
      row.done = steps[i].stop || row.left == 0 ||
                 (steps[i].selections.empty() && !steps[i].stop);
    }
  }
  CHECK(rows[0].text == doc && rows[1].text == doc,
        "copying rows in a batch: " + rows[0].text + " | " + rows[1].text);
  CHECK(rows[2].text == alone,
        "the drafter's row beside them: " + rows[2].text + " vs " + alone);
  CHECK(copied == 0, "no copies beside other rows");
  fake::reset();
}

// Reasoning levels a package does not declare become the nearest one it has;
// a package that always thinks gets its lowest when thinking is turned off.
void TestPackageReasoning() {
  std::cerr << "reasoning: levels in the package's terms\n";
  const std::string always = R"({"thinking":"always","reasoning_instructions":)"
                             R"({"low":"l","high":"h","max":"m"}})";
  const std::string toggle =
      R"({"thinking":"toggle","thinking_off_efforts":["off","minimal"],)"
      R"("reasoning_instructions":{"low":"l","high":"h","xhigh":"x"}})";
  // The effort and the thinking switch the chat program is asked for.
  const auto asked = [](const std::string& chat, ReasoningOptions reasoning) {
    fake::reset();
    Fixture f(false, 1, chat);
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser, "Hi");
    request.reasoning = reasoning;
    CHECK(f.runner->PreparePrompt(request).has_value());
    const auto body = json::parse(fake::state().chat_body);
    const auto* kwargs = body.find("chat_template_kwargs");
    return body.member_str("reasoning_effort", "-") +
           (kwargs == nullptr ? "" : " " + kwargs->dump());
  };
  using Effort = ReasoningEffort;
  const auto effort = [&](const std::string& chat, Effort level) {
    return asked(chat, {.effort = level});
  };
  CHECK(effort(always, Effort::kMinimal) == "low");
  CHECK(effort(always, Effort::kLow) == "low");
  CHECK(effort(always, Effort::kMedium) == "high");
  CHECK(effort(always, Effort::kXHigh) == "max");
  CHECK(effort(toggle, Effort::kMinimal) == "minimal",
        "the package's own way to turn thinking off");
  CHECK(effort(toggle, Effort::kMedium) == "high");
  CHECK(effort(toggle, Effort::kMax) == "xhigh");
  const auto off = asked(always, {.enabled = false});
  CHECK(off == "low", "it always thinks: " + off);
  const auto switched = asked(toggle, {.enabled = false});
  CHECK(switched == R"(- {"enable_thinking":false})", switched);
  // Chat Completions turns thinking on with every effort it is given.
  const auto on = asked(toggle, {.enabled = true, .effort = Effort::kMedium});
  CHECK(on == R"(high {"enable_thinking":true})", on);
  // The template decides what to do with earlier turns' reasoning.
  const auto kept = asked(always, {.preserve_thinking = false});
  CHECK(kept == R"(- {"preserve_thinking":false})", kept);
  CHECK(asked(always, {}) == "-", "nothing asked, nothing sent");
  CHECK(effort({}, Effort::kMedium) == "medium", "no declared levels");
  fake::reset();
}

// Images are projected on the first prefill that needs them, and not again for
// a turn whose row already holds them.
void TestImageProjection() {
  std::cerr << "images: a row that holds one does not project it again\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(false, 2);
  // The byte-level fake has no image rows, and renders the whole body for
  // this marker: the marker's bytes stand for the rows.
  const std::string marker = "Q7shared9";
  std::size_t end = 0;
  const auto prepare = [&](const std::string& question) {
    ext::ChatRequest request;
    ext::ChatMessage user(ext::ChatRole::kUser, marker + question);
    user.images.push_back(
        {.bytes = std::make_shared<const std::vector<std::uint8_t>>(
             std::vector<std::uint8_t>{1, 2, 3})});
    request.messages = {user};
    fake::state().media.clear();
    auto prompt = f.runner->PreparePrompt(request);
    CHECK(prompt.has_value());
    const std::string text(prompt->tokens.begin(), prompt->tokens.end());
    const auto start = text.find(marker);
    CHECK(start != std::string::npos, text);
    end = start + marker.size();
    fake::state().media = {{static_cast<std::uint32_t>(start),
                            static_cast<std::uint32_t>(marker.size())}};
    prompt = f.runner->PreparePrompt(request);
    CHECK(prompt.has_value());
    return *prompt;
  };
  LoomSlot slot(0, f.pool);
  loom_text_embed_decoder_t* decoder = nullptr;
  loom_text_embed_decoder_open(f.model->embed(), &decoder);
  LoomState state(slot, decoder);
  const auto run = [&](const ext::TextPreparedPrompt& prompt,
                       std::size_t offset, std::size_t stop) {
    f.runner->SetPromptContext(state, prompt.context);
    while (offset < stop)
      offset += f.runner->Prefill(state, prompt.tokens, offset, stop - offset)
                    .consumed_tokens;
  };
  const auto first = prepare("What is it?");
  fake::state().projected_from.clear();
  run(first, 0, end);
  CHECK(!fake::state().projected_from.empty() &&
            fake::state().projected_from.front() == 0,
        "the first prefill projects the image");
  // Epochs are 64 tokens here: later spans of this prefill continue the row.
  std::vector<bool> selects(fake::state().request_selects.size(), true);
  CHECK(!selects.empty());
  if (!selects.empty())
    selects.front() = false;
  CHECK(fake::state().request_selects == selects,
        "only the span that starts the row runs without a selection");
  fake::state().projected_from.clear();
  fake::state().request_selects.clear();
  const auto next = prepare("How many?");
  run(next, end, next.tokens.size());
  CHECK(fake::state().projected_from.empty(), "not for the text after it");
  selects.assign(fake::state().request_selects.size(), true);
  CHECK(!selects.empty() && fake::state().request_selects == selects,
        "a span that continues a row selects, to run whole");

  // An epoch that stops early leaves no token of the prompt out: the row holds
  // all but the last, which waits for its sampler.
  fake::state().request_block = 32;
  const std::string tail = "How many, and which of them is the largest one?";
  const auto longer = prepare(tail + tail);
  f.runner->ReconcileComponentState(state, 0);
  run(longer, 0, end);
  run(longer, end, longer.tokens.size());
  CHECK(loom_text_embed_row_position(f.model->embed(), 0) ==
            longer.tokens.size() - 1,
        std::to_string(loom_text_embed_row_position(f.model->embed(), 0)) +
            " of " + std::to_string(longer.tokens.size()));
  fake::reset();
}

// The prefix new conversations share: the leading system turns, up to where
// the first user turn's content starts; none without system turns or tools.
void TestSharedPrefix() {
  std::cerr << "shared prefix: system turns for the next conversation\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(false, 2);
  ext::ChatRequest request;
  request.messages.emplace_back(ext::ChatRole::kSystem, "Q7shared9 rules");
  request.messages.emplace_back(ext::ChatRole::kUser, "Hi there");
  const auto prompt = f.runner->PreparePrompt(request);
  CHECK(prompt.has_value());
  const std::string text(prompt->tokens.begin(), prompt->tokens.end());
  const auto shared = prompt->shared_prefix_tokens;
  CHECK(shared > 0 && shared < prompt->cache_prefix_tokens,
        "between the system turn and the assistant framing: " +
            std::to_string(shared));
  CHECK(text.substr(0, shared).find("Q7shared9 rules") != std::string::npos &&
            text.substr(0, shared).find("Hi there") == std::string::npos,
        "it holds the system turn, not the user's: " + text.substr(0, shared));
  ext::ChatRequest plain;
  plain.messages.emplace_back(ext::ChatRole::kUser, "Q7shared9 Hi");
  CHECK(f.runner->PreparePrompt(plain)->shared_prefix_tokens == 0,
        "no system turns and no tools: nothing shared");
  fake::reset();
}

// Kernels the compiler rejects at the sessions' span count: one retry with a
// multiple of 8, and a model that loads.
void TestSpanCapacityRetry() {
  std::cerr << "open: a span count Loom cannot compile is widened once\n";
  fake::reset();
  fake::state().reject_spans_below = 8;
  {
    Fixture f(false, 4);
    CHECK(fake::state().opened_spans == 8, "reopened with room for 8 spans");
    CHECK(f.model->info().rows == 4, "still four sessions");
  }
  fake::reset();
  fake::state().reject_spans_below = 2;
  {
    Fixture f(false, 2);
    CHECK(fake::state().opened_spans == 2, "a span count that compiles stays");
  }
  fake::reset();
}

// The copy gate: copies that make epochs slower back off, copies that make
// them faster keep going, with short drafting runs to keep measuring.
void TestCopyGate() {
  std::cerr << "copy gate: copies stay only where they speed epochs up\n";
  // Feeds `epochs` eligible epochs at width 2: copying epochs run at
  // `copy_rate` tokens/ms, the others at `plain_rate`. Returns how many
  // copied.
  const auto run = [](CopyGate& gate, double copy_rate, double plain_rate,
                      int epochs) {
    int copied = 0;
    for (int e = 0; e < epochs; ++e) {
      const bool copy = gate.Allow(2);
      copied += copy;
      gate.Observe(2, copy, copy ? copy_rate : plain_rate, 1.0);
    }
    return copied;
  };
  {
    CopyGate gate;
    const int copied = run(gate, 12.0, 10.0, 640);
    // Copying runs of 56 epochs between drafting runs of 8.
    CHECK(copied >= 640 * 56 / 64 - 24,
          "faster copies keep copying: " + std::to_string(copied));
  }
  {
    CopyGate gate;
    const int copied = run(gate, 7.0, 10.0, 640);
    CHECK(copied < 640 / 4,
          "slower copies back off: " + std::to_string(copied));
    CHECK(run(gate, 7.0, 10.0, 640) < 640 / 16,
          "and stay off while they keep losing");
  }
  {
    // Width 1 learns apart from width 2.
    CopyGate gate;
    run(gate, 7.0, 10.0, 640);
    int alone = 0;
    for (int e = 0; e < 64; ++e) {
      const bool copy = gate.Allow(1);
      alone += copy;
      gate.Observe(1, copy, copy ? 12.0 : 10.0, 1.0);
    }
    CHECK(alone >= 48,
          "another width copies on its own measure: " + std::to_string(alone));
  }
}

// The package's rendering as text, and the prompt's token count.
void TestRenderAndCount() {
  std::cerr << "render: the package's prompt as text, and its token count\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(false, 2);
  const auto request = Fixture::DefaultRequest();
  const auto prepared = f.runner->PreparePrompt(request);
  CHECK(prepared.has_value());
  const auto text = f.runner->RenderPrompt(request);
  CHECK(text.has_value() && text->rfind("PROMPT:", 0) == 0,
        "the chat program's rendering: " + text.value_or("(none)"));
  CHECK(f.runner->CountPromptTokens(request) == prepared->tokens.size(),
        "counted as prepared");
  fake::reset();
}

// tool_choice none renders no tools (the package would render them anyway).
void TestToolChoiceNone() {
  std::cerr << "tool_choice none: the tools stay out of the prompt\n";
  fake::reset();
  Fixture f(false, 2);
  ext::ChatRequest request;
  request.messages.emplace_back(ext::ChatRole::kUser, "Q7shared9");
  request.tools.push_back(
      {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
  const auto with_tools = f.runner->RenderPrompt(request);
  CHECK(with_tools && with_tools->find("get_weather") != std::string::npos,
        "auto renders the tools: " + with_tools.value_or("(none)"));
  request.tool_choice = ext::ChatRequest::ToolChoice::kNone;
  const auto without = f.runner->RenderPrompt(request);
  CHECK(without && without->find("get_weather") == std::string::npos &&
            without->find("tool_choice") == std::string::npos,
        "none renders none: " + without.value_or("(none)"));
  fake::reset();
}

// --speculative off: a package with a drafter opens without it and decodes
// undrafted epochs, and no step reports a draft.
void TestSpeculativeOff() {
  std::cerr << "speculative off: the package's drafter stays idle\n";
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().draft_depth = 3;
  std::string drafted_state;
  {
    Fixture drafted(false, 2);
    drafted_state = drafted.model->Fingerprint();
    CHECK(drafted.model->draft_depth() == 3,
          "the package's drafter by default");
    CHECK(!fake::state().opened_undrafted &&
              drafted.runner->Descriptor().draft_limit == 3,
          "loaded, and reported to the host");
  }
  fake::state().draft_depth = 3;
  Fixture off(false, 2, {}, true);
  CHECK(off.model->draft_depth() == 0, "off: no drafted step");
  CHECK(fake::state().opened_undrafted &&
            off.runner->Descriptor().draft_limit == 0,
        "off: the drafter is not loaded");
  CHECK(off.model->Fingerprint() != drafted_state,
        "off: state saved without the drafter has its own key");
  auto slot = std::make_unique<LoomSlot>(0, off.pool);
  loom_text_embed_decoder_t* decoder = nullptr;
  loom_text_embed_decoder_open(off.model->embed(), &decoder);
  LoomState state(*slot, decoder);
  state.SetStopAtEos(true);
  auto prepared = off.runner->PreparePrompt(Fixture::DefaultRequest());
  off.runner->SetPromptContext(state, prepared->context);
  for (std::size_t offset = 0;;) {
    const auto step = off.runner->Prefill(state, prepared->tokens, offset, 64);
    offset += step.consumed_tokens;
    if (step.decode_ready)
      break;
  }
  sampling::SamplerState sampler({}, std::span<const sampling::TokenId>());
  for (int i = 0; i < 4; ++i) {
    const ext::TextRunnerDecode decode{state, 8, sampler};
    auto steps = off.runner->DecodeBatch(std::span(&decode, 1));
    if (steps.front().failure)
      std::rethrow_exception(steps.front().failure);
    CHECK(steps.front().selections.size() == 1 &&
              steps.front().draft_rounds == 0 &&
              steps.front().draft_tokens == 0,
          "off: one undrafted token per step");
    for (const auto& selection : steps.front().selections)
      sampler.Accept(selection.token);
  }
  fake::reset();
}

// A package that needs its drafter to open still serves with --speculative
// off, undrafted; memory that ran out is not tried again with more.
void TestUndraftedFallback() {
  std::cerr << "speculative off: a package that needs its drafter keeps it\n";
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().draft_depth = 3;
  const std::string drafted_state = Fixture(false, 2).model->Fingerprint();
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().draft_depth = 3;
  fake::state().undrafted_error = "prepare.loom: INVALID_ARGUMENT; depth";
  {
    Fixture off(false, 2, {}, true);
    CHECK(off.model->Fingerprint() == drafted_state,
          "its state is the drafter's, and so is its key");
    CHECK(fake::state().opens == 2 && !fake::state().opened_undrafted,
          "opened again with the drafter");
    CHECK(off.model->draft_depth() == 0 &&
              off.runner->Descriptor().draft_limit == 0,
          "which stays unused");
  }
  fake::reset();
  fake::state().draft_depth = 3;
  fake::state().undrafted_error = "pool.c: RESOURCE_EXHAUSTED; no memory";
  bool refused = false;
  try {
    Fixture off(false, 2, {}, true);
  } catch (const std::runtime_error& error) {
    refused = std::string_view(error.what()).find("RESOURCE_EXHAUSTED") !=
              std::string_view::npos;
  }
  CHECK(refused && fake::state().opens == 1, "out of memory: refused at once");
  fake::reset();
}

// A drafted step counts the tokens the drafter proposed, not its full depth;
// a package that does not say counts as the full depth.
void TestDraftCounts() {
  std::cerr << "draft counts: what the drafter proposed\n";
  for (const std::uint32_t said : {0u, 2u, 7u, UINT32_MAX}) {
    fake::reset();
    fake::state().script = PeakScript;
    fake::state().draft_depth = 7;
    fake::state().proposals = said;
    Fixture f(false, 1);
    LoomSlot slot(0, f.pool);
    loom_text_embed_decoder_t* decoder = nullptr;
    loom_text_embed_decoder_open(f.model->embed(), &decoder);
    LoomState state(slot, decoder);
    auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
    f.runner->SetPromptContext(state, prepared->context);
    for (std::size_t offset = 0; offset < prepared->tokens.size();)
      offset += f.runner->Prefill(state, prepared->tokens, offset, 64)
                    .consumed_tokens;
    sampling::SamplerState sampler({}, std::span<const sampling::TokenId>());
    const ext::TextRunnerDecode decode{state, 16, sampler};
    const auto steps = f.runner->DecodeBatch(std::span(&decode, 1));
    if (steps.front().failure)
      std::rethrow_exception(steps.front().failure);
    CHECK(steps.front().draft_rounds == 1 &&
              steps.front().draft_tokens == std::min(said, 7u),
          "proposed " + std::to_string(said) + ", counted " +
              std::to_string(steps.front().draft_tokens));
  }
  fake::reset();
}

// The cache keys checkpoints by the GPU Loom's driver names, without HIP.
void TestDeviceArch() {
  std::cerr << "device: the architecture comes from Loom's driver\n";
  fake::reset();
  Fixture f(false, 1);
  const LoomAdapter adapter(f.model, 1, std::nullopt);
  CHECK(adapter.DeviceArch() == "gfx1151", "the fake driver's GPU");
}

// The calls ScanCalls reads from `text` with the Gemma 4 syntax.
std::vector<ext::ScannedToolCall> ScanScanned(
    std::size_t index, std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  const auto& syntax = ScannedSyntax(index);
  const std::string_view markers[] = {syntax.open};
  std::vector<ext::ScannedToolCall> calls;
  ScanCalls(syntax, text, markers, &calls, spans, partial);
  return calls;
}

std::vector<ext::ScannedToolCall> ScanGemma4(
    std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  return ScanScanned(0, text, partial, spans);
}

std::vector<ext::ScannedToolCall> ScanInkling2(
    std::string_view text, bool partial,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  return ScanScanned(1, text, partial, spans);
}

void TestScannedGemma4() {
  std::cerr << "gemma4: native calls stream through the registered dialect\n";
  CHECK(kScannedFormats[0].call_format == "gemma4");
  const std::string text =
      "<|tool_call>call:get_weather{city:<|\"|>Paris, \"FR\"<|\"|>,days:3,"
      "opts:{units:<|\"|>c<|\"|>,hours:[1,2]},ok:true}<tool_call|>"
      " and <|tool_call>call:noop{}<tool_call|>";
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const auto calls = ScanGemma4(text, false, &spans);
  CHECK(calls.size() == 2 && spans.size() == 2, "two calls");
  if (calls.size() == 2) {
    const auto& first = calls[0];
    CHECK(first.name == "get_weather" && first.complete && first.valid);
    CHECK(first.arguments.size() == 4, std::to_string(first.arguments.size()));
    if (first.arguments.size() == 4) {
      CHECK(first.arguments[0].name == "city" &&
            first.arguments[0].value == "Paris, \"FR\"" &&
            first.arguments[0].is_string);
      CHECK(first.arguments[1].name == "days" &&
            first.arguments[1].value == "3" && !first.arguments[1].is_string);
      CHECK(first.arguments[2].value == R"({"units":"c","hours":[1,2]})",
            first.arguments[2].value);
      CHECK(first.arguments[3].value == "true");
    }
    CHECK(calls[1].name == "noop" && calls[1].arguments.empty());
    CHECK(text.substr(spans[0].second, spans[1].first - spans[0].second) ==
              " and ",
          "the text between calls is content");
  }

  // Every prefix: at most the one unfinished call, its arguments and its
  // open string only growing, and nothing of the closing delimiter.
  std::size_t last_arguments = 0;
  std::string last_open;
  bool saw_open = false;
  const auto first_call_end = text.find("<tool_call|>") + 12;
  for (std::size_t n = 1; n < first_call_end; ++n) {
    const auto partial = ScanGemma4(std::string_view(text).substr(0, n), true);
    CHECK(partial.size() <= 1, "prefix " + std::to_string(n));
    if (partial.empty())
      continue;
    const auto& call = partial[0];
    CHECK(call.name == "get_weather", "prefix name " + call.name);
    CHECK(call.arguments.size() >= last_arguments, "arguments only grow");
    if (call.arguments.size() > last_arguments)
      last_open.clear();
    last_arguments = call.arguments.size();
    if (call.unfinished) {
      saw_open = true;
      CHECK(call.unfinished->value.starts_with(last_open) &&
                call.unfinished->value.find("<|") == std::string::npos,
            "open string grows: '" + call.unfinished->value + "'");
      last_open = call.unfinished->value;
    }
  }
  CHECK(saw_open, "an open string streams");

  // Malformed calls are content; a lone marker in prose too.
  CHECK(ScanGemma4("<|tool_call>call:x{a:}<tool_call|>", false).empty());
  CHECK(ScanGemma4("<|tool_call> is a marker", false).empty());
  CHECK(ScanGemma4("<|tool_call>call:x{a:1", true).size() == 1,
        "an unfinished call may still complete");

  // The package reader's calls, spelled back natively, scan to the same.
  const auto markup = WriteCalls(
      ScannedSyntax(0),
      R"([{"function":{"name":"get_weather","arguments":)"
      R"("{\"days\":3,\"city\":\"Paris\",\"opts\":{\"b\":[true,null]}}"}},)"
      R"({"function":{"name":"bad","arguments":"{\"q\":\"x<|\\\"|>y\"}"}}])");
  CHECK(markup ==
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,"
            "opts:{b:[true,null]}}<tool_call|>",
        markup);
  const auto back = ScanGemma4(markup, false);
  CHECK(back.size() == 1 && back[0].arguments.size() == 3);
}

// Numbers arrive in the model's own digits, in a finished call, in one that is
// still being written and in one spelled back from the package's reader.
void TestScannedNumbers() {
  std::cerr << "scanned calls: numbers keep their digits\n";
  const std::string numbers =
      R"("a":1.50,"b":1234567890123456789012345,"c":-0,"d":1E5,)"
      R"("e":[2.0,{"f":1.10}])";
  const std::string gemma =
      "<|tool_call>call:f{a:1.50,b:1234567890123456789012345,c:-0,d:1E5,"
      "e:[2.0,{f:1.10}],g:1e400}<tool_call|>";
  const std::string inkling =
      R"(<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{)" +
      numbers + R"(,"g":1e400}}<|end_message|>)";
  const std::string mistral =
      "<[TOOL_CALLS]>f<[ARGS]>{" + numbers + R"(,"g":1e400})";
  const auto tag = [](std::string_view key, std::string_view value) {
    return "<arg_key>" + std::string(key) + "</arg_key>\n<arg_value>" +
           std::string(value) + "</arg_value>\n";
  };
  const std::string glm =
      "<tool_call>f\n" + tag("a", "1.50") +
      tag("b", "1234567890123456789012345") + tag("c", "-0") + tag("d", "1E5") +
      tag("e", R"([2.0,{"f":1.10}])") + tag("g", "1e400") + "</tool_call>";
  const std::array<std::string, 4> texts{gemma, inkling, mistral, glm};
  for (std::size_t index = 0; index < texts.size(); ++index) {
    const auto& text = texts[index];
    for (const bool partial : {false, true}) {
      // A partial call lacks some of its closing text; Mistral's has one brace.
      const std::size_t cut = !partial ? 0 : index == 2 ? 0 : 5;
      const auto calls = ScanScanned(
          index, std::string_view(text).substr(0, text.size() - cut), partial);
      CHECK(calls.size() == 1 && calls[0].arguments.size() == 6,
            "every argument is read");
      if (calls.size() != 1 || calls[0].arguments.size() != 6)
        continue;
      std::string read;
      for (std::size_t i = 0; i < 5; ++i)
        read += (i == 0 ? "\"" : ",\"") + calls[0].arguments[i].name +
                "\":" + calls[0].arguments[i].value;
      CHECK(read == numbers, read);
      // Outside json::parse's range: text rather than a lost call.
      CHECK(calls[0].arguments[5].value == "1e400" &&
                calls[0].arguments[5].is_string,
            calls[0].arguments[5].value);
    }
    json::Value function = json::Value::object();
    function["name"] = "f";
    function["arguments"] = "{" + numbers + "}";
    json::Value call = json::Value::object();
    call["function"] = std::move(function);
    json::Value list = json::Value::array();
    list.push_back(std::move(call));
    const auto markup = WriteCalls(ScannedSyntax(index), list.dump());
    CHECK(markup.find("1.50") != std::string::npos &&
              markup.find("1234567890123456789012345") != std::string::npos &&
              markup.find("-0") != std::string::npos &&
              markup.find("1E5") != std::string::npos,
          markup);
  }
  // Every number outside the range stays text.
  for (const std::string& word :
       {std::string("-1.5E+400"), std::string(400, '9'),
        std::string(400, '9') + ".5e1"}) {
    const auto calls =
        ScanGemma4("<|tool_call>call:f{a:" + word + "}<tool_call|>", false);
    CHECK(calls.size() == 1 && calls[0].arguments.size() == 1 &&
              calls[0].arguments[0].is_string &&
              calls[0].arguments[0].value == word,
          word);
  }
  // Other text is still malformed.
  for (const auto* word :
       {"1.2.3", "1e", "e400", "1e4x", "01e400", "-", "1.e400", "+1e400"})
    CHECK(ScanGemma4(
              "<|tool_call>call:f{a:" + std::string(word) + "}<tool_call|>",
              false)
              .empty(),
          word);
}

// GLM's tagged arguments carry no types.
void TestScannedGlm() {
  std::cerr << "glm: tagged arguments stream as the model writes them\n";
  CHECK(kScannedFormats[3].call_format == "glm");
  const auto scan_glm = [](std::string_view text, bool partial) {
    const std::array markers{std::string_view("<tool_call>")};
    std::vector<ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanCalls(ScannedSyntax(3), text, markers, &calls, &spans, partial);
    return calls;
  };
  const std::string text =
      "<tool_call>write\n<arg_key>path</arg_key>\n<arg_value>a <b> \"c\""
      "</arg_value>\n<arg_key>mode</arg_key><arg_value>420</arg_value>"
      "<arg_key>opts</arg_key><arg_value>{\"x\":[1,2]}</arg_value>"
      "<arg_key>text</arg_key><arg_value>3 apples</arg_value></tool_call>"
      "<tool_call>noop</tool_call>";
  const auto calls = scan_glm(text, false);
  CHECK(calls.size() == 2, std::to_string(calls.size()));
  if (calls.size() == 2 && calls[0].arguments.size() == 4) {
    const auto& arguments = calls[0].arguments;
    CHECK(calls[0].name == "write" && calls[0].complete && calls[0].valid);
    CHECK(arguments[0].name == "path" && arguments[0].value == "a <b> \"c\"" &&
          arguments[0].is_string);
    CHECK(arguments[1].value == "420" && !arguments[1].is_string);
    CHECK(arguments[2].value == R"({"x":[1,2]})" && !arguments[2].is_string);
    CHECK(arguments[3].value == "3 apples" && arguments[3].is_string);
    CHECK(calls[1].name == "noop" && calls[1].arguments.empty());
  } else {
    CHECK(false, "four arguments");
  }

  // Every prefix: what was reported only grows and keeps its type.
  std::size_t closed = 0;
  std::string open;
  bool streamed = false;
  const auto end = text.find("</tool_call>") + 12;
  for (std::size_t n = 1; n < end; ++n) {
    const auto partial = scan_glm(std::string_view(text).substr(0, n), true);
    CHECK(partial.size() <= 1, "prefix " + std::to_string(n));
    if (partial.empty())
      continue;
    const auto& call = partial[0];
    CHECK(call.name == "write", "prefix name " + call.name);
    CHECK(call.arguments.size() >= closed, "arguments only grow");
    if (call.arguments.size() > closed) {
      CHECK(open.empty() || (call.arguments[closed].is_string &&
                             call.arguments[closed].value.starts_with(open)),
            "a streamed string stays one");
      open.clear();
    }
    closed = call.arguments.size();
    if (call.unfinished) {
      streamed = true;
      CHECK(call.unfinished->value.starts_with(open) &&
                call.unfinished->value.find("</") == std::string::npos,
            "open string grows: '" + call.unfinished->value + "'");
      open = call.unfinished->value;
    }
  }
  CHECK(streamed, "an open string streams");

  // Values that only look like JSON are text under their own name, and JSON
  // keeps the model's spelling: the schema may declare a string.
  for (const auto& [value, is_string] :
       std::initializer_list<std::pair<std::string, bool>>{
           {"", true},
           {"007", true},
           {"2026-12-23", true},
           {"1.2.3", true},
           {"[package]\nname = \"demo\"", true},
           {"{oops", true},
           {"\"quoted\"", true},
           {"1.50", false},
           {"12345678901234567890", false},
           {"{\n  \"a\": [1, 2]\n}\n", false},
           {" 42\n", false}}) {
    const auto call = scan_glm(
        "<tool_call>write<arg_key>text</arg_key>"
        "<arg_value>" +
            value + "</arg_value></tool_call>",
        false);
    CHECK(call.size() == 1 && call[0].arguments.size() == 1, value);
    if (call.size() == 1 && call[0].arguments.size() == 1) {
      const auto& argument = call[0].arguments[0];
      CHECK(argument.name == "text", "name of '" + value + "'");
      CHECK(argument.value == value, argument.value);
      CHECK(argument.is_string == is_string, "type of '" + value + "'");
    }
  }

  // Loom's reader drops white space around the name, on both sides.
  const auto spaced = scan_glm(
      "<tool_call>\nwrite\n<arg_key>a</arg_key><arg_value>b</arg_value>\n"
      "</tool_call>",
      false);
  CHECK(spaced.size() == 1 && spaced[0].name == "write", "spaced name");
  CHECK(scan_glm("<tool_call> is a marker", false).empty());
  CHECK(scan_glm("<tool_call>x<b>1</b></tool_call>", false).empty());

  // The package reader's calls, spelled back natively, scan to the same.
  const auto markup = WriteCalls(
      ScannedSyntax(3),
      R"([{"function":{"name":"get_weather","arguments":)"
      R"("{\"city\":\"Paris\",\"days\":3}"}},)"
      R"({"function":{"name":"bad","arguments":"{\"q\":\"</arg_value>\"}"}}])");
  CHECK(markup ==
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris"
            "</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>"
            "</tool_call>",
        markup);
}

void TestScannedInkling2() {
  std::cerr << "inkling2: native calls stream through the registered dialect\n";
  CHECK(kScannedFormats[1].call_format == "inkling2");
  const std::string text =
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      R"({"name":"get_weather","args":{"city":"Paris, \"FR\"","days":3,)"
      R"("opts":{"units":"c","hours":[1,2]},"ok":true}})"
      "<|end_message|><|message_model|>noop<|content_invoke_tool_json|>"
      R"({"name":"noop","args":{}})"
      "<|end_message|>";
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const auto calls = ScanInkling2(text, false, &spans);
  CHECK(calls.size() == 2 && spans.size() == 2, "two calls");
  if (calls.size() == 2 && spans.size() == 2) {
    const auto& first = calls[0];
    CHECK(first.name == "get_weather" && first.complete && first.valid);
    CHECK(first.arguments.size() == 4, std::to_string(first.arguments.size()));
    if (first.arguments.size() == 4) {
      CHECK(first.arguments[0].name == "city" &&
                first.arguments[0].value == "Paris, \"FR\"" &&
                first.arguments[0].is_string,
            first.arguments[0].value);
      CHECK(first.arguments[1].value == "3" && !first.arguments[1].is_string);
      CHECK(first.arguments[2].value == R"({"units":"c","hours":[1,2]})",
            first.arguments[2].value);
      CHECK(first.arguments[3].value == "true");
    }
    CHECK(calls[1].name == "noop" && calls[1].arguments.empty());
    CHECK(spans[0].first == 0 && spans[0].second == spans[1].first &&
              spans[1].second == text.size(),
          "the calls cover the text");
  }

  // Every prefix: at most the one unfinished call, its arguments and its
  // open string only growing.
  std::size_t last_arguments = 0;
  std::string last_open;
  bool saw_open = false;
  const auto first_call_end = text.find("<|end_message|>") + 15;
  for (std::size_t n = 1; n < first_call_end; ++n) {
    const auto partial =
        ScanInkling2(std::string_view(text).substr(0, n), true);
    CHECK(partial.size() <= 1, "prefix " + std::to_string(n));
    if (partial.empty())
      continue;
    const auto& call = partial[0];
    CHECK(call.name == "get_weather", "prefix name " + call.name);
    CHECK(call.arguments.size() >= last_arguments, "arguments only grow");
    if (call.arguments.size() > last_arguments)
      last_open.clear();
    last_arguments = call.arguments.size();
    if (call.unfinished) {
      saw_open = true;
      CHECK(call.unfinished->value.starts_with(last_open),
            "open string grows: '" + call.unfinished->value + "'");
      last_open = call.unfinished->value;
    }
  }
  CHECK(saw_open, "an open string streams");

  // Other messages start with the same opener: they are content. So are a
  // call whose repeated name differs and malformed arguments.
  CHECK(
      ScanInkling2("<|message_model|><|content_text|>Hi<|end_message|>", false)
          .empty());
  CHECK(ScanInkling2("<|message_model|><|content_thinking|>x<|end_message|>",
                     true)
            .empty());
  CHECK(ScanInkling2("<|message_model|>a<|content_invoke_tool_json|>"
                     R"({"name":"b","args":{}})"
                     "<|end_message|>",
                     false)
            .empty(),
        "the name must repeat");
  CHECK(ScanInkling2("<|message_model|>a<|content_invoke_tool_json|>"
                     R"({"name":"a","args":{"q":}})"
                     "<|end_message|>",
                     false)
            .empty());
  CHECK(ScanInkling2("<|message_model|>a<|content_invoke_tool_json|>"
                     R"({"name":"a","args":{"q":1)",
                     true)
                .size() == 1,
        "an unfinished call may still complete");

  // The package reader's calls, spelled back natively, scan to the same.
  const auto markup = WriteCalls(
      ScannedSyntax(1), R"([{"function":{"name":"get_weather","arguments":)"
                        R"("{\"city\":\"Paris\",\"days\":3}"}}])");
  CHECK(markup ==
            "<|message_model|>get_weather<|content_invoke_tool_json|>"
            R"({"name":"get_weather","args":{"city":"Paris","days":3}})"
            "<|end_message|>",
        markup);
  const auto back = ScanInkling2(markup, false);
  CHECK(back.size() == 1 && back[0].arguments.size() == 2);

  // A package's response: a call's header streams raw only once its invoke
  // marker shows it is a call, and not inside reasoning.
  const auto scripted = [](int base, std::string plan) {
    return [base, plan](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0)
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[index < static_cast<int>(plan.size())
              ? static_cast<unsigned char>(plan[index])
              : fake::kEos] = 5.0F;
    };
  };
  const std::string call =
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      R"({"name":"get_weather","args":{"city":"Paris"}})"
      "<|end_message|>";
  const std::string thought =
      "<|message_model|><|content_thinking|>maybe "
      "<|message_model|>f<|content_invoke_tool_json|> later<|end_message|>";
  for (const bool tools : {true, false}) {
    fake::reset();
    fake::state().withhold_calls = true;
    fake::state().call_marker = "<|message_model|>";
    Fixture f(
        false, 2,
        R"({"call_format":"inkling2","call_marker":"<|content_invoke_tool_json|>",)"
        R"("think_open":"<|message_model|><|content_thinking|>",)"
        R"("think_end":"<|end_message|>","thinking":"toggle"})");
    CHECK(f.runner->ToolDialectId() == "loom-inkling2",
          "Inkling 2 packages parse their own dialect");
    ext::ChatRequest request = Fixture::DefaultRequest();
    if (tools)
      request.tools.push_back(
          {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    const auto prompt = f.runner->PreparePrompt(request);
    CHECK(prompt.has_value());
    if (!prompt)
      continue;
    fake::state().script = scripted(static_cast<int>(prompt->tokens.size()),
                                    "ok " + thought + call + call);
    const auto run = f.Generate(0, {}, 400, request);
    if (!tools) {
      CHECK(!run.pieces.empty() &&
                run.text.substr(
                    0, run.text.size() - run.pieces.back().size()) == "ok ",
            "no tools, no raw calls: " + run.text);
      continue;
    }
    CHECK(run.text == "ok " + call + call,
          "both calls raw from their header, the thought not: " + run.text);
    std::size_t city = 0;
    for (std::string streamed; city < run.pieces.size(); ++city) {
      streamed += run.pieces[city];
      if (streamed.find("Paris") != std::string::npos)
        break;
    }
    CHECK(city + 10 < run.pieces.size(),
          "arguments stream before the calls end");
  }
  fake::reset();
}

// Mistral calls stream as the model writes them, under marker names the host
// looks for. Only the control tokens open one; a call's id is left out.
void TestMistralCalls() {
  std::cerr << "mistral: native calls stream through the registered dialect\n";
  CHECK(kScannedFormats[2].call_format == "mistral");
  const auto scripted = [](int base, std::string plan) {
    return [base, plan](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0)
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[index < static_cast<int>(plan.size())
              ? static_cast<unsigned char>(plan[index])
              : fake::kEos] = 5.0F;
    };
  };
  const auto run = [&](const std::string& plan) {
    fake::reset();
    fake::state().withhold_calls = true;
    fake::state().call_marker = "[TOOL_CALLS]";
    fake::state().controls = {
        {1, "[TOOL_CALLS]"}, {2, "[ARGS]"}, {3, "[CALL_ID]"}};
    Fixture f(false, 2,
              R"({"call_format":"mistral","call_marker":"[TOOL_CALLS]",)"
              R"("think_open":"[THINK]","think_end":"[/THINK]"})");
    CHECK(f.runner->ToolDialectId() == "loom-mistral",
          "Mistral packages parse their own dialect");
    ext::ChatRequest request = Fixture::DefaultRequest();
    request.tools.push_back(
        {.name = "get_weather", .parameters_json = R"({"type":"object"})"});
    const auto prompt = f.runner->PreparePrompt(request);
    CHECK(prompt.has_value());
    fake::state().script =
        scripted(static_cast<int>(prompt->tokens.size()), plan);
    return f.Generate(0, {}, 400, request);
  };
  const std::string paris = R"({"city": "Paris", "note": "[ARGS] <b>"})";
  const std::string rome = R"({"city": "Rome"})";
  const auto calls = run("ok \1get_weather\2" + paris +
                         "\1get_weather\3"
                         "ab12\2" +
                         rome);
  CHECK(calls.text == "ok <[TOOL_CALLS]>get_weather<[ARGS]>" + paris +
                          "<[TOOL_CALLS]>get_weather<[ARGS]>" + rome,
        calls.text);
  std::size_t city = 0;
  for (std::string streamed; city < calls.pieces.size(); ++city) {
    streamed += calls.pieces[city];
    if (streamed.find("Paris") != std::string::npos)
      break;
  }
  CHECK(city + 10 < calls.pieces.size(),
        "arguments stream before the calls end");
  const Syntax syntax = MistralStreamSyntax();
  const std::string_view marker = syntax.open;
  std::vector<ext::ScannedToolCall> parsed;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  ScanCalls(syntax, calls.text, {&marker, 1}, &parsed, &spans, false);
  CHECK(parsed.size() == 2 && parsed[0].name == "get_weather" &&
            parsed[0].arguments.size() == 2 &&
            parsed[0].arguments[1].value == "[ARGS] <b>" &&
            parsed[1].name == "get_weather" && parsed[1].complete,
        "the host reads both calls");

  const std::string prose = "It writes [TOOL_CALLS] and [ARGS]. ";
  const auto spelled = run(prose + "\1get_weather\2" + rome);
  CHECK(spelled.text == prose + "<[TOOL_CALLS]>get_weather<[ARGS]>" + rome,
        "a spelled marker stays prose: " + spelled.text);

  // Control tokens that open no call stay as written: in a string argument
  // (a model that writes about its own format), in prose and in a header that
  // never completes, whose id must not swallow the next call.
  const std::string call = "<[TOOL_CALLS]>get_weather<[ARGS]>";
  const auto quoted = run(
      "\1get_weather\2{\"city\": \"\1f\3x\2{ \\\" }\"}\1get_weather\2" + rome);
  CHECK(quoted.text ==
            call + R"({"city": "[TOOL_CALLS]f[CALL_ID]x[ARGS]{ \" }"})" + call +
                rome,
        quoted.text);
  const auto cut_header = run("\1f\3ab12\1get_weather\2" + rome);
  CHECK(cut_header.text == "[TOOL_CALLS]f[CALL_ID]ab12" + call + rome,
        cut_header.text);
  const auto named = run("\1 opens a call, \2 its arguments, \1f\2.");
  CHECK(named.text ==
            "[TOOL_CALLS] opens a call, [ARGS] its arguments, "
            "[TOOL_CALLS]f[ARGS].",
        named.text);
  CHECK(run("Write \1").text == "Write [TOOL_CALLS]",
        "a header the response ends in is text");

  // Without calls to parse the client never sees the respelled markers.
  MistralRespell respell;
  std::string fed;
  for (const std::string_view token :
       {"[TOOL_CALLS]", "f", "[ARGS]", "{\"a\"", ":[1,", "{}]}", " [ARGS]"})
    fed += respell.Feed(token);
  CHECK(fed == "<[TOOL_CALLS]>f<[ARGS]>{\"a\":[1,{}]} [ARGS]", fed);
  fake::reset();
}

// tool_choice "none": a call the model writes anyway is text, spelled as the
// host's JSON dialect does and never with the parser's own marker names.
void TestUnaskedMistralCall() {
  std::cerr << "mistral: an unasked call is plain text\n";
  fake::reset();
  fake::state().withhold_calls = true;
  fake::state().call_marker = "[TOOL_CALLS]";
  fake::state().tools_json =
      R"([{"function":{"name":"f","arguments":"{\"a\":1}"}}])";
  Fixture f(false, 2,
            R"({"call_format":"mistral","call_marker":"[TOOL_CALLS]"})");
  ext::ChatRequest request = Fixture::DefaultRequest();
  request.tools.push_back(
      {.name = "f", .parameters_json = R"({"type":"object"})"});
  request.tool_choice = ext::ChatRequest::ToolChoice::kNone;
  const auto prompt = f.runner->PreparePrompt(request);
  CHECK(prompt.has_value());
  const std::string plan = "[TOOL_CALLS]f[ARGS]{\"a\":1}";
  fake::state().script = [base = static_cast<int>(prompt->tokens.size()), plan](
                             int last, int position, float* out) {
    PeakScript(last, position, out);
    const int index = position - base;
    if (index < 0)
      return;
    for (int v = 0; v < fake::kBytes; ++v)
      out[v] = -20.0F;
    out[index < static_cast<int>(plan.size())
            ? static_cast<unsigned char>(plan[index])
            : fake::kEos] = 5.0F;
  };
  const auto text = f.Generate(0, {}, 100, request).text;
  CHECK(text.find(R"("arguments":{"a":1})") != std::string::npos &&
            text.find("<[") == std::string::npos,
        text);
  fake::reset();
}

// Under pool pressure the least recently used checkpoint goes first: a
// prefix every request restores outlives ones captured after it.
void TestCheckpointRelease() {
  std::cerr << "checkpoints: released least recently used first\n";
  fake::reset();
  std::vector<const void*> order;
  {
    Fixture f(false, 2);
    auto* const shared = reinterpret_cast<loom_text_embed_checkpoint_t*>(0x10);
    auto* const first = reinterpret_cast<loom_text_embed_checkpoint_t*>(0x20);
    auto* const second = reinterpret_cast<loom_text_embed_checkpoint_t*>(0x30);
    const auto shared_id = f.model->Keep(shared);
    const auto first_id = f.model->Keep(first);
    f.model->Keep(second);
    CHECK(f.model->Use(shared_id) == shared, "a restore finds it");
    CHECK(f.model->ReleaseLeastRecent());
    CHECK(f.model->ReleaseLeastRecent());
    CHECK(fake::state().released == std::vector<const void*>({first, second}),
          "captured-only checkpoints go first");
    CHECK(f.model->Use(first_id) == nullptr, "a released one misses");
    CHECK(f.model->Use(shared_id) == shared, "the restored one stays");
    CHECK(f.model->ReleaseLeastRecent());
    CHECK(!f.model->ReleaseLeastRecent(), "none left");
    order = fake::state().released;
  }
  CHECK(order.size() == 3 && fake::state().released.size() == 3,
        "nothing is released twice at close");
  fake::reset();
}

void TestParsedCallsWhole() {
  std::cerr << "parsed calls: any size reaches Gufo; withheld text no call "
               "took stays content\n";
  const auto scripted = [](int base, std::string plan) {
    return [base, plan](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0)
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[index < static_cast<int>(plan.size())
              ? static_cast<unsigned char>(plan[index])
              : fake::kEos] = 5.0F;
    };
  };
  const std::string plan = "ok <tool_call> spelled in prose.";
  // Larger than the 64 KiB first read.
  const std::string big(200000, 'a');
  enum class Parse { kCall, kNone, kRejected, kTruncated };
  for (const Parse parse :
       {Parse::kCall, Parse::kNone, Parse::kRejected, Parse::kTruncated}) {
    fake::reset();
    fake::state().withhold_calls = true;
    if (parse == Parse::kRejected)
      fake::state().tools_error = "INVALID_ARGUMENT; no function name";
    else if (parse == Parse::kCall)
      fake::state().tools_json =
          R"([{"id":"c0","type":"function","function":{"name":"write",)"
          R"("arguments":"{\"text\":\")" +
          big + R"(\"}"}}])";
    Fixture f(false, 2);
    const auto prompt = f.runner->PreparePrompt(Fixture::DefaultRequest());
    CHECK(prompt.has_value());
    fake::state().script =
        scripted(static_cast<int>(prompt->tokens.size()), plan);
    const auto run = f.Generate(0, {}, parse == Parse::kTruncated ? 20 : 200);
    switch (parse) {
      case Parse::kCall:
        CHECK(run.stopped, "the response ends at EOS");
        CHECK(run.text.starts_with("ok "), "the content first");
        CHECK(run.text.find(big) != std::string::npos,
              "the whole call: " + std::to_string(run.text.size()) + " bytes");
        CHECK(run.text.find("spelled") == std::string::npos,
              "the parsed text stays out");
        break;
      case Parse::kNone:
      case Parse::kRejected:
        CHECK(run.text == plan, "the withheld text as content: " + run.text);
        break;
      case Parse::kTruncated:
        // An unfinished call at the token limit is dropped, as before.
        CHECK(run.text == "ok ", "a cut call stays out: " + run.text);
        break;
    }
  }
  fake::reset();
}

// Calls the package's reader returns at the end (Qwen, unknown formats) keep
// the digits of their numbers in Gufo's markup.
void TestParsedCallDigits() {
  std::cerr << "parsed calls: numbers keep their digits\n";
  const std::string calls =
      R"([{"function":{"name":"f","arguments":"{\"a\":1.50,)"
      R"(\"b\":[1234567890123456789012345,{\"c\":-0}],\"d\":1E5}"}}])";
  const auto json = ToolMarkup(calls);
  CHECK(json.find(R"("arguments":{"a":1.50,)"
                  R"("b":[1234567890123456789012345,{"c":-0}],"d":1E5})") !=
            std::string::npos,
        json);
  const auto qwen = ToolMarkup(calls, true);
  CHECK(qwen.find("<parameter=a>\n1.50\n</parameter>") != std::string::npos &&
            qwen.find("<parameter=b>\n[1234567890123456789012345,{\"c\":-0}]\n"
                      "</parameter>") != std::string::npos &&
            qwen.find("<parameter=d>\n1E5\n</parameter>") != std::string::npos,
        qwen);
}

void TestSamplingDefaults() {
  std::cerr << "sampling: the package's defaults\n";
  // What a request resolves to, as the server does it: the published
  // defaults, then server options, then the request's own fields.
  const auto resolve = [](const std::string& card, const std::string& config,
                          const sampling::SamplingConfig& server = {},
                          const sampling::SamplingOverrides& given = {}) {
    fake::reset();
    fake::state().script = PeakScript;
    g_card_extra = card;
    g_llm_config_extra = config;
    Fixture f(false, 1);
    g_card_extra.clear();
    g_llm_config_extra.clear();
    const auto defaults = f.runner->Descriptor().sampling_defaults;
    if (defaults)
      sampling::ValidateTextSamplingDefaults(*defaults);
    return std::pair{defaults, sampling::ResolveTextSampling(
                                   defaults, std::nullopt, server, given)};
  };
  const auto preset = [](const std::string& sampling) {
    return R"("presets":{"only":{"options":{"sampling":)" + sampling + "}}}";
  };
  const std::string qwen = R"({"temperature":1.0,"top_p":0.95,"top_k":20})";

  // Applied, from the served preset and before llm_config.json's.
  {
    const auto [defaults, config] =
        resolve(preset(qwen), R"("sampling_defaults":{"temperature":0.3})");
    CHECK(defaults.has_value(), "published");
    CHECK(config.temperature == 1.0F && config.top_p == 0.95F &&
          config.top_k == 20);
    CHECK(defaults && defaults->thinking_enabled == defaults->thinking_disabled,
          "for every thinking mode");
  }
  // The preset served, not another one of the card.
  {
    const auto [defaults, config] = resolve(
        R"("presets":{"other":{"options":{"sampling":{"temperature":0.1}}},)"
        R"("chat":{"options":{"sampling":)" +
            qwen + "}}}",
        {});
    CHECK(config.temperature == 1.0F && config.top_k == 20);
  }
  // llm_config.json's, under either name packages use.
  for (const std::string key : {"sampling_defaults", "sampling"}) {
    const auto [defaults, config] = resolve({}, "\"" + key + "\":" + qwen);
    CHECK(config.temperature == 1.0F && config.top_k == 20, key);
  }
  // Server options win, an explicit greedy and an explicit zero included.
  {
    const auto [defaults, config] =
        resolve(preset(qwen), {}, {.temperature = 0.0F, .top_k = 0},
                {.temperature = true, .top_k = true});
    CHECK(config.temperature == 0.0F && config.top_k == 0 &&
          config.top_p == 0.95F);
  }
  // Absent: greedy, as before.
  {
    const auto [defaults, config] = resolve({}, {});
    CHECK(!defaults.has_value(), "nothing to publish");
    CHECK(config.temperature == 0.0F && config.top_k == 0 &&
          config.top_p == 1.0F);
  }
  // Partly given: the others stay as without defaults. Values no request
  // could send are left out.
  {
    const auto [defaults, config] =
        resolve(preset(R"({"temperature":0.6,"top_k":-1,"top_p":"x"})"), {});
    CHECK(config.temperature == 0.6F && config.top_k == 0 &&
          config.top_p == 1.0F);
  }
  // The served preset names min_p: the package's sampler has it.
  {
    const auto [defaults, config] =
        resolve(preset(R"({"temperature":1.0,"min_p":0.005})"), {});
    CHECK(config.min_p == 0.005F, "min_p");
  }
  // Nothing Gufo cannot send the package's sampler is claimed: a min_p only
  // llm_config.json names, and penalties.
  {
    const auto [defaults, config] =
        resolve({}, R"("sampling":{"temperature":1.0,"min_p":0.005,)"
                    R"("presence_penalty":1.5})");
    CHECK(defaults && config.temperature == 1.0F);
    CHECK(config.min_p == 0.0F && config.presence_penalty == 0.0F);
  }
  fake::reset();
}

// The host puts its own call instructions into a system message of their own
// when the client sent none. The package's template has its own, so nothing of
// that message reaches it, not even an empty system prompt.
void TestInstructionMessage() {
  std::cerr << "chat body: no system message the client did not send\n";
  ext::ChatRequest request = Fixture::DefaultRequest();
  const auto plain = ChatBody("m", request);
  ext::ChatMessage added{ext::ChatRole::kSystem, ""};
  added.framing_suffix = "If a tool is needed, respond using JSON.";
  request.messages.insert(request.messages.begin(), added);
  CHECK(ChatBody("m", request) == plain, ChatBody("m", request));
  // The client's own empty system message stays: the host appends to it.
  auto& own = request.messages.front();
  own.framing_suffix = "\n\n" + own.framing_suffix;
  const auto empty = ChatBody("m", request);
  CHECK(empty.find(R"("role":"system")") != std::string::npos, empty);
  request.messages.front().content = "Be brief.";
  const auto system = ChatBody("m", request);
  CHECK(system.find(R"("content":"Be brief.")") != std::string::npos, system);
}

void TestSamplingBody() {
  std::cerr << "sampling: every control reaches the package\n";
  fake::reset();
  fake::state().script = PeakScript;
  Fixture f(false, 1);
  const auto bound = [&](const sampling::SamplingConfig& config) {
    (void)f.Generate(0, config, 2);
    return json::parse(fake::state().bound_body);
  };
  const auto number = [](const json::Value& body, const char* key) {
    const auto* value = body.find(key);
    return value != nullptr && value->is_number() ? value->as_double() : -1.0;
  };
  // Neutral values are sent: a field left out takes the package's default.
  auto body =
      bound({.temperature = 0.0F, .top_k = 0, .top_p = 1.0F, .seed = 0});
  CHECK(number(body, "temperature") == 0.0);
  CHECK(number(body, "top_k") == 0.0, "no limit");
  CHECK(number(body, "top_p") == 1.0);
  CHECK(number(body, "seed") == 0.0, "zero is a seed");
  body = bound({.temperature = 1.0F, .top_p = 0.0F});
  CHECK(number(body, "top_p") > 0.0 && number(body, "top_p") < 1e-30,
        "zero is refused: the smallest value instead");
  body = bound({.temperature = 1.0F, .top_k = 20});
  CHECK(number(body, "top_k") == 20.0);
  CHECK(body.find("seed") == nullptr, "no seed: the package draws one");
  body = bound({.temperature = 1.0F, .min_p = 0.5F});
  CHECK(body.find("min_p") == nullptr, "not to a sampler without it");

  // With and without logits, a package whose sampler has min_p gets it, zero
  // included, and stays on the device.
  for (const bool logits : {false, true}) {
    fake::reset();
    fake::state().script = PeakScript;
    g_card_extra =
        R"("presets":{"only":{"options":{"sampling":{"min_p":0.005}}}})";
    Fixture own(logits, 1);
    g_card_extra.clear();
    for (const float min_p : {0.5F, 0.0F}) {
      (void)own.Generate(0, {.temperature = 1.0F, .min_p = min_p}, 2);
      const auto sent = json::parse(fake::state().bound_body);
      CHECK(number(sent, "min_p") == min_p, std::to_string(min_p));
      CHECK(sent.find("logits") == nullptr, "sampled on the device");
    }
  }
  fake::reset();
}

void TestExtraStops() {
  std::cerr << "extra stops: llm_config's extra_eos_ids end a response\n";
  for (const bool logits : {false, true}) {
    fake::reset();
    fake::state().script = PeakScript;
    std::vector<int> free_run;
    {
      Fixture f(logits, 2);
      free_run = f.Generate(0, {}, 24).tokens;
    }
    CHECK(free_run.size() == 24);
    if (free_run.size() < 24)
      continue;
    // The first token that does not appear before position 6 stops there.
    std::size_t at = 6;
    while (at < free_run.size() &&
           std::find(free_run.begin(), free_run.begin() + at, free_run[at]) !=
               free_run.begin() + at)
      ++at;
    CHECK(at < free_run.size(), "a token new after position 6");
    if (at >= free_run.size())
      continue;
    const int stop = free_run[at];
    g_llm_config_extra = R"("extra_eos_ids":[)" + std::to_string(stop) + "]";
    fake::reset();
    fake::state().script = PeakScript;
    Fixture f(logits, 2);
    g_llm_config_extra.clear();
    CHECK(f.runner->IsStopToken(static_cast<std::uint32_t>(stop)),
          "an extra stop is a stop token");
    const auto run = f.Generate(0, {}, 24);
    CHECK(run.stopped, "the response stops");
    CHECK(run.stop_token == static_cast<TextRunnerToken>(stop),
          "and names the token");
    CHECK(
        run.tokens == std::vector<int>(free_run.begin(), free_run.begin() + at),
        std::string(logits ? "logits" : "device") +
            ": the same tokens up to the stop: " +
            std::to_string(run.tokens.size()) + " of " + std::to_string(at));
  }
  fake::reset();
}

// A drafted epoch may take an extra stop token and go on: the response ends
// there, and the token named is that stop, not a second one after it or the
// row's later selection. The stop is tried at every place of a verified batch.
void TestExtraStopInsideDraft() {
  std::cerr << "extra stops: one inside accepted drafts is the one named\n";
  bool passed_the_stop = false;
  for (std::size_t shift = 0; shift < 4; ++shift) {
    fake::reset();
    const std::string doc =
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu" +
        std::string(shift, 'u') + "#% nu xi omicron pi rho sigma tau upsilon";
    fake::state().draft_depth = 3;
    fake::state().own_accepts = 3;
    g_llm_config_extra = R"("extra_eos_ids":[)" +
                         std::to_string(static_cast<int>('#')) + "," +
                         std::to_string(static_cast<int>('%')) + "]";
    Fixture f(false, 1);
    g_llm_config_extra.clear();
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser, "Q7copy9");
    const int base =
        static_cast<int>(f.runner->PreparePrompt(request)->tokens.size());
    fake::state().script = [doc, base](int last, int position, float* out) {
      PeakScript(last, position, out);
      const int index = position - base;
      if (index < 0 || index >= static_cast<int>(doc.size()))
        return;
      for (int v = 0; v < fake::kBytes; ++v)
        out[v] = -20.0F;
      out[static_cast<unsigned char>(doc[index])] = 5.0F;
    };
    const auto run = f.Generate(0, {}, 400, request);
    const auto stop = std::ranges::find(run.tokens, static_cast<int>('#'));
    passed_the_stop |= stop != run.tokens.end() && stop + 1 != run.tokens.end();
    CHECK(run.stopped && run.text == doc.substr(0, doc.find('#')),
          "the response ends before it: " + run.text);
    CHECK(run.stop_token == static_cast<TextRunnerToken>('#'),
          "the stop is named");
  }
  CHECK(passed_the_stop, "a row went on after its stop");
  fake::reset();
}

void TestFailedModelIsLost() {
  std::cerr << "failure: a failed epoch ends the model, a refused one not\n";
  for (const bool refused : {true, false}) {
    fake::reset();
    fake::state().script = PeakScript;
    Fixture f(false, 2);
    CHECK(f.runner->DeviceUsable(), "a loaded model is usable");
    auto slot = std::make_unique<LoomSlot>(0, f.pool);
    loom_text_embed_decoder_t* decoder = nullptr;
    loom_text_embed_decoder_open(f.model->embed(), &decoder);
    LoomState state(*slot, decoder);
    auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
    f.runner->SetPromptContext(state, prepared->context);
    for (std::size_t offset = 0;;) {
      const auto step = f.runner->Prefill(state, prepared->tokens, offset, 64);
      offset += step.consumed_tokens;
      if (step.decode_ready)
        break;
    }
    // Loom checks a plan before it submits anything; other errors come from
    // submitted work (release builds keep only the status code).
    fake::state().decode_error =
        refused ? "model.c:1340: INVALID_ARGUMENT; invalid text epoch span 0"
                : "UNKNOWN";
    sampling::SamplerState sampler({}, std::span<const sampling::TokenId>());
    const ext::TextRunnerDecode decode{state, 8, sampler};
    auto steps = f.runner->DecodeBatch(std::span(&decode, 1));
    CHECK(steps.front().failure != nullptr, "the epoch failed");
    CHECK(f.runner->DeviceUsable() == refused,
          refused ? "a refused plan keeps the model" : "the model is lost");
    CHECK((f.runner->PollDevice() == ext::DeviceProbeStatus::kLost) == !refused,
          "the idle probe agrees");
  }
  fake::reset();
}

// Decodes one row back to back, as the scheduler does, while `work` runs on
// another thread from the first epoch on. Each epoch ends only once `work`
// waits for the model's lock or is done, so no sleep or timeout decides the
// result. Returns the epochs `work` waited for, or `limit` when it was still
// waiting after as many.
template<class Work>
std::size_t EpochsBeside(Fixture& f, std::size_t limit, Work work) {
  LoomSlot slot(0, f.pool);
  loom_text_embed_decoder_t* decoder = nullptr;
  loom_text_embed_decoder_open(f.model->embed(), &decoder);
  LoomState state(slot, decoder);
  const auto prepared = f.runner->PreparePrompt(Fixture::DefaultRequest());
  f.runner->SetPromptContext(state, prepared->context);
  for (std::size_t offset = 0; offset < prepared->tokens.size();)
    offset +=
        f.runner->Prefill(state, prepared->tokens, offset, 64).consumed_tokens;

  std::atomic<bool> done{false};
  std::thread worker;
  std::size_t epochs = 0;
  std::optional<std::size_t> waited;
  fake::state().on_decode = [&] {
    if (!worker.joinable())
      worker = std::thread([&] {
        work(slot);
        done = true;
      });
    while (!done && f.model->mutex().waiting() == 0)
      std::this_thread::yield();
    if (done && !waited)
      waited = epochs;
    ++epochs;
  };
  sampling::SamplerState sampler({}, std::span<const sampling::TokenId>());
  while (!waited && epochs < limit) {
    const ext::TextRunnerDecode decode{state, 1000, sampler};
    const auto steps = f.runner->DecodeBatch(std::span(&decode, 1));
    CHECK(steps.front().failure == nullptr, "the epoch ran");
  }
  worker.join();
  fake::state().on_decode = nullptr;
  return waited.value_or(limit);
}

void TestLockIsFair() {
  std::cerr << "lock: decode epochs let other threads in\n";
  fake::reset();
  fake::state().script = PeakScript;
  fake::state().pinnable = true;
  {
    Fixture f(false, 2);
    LoomAdapter adapter(f.model, 2, std::nullopt);
    // A checkpoint capture takes the lock once, after the epoch in flight.
    bool captured = false;
    const auto capture = EpochsBeside(f, 50, [&](const LoomSlot& slot) {
      std::array<std::byte, kMarkerBytes> bytes{};
      NullStream stream;
      captured =
          adapter.CapturePrivate(slot, kEndpoint, bytes, stream).Wait() ==
          cache::TransferResult::kSucceeded;
    });
    CHECK(captured && fake::state().pins == 1, "the row was pinned");
    CHECK(capture == 1, "epochs: " + std::to_string(capture));
  }
  fake::reset();
}

// Requests are prepared, counted, tokenized and freed while an epoch runs:
// none of it waits for the epoch in flight.
void TestPreparesBesideEpochs() {
  std::cerr << "lock: preparing a request does not wait for an epoch\n";
  fake::reset();
  fake::state().script = PeakScript;
  {
    Fixture f(false, 2);
    auto request = Fixture::DefaultRequest();
    request.messages.insert(request.messages.begin(),
                            {ext::ChatRole::kSystem, "Be brief."});
    const auto beside = [&](const char* what, auto work) {
      bool worked = false;
      const auto epochs =
          EpochsBeside(f, 50, [&](const LoomSlot&) { worked = work(); });
      CHECK(worked, std::string(what) + " returned a result");
      CHECK(epochs == 0,
            std::string(what) + " waited: " + std::to_string(epochs));
    };
    const auto prepare = [&] {
      const auto prepared = f.runner->PreparePrompt(request);
      (void)f.runner->InitialOutputState(request);
      return prepared && !prepared->tokens.empty();
    };
    beside("a short prompt", prepare);
    beside("counting", [&] {
      return f.runner->CountPromptTokens(request).value_or(0) > 0;
    });
    beside("a template", [&] {
      return !f.runner->RenderPrompt(request).value_or("").empty();
    });
    beside("tokenizing", [&] {
      const auto tokens = f.runner->Tokenize("some text");
      return f.runner->Decode(tokens) == "some text";
    });
    beside("the vocabulary", [&] { return f.runner->VocabularySize() > 0; });
    request.messages.back().content = std::string(std::size_t{65} << 10, 'x');
    beside("a long prompt", prepare);
    // An image request waits for no epoch either while nothing projected it.
    request.messages.back().content = "What is this?";
    request.messages.back().images.push_back(
        {.bytes = std::make_shared<const std::vector<std::uint8_t>>(4, 1)});
    const auto with_image = [&](auto work) {
      return [&, work] {
        fake::state().media = {{0, 1}};
        const bool worked = work();
        fake::state().media.clear();
        return worked;
      };
    };
    beside("an image prompt", with_image([&] {
             const auto prepared = f.runner->PreparePrompt(request);
             return prepared &&
                    dynamic_cast<const LoomPromptContext&>(*prepared->context)
                        .has_images();
           }));
    beside("counting an image prompt", with_image([&] {
             return f.runner->CountPromptTokens(request).value_or(0) > 0;
           }));
  }
  fake::reset();
}

void TestSharedPassesAreShorter() {
  std::cerr << "scheduling: decoders wait for shorter prefill epochs\n";
  fake::reset();
  Fixture f(false, 1);
  const auto scheduling = f.runner->Descriptor().scheduling;
  CHECK(scheduling.pass_tokens == f.model->info().prefill_capacity,
        "a prompt alone fills the package's epoch");
  CHECK(scheduling.shared_pass_tokens == 4096, "beside decoders, 4,096");
}

void TestFairMutex() {
  std::cerr << "lock: recursion, order and handover\n";
  FairRecursiveMutex mutex;
  std::vector<int> order;
  std::vector<std::thread> threads;
  mutex.lock();
  mutex.lock();
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&, i] {
      const std::lock_guard lock(mutex);
      const std::lock_guard again(mutex);
      order.push_back(i);
    });
    // The next thread starts once this one is queued.
    while (mutex.waiting() != static_cast<std::size_t>(i) + 1)
      std::this_thread::yield();
  }
  mutex.unlock();
  CHECK(mutex.waiting() == 4 && order.empty(), "held until the last unlock");
  mutex.unlock();
  // This thread queues behind all four, though it is the one running.
  mutex.lock();
  CHECK(order == std::vector<int>({0, 1, 2, 3}), "arrival order");
  mutex.unlock();
  for (auto& thread : threads)
    thread.join();
  try {
    const std::lock_guard lock(mutex);
    throw std::runtime_error("released while unwinding");
  } catch (const std::exception&) {
  }
  std::thread([&] { const std::lock_guard lock(mutex); }).join();
  CHECK(mutex.waiting() == 0, "free again");
}

int main() {
  TestFairMutex();
  TestSharedPassesAreShorter();
  TestLockIsFair();
  TestPreparesBesideEpochs();
  TestDevicePathUnchanged();
  TestSpeculativeNeedsDrafter();
  TestSpeculativeOff();
  TestUndraftedFallback();
  TestDraftCounts();
  TestDeviceArch();
  TestExtraStops();
  TestExtraStopInsideDraft();
  TestSamplingDefaults();
  TestInstructionMessage();
  TestSamplingBody();
  TestMistralCalls();
  TestUnaskedMistralCall();
  TestCheckpointRelease();
  TestScannedGemma4();
  TestScannedGlm();
  TestScannedInkling2();
  TestScannedNumbers();
  TestSpanCapacityRetry();
  TestCopyGate();
  TestCopyDrafts();
  TestSharedPrefix();
  TestImageProjection();
  TestPackageReasoning();
  TestRenderAndCount();
  TestFailedModelIsLost();
  TestLogprobs();
  TestRepetitionPenalty();
  TestMinP();
  TestUnsupportedRequests();
  TestSeedStream();
  TestJsonGrammar();
  TestToolChoiceRequired();
  TestToolChoiceNone();
  TestLazyGrammarStaysOnDevice();
  TestRawCalls();
  TestParsedCallsWhole();
  TestParsedCallDigits();
  TestDialectGating();
  TestBatchMix();
  TestExecutionPlan();
  TestSelectAdvance();
  TestDialects();
  TestDialectRendering();
  TestDialectParallelAndEdges();
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cerr << "all passed\n";
  return 0;
}

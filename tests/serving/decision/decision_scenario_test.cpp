// Runs fixed scenarios through the decision service and its HTTP route with an
// injected provider, and compares the transcript with
// decision_scenarios.golden. tests/cli/src/serve has the launches. The
// golden was first recorded from the C++ service that the gufo-decision crate
// replaced.
// `--record` prints a new one.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/launch/serve_host/cpp/held_check.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/serve_scenario.hpp"

namespace {

namespace fs = std::filesystem;
namespace server = gufo::server;
using gufo::json::Value;
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;

/// What the fake provider answers.
struct Provider {
  bool probe{true};
  bool create{true};
  bool multimodal{false};
  std::optional<gufo::ext::DecisionMedia> media{};
  int throws{0};
  std::string resolve;
  std::string id;
} provider;

std::atomic<int> calls;
std::atomic<int> running;
std::atomic<int> most_running;
std::binary_semaphore gate{0};
std::binary_semaphore in_flight_entered{0};
std::binary_semaphore in_flight_resume{0};

/// Does what the request's `do` asks, else answers with the request.
struct FakeDecider : gufo::ext::DecisionRunner {
  // In the log, so that a launch shows what it unloads and when.
  ~FakeDecider() override { std::clog << "runner unloaded\n"; }
  Value DecideCancellable(const Value& request,
                          const std::function<bool()>& is_cancelled) override {
    const auto* found = request.find("do");
    const std::string task =
        found != nullptr && found->is_string() ? found->str() : "";
    if (task == "cancel_in_flight") {
      ++calls;
      in_flight_entered.release();
      in_flight_resume.acquire();
      if (is_cancelled && is_cancelled())
        throw gufo::ext::DecisionCancelledError("cancelled in flight");
      auto answer = Value::object();
      answer["cancelled"] = false;
      return answer;
    }
    if (is_cancelled && is_cancelled())
      throw gufo::ext::DecisionCancelledError("cancelled");
    return Decide(request);
  }
  Value Decide(const Value& request) override {
    ++calls;
    const int now = ++running;
    most_running = std::max(most_running.load(), now);
    struct Leave {
      ~Leave() { --running; }
    } leave;
    const auto* found = request.find("do");
    const std::string task =
        found != nullptr && found->is_string() ? found->str() : "";
    if (task == "refuse")
      throw std::invalid_argument("questions: is required");
    if (task == "too_long")
      throw gufo::ext::DecisionInputTooLongError("prompt exceeds max_context");
    if (task == "cancel unasked")
      throw gufo::ext::DecisionCancelledError("cancelled unasked");
    if (task == "fail")
      throw std::runtime_error("the graph failed");
    if (task == "fail silently")
      throw std::runtime_error("");
    if (task == "list")
      return gufo::json::parse("[1,2]");
    if (task == "null")
      return {};
    if (task == "wait")
      gate.acquire();
    if (task == "nap")
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    auto answer = Value::object();
    answer["model"] = "the runner's own";
    answer["request"] = request;
    answer["score"] = 0.1;
    answer["third"] = 1.0 / 3.0;
    return answer;
  }
  bool Multimodal() const override { return provider.multimodal; }
  gufo::ext::DecisionMedia Media() const override {
    return provider.media ? *provider.media : DecisionRunner::Media();
  }
  std::string ModelId() const override { return provider.id; }
};

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  transcript << "  create root="
             << fs::path(options.model_root).filename().string()
             << " projector=" << options.projector_path
             << " context=" << options.maximum_context_tokens
             << " options=" << options.provider_options.size() << '\n';
  if (provider.throws == 1)
    throw std::runtime_error("provider threw");
  if (provider.throws == 2)
    throw std::invalid_argument("provider refused");
  if (!provider.create) {
    *error = "weights are missing";
    return nullptr;
  }
  return std::make_unique<FakeDecider>();
}

void Describe(const server::DecisionService& service) {
  GufoApiHost host{};
  host.decisions = service.host();
  server::HttpRequest request;
  request.method = "GET";
  request.path = "/v1/models";
  const auto listed =
      gufo::json::parse(gufo::test::RouteAnswer(host, request).body);
  const auto& models = listed.find("data")->items();
  transcript << "  service: id='" << models.at(0).find("id")->str()
             << "' inputs=";
  for (const auto& input :
       models.at(0).find("architecture")->find("input_modalities")->items())
    transcript << '[' << input.str() << ']';
  transcript << " aliases=";
  for (std::size_t i = 1; i < models.size(); ++i)
    transcript << '[' << models[i].find("id")->str() << ']';
  transcript << '\n';
}

/// Calls the model as `gufo decide` does.
void Call(const server::DecisionService& service, std::string_view body) {
  const auto& host = service.host();
  const auto add = [](void* out, const std::uint8_t* data,
                      std::size_t size) noexcept {
    static_cast<std::string*>(out)->append(reinterpret_cast<const char*>(data),
                                           size);
  };
  GufoApiDecision* request = nullptr;
  std::string text;
  host.parse(server::Slice(body), &request, add, &text);
  double milliseconds = -1.0;
  const int outcome = host.decide(host.context, request, {}, {}, &milliseconds,
                                  add, add, &text);
  host.free(request);
  transcript << "  decide " << body << ": ";
  if (outcome == GUFO_API_DECIDE_ANSWERED)
    transcript << text;
  else
    transcript << (outcome == GUFO_API_DECIDE_INVALID_REQUEST ||
                           outcome == GUFO_API_DECIDE_INPUT_TOO_LONG
                       ? "refused '"
                       : "failed '")
               << text << '\'';
  transcript << (milliseconds < 0.0 && outcome == GUFO_API_DECIDE_ANSWERED
                     ? " without a time\n"
                     : "\n");
}

constexpr std::string_view kBodies[] = {
    R"({"text":"caf\u00e9","n":[1,2.5,-0.0,1e300],"nested":{"a":null}})",
    R"({"do":"refuse"})",
    R"({"do":"fail"})",
    R"({"do":"fail silently"})",
    R"({"do":"list"})",
    R"({"do":"null"})"};

void Register(gufo::ext::DecisionRunnerFactory create) {
  gufo::ext::RegisterDecisionProvider(
      {.id = "fake-decider",
       .probe = [](std::string_view) { return provider.probe; },
       .resolve =
           [](std::string_view, std::string* error) {
             *error = provider.resolve;
             return provider.resolve.empty();
           },
       .create = create});
}

// ---- `gufo decide` and the service ----

void Services() {
  Section("decision service");
  const auto create = [](std::string_view name,
                         const std::string& served = {}) {
    transcript << name << ":\n";
    std::string error;
    std::shared_ptr<server::DecisionService> service;
    try {
      std::string text;
      auto runner = server::OpenDecisionRunner({.model_root = "models/plain",
                                                .projector_path = "side.gguf",
                                                .maximum_context_tokens = 77,
                                                .provider_options = {}},
                                               &text);
      if (runner)
        service = std::make_shared<server::DecisionService>(std::move(runner),
                                                            text, served);
      else
        error = std::move(text);
    } catch (const std::exception& thrown) {
      transcript << "  threw " << thrown.what() << '\n';
      return service;
    }
    if (service)
      Describe(*service);
    transcript << "  error='" << error << "'\n";
    return service;
  };
  const auto service = create("provider's name");
  for (const auto body : kBodies)
    Call(*service, body);
  provider.multimodal = true;
  provider.id = "runner-name";
  create("runner's name");
  create("served name", "first");
  provider.media = gufo::ext::DecisionMedia{.images = true};
  create("images only", "images");
  provider.media = gufo::ext::DecisionMedia{.images = true, .audio = true};
  create("images and audio", "both");
  provider = {};
  provider.probe = false;
  create("another model");
  provider = {};
  provider.resolve = "tokenizer.json is missing";
  create("incomplete files");
  provider = {};
  provider.create = false;
  create("a failed load");
  provider = {};
  provider.throws = 1;
  create("a load that throws");
  provider.throws = 2;
  create("a load that refuses");
  provider = {};
  Register(nullptr);
  create("a provider that cannot load");
  Register(Create);
}

// ---- HTTP ----

/// The status line and the body; headers carry the date and a request ID.
std::string Answer(const std::string& response) {
  const auto body = response.find("\r\n\r\n");
  if (body == std::string::npos)
    return "no answer";
  return response.substr(0, response.find("\r\n")) + ' ' +
         std::regex_replace(response.substr(body + 4),
                            std::regex(R"("created":\d+)"), "\"created\":N");
}

std::string Post(int port, std::string_view body) {
  return Answer(SendParts(
      "127.0.0.1", port,
      {"POST /v1/systemone HTTP/1.1\r\nConnection: close"
       "\r\nContent-Length: " +
       std::to_string(body.size()) + "\r\n\r\n" + std::string(body)}));
}

void Until(const std::function<bool()>& done) {
  for (int i = 0; i < 5000 && !done(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (!done())
    transcript << "TIMEOUT\n";
}

struct Running {
  explicit Running(std::shared_ptr<server::DecisionService> service)
      : http("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
             server::HttpServerOptions{}, nullptr, nullptr,
             std::move(service)) {
    std::string error;
    if (!http.start(&error))
      throw std::runtime_error(error);
    worker = std::thread([this] { http.run(false); });
  }
  ~Running() { Stop(); }
  void Stop() {
    if (worker.joinable()) {
      http.stop();
      worker.join();
    }
  }
  server::HttpServer http;
  std::thread worker;
};

std::shared_ptr<server::DecisionService> Served() {
  std::string name;
  auto runner = server::OpenDecisionRunner(
      {.model_root = "models/plain", .maximum_context_tokens = 8192}, &name);
  return std::make_shared<server::DecisionService>(
      std::move(runner), name, "first", std::vector<std::string>{"second"});
}

void Routes() {
  Section("decision routes");
  provider.multimodal = true;
  Running serving(Served());
  const int port = serving.http.port();
  const auto get = [&](const std::string& path) {
    transcript << path << ": "
               << Answer(SendParts("127.0.0.1", port,
                                   {"GET " + path +
                                    " HTTP/1.1\r\nConnection: close\r\n\r\n"}))
               << '\n';
  };
  const auto post = [&](std::string_view body) {
    transcript << body << ": " << Post(port, body) << '\n';
  };
  for (const auto* path : {"/health", "/ready", "/v1/models", "/metrics",
                           "/v1/systemone", "/v1/chat/completions"})
    get(path);
  for (const auto body : kBodies)
    post(body);
  for (const auto body :
       {"", "{", "{} x", "[]", "null", "3", R"("text")", "{}",
        R"({"a":1,"a":2})", R"({"model":"first"})", R"({"model":"second"})",
        R"({"model":"third"})", R"({"model":""})", R"({"model":null})",
        R"({"model":3,"do":"fail"})"})
    post(body);
  get("/health");
  get("/metrics");
  provider = {};
}

/// What the log records of a request that nobody waits for.
void Cancelled() {
  Section("a cancelled decision request");
  const auto service = Served();
  GufoApiHost host{};
  host.decisions = service->host();
  server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/systemone";
  request.body = R"({"do":"fail"})";
  calls = 0;
  for (const bool cancelled : {true, false}) {
    request.is_cancelled = [cancelled] { return cancelled; };
    const auto response = gufo::test::RouteAnswer(host, request);
    transcript << "cancelled=" << cancelled << ": " << response.status << ' '
               << response.body << " calls=" << calls << '\n';
  }
}

void ConcurrentRequests() {
  Section("decision requests at once");
  Running serving(Served());
  const int port = serving.http.port();
  calls = most_running = 0;
  std::atomic<int> answered{0};
  {
    std::vector<std::thread> clients;
    for (int client = 0; client < 8; ++client) {
      clients.emplace_back([&, client] {
        for (int i = 0; i < 10; ++i) {
          const auto mine = std::to_string(client * 100 + i);
          const auto answer = Post(port, R"({"do":"nap","mine":)" + mine + "}");
          answered +=
              answer.starts_with("HTTP/1.1 200") &&
              answer.find("\"mine\":" + mine + "}") != std::string::npos;
        }
      });
    }
    for (auto& client : clients)
      client.join();
  }
  transcript << "own answers=" << answered << " calls=" << calls
             << " most at once=" << most_running << '\n';

  // A failing request leaves the next one its turn.
  calls = 0;
  auto first = std::async([&] { return Post(port, R"({"do":"wait"})"); });
  Until([] { return running == 1; });
  auto second = std::async([&] { return Post(port, R"({"do":"fail"})"); });
  auto third = std::async([&] { return Post(port, R"({"do":"fail"})"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  transcript << "while one runs: calls=" << calls << '\n';
  gate.release();
  transcript << first.get() << '\n' << second.get() << '\n';
  transcript << third.get() << '\n';

  // A client that leaves does not stop its request while it runs, but one that
  // waits gives its turn to the next.
  calls = 0;
  std::vector<net::Socket> left;
  for (const std::string body : {R"({"do":"wait"})", R"({"do":"nap"})"}) {
    left.push_back(ConnectTo("127.0.0.1", port));
    SendAll(left.back(), "POST /v1/systemone HTTP/1.1\r\nContent-Length: " +
                             std::to_string(body.size()) + "\r\n\r\n" + body);
    Until([] { return running == 1; });
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  for (const auto client : left)
    net::CloseSocket(client);
  auto next = std::async([&] { return Post(port, R"({"after":true})"); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  transcript << "after two clients left: calls=" << calls;
  gate.release();
  const auto answer = next.get();
  transcript << ", with the next request: calls=" << calls << '\n';
  transcript << answer << '\n';
}

void Shutdown() {
  Section("decision shutdown");
  Running serving(Served());
  calls = 0;
  std::vector<net::Socket> clients;
  for (const std::string body : {R"({"do":"wait"})", R"({"do":"nap"})"}) {
    clients.push_back(ConnectTo("127.0.0.1", serving.http.port()));
    SendAll(clients.back(), "POST /v1/systemone HTTP/1.1\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" +
                                body);
    Until([] { return running == 1; });
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  // Stopping closes the connections and waits for the request that runs; the
  // one behind it is skipped.
  auto stopped = std::async(std::launch::async, [&] { serving.Stop(); });
  int answered = 0;
  for (const auto client : clients) {
    char byte;
    answered += net::Receive(client, &byte, 1) > 0;
    net::CloseSocket(client);
  }
  const bool early = stopped.wait_for(std::chrono::milliseconds(50)) ==
                     std::future_status::ready;
  const int begun = calls;
  gate.release();
  stopped.get();
  transcript << "stopped early=" << early << " begun=" << begun
             << " calls=" << calls << " running=" << running
             << " answered=" << answered << '\n';
}

void Unconfigured() {
  Section("no decision service");
  Running serving(nullptr);
  transcript << Post(serving.http.port(), "{}") << '\n';
}

void CheckHeldCancel() {
  const auto check = [](bool ok, const char* what) {
    if (!ok)
      throw std::runtime_error(std::string("HeldCheck regression: ") + what);
  };

  struct State {
    int cancelled{0};
    int retains{0};
    int releases{0};
    const void* released_ptr{nullptr};
  } state;

  const auto is_cancelled = [](const void* ctx) -> int {
    return static_cast<const State*>(ctx)->cancelled;
  };
  const auto retain = [](const void* ctx) -> const void* {
    auto* s = const_cast<State*>(static_cast<const State*>(ctx));
    ++s->retains;
    return s;
  };
  const auto release = [](const void* ctx) {
    auto* s = const_cast<State*>(static_cast<const State*>(ctx));
    ++s->releases;
    s->released_ptr = ctx;
  };

  // Null cancelled callback must yield an empty std::function without calling
  // retain or release (offline `gufo decide` CLI path).
  {
    const auto fn = server::HeldCheck(GufoApiCancel{});
    check(!fn, "all-null GufoApiCancel must return empty function");
    check(!(fn && fn()),
          "empty function must evaluate false in if(fn && fn())");
  }
  {
    const auto fn = server::HeldCheck(GufoApiCancel{
        .cancelled = nullptr,
        .context = &state,
        .retain = retain,
        .release = release,
    });
    check(!fn, "null cancelled with retain/release must return empty function");
    check(state.retains == 0 && state.releases == 0,
          "null cancelled must not call retain or release");
  }

  // Non-null cancelled without retain/release.
  {
    state = {};
    const auto fn = server::HeldCheck(GufoApiCancel{
        .cancelled = is_cancelled,
        .context = &state,
        .retain = nullptr,
        .release = nullptr,
    });
    check(static_cast<bool>(fn), "non-null cancelled must return callable");
    check(!fn(), "unretained check must return false when 0");
    state.cancelled = 1;
    check(fn(), "unretained check must return true when non-zero");
    check(state.retains == 0 && state.releases == 0,
          "null retain must not call retain or release");
  }

  // Non-null cancelled with retain/release holds context across copies.
  {
    state = {};
    std::function<bool()> copy;
    {
      const auto fn = server::HeldCheck(GufoApiCancel{
          .cancelled = is_cancelled,
          .context = &state,
          .retain = retain,
          .release = release,
      });
      check(static_cast<bool>(fn), "retained check must return callable");
      check(state.retains == 1 && state.releases == 0,
            "retained check must retain once");
      check(!fn(), "retained check must return false when 0");
      copy = fn;
      check(state.retains == 1 && state.releases == 0,
            "copying held check must share reference");
    }
    check(state.releases == 0,
          "original going out of scope must not release while copy lives");
    state.cancelled = 2;
    check(copy(), "copy must still invoke cancelled with retained context");
    copy = {};
    check(state.releases == 1 && state.released_ptr == &state,
          "last copy destruction must release retained context once");
  }

  // Non-null cancelled with retain and null release must not crash on cleanup.
  {
    state = {};
    {
      const auto fn = server::HeldCheck(GufoApiCancel{
          .cancelled = is_cancelled,
          .context = &state,
          .retain = retain,
          .release = nullptr,
      });
      check(static_cast<bool>(fn) && !fn(),
            "retain with null release must still be callable");
      check(state.retains == 1, "retain must be called once");
    }
    check(state.releases == 0, "null release must not invoke release");
  }
}

void CheckErrorsAndInFlightCancel() {
  const auto check = [](bool ok, const char* what) {
    if (!ok)
      throw std::runtime_error(
          std::string("Decision error/cancel regression: ") + what);
  };

  // Single-request path: true in-flight cancellation through DecisionHost and
  // Rust route (not pre-cancelled at run_unless), plus too-long input.
  {
    const auto service = std::make_shared<server::DecisionService>(
        std::make_unique<FakeDecider>(), "fake-decider", "first");
    GufoApiHost host{};
    host.decisions = service->host();

    // 1. In-flight cancellation: enters DecideCancellable before cancel flips.
    std::atomic<bool> cancelled{false};
    server::HttpRequest req;
    req.method = "POST";
    req.path = "/v1/systemone";
    req.body = R"({"do":"cancel_in_flight"})";
    req.is_cancelled = [&] {
      return cancelled.load(std::memory_order_acquire);
    };
    calls = 0;
    auto fut = std::async(std::launch::async,
                          [&] { return gufo::test::RouteAnswer(host, req); });
    in_flight_entered.acquire();
    cancelled.store(true, std::memory_order_release);
    in_flight_resume.release();
    const auto cancel_resp = fut.get();
    check(calls == 1,
          "in-flight cancel must enter DecideCancellable (not short-circuit)");
    check(cancel_resp.status == 499, "in-flight cancel must return HTTP 499");
    check(
        cancel_resp.body.find("\"invalid_request_error\"") != std::string::npos,
        "in-flight cancel must report invalid_request_error");
    check(cancel_resp.body.find("\"cancelled\"") != std::string::npos,
          "in-flight cancel must report code=cancelled");

    // 2. DecisionInputTooLongError via HTTP route -> 400 invalid_request_error.
    req.body = R"({"do":"too_long"})";
    req.is_cancelled = {};
    const auto too_long_resp = gufo::test::RouteAnswer(host, req);
    check(too_long_resp.status == 400,
          "DecisionInputTooLongError must return HTTP 400");
    check(too_long_resp.body.find("\"invalid_request_error\"") !=
              std::string::npos,
          "too-long input must use type=invalid_request_error");
    check(too_long_resp.body.find("\"context_length_exceeded\"") !=
              std::string::npos,
          "too-long input must use code=context_length_exceeded");
    check(too_long_resp.body.find("prompt exceeds max_context") !=
              std::string::npos,
          "too-long input must preserve exception message");

    // 3. A cancelled error while the client is connected is a failure.
    req.body = R"({"do":"cancel unasked"})";
    for (const bool asks : {false, true}) {
      req.is_cancelled =
          asks ? std::function<bool()>([] { return false; }) : nullptr;
      const auto unasked = gufo::test::RouteAnswer(host, req);
      check(unasked.status == 500,
            "a cancelled error with the client connected must return 500");
      check(unasked.body.find("\"decision_failed\"") != std::string::npos,
            "a cancelled error with the client connected is decision_failed");
    }

    // 4. Direct DecisionHost::decide with empty GufoApiCancel (CLI path).
    const auto add = [](void* out, const std::uint8_t* data,
                        std::size_t size) noexcept {
      static_cast<std::string*>(out)->append(
          reinterpret_cast<const char*>(data), size);
    };
    GufoApiDecision* parsed = nullptr;
    std::string reply;
    const auto& decision_host = service->host();
    check(decision_host.parse(server::Slice(R"({"do":"too_long"})"), &parsed,
                              add, &reply) == 1,
          "parse must succeed for too_long");
    double ms = -1.0;
    const int outcome =
        decision_host.decide(decision_host.context, parsed, {}, GufoApiCancel{},
                             &ms, add, add, &reply);
    decision_host.free(parsed);
    check(outcome == GUFO_API_DECIDE_INPUT_TOO_LONG,
          "direct decide must return GUFO_API_DECIDE_INPUT_TOO_LONG");
    check(reply == "prompt exceeds max_context",
          "direct decide must return input-too-long message");
  }

  // Batched path: DecisionHost::decide_batch maps DecisionInputTooLongError
  // and DecisionCancelledError through Rust decide_batched to 400 and 499.
  {
    static std::atomic<bool> client_left;
    client_left = false;
    struct BatchFakeDecider final : gufo::ext::DecisionRunner {
      Value Decide(const Value& request) override {
        auto answer = Value::object();
        answer["request"] = request;
        return answer;
      }
      std::size_t MaxBatch() const override { return 2; }
      std::size_t DecideBatch(std::span<const Value* const> requests,
                              const BatchAnswer& answer) override {
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto* found = requests[i]->find("do");
          const std::string task =
              found != nullptr && found->is_string() ? found->str() : "";
          if (task == "too_long") {
            answer(i, {},
                   std::make_exception_ptr(gufo::ext::DecisionInputTooLongError(
                       "batch prompt exceeds max_context")));
          } else if (task == "cancel_batch" || task == "cancel_unasked") {
            client_left = task == "cancel_batch";
            answer(i, {},
                   std::make_exception_ptr(
                       gufo::ext::DecisionCancelledError("batch cancelled")));
          } else {
            auto out = Value::object();
            out["ok"] = true;
            answer(i, std::move(out), nullptr);
          }
        }
        return requests.size();
      }
    };

    const auto batch_service = std::make_shared<server::DecisionService>(
        std::make_unique<BatchFakeDecider>(), "batch-decider", "batch-first");
    GufoApiHost host{};
    host.decisions = batch_service->host();

    server::HttpRequest req;
    req.method = "POST";
    req.path = "/v1/systemone";

    req.body = R"({"do":"too_long"})";
    const auto batch_too_long = gufo::test::RouteAnswer(host, req);
    check(batch_too_long.status == 400,
          "batched too-long input must return 400");
    check(batch_too_long.body.find("\"invalid_request_error\"") !=
              std::string::npos,
          "batched too-long input must report invalid_request_error");
    check(batch_too_long.body.find("\"context_length_exceeded\"") !=
              std::string::npos,
          "batched too-long input must report context_length_exceeded");
    check(batch_too_long.body.find("batch prompt exceeds max_context") !=
              std::string::npos,
          "batched too-long input must preserve exception message");

    req.is_cancelled = [] { return client_left.load(); };
    req.body = R"({"do":"cancel_unasked"})";
    check(gufo::test::RouteAnswer(host, req).status == 500,
          "batched cancelled error with the client connected must return 500");

    req.body = R"({"do":"cancel_batch"})";
    const auto batch_499 = gufo::test::RouteAnswer(host, req);
    check(batch_499.status == 499, "batched cancel must return 499");
    check(batch_499.body.find("\"cancelled\"") != std::string::npos,
          "batched 499 must report cancelled");

    client_left = false;
    req.body = R"({"do":"ok"})";
    const auto batch_200 = gufo::test::RouteAnswer(host, req);
    check(batch_200.status == 200, "batched ok must return 200");
    check(batch_200.body.find("\"batch-first\"") != std::string::npos,
          "batched 200 must include model name");
  }
}

}  // namespace

int main(int argc, char** argv) {
  Register(Create);
  Services();
  Routes();
  Cancelled();
  ConcurrentRequests();
  Shutdown();
  Unconfigured();
  CheckHeldCancel();
  CheckErrorsAndInFlightCancel();
  return Finish(argc, argv, "decision_scenario_test", GUFO_DECISION_SCENARIOS);
}

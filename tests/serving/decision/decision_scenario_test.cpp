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

/// Does what the request's `do` asks, else answers with the request.
struct FakeDecider : gufo::ext::DecisionRunner {
  // In the log, so that a launch shows what it unloads and when.
  ~FakeDecider() override { std::clog << "runner unloaded\n"; }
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
  const int outcome =
      host.decide(host.context, request, {}, &milliseconds, add, add, &text);
  host.free(request);
  transcript << "  decide " << body << ": ";
  if (outcome == GUFO_API_DECIDE_ANSWERED)
    transcript << text;
  else
    transcript << (outcome == GUFO_API_DECIDE_INVALID_REQUEST ? "refused '"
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

}  // namespace

int main(int argc, char** argv) {
  Register(Create);
  Services();
  Routes();
  Cancelled();
  ConcurrentRequests();
  Shutdown();
  Unconfigured();
  return Finish(argc, argv, "decision_scenario_test", GUFO_DECISION_SCENARIOS);
}

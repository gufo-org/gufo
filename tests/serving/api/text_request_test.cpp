// Checks replies of the text routes that never stream, with generated bodies
// and generated results of the model: the choice and order of errors, the
// options that reach the model, and every member of the replies. The outcomes
// were pinned from the C++ handlers that the Rust routes replaced.
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/api/pinned_outcomes.hpp"

namespace {

namespace ext = gufo::ext;
namespace net = gufo::net;
namespace server = gufo::server;
using Random = std::mt19937_64;

constexpr std::array<std::string_view, 6> kTexts{"",
                                                 "plain",
                                                 "a\"\\\n\t\x01",
                                                 "h\xc3\xa9 \xe2\x82\xac",
                                                 "cut \xe2\x82",
                                                 "\xff bad \xc0\xaf end"};

template<class Items>
const auto& Pick(Random& random, const Items& items) {
  return items[random() % std::size(items)];
}

/// Answers as the last script says, and keeps what it was asked.
class Scripted final : public server::TextGenerationBackend {
public:
  std::string model_id() const override { return "plain"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 4096; }
  RequestCapabilities request_capabilities() const override {
    return {.images = false, .lora_count = 2};
  }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  void replace_lora(std::span<const ext::TextLoraScale> entries) override {
    Ask("replace_lora", entries);
    End();
  }
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancelled, bool stream, bool ignore_eos,
      std::string_view client, const std::vector<std::string>& stops,
      bool progress, bool cache_prompt, bool cache_persist, bool cache_capture,
      std::span<const ext::TextLoraScale> lora) override {
    Ask("start_complete", lora);
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling, cancelled, stream, ignore_eos, client,
        stops, progress, cache_prompt, cache_persist, cache_capture);
  }
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const gufo::sampling::SamplingConfig& sampling,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view client,
                  const std::vector<std::string>& stops, bool cache_prompt,
                  bool cache_persist, bool cache_capture) override {
    asked << "complete " << prompt << ' ' << max_tokens << ' ' << client << ' '
          << cache_prompt << cache_persist << cache_capture << ' '
          << sampling.temperature << ' ' << sampling.top_k << ' '
          << sampling.top_p << ' ' << sampling.min_p << ' ' << sampling.min_keep
          << ' ' << sampling.seed << ' ' << sampling.repeat_penalty << ' '
          << sampling.repeat_last_n << ' ' << sampling.frequency_penalty << ' '
          << sampling.presence_penalty;
    for (const auto& stop : stops)
      asked << " [" << stop << ']';
    asked << '\n';
    End();
    return result;
  }
  std::optional<std::size_t> count_chat_tokens(
      const server::ChatRequest& chat) const override {
    asked << "count " << chat.messages.size() << ' ' << chat.client_id << '\n';
    End();
    return known ? std::optional(tokens.size() * 1000003) : std::nullopt;
  }
  std::optional<std::string> render_chat_prompt(
      const server::ChatRequest& chat) const override {
    asked << "render " << chat.messages.size() << ' ' << chat.client_id << '\n';
    End();
    return known ? std::optional(result.text) : std::nullopt;
  }
  std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override {
    asked << "tokenize " << text << '\n';
    End();
    return known ? std::optional(tokens) : std::nullopt;
  }
  Result chat(const server::ChatRequest&, std::size_t,
              const gufo::sampling::SamplingConfig&, const CancellationCheck&,
              const TokenCallback&) override {
    return result;
  }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }

  void Next(Random& random) {
    using Finish = FinishReason;
    known = random() % 8 != 0;
    end = random() % 6 == 0 ? static_cast<int>(1 + random() % 6) : 0;
    message = Pick(random, kTexts);
    required = random() % 2 == 0 ? std::optional<std::size_t>(random() >> 20)
                                 : std::nullopt;
    remaining = random() % 2 == 0 ? std::optional<std::size_t>(random() % 5000)
                                  : std::nullopt;
    code = static_cast<server::TextGenerationErrorCode>(random() % 11);
    tokens.clear();
    for (std::size_t count = random() % 5; count > 0; --count)
      tokens.push_back(static_cast<std::uint32_t>(random()));
    result = {};
    result.text = Pick(random, kTexts);
    result.stop_sequence = Pick(random, std::array{"", "end", "a\"b"});
    result.finish_reason =
        Pick(random, std::array{Finish::kStop, Finish::kLength,
                                Finish::kStopSequence, Finish::kCancelled});
    result.cancelled = result.finish_reason == Finish::kCancelled;
    result.prompt_tokens = random() % 3000;
    result.cached_prompt_tokens = random() % 100;
    result.prefill_tokens = random() % 3000;
    result.completion_tokens = random() % 200;
    result.draft_tokens = random() % 50;
    result.draft_accepted_tokens = random() % 20;
    result.queue_ms = static_cast<double>(random() % 100000) / 64;
    result.ttft_ms = static_cast<double>(random() % 1000000) / 1024;
    result.mean_inter_token_ms = static_cast<double>(random() % 100000) / 4096;
    result.max_inter_token_ms = static_cast<double>(random() % 100000) / 512;
    result.prefill_ms = static_cast<double>(random() % 100000) / 16;
    result.decode_ms = static_cast<double>(random() % 100000) / 16;
  }

  SamplingDefaults defaults;
  bool known{true};
  int end{0};
  std::string message;
  std::optional<std::size_t> required;
  std::optional<std::size_t> remaining;
  server::TextGenerationErrorCode code{};
  std::vector<std::uint32_t> tokens;
  Result result;
  mutable std::ostringstream asked;

private:
  void Ask(std::string_view what,
           std::span<const ext::TextLoraScale> entries) const {
    asked << what;
    for (const auto& entry : entries)
      asked << ' ' << entry.id << '=' << entry.scale;
    asked << '\n';
  }
  void End() const {
    switch (end) {
      case 1:
        throw std::length_error(message);
      case 2:
        throw std::invalid_argument(message);
      case 3:
        throw std::runtime_error(message);
      case 4:
        throw 4;
      case 5:
      case 6:
        throw server::TextGenerationError(code, message, required, remaining);
      default:
        return;
    }
  }
};

constexpr std::string_view kValues[] = {
    "null",
    "true",
    "false",
    "0",
    "1",
    "1.0",
    "-1",
    "0.5",
    "2.5",
    "17",
    "1e300",
    "4294967295",
    "4294967296",
    R"("")",
    R"("x")",
    R"("plain")",
    R"("a\u0000b")",
    R"("\ud83d\ude00")",
    "[]",
    "{}",
    R"(["a"])",
    R"(["a","b\"","c","d"])",
    R"(["a","b","c","d","e"])",
    R"(["a",1])",
    R"([""])",
    R"([{"id":0,"scale":0.5}])",
    R"([{"id":1,"scale":2}])",
    R"([{"id":2,"scale":1}])",
    R"([{"id":0,"scale":1},{"id":0,"scale":2}])",
    R"([{"id":0,"scale":1},{"id":1,"scale":-0.25}])",
    R"([{"id":0}])",
    R"("a\u0000b")"};

/// Every member some check of `/completion` reads.
constexpr std::string_view kMembers[] = {"model",
                                         "stream",
                                         "echo",
                                         "store",
                                         "background",
                                         "n",
                                         "best_of",
                                         "stream_options",
                                         "ignore_eos",
                                         "stop",
                                         "stop_sequences",
                                         "logprobs",
                                         "top_logprobs",
                                         "suffix",
                                         "tools",
                                         "tool_choice",
                                         "parallel_tool_calls",
                                         "response_format",
                                         "output_config",
                                         "text",
                                         "reasoning",
                                         "reasoning_effort",
                                         "thinking",
                                         "chat_template_kwargs",
                                         "previous_response_id",
                                         "conversation",
                                         "include",
                                         "truncation",
                                         "modalities",
                                         "audio",
                                         "max_tokens",
                                         "max_completion_tokens",
                                         "max_output_tokens",
                                         "n_predict",
                                         "temperature",
                                         "top_p",
                                         "top_k",
                                         "min_p",
                                         "min_keep",
                                         "seed",
                                         "repeat_penalty",
                                         "repeat_last_n",
                                         "frequency_penalty",
                                         "presence_penalty",
                                         "cache_prompt",
                                         "cache_persist",
                                         "cache_capture",
                                         "lora",
                                         "prompt",
                                         "unknown",
                                         "draft_\\u0000x",
                                         "a\\u0000b"};
/// Members that `/completion` obeys.
constexpr std::pair<std::string_view, std::string_view> kGood[] = {
    {"model", R"("plain")"},
    {"model", R"("")"},
    {"n_predict", "7"},
    {"n_predict", "4294967295"},
    {"stop", R"(["a","b"])"},
    {"stop", R"("z")"},
    {"stop", "null"},
    {"temperature", "0.75"},
    {"temperature", "2"},
    {"top_p", "0.5"},
    {"top_k", "40"},
    {"min_p", "0.125"},
    {"seed", "17"},
    {"repeat_penalty", "1.5"},
    {"repeat_last_n", "32"},
    {"frequency_penalty", "-1.5"},
    {"presence_penalty", "0.25"},
    {"cache_prompt", "false"},
    {"cache_persist", "false"},
    {"cache_capture", "false"},
    {"cache_prompt", "null"},
    {"stream", "false"},
    {"n", "1"},
    {"lora", R"([{"id":1,"scale":0.5}])"},
    {"lora", "null"},
    {"lora", "[]"},
    {"stream", "null"},
    {"unknown", "[1,{}]"}};
constexpr std::string_view kPrompts[] = {R"("hi")",
                                         R"("h\u00e9\n")",
                                         R"("a\u0000b")",
                                         R"("\ud83d\ude00")",
                                         "\"\"",
                                         "null",
                                         "7",
                                         R"(["hi"])"};

std::string Member(std::string_view name, std::string_view value) {
  return '"' + std::string(name) + "\":" + std::string(value);
}

std::string Object(Random& random, std::vector<std::string> members) {
  gufo::test::Shuffle(members, random);
  std::string body = "{";
  for (const auto& member : members)
    body += (body.size() > 1 ? "," : "") + member;
  body += '}';
  // Some bodies are not JSON.
  if (random() % 40 == 0)
    body.resize(random() % body.size());
  if (random() % 60 == 0)
    body = std::string(Pick(random, kValues));
  return body;
}

std::string Completion(Random& random) {
  std::vector<std::string> members;
  if (random() % 20 != 0)
    members.push_back(Member("prompt", random() % 4 == 0
                                           ? Pick(random, kPrompts)
                                           : kPrompts[random() % 3]));
  for (std::size_t count = random() % 5; count > 0; --count) {
    const auto& [name, value] = Pick(random, kGood);
    members.push_back(Member(name, value));
  }
  if (random() % 2 == 0)
    for (std::size_t count = 1 + random() % 2; count > 0; --count)
      members.push_back(Member(Pick(random, kMembers), Pick(random, kValues)));
  return Object(random, std::move(members));
}

std::string Tokenize(Random& random) {
  std::vector<std::string> members;
  if (random() % 10 != 0)
    members.push_back(Member("content", random() % 4 == 0
                                            ? Pick(random, kValues)
                                            : Pick(random, kPrompts)));
  for (const std::string_view name :
       {"add_special", "parse_special", "with_pieces"})
    if (random() % 4 == 0)
      members.push_back(Member(
          name, random() % 3 == 0 ? Pick(random, kValues)
                                  : Pick(random, std::span(kValues).first(3))));
  return Object(random, std::move(members));
}

std::string Chat(Random& random, std::string_view messages) {
  std::vector<std::string> members;
  if (random() % 10 != 0)
    members.push_back(Member(
        messages, random() % 6 == 0 ? Pick(random, kValues)
                                    : R"([{"role":"user","content":"hi"}])"));
  for (const std::string_view name : {"model", "stream", "max_tokens", "top_k"})
    if (random() % 4 == 0)
      members.push_back(Member(name, Pick(random, kValues)));
  return Object(random, std::move(members));
}

/// The reply without what differs from run to run.
std::string Ask(int port, const std::string& path, const std::string& body) {
  const std::string request = "POST " + path +
                              " HTTP/1.1\r\nHost: test\r\nConnection: close"
                              "\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
  const net::Socket fd = ConnectTo("127.0.0.1", port);
  (void)net::SendNoSignal(fd, request.data(), request.size());
  std::string reply;
  std::array<char, 4096> buffer{};
  for (;;) {
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count <= 0)
      break;
    reply.append(buffer.data(), static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  const std::size_t end = reply.find("\r\n\r\n");
  if (end == std::string::npos)
    return "no reply";
  server::HttpResponse answer{.status = std::stoi(reply.substr(9, 3)),
                              .body = reply.substr(end + 4)};
  std::string out = gufo::test::StatusOutcome(answer);
  std::istringstream head(reply.substr(0, end));
  for (std::string line; std::getline(head, line);)
    if (!line.starts_with("Date:") && !line.starts_with("X-Request-Id:"))
      out += '\n' + line;
  return out + '\n' + answer.body;
}

#include "tests/serving/api/text_request_expected.inc"

}  // namespace

int main(int argc, char** argv) {
  gufo::test::PinnedOutcomes pinned(argc, argv, kEdgeOutcomes, kClasses,
                                    kGeneratedDigest);
  // The server logs every error reply.
  std::clog.rdbuf(nullptr);
  const auto backend = std::make_shared<Scripted>();
  const RunningServer running({}, false, "127.0.0.1", backend);
  const int port = running.server.port();
  constexpr std::pair<std::string_view, std::string_view> kRoutes[] = {
      {"/completion", ""},
      {"/tokenize", ""},
      {"/lora-adapters", ""},
      {"/apply-template", "messages"},
      {"/v1/chat/completions/input_tokens", "messages"},
      {"/v1/messages/count_tokens", "messages"},
      {"/v1/responses/input_tokens", "input"}};
  for (const auto& [path, unused] : kRoutes)
    pinned.Edge(path, Ask(port, std::string(path), "{}"));
  Random random(2441);
  for (int round = 0; round < 8000; ++round) {
    const auto& [path, messages] =
        round % 2 == 0 ? kRoutes[0] : Pick(random, kRoutes);
    backend->Next(random);
    // The server's own defaults may be out of a request's range.
    backend->defaults = {};
    if (random() % 16 == 0)
      backend->defaults.sampling.temperature = 2.5F;
    if (random() % 16 == 0)
      backend->defaults.sampling.presence_penalty = 3.0F;
    const std::string body = path == "/completion" ? Completion(random)
                             : path == "/tokenize" ? Tokenize(random)
                             : path == "/lora-adapters"
                                 ? std::string(Pick(random, kValues))
                                 : Chat(random, messages);
    backend->asked.str("");
    const std::string outcome = Ask(port, std::string(path), body);
    pinned.Generated(std::string(path) + ' ',
                     outcome + '\n' + backend->asked.str() + body);
  }
  return pinned.Finish();
}

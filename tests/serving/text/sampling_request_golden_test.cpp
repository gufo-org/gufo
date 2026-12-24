// Sends sampling options, logprobs and stop sequences to a running server's
// text endpoints and compares what the backend gets, or the rejection, with
// sampling_requests.golden. The golden was recorded from the C++ readers that
// src/protocol/chat_request replaced. `--record` prints a new one.
//
// A line is `<members> => <result>`, with one result per group of endpoints
// when they differ.
// An accepted request shows the values the backend got that differ from the
// server's defaults.
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/logprobs.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/stop_sequences.hpp"
#include "tests/serving/api/http_server_test_support.hpp"

namespace {

using gufo::sampling::SamplingConfig;
namespace json = gufo::json;
namespace server = gufo::server;

std::ostringstream transcript;

struct Endpoint {
  std::string_view name;
  std::string_view path;
  std::string_view members;
};

constexpr Endpoint kChat{"chat", "/v1/chat/completions",
                         R"("messages":[{"role":"user","content":"hi"}])"};
constexpr Endpoint kCompletions{"completions", "/v1/completions",
                                R"("prompt":"hi")"};
constexpr Endpoint kResponses{"responses", "/v1/responses", R"("input":"hi")"};
constexpr Endpoint kMessages{
    "messages", "/v1/messages",
    R"("max_tokens":9,"messages":[{"role":"user","content":"hi"}])"};
constexpr Endpoint kLlama{"completion", "/completion", R"("prompt":"hi")"};
constexpr Endpoint kEndpoints[] = {kChat, kCompletions, kResponses, kMessages,
                                   kLlama};

/// Long runs of one character and control characters, readable.
std::string Printable(std::string_view text) {
  std::string out;
  for (std::size_t i = 0; i < text.size();) {
    std::size_t run = 1;
    while (i + run < text.size() && text[i + run] == text[i])
      ++run;
    const auto byte = static_cast<unsigned char>(text[i]);
    if (run > 24) {
      out += "<" + std::to_string(run) + "x" + text[i] + ">";
      i += run;
      continue;
    }
    if (byte < 0x20 || byte >= 0x7F) {
      char escape[8];
      std::snprintf(escape, sizeof(escape), "\\x%02x", byte);
      out += escape;
    } else {
      out += text[i];
    }
    ++i;
  }
  return out;
}

std::string Number(float value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
  return text;
}

std::string Describe(const SamplingConfig& config, const SamplingConfig& base) {
  std::string out;
  const auto put = [&](std::string_view name, const std::string& value,
                       const std::string& usual) {
    if (value != usual)
      out += " " + std::string(name) + "=" + value;
  };
  const auto number = [&](std::string_view name,
                          float SamplingConfig::* field) {
    put(name, Number(config.*field), Number(base.*field));
  };
  const auto integer = [&](std::string_view name, auto field) {
    put(name, std::to_string(config.*field), std::to_string(base.*field));
  };
  number("temperature", &SamplingConfig::temperature);
  integer("top_k", &SamplingConfig::top_k);
  number("top_p", &SamplingConfig::top_p);
  number("min_p", &SamplingConfig::min_p);
  integer("min_keep", &SamplingConfig::min_keep);
  integer("seed", &SamplingConfig::seed);
  number("repeat_penalty", &SamplingConfig::repeat_penalty);
  integer("repeat_last_n", &SamplingConfig::repeat_last_n);
  number("frequency_penalty", &SamplingConfig::frequency_penalty);
  number("presence_penalty", &SamplingConfig::presence_penalty);
  if (config.logprobs)
    out += " logprobs=" + std::to_string(*config.logprobs);
  return out;
}

std::string Describe(const std::vector<std::string>& stops) {
  std::string out;
  for (const auto& stop : stops)
    out += (out.empty() ? "" : ",") + ("<" + Printable(stop) + ">");
  return out.empty() ? out : " stop=" + out;
}

/// The usual server defaults, none of them a member's own default, so that a
/// value which was read shows.
SamplingConfig Usual() {
  SamplingConfig config;
  config.temperature = 0.6F;
  config.top_k = 41;
  config.top_p = 0.9F;
  config.min_p = 0.05F;
  config.min_keep = 2;
  config.seed = 11;
  config.repeat_penalty = 1.1F;
  config.repeat_last_n = 65;
  config.frequency_penalty = 0.25F;
  config.presence_penalty = 0.5F;
  return config;
}

/// `code: message` of an error body in the usual shape, else the body.
std::string Rejection(const std::string& body) {
  const auto parsed = json::parse(body);
  if (const auto* error = parsed.find("error")) {
    const auto message = error->member_str("message");
    const auto code = error->member_str("code");
    if (body == server::ChatRejection(400, message, code).body)
      return code + ": " + Printable(message);
  }
  return Printable(body);
}

/// One connection for every request: thousands of short ones would use up the
/// machine's local ports.
gufo::server::HttpServerOptions OneConnection() {
  gufo::server::HttpServerOptions options;
  options.keep_alive = true;
  options.max_requests_per_connection = std::numeric_limits<std::size_t>::max();
  return options;
}

struct Server {
  RunningServer running{OneConnection()};
  net::Socket socket{running.Connect()};

  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  ~Server() { net::CloseSocket(socket); }

  /// The status and the body of a response.
  std::pair<std::string, std::string> Post(std::string_view path,
                                           std::string_view body) {
    const std::string request = "POST " + std::string(path) +
                                " HTTP/1.1\r\nHost: test\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" +
                                std::string(body);
    for (std::string_view left = request; !left.empty();) {
      const auto count = net::SendNoSignal(socket, left.data(), left.size());
      assert(count > 0);
      left.remove_prefix(static_cast<std::size_t>(count));
    }
    std::string response;
    const auto more = [&] {
      char buffer[4096];
      const auto count = net::Receive(socket, buffer, sizeof(buffer));
      assert(count > 0);
      response.append(buffer, static_cast<std::size_t>(count));
    };
    std::size_t end = 0;
    while ((end = response.find("\r\n\r\n")) == std::string::npos)
      more();
    end += 4;
    constexpr std::string_view kLength = "content-length: ";
    const auto length = std::search(
        response.begin(), response.begin() + static_cast<std::ptrdiff_t>(end),
        kLength.begin(), kLength.end(),
        [](unsigned char a, unsigned char b) { return std::tolower(a) == b; });
    assert(length != response.begin() + static_cast<std::ptrdiff_t>(end));
    const auto size = std::stoul(
        std::string(length + kLength.size(),
                    response.begin() + static_cast<std::ptrdiff_t>(end)));
    while (response.size() < end + size)
      more();
    assert(response.size() == end + size);
    return {response.substr(9, 3), response.substr(end)};
  }

  Server() {
    running.backend->defaults.max_tokens = 77;
    running.backend->defaults.sampling = Usual();
  }

  std::string Result(const Endpoint& endpoint, std::string_view members) {
    std::string body = "{" + std::string(endpoint.members);
    if (!members.empty())
      body += "," + std::string(members);
    body += "}";
    const int before = running.backend->calls;
    const auto [status, answer] = Post(endpoint.path, body);
    if (running.backend->calls == before)
      return status + " " + Rejection(answer);
    const auto call = running.backend->LastCall();
    return status +
           Describe(call.sampling, running.backend->defaults.sampling) +
           Describe(call.stop_sequences) +
           (call.max_tokens == (endpoint.name == "messages" ? 9U : 77U)
                ? ""
                : " limit=" + std::to_string(call.max_tokens));
  }

  /// One case on several endpoints; equal results share a line.
  template<typename Endpoints>
  void Case(const Endpoints& endpoints, std::string_view members) {
    std::vector<std::pair<std::string, std::string>> results;
    for (const Endpoint& endpoint : endpoints) {
      const auto result = Result(endpoint, members);
      auto known = results.begin();
      while (known != results.end() && known->first != result)
        ++known;
      if (known == results.end())
        results.emplace_back(result, endpoint.name);
      else
        known->second += "," + std::string(endpoint.name);
    }
    transcript << Printable(members) << " =>";
    if (results.size() == 1)
      transcript << ' ' << results.front().first;
    else
      for (const auto& [result, names] : results)
        transcript << "\n  [" << names << "] " << result;
    transcript << '\n';
  }
  void Case(std::string_view members) { Case(kEndpoints, members); }
};

void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

std::string Member(std::string_view name, std::string_view value) {
  return "\"" + std::string(name) + "\":" + std::string(value);
}

void Values(Server& server) {
  Section("no options");
  server.Case("");

  constexpr std::string_view kNotNumbers[] = {"null", "true", "false", "\"1\"",
                                              "\"\"", "[]",   "[1]",   "{}"};
  constexpr std::string_view kNumbers[] = {"0",
                                           "-0",
                                           "-0.0",
                                           "1",
                                           "1.0",
                                           "1e0",
                                           "0.1",
                                           "0.30000001192092896",
                                           "2",
                                           "-1",
                                           "-2",
                                           "3",
                                           "1.00000001",
                                           "2.00000001",
                                           "-2.00000001",
                                           "-1e-50",
                                           "1e-50",
                                           "1e-46",
                                           "0.99999999",
                                           "1.5",
                                           "1e39",
                                           "-1e39",
                                           "3.4028234663852886e38",
                                           "3.4028235677973366e38",
                                           "1e308",
                                           "1e400",
                                           "2147483647",
                                           "2147483648",
                                           "4294967295",
                                           "4294967296",
                                           "9007199254740991",
                                           "9007199254740992",
                                           "9007199254740993",
                                           "18446744073709551616"};
  for (const std::string_view field :
       {"temperature", "top_k", "top_p", "min_p", "min_keep", "seed",
        "repeat_penalty", "repeat_last_n", "frequency_penalty",
        "presence_penalty"}) {
    Section(field);
    for (const auto value : kNotNumbers)
      server.Case(Member(field, value));
    for (const auto value : kNumbers)
      server.Case(Member(field, value));
  }

  Section("llama.cpp samplers");
  for (const std::string_view field :
       {"mirostat", "mirostat_tau", "mirostat_eta", "typical_p", "tfs_z",
        "dynatemp_range", "dynatemp_exponent", "top_n_sigma", "xtc_probability",
        "xtc_threshold", "dry_multiplier", "dry_base", "dry_allowed_length",
        "dry_penalty_last_n", "dry_sequence_breakers"}) {
    for (const std::string_view value :
         {"null", "true", "\"0\"", "[]", "0", "-0.0", "1", "0.5", "0.50000001",
          "-1", "0.99999999", "2147483647", "2147483648", "1e400"})
      server.Case(Member(field, value));
  }
  for (const std::string_view members :
       {R"("xtc_probability":0.5,"xtc_threshold":0.6)",
        R"("xtc_probability":0.5,"xtc_threshold":0.5)",
        R"("xtc_probability":0.5,"xtc_threshold":-3)",
        R"("xtc_probability":0.5,"xtc_threshold":null)",
        R"("xtc_probability":null,"xtc_threshold":0.1)",
        R"("xtc_probability":-2,"xtc_threshold":0)",
        R"("dry_multiplier":1,"dry_penalty_last_n":0)",
        R"("dry_multiplier":-1,"dry_penalty_last_n":1)",
        R"("dry_multiplier":1,"dry_penalty_last_n":null)",
        R"("dry_sequence_breakers":["\n",":"])",
        R"("dry_sequence_breakers":["a",1])", R"("dry_sequence_breakers":"a")",
        R"("dry_sequence_breakers":{})"})
    server.Case(members);

  Section("unsupported and unknown members");
  for (const std::string_view members : {R"("samplers":[])",
                                         R"("samplers":null)",
                                         R"("logit_bias":null)",
                                         R"("logit_bias":{})",
                                         R"("logit_bias":[])",
                                         R"("logit_bias":{"1":2})",
                                         R"("logit_bias":false)",
                                         R"("draft":null)",
                                         R"("draft_":1)",
                                         R"("draft_n":null)",
                                         R"("n_draft":1)",
                                         R"("_draft":1)",
                                         R"("drafts":1)",
                                         R"("Draft_n":1)",
                                         R"("speculative":false)",
                                         R"("speculative.n_max":4)",
                                         R"("xtc_":1)",
                                         R"("xtc_other":null)",
                                         R"("dry_other":0)",
                                         R"("dry":1)",
                                         R"("draft_\u0000x":1)",
                                         R"("draft_\"é\\":1)",
                                         R"("draft_\u001f":1)",
                                         R"("unknown":{"a":[1]})",
                                         R"("Temperature":9)",
                                         R"("temperature ":9)",
                                         R"("typical":0.1)"})
    server.Case(members);

  Section("repeated members");
  for (const std::string_view members :
       {R"("top_p":0.5,"top_p":0.5)", R"("top_p":0.5,"top_p":9)",
        R"("unknown":1,"unknown":2)", R"("stop":"a","stop":"b")",
        R"("top_\u0070":0.5,"top_p":0.6)"})
    server.Case(members);

  Section("many at once");
  server.Case(
      R"("presence_penalty":-2,"frequency_penalty":2,"repeat_last_n":0,)"
      R"("repeat_penalty":0.5,"seed":-1,"min_keep":0,"min_p":1,"top_p":0,)"
      R"("top_k":0,"temperature":2,"mirostat":0,"typical_p":1,"foo":"bar")");
}

void Logprobs(Server& server) {
  Section("logprobs");
  for (const std::string_view value :
       {"null", "true", "false", "0", "1", "20", "21", "-1", "1.5", "\"1\"",
        "[]", "{}", "4294967296"}) {
    server.Case(Member("logprobs", value));
    server.Case(Member("top_logprobs", value));
    server.Case(R"("logprobs":true,)" + Member("top_logprobs", value));
    server.Case(R"("logprobs":false,)" + Member("top_logprobs", value));
    server.Case(R"("logprobs":null,)" + Member("top_logprobs", value));
    server.Case(R"("include":["message.output_text.logprobs"],)" +
                Member("top_logprobs", value));
    server.Case(Member("include", value));
  }
  for (const std::string_view value :
       {R"(["message.output_text.logprobs"])", R"(["other"])", "[1]",
        R"(["message.output_text.logprobs",null])",
        R"(["reasoning.encrypted_content","message.output_text.logprobs"])"})
    server.Case(Member("include", value));
}

void Stops(Server& server) {
  Section("stop sequences");
  const auto repeated = [](std::size_t count, std::string_view item) {
    std::string out = "[";
    for (std::size_t i = 0; i < count; ++i)
      out += (i ? "," : "") + std::string(item);
    return out + "]";
  };
  const auto text = [](std::size_t length) {
    return "\"" + std::string(length, 'x') + "\"";
  };
  const std::string half = text(8192 / 2);
  for (const std::string_view field : {"stop", "stop_sequences"}) {
    for (const std::string& value : std::vector<std::string>{
             "null",
             "\"\"",
             "\"a\"",
             "[]",
             "[\"\"]",
             "[\"a\"]",
             R"(["a","a"])",
             R"(["b","a","b"])",
             R"(["a",null])",
             R"([1,""])",
             R"(["",1])",
             "1",
             "true",
             "{}",
             R"({"a":"b"})",
             R"("a\u0000b")",
             R"(["\u0000"])",
             R"("é\n\"")",
             text(4096),
             text(4097),
             "[" + text(4097) + "]",
             repeated(4, "\"a\""),
             repeated(5, "\"a\""),
             repeated(5, "\"\""),
             repeated(64, "\"a\""),
             repeated(65, "\"a\""),
             repeated(4, half),
             repeated(5, half),
             "[" + half + "," + half + "," + half + "," + half + ",\"a\"]"})
      server.Case(Member(field, value));
  }
}

/// Which of two wrong members a client hears about.
void Order(Server& server) {
  constexpr std::string_view kWrong[] = {R"("temperature":"x")",
                                         R"("temperature":2.5)",
                                         R"("top_k":-1)",
                                         R"("top_p":"x")",
                                         R"("top_p":1.5)",
                                         R"("min_p":"x")",
                                         R"("min_p":-1)",
                                         R"("min_keep":-1)",
                                         R"("seed":-2)",
                                         R"("repeat_penalty":"x")",
                                         R"("repeat_penalty":0)",
                                         R"("repeat_last_n":-1)",
                                         R"("frequency_penalty":"x")",
                                         R"("frequency_penalty":3)",
                                         R"("presence_penalty":"x")",
                                         R"("presence_penalty":-3)",
                                         R"("samplers":[])",
                                         R"("draft_n":1)",
                                         R"("xtc_other":1)",
                                         R"("logit_bias":{"1":2})",
                                         R"("mirostat":"x")",
                                         R"("mirostat":1)",
                                         R"("typical_p":"x")",
                                         R"("typical_p":0.5)",
                                         R"("dynatemp_range":1)",
                                         R"("top_n_sigma":1)",
                                         R"("xtc_probability":1)",
                                         R"("dry_multiplier":1)",
                                         R"("dry_allowed_length":-1)",
                                         R"("dry_penalty_last_n":-1)",
                                         R"("dry_sequence_breakers":[])",
                                         R"("n":2)",
                                         R"("ignore_eos":1)",
                                         R"("logprobs":"x")",
                                         R"("top_logprobs":21)",
                                         R"("include":1)",
                                         R"("stop":1)",
                                         R"("stop_sequences":1)",
                                         R"("response_format":1)",
                                         R"("max_tokens":0)",
                                         R"("modalities":1)",
                                         R"("stream":1)",
                                         R"("cache_prompt":1)",
                                         R"("tool_choice":1)",
                                         R"("model":1)"};
  for (const Endpoint& endpoint : kEndpoints) {
    // A line per first member: 1 when it is reported, 2 for the second, `=`
    // when both alone give the same answer, `?` for another answer. Members
    // the endpoint accepts or already has are left out.
    Section("error order on " + std::string(endpoint.name));
    std::vector<std::pair<std::string_view, std::string>> wrong;
    for (const auto members : kWrong) {
      const auto result = server.Result(endpoint, members);
      if (!result.starts_with("200") &&
          result.find("parse_error") == std::string::npos)
        wrong.emplace_back(members, result);
    }
    for (const auto& [first, first_result] : wrong) {
      std::string line;
      for (const auto& [second, second_result] : wrong) {
        const auto name = [](std::string_view member) {
          return member.substr(0, member.find(':'));
        };
        if (name(first) == name(second)) {
          line += '.';
          continue;
        }
        const auto both = server.Result(
            endpoint, std::string(first) + "," + std::string(second));
        line += first_result == second_result ? '='
                : both == first_result        ? '1'
                : both == second_result       ? '2'
                                              : '?';
      }
      transcript << line << "  " << first << " => " << first_result << '\n';
    }
  }
}

/// Server defaults that depend on the thinking mode, and invalid ones.
void Defaults(Server& server) {
  auto& defaults = server.running.backend->defaults;
  Section("provider defaults by thinking mode");
  gufo::sampling::TextSamplingDefaults provider;
  provider.thinking_unspecified.temperature = 0.25F;
  provider.thinking_enabled.temperature = 0.5F;
  provider.thinking_enabled.top_k = 20;
  provider.thinking_disabled.temperature = 0.75F;
  provider.thinking_disabled.presence_penalty = 1.5F;
  defaults.provider = provider;
  defaults.supplied = {};
  defaults.supplied.top_p = true;
  for (const std::string_view members :
       {R"("top_k":5)", R"("temperature":null)", R"("temperature":0)",
        R"("reasoning_effort":"none")", R"("reasoning_effort":"high")",
        R"("chat_template_kwargs":{"enable_thinking":false})",
        R"("chat_template_kwargs":{"enable_thinking":true},"top_k":7)",
        R"("reasoning":{"effort":"none"})", R"("reasoning":{"effort":"low"})",
        R"("thinking":{"type":"disabled"})",
        R"("thinking":{"type":"enabled","budget_tokens":1024})"})
    server.Case(members);
  for (const auto enabled : {false, true}) {
    transcript << "server thinking " << enabled << ":\n";
    server.running.backend->reasoning.enabled = enabled;
    server.Case("");
  }
  server.running.backend->reasoning = {};
  defaults.provider.reset();
  defaults.supplied = gufo::sampling::SamplingOverrides::All();

  Section("server defaults outside the request's range");
  const auto with = [&](std::string_view name, auto field, auto value,
                        std::string_view fix) {
    defaults.sampling = Usual();
    defaults.sampling.*field = value;
    transcript << "default " << name << ":\n";
    server.Case("");
    server.Case(fix);
  };
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  with("temperature 3", &SamplingConfig::temperature, 3.0F,
       R"("temperature":1)");
  with("temperature nan", &SamplingConfig::temperature, kNan,
       R"("temperature":null)");
  with("top_k -1", &SamplingConfig::top_k, -1, R"("top_k":3)");
  with("top_p 2", &SamplingConfig::top_p, 2.0F, R"("top_p":1)");
  with("min_p -1", &SamplingConfig::min_p, -1.0F, R"("min_p":0)");
  with("seed -5", &SamplingConfig::seed, std::int64_t{-5}, R"("seed":null)");
  with("repeat_penalty 0", &SamplingConfig::repeat_penalty, 0.0F,
       R"("repeat_penalty":2)");
  with("frequency_penalty 5", &SamplingConfig::frequency_penalty, 5.0F,
       R"("frequency_penalty":-2)");
  with("frequency_penalty nan", &SamplingConfig::frequency_penalty, kNan,
       R"("frequency_penalty":0)");
  with("presence_penalty -5", &SamplingConfig::presence_penalty, -5.0F,
       R"("presence_penalty":2)");
  with("logprobs 7", &SamplingConfig::logprobs, std::optional<std::uint32_t>(7),
       R"("top_k":3)");
  with("logprobs 21", &SamplingConfig::logprobs,
       std::optional<std::uint32_t>(21), R"("logprobs":null)");
  defaults.sampling = Usual();
}

/// The C++ functions on values no request body can hold.
void Values() {
  Section("called from C++");
  const auto sampling = [](std::string_view name, const json::Value& body) {
    SamplingConfig config;
    config.logprobs = 3;
    const auto error = server::ParseSamplingConfig(body, Usual(), &config);
    transcript << name << " => ";
    if (error)
      transcript << error->code << ": " << Printable(error->message) << '\n';
    else
      transcript << "ok" << Describe(config, Usual()) << '\n';
  };
  const auto logprobs = [](std::string_view name, const json::Value& body,
                           bool chat) {
    SamplingConfig config = Usual();
    config.logprobs = 3;
    const auto error = server::ParseLogprobs(body, chat, &config);
    transcript << name << (chat ? " chat" : " raw") << " => ";
    if (error)
      transcript << error->code << ": " << error->message << '\n';
    else
      transcript << "ok" << Describe(config, Usual()) << '\n';
  };
  for (const std::string_view text :
       {"null", "[]", "[1]", "\"x\"", "1", "{}"}) {
    const auto body = json::parse(text);
    sampling(text, body);
    logprobs(text, body, true);
    logprobs(text, body, false);
  }
  for (const auto& [name, value] :
       {std::pair{"nan", std::numeric_limits<double>::quiet_NaN()},
        std::pair{"inf", std::numeric_limits<double>::infinity()},
        std::pair{"-inf", -std::numeric_limits<double>::infinity()}}) {
    for (const std::string_view field :
         {"temperature", "top_k", "seed", "mirostat", "dry_allowed_length"}) {
      auto body = json::Value::object();
      body[std::string(field)] = value;
      sampling(std::string(field) + " " + name, body);
    }
    auto body = json::Value::object();
    body["logprobs"] = value;
    logprobs(name, body, false);
  }
  const auto error =
      server::ParseSamplingConfig(json::Value::object(), Usual(), nullptr);
  transcript << "no output => " << error->code << ": " << error->message
             << '\n';
  for (const auto format : {server::StopSequenceFormat::kOpenAi,
                            server::StopSequenceFormat::kAnthropic}) {
    for (const std::string_view text :
         {"null", R"("a")", R"(["a","b"])", R"(["a",1])", R"(["a",""])"}) {
      const auto value = json::parse(text);
      std::vector<std::string> stops{"old"};
      const auto reason = server::ParseStopSequences(&value, format, &stops);
      transcript << "stop " << text << " => " << reason.value_or("ok")
                 << (reason ? "" : Describe(stops)) << '\n';
    }
    std::vector<std::string> stops{"old"};
    const auto reason = server::ParseStopSequences(nullptr, format, &stops);
    transcript << "stop absent => " << reason.value_or("ok")
               << (reason ? "" : Describe(stops)) << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  {
    Server server;
    Values(server);
    Logprobs(server);
    Stops(server);
    Order(server);
    Defaults(server);
  }
  Values();
  const std::string actual = transcript.str();
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << actual;
    return 0;
  }
  std::ifstream file(GUFO_SAMPLING_REQUESTS, std::ios::binary);
  std::stringstream want_lines;
  want_lines << file.rdbuf();
  std::istringstream got_lines(actual);
  std::string section;
  std::string members;
  int differences = 0;
  for (int number = 1;; ++number) {
    std::string want;
    std::string got;
    const bool more_want = static_cast<bool>(std::getline(want_lines, want));
    const bool more_got = static_cast<bool>(std::getline(got_lines, got));
    if (!more_want && !more_got)
      break;
    // A Windows checkout may end the golden's lines with CRLF.
    if (want.ends_with('\r'))
      want.pop_back();
    if (want.starts_with("==="))
      section = want;
    else if (!want.starts_with("  ["))
      members = want;
    if (more_want == more_got && want == got)
      continue;
    std::cerr << section << " line " << number << ", " << members
              << "\n  expected: " << (more_want ? want : "<end>")
              << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
    if (++differences == 10 || more_want != more_got)
      break;
  }
  if (differences != 0)
    return 1;
  std::cout << "sampling_request_golden_test: ok\n";
  return 0;
}

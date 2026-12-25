#pragma once

// The routes that generate text and how a client reads their replies, for the
// inference_backend_test and tp_backend_test sources.

#include <algorithm>
#include <array>
#include <cctype>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

/// A client's whole reply.
struct Reply {
  int status{0};
  std::string head;
  std::string body;

  [[nodiscard]] gufo::json::Value json() const {
    return gufo::json::parse(body);
  }
  /// The value of the response header `name`, or empty.
  [[nodiscard]] std::string header(std::string_view name) const {
    std::istringstream lines(head);
    for (std::string line; std::getline(lines, line);) {
      const auto colon = line.find(": ");
      if (colon != name.size())
        continue;
      if (std::equal(name.begin(), name.end(), line.begin(),
                     [](unsigned char a, unsigned char b) {
                       return std::tolower(a) == std::tolower(b);
                     }))
        return line.substr(colon + 2, line.size() - colon - 3);
    }
    return {};
  }
  /// The JSON events of a stream.
  [[nodiscard]] std::vector<gufo::json::Value> events() const {
    std::vector<gufo::json::Value> values;
    std::istringstream lines(body);
    for (std::string line; std::getline(lines, line);)
      if (line.starts_with("data: {"))
        values.push_back(gufo::json::parse(line.substr(6)));
    return values;
  }
};

inline Reply ParseReply(const std::string& bytes) {
  Reply reply;
  const auto end = bytes.find("\r\n\r\n");
  REQUIRE(end != std::string::npos);
  reply.head = bytes.substr(0, end + 2);
  reply.status = std::stoi(bytes.substr(bytes.find(' ') + 1, 3));
  reply.body = reply.header("transfer-encoding") == "chunked"
                   ? ChunkedBody(bytes)
                   : bytes.substr(end + 4);
  return reply;
}

/// One of the routes that generate text.
struct TextRoute {
  std::string_view path;
  std::string_view prompt_key;
  std::string_view limit_key;
  bool messages;
};

inline constexpr std::array<TextRoute, 4> kTextRoutes{{
    {"/v1/chat/completions", "messages", "max_tokens", true},
    {"/v1/completions", "prompt", "max_tokens", false},
    {"/v1/responses", "input", "max_output_tokens", false},
    {"/v1/messages", "messages", "max_tokens", true},
}};

/// A request for `prompt`; `extra` is more members, each after a comma.
inline std::string TextBody(const TextRoute& route, std::string_view prompt,
                            std::size_t max_tokens, bool stream = false,
                            std::string_view extra = {}) {
  std::string body =
      R"({"model":"scripted",")" + std::string(route.prompt_key) + "\":";
  const std::string text = "\"" + std::string(prompt) + "\"";
  body += route.messages ? R"([{"role":"user","content":)" + text + "}]" : text;
  body +=
      ",\"" + std::string(route.limit_key) + "\":" + std::to_string(max_tokens);
  if (stream)
    body += R"(,"stream":true)";
  return body + std::string(extra) + "}";
}

/// What a client reads: the text, the reasoning apart from it and why the
/// reply ended, as the route names it.
struct Answer {
  std::string text;
  std::string reasoning;
  std::string finish;

  bool operator==(const Answer&) const = default;
  friend std::ostream& operator<<(std::ostream& out, const Answer& answer) {
    return out << "text '" << answer.text << "' reasoning '" << answer.reasoning
               << "' finish '" << answer.finish << "'";
  }
};

/// Adds a member of `object`, unless it is missing or null.
inline void Append(std::string& to, const gufo::json::Value& object,
                   const std::string& name) {
  if (const auto* value = object.find(name); value && value->is_string())
    to += object.member_str(name);
}

/// A Responses or Messages reply names its parts by type.
inline void ReadParts(const gufo::json::Value& parts, Answer& answer) {
  for (const auto& part : parts.items()) {
    for (const auto* inner : {"content", "summary"})
      if (const auto* nested = part.find(inner))
        ReadParts(*nested, answer);
    Append(part.member_str("type") == "summary_text" ? answer.reasoning
                                                     : answer.text,
           part, "text");
    Append(answer.reasoning, part, "thinking");
  }
}

inline void ReadResponsesEnd(const gufo::json::Value& response,
                             Answer& answer) {
  Append(answer.finish, response, "status");
  if (const auto* details = response.find("incomplete_details");
      details && details->is_object())
    answer.finish += ":" + details->member_str("reason");
}

inline void ReadMessagesEnd(const gufo::json::Value& message, Answer& answer) {
  Append(answer.finish, message, "stop_reason");
  if (const auto* stop = message.find("stop_sequence");
      stop && stop->is_string())
    answer.finish += ":" + message.member_str("stop_sequence");
}

/// The member that asks `route` to end at `stop`; Responses has none.
inline std::string StopAt(const TextRoute& route, std::string_view stop) {
  const auto* name = route.path == "/v1/messages" ? "stop_sequences" : "stop";
  return ",\"" + std::string(name) + "\":[\"" + std::string(stop) + "\"]";
}

/// Reads a whole reply, or joins the pieces of a stream.
inline Answer ReadAnswer(const TextRoute& route, const Reply& reply,
                         bool stream) {
  Answer answer;
  const auto choice = [&](const gufo::json::Value& from, const char* message) {
    const auto* choices = from.find("choices");
    if (choices == nullptr || choices->size() == 0)
      return;
    const auto& first = choices->items().front();
    Append(answer.finish, first, "finish_reason");
    Append(answer.text, first, "text");
    if (const auto* part = first.find(message)) {
      Append(answer.text, *part, "content");
      Append(answer.reasoning, *part, "reasoning_content");
    }
  };
  if (!stream) {
    const auto body = reply.json();
    if (route.path == "/v1/responses") {
      ReadParts(*body.find("output"), answer);
      ReadResponsesEnd(body, answer);
    } else if (route.path == "/v1/messages") {
      ReadParts(*body.find("content"), answer);
      ReadMessagesEnd(body, answer);
    } else {
      choice(body, "message");
    }
    return answer;
  }
  for (const auto& event : reply.events()) {
    const auto type = event.member_str("type");
    const auto* delta = event.find("delta");
    if (type == "response.output_text.delta") {
      Append(answer.text, event, "delta");
    } else if (type == "response.reasoning_summary_text.delta") {
      Append(answer.reasoning, event, "delta");
    } else if (type == "response.completed" || type == "response.incomplete") {
      ReadResponsesEnd(*event.find("response"), answer);
    } else if (type == "content_block_delta") {
      Append(answer.text, *delta, "text");
      Append(answer.reasoning, *delta, "thinking");
    } else if (type == "message_delta") {
      ReadMessagesEnd(*delta, answer);
    } else {
      choice(event, "delta");
    }
  }
  return answer;
}

/// The members of a buffered reply, or what a stream's last events carry.
struct Report {
  gufo::json::Value usage;
  gufo::json::Value timings;
};

inline Report ReadReport(const TextRoute& route, const Reply& reply,
                         bool stream) {
  Report report;
  const auto take = [&](const gufo::json::Value& from) {
    if (const auto* usage = from.find("usage"); usage && usage->size() != 0)
      report.usage = *usage;
    if (const auto* timings = from.find("timings"))
      report.timings = *timings;
  };
  if (!stream) {
    take(reply.json());
    return report;
  }
  for (const auto& event : reply.events()) {
    if (route.path == "/v1/responses") {
      const auto type = event.member_str("type");
      if (type == "response.completed" || type == "response.incomplete")
        take(*event.find("response"));
    } else {
      take(event);
    }
  }
  return report;
}

}  // namespace

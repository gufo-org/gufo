#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "tests/support/websocket_client.hpp"

namespace {
using namespace gufo::server;
namespace json = gufo::json;
using Client = gufo::test::WebSocketClient;

// A frozen copy of the C++ TakeSpeechSegments that the Rust speech stream
// replaced. Delete it once Rust tests pin the expected segments.
std::vector<std::string> FrozenTakeSpeechSegments(std::string* pending,
                                                  std::string_view granularity,
                                                  bool flush) {
  std::vector<std::string> result;
  if (granularity != "none") {
    std::size_t start = 0;
    for (std::size_t i = 0; i < pending->size(); ++i) {
      const char c = (*pending)[i];
      const bool latin =
          c == '.' || c == '!' || c == '?' ||
          (granularity == "clause" && (c == ',' || c == ';' || c == ':'));
      std::size_t end = 0;
      if (c == '\n')
        end = i + 1;
      if (latin && i + 1 < pending->size() &&
          ((*pending)[i + 1] == ' ' || (*pending)[i + 1] == '\n' ||
           (*pending)[i + 1] == '\t'))
        end = i + 1;
      const auto tail = std::string_view(*pending).substr(i);
      for (const auto mark : {std::string_view("。"), std::string_view("！"),
                              std::string_view("？"), std::string_view("।")})
        if (tail.starts_with(mark))
          end = i + mark.size();
      if (granularity == "clause")
        for (const auto mark : {std::string_view("，"), std::string_view("；"),
                                std::string_view("："), std::string_view("،")})
          if (tail.starts_with(mark))
            end = i + mark.size();
      if (end != 0) {
        result.push_back(pending->substr(start, end - start));
        start = end;
        i = end - 1;
      }
    }
    pending->erase(0, start);
  }
  if (flush && !pending->empty()) {
    result.push_back(std::move(*pending));
    pending->clear();
  }
  return result;
}

// Streams seeded random texts through a speech socket, with a runner that
// speaks every segment, and compares each audio.start with the frozen
// segmenter. Splits fall on character boundaries, as WebSocket text frames
// must be UTF-8.
void SegmenterMatchesFrozenCopy() {
  using Starts = std::vector<std::pair<std::int64_t, std::string>>;
  const auto started = std::chrono::steady_clock::now();
  auto tts = std::make_shared<TtsService>(TtsServiceOptions{
      .validate_model = false,
      .voices = {"ryan"},
      .runner = [](const auto&, const auto&, auto* result, auto*) {
        result->sample_rate = 24000;
        result->samples = {0.25F};
        return true;
      }});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, tts, nullptr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  const std::vector<std::string> alphabet = {
      "a",  "B",  "z",  ".", "!",  "?",  ",",  ";", ":", " ", "\t", "\n",
      "。", "！", "？", "।", "，", "；", "：", "،", "3", ".", "1",  "4"};
  std::mt19937 random(1507);
  // The server refuses a client that is more than 128 messages ahead. One text
  // stays below that, with its input.done and the session.config.
  constexpr std::size_t kMostParts = 120;
  std::size_t texts = 0, segments = 0;
  for (const std::string granularity : {"none", "sentence", "clause"}) {
    Client client(server.port(), "/v1/audio/speech/stream");
    auto config = json::Value::object();
    config["type"] = "session.config";
    config["response_format"] = "pcm";
    config["voice"] = "ryan";
    config["split_granularity"] = granularity;
    client.Text(config.dump());
    for (int n = 0; n < 100; ++n) {
      std::vector<std::string> parts(1);
      std::string pending, text;
      Starts expected;
      const auto take = [&](bool flush) {
        for (auto& part :
             FrozenTakeSpeechSegments(&pending, granularity, flush))
          if (part.find_first_not_of(" \r\n\t") != std::string::npos)
            expected.emplace_back(expected.size(), std::move(part));
      };
      const bool each_character = n < 20;
      while (text.size() < 200 - 4) {
        auto unit = alphabet[random() % alphabet.size()];
        if (random() % 16 == 0)
          unit = "3.14";
        text += unit;
        if (!parts.back().empty() && parts.size() < kMostParts &&
            (each_character || random() % 24 == 0))
          parts.emplace_back();
        parts.back() += unit;
      }
      for (const auto& part : parts) {
        pending += part;
        take(false);
      }
      take(true);
      if (expected.size() > 64)
        continue;
      // In one write, so that no packet waits for an ACK.
      std::string frames;
      for (const auto& part : parts) {
        auto message = json::Value::object();
        message["type"] = "input.text";
        message["text"] = part;
        frames += Client::Frame(message.dump());
      }
      client.Send(frames + Client::Frame(R"({"type":"input.done"})"));
      Starts actual;
      for (std::string type; type != "session.done";) {
        const auto [opcode, payload] = client.Receive();
        assert(opcode != 8);
        if (opcode != 1)
          continue;
        const auto event = json::parse(payload);
        type = event.member_str("type");
        assert(type != "error");
        if (type == "audio.start")
          actual.emplace_back(
              static_cast<std::int64_t>(event.member_size("sentence_index")),
              event.member_str("sentence_text"));
      }
      if (actual != expected) {
        std::fprintf(stderr, "segments differ (%s): %s\n", granularity.c_str(),
                     json::Value(text).dump().c_str());
        std::exit(1);
      }
      ++texts;
      segments += expected.size();
    }
  }
  std::fprintf(stderr,
               "segmenter differential: %zu texts, %zu segments in %lld ms\n",
               texts, segments,
               static_cast<long long>(
                   std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - started)
                       .count()));
  server.stop();
  worker.join();
}
}  // namespace

int main() {
  SegmenterMatchesFrozenCopy();
}

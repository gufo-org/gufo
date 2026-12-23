// Sends fixed requests over sockets to an HttpServer of every kind and
// compares each reply, byte for byte apart from clocks and random IDs, with
// http_replies.golden: which path and method each kind of server answers, the
// status line, header order, bodies, event framing, refused requests, log
// lines and trace records. The golden was recorded from the C++ handlers.
// `--record` prints a new one.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/ext/image.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"

namespace {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;

std::ostringstream transcript;

void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

std::string Replace(std::string text, const char* pattern,
                    const char* replacement) {
  return std::regex_replace(text, std::regex(pattern), replacement);
}

/// Control and non-ASCII bytes as \xNN; a line feed also breaks the line.
std::string Visible(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '\n') {
      out += "\\n\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (byte < 0x20 || byte >= 0x7f) {
      out += "\\x";
      out += kHex[byte >> 4U];
      out += kHex[byte & 15U];
    } else {
      out += c;
    }
  }
  if (!out.empty() && !out.ends_with('\n'))
    out += '\n';
  return out;
}

/// Without the values that depend on the clock or a random generator.
std::string Stable(std::string text) {
  text = Replace(std::move(text), "\r\n([Dd])ate: [^\r]*", "\r\n$1ate: <date>");
  text = Replace(
      std::move(text),
      R"re((created|created_at|completed_at|expires_at)(\\?"):[0-9]{9,}(\.[0-9]+)?)re",
      "$1$2:<time>");
  text = Replace(std::move(text), ";dur=[0-9.e-]+", ";dur=<time>");
  text = Replace(std::move(text),
                 "(chatcmpl-|cmpl-|resp_|msg_|call_|rs_|fc_)[a-z0-9]{12,20}\\b",
                 "$1<id>");
  return text;
}

/// Everything the server sends until it closes; a reset is part of the reply.
std::string Exchange(int port, std::string_view request,
                     bool half_close = false) {
  const net::Socket fd = ConnectTo("127.0.0.1", port);
  (void)net::SendNoSignal(fd, request.data(), request.size());
  if (half_close)
    net::ShutdownSocket(fd, net::ShutdownHow::kWrite);
  std::string response;
  std::array<char, 4096> buffer{};
  for (;;) {
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count < 0)
      response += "<reset>";
    if (count <= 0)
      break;
    response.append(buffer.data(), static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

struct Served {
  explicit Served(std::unique_ptr<HttpServer> selected)
      : server(std::move(selected)) {
    std::string error;
    if (!server->start(&error))
      throw std::runtime_error(error);
    worker = std::jthread([this] { server->run(false); });
  }
  ~Served() {
    server->stop();
    worker.join();
  }
  Served(const Served&) = delete;
  Served& operator=(const Served&) = delete;

  std::string Raw(std::string_view request, bool half_close = false) const {
    return Exchange(server->port(), request, half_close);
  }

  void Ask(std::string_view name, std::string_view request,
           bool half_close = false) const {
    transcript << "--- " << name << '\n'
               << Visible(Stable(Raw(request, half_close)));
  }
  void Get(std::string_view target, std::string_view headers = {}) const {
    Ask("GET " + std::string(target), "GET " + std::string(target) +
                                          " HTTP/1.1\r\nHost: test\r\n" +
                                          std::string(headers) + "\r\n");
  }
  void Post(
      std::string_view name, std::string_view target, std::string_view body,
      std::string_view headers = "Content-Type: application/json\r\n") const {
    Ask(std::string(name) + ": POST " + std::string(target),
        "POST " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
            std::string(headers) + "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
  }

  std::unique_ptr<HttpServer> server;
  std::jthread worker;
};

struct Services {
  std::shared_ptr<FakeBackend> text;
  std::shared_ptr<server::VideoJobService> video;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> image;
  std::shared_ptr<server::EmbeddingService> embedding;
  std::shared_ptr<server::DecisionService> decision;
  std::shared_ptr<server::RerankService> rerank;
  std::shared_ptr<server::MediaService> media;
};

std::unique_ptr<HttpServer> Make(const Services& services,
                                 server::HttpServerOptions options = {}) {
  return std::make_unique<HttpServer>(
      "127.0.0.1", 0, services.text, services.video, services.tts, services.asr,
      std::move(options), services.image, services.embedding, services.decision,
      services.rerank, services.media);
}

// ---- One fake service of each kind ----

std::shared_ptr<server::EmbeddingService> Embedding() {
  return std::make_shared<server::EmbeddingService>(
      server::EmbeddingServiceOptions{
          .model_root = {},
          .provider_options = {},
          .validate_model = false,
          .model_id = "embedding-test-with-a-long-name",
          .model_aliases = {"embedding-alias-with-a-long-name"},
          .prompts = {},
          .default_prompt_name = {},
          .runner =
              [](const std::vector<server::EmbeddingInput>& inputs,
                 const server::EmbeddingRequestOptions&,
                 server::EmbeddingBatch* batch, std::string*) {
                for (std::size_t i = 0; i < inputs.size(); ++i) {
                  batch->embeddings.push_back({0.6F, 0.8F});
                  batch->token_counts.push_back(4);
                }
                return server::EmbeddingStatus::kOk;
              },
      });
}

std::shared_ptr<server::RerankService> Rerank() {
  return std::make_shared<server::RerankService>(server::RerankServiceOptions{
      .model_root = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "rerank-test-with-a-long-name",
      .model_aliases = {"rerank-alias-with-a-long-name"},
      .runner =
          [](const server::RerankInput&,
             std::span<const server::RerankInput> documents,
             const server::RerankRequestOptions&, const std::function<bool()>&,
             server::RerankScores* out, std::string*) {
            for (const auto& document : documents) {
              const auto size = document.content.front().value.size();
              out->scores.push_back(static_cast<float>(size));
              out->token_counts.push_back(size + 2);
            }
            return server::RerankStatus::kOk;
          },
  });
}

/// Sets `started`, and scores only once the client has gone.
std::shared_ptr<server::RerankService> PatientRerank(
    std::atomic<bool>& started) {
  return std::make_shared<server::RerankService>(server::RerankServiceOptions{
      .model_root = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "rerank-test",
      .model_aliases = {},
      .runner =
          [&started](const server::RerankInput&,
                     std::span<const server::RerankInput> documents,
                     const server::RerankRequestOptions&,
                     const std::function<bool()>& cancelled,
                     server::RerankScores* out, std::string*) {
            started = true;
            while (!cancelled())
              std::this_thread::sleep_for(std::chrono::milliseconds(2));
            out->scores.assign(documents.size(), 1.0F);
            out->token_counts.assign(documents.size(), 1);
            return server::RerankStatus::kOk;
          },
  });
}

std::shared_ptr<server::DecisionService> Decision() {
  struct Runner : ext::DecisionRunner {
    gufo::json::Value Decide(const gufo::json::Value& request) override {
      if (!request.contains("questions"))
        throw std::invalid_argument("questions required");
      if (request.contains("fail"))
        throw std::runtime_error("decision broke");
      return gufo::json::parse(
          R"({"answers":{"refund":{"type":"noul","noul":0.9}},"usage":{"input_tokens":38,"output_tokens":0}})");
    }
    bool Multimodal() const override { return true; }
  };
  return std::make_shared<server::DecisionService>(
      std::make_unique<Runner>(), "runner", "decision-test-with-a-long-name",
      std::vector<std::string>{"decision-alias-with-a-long-name"});
}

std::shared_ptr<server::ImageService> Image() {
  return std::make_shared<server::ImageService>(
      std::make_shared<server::CallbackImageRunner>(
          [](const ext::ImageRequest& request, const ext::CancellationCheck&) {
            if (request.prompt == "broken")
              throw std::runtime_error("image broke");
            if (request.prompt == "too large")
              throw ext::ImageResourceError("does not fit now");
            return ext::ImageResult{
                .image = {.width = 2,
                          .height = 1,
                          .rgba = {1, 2, 3, 255, 4, 5, 6, 255}},
                .metrics = {.steps = 4}};
          },
          ext::ImageCapabilities{true, true}),
      "image-test-with-a-long-name",
      std::vector<std::string>{"image-alias-with-a-long-name"});
}

std::shared_ptr<server::TtsService> Tts() {
  return std::make_shared<server::TtsService>(server::TtsServiceOptions{
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .validate_model = false,
      .conditioning = std::nullopt,
      .model_id = "tts-test-with-a-long-name",
      .model_aliases = {"tts-alias-with-a-long-name"},
      .voices = {"ryan"},
      .voice_presets = {},
      .runner =
          [](const ext::SynthesisRequest& request,
             const ext::CancellationCheck&, ext::SynthesisResult* result,
             std::string* error) {
            if (request.text == "broken") {
              *error = "speech broke";
              return false;
            }
            result->sample_rate = 24000;
            result->code_groups = 1;
            result->samples = {0.0F, 0.5F, -0.5F, 1.0F};
            result->codes = {1, 2};
            result->sample_count = 4;
            if (request.on_audio) {
              (void)request.on_audio(std::span(result->samples).first(2));
              (void)request.on_audio(std::span(result->samples).last(2));
            }
            return true;
          },
  });
}

std::shared_ptr<server::AsrService> Asr() {
  return std::make_shared<server::AsrService>(server::AsrServiceOptions{
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .validate_model = false,
      .model_id = "asr-test-with-a-long-name",
      .model_aliases = {"asr-alias-with-a-long-name"},
      .runner =
          [](const ext::TranscriptionRequest& request,
             const ext::CancellationCheck&, ext::TranscriptionResult* result,
             std::string* error) {
            if (request.context == "broken") {
              *error = "speech recognition broke";
              return false;
            }
            result->language = "English";
            result->text = "hello world";
            result->generated_ids = {1, 2};
            result->audio_samples = 16000;
            result->audio_tokens = 13;
            result->chunks = 1;
            if (request.on_text) {
              (void)request.on_text("hello");
              (void)request.on_text("hello world");
            }
            return true;
          },
      .live = {},
      .voice = {},
  });
}

std::shared_ptr<server::VideoJobService> Video(const fs::path& root) {
  auto next = std::make_shared<int>(0);
  return std::make_shared<server::VideoJobService>(
      server::VideoJobServiceOptions{
          .model_root = "/models/MiniMax-H3",
          .source_manifest = "/models/manifest.json",
          .storage_root = root,
          .queue_capacity = 1,
          .artifact_ttl = std::chrono::hours(1),
          .model_aliases = {"video-alias-with-a-long-name"},
          .validate_model_inventory = false,
          .id_factory =
              [next] {
                const std::string digits = std::to_string(++*next);
                return "video_" + std::string(24 - digits.size(), '0') + digits;
              },
          .now = [] { return 1000; },
          .runner =
              [](const ext::VideoRequest& request,
                 const ext::CancellationCheck&, ext::VideoProgress progress,
                 void* opaque, ext::VideoTelemetry*, std::string*) {
                progress("denoiser", 1, 2, opaque);
                std::error_code ignored;
                fs::create_directories(request.frames_directory, ignored);
                std::ofstream(request.frames_directory / "frame-0004.ppm",
                              std::ios::binary)
                    << "0123456789";
                return true;
              },
      });
}

class ObjectRunner final : public ext::experimental::ObjectGenerationRunner {
public:
  bool Generate(const ext::experimental::ObjectGenerationRequest& request,
                const ext::CancellationCheck&,
                const ext::experimental::MediaProgress&,
                ext::experimental::ObjectGenerationResult* result,
                std::string* error) override {
    if (request.prompt == "broken") {
      *error = "object broke";
      return false;
    }
    const std::string bytes = "glTF" + request.prompt;
    result->data.assign(bytes.begin(), bytes.end());
    return true;
  }
  ext::experimental::ObjectGenerationCapabilities Capabilities()
      const override {
    return {.prompt = ext::experimental::MediaSupport::kRequired,
            .image = ext::experimental::MediaSupport::kUnsupported,
            .seed = false,
            .steps = false,
            .guidance = false,
            .formats = {"glb"},
            .request_options = {}};
  }
};

std::shared_ptr<server::MediaService> Media(const fs::path& root) {
  return std::make_shared<server::MediaService>(
      std::make_unique<ObjectRunner>(),
      server::MediaServiceOptions{.storage_root = root,
                                  .model_id = "media-test-with-a-long-name"});
}

// ---- Which path and method each kind of server answers ----

constexpr std::string_view kPaths[] = {
    "/",
    "/health",
    "/v1/health",
    "/healthz",
    "/ready",
    "/v1/ready",
    "/readyz",
    "/models",
    "/v1/models",
    "/v1/models/test",
    "/metrics",
    "/v1/metrics",
    "/voice",
    "/props",
    "/slots",
    "/v1/slots",
    "/lora-adapters",
    "/cache",
    "/cache/events",
    "/tokenize",
    "/apply-template",
    "/infill",
    "/completion",
    "/completions",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/chat/completions/input_tokens",
    "/v1/responses",
    "/v1/responses/input_tokens",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/embeddings",
    "/embeddings",
    "/embedding",
    "/v1/rerank",
    "/v1/reranking",
    "/rerank",
    "/reranking",
    "/v2/rerank",
    "/v1/systemone",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/upscale",
    "/sdapi/v1/txt2img",
    "/sdapi/v1/img2img",
    "/sdapi/v1/loras",
    "/sdapi/v1/sd-models",
    "/sdapi/v1/samplers",
    "/sdapi/v1/options",
    "/sdapi/v1/unknown",
    "/v1/audio/speech",
    "/v1/audio/speech/stream",
    "/v1/audio/voices",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/realtime",
    "/v1/audio/music",
    "/v1/audio/music/x",
    "/v1/videos",
    "/v1/videos/",
    "/v1/videos/x",
    "/v1/videos/x/content",
    "/v1/videos/x/y/content",
    "/v1/videos/upscale",
    "/v1/videos/interpolate",
    "/v1/3d/generations",
    "/v1/3d/generations/x",
    "/v1/3d/generations/x/content",
    // Spellings a router may normalize; none may start to match.
    "/health/",
    "//health",
    "/HEALTH",
    "/%68ealth",
    "/v1/../health",
    "/v1/models/",
    "/v1/chat/completions/",
    "/v1/videos/%78",
    "/v1/videos/x%2Fcontent",
    "/{path}",
    "/*",
};

/// Status and error code, or the start of another body.
std::string Outcome(const std::string& reply) {
  const auto line = reply.substr(0, reply.find("\r\n"));
  const auto end = reply.find("\r\n\r\n");
  if (!line.starts_with("HTTP/1.1 ") || end == std::string::npos)
    return line;
  std::string out = line.substr(9, 3);
  if (const auto allow = HeaderField(reply, "allow"); !allow.empty())
    out += " allow=" + allow;
  const std::string body = reply.substr(end + 4);
  if (const auto code = body.find("\"code\":\""); code != std::string::npos)
    return out + " " +
           body.substr(code + 8, body.find('"', code + 8) - code - 8);
  return body.empty() ? out + " empty" : out;
}

/// One connection for the whole matrix, opened again when the server closes it.
class KeptConnection {
public:
  explicit KeptConnection(int port) : port_(port) {}
  ~KeptConnection() { Close(); }
  KeptConnection(const KeptConnection&) = delete;
  KeptConnection& operator=(const KeptConnection&) = delete;

  /// The reply to `request`; `bodiless` when it never has a body.
  std::string Ask(std::string_view request, bool bodiless) {
    if (fd_ == net::kInvalidSocket)
      fd_ = ConnectTo("127.0.0.1", port_);
    (void)net::SendNoSignal(fd_, request.data(), request.size());
    std::string reply;
    std::array<char, 4096> buffer{};
    while (!Complete(reply, bodiless)) {
      const auto count = net::Receive(fd_, buffer.data(), buffer.size());
      if (count <= 0) {
        Close();
        return reply;
      }
      reply.append(buffer.data(), static_cast<std::size_t>(count));
    }
    if (HeaderField(reply, "connection") == "close")
      Close();
    return reply;
  }

private:
  static bool Complete(const std::string& reply, bool bodiless) {
    const auto end = reply.find("\r\n\r\n");
    if (end == std::string::npos)
      return false;
    if (bodiless)
      return true;
    const std::string length = HeaderField(reply, "content-length");
    return length.empty() ? reply.ends_with("0\r\n\r\n")
                          : reply.size() >= end + 4 + std::stoul(length);
  }
  void Close() {
    if (fd_ != net::kInvalidSocket)
      net::CloseSocket(fd_);
    fd_ = net::kInvalidSocket;
  }

  int port_;
  net::Socket fd_{net::kInvalidSocket};
};

void Matrix(std::string_view kind, const Services& services) {
  Section("routes of a server with " + std::string(kind));
  server::HttpServerOptions options;
  options.keep_alive = true;
  const Served served(Make(services, options));
  KeptConnection connection(served.server->port());
  for (const auto path : kPaths) {
    std::map<std::string, std::string> outcomes;
    std::vector<std::string> order;
    for (const std::string_view method :
         {"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"}) {
      std::string request = std::string(method) + " " + std::string(path) +
                            " HTTP/1.1\r\nHost: test\r\n";
      if (method == "POST" || method == "PUT" || method == "PATCH")
        request += "Content-Type: application/json\r\nContent-Length: 2\r\n";
      request += "\r\n";
      if (method == "POST" || method == "PUT" || method == "PATCH")
        request += "{}";
      const auto outcome = Outcome(
          connection.Ask(request, method == "HEAD" || method == "OPTIONS"));
      auto& methods = outcomes[outcome];
      if (methods.empty())
        order.push_back(outcome);
      else
        methods += ',';
      methods += method;
    }
    transcript << path;
    for (const auto& outcome : order)
      transcript << " | " << outcomes[outcome] << ' ' << outcome;
    transcript << '\n';
  }
}

void Common(const Served& served) {
  served.Get("/health");
  served.Get("/ready");
  served.Get("/v1/models");
}

// ---- Whole replies ----

void TextReplies() {
  Section("text server");
  const auto backend = std::make_shared<FakeBackend>();
  backend->names = {"test", "alias-with-a-long-name"};
  backend->served_path = "/models/test.gguf";
  backend->served_build = "build";
  backend->token_ids = std::vector<std::uint32_t>{1, 2, 151645};
  backend->chat_token_count = 7;
  backend->rendered_prompt = "<user>\"hi\"\n\xc3\xa9";
  const Served served(Make({.text = backend}));
  Common(served);
  served.Get("/props?model=other%20name");
  served.Get("/slots");
  served.Get("/lora-adapters");
  served.Get("/missing?x=1");
  served.Ask("HEAD /health", "HEAD /health HTTP/1.1\r\nHost: test\r\n\r\n");
  served.Post("tokens", "/tokenize", R"({"content":"hi"})");
  served.Post("tokens", "/tokenize", R"({"content":"hi","add_special":true})");
  served.Post("no json", "/tokenize", "{");
  served.Post("template", "/apply-template",
              R"({"messages":[{"role":"user","content":"hi"}]})");
  served.Post("lora", "/lora-adapters", R"([{"id":3,"scale":1}])");
  served.Post("stub", "/infill", "{}");

  const std::string user = R"("messages":[{"role":"user","content":"hi"}])";
  struct Api {
    std::string_view path;
    std::string body;
  };
  const Api apis[] = {
      {"/v1/completions", R"("prompt":"hi")"},
      {"/v1/chat/completions", user},
      {"/v1/responses", R"("input":"hi")"},
      {"/v1/messages", R"("max_tokens":9,)" + user},
  };
  for (const auto& [path, body] : apis) {
    const std::string open = "{" + body;
    served.Post("answer", path, open + "}");
    served.Post("alias-with-a-long-name", path,
                open + R"(,"model":"alias-with-a-long-name"})");
    served.Post("other model", path, open + R"(,"model":"other"})");
    served.Post("cut body", path, open);
    served.Post("not an object", path, "[]");
    served.Post("empty body", path, "");
    served.Post("wrong type", path, open + R"(,"temperature":"hot"})");
    served.Post("wrong content type", path, open + "}",
                "Content-Type: text/plain\r\n");
    served.Post("stream", path, open + R"(,"stream":true})");
    backend->admit = true;
    served.Post("admitted stream", path, open + R"(,"stream":true})");
    backend->admit = false;
    // Bytes that are not UTF-8, and characters JSON or SSE escape.
    backend->SetOutput("a\"\\\n\r\t\x01\xff\xe2\x82\xac\xf0\x9f\x98\x80</s>");
    served.Post("special text", path, open + "}");
    served.Post("special text stream", path, open + R"(,"stream":true})");
    backend->SetOutput("ok");
    // Each failure before and after the first token.
    for (const int failure : {1, 2, 4, 5, 6, 8, 9}) {
      backend->failure = failure;
      const std::string name = "failure " + std::to_string(failure);
      served.Post(name, path, open + "}");
      served.Post(name + " stream", path, open + R"(,"stream":true})");
    }
    backend->failure = 0;
    backend->reject_memory = true;
    served.Post("no memory", path, open + "}");
    served.Post("no memory stream", path, open + R"(,"stream":true})");
    backend->reject_memory = false;
  }
  served.Post("usage", "/v1/chat/completions",
              "{" + user +
                  R"(,"stream":true,"stream_options":{"include_usage":true}})");
  served.Post(
      "logprobs", "/v1/chat/completions",
      "{" + user + R"(,"stream":true,"logprobs":true,"top_logprobs":1})");
  served.Post("progress", "/v1/completions",
              R"({"prompt":"hi","stream":true,"return_progress":true})");
  served.Post("llama completion", "/completion", R"({"prompt":"hi"})");
  served.Post("count", "/v1/messages/count_tokens", "{" + user + "}");
  served.Post("count", "/v1/chat/completions/input_tokens", "{" + user + "}");
  served.Post("count", "/v1/responses/input_tokens", R"({"input":"hi"})");
  backend->SetOutput(
      "<tool_call>\n<function=get>\n<parameter=q>\n1\n</parameter>\n"
      "</function>\n</tool_call>");
  const std::string tools =
      R"(,"tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])";
  served.Post("tool call", "/v1/chat/completions", "{" + user + tools + "}");
  served.Post("tool call stream", "/v1/chat/completions",
              "{" + user + tools + R"(,"stream":true})");

  backend->failure = 7;
  served.Post("device lost in a stream", "/v1/chat/completions",
              "{" + user + R"(,"stream":true})");
  Common(served);
  served.Post("after the loss", "/v1/chat/completions", "{" + user + "}");
  served.Post("after the loss", "/v1/embeddings", "{}");
}

void ServiceReplies(const fs::path& base) {
  {
    Section("embedding server");
    const Served served(Make({.embedding = Embedding()}));
    Common(served);
    served.Post("answer", "/v1/embeddings", R"({"input":["a","b"]})");
    served.Post("base64", "/v1/embeddings",
                R"({"input":"a","encoding_format":"base64"})");
    served.Post("native", "/embeddings", R"({"content":"a"})");
    served.Post("other model", "/v1/embeddings",
                R"({"model":"x","input":"a"})");
    served.Post("cut body", "/v1/embeddings", "{");
  }
  {
    Section("rerank server");
    const Served served(Make({.rerank = Rerank()}));
    Common(served);
    served.Post("answer", "/v1/rerank",
                R"({"query":"q","documents":["a","abc"]})");
    served.Post("tei", "/rerank", R"({"query":"q","texts":["a","abc"]})");
    served.Post("cut body", "/v1/rerank", "{");
  }
  {
    Section("servers whose model did not load");
    const Served embeddings(
        Make({.embedding = std::make_shared<server::EmbeddingService>(
                  server::EmbeddingServiceOptions{.model_root = "no-model"})}));
    embeddings.Post("embeddings", "/v1/embeddings", R"({"input":"a"})");
    embeddings.Get("/v1/embeddings");
    embeddings.Get("/v1/models");
    embeddings.Get("/ready");
    const Served rerank(
        Make({.rerank = std::make_shared<server::RerankService>(
                  server::RerankServiceOptions{.model_root = "no-model"})}));
    rerank.Post("rerank", "/v1/rerank", R"({"query":"q","documents":["a"]})");
    rerank.Get("/v1/rerank");
  }
  {
    Section("decision server");
    const Served served(Make({.decision = Decision()}));
    Common(served);
    served.Post("answer", "/v1/systemone", R"({"questions":{}})");
    served.Post("refused", "/v1/systemone", "{}");
    served.Post("broken", "/v1/systemone", R"({"questions":{},"fail":1})");
    served.Post("other model", "/v1/systemone", R"({"model":"x"})");
    served.Post("model is a number", "/v1/systemone", R"({"model":1})");
    served.Post("cut body", "/v1/systemone", "{");
  }
  {
    Section("image server");
    const Served served(Make({.image = Image()}));
    Common(served);
    for (const std::string_view prompt : {"a", "broken", "too large"})
      for (const std::string_view path :
           {"/v1/images/generations", "/sdapi/v1/txt2img"})
        served.Post(prompt, path,
                    R"({"prompt":")" + std::string(prompt) +
                        R"(","size":"512x512","seed":1})");
    served.Post("cut body", "/v1/images/generations", "{");
    served.Post("wrong content type", "/v1/images/generations", "{}",
                "Content-Type: text/plain\r\n");
    served.Post("no form", "/v1/images/edits", "{}");
    for (const std::string_view path :
         {"/sdapi/v1/loras", "/sdapi/v1/sd-models", "/sdapi/v1/samplers",
          "/sdapi/v1/options"})
      served.Get(path);
  }
  {
    Section("speech server");
    const Served served(Make({.tts = Tts()}));
    Common(served);
    served.Get("/v1/audio/voices");
    for (const std::string_view format :
         {R"("response_format":"wav")", R"("response_format":"pcm")",
          R"("response_format":"pcm","stream_format":"sse")"}) {
      served.Post(
          "answer", "/v1/audio/speech",
          R"({"model":"tts-test-with-a-long-name","input":"a","voice":"ryan",)" +
              std::string(format) + "}");
      const std::string broken =
          R"({"model":"tts-test-with-a-long-name","input":"broken","voice":"ryan",)" +
          std::string(format) + "}";
      if (format != R"("response_format":"pcm")") {
        served.Post("broken", "/v1/audio/speech", broken);
        continue;
      }
      // Raw audio has no place for an error, so the server cuts the reply.
      // Whether its header leaves before that varies from run to run.
      const std::string cut = served.Raw(
          "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
          "Content-Length: " +
          std::to_string(broken.size()) + "\r\n\r\n" + broken);
      transcript << "--- broken raw audio\n"
                 << (cut.ends_with("\r\n0\r\n\r\n") ? "complete" : "cut")
                 << '\n';
    }
    served.Post("cut body", "/v1/audio/speech", "{");
    served.Get("/v1/audio/speech/stream");
    const std::string close("\x88\x80\0\0\0\0", 6);
    served.Ask("handshake, then close",
               "GET /v1/audio/speech/stream HTTP/1.1\r\nHost: test\r\n"
               "Upgrade: websocket\r\nConnection: keep-alive, Upgrade\r\n"
               "Sec-WebSocket-Version: 13\r\n"
               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
               "Sec-WebSocket-Protocol: realtime, key\r\n\r\n" +
                   close);
    served.Get("/v1/audio/speech/stream",
               "Upgrade: websocket\r\nConnection: Upgrade\r\n"
               "Sec-WebSocket-Version: 8\r\n"
               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n");
  }
  {
    Section("transcription server");
    const Served served(Make({.asr = Asr()}));
    Common(served);
    // 0.1 s of 16 kHz silence.
    std::string wav("RIFF\xa4\x0c\0\0WAVEfmt \x10\0\0\0\1\0\1\0", 24);
    wav += std::string("\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0data\x80\x0c\0\0", 20);
    wav += std::string(3200, '\0');
    const auto form =
        [&](const std::vector<std::pair<std::string, std::string>>& fields) {
          std::string body;
          for (const auto& [name, value] : fields)
            body += "--B\r\nContent-Disposition: form-data; name=\"" + name +
                    (name == "file" ? "\"; filename=\"a.wav\"" : "\"") +
                    "\r\n\r\n" + value + "\r\n";
          return body + "--B--\r\n";
        };
    const auto post = [&](std::string_view name, const std::string& body) {
      served.Post(name, "/v1/audio/transcriptions", body,
                  "Content-Type: multipart/form-data; boundary=B\r\n");
    };
    for (const std::string format :
         {"json", "text", "verbose_json", "diarized_json", "srt"})
      post(format, form({{"file", wav}, {"response_format", format}}));
    post("stream", form({{"file", wav}, {"stream", "true"}}));
    post("diarized stream", form({{"file", wav},
                                  {"stream", "true"},
                                  {"response_format", "diarized_json"}}));
    post("broken", form({{"file", wav}, {"prompt", "broken"}}));
    post("broken stream",
         form({{"file", wav}, {"prompt", "broken"}, {"stream", "true"}}));
    post("no file", form({{"model", "asr-test-with-a-long-name"}}));
    post("not audio", form({{"file", "text"}}));
    post("a field twice", form({{"file", wav}, {"file", wav}}));
    post("cut form", "--B\r\nContent-Disposition: form-data; name=\"file\"");
    served.Post("no form", "/v1/audio/transcriptions", "{}");
    served.Get("/v1/realtime");
  }
  {
    Section("video server");
    const auto service = Video(base / "video");
    const Served served(Make({.video = service}));
    Common(served);
    const std::string id = "video_" + std::string(23, '0') + "1";
    served.Post(
        "create", "/v1/videos",
        R"({"model":"minimax-h3-dev","prompt":"x","size":"256x256","seconds":"1",)"
        R"("gufo":{"seed":7,"frames":22,"output_format":"ppm","selected_frame":4}})");
    for (int tries = 0; tries < 500; ++tries) {
      const auto found = service->Get(id);
      if (found.job && found.job->status == server::VideoJobStatus::kCompleted)
        break;
      if (tries == 499)
        throw std::runtime_error(
            "the video job did not finish:\n" +
            transcript.str().substr(transcript.str().rfind("--- ")));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    served.Get("/v1/videos/" + id);
    served.Get("/v1/videos/" + id + "/content");
    for (const std::string range :
         {"bytes=2-4", "bytes=-3", "bytes=8-99", "bytes=10-", "bytes=0-1,3-4",
          "BYTES=0-0", "items=0-1"})
      served.Get("/v1/videos/" + id + "/content", "Range: " + range + "\r\n");
    served.Post("cut body", "/v1/videos", "{");
    served.Ask("delete",
               "DELETE /v1/videos/" + id + " HTTP/1.1\r\nHost: test\r\n\r\n");
    served.Get("/v1/videos/" + id);
  }
  {
    Section("media server");
    const Served served(Make({.media = Media(base / "media")}));
    Common(served);
    const std::string headers =
        "Content-Type: application/json\r\nPrefer: wait\r\n"
        "X-Gufo-Job-ID: 0123456789abcdef01234567\r\n";
    served.Post("wait", "/v1/3d/generations", R"({"prompt":"chair"})", headers);
    served.Post("again", "/v1/3d/generations", R"({"prompt":"chair"})",
                headers);
    served.Post("broken", "/v1/3d/generations", R"({"prompt":"broken"})",
                "Content-Type: application/json\r\nPrefer: wait\r\n"
                "X-Gufo-Job-ID: 0123456789abcdef01234568\r\n");
    served.Post("bad id", "/v1/3d/generations", R"({"prompt":"chair"})",
                "Content-Type: application/json\r\nX-Gufo-Job-ID: 1\r\n");
    served.Post("cut body", "/v1/3d/generations", "{");
  }
}

// ---- Requests the transport refuses or reads in an unusual form ----

void Transport() {
  Section("transport");
  server::HttpServerOptions options;
  options.max_request_body_bytes = 64;
  RunningServer running(options);
  const auto ask = [&](std::string_view name, const std::string& request,
                       bool half_close = false) {
    transcript << "--- " << name << '\n'
               << Visible(Stable(
                      Exchange(running.server.port(), request, half_close)));
  };
  const std::string get = "GET /health HTTP/1.1\r\n";
  ask("no host", get + "\r\n");
  ask("two hosts", get + "Host: a\r\nHost: b\r\n\r\n");
  ask("bare line feeds", "GET /health HTTP/1.1\nHost: test\n\n");
  ask("an empty line first", "\r\n" + get + "\r\n");
  ask("HTTP/1.0", "GET /health HTTP/1.0\r\n\r\n");
  ask("HTTP/2.0", "GET /health HTTP/2.0\r\n\r\n");
  ask("no version", "GET /health\r\n\r\n");
  ask("absolute target", "GET http://test/health HTTP/1.1\r\n\r\n");
  ask("CONNECT", "CONNECT test:80 HTTP/1.1\r\n\r\n");
  ask("OPTIONS *", "OPTIONS * HTTP/1.1\r\n\r\n");
  ask("unknown method", "FROB /health HTTP/1.1\r\n\r\n");
  ask("lowercase method", "get /health HTTP/1.1\r\n\r\n");
  ask("a space in the target", "GET /he alth HTTP/1.1\r\n\r\n");
  ask("a fragment", "GET /health#x HTTP/1.1\r\n\r\n");
  ask("target bytes past ASCII", "GET /\xc3\xa9 HTTP/1.1\r\n\r\n");
  ask("a header without a colon", get + "nocolon\r\n\r\n");
  ask("a folded header", get + "A: b\r\n c\r\n\r\n");
  ask("a control byte in a header", get + "A: b\x01\r\n\r\n");
  ask("a header that is not UTF-8", get + "A: \xff\r\n\r\n");
  std::string many;
  for (int i = 0; i < 100; ++i)
    many += "h" + std::to_string(i) + ": v\r\n";
  ask("100 headers", get + many + "\r\n");
  ask("101 headers", get + many + "h: v\r\n\r\n");
  ask("102 headers", get + many + "h: v\r\ni: v\r\n\r\n");

  const std::string echo = "POST /echo HTTP/1.1\r\n";
  const std::string chunked = echo + "Transfer-Encoding: chunked\r\n";
  ask("a body", echo + "Content-Length: 5\r\n\r\nhello");
  ask("no length", echo + "\r\n");
  ask("a body at the limit",
      echo + "Content-Length: 64\r\n\r\n" + std::string(64, 'x'));
  ask("a length past the limit", echo + "Content-Length: 65\r\n\r\n");
  ask("a length past the limit on a missing route",
      "POST /missing HTTP/1.1\r\nContent-Length: 65\r\n\r\n");
  ask("a length that is no number", echo + "Content-Length: x\r\n\r\n");
  ask("two lengths", echo + "Content-Length: 1\r\nContent-Length: 2\r\n\r\nab");
  // Only a client that stops sending ends this request.
  ask("a cut body", echo + "Content-Length: 5\r\n\r\nhe", true);
  ask("chunks", chunked + "\r\n2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\n\r\n");
  ask("chunks past the limit",
      chunked + "\r\n41\r\n" + std::string(65, 'x') + "\r\n0\r\n\r\n");
  ask("a malformed chunk", chunked + "\r\nzz\r\n");
  ask("chunks beside a length", chunked + "Content-Length: 2\r\n\r\n0\r\n\r\n");
  ask("another coding", echo + "Transfer-Encoding: gzip, chunked\r\n\r\n");
  ask("a compressed body",
      echo + "Content-Encoding: gzip\r\nContent-Length: 2\r\n\r\nxy");
  ask("GET with a body", get + "Content-Length: 2\r\n\r\nxy");
  ask("preflight",
      "OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://a\r\n"
      "Access-Control-Request-Method: POST\r\n"
      "Access-Control-Request-Headers: x-a, ,Authorization\r\n\r\n");
  ask("preflight with a bad header name",
      "OPTIONS /missing HTTP/1.1\r\n"
      "Access-Control-Request-Headers: x a\r\n\r\n");
  ask("a stream", "POST /stream HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
  ask("a stream to HTTP/1.0",
      "POST /stream HTTP/1.0\r\nContent-Length: 0\r\n\r\n");
  ask("a stream that fails",
      "POST /stream HTTP/1.1\r\nContent-Length: 1\r\n\r\nx");
  ask("a stream that throws",
      "POST /stream-error HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
  ask("an event stream that throws",
      "POST /sse-finish HTTP/1.1\r\nContent-Length: 1\r\n\r\nx");
}

void Connections() {
  Section("connections");
  {
    server::HttpServerOptions options;
    options.keep_alive = true;
    options.max_requests_per_connection = 3;
    RunningServer running(options);
    const std::string health = "GET /health HTTP/1.1\r\n\r\n";
    transcript << "--- three pipelined requests\n"
               << Visible(Stable(Exchange(running.server.port(),
                                          health + health + health)));
    transcript << "--- HTTP/1.0 keep-alive, then close\n"
               << Visible(Stable(Exchange(running.server.port(),
                                          "GET /health HTTP/1.0\r\n"
                                          "Connection: keep-alive\r\n\r\n"
                                          "GET /health HTTP/1.1\r\n"
                                          "Connection: close\r\n\r\n")));
  }
  {
    server::HttpServerOptions options;
    options.max_connections = 1;
    RunningServer running(options);
    const net::Socket held = running.Connect();
    SendAll(held, "POST /sse-held HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    std::string head;
    std::array<char, 4096> buffer{};
    while (head.find("data: first") == std::string::npos) {
      const auto count = net::Receive(held, buffer.data(), buffer.size());
      if (count <= 0)
        throw std::runtime_error("the held stream did not start");
      head.append(buffer.data(), static_cast<std::size_t>(count));
    }
    for (const std::string path : {"/health", "/ready", "/v1/models"})
      transcript << "--- no connection free: GET " << path << '\n'
                 << Visible(
                        Stable(Exchange(running.server.port(),
                                        "GET " + path + " HTTP/1.1\r\n\r\n")));
    running.held_stream.release();
    while (net::Receive(held, buffer.data(), buffer.size()) > 0) {
    }
    net::CloseSocket(held);
  }
}

// ---- Log lines and trace records ----

/// The lines grouped by request. A client may have its reply, and send the
/// next request, before the server logs that the first one completed.
std::string ByRequest(const std::string& text) {
  static const std::regex id(R"re(request"?[=:]"?r([0-9]+))re");
  std::vector<std::pair<int, std::string>> lines;
  std::istringstream input(text);
  for (std::string line; std::getline(input, line);) {
    std::smatch match;
    const bool found = std::regex_search(line, match, id);
    lines.emplace_back(found ? std::stoi(match[1]) : 0, line + '\n');
  }
  std::ranges::stable_sort(lines, {}, &std::pair<int, std::string>::first);
  std::string out;
  for (const auto& [unused, line] : lines)
    out += line;
  return out;
}

void LogsAndTrace(const fs::path& base) {
  Section("logs");
  const auto stable = [](std::string text) {
    text = Replace(std::move(text),
                   "(^|\n)[^\n]*?(TRACE|DEBUG|INFO|WARN|ERROR)", "$1$2");
    text =
        Replace(std::move(text),
                "(duration_ms|synthesis_ms|monotonic_us)=[0-9.]+", "$1=<time>");
    text =
        Replace(std::move(text), "127\\.0\\.0\\.1:[0-9]+", "127.0.0.1:<port>");
    text =
        Replace(std::move(text), "\"(ts|time|timestamp)\":(\"[^\"]*\"|[0-9.]+)",
                "\"$1\":<time>");
    // The memory figures end a line of a completed request.
    text = Replace(std::move(text),
                   " (rss|mem|memory|ram|vram|gtt|host|gpu)[a-z_]*=[^\n]*",
                   " <memory>");
    return Stable(std::move(text));
  };
  const auto requests = [](const Served& served) {
    const std::string body = R"({"messages":[{"role":"user","content":"hi"}])";
    const auto post = [&](std::string_view path, std::string_view text) {
      (void)served.Raw(
          "POST " + std::string(path) + " HTTP/1.1\r\nContent-Length: " +
          std::to_string(text.size()) + "\r\n\r\n" + std::string(text));
    };
    (void)served.Raw("GET /health HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /v1/models?secret HTTP/1.1\r\n\r\n");
    (void)served.Raw("OPTIONS /v1/models HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /missing HTTP/1.1\r\n\r\n");
    (void)served.Raw("DELETE /missing HTTP/1.1\r\n\r\n");
    (void)served.Raw("POST /echo HTTP/1.1\r\nContent-Length: 99999\r\n\r\n");
    post("/tokenize", R"({"content":"hi"})");
    post("/v1/chat/completions", body + "}");
    post("/v1/chat/completions", body + R"(,"stream":true})");
    post("/v1/chat/completions", "{");
    post("/v1/messages", body + R"(,"max_tokens":4,"stream":true})");
    post("/v1/responses", R"({"input":"hi"})");
  };
  const auto capture = [&](LogLevel level, const std::function<void()>& run) {
    const LogLevel previous = Logger::Level();
    Logger::SetLevel(level);
    std::ostringstream output;
    auto* sink = std::clog.rdbuf(output.rdbuf());
    run();
    std::clog.rdbuf(sink);
    Logger::SetLevel(previous);
    return output.str();
  };
  server::HttpServerOptions options;
  options.max_request_body_bytes = 4096;
  const fs::path trace = base / "trace.jsonl";
  for (const auto level : {LogLevel::kDebug, LogLevel::kInfo}) {
    transcript << "--- level " << LogLevelName(level) << '\n';
    transcript << Visible(ByRequest(stable(capture(level, [&] {
      const auto backend = std::make_shared<FakeBackend>();
      const Served served(Make({.text = backend}, options));
      requests(served);
      for (const int failure : {4, 6, 1}) {
        backend->failure = failure;
        requests(served);
      }
    }))));
  }
  transcript << "--- rerank: wrong methods, then a client that leaves\n";
  transcript << Visible(ByRequest(stable(capture(LogLevel::kInfo, [&] {
    std::atomic<bool> started{false};
    const Served served(Make({.rerank = PatientRerank(started)}));
    (void)served.Raw("DELETE /v1/rerank HTTP/1.1\r\n\r\n");
    (void)served.Raw("GET /v1/rerank HTTP/1.1\r\n\r\n");
    const std::string body = R"({"query":"q","documents":["a"]})";
    const std::string request = "POST /v1/rerank HTTP/1.1\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
    const net::Socket fd = ConnectTo("127.0.0.1", served.server->port());
    (void)net::SendNoSignal(fd, request.data(), request.size());
    while (!started)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    net::CloseSocket(fd);
  }))));
  transcript << "--- trace\n";
  if (const auto error = server::Trace::Open(trace.string()))
    throw std::runtime_error(*error);
  (void)capture(LogLevel::kInfo, [&] {
    const auto backend = std::make_shared<FakeBackend>();
    const Served served(Make({.text = backend}, options));
    requests(served);
    for (const int failure : {4, 6}) {
      backend->failure = failure;
      requests(served);
    }
  });
  server::Trace::Close();
  std::ifstream recorded(trace, std::ios::binary);
  std::ostringstream content;
  content << recorded.rdbuf();
  transcript << Visible(ByRequest(stable(content.str())));
}

/// Members of a Chat Completions body that come from Responses: the reply, and
/// the thinking and effort the model gets.
void ChatReasoningObject() {
  Section("reasoning object and include of chat completions");
  const auto backend = std::make_shared<FakeBackend>();
  const Served served(Make({.text = backend}));
  const auto ask = [&](std::string_view name, std::string_view members) {
    const int calls = backend->calls;
    served.Post(name, "/v1/chat/completions",
                R"({"messages":[{"role":"user","content":"hi"}],)" +
                    std::string(members) + "}");
    if (backend->calls == calls)
      return;
    const auto reasoning = backend->LastCall().chat.reasoning;
    transcript << "thinking "
               << (reasoning.enabled ? *reasoning.enabled ? "on" : "off"
                                     : "unset")
               << ", effort "
               << (reasoning.effort
                       ? std::to_string(static_cast<int>(*reasoning.effort))
                       : "unset")
               << '\n';
  };
  ask("effort in the object", R"("reasoning":{"effort":"low"})");
  ask("no thinking in the object", R"("reasoning":{"effort":"none"})");
  ask("both forms, equal",
      R"("reasoning_effort":"low","reasoning":{"effort":"low"})");
  ask("both forms, different",
      R"("reasoning_effort":"high","reasoning":{"effort":"low"})");
  ask("unknown effort", R"("reasoning":{"effort":"extreme"})");
  ask("summary", R"("reasoning":{"effort":"low","summary":"auto"})");
  ask("unknown member", R"("reasoning":{"effort":"low","max_tokens":9})");
  ask("include", R"("include":["reasoning.encrypted_content"])");
}

std::map<std::string, std::string> Sections(std::istream& golden) {
  std::map<std::string, std::string> sections;
  std::string* current = nullptr;
  for (std::string line; std::getline(golden, line);) {
    if (line.ends_with('\r'))
      line.pop_back();
    if (line.starts_with("=== "))
      current = &sections[line];
    else if (current != nullptr)
      *current += line + '\n';
  }
  return sections;
}

int Compare(std::istream& golden) {
  auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  int failures = 0;
  for (const auto& [name, actual] : Sections(recorded)) {
    std::istringstream want_lines(expected[name]);
    std::istringstream got_lines(actual);
    expected.erase(name);
    std::string request;
    for (int number = 1;; ++number) {
      std::string want;
      std::string got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got)
        break;
      if (want.starts_with("--- "))
        request = want;
      if (more_want != more_got || want != got) {
        std::cerr << name << ' ' << request << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  for (const auto& [name, unused] : expected) {
    std::cerr << name << " was not recorded\n";
    ++failures;
  }
  return failures;
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main(int argc, char** argv) {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-http-replies-" + std::to_string(gufo::platform::ProcessId()));
  fs::create_directories(base);
  std::ostringstream logs;
  auto* sink = std::clog.rdbuf(logs.rdbuf());
  Matrix("no service", {});
  Matrix("text", {.text = std::make_shared<FakeBackend>()});
  Matrix("embeddings", {.embedding = Embedding()});
  Matrix("rerank", {.rerank = Rerank()});
  Matrix("decisions", {.decision = Decision()});
  Matrix("images", {.image = Image()});
  Matrix("speech", {.tts = Tts()});
  Matrix("transcription", {.asr = Asr()});
  Matrix("video", {.video = Video(base / "matrix-video")});
  Matrix("media", {.media = Media(base / "matrix-media")});
  Matrix("text, embeddings, rerank, images, video and media",
         {.text = std::make_shared<FakeBackend>(),
          .video = Video(base / "all-video"),
          .image = Image(),
          .embedding = Embedding(),
          .rerank = Rerank(),
          .media = Media(base / "all-media")});
  TextReplies();
  ServiceReplies(base);
  Transport();
  Connections();
  LogsAndTrace(base);
  ChatReasoningObject();
  std::clog.rdbuf(sink);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_HTTP_REPLIES, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "http_replies_test: " << failures << " section(s) differ\n";
    return 1;
  }
  std::cout << "http_replies_test: ok\n";
  return 0;
}

// Runs fixed scenarios through the image service, its HTTP routes, and the
// image and video launches of `gufo serve`, with injected runners and
// providers, and compares the transcript with vision_scenarios.golden. The
// golden was recorded from the C++ service and launches that the
// gufo-image-service and gufo-video-jobs crates replaced. `--record` prints a
// new one.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/launch/model_serve_launch.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/serving/vision/video_routes.hpp"
#include "tests/support/image_service.hpp"
#include "tests/support/serve_scenario.hpp"
#include "tests/support/video_jobs.hpp"

namespace {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;
using gufo::test::Write;
using Cancel = ext::CancellationCheck;

#if defined(ENGINE_ENABLE_HIP)
constexpr bool kHip = true;
#else
constexpr bool kHip = false;
#endif

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

/// Takes stderr and the log while it lives.
class Capture {
public:
  Capture()
      : cerr_(std::cerr.rdbuf(text_.rdbuf())),
        clog_(std::clog.rdbuf(text_.rdbuf())) {}
  ~Capture() {
    std::cerr.rdbuf(cerr_);
    std::clog.rdbuf(clog_);
  }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  std::string str() const { return text_.str(); }

private:
  std::ostringstream text_;
  std::streambuf* cerr_;
  std::streambuf* clog_;
};

/// What `call` returned or threw, with the exception's kind.
std::string Outcome(const std::function<std::string()>& call) {
  try {
    return call();
  } catch (const std::invalid_argument& error) {
    return std::string("invalid_argument: ") + error.what();
  } catch (const ext::ImageResourceError& error) {
    return std::string("ImageResourceError: ") + error.what();
  } catch (const std::runtime_error& error) {
    return std::string("runtime_error: ") + error.what();
  } catch (const std::exception& error) {
    return std::string("exception: ") + error.what();
  } catch (...) {
    return "something else";
  }
}

void Record(std::string_view name, const std::function<std::string()>& call) {
  transcript << name << ": " << Outcome(call) << '\n';
}

std::string Hash(std::span<const std::uint8_t> bytes) {
  return gufo::crypto::Sha256Hex(bytes).substr(0, 16);
}

ext::ImageBuffer Picture(int width, int height, int seed = 0) {
  ext::ImageBuffer image{width, height, {}};
  for (int i = 0; i < width * height * 4; ++i)
    image.rgba.push_back(static_cast<std::uint8_t>((i * 37 + seed) % 256));
  return image;
}

std::string Show(const ext::ImageRequest& request) {
  std::ostringstream out;
  out << "prompt='" << request.prompt << "' negative='"
      << request.negative_prompt << "' size=" << request.width << 'x'
      << request.height << " steps=" << request.steps
      << " seed=" << request.seed
      << " background=" << static_cast<int>(request.background)
      << " strength=" << request.strength << " guidance=";
  if (request.guidance_scale)
    out << *request.guidance_scale;
  else
    out << "none";
  for (const auto& image : request.images)
    out << " image=" << image.width << 'x' << image.height << ':'
        << Hash(image.rgba);
  if (request.init_image)
    out << " init=" << request.init_image->width << 'x'
        << request.init_image->height << ':' << Hash(request.init_image->rgba);
  if (request.mask)
    out << " mask=" << request.mask->width << 'x' << request.mask->height << ':'
        << Hash(request.mask->values);
  for (const auto& lora : request.loras)
    out << " lora=" << lora.name << ':' << lora.scale;
  return out.str();
}

// ---- Runner ----

constexpr ext::ImageCapabilities kAll{.edits = true,
                                      .transparent_background = true,
                                      .guidance = true,
                                      .image_to_image = true,
                                      .inpainting = true};

struct FakeRunner : ext::ImageRunner {
  using Answer =
      std::function<ext::ImageResult(const ext::ImageRequest&, const Cancel&)>;

  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const Cancel& cancelled) override {
    seen.push_back(Show(request));
    last_steps = request.steps;
    if (answer)
      return answer(request, cancelled);
    return {.image = Picture(5, 3, static_cast<int>(request.seed % 251)),
            .metrics = metrics};
  }
  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return capabilities;
  }
  void ValidateRequest(const ext::ImageRequest& request) const override {
    if (request.prompt == "refused")
      throw std::invalid_argument("the runner refuses this");
    if (request.prompt == "broken")
      throw std::runtime_error("the runner cannot tell");
  }
  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    if (name == "bad")
      throw std::invalid_argument("cannot read " +
                                  fs::path(path).filename().string());
    return {.format = "peft", .targets = 12, .min_rank = 4, .max_rank = 16};
  }
  std::vector<ext::ImageLora> ActiveLoras() const override { return active; }
  bool DeviceLost() const override { return lost; }

  std::optional<ext::ImageCapabilities> capabilities{kAll};
  Answer answer;
  ext::ImageMetrics metrics{.prompt_ms = 1.5,
                            .denoise_ms = 1234567.891,
                            .vae_ms = 0.000012345,
                            .total_ms = 100000,
                            .resident_weight_bytes = 3U << 20U,
                            .steps = 8,
                            .lora_ms = 0.1};
  std::vector<ext::ImageLora> active;
  std::vector<std::string> seen;
  std::atomic<bool> lost{false};
  /// Of the last image that any runner made.
  static inline std::atomic<int> last_steps{0};
};

server::ImageLoraOptions Adapters() {
  return {.files = {{"style", fs::path("a") / "x.safetensors"},
                    {"other", fs::path("b") / "x.safetensors"},
                    {"solo", fs::path("c") / "y z.safetensors"}},
          .defaults = {{"style", 0.8F}, {"solo", 0}}};
}

/// Runs `call` and records what it returned, what the runner saw and the log.
void Traced(std::string_view name, FakeRunner& runner,
            const std::function<std::string()>& call) {
  std::string log;
  std::string outcome;
  {
    const Capture capture;
    outcome = Outcome(call);
    log = capture.str();
  }
  transcript << name << ": " << outcome << '\n';
  for (const auto& request : std::exchange(runner.seen, {}))
    transcript << "  runner " << request << '\n';
  // The metrics are fixed, so only the clock goes.
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);)
    transcript << "  | " << line.substr(std::min<std::size_t>(20, line.size()))
               << '\n';
}

// ---- Service ----

/// Asks the routes of `service`, and keeps what that logs out of the record.
server::HttpResponse Ask(const GufoImageService* service, std::string method,
                         std::string path, std::string body = {},
                         const std::string& type = "application/json") {
  const Capture quiet;
  server::HttpRequest request;
  request.method = std::move(method);
  request.path = std::move(path);
  request.body = std::move(body);
  request.headers = {{"Content-Type", type}};
  return gufo::test::HandleImageRoute(request, service);
}

bool Accepts(const GufoImageService* service, const std::string& path,
             std::string body) {
  return Ask(service, "POST", path, std::move(body),
             path.ends_with("edits") ? "multipart/form-data; boundary=B"
                                     : "application/json")
             .status == 200;
}

/// The names in the list of models.
std::string Names(const GufoImageService* service) {
  const auto models = gufo::json::parse(Ask(service, "GET", "/v1/models").body);
  std::string out;
  for (const auto& entry : models.find("data")->items()) {
    const std::string id(entry.member_str("id"));
    out += out.empty() ? "id='" + id + "' aliases=" : '[' + id + ']';
  }
  return out;
}

/// The names, and which of some models a request may ask for.
std::string Facts(const GufoImageService* service) {
  std::string out = Names(service) + " serves=";
  for (const std::string asked :
       {"", "Qwen-Image-2.1", "one", "two", "One", "qwen-image-21"})
    out +=
        std::to_string(Accepts(service, "/v1/images/generations",
                               R"({"prompt":"a","model":")" + asked + "\"}"));
  return out;
}

/// The steps of a request that names none.
std::string Steps(const GufoImageService* service) {
  FakeRunner::last_steps = -1;
  (void)Accepts(service, "/v1/images/generations", R"({"prompt":"a"})");
  return std::to_string(FakeRunner::last_steps);
}

/// Whether requests are refused for a lost device.
bool Lost(const GufoImageService* service) {
  return Ask(service, "POST", "/v1/images/generations", R"({"prompt":"a"})")
             .status == 503;
}

std::string Encoded(const ext::ImageBuffer& image);

void Construction() {
  Section("image service");
  const auto open = [&](std::string_view name, bool with_runner, std::string id,
                        std::vector<std::string> aliases,
                        server::ImageLoraOptions loras, int steps = 0) {
    auto runner = std::make_shared<FakeRunner>();
    Traced(name, *runner, [&] {
      const server::ImageService service(with_runner ? runner : nullptr, id,
                                         aliases, loras, steps);
      auto facts = Facts(service.get()) + " steps=" + Steps(service.get()) +
                   " lost=" + std::to_string(Lost(service.get()));
      runner->seen.clear();
      return facts;
    });
  };
  open("plain", true, "one", {}, {});
  open("aliases", true, "one", {"two", ""}, {}, 20);
  open("adapters", true, "one", {}, Adapters());
  open("no id", true, "", {}, {});
  open("no runner", false, "one", {}, {});
  open("no id and no runner", false, "", {}, {});
  auto loras = Adapters();
  loras.files.insert(loras.files.begin() + 1, {"bad", "dir/bad.bin"});
  open("an adapter the runner refuses", true, "one", {}, loras);
  loras.files.push_back({"style", "again"});
  open("a repeated adapter", true, "one", {}, loras);
  for (const auto& declared :
       {std::optional<ext::ImageCapabilities>(), std::optional(kAll),
        std::optional(ext::ImageCapabilities{})}) {
    auto runner = std::make_shared<FakeRunner>();
    runner->capabilities = declared;
    const Capture quiet;
    const server::ImageService service(runner);
    const std::string encoded = Encoded(Picture(64, 32));
    const auto form = [&](const std::string& more) {
      const auto png = gufo::test::EncodePng(Picture(64, 32));
      const std::string head = "--B\r\nContent-Disposition: form-data; name=";
      return head + "\"prompt\"\r\n\r\na\r\n" + head +
             "\"image\"; filename=\"a.png\"\r\n\r\n" +
             std::string(png.begin(), png.end()) + "\r\n" +
             (more.empty() ? ""
                           : head + "\"mask\"; filename=\"m.png\"\r\n\r\n" +
                                 std::string(png.begin(), png.end()) + "\r\n") +
             "--B--\r\n";
    };
    const std::string made = "/v1/images/generations";
    const std::string edits = "/v1/images/edits";
    transcript << "capabilities: " << Accepts(service.get(), edits, form(""))
               << Accepts(service.get(), made,
                          R"({"prompt":"a","background":"transparent"})")
               << Accepts(service.get(), made,
                          R"({"prompt":"a","guidance_scale":2})")
               << Accepts(service.get(), made,
                          R"({"prompt":"a","strength":0.5,"image":")" +
                              encoded + "\"}")
               << Accepts(service.get(), edits, form("mask")) << '\n';
  }

  const auto check = [](std::string_view name,
                        const server::ImageLoraOptions& options) {
    Record(name, [&] {
      const Capture quiet;
      const server::ImageService service(std::make_shared<FakeRunner>(), "one",
                                         {}, options);
      return std::string("ok");
    });
  };
  check("adapter options", Adapters());
  check("no adapters", {});
  check("empty name", {.files = {{"", "f"}}, .defaults = {}});
  check("64 bytes", {.files = {{std::string(64, 'a'), "f"}}, .defaults = {}});
  check("65 bytes", {.files = {{std::string(65, 'a'), "f"}}, .defaults = {}});
  check("allowed characters", {.files = {{"Az09._-", "f"}}, .defaults = {}});
  check("a space", {.files = {{"a b", "f"}}, .defaults = {}});
  check("a non-ASCII name", {.files = {{"\xc3\xa9", "f"}}, .defaults = {}});
  check("a NUL", {.files = {{std::string("a\0b", 3), "f"}}, .defaults = {}});
  check("a duplicate", {.files = {{"a", "f"}, {"a", "g"}}, .defaults = {}});
  check("unknown default",
        {.files = {{"a", "f"}}, .defaults = {{"a", 1}, {"b", 1}}});
  check("a duplicate default",
        {.files = {{"a", "f"}}, .defaults = {{"a", 1}, {"a", 1}}});
  for (const float scale : {10.0F, -10.0F, 10.001F, kNan, kInf})
    check("a default scale",
          {.files = {{"a", "f"}}, .defaults = {{"a", scale}}});
  server::ImageLoraOptions many;
  for (int i = 0; i < 17; ++i) {
    many.files.emplace_back("l" + std::to_string(i), "f");
    many.defaults.push_back({"l" + std::to_string(i), 1});
  }
  check("17 defaults", many);
  many.defaults.pop_back();
  check("16 defaults", many);
}

// ---- Images ----

void Files() {
  Section("image files");
  const auto png = gufo::test::EncodePng(Picture(6, 5));
  const auto decode = [](std::string_view name,
                         std::vector<std::uint8_t> bytes) {
    Record(name, [&] {
      const auto image = server::DecodeImage(bytes);
      return std::to_string(image.width) + 'x' + std::to_string(image.height) +
             ' ' + Hash(image.rgba);
    });
  };
  decode("png", png);
  decode("empty", {});
  decode("7 bytes", std::vector<std::uint8_t>(7, 1));
  decode("8 bytes", std::vector<std::uint8_t>(8, 1));
  decode("truncated", {png.begin(), png.begin() + 40});
  decode("past the limit",
         std::vector<std::uint8_t>(std::size_t{20} * 1024 * 1024 + 1, 1));
}

// ---- Routes ----

std::string Encoded(const ext::ImageBuffer& image) {
  return gufo::core::EncodeBase64(gufo::test::EncodePng(image));
}

void Routes() {
  Section("image routes");
  auto runner = std::make_shared<FakeRunner>();
  runner->active = {{"style", 0.8F}};
  std::unique_ptr<server::ImageService> service;
  {
    const Capture quiet;
    service = std::make_unique<server::ImageService>(
        runner, "one", std::vector<std::string>{"two"}, Adapters(), 12);
  }
  const auto send = [&](std::string_view name, const std::string& method,
                        const std::string& path, std::string body,
                        const Cancel& cancelled = {},
                        const std::string& type = "application/json") {
    Traced(name, *runner, [&] {
      server::HttpRequest request;
      request.method = method;
      request.path = path;
      request.body = std::move(body);
      request.headers = {{"Content-Type", type}};
      request.request_id = "r1";
      request.is_cancelled = cancelled;
      const auto response = gufo::test::HandleImageRoute(request, *service);
      std::ostringstream out;
      out << response.status << ' ' << response.reason;
      for (const auto& [key, value] : response.headers)
        out << " {" << key << ": " << value << '}';
      auto text = response.body;
      if (const auto at = text.find("\"created\":"); at != std::string::npos)
        text.erase(at + 10, text.find_first_of(",}", at) - at - 10);
      out << ' ' << text;
      return out.str();
    });
  };
  const std::string openai = "/v1/images/generations";
  send("generation", "POST", openai,
       R"({"prompt":"a cat","seed":5,"size":"64x64"})");
  send("two", "POST", openai,
       R"({"model":"two","prompt":"a cat","seed":5,"n":2,)"
       R"("background":"opaque"})");
  send("unknown model", "POST", openai, R"({"model":"x","prompt":"a"})");
  send("refused", "POST", openai, R"({"prompt":"refused"})");
  send("too large", "POST", openai, R"({"prompt":"a","size":"4096x4096"})");
  send("not JSON", "POST", openai, "{");
  send("GET", "GET", openai, "");
  send("text", "POST", openai, "{}", {}, "text/plain");
  send("cancelled", "POST", openai, R"({"prompt":"a","seed":5})",
       [] { return true; });

  const std::string boundary = "XyZ";
  const auto form =
      [&](const std::vector<std::pair<std::string, std::string>>& parts) {
        std::string body;
        for (const auto& [head, value] : parts)
          body += "--" + boundary + "\r\nContent-Disposition: form-data; " +
                  head + "\r\n\r\n" + value + "\r\n";
        return body + "--" + boundary + "--\r\n";
      };
  const auto file = [](const ext::ImageBuffer& image) {
    const auto png = gufo::test::EncodePng(image);
    return std::string(png.begin(), png.end());
  };
  const std::string type = "multipart/form-data; boundary=" + boundary;
  const auto prompt =
      std::pair<std::string, std::string>("name=\"prompt\"", "a dog");
  const auto seed = std::pair<std::string, std::string>("name=\"seed\"", "3");
  const auto image = std::pair<std::string, std::string>(
      "name=\"image\"; filename=\"a.png\"", file(Picture(64, 32)));
  const auto mask = std::pair<std::string, std::string>(
      "name=\"mask\"; filename=\"m.png\"", file(Picture(64, 32, 9)));
  const std::string edits = "/v1/images/edits";
  send("edit", "POST", edits, form({prompt, seed, image}), {}, type);
  send("edit two images", "POST", edits, form({prompt, seed, image, image}), {},
       type);
  send("edit with a mask", "POST", edits, form({prompt, seed, image, mask}), {},
       type);
  // The mask fits only the first image, which is the one to start from.
  const auto tall = std::pair<std::string, std::string>(
      "name=\"image\"; filename=\"b.png\"", file(Picture(32, 64)));
  send("edit two images with a mask", "POST", edits,
       form({prompt, seed, image, tall, mask}), {}, type);
  send("edit without an image", "POST", edits, form({prompt, seed}), {}, type);
  send("edit with a broken image", "POST", edits,
       form({prompt, {"name=\"image\"; filename=\"a.png\"", "not an image"}}),
       {}, type);

  const std::string api = "/sdapi/v1/";
  send("txt2img", "POST", api + "txt2img",
       R"({"prompt":"a cat","seed":5,"width":64,"height":64})");
  send("txt2img with everything", "POST", api + "txt2img",
       R"({"prompt":"a cat","negative_prompt":"dog","seed":5,"width":64,)"
       R"("height":64,"batch_size":2,"steps":4,"cfg_scale":4.5,)"
       R"("lora":[{"path":"style/x.safetensors","multiplier":0.5}]})");
  const std::string start = Encoded(Picture(64, 32));
  const std::string white = Encoded(Picture(64, 32, 9));
  const std::string img2img =
      R"({"prompt":"a cat","seed":5,"width":64,"height":32,)"
      R"("denoising_strength":0.6,"init_images":[")" +
      start + "\"]";
  send("img2img", "POST", api + "img2img", img2img + "}");
  for (const std::string_view invert : {"0", "1"})
    send("img2img with a mask", "POST", api + "img2img",
         img2img + R"(,"mask":")" + white + R"(","inpainting_mask_invert":)" +
             std::string(invert) + "}");
  send("img2img with a data URL", "POST", api + "img2img",
       R"({"prompt":"a cat","seed":5,"init_images":["data:image/png;base64,)" +
           start + "\"]}");
  send("img2img with text", "POST", api + "img2img",
       R"({"prompt":"a cat","init_images":["%%%"]})");
  for (const std::string_view route :
       {"loras", "options", "progress", "sd-models", "nope"})
    send(route, "GET", api + std::string(route), "");
  send("options", "POST", api + "options", R"({"sd_model_checkpoint":"two"})");
  send("other options", "POST", api + "options",
       R"({"sd_model_checkpoint":"x"})");

  const auto fails = [&](std::string_view name, const auto& error) {
    runner->answer = [error](const auto&, const auto&) -> ext::ImageResult {
      throw error;
    };
    send(name, "POST", openai, R"({"prompt":"a","seed":5})");
    send(name, "POST", api + "txt2img", R"({"prompt":"a","seed":5})");
  };
  fails("does not fit", ext::ImageResourceError("does not fit now"));
  fails("a failure", std::runtime_error("runner threw"));
  fails("a late refusal", std::invalid_argument("runner refused"));
}

/// Sends a request and records the status line and the body of its reply.
void Send(int port, std::string_view name, const std::string& path,
          const std::string& body) {
  namespace net = gufo::net;
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<std::uint16_t>(port));
  (void)::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
  const net::Socket fd = net::CreateStreamSocket(AF_INET);
  (void)net::SetSocketTimeouts(fd, 5'000);
  std::string response;
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address),
                sizeof(address)) == 0) {
    const std::string request =
        (body.empty() ? "GET " : "POST ") + path +
        " HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    (void)net::SendNoSignal(fd, request.data(), request.size());
    char buffer[4096];
    for (;;) {
      const auto count = net::Receive(fd, buffer, sizeof(buffer));
      if (count <= 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
  }
  net::CloseSocket(fd);
  const auto end = response.find("\r\n\r\n");
  auto text = end == std::string::npos ? response : response.substr(end + 4);
  if (const auto at = text.find("\"created\":"); at != std::string::npos)
    text.erase(at + 10, text.find_first_of(",}", at) - at - 10);
  transcript << name << ": " << response.substr(0, response.find("\r\n")) << ' '
             << text << '\n';
}

/// A device lost while images are made, and the errors that a loss replaces.
void LostDevice() {
  Section("a device lost while images are made");
  auto runner = std::make_shared<FakeRunner>();
  auto service = std::make_shared<server::ImageService>(runner, "one");
  std::string log;
  {
    const Capture captured;
    server::HttpServer http("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                            {}, service);
    std::string error;
    if (!http.start(&error))
      throw std::runtime_error(error);
    std::jthread worker([&] { http.run(false); });
    const auto ask = [&](std::string_view name, const std::string& count,
                         const std::function<void(std::uint64_t)>& make) {
      runner->answer = [&](const auto& asked, const auto&) {
        make(asked.seed);
        return ext::ImageResult{.image = Picture(1, 1), .metrics = {}};
      };
      for (const std::string path :
           {"/v1/images/generations", "/sdapi/v1/txt2img"}) {
        const auto before = runner->seen.size();
        runner->lost = false;
        Send(http.port(), name, path,
             R"({"prompt":"a","seed":5,)" +
                 std::string(path.starts_with("/v1") ? "\"n\":"
                                                     : "\"batch_size\":") +
                 count + "}");
        transcript << "  runs=" << runner->seen.size() - before << '\n';
        Send(http.port(), "  after it", path, R"({"prompt":"a","seed":5})");
        transcript << "  runs=" << runner->seen.size() - before << '\n';
      }
      runner->lost = false;
    };
    for (const bool lost : {false, true}) {
      const std::string state = lost ? " and the device is lost" : "";
      ask("invalid_argument" + state, "1", [&](std::uint64_t) {
        runner->lost = lost;
        throw std::invalid_argument("the driver failed: argument");
      });
      ask("ImageResourceError" + state, "1", [&](std::uint64_t) {
        runner->lost = lost;
        throw ext::ImageResourceError("the driver failed: resource");
      });
      ask("runtime_error" + state, "1", [&](std::uint64_t) {
        runner->lost = lost;
        throw std::runtime_error("the driver failed: runtime");
      });
      ask("no exception type" + state, "1", [&](std::uint64_t) {
        runner->lost = lost;
        throw 5;
      });
    }
    ask("the second of three loses the device", "3", [&](std::uint64_t seed) {
      runner->lost = seed == 6;
      if (seed == 6)
        throw std::runtime_error("the driver failed: second");
    });
    ask("lost between two images", "3",
        [&](std::uint64_t seed) { runner->lost = seed == 6; });
    ask("the last of two finishes as the device is lost", "2",
        [&](std::uint64_t seed) { runner->lost = seed == 6; });
    http.stop();
    worker.join();
    log = captured.str();
  }
  std::istringstream lines(log);
  static const std::regex request("request=r[0-9]+");
  for (std::string line; std::getline(lines, line);)
    if (const auto at = line.find("] [image] "); at != std::string::npos)
      transcript << "  | "
                 << std::regex_replace(line.substr(line.rfind('[', at)),
                                       request, "request=<id>")
                 << '\n';
}

/// A real server around the service: the lost device and the readiness.
void Server() {
  Section("image server");
  auto runner = std::make_shared<FakeRunner>();
  auto service = std::make_shared<server::ImageService>(runner, "one");
  std::atomic<int> lost{0};
  const Capture quiet;
  server::HttpServer http("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                          {.on_device_lost = [&] { ++lost; }}, service);
  std::string error;
  if (!http.start(&error))
    throw std::runtime_error(error);
  std::jthread worker([&] { http.run(false); });
  const auto send = [&](std::string_view name, const std::string& path,
                        const std::string& body) {
    Send(http.port(), name, path, body);
  };
  const std::string body = R"({"prompt":"a","seed":5})";
  send("health", "/health", "");
  send("models", "/v1/models", "");
  send("generation", "/v1/images/generations", body);
  // Requests that fail for the loss say so, and the server calls its hook
  // once. The runner sees none after it.
  runner->answer = [&](const auto&, const auto&) -> ext::ImageResult {
    runner->lost = true;
    throw std::runtime_error("device lost while generating");
  };
  send("the loss", "/v1/images/generations", body);
  transcript << "hook calls=" << lost << " runs=" << runner->seen.size()
             << '\n';
  send("after the loss", "/v1/images/generations", body);
  send("sdapi after the loss", "/sdapi/v1/txt2img", body);
  send("a bad request after the loss", "/v1/images/generations", "{}");
  send("a bad sdapi request after the loss", "/sdapi/v1/txt2img", "{}");
  send("health after the loss", "/health", "");
  transcript << "hook calls=" << lost << " runs=" << runner->seen.size()
             << '\n';
  http.stop();
}

// ---- `gufo serve` ----

/// What the fake providers answer.
struct Provider {
  bool claims{true};
  bool create{true};
  bool factory_throws{false};
  std::string resolve;
  std::string capabilities_throw;
} provider;

struct LaunchedRunner : FakeRunner {
  // In the log, so that a failed launch shows what it unloads and when.
  ~LaunchedRunner() override { std::clog << "runner unloaded\n"; }
  std::optional<ext::ImageCapabilities> Capabilities() const override {
    if (!provider.capabilities_throw.empty())
      throw std::runtime_error(provider.capabilities_throw);
    return kAll;
  }
};

std::string ShowOptions(const ext::ParsedOptions& options, const fs::path&) {
  std::string out;
  for (const auto& [name, value] : options) {
    out += ' ' + name + '=';
    if (const auto* number = std::get_if<std::int64_t>(&value))
      out += std::to_string(*number);
    else if (const auto* flag = std::get_if<bool>(&value))
      out += *flag ? "true" : "false";
    else if (const auto* text = std::get_if<std::string>(&value))
      out += fs::path(*text).filename().string();
  }
  return out;
}

std::unique_ptr<ext::ImageRunner> CreateImage(
    const ext::ImageRunnerOptions& options, std::string* error) {
  std::clog << "create " << fs::path(options.model_root).filename().string()
            << ShowOptions(options.options, {}) << '\n';
  if (provider.factory_throws)
    throw std::runtime_error("provider threw");
  if (!provider.create) {
    *error = "weights are missing";
    return nullptr;
  }
  return std::make_unique<LaunchedRunner>();
}

void RegisterProviders(ext::Registry& registry, bool builtin) {
  registry.BeginExtension({.name = "fake-extension"});
  const auto add = [&](std::string id, std::vector<ext::OptionSpec> options) {
    registry.AddProvider({.id = std::move(id),
                          .capability = ext::Capability::kImageGeneration,
                          .options = std::move(options),
                          .available = true});
  };
  add("fake-image",
      {{"--text-encoder", ext::OptionType::kPath, {"serve image"}, ""},
       {"--threads", ext::OptionType::kInteger, {"serve image"}, ""}});
  add("other-image", {{"--other", ext::OptionType::kBoolean, {"serve"}, ""}});
  add("qwen-image-21", {});
  ext::RegisterImageProvider({.id = "fake-image",
                              .probe =
                                  [](std::string_view root) {
                                    return provider.claims &&
                                           root.ends_with("fake");
                                  },
                              .create_with_options = CreateImage});
  // A factory without options, and none at all.
  ext::RegisterImageProvider(
      {.id = "other-image",
       .probe = [](std::string_view root) { return root.ends_with("other"); },
       .create =
           [](const std::string& root, std::string* error) {
             return CreateImage({.model_root = root, .options = {}}, error);
           }});
  ext::RegisterImageProvider(
      {.id = "probe-only-image",
       .probe = [](std::string_view root) { return root.ends_with("probe"); }});
  if (builtin)
    ext::RegisterImageProvider(
        {.id = "qwen-image-21", .create_with_options = CreateImage});
}

/// Runs `launch` and records its result and what it logged, in order.
struct ImageConfig {
  fs::path model;
  std::vector<std::string> served_model_names;
  server::ImageLoraOptions loras;
  int steps_default{0};
};

/// The launch of the serve command, which owns the service it starts.
struct ImageLauncher {
  const ImageConfig& config;
  GufoImageService* service{nullptr};

  static int Run(void* context, const GufoServeHost* host,
                 const void** service) noexcept {
    auto& self = *static_cast<ImageLauncher*>(context);
    const auto& config = self.config;
    std::vector<GufoServeBytes> names;
    for (const auto& name : config.served_model_names)
      names.push_back(server::ServeBytes(name));
    const std::string model = server::ServePathBytes(config.model);
    const server::ImageOptionBytes bytes(std::move(names), config.loras,
                                         config.steps_default);
    const auto options = bytes.get();
    const int exit = gufo_image_service_launch(host, server::ServeBytes(model),
                                               &options, &self.service);
    *service = self.service;
    return exit;
  }
  static void Release(void* context) noexcept {
    gufo_image_service_free(static_cast<ImageLauncher*>(context)->service);
  }
};

struct VideoConfig {
  fs::path model;
  fs::path root = "video-jobs";
  fs::path manifest;
  std::uint64_t ttl_seconds{3600};
  std::vector<std::string> served_model_names;
};

struct VideoLauncher {
  const VideoConfig& config;
  GufoVideoJobs* service{nullptr};

  static int Run(void* context, const GufoServeHost* host,
                 const void** service) noexcept {
    auto& self = *static_cast<VideoLauncher*>(context);
    const auto& config = self.config;
    std::vector<GufoServeBytes> aliases;
    for (const auto& name : config.served_model_names)
      aliases.push_back(server::ServeBytes(name));
    const std::string model = server::ServePathBytes(config.model);
    const std::string root = server::ServePathBytes(config.root);
    const int exit = gufo_video_jobs_launch(
        host, server::ServeBytes(model), server::ServeBytes(root),
        config.ttl_seconds, aliases.data(), aliases.size(), &self.service);
    *service = self.service;
    return exit;
  }
  static void Release(void* context) noexcept {
    gufo_video_jobs_free(static_cast<VideoLauncher*>(context)->service);
  }
};

template<typename Config, typename Launch, typename Started>
void Serve(std::string_view name, Config config, Launch launch, Started started,
           const fs::path& base, server::ServeServerConfig shared = {},
           bool check_only = false, std::vector<std::string> tokens = {},
           bool builtin = false) {
  transcript << name << ":\n";
  std::string result;
  std::string log;
  {
    const Capture capture;
    ext::Registry registry;
    RegisterProviders(registry, builtin);
    {
      server::ServeLaunchContext context(
          registry, std::move(shared),
          {.command = std::is_same_v<Config, VideoConfig> ? "serve video"
                                                          : "serve image",
           .tokens = std::move(tokens)},
          check_only);
      result = Outcome([&] {
        const auto returned = launch(context, config);
        return returned ? "exit=" + std::to_string(returned->exit_code) +
                              " usage=" + std::to_string(returned->print_usage)
                        : "serves " + started(context.services());
      });
      std::clog << "launch returned\n";
    }
    log = capture.str();
  }
  // Job IDs are random.
  log = std::regex_replace(log, std::regex("video_[0-9a-f]{24}"), "video_ID");
  // Nor are the lines of the requests that make and read the job.
  log = std::regex_replace(
      log, std::regex("[^\n]*\\] \\[(server|http)\\] [^\n]*\n"), "");
  RecordLog(std::move(log), base);
  transcript << "  " << result << '\n';
}

void ImageLaunches(const fs::path& base) {
  Section("image launch");
  const auto started = [](server::ServeServices& services) {
    const auto* images = services.model.images;
    const auto adapters =
        gufo::json::parse(Ask(images, "GET", "/sdapi/v1/loras").body);
    return Names(images) + " steps=" + Steps(images) +
           " adapters=" + std::to_string(adapters.size());
  };
  const auto run = [&](std::string_view name, const ImageConfig& config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false, bool builtin = false) {
    ImageLauncher launcher{config};
    const GufoServeLaunch owner{.context = &launcher,
                                .launch = ImageLauncher::Run,
                                .release = ImageLauncher::Release};
    const auto launch = [&](server::ServeLaunchContext& context,
                            const ImageConfig&) {
      server::ModelServeConfig model{
          .capability = ext::Capability::kImageGeneration,
          .model = config.model,
          .launch = &owner,
          .served_model_name = {},
          .projector = {}};
      return server::LaunchModelServer(context, model);
    };
    Serve(name, config, launch, started, base, std::move(shared), check_only,
          std::move(tokens), builtin);
  };
  const auto model = [&](const char* directory) {
    ImageConfig config;
    config.model = base / directory;
    return config;
  };
  // Before the built-in provider is registered.
  run("no provider", model("unknown"));
  run("no model", {});
  run("check without a model", {}, {}, {}, true);
  run("check", model("fake"), {}, {}, true);
  auto adapters = model("fake");
  adapters.loras = Adapters();
  adapters.served_model_names = {"first", "second", "third"};
  adapters.steps_default = 9;
  auto invalid = adapters;
  invalid.loras.defaults.push_back({"nope", 1});
  run("a bad adapter default", invalid);
  run("check a bad adapter default", invalid, {}, {}, true);
  invalid.model.clear();
  run("a bad adapter default without a model", invalid);
  run("an unknown option", model("fake"), {"--nope"});
  run("an unknown option without a model", {}, {"--nope"});
  server::ServeServerConfig shared;
  shared.port = 70000;
  run("a bad port", {}, {}, shared);
  shared = {};
  shared.log_level = server::LogLevel::kError;
  run("quiet", adapters, {}, shared);
  run("quiet and no model", {}, {}, shared);
  server::Logger::SetLevel(server::LogLevel::kInfo);
  run("plain", model("fake"));
  run("adapters and names", adapters);
  const std::string encoder = (base / "encoder.gguf").string();
  run("options", model("fake"),
      {"--text-encoder=" + encoder, "--threads", "4"});
  run("the provider option", model("fake"), {"--provider", "fake-image"});
  run("another provider's option", model("fake"), {"--other"});
  run("check another provider's option", model("fake"), {"--other"}, {}, true);
  run("a missing path", model("fake"),
      {"--text-encoder=" + (base / "missing.gguf").string()});
  run("an empty path", model("fake"), {"--text-encoder="});
  run("an option without an options factory", model("other"), {"--other"});
  run("a plain factory", model("other"));
  run("no factory", model("probe"));
  auto refused = adapters;
  refused.loras.files.push_back({"bad", base / "bad.safetensors"});
  run("an adapter the runner refuses", refused);
  provider.create = false;
  run("a failed load", model("fake"));
  provider = {};
  provider.factory_throws = true;
  run("a load that throws", model("fake"));
  provider = {};
  provider.capabilities_throw = "no capabilities";
  run("capabilities that throw", model("fake"));
  provider = {};
  provider.claims = false;
  run("the built-in provider", model("fake"), {}, {}, false, true);
  provider = {};
}

void VideoLaunches(const fs::path& base) {
  Section(kHip ? "video launch (HIP)" : "video launch (CPU)");
  const auto started = [](server::ServeServices& services) {
    const server::testing::VideoRoutes routes(
        std::make_shared<server::VideoJobService>(services.model.video));
    // The names of the model itself come first, the root one without a root.
    std::vector<std::string> ids;
    for (const auto& model : routes.Models())
      ids.push_back(model.member_str("id"));
    std::string out = "ready=1 aliases=";
    for (std::size_t alias = 6; alias < ids.size(); ++alias)
      out += '[' + ids[alias] + ']';
    out += " serves=";
    for (const char* asked : {"minimax-h3", "first", "second", "third"})
      out += std::to_string(std::ranges::find(ids, asked) != ids.end());
    // The TTL and the root: a job finishes and its times are read back.
    auto job = routes.Create({.prompt = "a cat", .preset = "exact-512"});
    if (!job.ok())
      return out + " create: " + job.Error("message");
    const auto id = job.Text("id");
    while (job.Text("status") == "queued" ||
           job.Text("status") == "in_progress") {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      job = routes.Get(id);
    }
    return out + " job=" + job.Text("status") + ' ' + job.Error("message") +
           " ttl=" +
           std::to_string(job.Number("expires_at") -
                          job.Number("completed_at"));
  };
  const auto run = [&](std::string_view name, const VideoConfig& config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false) {
    VideoLauncher launcher{config};
    const GufoServeLaunch owner{.context = &launcher,
                                .launch = VideoLauncher::Run,
                                .release = VideoLauncher::Release};
    const auto launch = [&](server::ServeLaunchContext& context,
                            const VideoConfig&) {
      server::ModelServeConfig model{
          .capability = ext::Capability::kVideoGeneration,
          .model = config.model,
          .launch = &owner,
          .served_model_name = {},
          .projector = {},
          .manifest = config.manifest};
      return server::LaunchModelServer(context, model);
    };
    Serve(name, config, launch, started, base, std::move(shared), check_only,
          std::move(tokens));
  };
  VideoConfig model;
  model.model = base / "h3";
  model.root = base / "jobs";
  model.manifest = base / "manifest.json";
  model.ttl_seconds = 60;
  run("no model", {});
  run("check without a model", {}, {}, {}, true);
  run("check", model, {}, {}, true);
  for (const std::uint64_t ttl : {std::uint64_t{0}, std::uint64_t{1} << 63U,
                                  std::numeric_limits<std::uint64_t>::max(),
                                  (std::uint64_t{1} << 63U) - 1}) {
    auto config = model;
    config.ttl_seconds = ttl;
    run("ttl " + std::to_string(ttl), config, {}, {}, true);
    config.model.clear();
    run("ttl and no model " + std::to_string(ttl), config);
  }
  server::ServeServerConfig shared;
  shared.port = 70000;
  run("a bad port", {}, {}, shared);
  // Video reads no provider options.
  run("an unknown option", model, {"--nope"}, {}, true);
  shared = {};
  shared.log_level = server::LogLevel::kError;
  run("quiet", {}, {}, shared);
  server::Logger::SetLevel(server::LogLevel::kInfo);
  run("no provider", model);

  ext::RegisterVideoProvider(
      {.id = "minimax-h3",
       .resolve =
           [](std::string_view root, std::string_view manifest,
              std::string* error) {
             std::clog << "resolve " << fs::path(root).filename().string()
                       << ' ' << fs::path(manifest).filename().string() << '\n';
             if (provider.resolve == "throw")
               throw std::runtime_error("provider threw");
             *error = provider.resolve;
             return provider.create;
           },
       .create = [](const std::string&,
                    std::string*) -> std::unique_ptr<ext::VideoRunner> {
         struct Runner : ext::VideoRunner {
           ~Runner() override { std::clog << "runner unloaded\n"; }
           bool Generate(const ext::VideoRequest&, const Cancel&,
                         ext::VideoProgress, void*, ext::VideoTelemetry*,
                         std::string* error) override {
             *error = "not today";
             return false;
           }
         };
         return std::make_unique<Runner>();
       },
       .resolve_preset =
           [](std::string_view name, std::string*) {
             return std::optional<ext::VideoParameters>(
                 {.preset = std::string(name),
                  .internal_width = 512,
                  .internal_height = 512,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 1});
           },
       .resolve_duration_frames = [](std::string_view, std::string*)
           -> std::optional<int> { return 1; },
       .validate_parameters = [](const ext::VideoParameters&,
                                 std::string*) { return true; },
       .parameters_json = [](const ext::VideoParameters&, std::uint64_t,
                             std::string_view) { return std::string("{}"); }});
  run("plain", model);
  model.served_model_names = {"first", "second"};
  run("names", model);
  provider.create = false;
  run("an unresolved model", model);
  provider.resolve = "shard 3 is missing";
  run("a missing shard", model);
  provider.resolve = "throw";
  run("a provider that throws", model);
  provider = {};
  auto config = model;
  config.manifest.clear();
  run("no manifest", config);
  config = model;
  config.root.clear();
  run("no root", config);
  Write(base / "a-file", "x");
  config.root = base / "a-file";
  run("a root that is a file", config);
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-vision-scenario-" + std::to_string(gufo::platform::ProcessId()));
  Write(base / "encoder.gguf", "x");
  Construction();
  Files();
  Routes();
  LostDevice();
  Server();
  ImageLaunches(base);
  VideoLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  return Finish(argc, argv, "vision_scenario_test", GUFO_VISION_SCENARIOS);
}

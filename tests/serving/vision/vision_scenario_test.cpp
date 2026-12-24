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
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/api/image_api.hpp"
#include "src/serving/api/sdapi.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/support/serve_scenario.hpp"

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

void Construction() {
  Section("image service");
  const auto open = [&](std::string_view name, bool with_runner, std::string id,
                        std::vector<std::string> aliases,
                        server::ImageLoraOptions loras, int steps = 0) {
    auto runner = std::make_shared<FakeRunner>();
    Traced(name, *runner, [&] {
      const server::ImageService service(with_runner ? runner : nullptr, id,
                                         aliases, loras, steps);
      std::ostringstream out;
      out << "id='" << service.model_id() << "' aliases=";
      for (const auto& alias : service.model_aliases())
        out << '[' << alias << ']';
      out << " serves=";
      for (const std::string_view asked :
           {"", "Qwen-Image-2.1", "one", "two", "One", "qwen-image-21"})
        out << service.serves_model(asked);
      out << " steps=" << service.steps_default()
          << " pending=" << service.pending()
          << " lost=" << service.device_lost();
      for (const auto& listing : service.LoraListings())
        out << " listing=" << listing.path << '|' << listing.display_path;
      for (const std::string_view asked : {"style", "Style", ""})
        out << ' ' << service.HasLora(asked);
      if (service.HasLora("style")) {
        const auto& info = service.lora_info("style");
        out << " info=" << info.format << ',' << info.targets << ','
            << info.min_rank << ',' << info.max_rank;
      }
      return out.str();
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
    const auto got = server::ImageService(runner).capabilities();
    transcript << "capabilities: " << got.edits << got.transparent_background
               << got.guidance << got.image_to_image << got.inpainting << '\n';
  }

  const auto check = [](std::string_view name,
                        const server::ImageLoraOptions& options) {
    Record(name, [&] {
      server::ValidateLoraOptions(options);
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

void Bounds() {
  Section("image request bounds");
  auto runner = std::make_shared<FakeRunner>();
  const server::ImageService full(runner, "full");
  auto none = std::make_shared<FakeRunner>();
  none->capabilities = ext::ImageCapabilities{};
  const server::ImageService bare(none, "bare");
  auto old = std::make_shared<FakeRunner>();
  old->capabilities.reset();
  const server::ImageService legacy(old, "legacy");
  using Edit = std::function<void(ext::ImageRequest&)>;
  const auto check = [&](std::string_view name, const Edit& edit) {
    ext::ImageRequest request;
    request.prompt = "p";
    edit(request);
    Record(name, [&] {
      server::ValidateImageRequest(request);
      return std::string("ok");
    });
    for (const auto* service : {&full, &bare, &legacy})
      transcript << "  " << service->model_id() << ": " << Outcome([&] {
        service->Validate(request);
        return std::string("ok");
      }) << '\n';
  };
  check("defaults", [](auto&) {});
  for (const std::size_t size : {65536U, 65537U}) {
    check("prompt bytes", [&](auto& r) { r.prompt.assign(size, 'a'); });
    check("negative bytes",
          [&](auto& r) { r.negative_prompt.assign(size, 'a'); });
  }
  for (const auto& [width, height] : {std::pair{32, 32},
                                      {31, 32},
                                      {0, 32},
                                      {-32, 32},
                                      {32, 48},
                                      {4096, 1152},
                                      {4096, 1184},
                                      {4128, 32},
                                      {32, 4128},
                                      {2400, 1792},
                                      {std::numeric_limits<int>::min(), 32}})
    check("size " + std::to_string(width) + 'x' + std::to_string(height),
          [&](auto& r) {
            r.width = width;
            r.height = height;
          });
  for (const int steps : {-1, 0, 1, 2, 100, 101})
    check("steps " + std::to_string(steps), [&](auto& r) { r.steps = steps; });
  for (const std::size_t count : {1U, 10U, 11U})
    check("references",
          [&](auto& r) { r.images.assign(count, Picture(2, 2)); });
  check("reference without pixels", [](auto& r) { r.images.push_back({}); });
  check("reference with missing bytes", [](auto& r) {
    r.images.push_back(Picture(2, 2));
    r.images.back().rgba.pop_back();
  });
  check("reference with a negative size", [](auto& r) {
    r.images.push_back(Picture(2, 2));
    r.images.back().width = r.images.back().height = -2;
  });
  check("reference past the limit", [](auto& r) {
    r.images.push_back({.width = 65536, .height = 65536, .rgba = {}});
  });
  check("references past the limit together", [](auto& r) {
    ext::ImageBuffer half{4096, 4097, {}};
    half.rgba.resize(std::size_t{4096} * 4097 * 4);
    r.images.assign(2, half);
  });
  for (const float scale : {0.0F, 1.0F, 1.5F, 100.0F, 100.1F, -0.5F, kNan})
    check("guidance", [&](auto& r) { r.guidance_scale = scale; });
  for (const double strength :
       {0.01, 0.009, 0.5, 1.0, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    check("strength alone", [&](auto& r) { r.strength = strength; });
    check("strength", [&](auto& r) {
      r.strength = strength;
      r.init_image = Picture(4, 4);
    });
  }
  check("a bad start image", [](auto& r) {
    r.init_image = Picture(4, 4);
    r.init_image->rgba.clear();
  });
  const ext::ImageMask mask{4, 3, std::vector<std::uint8_t>(12, 1)};
  check("mask alone", [&](auto& r) { r.mask = mask; });
  const auto masked = [&](std::string_view name, const Edit& edit) {
    check(name, [&](auto& r) {
      r.init_image = Picture(4, 3);
      r.mask = mask;
      edit(r);
    });
  };
  masked("mask", [](auto&) {});
  masked("mask of another width", [](auto& r) { r.mask->width = 3; });
  masked("mask of another height", [](auto& r) { r.mask->height = 4; });
  masked("mask with missing bytes", [](auto& r) { r.mask->values.pop_back(); });
  masked("empty mask", [](auto& r) { r.mask->values.assign(12, 0); });
  masked("one pixel", [](auto& r) {
    r.mask->values.assign(12, 0);
    r.mask->values.back() = 1;
  });
  check("transparent",
        [](auto& r) { r.background = ext::ImageBackground::kTransparent; });
  check("opaque",
        [](auto& r) { r.background = ext::ImageBackground::kOpaque; });
  check("refused by the runner", [](auto& r) { r.prompt = "refused"; });
  check("a runner that fails", [](auto& r) { r.prompt = "broken"; });
  check("adapter without a name", [](auto& r) { r.loras = {{"", 1}}; });
  check("adapter twice", [](auto& r) { r.loras = {{"a", 1}, {"a", 2}}; });
  check("adapter scale", [](auto& r) { r.loras = {{"a", 11}}; });
  check("adapter scale order",
        [](auto& r) { r.loras = {{"a", kNan}, {"a", 1}}; });
  for (const int count : {16, 17})
    check("adapters", [&](auto& r) {
      for (int i = 0; i < count; ++i)
        r.loras.push_back({"l" + std::to_string(i), 1});
    });
  check("several problems", [](auto& r) {
    r.width = 1;
    r.steps = 1;
    r.strength = 7;
    r.background = ext::ImageBackground::kTransparent;
    r.images.assign(1, Picture(2, 2));
  });
}

std::string Images(const std::vector<server::GeneratedImage>& images) {
  std::ostringstream out;
  out << images.size() << " images";
  for (const auto& image : images)
    out << " [seed=" << image.seed << " png=" << image.png.size() << ':'
        << Hash(image.png)
        << " pixels=" << Hash(server::DecodeImage(image.png).rgba)
        << " steps=" << image.metrics.steps
        << " total=" << image.metrics.total_ms << ']';
  return out.str();
}

void Generation() {
  Section("image generation");
  auto runner = std::make_shared<FakeRunner>();
  server::ImageService service(runner, "one");
  server::ImageService adapted(runner, "one", {}, [] {
    const Capture quiet;
    return Adapters();
  }());
  const auto run = [&](std::string_view name, server::ImageService& on,
                       ext::ImageRequest request, std::size_t count = 1,
                       const Cancel& cancelled = {}) {
    Traced(name, *runner, [&] {
      return Images(server::GenerateImages(on, request, count, "r9", "generate",
                                           cancelled));
    });
  };
  ext::ImageRequest request;
  request.prompt = "a cat";
  request.width = 64;
  request.height = 96;
  request.seed = 7;
  run("one", service, request);
  run("three", service, request, 3);
  run("none", service, request, 0);
  request.seed = server::kMaxImageSeed;
  run("the last seed", service, request, 2);
  request.seed = 7;

  auto opaque = request;
  opaque.background = ext::ImageBackground::kOpaque;
  run("opaque", service, opaque, 2);
  // Every color and alpha.
  runner->answer = [&](const auto&, const auto&) {
    ext::ImageBuffer image{256, 256, {}};
    for (int alpha = 0; alpha < 256; ++alpha)
      for (int color = 0; color < 256; ++color)
        for (const int value : {color, 255 - color, color / 2, alpha})
          image.rgba.push_back(static_cast<std::uint8_t>(value));
    return ext::ImageResult{.image = std::move(image),
                            .metrics = runner->metrics};
  };
  run("every alpha, opaque", service, opaque);
  run("every alpha", service, request);
  runner->answer = {};

  auto full = request;
  full.background = ext::ImageBackground::kTransparent;
  full.images = {Picture(2, 2), Picture(3, 1)};
  full.init_image = Picture(4, 3);
  full.mask = ext::ImageMask{4, 3, std::vector<std::uint8_t>(12, 255)};
  for (const double strength : {0.6, 1.0, 1.0 / 3, 0.01}) {
    full.strength = strength;
    run("everything", service, full);
  }
  full.loras = {{"style", 0.8F}, {"solo", 0}, {"other", -1.0F / 3}};
  run("adapters", adapted, full);
  full.loras = {{"solo", 0}};
  run("adapters off", adapted, full);
  full.loras.clear();
  run("no adapters", adapted, full);
  for (const float scale : {0.0F, 1.0F, 4.5F, 0.1F, 1.0F / 3, 100.0F, 0.001F,
                            0.0001F, 0.00012F, 1e-10F}) {
    auto guided = request;
    guided.guidance_scale = scale;
    run("guidance", service, guided);
  }
  const auto kept = runner->metrics;
  runner->metrics.guidance_scale = 2.5F;
  run("the runner's guidance", service, request);
  for (const double value :
       {0.0, -0.0, 1e-5, 0.0001, 0.00012345678, 123456.0, 1234567.0, 999999.5,
        999999.4, 1e21, 1e100, 12.5, 0.1 + 0.2, 100.0, -3.25,
        std::numeric_limits<double>::infinity()}) {
    runner->metrics = kept;
    runner->metrics.prompt_ms = value;
    runner->metrics.lora_ms = value;
    run("a metric", adapted, request);
  }
  runner->metrics = kept;
  {
    const auto level = server::Logger::Level();
    server::Logger::SetLevel(server::LogLevel::kWarn);
    run("quiet", service, request);
    server::Logger::SetLevel(level);
  }

  const std::pair<std::string_view, ext::ImageBuffer> images[] = {
      {"an empty image", {}},
      {"missing bytes", {.width = 2, .height = 2, .rgba = {1, 2, 3, 4}}},
      {"a negative size", {.width = -1, .height = -1, .rgba = {1, 2, 3, 4}}},
  };
  for (const auto& [name, image] : images) {
    runner->answer = [&](const auto&, const auto&) {
      return ext::ImageResult{.image = image, .metrics = {}};
    };
    run(name, service, request, 2);
  }
  runner->answer = [](const auto& asked, const auto&) -> ext::ImageResult {
    if (asked.seed == 8)
      throw ext::ImageResourceError("too big now");
    return {.image = Picture(1, 1), .metrics = {}};
  };
  run("the second one does not fit", service, request, 3);
  runner->answer = [](const auto&, const auto&) -> ext::ImageResult {
    throw std::runtime_error("runner threw");
  };
  run("a runner that throws", service, request);
  runner->answer = [](const auto&, const auto&) -> ext::ImageResult {
    throw std::invalid_argument("runner refused");
  };
  run("a runner that refuses", service, request);
  runner->answer = [](const auto&, const auto&) -> ext::ImageResult {
    throw 7;
  };
  run("a runner that throws a number", service, request);
  runner->answer = {};
  run("after the failures", service, request);
  transcript << "pending=" << service.pending() << '\n';

  // Cancellation.
  const auto after = [](int polls) -> Cancel {
    return [left = std::make_shared<int>(polls)] { return (*left)-- <= 0; };
  };
  run("cancelled before", service, request, 2, after(0));
  run("cancelled before the second", service, request, 3, after(1));
  run("polls that never cancel", service, request, 1, after(9));
  run("a poll that throws", service, request, 1,
      []() -> bool { throw std::invalid_argument("poll threw"); });
  runner->answer = [](const auto&, const Cancel& cancelled) {
    transcript << "  cancelled=" << (cancelled ? cancelled() : false) << '\n';
    return ext::ImageResult{.image = Picture(1, 1), .metrics = {}};
  };
  run("the runner polls", service, request, 1, after(1));
  runner->answer = {};

  // One generation without the loop.
  Traced("generate", *runner, [&] {
    const auto result = service.Generate(request, {});
    return std::to_string(result.image.width) + 'x' +
           std::to_string(result.image.height) + ' ' + Hash(result.image.rgba);
  });
  Traced("generate an unusable image", *runner, [&] {
    runner->answer = [](const auto&, const auto&) {
      return ext::ImageResult{};
    };
    const auto result = service.Generate(request, {});
    runner->answer = {};
    return std::to_string(result.image.width);
  });
  transcript << "lost=" << service.device_lost();
  runner->lost = true;
  transcript << " lost=" << service.device_lost();
  runner->lost = false;
  transcript << " lost=" << service.device_lost() << '\n';

  // The device is lost while a request runs. The runner sees none after it.
  const auto loses = [&](std::string_view name, std::size_t count,
                         bool finishes) {
    runner->answer = [&, finishes](const auto& asked, const auto&) {
      runner->lost = asked.seed == 8;
      if (runner->lost && !finishes)
        throw std::invalid_argument("the driver failed");
      return ext::ImageResult{.image = Picture(1, 1), .metrics = {}};
    };
    run(name, service, request, count);
    runner->answer = {};
    run("after the loss", service, request);
    run("cancelled after the loss", service, request, 1, after(0));
    runner->lost = false;
  };
  loses("the second one loses the device", 3, false);
  loses("the last one finishes as the device is lost", 2, true);

  // A runner without declared capabilities gets the historical framing.
  auto old = std::make_shared<FakeRunner>();
  old->capabilities.reset();
  server::ImageService legacy(old, "legacy");
  full.loras.clear();
  Traced("transparent without capabilities", *old, [&] {
    return Images(server::GenerateImages(legacy, full, 2, "r9", "edit", {}));
  });
  Traced("generate transparent without capabilities", *old, [&] {
    const auto before = Show(full);
    (void)legacy.Generate(full, {});
    return std::string(before == Show(full) ? "unchanged" : "changed");
  });
  Traced("opaque without capabilities", *old, [&] {
    return Images(server::GenerateImages(legacy, opaque, 1, "r9", "edit", {}));
  });

  // The caller's request is its own again, also when the second image fails.
  const auto before = Show(full);
  Traced("the request afterwards", *old, [&] {
    (void)server::GenerateImages(legacy, full, 2, "r9", "edit", {});
    return std::string(before == Show(full) ? "unchanged" : "changed");
  });
  old->answer = [](const auto& asked, const auto&) -> ext::ImageResult {
    if (asked.seed == 8)
      throw std::runtime_error("runner threw");
    return {.image = Picture(1, 1), .metrics = {}};
  };
  Traced("a failure with a framed prompt", *old, [&] {
    return Images(server::GenerateImages(legacy, full, 2, "r9", "edit", {}));
  });
  old->answer = {};
  transcript << "the request after the failure: "
             << (before == Show(full) ? "unchanged" : "changed") << '\n';

  bool in_range = true;
  bool varied = false;
  const auto first = server::RandomImageSeed();
  for (int i = 0; i < 200; ++i) {
    const auto seed = server::RandomImageSeed();
    in_range = in_range && seed <= server::kMaxImageSeed;
    varied = varied || seed != first;
  }
  transcript << "random seeds: in range=" << in_range << " varied=" << varied
             << '\n';
}

/// Requests from several threads: one at a time, and a waiting one can leave.
void Serialization() {
  Section("image serialization");
  auto runner = std::make_shared<FakeRunner>();
  server::ImageService service(runner, "one");
  std::binary_semaphore entered{0};
  std::binary_semaphore release{0};
  std::atomic<int> running{0};
  std::atomic<int> most{0};
  runner->answer = [&](const auto&, const auto&) {
    most = std::max(most.load(), ++running);
    entered.release();
    release.acquire();
    --running;
    return ext::ImageResult{.image = Picture(1, 1), .metrics = {}};
  };
  const auto generate = [&](const Cancel& cancelled) {
    return Outcome([&] {
      (void)service.Generate({}, cancelled);
      return std::string("ok");
    });
  };
  auto first = std::async(std::launch::async, [&] { return generate({}); });
  entered.acquire();
  transcript << "running: pending=" << service.pending() << '\n';
  std::atomic<bool> gone{false};
  std::atomic<int> polls{0};
  auto second = std::async(std::launch::async, [&] {
    return generate([&] {
      ++polls;
      return gone.load();
    });
  });
  auto third = std::async(std::launch::async, [&] { return generate({}); });
  while (polls < 2 || service.pending() < 3)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  transcript << "waiting: pending=" << service.pending() << '\n';
  const auto left = std::chrono::steady_clock::now();
  gone = true;
  transcript << "second: " << second.get() << '\n';
  transcript << "left quickly="
             << (std::chrono::steady_clock::now() - left <
                 std::chrono::seconds(2))
             << " pending=" << service.pending() << '\n';
  release.release();
  transcript << "first: " << first.get() << '\n';
  entered.acquire();
  transcript << "third runs: pending=" << service.pending() << '\n';
  release.release();
  transcript << "third: " << third.get() << '\n';
  transcript << "done: pending=" << service.pending()
             << " most at once=" << most << '\n';
}

// ---- Images ----

void Files() {
  Section("image files");
  const auto png = server::EncodePng(Picture(6, 5));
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
  const auto encode = [](std::string_view name, const ext::ImageBuffer& image) {
    Record(name, [&] {
      const auto bytes = server::EncodePng(image);
      return std::to_string(bytes.size()) + ' ' + Hash(bytes);
    });
  };
  encode("encode", Picture(6, 5));
  encode("encode an empty image", {});
  encode("encode missing bytes", {.width = 2, .height = 2, .rgba = {1}});
  // The PNG format's own limit, past the pixel check.
  ext::ImageBuffer wide{1000001, 1, {}};
  wide.rgba.resize(std::size_t{1000001} * 4);
  encode("encode a wide image", wide);
}

// ---- Routes ----

std::string Encoded(const ext::ImageBuffer& image) {
  return gufo::core::EncodeBase64(server::EncodePng(image));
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
      const auto response =
          server::IsSdapiPath(path)
              ? server::HandleSdapiRequest(request, *service)
              : server::HandleImageApiRequest(request, *service);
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
    const auto png = server::EncodePng(image);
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
    namespace net = gufo::net;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(http.port()));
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
    transcript << name << ": " << response.substr(0, response.find("\r\n"))
               << ' ' << text << '\n';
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
          {.command = std::is_same_v<Config, server::VideoServeConfig>
                          ? "serve video"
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
  RecordLog(std::move(log), base);
  transcript << "  " << result << '\n';
}

void ImageLaunches(const fs::path& base) {
  Section("image launch");
  const auto started = [](server::ServeServices& services) {
    const auto& images = *services.images;
    std::string out = "id='" + images.model_id() + "' aliases=";
    for (const auto& alias : images.model_aliases())
      out += '[' + alias + ']';
    return out + " steps=" + std::to_string(images.steps_default()) +
           " adapters=" + std::to_string(images.loras().files.size());
  };
  const auto run = [&](std::string_view name, server::ImageServeConfig config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false, bool builtin = false) {
    Serve(name, std::move(config), server::LaunchImageServer, started, base,
          std::move(shared), check_only, std::move(tokens), builtin);
  };
  const auto model = [&](const char* directory) {
    server::ImageServeConfig config;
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
  auto named = model("fake");
  named.served_model_names = {""};
  run("an empty served name", named);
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
    auto& jobs = *services.video_jobs;
    std::string out = "ready=" + std::to_string(jobs.ready()) + " aliases=";
    for (const auto& alias : jobs.model_aliases())
      out += '[' + alias + ']';
    out += " serves=";
    for (const std::string_view asked :
         {"minimax-h3", "first", "second", "third"})
      out += std::to_string(jobs.serves_model(asked));
    // The TTL and the root: a job finishes and its times are read back.
    server::VideoJobRequest request;
    request.prompt = "a cat";
    request.parameters = {.preset = "exact-512",
                          .internal_width = 512,
                          .internal_height = 512,
                          .output_width = 512,
                          .output_height = 512,
                          .frames = 1};
    auto job = jobs.Create(request);
    if (!job.job)
      return out + " create: " + job.error;
    const auto id = job.job->id;
    auto got = jobs.Get(id);
    while (got.job && got.job->status < server::VideoJobStatus::kCompleted) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      got = jobs.Get(id);
    }
    return out + " job=" + std::string(ToString(got.job->status)) + ' ' +
           got.job->error_message + " ttl=" +
           std::to_string(got.job->expires_at - got.job->completed_at);
  };
  const auto run = [&](std::string_view name, server::VideoServeConfig config,
                       std::vector<std::string> tokens = {},
                       server::ServeServerConfig shared = {},
                       bool check_only = false) {
    Serve(name, std::move(config), server::LaunchVideoServer, started, base,
          std::move(shared), check_only, std::move(tokens));
  };
  server::VideoServeConfig model;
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
  Bounds();
  Generation();
  Serialization();
  Files();
  Routes();
  Server();
  ImageLaunches(base);
  VideoLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  return Finish(argc, argv, "vision_scenario_test", GUFO_VISION_SCENARIOS);
}

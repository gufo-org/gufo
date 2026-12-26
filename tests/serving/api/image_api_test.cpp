// Image provider startup options and request capability validation (#974).
// Host-only: providers are fakes registered in this process, no weights load.

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/program/model/cpp/provider_options.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/http_server.hpp"

namespace {
using namespace gufo;

void Require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error("check failed: " + std::string(message));
}

template<class Function>
void Reject(Function function, std::string_view text) {
  try {
    function();
  } catch (const std::invalid_argument& error) {
    Require(std::string_view(error.what()).find(text) != std::string_view::npos,
            error.what());
    return;
  }
  throw std::runtime_error("expected rejection: " + std::string(text));
}

template<class Function>
void Fail(Function function, std::string_view text) {
  try {
    function();
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error("expected a runtime failure, got usage error: " +
                             std::string(error.what()));
  } catch (const std::runtime_error& error) {
    Require(std::string_view(error.what()).find(text) != std::string_view::npos,
            error.what());
    return;
  }
  throw std::runtime_error("expected failure: " + std::string(text));
}

ext::ParsedOptions Parse(const ext::Registry& registry,
                         std::initializer_list<std::string_view> arguments) {
  return ext::ParseOptions(registry, ext::kImageServeCommand,
                           {arguments.begin(), arguments.size()});
}

ext::ImageBuffer Pixel() {
  return {.width = 1, .height = 1, .rgba = {200, 100, 0, 0}};
}

// The factory records what it was handed so the test can prove forwarding.
ext::ImageRunnerOptions g_received;
int g_created = 0;

class RestrictedRunner final : public ext::ImageRunner {
public:
  ext::ImageResult Generate(const ext::ImageRequest&,
                            const ext::CancellationCheck&) override {
    return {.image = Pixel(), .metrics = {}};
  }
  void ValidateRequest(const ext::ImageRequest& request) const override {
    if (request.width > 512)
      throw std::invalid_argument("restricted image is at most 512 wide");
  }
};

std::unique_ptr<ext::ImageRunner> CreateRestricted(
    const ext::ImageRunnerOptions& options, std::string*) {
  g_received = options;
  ++g_created;
  return std::make_unique<RestrictedRunner>();
}

std::unique_ptr<ext::ImageRunner> CreateLegacy(const std::string&,
                                               std::string*) {
  ++g_created;
  return std::make_unique<RestrictedRunner>();
}

void RegisterProviders(ext::Registry& registry) {
  registry.BeginExtension({"image_fixture", "1.0.0", "test"});
  registry.AddProvider({
      .id = "restricted-image",
      .capability = ext::Capability::kImageGeneration,
      .keys = {},
      .model_ids = {},
      .speculative = {},
      .options = {{"--text-encoder",
                   ext::OptionType::kPath,
                   {"serve image"},
                   "Text encoder GGUF"},
                  {"--encoder-threads",
                   ext::OptionType::kInteger,
                   {"serve image"},
                   ""}},
      .available = true,
      .unavailable_reason = {},
      .extension = {},
  });
  // A bare `serve` declaration reaches every serve modality, as in Nix.
  registry.AddProvider({
      .id = "legacy-image",
      .capability = ext::Capability::kImageGeneration,
      .keys = {},
      .model_ids = {},
      .speculative = {},
      .options = {{"--legacy-flag", ext::OptionType::kBoolean, {"serve"}, ""}},
      .available = true,
      .unavailable_reason = {},
      .extension = {},
  });
  registry.AddProvider({
      .id = "probe-only-image",
      .capability = ext::Capability::kImageGeneration,
      .keys = {},
      .model_ids = {},
      .speculative = {},
      .options = {},
      .available = true,
      .unavailable_reason = {},
      .extension = {},
  });
  registry.AddProvider({
      .id = "text-only",
      .capability = ext::Capability::kTextGeneration,
      .keys = {},
      .model_ids = {},
      .speculative = {},
      .options = {{"--llm-draft", ext::OptionType::kPath, {"serve llm"}, ""}},
      .available = true,
      .unavailable_reason = {},
      .extension = {},
  });
  registry.AddImageProvider({
      .id = "restricted-image",
      .probe = [](std::string_view root) { return root == "restricted"; },
      .resolve = nullptr,
      .create = nullptr,
      .create_with_options = &CreateRestricted,
  });
  registry.AddImageProvider({
      .id = "legacy-image",
      .probe = [](std::string_view root) { return root == "legacy"; },
      .resolve = nullptr,
      .create = &CreateLegacy,
      .create_with_options = nullptr,
  });
  // CPU-only builds register probes without an execution factory.
  registry.AddImageProvider({
      .id = "probe-only-image",
      .probe = [](std::string_view root) { return root == "probe-only"; },
      .resolve = nullptr,
      .create = nullptr,
      .create_with_options = nullptr,
  });
}

// The options providers declare for `gufo serve image`, and their values
// from the tokens the Rust command line (src/cli/dispatch/src/serve) hands
// back: a bare boolean is `--name`, every other value `--name=value`.
void TestCommandOptions(const ext::Registry& registry,
                        const std::string& encoder_arg) {
  const auto parse = [&](std::vector<std::string> tokens) {
    cli::ProviderOptions options(registry,
                                 std::string(ext::kImageServeCommand));
    // The names the Rust command line keeps of these declarations.
    std::vector<std::string> declared;
    cli::ReportProviderOptions(
        registry, ext::kImageServeCommand, &declared,
        [](void* names, const GufoCliProviderOption* option) {
          if (option->available &&
              option->capability == GUFO_CLI_IMAGE_GENERATION_CAPABILITY)
            static_cast<std::vector<std::string>*>(names)->emplace_back(
                reinterpret_cast<const char*>(option->name.data),
                option->name.len);
        });
    const auto has = [&](std::string_view name) {
      return std::ranges::find(declared, name) != declared.end();
    };
    Require(has("--text-encoder"), "image options declared");
    Require(has("--legacy-flag"), "bare serve declared");
    Require(!has("--llm-draft"), "text options excluded");
    options.SetTokens(std::move(tokens));
    return options.Parse();
  };
  auto values = parse({encoder_arg, "--encoder-threads=4"});
  Require(values.size() == 2 &&
              std::get<std::int64_t>(values.at("--encoder-threads")) == 4,
          "shared parser forwards typed options");
  values = parse({});
  Require(values.empty(), "no tokens, no provider options");
  values = parse({"--legacy-flag=false"});
  Require(!std::get<bool>(values.at("--legacy-flag")),
          "inline false preserved");
  Reject([&] { parse({"--encoder-threads=four"}); }, "invalid value");
  Reject([&] { parse({"--encoder-threads=1", "--encoder-threads=2"}); },
         "duplicate");
}

// Every field of a declaration as the bridge reports it.
void TestReportedOptions() {
  ext::Registry registry;
  registry.BeginExtension({"option_fixture", "1.0.0", "test"});
  registry.AddProvider({
      .id = "absent",
      .capability = ext::Capability::kObjectGeneration,
      .options = {{"--steps", ext::OptionType::kNumber, {"serve"}, "Steps"},
                  {"--other", ext::OptionType::kString, {"prompt"}, ""}},
      .available = false,
      .unavailable_reason = "requires hip",
  });
  registry.AddProvider({
      .id = "present",
      .capability = ext::Capability::kDecision,
      .options = {{"--dir", ext::OptionType::kPath, {"serve"}, ""}},
  });
  std::string reported;
  cli::ReportProviderOptions(
      registry, "serve", &reported,
      [](void* context, const GufoCliProviderOption* option) {
        const auto text = [](GufoCliBytes bytes) {
          return std::string(reinterpret_cast<const char*>(bytes.data),
                             bytes.len);
        };
        *static_cast<std::string*>(context) +=
            text(option->provider) + " " + std::to_string(option->capability) +
            " " + std::to_string(option->available) + " " + text(option->name) +
            " " + std::to_string(option->kind) + " " + text(option->help) +
            "\n";
      });
  Require(reported == "absent 10 0 --steps 2 Steps\npresent 6 1 --dir 4 \n",
          "declarations reported as registered");
}

void TestStartupOptions(const std::filesystem::path& encoder) {
  ext::Registry registry;
  RegisterProviders(registry);
  const auto encoder_arg = "--text-encoder=" + encoder.string();
  TestReportedOptions();
  TestCommandOptions(registry, encoder_arg);

  // Forwarding: typed, explicit-only options reach the selected provider.
  auto options = Parse(registry, {encoder_arg, "--encoder-threads", "4"});
  const auto& restricted =
      server::SelectImageProvider(registry, "restricted", options);
  Require(restricted.id == "restricted-image", "probe selects provider");
  const auto runner =
      server::CreateImageRunner(restricted, "restricted", options);
  Require(runner != nullptr && g_created == 1, "factory called once");
  Require(g_received.model_root == "restricted", "model root forwarded");
  Require(g_received.options.size() == 2, "only supplied options forwarded");
  Require(std::get<std::string>(g_received.options.at("--text-encoder")) ==
              encoder.string(),
          "path option forwarded");
  Require(
      std::get<std::int64_t>(g_received.options.at("--encoder-threads")) == 4,
      "integer option forwarded");
  // No options: the provider keeps its defaults (for example a sidecar beside
  // the model) and receives an empty map.
  (void)server::CreateImageRunner(
      server::SelectImageProvider(registry, "restricted", {}), "restricted",
      {});
  Require(g_received.options.empty() && g_created == 2, "defaults untouched");

  // Type errors and unknown spellings fail in the shared parser.
  Reject([&] { Parse(registry, {"--encoder-threads=four"}); }, "invalid value");
  Reject([&] { Parse(registry, {"--text-encoder"}); }, "missing value");
  Reject([&] { Parse(registry, {"--llm-draft=x"}); }, "unknown option");
  Reject([&] { Parse(registry, {"--made-up=1"}); }, "unknown option");

  // Options of another provider are rejected once the model selects one.
  Reject([&] { server::SelectImageProvider(registry, "legacy", options); },
         "provider legacy-image does not support --");
  const auto flag = Parse(registry, {"--legacy-flag"});
  Require(std::get<bool>(flag.at("--legacy-flag")), "bare serve applies");
  Reject([&] { server::SelectImageProvider(registry, "restricted", flag); },
         "provider restricted-image does not support --legacy-flag");

  // Missing sidecars fail before the factory runs.
  const auto created = g_created;
  const auto missing = Parse(
      registry,
      {"--text-encoder=" + (encoder.parent_path() / "absent.gguf").string()});
  Reject([&] { server::SelectImageProvider(registry, "restricted", missing); },
         "--text-encoder does not exist");
  Require(g_created == created, "no runner for a missing sidecar");

  // A provider that declares options must accept them in its factory.
  Fail(
      [&] {
        server::CreateImageRunner(
            server::SelectImageProvider(registry, "legacy", flag), "legacy",
            flag);
      },
      "no options-aware factory");
  // CPU-only probe behaviour: selection still works, creation explains why
  // it cannot run instead of calling a null factory.
  const auto& probe_only =
      server::SelectImageProvider(registry, "probe-only", {});
  Require(probe_only.id == "probe-only-image", "probe-only selection");
  Fail([&] { server::CreateImageRunner(probe_only, "probe-only", {}); },
       "cannot run in this build");

  // `serve` and modality-specific declarations overlap for conflict checks.
  ext::Registry conflicting;
  conflicting.BeginExtension({"conflict", "1.0.0", "test"});
  conflicting.AddProvider(
      {.id = "a",
       .capability = ext::Capability::kImageGeneration,
       .keys = {},
       .model_ids = {},
       .speculative = {},
       .options = {{"--shared", ext::OptionType::kPath, {"serve image"}, ""}},
       .available = true,
       .unavailable_reason = {},
       .extension = {}});
  Reject(
      [&] {
        conflicting.AddProvider(
            {.id = "b",
             .capability = ext::Capability::kTextGeneration,
             .keys = {},
             .model_ids = {},
             .speculative = {},
             .options =
                 {{"--shared", ext::OptionType::kInteger, {"serve"}, ""}},
             .available = true,
             .unavailable_reason = {},
             .extension = {}});
      },
      "conflicting option types");
  Require(ext::OptionApplies({"--x", ext::OptionType::kPath, {"serve"}, ""},
                             "serve image"),
          "bare serve applies to serve image");
  Require(!ext::OptionApplies(
              {"--x", ext::OptionType::kPath, {"serve image"}, ""}, "serve"),
          "modality option does not apply to bare serve");
  Require(!ext::OptionApplies({"--x", ext::OptionType::kPath, {"serve"}, ""},
                              "prompt"),
          "serve does not apply to prompt");
}

server::HttpRequest Generation(std::string_view body) {
  server::HttpRequest http;
  http.method = "POST";
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  http.body = std::string(body);
  return http;
}

server::HttpRequest Edit(std::string_view background) {
  server::HttpRequest http;
  http.method = "POST";
  http.path = "/v1/images/edits";
  http.headers = {{"Content-Type", "multipart/form-data; boundary=b"}};
  // 1x1 RGBA PNG, chunks and CRCs generated with zlib.
  static const std::array<unsigned char, 70> png{
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
      0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
      0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x38, 0x91, 0xc2, 0xd0,
      0x00, 0x00, 0x04, 0xd1, 0x01, 0xad, 0x85, 0x3c, 0x2f, 0x4d, 0x00, 0x00,
      0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
  http.body =
      "--b\r\nContent-Disposition: form-data; name=\"image\"\r\n"
      "Content-Type: image/png\r\n\r\n";
  http.body.append(reinterpret_cast<const char*>(png.data()), png.size());
  for (const auto& [name, value] :
       {std::pair<std::string_view, std::string_view>{"prompt", "cube"},
        {"size", "256x256"},
        {"background", background}})
    http.body += "\r\n--b\r\nContent-Disposition: form-data; name=\"" +
                 std::string(name) + "\"\r\n\r\n" + std::string(value);
  http.body += "\r\n--b--\r\n";
  return http;
}

std::string Message(const server::HttpResponse& response) {
  return json::parse(response.body).find("error")->find("message")->str();
}

class LegacyRunner final : public ext::ImageRunner {
public:
  ext::ImageRequest seen;
  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck&) override {
    seen = request;
    return {.image = Pixel(), .metrics = {}};
  }
};

void TestLegacyRequests() {
  const auto runner = std::make_shared<LegacyRunner>();
  server::ImageService service(runner, "legacy");
  const auto check = [&](const server::HttpRequest& request, std::size_t images,
                         std::string_view prompt) {
    const auto response = test::HandleImageRoute(request, service);
    Require(response.status == 200, response.body);
    Require(
        runner->seen.prompt == prompt && runner->seen.images.size() == images,
        "legacy prompt and edits preserved");
  };
  check(Generation(R"({"prompt":"cube","size":"256x256"})"), 0, "cube");
  check(
      Generation(R"({"prompt":"cube","size":"256x256","background":"opaque"})"),
      0, "cube");
  check(Edit("auto"), 1, "cube");
  constexpr std::string_view framed =
      "This is an RGBA image with transparency. cube"
      " The image has alpha channel and the background is transparent.";
  check(Generation(
            R"({"prompt":"cube","size":"256x256","background":"transparent"})"),
        0, framed);
  check(Edit("transparent"), 1, framed);
}

void TestRequestValidation() {
  std::vector<ext::ImageRequest> seen;
  const auto record = [&](const ext::ImageRequest& request,
                          const ext::CancellationCheck&) {
    seen.push_back(request);
    return ext::ImageResult{.image = Pixel(), .metrics = {}};
  };

  // A runner that advertises nothing: text-to-image with auto/opaque only.
  server::ImageService narrow(std::make_shared<server::CallbackImageRunner>(
                                  record, ext::ImageCapabilities{}),
                              "narrow");
  for (const auto& [background, expected] :
       {std::pair<std::string_view, ext::ImageBackground>{
            "", ext::ImageBackground::kAuto},
        {R"(,"background":"auto")", ext::ImageBackground::kAuto},
        {R"(,"background":"opaque")", ext::ImageBackground::kOpaque}}) {
    const auto response = test::HandleImageRoute(
        Generation(R"({"prompt":"a cube","size":"256x256")" +
                   std::string(background) + "}"),
        narrow);
    Require(response.status == 200, response.body);
    Require(seen.back().background == expected, "background forwarded");
    Require(seen.back().prompt == "a cube", "prompt reaches provider as sent");
  }
  const auto accepted = seen.size();
  auto response = test::HandleImageRoute(
      Generation(
          R"({"prompt":"a cube","size":"256x256","background":"transparent"})"),
      narrow);
  Require(response.status == 400, "transparent rejected");
  Require(Message(response).find("does not support transparent") !=
              std::string::npos,
          Message(response));
  response = test::HandleImageRoute(
      Generation(R"({"prompt":"a cube","background":"blue"})"), narrow);
  Require(response.status == 400 &&
              Message(response).find("auto, opaque or transparent") !=
                  std::string::npos,
          "invalid background");
  response = test::HandleImageRoute(Edit("auto"), narrow);
  Require(response.status == 400, "edit rejected");
  Require(Message(response).find("does not support image edits") !=
              std::string::npos,
          Message(response));
  Require(seen.size() == accepted, "no inference for rejected requests");

  // Provider-specific validation runs before inference as well.
  server::ImageService restricted(std::make_shared<RestrictedRunner>(),
                                  "restricted");
  response = test::HandleImageRoute(
      Generation(R"({"prompt":"a cube","size":"1024x1024"})"), restricted);
  Require(response.status == 400 &&
              Message(response).find("at most 512 wide") != std::string::npos,
          "provider validation");
  response = test::HandleImageRoute(
      Generation(R"({"prompt":"a cube","size":"512x512"})"), restricted);
  Require(response.status == 200, "provider accepts valid request");

  // A runner that advertises both keeps transparent and edit requests,
  // with the background intent intact for its own conditioning.
  server::ImageService full(
      std::make_shared<server::CallbackImageRunner>(
          record, ext::ImageCapabilities{.edits = true,
                                         .transparent_background = true}),
      "full");
  response = test::HandleImageRoute(
      Generation(
          R"({"prompt":"a cube","size":"256x256","background":"transparent"})"),
      full);
  Require(response.status == 200, response.body);
  Require(seen.back().background == ext::ImageBackground::kTransparent &&
              seen.back().prompt == "a cube",
          "transparent intent forwarded unchanged");
  response = test::HandleImageRoute(Edit("transparent"), full);
  Require(response.status == 200, response.body);
  Require(seen.back().images.size() == 1 &&
              seen.back().background == ext::ImageBackground::kTransparent,
          "edit forwarded");
}

void TestStepsDefault() {
  std::vector<ext::ImageRequest> seen;
  const auto runner = std::make_shared<server::CallbackImageRunner>(
      [&](const ext::ImageRequest& request, const ext::CancellationCheck&) {
        seen.push_back(request);
        return ext::ImageResult{.image = Pixel(), .metrics = {}};
      },
      ext::ImageCapabilities{.edits = true});
  const auto steps = [&](server::ImageService& service,
                         const server::HttpRequest& request) {
    const auto response = test::HandleImageRoute(request, service);
    Require(response.status == 200, response.body);
    return seen.back().steps;
  };
  const auto omitted = Generation(R"({"prompt":"cube","size":"256x256"})");
  const auto given =
      Generation(R"({"prompt":"cube","size":"256x256","steps":30})");

  server::ImageService plain(runner, "plain");
  Require(steps(plain, omitted) == 0, "omitted steps keep the checkpoint's");
  Require(steps(plain, given) == 30, "request steps forwarded");

  server::ImageService tuned(runner, "tuned", {}, {}, 20);
  Require(steps(tuned, omitted) == 20, "default applies to generations");
  Require(steps(tuned, Edit("auto")) == 20, "default applies to edits");
  Require(steps(tuned, given) == 30, "request steps win over the default");
}

/// Loses the device while its client leaves.
class LostRunner final : public ext::ImageRunner {
public:
  explicit LostRunner(bool& left) : left_(left) {}
  ext::ImageResult Generate(const ext::ImageRequest&,
                            const ext::CancellationCheck& cancelled) override {
    left_ = true;
    Require(cancelled(), "the model sees the client leave");
    lost_ = true;
    throw std::runtime_error("the driver failed");
  }
  bool DeviceLost() const override { return lost_; }

private:
  bool& left_;
  bool lost_ = false;
};

/// A client that leaves does not hide a lost device.
void TestDeviceLostAsClientLeaves() {
  bool left = false;
  server::ImageService service(std::make_shared<LostRunner>(left), "image");
  auto request = Generation(R"({"prompt":"cube","size":"256x256"})");
  request.is_cancelled = [&] { return left; };
  const auto response = test::HandleImageRoute(request, service);
  Require(
      response.status == 503 &&
          response.body.find(R"("code":"device_lost")") != std::string::npos,
      response.body);
}

/// A client that leaves stops its request, before the model runs and while it
/// does.
void TestClientLeaves() {
  bool left = true;
  int runs = 0;
  server::ImageService service(
      std::make_shared<server::CallbackImageRunner>(
          [&](const ext::ImageRequest&,
              const ext::CancellationCheck& cancelled) -> ext::ImageResult {
            ++runs;
            Require(!cancelled(), "the client is still there");
            left = true;
            Require(cancelled(), "the model sees the client leave");
            throw std::runtime_error("stopped");
          },
          ext::ImageCapabilities{}),
      "image");
  auto request = Generation(R"({"prompt":"cube","size":"256x256"})");
  request.is_cancelled = [&] { return left; };
  auto response = test::HandleImageRoute(request, service);
  Require(response.status == 499 && runs == 0 &&
              response.body.find(R"("code":"cancelled")") != std::string::npos,
          response.body);
  left = false;
  response = test::HandleImageRoute(request, service);
  Require(response.status == 499 && runs == 1 &&
              response.body.find(R"("code":"cancelled")") != std::string::npos,
          response.body);
}

}  // namespace

int main() {
  try {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("gufo-image-api-test-" + std::to_string(platform::ProcessId()));
    std::filesystem::create_directories(directory);
    const auto encoder = directory / "encoder.gguf";
    std::ofstream(encoder) << "GGUF";
    TestStartupOptions(encoder);
    TestRequestValidation();
    TestLegacyRequests();
    TestClientLeaves();
    TestDeviceLostAsClientLeaves();
    TestStepsDefault();
    std::filesystem::remove_all(directory);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "image API provider contracts passed\n";
  return 0;
}

// Compares the image handlers, whose bodies the Rust decoder
// (src/protocol/image_request) reads, with frozen copies of the C++ handlers it
// replaced (tests/serving/api/image_api_reference.cpp,
// tests/serving/api/sdapi_reference.cpp). Each request runs on both, each with
// its own service and recording runner under the same setting; the responses
// (status, reason, headers, body) and every ext::ImageRequest each runner
// received must match. Bodies come from seeded pools of valid members per
// setting, seeded mutations and fixed edge cases. Random seeds are compared by
// rerunning accepted requests. The crate's Rust tests cover its C ABI,
// allocation failures and the combined 32-megapixel upload limit.
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/image_api.hpp"
#include "src/serving/api/sdapi.hpp"
#include "src/serving/vision/image_service.hpp"
#include "tests/serving/api/image_api_reference.hpp"
#include "tests/serving/api/sdapi_reference.hpp"

namespace {

namespace ext = gufo::ext;
namespace server = gufo::server;
using server::HttpRequest;
using server::HttpResponse;
using server::ImageService;

enum Endpoint { kGenerations, kEdits, kTxt2img, kImg2img };
constexpr const char* kEndpointNames[] = {"generations", "edits", "txt2img",
                                          "img2img"};
constexpr const char* kPaths[] = {"/v1/images/generations", "/v1/images/edits",
                                  "/sdapi/v1/txt2img", "/sdapi/v1/img2img"};
constexpr const char* kBoundary = "gufoB";

struct Setting {
  const char* name;
  ext::ImageCapabilities capabilities;
  bool loras;
  bool defaults;
};
constexpr Setting kSettings[] = {
    {"full", {true, true, true, true}, true, true},
    {"plain", {false, false, false, false}, false, false},
    {"shared", {true, false, false, true}, true, false},
};

int cases[3][4] = {};
int accepted[3][4] = {};
int differences = 0;
double seconds[2] = {};

std::string Printable(std::string_view text, std::size_t limit = 400) {
  std::string out;
  for (const unsigned char c : text.substr(0, limit)) {
    if (c < 0x20 || c >= 0x7F) {
      char escape[8];
      std::snprintf(escape, sizeof(escape), "\\x%02x", c);
      out += escape;
    } else {
      out += static_cast<char>(c);
    }
  }
  return text.size() > limit ? out + "..." : out;
}

std::uint64_t Fnv(const std::vector<std::uint8_t>& bytes) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const auto byte : bytes)
    hash = (hash ^ byte) * 1099511628211ULL;
  return hash;
}

std::string Image(const ext::ImageBuffer& image) {
  return std::to_string(image.width) + 'x' + std::to_string(image.height) +
         ':' + std::to_string(Fnv(image.rgba));
}

/// Every ext::ImageRequest field, floats as bits.
std::string Describe(const ext::ImageRequest& request) {
  std::string out =
      "prompt=" + Printable(request.prompt) +
      " negative=" + Printable(request.negative_prompt) +
      " size=" + std::to_string(request.width) + 'x' +
      std::to_string(request.height) +
      " steps=" + std::to_string(request.steps) +
      " seed=" + std::to_string(request.seed) +
      " background=" + std::to_string(static_cast<int>(request.background)) +
      " strength=" +
      std::to_string(std::bit_cast<std::uint64_t>(request.strength));
  out += " guidance=";
  out += request.guidance_scale ? std::to_string(std::bit_cast<std::uint32_t>(
                                      *request.guidance_scale))
                                : "none";
  for (const auto& lora : request.loras)
    out += " lora=" + lora.name + ':' +
           std::to_string(std::bit_cast<std::uint32_t>(lora.scale));
  for (const auto& image : request.images)
    out += " image=" + Image(image);
  if (request.init_image)
    out += " init=" + Image(*request.init_image);
  if (request.mask)
    out += " mask=" + std::to_string(request.mask->width) + 'x' +
           std::to_string(request.mask->height) + ':' +
           std::to_string(Fnv(request.mask->values));
  return out;
}

struct Recorder {
  std::vector<ext::ImageRequest> seen;
};

std::unique_ptr<ImageService> Service(const Setting& setting,
                                      Recorder& recorder) {
  server::ImageLoraOptions loras;
  if (setting.loras) {
    loras.files = {{"clay", "/x/clay.safetensors"},
                   {"ink", "/a/style.safetensors"},
                   {"ink2", "/b/style.safetensors"}};
    if (setting.defaults)
      loras.defaults = {{"clay", 0.5F}};
  }
  return std::make_unique<ImageService>(
      std::make_shared<server::CallbackImageRunner>(
          [&recorder](const ext::ImageRequest& request,
                      const ext::CancellationCheck&) {
            if (request.prompt == "oom")
              throw ext::ImageResourceError("does not fit now");
            if (request.prompt == "fail")
              throw std::runtime_error("runner failed");
            recorder.seen.push_back(request);
            return ext::ImageResult{
                .image = {.width = 1, .height = 1, .rgba = {9, 8, 7, 200}},
                .metrics = {
                    .total_ms = 12,
                    .steps = request.steps ? request.steps : 40,
                    .guidance_scale = request.guidance_scale.value_or(2.5F)}};
          },
          setting.capabilities),
      "Qwen-Image-2.1", std::vector<std::string>{"qwen-image"},
      std::move(loras));
}

struct Side {
  std::unique_ptr<ImageService> service;
  Recorder recorder;
};

using Handle = std::function<HttpResponse(const HttpRequest&, ImageService&)>;

struct Result {
  std::string response;
  std::vector<std::string> requests;
  std::uint64_t seed{0};
  int status{0};
};

Result Run(const Handle& handle, Side& side, const HttpRequest& request,
           int path) {
  side.recorder.seen.clear();
  Result result;
  const auto start = std::chrono::steady_clock::now();
  try {
    const auto response = handle(request, *side.service);
    result.status = response.status;
    result.response = std::to_string(response.status) + ' ' + response.reason;
    for (const auto& [name, value] : response.headers)
      result.response += " [" + name + ": " + value + ']';
    std::string body = response.body;
    constexpr std::string_view kCreated = "\"created\":";
    if (const auto at = body.find(kCreated); at != std::string::npos) {
      const auto digits = at + kCreated.size();
      body.replace(digits,
                   body.find_first_not_of("0123456789", digits) - digits, "0");
    }
    result.response += ' ' + body;
  } catch (const std::exception& error) {
    result.response = std::string("escaped: ") + error.what();
  }
  seconds[path] +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  for (const auto& seen : side.recorder.seen)
    result.requests.push_back(Describe(seen));
  if (!side.recorder.seen.empty())
    result.seed = side.recorder.seen.front().seed;
  return result;
}

void Replace(std::string& text, const std::string& from,
             const std::string& to) {
  for (auto at = text.find(from); at != std::string::npos;
       at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
}

/// A drawn seed as S0, S1, ... in the response and requests.
void Normalize(Result& result) {
  for (std::size_t i = result.requests.size(); i-- > 0;) {
    const auto seed = std::to_string((result.seed + i) & server::kMaxImageSeed);
    const auto name = 'S' + std::to_string(i);
    Replace(result.response, seed, name);
    for (auto& request : result.requests)
      Replace(request, "seed=" + seed + ' ', "seed=" + name + ' ');
  }
}

/// A drawn seed differs between the paths; each rerun must draw another.
void Reseed(const Handle& handle, Side& side, const HttpRequest& request,
            int path, Result& result) {
  if (Run(handle, side, request, path).seed != result.seed)
    Normalize(result);
}

struct Harness {
  const Setting& setting;
  int index;
  Side reference, production;

  void Check(int endpoint, HttpRequest request, const std::string& label) {
    request.request_id = "r1";
    const bool sdapi = endpoint >= kTxt2img;
    const Handle old =
        sdapi ? Handle(server::sdapi_reference::HandleSdapiRequest)
              : Handle(server::image_api_reference::HandleImageApiRequest);
    const Handle now = sdapi ? Handle(server::HandleSdapiRequest)
                             : Handle(server::HandleImageApiRequest);
    auto expected = Run(old, reference, request, 0);
    auto actual = Run(now, production, request, 1);
    if (expected.status == 200 && actual.status == 200 &&
        !expected.requests.empty() && !actual.requests.empty() &&
        expected.seed != actual.seed) {
      Reseed(old, reference, request, 0, expected);
      Reseed(now, production, request, 1, actual);
    }
    ++cases[index][endpoint];
    if (expected.status == 200)
      ++accepted[index][endpoint];
    if (expected.response == actual.response &&
        expected.requests == actual.requests)
      return;
    if (++differences <= 8) {
      std::printf("DIFF %s %s %s\n  body: %s\n  old: %s\n  new: %s\n",
                  setting.name, kEndpointNames[endpoint], label.c_str(),
                  Printable(request.body).c_str(),
                  Printable(expected.response).c_str(),
                  Printable(actual.response).c_str());
      for (std::size_t i = 0;
           i < std::max(expected.requests.size(), actual.requests.size()); ++i)
        std::printf(
            "  old[%zu]: %s\n  new[%zu]: %s\n", i,
            i < expected.requests.size() ? expected.requests[i].c_str() : "-",
            i, i < actual.requests.size() ? actual.requests[i].c_str() : "-");
    }
  }
};

HttpRequest Post(int endpoint, std::string body,
                 std::string content_type = "application/json") {
  HttpRequest request;
  request.method = "POST";
  request.path = kPaths[endpoint];
  request.body = std::move(body);
  request.headers = {{"Content-Type", std::move(content_type)}};
  return request;
}

// Images, encoded once.
std::string Png(int width, int height) {
  ext::ImageBuffer image{width, height, {}};
  image.rgba.resize(static_cast<std::size_t>(width) * height * 4);
  for (std::size_t i = 0; i < image.rgba.size(); ++i)
    image.rgba[i] = static_cast<std::uint8_t>(i * 37 + width);
  const auto png = server::EncodePng(image);
  return {png.begin(), png.end()};
}

std::string Base64(std::string_view bytes) {
  return gufo::core::EncodeBase64(
      std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
}

struct Fixtures {
  std::vector<std::string> valid;    // 64x48, 1x1, 80x112, 16x16, 33x100
  std::vector<std::string> invalid;  // truncated PNG, 7-byte blob
  std::vector<std::string> inline_valid, inline_invalid;  // JSON texts
};
Fixtures images;

void BuildFixtures() {
  for (const auto& [w, h] :
       {std::pair{64, 48}, {1, 1}, {80, 112}, {16, 16}, {33, 100}})
    images.valid.push_back(Png(w, h));
  images.invalid = {images.valid[0].substr(0, images.valid[0].size() / 2),
                    "1234567"};
  for (const auto& png : images.valid) {
    images.inline_valid.push_back('"' + Base64(png) + '"');
    images.inline_valid.push_back("\"data:image/png;base64," + Base64(png) +
                                  '"');
  }
  images.inline_invalid = {
      '"' + Base64(images.invalid[0]) + '"',
      '"' + Base64(images.invalid[1]) + '"',
      "\"data:text/plain;base64," + Base64(images.valid[0]) + '"',
      "\"data:image/png;base64,!!!\"",
      "\"!!not base64\"",
      "\"https://example.com/cat.png\"",
      "12",
      "null"};
}

using Members = std::vector<std::pair<std::string, std::string>>;

std::string Json(const Members& members) {
  std::string out = "{";
  for (const auto& [key, value] : members)
    out += (out.size() > 1 ? ",\"" : "\"") + key + "\":" + value;
  return out + '}';
}

std::string Form(const Members& parts) {
  std::string out;
  for (const auto& [name, content] : parts) {
    out += std::string("--") + kBoundary +
           "\r\nContent-Disposition: form-data; name=\"" + name + '"';
    if (name.starts_with("image"))
      out += "; filename=\"i.png\"";
    out += "\r\n\r\n" + content + "\r\n";
  }
  return out + "--" + kBoundary + "--\r\n";
}

/// Form(parts), then an upload of `size` bytes and a prompt, built in place:
/// copying 20 MiB parts would otherwise dominate the test's time.
std::string LargeForm(const Members& parts, std::size_t size) {
  std::string out = Form(parts);
  out.resize(out.size() - std::string_view(kBoundary).size() - 6);
  const std::string prompt = Form({{"prompt", "a"}});
  out.reserve(out.size() + size + prompt.size() + 128);
  out += std::string("--") + kBoundary +
         "\r\nContent-Disposition: form-data; name=\"image\"; "
         "filename=\"i.png\"\r\n\r\n";
  out.append(size, 'x');
  return out + "\r\n" + prompt;
}

std::string FormType() {
  return std::string("multipart/form-data; boundary=") + kBoundary;
}

/// Form text fields hold text; the others JSON.
bool JsonField(std::string_view name) {
  for (const char* json :
       {"n", "seed", "steps", "stream", "loras", "guidance_scale", "strength"})
    if (name == json)
      return true;
  return false;
}

std::string Unquote(const std::string& value) {
  return value.size() >= 2 && value.front() == '"' && value.back() == '"'
             ? value.substr(1, value.size() - 2)
             : value;
}

struct Generator {
  std::mt19937 random{1506};

  template<class T>
  const T& Pick(const std::vector<T>& values) {
    return values[random() % values.size()];
  }
  bool Chance(int percent) {
    return static_cast<int>(random() % 100) < percent;
  }

  /// A valid body for the setting, as members (JSON texts).
  Members Valid(const Setting& setting, int endpoint) {
    const auto& caps = setting.capabilities;
    Members m;
    const auto add = [&](const char* key, std::vector<std::string> values,
                         int percent = 60) {
      if (Chance(percent))
        m.emplace_back(key, Pick(values));
    };
    if (endpoint <= kEdits) {
      add("prompt", {"\"a red fox\"", "\"\"", "\"caf\\u00e9 \\ud83d\\ude00\""},
          100);
      add("model", {"\"Qwen-Image-2.1\"", "\"qwen-image\""}, 30);
      add("response_format", {"\"b64_json\""}, 20);
      add("output_format", {"\"png\""}, 20);
      add("quality", {"\"auto\"", "\"standard\"", "\"high\""}, 30);
      add("stream", {"false"}, 20);
      add("user", {"\"u1\""}, 20);
      std::vector<std::string> backgrounds{"\"auto\"", "\"opaque\""};
      if (caps.transparent_background)
        backgrounds.push_back("\"transparent\"");
      add("background", backgrounds, 40);
      if (caps.guidance) {
        add("negative_prompt", {"\"blurry\"", "\"\""}, 40);
        add("guidance_scale", {"0", "4.5", "100", "1"}, 40);
      } else {
        add("guidance_scale", {"0", "1"}, 20);
      }
      bool init = endpoint == kEdits;
      if (endpoint == kGenerations && Chance(30)) {
        m.emplace_back("image", Pick(images.inline_valid));
        init = true;
      }
      if (init && caps.image_to_image)
        add("strength", {"0.01", "0.5", "1"}, 50);
      else
        add("strength", {"1"}, 15);
      add("size", {"\"auto\"", "\"512x512\"", "\"1024x768\"", "\"64x64\""}, 50);
      add("steps", {"2", "20", "100"}, 40);
      // Mostly given: a drawn seed reruns both paths, each draw about 60 us.
      add("seed", {"0", "42", "9007199254740991"}, 75);
      if (setting.loras)
        add("loras",
            {"[]", R"([{"name":"ink","scale":0.5}])",
             R"([{"name":"clay"},{"name":"ink2","scale":-2}])"},
            40);
      add("n", {"1", "2"}, 40);
    } else {
      add("prompt", {"\"a red fox\"", "\"caf\\u00e9\""}, 100);
      if (caps.guidance) {
        add("negative_prompt", {"\"blurry\"", "\"\"", "null"}, 40);
        add("cfg_scale", {"0", "4.5", "100", "null"}, 40);
      } else {
        add("cfg_scale", {"0", "1", "null"}, 20);
      }
      add("steps", {"2", "20", "100", "null"}, 40);
      // Mostly given, as for OpenAI; negative seeds are drawn.
      add("seed", {"-1", "0", "42", "9007199254740991", "-9007199254740991"},
          75);
      add("batch_size", {"1", "2"}, 40);
      add("width", {"512", "768", "64", "null"}, 40);
      add("height", {"512", "384", "64"}, 40);
      add("sampler_name", {"\"Euler a\""}, 20);
      if (setting.loras)
        add("lora",
            {"[]", "null", R"([{"path":"clay.safetensors","multiplier":0.5}])",
             R"([{"path":"ink/style.safetensors"},{"path":"ink2/style.safetensors","multiplier":-1,"is_high_noise":false}])",
             R"([{"path":"clay.safetensors","is_high_noise":true},7])",
             R"([{"path":"ink2/style.safetensors","multiplier":0.25},{"path":"ink2/style.safetensors"}])"},
            50);
      if (endpoint == kImg2img) {
        m.emplace_back("init_images", '[' + Pick(images.inline_valid) + ']');
        if (caps.image_to_image)
          add("denoising_strength", {"0.3", "0.75", "1", "-1", "0", "null"},
              60);
        else
          add("denoising_strength", {"1", "2"}, 100);
      }
    }
    std::shuffle(m.begin(), m.end(), random);
    return m;
  }

  /// Numbers near each member's bounds.
  std::vector<std::string> Bounds(const std::string& key) {
    std::vector<std::string> out{"-0", "0.5", "9007199254740992", "1e2", "-1"};
    const auto add = [&](std::initializer_list<const char*> values) {
      out.insert(out.end(), values.begin(), values.end());
    };
    if (key == "n" || key == "batch_size")
      add({"0", "1", "10", "11", "1.5"});
    else if (key == "steps")
      add({"1", "2", "100", "101", "2.5"});
    else if (key == "seed")
      add({"9007199254740991", "-9007199254740991", "-9007199254740992",
           "1.5"});
    else if (key == "guidance_scale" || key == "cfg_scale")
      add({"-0.5", "0", "100", "100.5", "1.5"});
    else if (key == "strength" || key == "denoising_strength")
      add({"0.009", "0.01", "1", "1.5", "0.75"});
    else if (key == "width" || key == "height")
      add({"0", "1", "32", "65536", "65537", "95.5", "4096", "100"});
    return out;
  }

  void Mutate(Members& m, const Setting& setting, int endpoint,
              std::string& truncate_at) {
    static const std::vector<std::string> swaps{"1",  "\"x\"", "true", "[]",
                                                "{}", "-1.5",  "\"\"", "null"};
    static const std::vector<std::string> sizes{
        "\"auto\"",      "\"+32x32\"",   "\"-32x32\"",    "\" 32x32\"",
        "\"32x\"",       "\"x32\"",      "\"32x32x32\"",  "\"2147483648x32\"",
        "\"1024X1024\"", "\"0032x064\"", "\"4096x1152\"", "\"512x512\""};
    static const std::vector<std::string> openai_loras{
        "[]",
        "null",
        "{}",
        "[1]",
        R"([{"name":"nope"}])",
        R"([{"name":"ink","scale":10.5}])",
        R"([{"name":"ink","scale":-10}])",
        R"([{"name":"ink","weight":1}])",
        R"([{"name":5}])",
        R"([{"name":"ink"},{"name":"ink"}])",
        R"([{"scale":1}])",
        R"([{"name":"clay","scale":"1"}])"};
    static const std::vector<std::string> sdapi_loras{
        "[]",
        "{}",
        "\"x\"",
        R"([{"path":"nope.safetensors"}])",
        R"([{"path":"style.safetensors"}])",
        R"([{"path":""}])",
        R"([{"path":null}])",
        R"([{"path":1}])",
        R"([{"path":"clay.safetensors","multiplier":6},{"path":"clay.safetensors","multiplier":6}])",
        R"([{"path":"clay.safetensors","multiplier":"x","is_high_noise":true}])",
        R"([{"path":"nope","is_high_noise":true}])",
        R"([{"path":"clay.safetensors","is_high_noise":1}])",
        R"([{"path":"ink/style.safetensors","multiplier":1e308},{"path":"ink/style.safetensors","multiplier":1e308}])",
        R"([{"path":"clay","multiplier":2,"is_high_noise":null}])"};
    const bool openai = endpoint <= kEdits;
    switch (random() % 9) {
      case 0:
        if (!m.empty())
          m.erase(m.begin() + random() % m.size());
        break;
      case 1:
        if (!m.empty())
          m[random() % m.size()].second = "null";
        break;
      case 2:
        if (!m.empty())
          m[random() % m.size()].second = Pick(swaps);
        break;
      case 3: {
        static const std::vector<std::string> openai_keys{
            "n", "seed", "steps", "guidance_scale", "strength"};
        static const std::vector<std::string> sdapi_keys{
            "batch_size",        "seed",  "steps",
            "cfg_scale",         "width", "height",
            "denoising_strength"};
        const auto& key = Pick(openai ? openai_keys : sdapi_keys);
        const auto value = Pick(Bounds(key));
        bool found = false;
        for (auto& [name, text] : m)
          if (name == key)
            text = value, found = true;
        if (!found)
          m.emplace_back(key, value);
        break;
      }
      case 4:
        if (openai)
          m.emplace_back("size", Pick(sizes));
        else
          m.emplace_back(Chance(50) ? "width" : "height",
                         Pick(Bounds("width")));
        break;
      case 5:
        m.emplace_back(openai ? "loras" : "lora",
                       Pick(openai ? openai_loras : sdapi_loras));
        break;
      case 6:
        if (!m.empty()) {
          auto copy = m[random() % m.size()];
          copy.second = Pick(swaps);
          m.push_back(copy);
        }
        break;
      case 7:
        truncate_at = "yes";
        break;
      default: {
        // Another valid value, so mutated bodies are often still accepted.
        const auto fresh = Valid(setting, endpoint);
        const auto& [key, value] = fresh[random() % fresh.size()];
        bool found = false;
        for (auto& [name, text] : m)
          if (name == key)
            text = value, found = true;
        if (!found)
          m.emplace_back(key, value);
        break;
      }
    }
  }
};

void Grid(Harness& harness, Generator& generator, int endpoint) {
  // 80 bodies per JSON endpoint, 60 per image endpoint; 5 variants each.
  const int bodies = endpoint == kEdits || endpoint == kImg2img ? 60 : 80;
  for (int body = 0; body < bodies; ++body) {
    const auto valid = generator.Valid(harness.setting, endpoint);
    for (int variant = 0; variant < 5; ++variant) {
      auto members = valid;
      std::string truncate;
      if (variant > 0)
        generator.Mutate(members, harness.setting, endpoint, truncate);
      std::string text;
      HttpRequest request;
      if (endpoint == kEdits) {
        Members parts;
        const int uploads = 1 + static_cast<int>(generator.random() % 3);
        for (int i = 0; i < uploads; ++i)
          parts.emplace_back(generator.Chance(50) ? "image" : "image[]",
                             generator.Pick(images.valid));
        for (const auto& [name, value] : members)
          parts.emplace_back(name, JsonField(name) ? value : Unquote(value));
        // Form text is bytes; the prompt must reach the runner unchanged.
        for (auto& [name, value] : parts)
          if ((name == "prompt" || name == "user") && generator.Chance(30))
            value = "\xff\xfe caf\xe9";
        std::shuffle(parts.begin(), parts.end(), generator.random);
        text = Form(parts);
      } else {
        text = Json(members);
      }
      if (!truncate.empty())
        text.resize(generator.random() % (text.size() + 1));
      request = endpoint == kEdits ? Post(endpoint, text, FormType())
                                   : Post(endpoint, text);
      harness.Check(
          endpoint, std::move(request),
          "grid " + std::to_string(body) + '.' + std::to_string(variant));
    }
  }
}

void Edges(Harness& harness) {
  const auto json = [&](int endpoint, const std::string& body,
                        const std::string& label) {
    harness.Check(endpoint, Post(endpoint, body), label);
  };
  const auto form = [&](const Members& parts, const std::string& label,
                        const std::string& type = FormType()) {
    harness.Check(kEdits, Post(kEdits, Form(parts), type), label);
  };
  const std::string png = images.valid[0];
  // Methods and content types stay in C++.
  for (int endpoint = 0; endpoint < 4; ++endpoint) {
    auto get = Post(endpoint, R"({"prompt":"a"})");
    get.method = "GET";
    harness.Check(endpoint, get, "GET");
    json(endpoint, "", "empty");
    json(endpoint, "{", "invalid");
    json(endpoint, "[1]", "array");
    json(endpoint, "{\"prompt\":\"\xff\"}", "non-UTF-8 JSON");
    json(endpoint, R"({"prompt":"oom"})", "oom");
    json(endpoint, R"({"prompt":"fail"})", "fail");
  }
  harness.Check(kGenerations,
                Post(kGenerations, R"({"prompt":"a"})", "text/plain"),
                "content type");
  // Inline images.
  for (const auto& image : images.inline_valid)
    json(kGenerations, R"({"prompt":"a","image":)" + image + "}", "inline");
  for (const auto& image : images.inline_invalid) {
    json(kGenerations, R"({"prompt":"a","image":)" + image + "}", "bad inline");
    json(kImg2img, R"({"prompt":"a","init_images":[)" + image + "]}",
         "bad init");
  }
  for (const char* images_member : {"null", "[]", "{}", "\"x\"", "[1,2]"})
    json(kImg2img,
         std::string(R"({"prompt":"a","init_images":)") + images_member + "}",
         "init_images");
  // The frozen handlers refused masks; sdapi_test and the Qwen-Image model
  // test cover inpainting. A null mask stays absent on both.
  json(kImg2img,
       R"({"prompt":"a","mask":null,"denoising_strength":0.5,"init_images":)"
       "[" +
           images.inline_valid[4] + "]}",
       "mask null");
  // Canvases: one given side keeps the init image's aspect ratio.
  for (const auto& image : images.inline_valid)
    for (const char* sides : {"", R"("width":512,)", R"("height":512,)",
                              R"("width":4096,"height":64,)"})
      json(kImg2img,
           std::string(R"({"prompt":"a",)") + sides + R"("init_images":[)" +
               image + "]}",
           "canvas");
  for (const auto& image : images.inline_valid)
    json(kGenerations, R"({"prompt":"a","strength":0.5,"image":)" + image + "}",
         "auto canvas");
  // Multipart.
  const Members base{{"image", png}, {"prompt", "a"}};
  form(base, "base");
  form({{"image", png}, {"prompt", "\xff\xfe"}, {"negative_prompt", "caf\xe9"}},
       "non-UTF-8 prompts");
  form({{"image", png}, {"prompt", "caf\xe9"}, {"quality", "high"}},
       "non-UTF-8 prompt");
  form({{"image", png}, {"prompt", "a"}, {"model", "\xff"}}, "model");
  form({{"image", png}, {"prompt", "a"}, {"size", "32\xffx32"}}, "size");
  form({{"image", png}, {"prompt", "a"}, {"background", "\xff"}}, "background");
  form({{"image", png}, {"prompt", "a"}, {"n", "\xff"}}, "n");
  form({{"image", png}, {"prompt", "a"}, {"\xff", "1"}, {"\xff", "2"}}, "dup");
  form({{"image", png}, {"prompt", "a"}, {"pr\xffompt", "1"}}, "ignored");
  form({{"image", png}, {"prompt", "a"}, {"prompt", "b"}}, "dup prompt");
  form({{"prompt", "a"}}, "no image");
  form({{"image", images.invalid[0]}, {"prompt", "a"}, {"prompt", "a"}},
       "invalid before dup");
  form({{"prompt", "a"}, {"prompt", "a"}, {"image", images.invalid[0]}},
       "dup before invalid");
  for (const auto& image : images.invalid)
    form({{"image", image}, {"prompt", "a"}}, "invalid image");
  for (const auto& image : images.valid)
    for (const char* strength : {"0.5", "1"})
      form({{"image[]", image},
            {"image", images.valid[2]},
            {"prompt", "a"},
            {"strength", strength}},
           "uploads");
  Members ten{{"prompt", "a"}};
  for (int i = 0; i < 10; ++i)
    ten.emplace_back("image", images.valid[1]);
  form(ten, "10 images");
  ten.emplace_back("image", images.valid[1]);
  form(ten, "11 images");
  static const std::string over = LargeForm({}, (20 << 20) + 1);
  static const std::string together =
      LargeForm({{"image", png}}, (20 << 20) - png.size() + 1);
  harness.Check(kEdits, Post(kEdits, over, FormType()), "20 MiB + 1");
  harness.Check(kEdits, Post(kEdits, together, FormType()), "20 MiB together");
  form({{"image", png}, {"prompt", std::string(65536, 'p')}}, "64 KiB");
  form({{"image", png}, {"prompt", std::string(65537, 'p')}}, "64 KiB + 1");
  Members fields{{"image", png}, {"prompt", "a"}};
  for (int i = 0; fields.size() < 32; ++i)
    fields.emplace_back("f" + std::to_string(i), "x");
  form(fields, "32 fields");
  fields.emplace_back("g", "x");
  form(fields, "33 fields");
  form(base, "not a form", "text/plain");
  form(base, "bad boundary", "multipart/form-data; boundary=");
  harness.Check(
      kEdits, Post(kEdits, std::string("--") + kBoundary + "\r\n", FormType()),
      "headers");
  harness.Check(kEdits,
                Post(kEdits,
                     std::string("--") + kBoundary +
                         "\r\nContent-Disposition: form-data; "
                         "name=\"prompt\"\r\n\r\na",
                     FormType()),
                "no closing boundary");
}

}  // namespace

int main() {
  server::Logger::SetLevel(server::LogLevel::kError);
  BuildFixtures();
  const auto start = std::chrono::steady_clock::now();
  for (int index = 0; index < 3; ++index) {
    Harness harness{kSettings[index], index, {}, {}};
    harness.reference.service =
        Service(harness.setting, harness.reference.recorder);
    harness.production.service =
        Service(harness.setting, harness.production.recorder);
    Generator generator;
    for (int endpoint = 0; endpoint < 4; ++endpoint)
      Grid(harness, generator, endpoint);
    Edges(harness);
  }
  const double total =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  int all = 0;
  for (int index = 0; index < 3; ++index) {
    std::printf("%-6s", kSettings[index].name);
    for (int endpoint = 0; endpoint < 4; ++endpoint) {
      all += cases[index][endpoint];
      std::printf("  %s %d/%d", kEndpointNames[endpoint],
                  accepted[index][endpoint], cases[index][endpoint]);
    }
    std::printf("\n");
  }
  std::printf(
      "image_request_test: %d cases, %d differences, %.3f s (reference %.3f "
      "s, Rust %.3f s)\n",
      all, differences, total, seconds[0], seconds[1]);
  return differences == 0 ? 0 : 1;
}

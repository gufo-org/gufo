#include "src/models/qwen_image_21/model.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/models/qwen_image_21/tokenizer.hpp"
#include "src/models/qwen_image_21/weights.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/model_api_test_support.hpp"

int main(int argc, char** argv) {
  using namespace gufo::models::qwen_image_21;
  if (argc > 2)
    return 2;
  if (argc == 2) {
    // Official tokenizers output from the checkpoint pinned in UPSTREAM.md.
    // Optional local-artifact qualification; hosted tests never download
    // weights.
    Tokenizer tokenizer(argv[1]);
    const std::vector<std::pair<std::string, std::vector<std::uint32_t>>> cases{
        {"A red cube on a white table.",
         {32, 2518, 23739, 389, 264, 4158, 1965, 13}},
        {"  cafe\xcc\x81  déjà vu", {220, 51950, 220, 45839, 32514}},
        {"नमस्ते 世界 안녕하세요",
         {60096, 87244, 78368, 30484, 97, 34370, 220, 99489, 95170, 144370,
          91145}},
        {"if x == 123:\n    print(\"hello\")\n\n",
         {333, 856, 621, 220, 16, 17, 18, 510, 262, 1173, 445, 14990, 5130}},
        {"I'm don't they've won't",
         {40, 2776, 1513, 944, 807, 3003, 2765, 944}},
        {"<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|"
         ">",
         {151644, 872, 198, 27, 1805, 16, 29, 151652, 151655, 151653}}};
    for (const auto& [text, expected] : cases)
      assert(tokenizer.Encode(text) == expected);
  }
  const Image image{
      2, 2, {255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 127, 63, 21, 255}};
  // Initial noise must not repeat the noise that generated a reference at the
  // same seed and size. Re-editing the result must also use a new stream.
  assert(InitialNoiseSeed(42, {}) == 42);
  assert(InitialNoiseSeed(0, {}) == 0);
  const std::array references{image};
  const auto edit_seed = InitialNoiseSeed(42, references);
  // Independent hashlib SHA-256 golden, little-endian fields and digest.
  assert(edit_seed == 9781428742393689377ULL);
  assert(InitialNoiseSeed(42, references) == edit_seed);
  assert(InitialNoiseSeed(43, references) != edit_seed);
  auto changed = image;
  changed.rgba[0] ^= 1;
  assert(InitialNoiseSeed(42, std::array{changed}) != edit_seed);
  changed = image;
  changed.rgba[3] ^= 1;
  assert(InitialNoiseSeed(42, std::array{changed}) != edit_seed);
  const auto pair_seed = InitialNoiseSeed(42, std::array{image, changed});
  assert(pair_seed != edit_seed);
  assert(pair_seed != InitialNoiseSeed(42, std::array{changed, image}));
  changed = image;
  changed.width = 1;
  changed.height = 4;
  assert(InitialNoiseSeed(42, std::array{changed}) != edit_seed);
  const auto roundtrip = DecodeImage(EncodePng(image));
  assert(roundtrip.width == image.width && roundtrip.height == image.height);
  assert(roundtrip.rgba == image.rgba);
  assert(InitialNoiseSeed(42, std::array{roundtrip}) == edit_seed);
  Image textured{65, 17, std::vector<std::uint8_t>(65 * 17 * 4)};
  for (std::size_t i = 0; i < textured.rgba.size(); ++i)
    textured.rgba[i] = static_cast<std::uint8_t>((i * 73) ^ (i >> 3));
  const auto textured_roundtrip = DecodeImage(EncodePng(textured));
  assert(textured_roundtrip.width == textured.width &&
         textured_roundtrip.height == textured.height);
  assert(textured_roundtrip.rgba == textured.rgba);
  assert(ResizeImage(image, 2, 2).rgba == image.rgba);
  assert(ResizeImage(image, 4, 4).rgba.size() == 64);
  // Pillow RGBA Lanczos: premultiplication, two uint8 passes, unpremultiply.
  const std::vector<std::uint8_t> resized{
      255, 0, 0, 255, 225, 33,  0,  254, 87,  180, 0,  151, 0,   255, 0,  80,
      255, 0, 0, 196, 215, 37,  1,  186, 103, 131, 6,  167, 63,  238, 10, 141,
      255, 0, 0, 59,  179, 46,  10, 98,  120, 81,  16, 187, 132, 106, 22, 220,
      0,   0, 0, 0,   8,   102, 51, 30,  130, 48,  23, 203, 175, 61,  29, 255};
  assert(ResizeImage(image, 4, 4).rgba == resized);
  const auto schedule = FlowSigmas(40, 4096);
  assert(schedule.size() == 41);
  assert(schedule.front() == 1 && schedule.back() == 0);
  assert(std::abs(schedule[39] - 0.02F) < 1e-6F);
  for (std::size_t i = 1; i < schedule.size(); ++i)
    assert(std::isfinite(schedule[i]) && schedule[i] < schedule[i - 1]);
  // Independent checkpoint metadata, not a call to the native schedule builder.
  const auto turbo_index = gufo::json::parse(R"({"sample_sigmas":
    [1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568]})");
  const auto turbo_scheduler = gufo::json::parse(R"({
    "_class_name":"FlowMatchEulerDiscreteScheduler",
    "base_image_seq_len":256,"max_image_seq_len":8192,
    "base_shift":0.5,"max_shift":0.9,"num_train_timesteps":1000,
    "time_shift_type":"exponential","shift":1.0,"shift_terminal":null,
    "use_dynamic_shifting":false,"invert_sigmas":false,
    "stochastic_sampling":false,"use_beta_sigmas":false,
    "use_exponential_sigmas":false,"use_karras_sigmas":false})");
  const auto turbo = ReadSamplingConfig(turbo_index, turbo_scheduler);
  const std::vector<float> expected_turbo{1,         0.978453F, 0.95418F,
                                          0.926626F, 0.89508F,  0.845148F,
                                          0.704534F, 0.414568F, 0};
  assert(turbo.IsTurbo() && turbo.DefaultSteps() == 8);
  assert(turbo.ResolveSteps(0) == 8 && turbo.ResolveSteps(8) == 8);
  assert(turbo.Sigmas(0, 256) == expected_turbo);
  assert(turbo.Sigmas(8, 8160) == expected_turbo);
  const SamplingConfig base;
  assert(!base.IsTurbo() && base.ResolveSteps(0) == 40);
  assert(base.Sigmas(0, 4096) == schedule);
  auto base_scheduler = turbo_scheduler;
  base_scheduler["use_dynamic_shifting"] = true;
  base_scheduler["shift_terminal"] = 0.02;
  assert(!ReadSamplingConfig(gufo::json::Value::object(), base_scheduler)
              .IsTurbo());
  const auto reject_config = [](const auto& index, const auto& scheduler) {
    bool rejected = false;
    try {
      (void)ReadSamplingConfig(index, scheduler);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    assert(rejected);
  };
  reject_config(turbo_index, base_scheduler);
  reject_config(gufo::json::Value::object(), turbo_scheduler);
  for (const auto* sigmas :
       {"[]", "[1,0.5]", "[1,1,0.9,0.8,0.7,0.6,0.5,0.4]",
        "[1,0.9,0.8,0.7,0.6,0.5,0.4,0]", "[1,0.9,0.8,0.7,0.6,0.5,0.4,1e-100]",
        "[1,0.9,0.8,0.7,0.6,0.5,0.4,\"x\"]"})
    reject_config(
        gufo::json::parse(std::string("{\"sample_sigmas\":") + sigmas + "}"),
        turbo_scheduler);
  for (const int steps : {2, 7, 9, 40, 100}) {
    bool rejected = false;
    try {
      (void)turbo.ResolveSteps(steps);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  ValidateRequest(Request{.prompt = "a red cube", .images = {}});
  // Every recommended Qwen-Image-2.1 size is accepted (#1324).
  for (const auto& [width, height] :
       {std::pair{2048, 2048}, std::pair{2400, 1792}, std::pair{2528, 1696},
        std::pair{2752, 1536}}) {
    ValidateRequest(Request{.prompt = "a red cube",
                            .images = {},
                            .width = width,
                            .height = height});
    ValidateRequest(Request{.prompt = "a red cube",
                            .images = {},
                            .width = height,
                            .height = width});
  }
  for (const auto& invalid :
       {Request{.prompt = "", .images = {}, .width = 31},
        Request{.prompt = "", .images = {}, .steps = 1},
        Request{.prompt = "", .images = {}, .height = 8192},
        Request{.prompt = "", .images = {}, .width = 2432, .height = 1952}}) {
    bool rejected = false;
    try {
      ValidateRequest(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  ValidateRequest(Request{.prompt = "a red cube",
                          .images = {},
                          .loras = {{"style", 0.8F}, {"ink", -10}}});
  for (auto loras : {std::vector<Lora>(17), std::vector<Lora>{{"", 1}},
                     std::vector<Lora>{{"style", 1}, {"style", 0.5F}},
                     std::vector<Lora>{{"style", NAN}},
                     std::vector<Lora>{{"style", INFINITY}},
                     std::vector<Lora>{{"style", 10.5F}}}) {
    for (std::size_t i = 0; loras.size() == 17 && i < loras.size(); ++i)
      loras[i].name = "a" + std::to_string(i);
    bool rejected = false;
    try {
      ValidateRequest(
          Request{.prompt = "a red cube", .images = {}, .loras = loras});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  // Background intent reaches the provider unchanged; only transparent
  // requests receive Qwen-Image's RGBA framing, inside the provider (#974).
  assert(ConditionPrompt("cube", gufo::ext::ImageBackground::kAuto) == "cube");
  assert(ConditionPrompt("cube", gufo::ext::ImageBackground::kOpaque) ==
         "cube");
  assert(ConditionPrompt("cube", gufo::ext::ImageBackground::kTransparent) ==
         "This is an RGBA image with transparency. cube The image has alpha "
         "channel and the background is transparent.");
  static_assert(kCapabilities.edits && kCapabilities.transparent_background);
  const auto qwen_runner = [](auto callback) {
    return std::make_shared<gufo::server::CallbackImageRunner>(
        std::move(callback), kCapabilities);
  };
  int calls = 0;
  gufo::server::ImageService service(
      qwen_runner([&](const Request& request, const CancellationCheck&) {
        ++calls;
        assert(request.prompt == "a red cube");
        assert(request.width == 256 && request.height == 256);
        assert(request.seed == static_cast<std::uint64_t>(calls + 40));
        return Result{.image = image, .metrics = {}};
      }),
      "image-test", {"image-alias"});
  gufo::server::HttpRequest http;
  http.method = "POST";
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  http.body =
      R"({"model":"image-test","prompt":"a red cube","size":"256x256","n":2,"seed":41,"style":"vivid"})";
  // Unknown members such as DALL-E 3's `style` are ignored.
  const auto response = gufo::test::HandleImageRoute(http, service);
  assert(response.status == 200 && calls == 2);
  const auto json = gufo::json::parse(response.body);
  assert(json.find("data")->size() == 2);
  for (const auto body :
       {R"({"prompt":)", R"({"prompt":"a red cube","seed":-1})",
        R"({"prompt":"a red cube","n":1.5})",
        R"({"prompt":"a red cube","n":0})",
        R"({"prompt":"a red cube","output_format":"webp"})",
        R"({"prompt":"a red cube","stream":true})",
        R"({"prompt":"a red cube","size":"256x256junk"})"}) {
    http.body = body;
    assert(gufo::test::HandleImageRoute(http, service).status == 400);
  }
  http.body = R"({"prompt":"a red cube","model":"unknown"})";
  assert(gufo::test::HandleImageRoute(http, service).status == 404);
  // A repeated --served-model-name alias generates an image (#957).
  http.body =
      R"({"prompt":"a red cube","model":"image-alias","size":"256x256","seed":43})";
  const auto aliased = gufo::test::HandleImageRoute(http, service);
  assert(aliased.status == 200 && calls == 3);
  assert(gufo::json::parse(aliased.body).find("data")->size() == 1);
  http.body = R"({"prompt":"a red cube","model":"image-typo"})";
  assert(gufo::test::HandleImageRoute(http, service).status == 404);
  http.path = "/v1/images/edits";
  http.headers = {
      {"Content-Type", "multipart/form-data; boundary=\"boundary\""}};
  const auto png = EncodePng(image);
  http.body =
      "--boundary\r\nContent-Disposition: form-data; name=\"image[]\"; "
      "filename=\"x.png\"\r\n"
      "Content-Type: image/png\r\n\r\n";
  http.body.append(reinterpret_cast<const char*>(png.data()), png.size());
  for (const auto& [name, value] : {std::pair{"model", "image-test"},
                                    {"prompt", "a red cube"},
                                    {"size", "256x256"},
                                    {"seed", "44"}})
    http.body += "\r\n--boundary\r\nContent-Disposition: form-data; name=\"" +
                 std::string(name) + "\"\r\n\r\n" + value;
  http.body += "\r\n--boundary--\r\n";
  assert(gufo::test::HandleImageRoute(http, service).status == 200 &&
         calls == 4);
  http.body.resize(http.body.size() - 8);
  assert(gufo::test::HandleImageRoute(http, service).status == 400);
  int turbo_calls = 0;
  std::vector<Request> turbo_requests;
  gufo::server::ImageService turbo_service(
      qwen_runner([&](const Request& request, const CancellationCheck&) {
        // The runner owns checkpoint defaults and step validation.
        auto resolved = request;
        resolved.steps = turbo.ResolveSteps(request.steps);
        assert(resolved.steps == 8);
        turbo_requests.push_back(std::move(resolved));
        ++turbo_calls;
        return Result{image, {}};
      }),
      "turbo-test");
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  for (const auto* body : {R"({"prompt":"cube","size":"256x256"})",
                           R"({"prompt":"cube","steps":8,"size":"256x256"})"}) {
    http.body = body;
    assert(gufo::test::HandleImageRoute(http, turbo_service).status == 200);
  }
  assert(turbo_calls == 2);
  for (const int steps : {0, 2, 7, 9, 40, 100}) {
    http.body = "{\"prompt\":\"cube\",\"steps\":" + std::to_string(steps) + "}";
    assert(gufo::test::HandleImageRoute(http, turbo_service).status == 400);
  }
  http.path = "/v1/images/edits";
  assert(gufo::test::HandleImageRoute(http, turbo_service).status == 400);
  assert(turbo_calls == 2);
  // Editing shares the ordered-reference path, including RGBA, masks,
  // background controls and independent outputs; only the schedule differs.
  const auto edit_body = [&](const std::vector<Image>& inputs, int steps,
                             const std::string& background, int count) {
    std::string body;
    for (const auto& input : inputs) {
      const auto bytes = EncodePng(input);
      body +=
          "--boundary\r\nContent-Disposition: form-data; "
          "name=\"image[]\"; filename=\"reference.png\"\r\n"
          "Content-Type: image/png\r\n\r\n";
      body.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
      body += "\r\n";
    }
    std::vector<std::pair<std::string, std::string>> fields{
        {"model", "turbo-test"},
        {"prompt", "edit image one using image two"},
        {"size", "256x256"},
        {"seed", "77"},
        {"background", background},
        {"n", std::to_string(count)}};
    if (steps >= 0)
      fields.emplace_back("steps", std::to_string(steps));
    for (const auto& [name, value] : fields)
      body += "--boundary\r\nContent-Disposition: form-data; name=\"" + name +
              "\"\r\n\r\n" + value + "\r\n";
    return body + "--boundary--\r\n";
  };
  http.headers = {{"Content-Type", "multipart/form-data; boundary=boundary"}};
  Image mask{
      2,
      2,
      {255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255}};
  for (const int steps : {-1, 8}) {
    http.body = edit_body({image, mask}, steps, "transparent", 2);
    const auto edited = gufo::test::HandleImageRoute(http, turbo_service);
    assert(edited.status == 200);
    assert(gufo::json::parse(edited.body).find("data")->size() == 2);
    for (std::size_t i = turbo_requests.size() - 2; i < turbo_requests.size();
         ++i) {
      const auto& captured = turbo_requests[i];
      assert(captured.steps == 8 && captured.images.size() == 2);
      assert(captured.images[0].rgba == image.rgba);
      assert(captured.images[1].rgba == mask.rgba);
      assert(captured.seed == 77 + i % 2);
      assert(captured.prompt == "edit image one using image two");
      assert(captured.background == gufo::ext::ImageBackground::kTransparent);
    }
  }
  http.body = edit_body(std::vector<Image>(10, image), 8, "opaque", 1);
  assert(gufo::test::HandleImageRoute(http, turbo_service).status == 200);
  assert(turbo_requests.back().images.size() == 10);
  assert(turbo_requests.back().background ==
         gufo::ext::ImageBackground::kOpaque);
  const auto accepted = turbo_calls;
  for (const int steps : {0, 7, 9, 40}) {
    http.body = edit_body({image}, steps, "auto", 1);
    assert(gufo::test::HandleImageRoute(http, turbo_service).status == 400);
  }
  http.body = edit_body(std::vector<Image>(11, image), 8, "auto", 1);
  assert(gufo::test::HandleImageRoute(http, turbo_service).status == 400);
  http.body = edit_body({}, 8, "auto", 1);
  assert(gufo::test::HandleImageRoute(http, turbo_service).status == 400);
  assert(turbo_calls == accepted);
  // Adapters: registered by name only (a callback runner opens no files).
  std::vector<Lora> seen;
  gufo::server::ImageService adapters(
      qwen_runner([&](const Request& request, const CancellationCheck&) {
        seen = request.loras;
        return Result{.image = image, .metrics = {}};
      }),
      "image-test", {},
      {.files = {{"style", "/nonexistent/style.safetensors"},
                 {"ink", "/x/ink.safetensors"}},
       .defaults = {{"style", 0.8F}}});
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  const auto generate = [&](const std::string& loras) {
    http.body = R"({"prompt":"a red cube","size":"256x256")" +
                (loras.empty() ? "" : ",\"loras\":" + loras) + "}";
    return gufo::test::HandleImageRoute(http, adapters).status;
  };
  const std::vector<Lora> defaults{{"style", 0.8F}};
  const std::vector<Lora> both{{"ink", 0.8F}, {"style", 1}};
  const std::vector<Lora> negative{{"ink", -0.25F}};
  assert(generate("") == 200 && seen == defaults);
  assert(generate("[]") == 200 && seen.empty());
  assert(generate(R"([{"name":"ink","scale":0.8},{"name":"style"}])") == 200 &&
         seen == both);
  seen = {};
  for (const auto& bad : std::vector<std::string>{
           R"([{"name":"unknown"}])", R"([{"name":"ink"},{"name":"ink"}])",
           R"([{"name":"ink","scale":"x"}])", R"([{"name":"ink","path":"/x"}])",
           R"({"name":"ink"})", R"("ink")", R"([{"scale":1}])", R"(["ink"])",
           R"([{"name":"ink","scale":11}])", R"([{"name":"ink","scale":1e40}])",
           R"([{"name":"ink","scale":1e300}])"})
    assert(generate(bad) == 400 && seen.empty());
  // More than 16 distinct registered adapters.
  gufo::server::ImageLoraOptions seventeen;
  std::string many = "[";
  for (int i = 0; i < 17; ++i) {
    const auto name = "a" + std::to_string(i);
    seventeen.files.emplace_back(name, "/x/" + name + ".safetensors");
    many += std::string(i ? "," : "") + R"({"name":")" + name + R"("})";
  }
  gufo::server::ImageService capped(
      qwen_runner([&](const Request&, const CancellationCheck&) {
        return Result{.image = image, .metrics = {}};
      }),
      "image-test", {}, std::move(seventeen));
  http.body = R"({"prompt":"a red cube","loras":)" + many + "]}";
  const auto over = gufo::test::HandleImageRoute(http, capped);
  assert(over.status == 400 &&
         over.body.find("at most 16") != std::string::npos);
  http.body = R"({"prompt":"a red cube","loras":[{"name":"unknown"}]})";
  assert(gufo::test::HandleImageRoute(http, adapters)
             .body.find("unknown LoRA adapter: unknown") != std::string::npos);
  // Multipart edits carry `loras` as a JSON field.
  http.path = "/v1/images/edits";
  http.headers = {
      {"Content-Type", "multipart/form-data; boundary=\"boundary\""}};
  http.body =
      "--boundary\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\n";
  http.body.append(reinterpret_cast<const char*>(png.data()), png.size());
  for (const auto& [name, value] :
       {std::pair{"prompt", "a red cube"},
        {"size", "256x256"},
        {"loras", R"([{"name":"ink","scale":-0.25}])"}})
    http.body += "\r\n--boundary\r\nContent-Disposition: form-data; name=\"" +
                 std::string(name) + "\"\r\n\r\n" + value;
  http.body += "\r\n--boundary--\r\n";
  assert(gufo::test::HandleImageRoute(http, adapters).status == 200 &&
         seen == negative);
  http.method = "GET";
  http.path = "/sdapi/v1/loras";
  http.headers = {};
  http.body.clear();
  const auto listed = gufo::test::HandleImageRoute(http, adapters);
  assert(listed.status == 200);
  const auto list = gufo::json::parse(listed.body);
  assert(list.is_array() && list.size() == 2);
  const auto& style = list.items()[0];
  const auto& ink = list.items()[1];
  assert(style.member_str("name") == "style" &&
         style.member_str("alias") == "style" &&
         style.member_str("path") == "style.safetensors" &&
         style.member_str("display_path") == "style.safetensors");
  assert(ink.member_str("path") == "ink.safetensors");
  assert(style.find("metadata")->is_object());
  // Listed as the shortest float text; `active_scale` uses the same formatting.
  assert(style.find("default_scale")->as_double() == 0.8);
  assert(ink.find("default_scale")->is_null());
  // Only a loaded model merges adapters; a callback runner lists none.
  assert(style.find("active_scale")->is_null() &&
         ink.find("active_scale")->is_null());
  http.method = "POST";
  assert(gufo::test::HandleImageRoute(http, adapters).status == 405);
  // Adapters sharing a file name keep unique selection paths, as in
  // stable-diffusion.cpp, and show their full paths.
  gufo::server::ImageService same_file(
      qwen_runner(
          [&](const Request&, const CancellationCheck&) { return Result{}; }),
      "image-test", {},
      {.files = {{"a", "/x/one/lora.safetensors"},
                 {"b", "/x/two/lora.safetensors"},
                 {"c", "/x/c.safetensors"}},
       .defaults = {}});
  http.method = "GET";
  const auto shared =
      gufo::json::parse(gufo::test::HandleImageRoute(http, same_file).body);
  assert(shared.size() == 3);
  assert(shared.items()[0].member_str("path") == "a/lora.safetensors" &&
         shared.items()[0].member_str("display_path") ==
             "/x/one/lora.safetensors");
  assert(shared.items()[1].member_str("path") == "b/lora.safetensors" &&
         shared.items()[1].member_str("display_path") ==
             "/x/two/lora.safetensors");
  assert(shared.items()[2].member_str("path") == "c.safetensors" &&
         shared.items()[2].member_str("display_path") == "c.safetensors");
  for (const auto& options : std::vector<gufo::server::ImageLoraOptions>{
           {.files = {{"a b", "/x"}}, .defaults = {}},
           {.files = {{"", "/x"}}, .defaults = {}},
           {.files = {{std::string(65, 'a'), "/x"}}, .defaults = {}},
           {.files = {{"a", "/x"}, {"a", "/y"}}, .defaults = {}},
           {.files = {{"a", "/x"}}, .defaults = {{"b", 1}}},
           {.files = {{"a", "/x"}}, .defaults = {{"a", 1}, {"a", 2}}},
           {.files = {{"a", "/x"}}, .defaults = {{"a", 12}}}}) {
    bool rejected = false;
    try {
      gufo::server::ImageService invalid(
          qwen_runner([&](const Request&, const CancellationCheck&) {
            return Result{};
          }),
          "image-test", {}, options);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  // Image to image: the start image binds its own noise stream.
  assert(InitialNoiseSeed(42, {}, &image) != 42);
  assert(InitialNoiseSeed(42, {}, &image) != edit_seed);
  assert(InitialNoiseSeed(42, references, &image) !=
         InitialNoiseSeed(42, {}, &image));
  // Diffusers img2img strength: the last int-truncated steps * strength
  // steps of the requested schedule, at least one.
  assert(StrengthTail(schedule, 1.0) == schedule);
  const auto half = base.DenoiseSigmas(40, 0.5, 4096);
  assert(half.size() == 21 && half.back() == 0);
  assert(std::equal(half.begin(), half.end(), schedule.end() - 21));
  assert(StrengthTail(FlowSigmas(20, 1024), 0.6).size() == 13);
  // 25 * 0.56 is 14.000000000000002 in double; Python's
  // int(25 - 25 * 0.56) skips 10 steps, so 15 run, as in Diffusers.
  assert(StrengthTail(FlowSigmas(25, 1024), 0.56).size() == 16);
  assert(StrengthTail(schedule, 0.01).size() == 2);
  // The fixed Turbo schedule truncates the same way.
  const auto turbo_half = turbo.DenoiseSigmas(0, 0.5, 256);
  assert(turbo_half.size() == 5 &&
         std::equal(turbo_half.begin(), turbo_half.end(),
                    expected_turbo.end() - 5));
  // Few-step LoRA schedules, against Diffusers' FlowMatchEulerDiscreteScheduler
  // with `sigmas` and a null `shift_terminal`: dynamic shifting on, then off.
  const SamplingConfig shifted{
      .sample_sigmas = {},
      .lora = {.sigmas = {1, 0.75F, 0.5F, 0.25F}, .shift = true}};
  assert(shifted.ResolveSteps(0) == 4 && shifted.ResolveSteps(4) == 4);
  for (const auto& [tokens, expected] :
       {std::pair{256, std::vector<float>{1, 0.831824303F, 0.622459352F,
                                          0.354661226F, 0}},
        {4096, {1, 0.85719192F, 0.666755795F, 0.400096297F, 0}},
        {8160, {1, 0.88048172F, 0.710617959F, 0.450110286F, 0}}}) {
    const auto sigmas = shifted.Sigmas(0, tokens);
    assert(sigmas.size() == expected.size());
    for (std::size_t i = 0; i < sigmas.size(); ++i)
      assert(std::abs(sigmas[i] - expected[i]) < 2e-7F);
  }
  const SamplingConfig fixed{.sample_sigmas = {},
                             .lora = {.sigmas = {1, 0.5F}, .shift = false}};
  assert((fixed.Sigmas(2, 4096) == std::vector<float>{1, 0.5F, 0}));
  assert((fixed.DenoiseSigmas(0, 0.5, 4096) == std::vector<float>{0.5F, 0}));
  for (const int steps : {3, 40}) {
    bool rejected = false;
    try {
      (void)fixed.ResolveSteps(steps);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  // An omitted scale is unguided, also with a negative prompt, as the
  // Qwen-Image-2.1 pipeline's `true_cfg_scale` default of 1.
  assert(ResolveGuidance(Request{.prompt = "", .images = {}}) == 1);
  assert(ResolveGuidance(Request{
             .prompt = "", .images = {}, .negative_prompt = "blurry"}) == 1);
  assert(ResolveGuidance(Request{
             .prompt = "", .images = {}, .guidance_scale = 2.5F}) == 2.5F);
  for (const auto& invalid :
       {Request{.prompt = "", .images = {}, .guidance_scale = 101.0F},
        Request{.prompt = "", .images = {}, .guidance_scale = -1.0F},
        Request{.prompt = "", .images = {}, .guidance_scale = NAN},
        Request{.prompt = "", .images = {}, .strength = 0.5},
        Request{.prompt = "", .images = {}, .strength = 0}}) {
    bool rejected = false;
    try {
      ValidateRequest(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  ValidateRequest(Request{
      .prompt = "", .images = {}, .init_image = image, .strength = 0.5});
  static_assert(kCapabilities.guidance && kCapabilities.image_to_image);
  // Inpainting: the mask needs the start image's size, at any strength.
  static_assert(kCapabilities.inpainting);
  const Mask pixel_mask{2, 2, {0, 0, 255, 0}};
  ValidateRequest(Request{
      .prompt = "", .images = {}, .init_image = image, .mask = pixel_mask});
  for (const auto& invalid :
       {Request{.prompt = "", .images = {}, .mask = pixel_mask},
        Request{.prompt = "",
                .images = {},
                .init_image = image,
                .mask = Mask{1, 2, {0, 255}}},
        Request{.prompt = "",
                .images = {},
                .init_image = image,
                .mask = Mask{2, 2, {255}}},
        // Nonzero but never half selected (OpenAI alpha 200): no token.
        Request{.prompt = "",
                .images = {},
                .init_image = image,
                .mask = Mask{2, 2, {55, 55, 55, 55}}},
        Request{.prompt = "",
                .images = {},
                .init_image = image,
                .mask = Mask{2, 2, {0, 0, 0, 0}}}}) {
    bool rejected = false;
    try {
      ValidateRequest(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  // One value per 16 x 16 token, max-pooled after the resize to the output.
  {
    Mask mask{64, 32, std::vector<std::uint8_t>(64 * 32)};
    mask.values[5 * 64 + 40] = 255;   // token (0, 2)
    mask.values[31 * 64 + 63] = 128;  // token (1, 3), at the threshold
    mask.values[20 * 64 + 3] = 127;   // below it
    const auto tokens = TokenMask(mask, 64, 32);
    const std::vector<float> expected{0, 0, 1, 0, 0, 0, 0, 1};
    assert(tokens == expected);
    // A start image at another size resizes its mask with it.
    Mask half{32, 16, std::vector<std::uint8_t>(32 * 16)};
    for (int y = 0; y < 16; ++y)
      for (int x = 16; x < 32; ++x)
        half.values[y * 32 + x] = 255;
    const std::vector<float> right{0, 0, 1, 1, 0, 0, 1, 1};
    assert(TokenMask(half, 64, 32) == right);
    // An invalid output size, or a mask whose selected pixels fall below
    // the threshold after the resize, is refused.
    Mask speck{128, 64, std::vector<std::uint8_t>(128 * 64)};
    speck.values[10 * 128 + 10] = 255;  // a lone pixel averages away at 1/2
    assert(TokenMask(speck, 128, 64)[0] == 1);
    for (const auto& [invalid, width] :
         {std::pair{mask, 72}, std::pair{speck, 64},
          std::pair{Mask{64, 32, std::vector<std::uint8_t>(64 * 32, 127)},
                    64}}) {
      bool rejected = false;
      try {
        (void)TokenMask(invalid, width, width / 2);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      assert(rejected);
    }
  }

  // Flat request fields (#885): the same names on JSON generations and
  // multipart edits, as SDK `extra_body` sends them.
  Request captured;
  gufo::server::ImageService guided(
      qwen_runner([&](const Request& request, const CancellationCheck&) {
        captured = request;
        return Result{.image = image, .metrics = {}};
      }),
      "image-test");
  http.method = "POST";
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  // Defaults stay the unguided full-strength generation.
  http.body = R"({"prompt":"a red cube","size":"256x256","seed":1})";
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(!captured.guidance_scale && captured.negative_prompt.empty() &&
         captured.strength == 1 && !captured.init_image);
  // Unknown members stay ignored, including the earlier nested form.
  http.body =
      R"({"prompt":"a red cube","size":"256x256","negative_prompt":"blurry","guidance_scale":2.5,"cfg_scale":7,"gufo":{"guidance":9}})";
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(captured.guidance_scale == 2.5F &&
         captured.negative_prompt == "blurry");
  http.body = R"({"prompt":"a red cube","negative_prompt":"blurry"})";
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(!captured.guidance_scale && ResolveGuidance(captured) == 1);
  // A base64 start image on generations; size auto keeps its canvas.
  const auto encoded = gufo::core::EncodeBase64(png);
  for (const auto& source :
       {encoded, std::string("data:image/png;base64,") + encoded}) {
    http.body =
        R"({"prompt":"a red cube","strength":0.5,"image":")" + source + R"("})";
    assert(gufo::test::HandleImageRoute(http, guided).status == 200);
    assert(captured.strength == 0.5 && captured.init_image &&
           captured.init_image->rgba == image.rgba && captured.images.empty());
    // A 2x2 start image rounds to the smallest 32-pixel canvas.
    assert(captured.width == 32 && captured.height == 32);
  }
  for (const auto* body :
       {R"({"prompt":"a","guidance_scale":"2"})",
        R"({"prompt":"a","guidance_scale":-1})",
        R"({"prompt":"a","guidance_scale":101})",
        R"({"prompt":"a","negative_prompt":3})",
        R"({"prompt":"a","strength":0.5})", R"({"prompt":"a","strength":0})",
        R"({"prompt":"a","strength":0.5,"image":"https://example.com/x.png"})",
        R"({"prompt":"a","strength":0.5,"image":"not base64"})"}) {
    http.body = body;
    assert(gufo::test::HandleImageRoute(http, guided).status == 400);
  }
  // Multipart: with strength below 1 the first uploaded image is the start
  // image; scalar fields arrive as plain form fields.
  using Fields = std::vector<std::pair<std::string, std::string>>;
  const auto edit_form = [&](int images, const Fields& fields) {
    std::string body;
    for (int i = 0; i < images; ++i) {
      body +=
          "--boundary\r\nContent-Disposition: form-data; name=\"image\"; "
          "filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\n";
      body.append(reinterpret_cast<const char*>(png.data()), png.size());
      body += "\r\n";
    }
    for (const auto& [name, value] : fields)
      body += "--boundary\r\nContent-Disposition: form-data; name=\"" + name +
              "\"\r\n\r\n" + value + "\r\n";
    return body + "--boundary--\r\n";
  };
  http.path = "/v1/images/edits";
  http.headers = {
      {"Content-Type", "multipart/form-data; boundary=\"boundary\""}};
  http.body = edit_form(1, {{"prompt", "a red cube"},
                            {"size", "256x256"},
                            {"strength", "0.5"},
                            {"guidance_scale", "3"},
                            {"negative_prompt", "blurry"},
                            {"style", "vivid"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(captured.strength == 0.5 && captured.init_image &&
         captured.images.empty() && captured.guidance_scale == 3.0F &&
         captured.negative_prompt == "blurry" && captured.width == 256);
  // At full strength the image stays a reference.
  http.body = edit_form(
      1, {{"prompt", "a red cube"}, {"size", "256x256"}, {"strength", "1"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(captured.images.size() == 1 && !captured.init_image);
  // Start image and references together: below full strength the first
  // image starts the denoise, the others stay references, and size auto
  // keeps the start image's canvas.
  http.body = edit_form(
      3, {{"prompt", "a"}, {"strength", "0.6"}, {"negative_prompt", "blurry"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(captured.strength == 0.6 && captured.init_image &&
         captured.images.size() == 2 && captured.width == 32 &&
         captured.height == 32 && captured.negative_prompt == "blurry");
  http.body = edit_form(0, {{"prompt", "a"}, {"strength", "0.5"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 400);
  // An edit mask (OpenAI: transparent repaints) makes the first image the
  // start image at full strength too; the others stay references.
  const auto masked_form = [&](int images,
                               const std::vector<std::uint8_t>& mask,
                               const Fields& fields) {
    std::string part =
        "--boundary\r\nContent-Disposition: form-data; name=\"mask\"; "
        "filename=\"m.png\"\r\nContent-Type: image/png\r\n\r\n";
    part.append(reinterpret_cast<const char*>(mask.data()), mask.size());
    return part + "\r\n" + edit_form(images, fields);
  };
  http.body = masked_form(2, png, {{"prompt", "a"}, {"size", "256x256"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 200);
  assert(captured.strength == 1 && captured.init_image &&
         captured.images.size() == 1 && captured.mask &&
         captured.mask->width == 2 &&
         captured.mask->values == std::vector<std::uint8_t>({0, 127, 255, 0}));
  // Fully opaque, or another size than the start image: refused.
  const auto opaque =
      EncodePng(Image{2, 2, std::vector<std::uint8_t>(16, 255)});
  const auto wide = EncodePng(Image{4, 2, std::vector<std::uint8_t>(32, 0)});
  for (const auto* mask : {&opaque, &wide}) {
    http.body = masked_form(1, *mask, {{"prompt", "a"}});
    assert(gufo::test::HandleImageRoute(http, guided).status == 400);
  }
  http.body = edit_form(1, {{"prompt", "a"}, {"guidance_scale", "x"}});
  assert(gufo::test::HandleImageRoute(http, guided).status == 400);
  // A provider without the capabilities refuses the fields instead of
  // dropping them; one that runs out of device memory answers 503.
  gufo::server::ImageService plain(
      std::make_shared<gufo::server::CallbackImageRunner>(
          [&](const Request&, const CancellationCheck&) {
            return Result{.image = image, .metrics = {}};
          },
          gufo::ext::ImageCapabilities{.edits = true}),
      "image-test");
  http.body = edit_form(1, {{"prompt", "a"}, {"strength", "0.5"}});
  assert(gufo::test::HandleImageRoute(http, plain).status == 400);
  http.body = masked_form(1, png, {{"prompt", "a"}});
  assert(gufo::test::HandleImageRoute(http, plain).status == 400);
  http.path = "/v1/images/generations";
  http.headers = {{"Content-Type", "application/json"}};
  for (const auto* body : {R"({"prompt":"a","negative_prompt":"blurry"})",
                           R"({"prompt":"a","guidance_scale":2})"}) {
    http.body = body;
    assert(gufo::test::HandleImageRoute(http, plain).status == 400);
  }
  http.body = R"({"prompt":"a","guidance_scale":1,"size":"256x256"})";
  assert(gufo::test::HandleImageRoute(http, plain).status == 200);
  gufo::server::ImageService exhausted(
      qwen_runner([&](const Request&, const CancellationCheck&) -> Result {
        throw gufo::ext::ImageResourceError("out of GPU memory");
      }),
      "image-test");
  const auto refused = gufo::test::HandleImageRoute(http, exhausted);
  assert(refused.status == 503 &&
         refused.body.find("insufficient_gpu_memory") != std::string::npos);
  // First-Block Cache configuration validation.
  ValidateStepCache(StepCacheConfig{});
  assert(!StepCacheConfig{}.Enabled());
  ValidateStepCache(StepCacheConfig{.threshold = 0.12F,
                                    .warmup_steps = 1,
                                    .cooldown_steps = 1,
                                    .max_consecutive_skips = 3});
  assert(StepCacheConfig{.threshold = 0.12F}.Enabled());
  for (const auto& invalid :
       {StepCacheConfig{.threshold = -0.01F},
        StepCacheConfig{.threshold = 1.01F}, StepCacheConfig{.threshold = NAN},
        StepCacheConfig{.threshold = INFINITY},
        StepCacheConfig{.threshold = 0.1F, .warmup_steps = 0},
        StepCacheConfig{.threshold = 0.1F, .cooldown_steps = 0},
        StepCacheConfig{.threshold = 0.1F, .max_consecutive_skips = -1},
        StepCacheConfig{.threshold = 0.1F, .max_consecutive_skips = 101}}) {
    bool rejected = false;
    try {
      ValidateStepCache(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  std::cout << "Qwen-Image image and schedule contracts passed\n";
}

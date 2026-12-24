#include "src/serving/api/sdapi.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::server {
namespace {

// Qwen-Image samples the flow-matching schedule with Euler steps; requested
// samplers and schedulers have no equivalent and are ignored.
constexpr const char* kSampler = "Euler";

HttpResponse Reply(int status, const json::Value& body) {
  return {.status = status,
          .reason = status == 200   ? "OK"
                    : status == 400 ? "Bad Request"
                    : status == 404 ? "Not Found"
                    : status == 405 ? "Method Not Allowed"
                    : status == 503 ? "Service Unavailable"
                                    : "Internal Server Error",
          .body = body.dump(),
          .headers = {{"Content-Type", "application/json"}},
          .streaming_body = {},
          .log_details = {}};
}

/// stable-diffusion.cpp's error shape, not A1111's `detail` or the OpenAI
/// envelope.
HttpResponse Error(int status, const std::string& message) {
  auto body = json::Value::object();
  body["error"] = message;
  return Reply(status, body);
}

template<typename T>
std::string Shortest(T value) {
  char text[32];
  return {text, std::to_chars(text, text + sizeof(text), value).ptr};
}

/// A float as the double its shortest text spells, so 0.8F reads 0.8.
double Decimal(float value) {
  const auto text = Shortest(value);
  double decimal = value;
  std::from_chars(text.data(), text.data() + text.size(), decimal);
  return decimal;
}

/// The field, or null when absent; A1111 clients send null for "default".
const json::Value* Field(const json::Value& body, const char* name) {
  const auto* value = body.find(name);
  return value && !value->is_null() ? value : nullptr;
}

/// stable-diffusion.cpp's `prepare_info_field`: an A1111 `info` object.
/// Values a request left to the model come from the runner's metrics, or are
/// null when it does not report them (`cfg_scale`; `steps` below full
/// strength).
std::string Info(const ext::ImageRequest& request, bool img2img,
                 const std::vector<GeneratedImage>& images,
                 const std::string& model) {
  const auto applied = request.guidance_scale
                           ? request.guidance_scale
                           : images.front().metrics.guidance_scale;
  json::Value cfg_scale = nullptr;
  if (applied)
    cfg_scale = Decimal(*applied);
  json::Value steps = nullptr;
  if (request.steps != 0)
    steps = request.steps;
  else if (request.strength == 1 && !images.empty())
    steps = images.front().metrics.steps;
  auto info = json::Value::object();
  info["prompt"] = request.prompt;
  info["negative_prompt"] = request.negative_prompt;
  info["seed"] = images.front().seed;
  info["cfg_scale"] = cfg_scale;
  info["width"] = request.width;
  info["height"] = request.height;
  info["steps"] = steps;
  info["sampler_name"] = kSampler;
  info["version"] = "gufo";
  if (img2img)
    info["denoising_strength"] = request.strength;
  auto infotexts = json::Value::array(), prompts = json::Value::array(),
       negatives = json::Value::array(), seeds = json::Value::array(),
       details = json::Value::array();
  for (const auto& image : images) {
    std::ostringstream text;
    text << request.prompt << '\n';
    if (!request.negative_prompt.empty())
      text << "Negative prompt: " << request.negative_prompt << '\n';
    if (!steps.is_null())
      text << "Steps: " << steps.as_double() << ", ";
    text << "Sampler: " << kSampler << ", ";
    if (!cfg_scale.is_null())
      text << "CFG scale: " << Shortest(*applied) << ", ";
    text << "Seed: " << image.seed << ", Size: " << request.width << 'x'
         << request.height << ", Model: " << model;
    if (img2img)
      text << ", Denoising strength: " << Shortest(request.strength);
    text << ", Version: gufo";
    infotexts.push_back(text.str());
    prompts.push_back(request.prompt);
    negatives.push_back(request.negative_prompt);
    seeds.push_back(image.seed);
    auto detail = json::Value::object();
    detail["seed"] = image.seed;
    detail["steps_run"] = image.metrics.steps;
    auto loras = json::Value::array();
    for (const auto& lora : request.loras) {
      auto item = json::Value::object();
      item["name"] = lora.name;
      item["multiplier"] = Decimal(lora.scale);
      loras.push_back(std::move(item));
    }
    detail["loras"] = std::move(loras);
    detail["total_ms"] = image.metrics.total_ms;
    details.push_back(std::move(detail));
  }
  info["infotexts"] = std::move(infotexts);
  info["all_prompts"] = std::move(prompts);
  info["all_negative_prompts"] = std::move(negatives);
  info["all_seeds"] = std::move(seeds);
  info["generation_info"] = std::move(details);
  return info.dump();
}

HttpResponse Generate(const HttpRequest& request, ImageService& service,
                      bool img2img) {
  try {
    // The Rust decoder (src/protocol/image_request) checks the body as
    // stable-diffusion.cpp's `build_sdapi_img_gen_request` does, with the
    // image service's defaults instead of A1111's processing defaults.
    auto decoded = DecodeImageRequest(
        img2img ? GUFO_IMAGE_API_IMG2IMG : GUFO_IMAGE_API_TXT2IMG, request,
        service);
    if (const auto* rejection = std::get_if<ImageRequestRejection>(&decoded))
      return Error(rejection->status, rejection->message);
    auto& [generation, count] = std::get<DecodedImageRequest>(decoded);
    ValidateImageRequest(generation);
    service.Validate(generation);
    const auto images =
        GenerateImages(service, generation, count, request.request_id,
                       img2img ? "img2img" : "txt2img", request.is_cancelled);
    auto out = json::Value::object();
    auto encoded = json::Value::array();
    for (const auto& image : images)
      encoded.push_back(core::EncodeBase64(image.png));
    // Not a mistake: A1111 sends `info` as a JSON string.
    auto info = Info(generation, img2img, images, service.model_id());
    out["images"] = std::move(encoded);
    out["parameters"] = json::parse(request.body);
    out["info"] = std::move(info);
    return Reply(200, out);
  } catch (const std::invalid_argument& error) {
    return Error(400, error.what());
  } catch (const ext::ImageResourceError& error) {
    return Error(503, error.what());
  } catch (const ImageDeviceLostError& error) {
    // This error shape has no code, so `status` tells the loss from a request
    // that does not fit, as it does in the answer of /health.
    auto body = json::Value::object();
    body["status"] = "device_lost";
    body["error"] = error.what();
    return Reply(503, body);
  } catch (const std::exception& error) {
    return Error(500, error.what());
  }
}

json::Value Named(const char* name) {
  auto item = json::Value::object();
  item["name"] = name;
  return item;
}

HttpResponse Options(const HttpRequest& request, const ImageService& service) {
  if (request.method == "POST") {
    // Clients select the loaded checkpoint here; other settings are fixed.
    json::Value body;
    try {
      body = json::parse(request.body);
    } catch (const std::exception& error) {
      return Error(400, std::string("invalid JSON: ") + error.what());
    }
    if (!body.is_object())
      return Error(400, "request body must be a JSON object");
    if (const auto* model = Field(body, "sd_model_checkpoint");
        model && (!model->is_string() || !service.serves_model(model->str())))
      return Error(400, "sd_model_checkpoint must name the loaded model " +
                            service.model_id());
    return Reply(200, nullptr);
  }
  auto body = json::Value::object();
  body["samples_format"] = "png";
  body["sd_model_checkpoint"] = service.model_id();
  return Reply(200, body);
}

HttpResponse Progress(const ImageService& service) {
  // No previews or step progress: the job count shows whether generation is
  // running, so clients that wait for an idle server do not wait forever.
  auto state = json::Value::object();
  state["skipped"] = false;
  state["interrupted"] = false;
  state["job"] = "";
  state["job_count"] = service.pending();
  state["job_no"] = 0;
  state["job_timestamp"] = "0";
  state["sampling_step"] = 0;
  state["sampling_steps"] = 0;
  auto body = json::Value::object();
  body["progress"] = 0.0;
  body["eta_relative"] = 0.0;
  body["state"] = std::move(state);
  body["current_image"] = nullptr;
  body["textinfo"] = nullptr;
  return Reply(200, body);
}

}  // namespace

bool IsSdapiPath(std::string_view path) {
  return path.starts_with("/sdapi/v1/");
}

HttpResponse HandleSdapiRequest(const HttpRequest& request,
                                ImageService& service) {
  const std::string_view route =
      std::string_view(request.path)
          .substr(std::string_view("/sdapi/v1/").size());
  const bool get = request.method == "GET";
  const bool post = request.method == "POST";
  if (route == "txt2img" || route == "img2img")
    return post ? Generate(request, service, route == "img2img")
                : Error(405,
                        "/sdapi/v1/" + std::string(route) + " requires POST");
  if (route == "options")
    return get || post ? Options(request, service)
                       : Error(405, "/sdapi/v1/options requires GET or POST");
  if (route == "loras")
    return HandleImageLorasRequest(request, service);
  constexpr std::string_view kReadRoutes[] = {"sd-models",
                                              "samplers",
                                              "schedulers",
                                              "upscalers",
                                              "latent-upscale-modes",
                                              "progress"};
  if (std::ranges::find(kReadRoutes, route) == std::end(kReadRoutes))
    return Error(404, "no sdapi route for " + request.path);
  if (!get)
    return Error(405, request.path + " requires GET");
  if (route == "sd-models") {
    auto model = json::Value::object();
    model["title"] = service.model_id();
    model["model_name"] = service.model_id();
    model["filename"] = service.model_id();
    model["hash"] = nullptr;
    model["sha256"] = nullptr;
    model["config"] = nullptr;
    auto body = json::Value::array();
    body.push_back(std::move(model));
    return Reply(200, body);
  }
  if (route == "samplers") {
    auto sampler = Named(kSampler);
    auto aliases = json::Value::array();
    aliases.push_back("euler");
    aliases.push_back("k_euler");
    sampler["aliases"] = std::move(aliases);
    sampler["options"] = json::Value::object();
    auto body = json::Value::array();
    body.push_back(std::move(sampler));
    return Reply(200, body);
  }
  if (route == "schedulers") {
    auto scheduler = Named("default");
    scheduler["label"] = "Default";
    auto body = json::Value::array();
    body.push_back(std::move(scheduler));
    return Reply(200, body);
  }
  if (route == "upscalers") {
    // Highres fix is unsupported; "None" is the only choice.
    auto none = Named("None");
    none["model_name"] = nullptr;
    none["model_path"] = nullptr;
    none["model_url"] = nullptr;
    none["scale"] = 4;
    auto body = json::Value::array();
    body.push_back(std::move(none));
    return Reply(200, body);
  }
  if (route == "latent-upscale-modes")
    return Reply(200, json::Value::array());
  return Progress(service);
}

HttpResponse HandleImageLorasRequest(const HttpRequest& request,
                                     const ImageService& service) {
  if (request.method != "GET")
    return Error(405, "/sdapi/v1/loras requires GET");
  const auto active = service.ActiveLoras();
  const auto scale = [](const std::vector<ext::ImageLora>& loras,
                        const std::string& name) -> json::Value {
    for (const auto& lora : loras)
      if (lora.name == name)
        return Decimal(lora.scale);
    return nullptr;
  };
  auto body = json::Value::array();
  const auto listings = service.LoraListings();
  for (std::size_t i = 0; i < listings.size(); ++i) {
    const auto& name = service.loras().files[i].first;
    const auto& info = service.lora_info(name);
    auto metadata = json::Value::object();
    metadata["format"] = info.format;
    metadata["targets"] = info.targets;
    metadata["rank"] =
        std::to_string(info.min_rank) + '-' + std::to_string(info.max_rank);
    auto item = json::Value::object();
    item["name"] = name;
    item["alias"] = name;
    item["path"] = listings[i].path;
    item["display_path"] = listings[i].display_path;
    item["metadata"] = std::move(metadata);
    item["default_scale"] = scale(service.loras().defaults, name);
    item["active_scale"] = scale(active, name);
    body.push_back(std::move(item));
  }
  return Reply(200, body);
}

}  // namespace gufo::server

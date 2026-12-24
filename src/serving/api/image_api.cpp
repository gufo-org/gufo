#include "src/serving/api/image_api.hpp"

#include <ctime>
#include <stdexcept>
#include <variant>

#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::server {
namespace {

HttpResponse Error(int status, const std::string& message,
                   const std::string& code) {
  auto body = json::Value::object();
  auto error = json::Value::object();
  error["message"] = message;
  error["type"] = status < 500 ? "invalid_request_error" : "server_error";
  error["code"] = code;
  error["param"] = nullptr;
  body["error"] = std::move(error);
  return {.status = status,
          .reason = status == 400   ? "Bad Request"
                    : status == 404 ? "Not Found"
                    : status == 503 ? "Service Unavailable"
                                    : "Internal Server Error",
          .body = body.dump(),
          .headers = {{"Content-Type", "application/json"}}};
}

}  // namespace

HttpResponse HandleImageApiRequest(const HttpRequest& request,
                                   ImageService& service) {
  if (request.method != "POST")
    return Error(400, "image endpoints require POST", "invalid_method");
  try {
    const bool edit = request.path == "/v1/images/edits";
    // Reject before decoding uploads when the model cannot edit at all.
    if (edit && !service.capabilities().edits)
      throw std::invalid_argument("model " + service.model_id() +
                                  " does not support image edits");
    if (!edit &&
        !request.header("content-type").starts_with("application/json"))
      throw std::invalid_argument("image generations require application/json");
    // The Rust decoder (src/protocol/image_request) checks the body and loads
    // its images; exceptions from image decoding keep this handler's mapping.
    auto decoded = DecodeImageRequest(
        edit ? GUFO_IMAGE_API_EDIT : GUFO_IMAGE_API_GENERATION, request,
        service);
    if (const auto* rejection = std::get_if<ImageRequestRejection>(&decoded))
      return Error(
          rejection->status, rejection->message,
          rejection->status == 404 ? "model_not_found" : "invalid_request");
    auto& [generation, count] = std::get<DecodedImageRequest>(decoded);
    ValidateImageRequest(generation);
    service.Validate(generation);
    auto body = json::Value::object();
    body["created"] = static_cast<double>(std::time(nullptr));
    auto data = json::Value::array();
    const auto images =
        GenerateImages(service, generation, count, request.request_id,
                       edit ? "edit" : "generate", request.is_cancelled);
    // The request's images can be far larger than the response.
    generation = {};
    for (const auto& image : images) {
      auto item = json::Value::object();
      item["b64_json"] = core::EncodeBase64(image.png);
      data.push_back(std::move(item));
    }
    body["data"] = std::move(data);
    return {.status = 200,
            .reason = "OK",
            .body = body.dump(),
            .headers = {{"Content-Type", "application/json"}}};
  } catch (const std::invalid_argument& error) {
    return Error(400, error.what(), "invalid_request");
  } catch (const ext::ImageResourceError& error) {
    return Error(503, error.what(), "insufficient_gpu_memory");
  } catch (const ImageDeviceLostError& error) {
    return Error(503, error.what(), "device_lost");
  } catch (const std::exception& error) {
    return Error(500, error.what(), "image_generation_failed");
  }
}

}  // namespace gufo::server

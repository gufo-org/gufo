#pragma once

// Experimental `object_generation` capability: 3D objects from an image or
// text. Reach it through `gufo/ext/experimental/object_generation.hpp`; it
// may change without an extension API record until it is promoted.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/ext/image.hpp"
#include "src/ext/media_support.hpp"

namespace gufo::ext::experimental {

/// Command whose manifest options reach `ObjectGenerationRunnerOptions`.
inline constexpr std::string_view kObjectGenerationServeCommand =
    "serve object-generation";

/// Request fields a runner accepts; the host answers HTTP 400 for the rest.
struct ObjectGenerationCapabilities {
  MediaSupport prompt{MediaSupport::kUnsupported};
  MediaSupport image{MediaSupport::kRequired};
  bool seed{true};
  bool steps{false};
  bool guidance{false};
  /// Output formats the runner writes, for example "glb" (glTF binary). The
  /// first is the default.
  std::vector<std::string> formats{"glb"};
  MediaRequestOptions request_options;
};

struct ObjectGenerationRequest {
  std::string prompt;
  std::optional<ImageBuffer> image;
  std::optional<std::uint64_t> seed;
  std::optional<int> steps;
  std::optional<float> guidance;
  /// One of `ObjectGenerationCapabilities::formats`.
  std::string format{"glb"};
  ParsedOptions options;
};

struct ObjectGenerationResult {
  /// The encoded object in the requested format.
  std::vector<std::uint8_t> data;
  std::optional<std::uint64_t> seed;
  /// JSON object of provider timings and counters.
  std::string telemetry_json;
};

/// Abstract capability runner for 3D object generation models.
class ObjectGenerationRunner {
public:
  virtual ~ObjectGenerationRunner() = default;

  /// A cancelled generation fails with an error and no partial result.
  [[nodiscard]] virtual bool Generate(const ObjectGenerationRequest& request,
                                      const CancellationCheck& is_cancelled,
                                      const MediaProgress& progress,
                                      ObjectGenerationResult* result,
                                      std::string* error) = 0;
  [[nodiscard]] virtual ObjectGenerationCapabilities Capabilities() const = 0;
  /// Provider-specific checks after the capability check; false answers 400.
  [[nodiscard]] virtual bool ValidateRequest(
      const ObjectGenerationRequest& request, std::string* field,
      std::string* error) const {
    (void)request;
    (void)field;
    (void)error;
    return true;
  }
  [[nodiscard]] virtual std::string ModelId() const { return {}; }
  [[nodiscard]] virtual bool DeviceLost() const { return false; }
};

struct ObjectGenerationRunnerOptions {
  std::string model_root;
  ParsedOptions options;
};

using ObjectGenerationProbe = bool (*)(std::string_view model_root);
using ObjectGenerationArtifactResolver = bool (*)(std::string_view model_root,
                                                  std::string* error);
using ObjectGenerationRunnerFactory =
    std::unique_ptr<ObjectGenerationRunner> (*)(
        const ObjectGenerationRunnerOptions& options, std::string* error);

struct ObjectGenerationProvider {
  std::string id;
  ObjectGenerationProbe probe = nullptr;
  ObjectGenerationArtifactResolver resolve = nullptr;
  ObjectGenerationRunnerFactory create = nullptr;
};

/// A later registration with the same ID replaces the earlier one.
void RegisterObjectGenerationProvider(ObjectGenerationProvider provider);
const ObjectGenerationProvider* FindObjectGenerationProvider(
    std::string_view id);
const ObjectGenerationProvider* ProbeObjectGenerationProvider(
    std::string_view model_root);

}  // namespace gufo::ext::experimental

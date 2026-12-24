#include "src/serving/media/media_service/cpp/media_description.hpp"

#include <string_view>
#include <utility>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::server {

namespace experimental = ext::experimental;
using experimental::MediaSupport;

namespace {

std::string_view SupportName(MediaSupport support) {
  return support == MediaSupport::kRequired ? "required" : "optional";
}

void AddField(json::Value& fields, std::string_view name,
              MediaSupport support) {
  if (support != MediaSupport::kUnsupported)
    fields[std::string(name)] = std::string(SupportName(support));
}

void AddFlag(json::Value& fields, std::string_view name, bool accepted) {
  if (accepted)
    fields[std::string(name)] = "optional";
}

json::Value OptionsJson(const experimental::MediaRequestOptions& options) {
  auto list = json::Value::array();
  for (const auto& option : options) {
    auto item = json::Value::object();
    item["name"] = option.name;
    switch (option.type) {
      case ext::OptionType::kBoolean:
        item["type"] = "boolean";
        break;
      case ext::OptionType::kInteger:
        item["type"] = "integer";
        break;
      case ext::OptionType::kNumber:
        item["type"] = "number";
        break;
      case ext::OptionType::kString:
      case ext::OptionType::kPath:
        item["type"] = "string";
        break;
    }
    item["help"] = option.help;
    list.push_back(std::move(item));
  }
  return list;
}

}  // namespace

std::string MediaDescription(const experimental::AudioGenerationCapabilities& c,
                             std::uint32_t sample_rate,
                             std::uint32_t channels) {
  auto gufo = json::Value::object();
  gufo["experimental"] = true;
  auto routes = json::Value::array();
  auto fields = json::Value::object();
  if (c.music)
    routes.push_back("/v1/audio/music");
  if (c.sound_effects)
    routes.push_back("/v1/audio/sound-effects");
  AddField(fields, "prompt", c.prompt);
  AddField(fields, "negative_prompt", c.negative_prompt);
  AddField(fields, "lyrics", c.lyrics);
  for (const auto name : {"bpm", "key", "beats_per_bar"})
    AddField(fields, name, c.tempo_key_meter);
  AddField(fields, "language", c.language);
  AddField(fields, "reference_audio", c.reference_audio);
  AddField(fields, "video", c.video);
  AddField(fields, "video_id", c.video);
  AddField(fields, "image", c.image);
  AddField(fields, "score", c.score);
  AddField(fields, "score_format", c.score);
  AddFlag(fields, "plan_only", c.plan_only);
  AddFlag(fields, "guidance", c.guidance);
  AddFlag(fields, "steps", c.steps);
  AddFlag(fields, "seed", c.seed);
  if (c.duration != experimental::AudioDurationControl::kNone)
    fields["duration"] =
        c.duration == experimental::AudioDurationControl::kExact ? "required"
                                                                 : "optional";
  fields["response_format"] = "optional";
  gufo["duration"] =
      c.duration == experimental::AudioDurationControl::kExact     ? "exact"
      : c.duration == experimental::AudioDurationControl::kMaximum ? "maximum"
                                                                   : "none";
  if (c.max_seconds > 0.0)
    gufo["max_seconds"] = c.max_seconds;
  auto formats = json::Value::array();
  for (const auto& format : c.score_formats)
    formats.push_back(format);
  gufo["score_formats"] = std::move(formats);
  gufo["score_output"] = c.score_output;
  gufo["sample_rate"] = static_cast<double>(sample_rate);
  gufo["channels"] = static_cast<double>(channels);
  gufo["options"] = OptionsJson(c.request_options);
  gufo["routes"] = std::move(routes);
  gufo["fields"] = std::move(fields);
  return gufo.dump();
}

std::string MediaDescription(
    const experimental::FramePostprocessCapabilities& c) {
  auto gufo = json::Value::object();
  gufo["experimental"] = true;
  auto routes = json::Value::array();
  auto fields = json::Value::object();
  if (!c.upscale_factors.empty()) {
    routes.push_back("/v1/images/upscale");
    routes.push_back("/v1/videos/upscale");
    fields["scale"] = "optional";
  }
  if (c.interpolate) {
    routes.push_back("/v1/videos/interpolate");
    fields["fps"] = "optional";
    fields["multiplier"] = "optional";
  }
  fields["image"] = "optional";
  fields["video"] = "optional";
  fields["video_id"] = "optional";
  auto scales = json::Value::array();
  for (const int factor : c.upscale_factors)
    scales.push_back(factor);
  gufo["scales"] = std::move(scales);
  if (c.max_input_width > 0)
    gufo["max_input_width"] = c.max_input_width;
  if (c.max_input_height > 0)
    gufo["max_input_height"] = c.max_input_height;
  gufo["options"] = OptionsJson(c.request_options);
  gufo["routes"] = std::move(routes);
  gufo["fields"] = std::move(fields);
  return gufo.dump();
}

std::string MediaDescription(
    const experimental::ObjectGenerationCapabilities& c) {
  auto gufo = json::Value::object();
  gufo["experimental"] = true;
  auto routes = json::Value::array();
  auto fields = json::Value::object();
  routes.push_back("/v1/3d/generations");
  AddField(fields, "prompt", c.prompt);
  AddField(fields, "image", c.image);
  AddFlag(fields, "seed", c.seed);
  AddFlag(fields, "steps", c.steps);
  AddFlag(fields, "guidance", c.guidance);
  fields["response_format"] = "optional";
  auto formats = json::Value::array();
  for (const auto& format : c.formats)
    formats.push_back(format);
  gufo["formats"] = std::move(formats);
  gufo["options"] = OptionsJson(c.request_options);
  gufo["routes"] = std::move(routes);
  gufo["fields"] = std::move(fields);
  return gufo.dump();
}

}  // namespace gufo::server

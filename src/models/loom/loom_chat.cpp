#include "loom_chat.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <limits>
#include <optional>

namespace gufo::loom {

// ------------------------------------------------------- chat requests ---

const char* RoleName(ext::ChatRole role) {
  switch (role) {
    case ext::ChatRole::kSystem:
    case ext::ChatRole::kDeveloper:
      return "system";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

json::Value ParseOr(const std::string& text, json::Value fallback) {
  try {
    return json::parse(text);
  } catch (const std::exception&) {
    return fallback;
  }
}

std::string Base64(std::span<const std::uint8_t> bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::uint32_t n = (bytes[i] << 16) |
                            (i + 1 < bytes.size() ? bytes[i + 1] << 8 : 0) |
                            (i + 2 < bytes.size() ? bytes[i + 2] : 0);
    out += kAlphabet[(n >> 18) & 63];
    out += kAlphabet[(n >> 12) & 63];
    out += i + 1 < bytes.size() ? kAlphabet[(n >> 6) & 63] : '=';
    out += i + 2 < bytes.size() ? kAlphabet[n & 63] : '=';
  }
  return out;
}

std::string_view MediaType(std::span<const std::uint8_t> bytes) {
  if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P')
    return "image/png";
  if (bytes.size() >= 12 && bytes[0] == 'R' && bytes[8] == 'W')
    return "image/webp";
  return "image/jpeg";
}

// Text and images in order, as OpenAI content parts with data URLs.
json::Value ContentParts(const ext::ChatMessage& message) {
  json::Value parts = json::Value::array();
  std::size_t at = 0;
  const auto text = [&](std::size_t end) {
    if (end > at) {
      json::Value part = json::Value::object();
      part["type"] = "text";
      part["text"] = message.content.substr(at, end - at);
      parts.push_back(std::move(part));
    }
    at = end;
  };
  for (const auto& image : message.images) {
    text(std::min(image.offset, message.content.size()));
    const std::span<const std::uint8_t> bytes(*image.bytes);
    json::Value url = json::Value::object();
    url["url"] =
        "data:" + std::string(MediaType(bytes)) + ";base64," + Base64(bytes);
    if (image.detail == ext::ChatMessage::ImageDetail::kLow)
      url["detail"] = "low";
    json::Value part = json::Value::object();
    part["type"] = "image_url";
    part["image_url"] = std::move(url);
    parts.push_back(std::move(part));
  }
  text(message.content.size());
  return parts;
}

namespace {
constexpr std::array<const char*, 6> kEfforts = {"minimal", "low",   "medium",
                                                 "high",    "xhigh", "max"};
}  // namespace

ReasoningOptions PackageReasoning(const json::Value& chat,
                                  ReasoningOptions reasoning) {
  const auto* levels = chat.find("reasoning_instructions");
  if (levels == nullptr || !levels->is_object())
    return reasoning;
  const auto declared = [&](std::size_t level) {
    if (levels->find(kEfforts[level]) != nullptr)
      return true;
    // Levels that turn thinking off are the package's own too.
    const auto* off = chat.find("thinking_off_efforts");
    if (off != nullptr && off->is_array())
      for (const auto& name : off->items())
        if (name.str() == kEfforts[level])
          return true;
    return false;
  };
  std::size_t wanted = 0;
  if (reasoning.enabled == false) {
    if (chat.member_str("thinking", "") != "always")
      return reasoning;
  } else if (reasoning.effort) {
    wanted = static_cast<std::size_t>(*reasoning.effort);
  } else {
    return reasoning;
  }
  std::optional<std::size_t> level;
  for (std::size_t i = wanted; i < kEfforts.size() && !level; ++i)
    if (declared(i))
      level = i;
  for (std::size_t i = wanted; i-- > 0 && !level;)
    if (declared(i))
      level = i;
  if (level) {
    reasoning.effort = static_cast<ReasoningEffort>(*level);
    // "Off" became an effort. A request that turns thinking on keeps saying
    // so: a package may not think by default.
    if (reasoning.enabled == false)
      reasoning.enabled.reset();
  }
  return reasoning;
}

// The OpenAI chat body the package's chat program renders.
std::string ChatBody(const std::string& model, const ext::ChatRequest& request,
                     bool with_effort, const json::Value* chat) {
  const ReasoningOptions reasoning =
      chat != nullptr ? PackageReasoning(*chat, request.reasoning)
                      : request.reasoning;
  json::Value body = json::Value::object();
  body["model"] = model;
  json::Value messages = json::Value::array();
  for (const auto& message : request.messages) {
    // A system message the host added only for its own instructions, which the
    // package's template replaces: sent empty, it would still be rendered. To
    // a client's own message the host appends them after a blank line; an empty
    // one stays, as it turns off a package's default system prompt.
    if (message.role == ext::ChatRole::kSystem && message.content.empty() &&
        message.images.empty() && !message.framing_suffix.empty() &&
        !message.framing_suffix.starts_with("\n\n"))
      continue;
    json::Value out = json::Value::object();
    out["role"] = RoleName(message.role);
    out["content"] = message.images.empty() ? json::Value(message.content)
                                            : ContentParts(message);
    if (message.role == ext::ChatRole::kAssistant) {
      if (!message.thought.empty())
        out["reasoning_content"] = message.thought;
      if (!message.tool_calls.empty()) {
        json::Value calls = json::Value::array();
        for (const auto& call : message.tool_calls) {
          json::Value arguments = json::Value::object();
          for (const auto& argument : call.arguments)
            arguments[argument.name] =
                argument.is_string
                    ? json::Value(argument.value)
                    : ParseOr(argument.value, json::Value(argument.value));
          json::Value function = json::Value::object();
          function["name"] = call.name;
          function["arguments"] = arguments.dump();
          json::Value entry = json::Value::object();
          entry["id"] = call.id;
          entry["type"] = "function";
          entry["function"] = std::move(function);
          calls.push_back(std::move(entry));
        }
        out["tool_calls"] = std::move(calls);
      }
    }
    if (message.role == ext::ChatRole::kTool && !message.tool_call_id.empty())
      out["tool_call_id"] = message.tool_call_id;
    messages.push_back(std::move(out));
  }
  body["messages"] = std::move(messages);
  // tool_choice "none" renders no tools, as Gufo's own runners do: the
  // packages' chat programs (checked on hrx-system v0.3.0 packages) render
  // the tools whatever tool_choice says, so the model would still call them.
  if (!request.tools.empty() &&
      request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
    json::Value tools = json::Value::array();
    for (const auto& tool : request.tools) {
      auto definition = ParseOr(tool.definition_json, json::Value());
      if (!definition.is_object()) {
        json::Value function = json::Value::object();
        function["name"] = tool.name;
        if (!tool.description.empty())
          function["description"] = tool.description;
        function["parameters"] =
            ParseOr(tool.parameters_json, json::Value::object());
        definition = json::Value::object();
        definition["type"] = "function";
        definition["function"] = std::move(function);
      }
      // "strict" is Gufo's to enforce (the host grammar over the returned
      // logits). Chat programs of hrx-system v0.1.0 packages refused
      // strict=true outright ("strict constrained tool sampling is not
      // implemented"); v0.3.0 ones accept and ignore it. It is sent off so
      // that older packages render too.
      if (definition.is_object() && definition.contains("function") &&
          definition["function"].is_object() &&
          definition["function"].contains("strict"))
        definition["function"]["strict"] = false;
      tools.push_back(std::move(definition));
    }
    body["tools"] = std::move(tools);
    // Required and named tool calls are enforced on the host (the grammar over
    // the returned logits). Chat programs of hrx-system v0.1.0 packages accept
    // only "auto" and "none" for tool_choice, and v0.3.0 ones render every
    // value as "auto", so it is left at the default.
  }
  json::Value kwargs = json::Value::object();
  if (reasoning.enabled.has_value())
    kwargs["enable_thinking"] = *reasoning.enabled;
  // Whether earlier turns keep their reasoning is the template's to honor.
  if (reasoning.preserve_thinking.has_value())
    kwargs["preserve_thinking"] = *reasoning.preserve_thinking;
  if (reasoning.enabled.has_value() || reasoning.preserve_thinking.has_value())
    body["chat_template_kwargs"] = std::move(kwargs);
  if (with_effort && reasoning.effort.has_value() &&
      reasoning.enabled.value_or(true))
    body["reasoning_effort"] =
        kEfforts[static_cast<std::size_t>(*reasoning.effort)];
  return body.dump();
}

// A request body that only carries sampling, for row binding.
std::string SamplingBody(const std::string& model,
                         const sampling::SamplingConfig& config, bool logits,
                         bool min_p) {
  json::Value body = json::Value::object();
  body["model"] = model;
  json::Value message = json::Value::object();
  message["role"] = "user";
  message["content"] = ".";
  json::Value messages = json::Value::array();
  messages.push_back(std::move(message));
  body["messages"] = std::move(messages);
  body["temperature"] = static_cast<double>(config.temperature);
  // Packages refuse a top_p of zero, which for Gufo keeps the most likely token
  // alone; so does the smallest value they accept.
  body["top_p"] = static_cast<double>(
      std::max(config.top_p, std::numeric_limits<float>::min()));
  // Zero is sent too: it keeps the whole vocabulary, while a field left out
  // takes the package's own default.
  body["top_k"] = config.top_k;
  if (min_p)
    body["min_p"] = static_cast<double>(config.min_p);
  if (config.seed >= 0)
    body["seed"] = config.seed;
  if (logits)
    body["logits"] = true;
  return body.dump();
}

// Tool calls as Gufo's JSON dialect reads them, or with `qwen` its Qwen
// dialect: string values raw, others as JSON with the digits of their numbers.
std::string ToolMarkup(std::string_view calls_json, bool qwen) {
  if (calls_json.empty())
    return {};
  std::string markup;
  try {
    const auto calls = json::parse(calls_json);
    for (const auto& call : calls.items()) {
      const auto* function = call.find("function");
      if (function == nullptr)
        continue;
      const auto name = function->member_str("name");
      const auto text = function->member_str("arguments");
      const auto arguments = ParseOr(text, json::Value(text));
      // Qwen's parser also reads a JSON body: used for arguments its tags
      // cannot carry (not an object, a name or key that would end a tag, a
      // value holding the closing delimiter).
      const auto tag = [](std::string_view text) {
        return !text.empty() && text.find_first_of("<>\n") == text.npos;
      };
      bool spellable = arguments.is_object() && tag(name);
      for (const auto& [key, value] : arguments.members())
        spellable = spellable && tag(key) &&
                    !(value.is_string() &&
                      value.str().find("\n</parameter>") != std::string::npos);
      if (!qwen || !spellable) {
        json::Value block = json::Value::object();
        block["name"] = name;
        block["arguments"] = arguments;
        markup += "<tool_call>\n" +
                  block.dump(json::Value::Numbers::kAsParsed) +
                  "\n</tool_call>";
        continue;
      }
      markup += "<tool_call>\n<function=" + name + ">\n";
      for (const auto& [key, value] : arguments.members())
        markup +=
            "<parameter=" + key + ">\n" +
            (value.is_string() ? value.str()
                               : value.dump(json::Value::Numbers::kAsParsed)) +
            "\n</parameter>\n";
      markup += "</function>\n</tool_call>";
    }
  } catch (const std::exception& error) {
    // Loom writes this JSON itself; a parse failure is a bug, not input.
    std::fprintf(stderr, "loom: dropped unreadable tool calls: %s\n",
                 error.what());
  }
  return markup;
}

}  // namespace gufo::loom

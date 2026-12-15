#include "chat_template.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sha256.hpp>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tool_calls.hpp"

namespace gufo::models::deepseek_v41_flash {
namespace {

constexpr std::string_view kBos = "<｜begin▁of▁sentence｜>";
constexpr std::string_view kEos = "<｜end▁of▁sentence｜>";
constexpr std::string_view kUser = "<｜User｜>";
constexpr std::string_view kAssistant = "<｜Assistant｜>";
constexpr std::string_view kThinkStart = "<think>";
constexpr std::string_view kThinkEnd = "</think>";

constexpr std::string_view kSystem = "<｜System｜>";

/// V4.1 reasoning effort is a 1-100 budget; deepseek-recipe maps the API
/// levels to 50 (low), 75 (default, high, xhigh) and 100 (max).
int EffortBudget(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return 50;
    case ReasoningEffort::kMedium:
    case ReasoningEffort::kHigh:
    case ReasoningEffort::kXHigh:
      return 75;
    case ReasoningEffort::kMax:
      return 100;
  }
  return 75;
}

void AppendEffortPrompt(std::string& output, ReasoningEffort effort) {
  output.append("Reasoning Effort: ");
  output.append(std::to_string(EffortBudget(effort)));
  output.append(
      " (range 1-100, the higher the value, the more thorough the "
      "reasoning)\n\n");
}

std::string Sha256(std::string_view value) {
  const auto* begin = reinterpret_cast<const std::uint8_t*>(value.data());
  return crypto::Sha256Hex({begin, value.size()});
}

void AssignError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

// Records the text appended since `begin` as request text.
void MarkContent(const std::string& output, std::size_t begin,
                 std::vector<ContentSpan>* spans) {
  if (spans == nullptr || output.size() <= begin)
    return;
  if (!spans->empty() && spans->back().offset + spans->back().size == begin) {
    spans->back().size += output.size() - begin;
  } else {
    spans->push_back({begin, output.size() - begin});
  }
}

void AppendContent(std::string& output, std::string_view text,
                   std::vector<ContentSpan>* spans) {
  const std::size_t begin = output.size();
  output.append(text);
  MarkContent(output, begin, spans);
}

constexpr std::string_view kGroundingMarkers[] = {
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
    "<｜/box｜>",     "<｜box｜>",     "<｜/ref｜>",   "<｜ref｜>"};

void AppendAssistantContent(std::string& output, std::string_view text,
                            bool markers, std::vector<ContentSpan>* spans) {
  while (markers && !text.empty()) {
    std::size_t at = text.size();
    std::size_t length = 0;
    for (const auto marker : kGroundingMarkers) {
      if (const auto found = text.find(marker); found < at) {
        at = found;
        length = marker.size();
      }
    }
    AppendContent(output, text.substr(0, at), spans);
    if (length == 0)
      return;
    output.append(text.substr(at, length));
    text.remove_prefix(at + length);
  }
  AppendContent(output, text, spans);
}

void AppendJsonString(std::string& output, std::string_view value) {
  output.push_back('"');
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        output.append("\\\"");
        break;
      case '\\':
        output.append("\\\\");
        break;
      case '\b':
        output.append("\\b");
        break;
      case '\f':
        output.append("\\f");
        break;
      case '\n':
        output.append("\\n");
        break;
      case '\r':
        output.append("\\r");
        break;
      case '\t':
        output.append("\\t");
        break;
      default:
        output.push_back(static_cast<char>(character));
        break;
    }
  }
  output.push_back('"');
}

std::string PythonJsonSpacing(std::string_view value) {
  std::string output;
  output.reserve(value.size() + value.size() / 8);
  bool in_string = false;
  bool escaped = false;
  for (const char character : value) {
    output.push_back(character);
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (character == '\\') {
        escaped = true;
      } else if (character == '"') {
        in_string = false;
      }
      continue;
    }
    if (character == '"') {
      in_string = true;
    } else if (character == ':' || character == ',') {
      output.push_back(' ');
    }
  }
  return output;
}

void AppendToolsPrompt(std::string& output, std::span<const ChatTool> tools,
                       std::vector<ContentSpan>* spans) {
  if (tools.empty()) {
    return;
  }
  output.append(
      "## Tools\n\n"
      "You have access to a set of tools to help answer the user's "
      "question. You can invoke tools by writing a \"");
  output.append(DeepSeekToolSyntax::kCallsOpen);
  output.append("\" block like the following:\n\n");
  output.append(DeepSeekToolSyntax::kCallsOpen);
  output.push_back('\n');
  output.append(DeepSeekToolSyntax::kInvokeOpens[0]);
  output.push_back(' ');
  output.append(DeepSeekToolSyntax::kNameAttribute);
  output.append("$TOOL_NAME\">\n");
  output.append(DeepSeekToolSyntax::kParameterOpens[0]);
  output.push_back(' ');
  output.append(DeepSeekToolSyntax::kNameAttribute);
  output.append("$PARAMETER_NAME\" ");
  output.append(DeepSeekToolSyntax::kStringAttribute);
  output.append("true|false\">$PARAMETER_VALUE");
  output.append(DeepSeekToolSyntax::kParameterCloses[0]);
  output.append("\n...\n");
  output.append(DeepSeekToolSyntax::kInvokeCloses[0]);
  output.push_back('\n');
  output.append(DeepSeekToolSyntax::kInvokeOpens[0]);
  output.push_back(' ');
  output.append(DeepSeekToolSyntax::kNameAttribute);
  output.append("$TOOL_NAME2\">\n...\n");
  output.append(DeepSeekToolSyntax::kInvokeCloses[0]);
  output.push_back('\n');
  output.append(DeepSeekToolSyntax::kCallsClose);
  output.append(
      "\n\n"
      "String parameters should be specified as is and set `string=\"true\"`. "
      "For all other types (numbers, booleans, arrays, objects), pass the "
      "value in JSON format and set `string=\"false\"`.\n\n"
      "If thinking_mode is enabled (triggered by <think>), you MUST output "
      "your complete reasoning inside <think>...</think> BEFORE any tool "
      "calls or final response.\n\n"
      "Otherwise, output directly after </think> with tool calls or final "
      "response.\n\n"
      "### Available Tool Schemas\n\n");
  for (std::size_t index = 0; index < tools.size(); ++index) {
    const auto& tool = tools[index];
    if (!tool.definition_json.empty()) {
      AppendContent(output, PythonJsonSpacing(tool.definition_json), spans);
      if (index + 1 < tools.size())
        output.push_back('\n');
      continue;
    }
    const std::size_t begin = output.size();
    output.append("{\"name\": ");
    AppendJsonString(output, tool.name);
    output.append(", \"description\": ");
    AppendJsonString(output, tool.description);
    output.append(", \"parameters\": ");
    output.append(tool.parameters_json.empty()
                      ? "{}"
                      : PythonJsonSpacing(tool.parameters_json));
    output.push_back('}');
    MarkContent(output, begin, spans);
    if (index + 1 < tools.size()) {
      output.push_back('\n');
    }
  }
  output.append(
      "\n\nYou MUST strictly follow the above defined tool name and parameter "
      "schemas to invoke tool calls.\n");
}

void AppendToolCalls(std::string& output,
                     std::span<const ChatMessage::ToolCall> calls, bool markers,
                     std::vector<ContentSpan>* spans) {
  if (calls.empty()) {
    return;
  }
  output.append("\n\n");
  output.append(DeepSeekToolSyntax::kCallsOpen);
  output.push_back('\n');
  for (std::size_t call_index = 0; call_index < calls.size(); ++call_index) {
    const auto& call = calls[call_index];
    output.append(DeepSeekToolSyntax::kInvokeOpens[0]);
    output.push_back(' ');
    output.append(DeepSeekToolSyntax::kNameAttribute);
    AppendContent(output, call.name, spans);
    output.append("\">\n");
    for (std::size_t argument_index = 0; argument_index < call.arguments.size();
         ++argument_index) {
      const auto& argument = call.arguments[argument_index];
      output.append(DeepSeekToolSyntax::kParameterOpens[0]);
      output.push_back(' ');
      output.append(DeepSeekToolSyntax::kNameAttribute);
      AppendAssistantContent(output, argument.name, markers, spans);
      output.append("\" ");
      output.append(DeepSeekToolSyntax::kStringAttribute);
      output.append(argument.is_string ? "true" : "false");
      output.append("\">");
      AppendAssistantContent(output, argument.value, markers, spans);
      output.append(DeepSeekToolSyntax::kParameterCloses[0]);
      if (argument_index + 1 < call.arguments.size()) {
        output.push_back('\n');
      }
    }
    output.push_back('\n');
    output.append(DeepSeekToolSyntax::kInvokeCloses[0]);
    if (call_index + 1 < calls.size()) {
      output.push_back('\n');
    }
  }
  output.push_back('\n');
  output.append(DeepSeekToolSyntax::kCallsClose);
}

/// Appends a message's content blocks: its text parts and image
/// placeholders, joined by blank lines (process_image_messages,
/// render_message).
void AppendMessageContent(std::string& output, const ChatMessage& message,
                          bool markers, std::vector<ContentSpan>* spans) {
  for (const std::string* text :
       {&message.content, &message.reasoning_content}) {
    if (text->find(kImagePlaceholder) != std::string::npos)
      throw std::invalid_argument(
          "DeepSeek V4.1 message text contains the image placeholder; send "
          "images as image content parts");
  }
  if (message.image_offsets.empty()) {
    AppendAssistantContent(output, message.content, markers, spans);
    return;
  }
  if (message.role != "user" && message.role != "tool" &&
      message.role != "function")
    throw std::invalid_argument(
        "DeepSeek V4.1 images belong to user or tool messages");
  const std::string_view content = message.content;
  bool first = true;
  const auto part = [&](std::string_view text, bool request_text) {
    if (!first)
      output.append("\n\n");
    if (request_text)
      AppendContent(output, text, spans);
    else
      output.append(text);
    first = false;
  };
  std::size_t cursor = 0;
  for (const auto offset : message.image_offsets) {
    if (offset < cursor || offset > content.size())
      throw std::invalid_argument("DeepSeek V4.1 image offsets are invalid");
    if (offset > cursor)
      part(content.substr(cursor, offset - cursor), true);
    part(kImagePlaceholder, false);
    cursor = offset;
  }
  if (cursor < content.size())
    part(content.substr(cursor), true);
}

}  // namespace

ChatTemplateOptions ResolveDeepSeekChatOptions(
    const ReasoningOptions& reasoning) {
  return {
      .enable_thinking = reasoning.enabled.value_or(true),
      .reasoning_effort = reasoning.effort.value_or(ReasoningEffort::kHigh),
      .preserve_thinking = reasoning.preserve_thinking.value_or(false),
  };
}

std::string RenderChat(std::span<const ChatMessage> messages,
                       const ChatTemplateOptions& options) {
  return RenderChat(messages, {}, options);
}

/// Renders the official V4.1 encoding with deepseek-recipe serving rules:
/// request tools join a leading system message (inserted empty when the
/// conversation has none), `developer` is a system message, and earlier
/// reasoning is rendered only with tools or when explicitly preserved.
std::string RenderChat(std::span<const ChatMessage> messages,
                       std::span<const ChatTool> tools,
                       const ChatTemplateOptions& options) {
  return RenderChat(messages, tools, options, nullptr);
}

std::string RenderChat(std::span<const ChatMessage> messages,
                       std::span<const ChatTool> tools,
                       const ChatTemplateOptions& options,
                       std::vector<ContentSpan>* content_spans,
                       StablePrefix* stable) {
  if (content_spans != nullptr)
    content_spans->clear();
  const auto is_system = [](std::string_view role) {
    return role == "system" || role == "developer";
  };
  const auto is_user_turn = [](std::string_view role) {
    return role == "user" || role == "tool" || role == "function";
  };
  const bool thinking = options.enable_thinking;
  const bool drop_thinking =
      !options.preserve_thinking && !options.tools_present && tools.empty();
  const bool insert_system =
      !tools.empty() && (messages.empty() || !is_system(messages[0].role));
  const bool markers = options.release == TemplateRelease::k1214;

  std::string output(kBos);
  if (thinking || insert_system ||
      (!messages.empty() && is_system(messages[0].role)))
    output.append(kSystem);
  if (thinking)
    AppendEffortPrompt(output, options.reasoning_effort);
  if (insert_system) {
    output.append("\n\n");
    AppendToolsPrompt(output, tools, content_spans);
  }

  std::unordered_map<std::string_view, std::size_t> tool_call_order;
  std::size_t user_text = 0;  // after the last user block's control token
  for (std::size_t index = 0; index < messages.size(); ++index) {
    const auto& message = messages[index];
    const std::string_view role = message.role;
    const bool first = index == 0 && !insert_system;
    if (is_system(role)) {
      if (!first)
        output.append(kSystem);
      AppendMessageContent(output, message, false, content_spans);
      if (first && !tools.empty()) {
        output.append("\n\n");
        AppendToolsPrompt(output, tools, content_spans);
      }
      continue;
    }
    if (is_user_turn(role)) {
      // One user turn: consecutive user text and tool results joined by blank
      // lines, with results sorted by the preceding call order as in
      // sort_tool_results_by_call_order. Unknown IDs rank first; ties keep
      // their arrival order.
      std::size_t end = index;
      std::vector<const ChatMessage*> tool_results;
      while (end < messages.size() && is_user_turn(messages[end].role)) {
        if (messages[end].role != "user")
          tool_results.push_back(&messages[end]);
        ++end;
      }
      const auto rank = [&](const ChatMessage* result) {
        const auto found = tool_call_order.find(result->tool_call_id);
        return found == tool_call_order.end() ? std::size_t{0} : found->second;
      };
      std::stable_sort(tool_results.begin(), tool_results.end(),
                       [&](const auto* left, const auto* right) {
                         return rank(left) < rank(right);
                       });
      std::size_t result_index = 0;
      output.append(kUser);
      user_text = output.size();
      for (std::size_t part = index; part < end; ++part) {
        if (part != index)
          output.append(kUserJoin);
        if (messages[part].role == "user") {
          AppendMessageContent(output, messages[part], false, content_spans);
        } else {
          output.append("<tool_result>");
          AppendMessageContent(output, *tool_results[result_index++], false,
                               content_spans);
          output.append("</tool_result>");
        }
      }
      index = end - 1;
      continue;
    }
    if (role == "assistant") {
      if (!message.tool_calls.empty()) {
        tool_call_order.clear();
        for (std::size_t call = 0; call < message.tool_calls.size(); ++call) {
          if (!message.tool_calls[call].id.empty())
            tool_call_order[message.tool_calls[call].id] = call;
        }
      }
      output.append(kAssistant);
      if (thinking && index > 0 && !drop_thinking) {
        output.append(kThinkStart);
        AppendAssistantContent(output, message.reasoning_content, markers,
                               content_spans);
      }
      output.append(kThinkEnd);
      AppendMessageContent(output, message, markers, content_spans);
      AppendToolCalls(output, message.tool_calls, markers, content_spans);
      output.append(kEos);
    }
  }

  if (stable != nullptr) {
    *stable = {.bytes = output.size()};
    if (!messages.empty() && is_user_turn(messages.back().role)) {
      // Image placeholders are the block's only other control tokens.
      const auto image = output.rfind(kImagePlaceholder);
      stable->joined_from = image != std::string::npos && image >= user_text
                                ? image + kImagePlaceholder.size()
                                : user_text;
    }
  }
  if (!messages.empty() && messages.back().role != "assistant")
    output.append(GenerationPrompt(thinking));
  return output;
}

std::string_view GenerationPrompt(bool enable_thinking) {
  return enable_thinking ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
}

bool ValidateGgufTemplate(const core::GgufReader& reader,
                          std::string* error_msg, std::string* warning_msg,
                          TemplateRelease* release) {
  if (reader.GetMetadataString("general.architecture") != "deepseek41") {
    AssignError(error_msg,
                "DeepSeek V4.1 Flash artifact has unexpected architecture");
    return false;
  }
  TemplateRelease selected = TemplateRelease::k1017;
  const auto raw_template = reader.GetMetadataString("tokenizer.chat_template");
  const std::string built_in =
      "; rendering prompts with the built-in " +
      std::string(ChatTemplateId(TemplateRelease::k1017)) + " template";
  if (!raw_template.has_value() || raw_template->empty()) {
    AssignError(warning_msg,
                "DeepSeek V4.1 GGUF has no tokenizer.chat_template" + built_in);
  } else {
    const std::string actual_hash = Sha256(*raw_template);
    const auto* pinned = std::ranges::find_if(
        kPinnedTemplates, [&](const PinnedTemplate& known) {
          return known.sha256 == actual_hash;
        });
    if (pinned != std::end(kPinnedTemplates)) {
      selected = pinned->release;
    } else {
      AssignError(warning_msg,
                  "DeepSeek V4.1 GGUF chat template differs from the 1017 and "
                  "1214 releases (sha256 " +
                      actual_hash + ")" + built_in);
    }
  }
  if (release != nullptr)
    *release = selected;
  return true;
}

}  // namespace gufo::models::deepseek_v41_flash

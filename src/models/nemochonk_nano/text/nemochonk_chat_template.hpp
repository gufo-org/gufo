// Renderer reproducing the model's chat template (Mistral tokenizer v15,
// tokenizer.chat_template of the GGUF) byte for byte, without a Jinja engine,
// with mistral-common's normalization of string tool-call arguments (the
// goldens normalize them before rendering).
// Verified against jinja2 goldens rendered with transformers' semantics
// (tests/text/goldens/render_cases.json, tests/text/tools/gen_goldens.py).
//
// The template has no generation prompt: the prompt ends with [/INST] (or
// [/TOOL_RESULTS]) and the model writes [THINK] or its answer itself. Images
// are not supported: an image part is an error.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/text/nemochonk_json.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace nemochonk::text {

/// Control-token spellings the template writes.
namespace control {
inline constexpr std::string_view kBos = "<s>";
inline constexpr std::string_view kEos = "</s>";
inline constexpr std::string_view kInst = "[INST]";
inline constexpr std::string_view kInstEnd = "[/INST]";
inline constexpr std::string_view kTools = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kToolsEnd = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kResults = "[TOOL_RESULTS]";
inline constexpr std::string_view kResultsEnd = "[/TOOL_RESULTS]";
inline constexpr std::string_view kCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kArgs = "[ARGS]";
inline constexpr std::string_view kCallId = "[CALL_ID]";
inline constexpr std::string_view kSystem = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kSystemEnd = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kThink = "[THINK]";
inline constexpr std::string_view kThinkEnd = "[/THINK]";
inline constexpr std::string_view kSettings = "[MODEL_SETTINGS]";
inline constexpr std::string_view kSettingsEnd = "[/MODEL_SETTINGS]";
}  // namespace control

struct ToolCall {
  std::string id;
  std::string name;
  /// call.function.arguments, written as mistral-common writes them: a JSON
  /// string is parsed and re-dumped, a non-JSON one dumped as a JSON string,
  /// any other truthy value as json.dumps, a falsy one (null, "", {}) as {}.
  json::Value arguments;
};

struct ContentPart {
  enum class Kind { kText, kThinking, kImage, kOther };
  Kind kind{Kind::kText};
  std::string text;   // kText: text; kThinking: the thought; kOther: its type
  bool closed{true};  // kThinking: [/THINK] follows
};

struct Message {
  std::string role;  // system | user | assistant | tool (others raise)
  enum class Content { kNone, kString, kParts };
  Content content_kind{Content::kString};
  std::string content;             // when kString
  std::vector<ContentPart> parts;  // when kParts
  /// reasoning_content (or reasoning): rendered as [THINK]...[/THINK] before
  /// an assistant message's content.
  std::string reasoning;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
  /// An assistant message the model continues: no </s> after it.
  bool prefix{false};

  static Message Text(std::string role, std::string text) {
    Message m;
    m.role = std::move(role);
    m.content = std::move(text);
    return m;
  }
};

struct RenderOptions {
  /// The template's reasoning_effort: low, high or max; unset or empty is the
  /// template default (high); any other value is an error.
  std::optional<std::string> reasoning_effort;
  /// OpenAI's response_format object: json_schema (its "schema") or
  /// json_object (an object or array) joins [MODEL_SETTINGS] as json_schema.
  std::optional<json::Value> response_format;
};

/// The prompt as a sequence of control-token spellings and plain-text spans.
/// Text spans are user data or framing between control tokens, so they never
/// parse special tokens (a client cannot inject [INST]). Adjacent text is one
/// item.
struct Rendered {
  struct Item {
    bool control{false};  // true: a control-token spelling
    std::string text;
  };
  std::vector<Item> items;
  /// Items of the prefix new conversations are expected to repeat: through
  /// [/AVAILABLE_TOOLS] when tools are declared, else through the leading
  /// system prompts; 0 for none.
  std::size_t shared_prefix_items{0};
  /// Concatenation, equal to the jinja2 output.
  [[nodiscard]] std::string Text() const;
};

/// Renders `messages` with `tools` (OpenAI tool objects). False and *error
/// with the template's message where it raises (or where Jinja would fail on
/// an undefined value).
[[nodiscard]] bool RenderChat(const std::vector<Message>& messages,
                              const std::vector<json::Value>& tools,
                              const RenderOptions& options, Rendered* out,
                              std::string* error);

/// The longest trailing user turn (from [INST] to [/INST]) the prompt cache
/// prefills again on its next turn instead of snapshotting it.
inline constexpr std::size_t kShortUserTurnTokens = 64;

struct PromptTokens {
  std::vector<TokenId> ids;
  /// Tokens of Rendered::shared_prefix_items.
  std::size_t shared_prefix_tokens{0};
  /// Tokens before the last [INST] when the prompt ends with that user turn's
  /// [/INST] and the turn spans at most kShortUserTurnTokens, else 0. A
  /// following user turn merges into the same block (as mistral-common joins
  /// consecutive user messages), so only the tokens before it are a prefix of
  /// the next prompt. A longer turn keeps the whole prompt as the snapshot:
  /// prefilling it again would cost more than the merge saves.
  std::size_t stable_prefix_tokens{0};
};
/// Control items as their tokens, text items as plain text.
[[nodiscard]] bool Tokenize(const Tokenizer& tokenizer,
                            const Rendered& rendered, PromptTokens* out,
                            std::string* error);

}  // namespace nemochonk::text

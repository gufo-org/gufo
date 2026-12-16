#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/reasoning.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::deepseek_v41_flash {

struct ChatMessage {
  struct ToolArgument {
    std::string name;
    std::string value;
    bool is_string{true};
  };

  struct ToolCall {
    std::string name;
    std::vector<ToolArgument> arguments;
    std::string id;
  };

  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<ToolCall> tool_calls;
  std::string tool_call_id;
  /// Bytes of `content` before which an image goes, in order; equal offsets
  /// keep their order. Images render as kImagePlaceholder, joined with the
  /// text around them by blank lines as the official encoder joins content
  /// blocks. User and tool messages only.
  std::vector<std::size_t> image_offsets;
};

/// One image in a rendered prompt; prepare_vl_inputs expands it into the
/// image's span.
inline constexpr std::string_view kImagePlaceholder = "<｜deepseek_image｜>";

struct ChatTool {
  std::string name;
  std::string description;
  std::string parameters_json{"{}"};
  /// Complete function definition, including optional fields such as strict.
  std::string definition_json;
};

/// A byte range of a rendered prompt that holds request text: message
/// content, reasoning, tool schemas, call names and arguments. Its
/// control-token spellings are text, not control tokens. In assistant text of a
/// 1214 render, the grounding markers lie outside every span.
struct ContentSpan {
  std::size_t offset = 0;
  std::size_t size = 0;
};

/// What a following user turn keeps of a rendered prompt.
struct StablePrefix {
  /// The prompt's bytes before the generation prompt (all of them without
  /// one).
  std::size_t bytes = 0;
  /// When that turn joins the prompt's final user block, which writes
  /// kUserJoin after the block's text: where the text before `bytes` starts,
  /// after the last control token. Its final pretokenizer piece can change.
  /// npos otherwise: a control token follows `bytes` either way.
  std::size_t joined_from = std::string::npos;
};

/// Between the messages joined into one user block.
inline constexpr std::string_view kUserJoin = "\n\n";

/// The release whose chat template an artifact carries. Both render the same
/// prompt text. They differ in token boundaries: the 1214 encoder keeps the
/// eight grounding markers an assistant wrote as control tokens when its turn
/// is sent back, and the 1017 formatter reads them as text.
enum class TemplateRelease : std::uint8_t { k1017, k1214 };

struct ChatTemplateOptions {
  // Literal encoder options; user-facing defaults are resolved below.
  bool enable_thinking{false};
  ReasoningEffort reasoning_effort{ReasoningEffort::kLow};
  bool preserve_thinking{false};
  bool tools_present{false};
  TemplateRelease release{TemplateRelease::k1017};
};

/// User-facing defaults follow DeepSeek's API: thinking enabled, high effort.
/// Explicit options override them; the checkpoint encoder itself has no
/// default thinking mode.
[[nodiscard]] ChatTemplateOptions ResolveDeepSeekChatOptions(
    const ReasoningOptions& reasoning);

[[nodiscard]] std::string_view GenerationPrompt(bool enable_thinking);

/// Renders the pinned DeepSeek V4.1 Flash conversation format of
/// `options.release`. Request text that spells kImagePlaceholder, or any
/// other control token, stays text (the official encoder rejects the
/// placeholder there); only `image_offsets` place images. Throws
/// std::invalid_argument for invalid image offsets.
[[nodiscard]] std::string RenderChat(std::span<const ChatMessage> messages,
                                     const ChatTemplateOptions& options = {});
[[nodiscard]] std::string RenderChat(std::span<const ChatMessage> messages,
                                     std::span<const ChatTool> tools,
                                     const ChatTemplateOptions& options = {});
/// As above; `content_spans` receives the request text's ranges in the
/// result, in order, and `stable` what a following user turn keeps.
[[nodiscard]] std::string RenderChat(std::span<const ChatMessage> messages,
                                     std::span<const ChatTool> tools,
                                     const ChatTemplateOptions& options,
                                     std::vector<ContentSpan>* content_spans,
                                     StablePrefix* stable = nullptr);

/// Rejects artifacts of another architecture. Prompts always render with the
/// compiled formatter, so an embedded template other than a pinned release's
/// (or none) only sets `warning_msg` and selects 1017. `release` receives the
/// release to render with.
[[nodiscard]] bool ValidateGgufTemplate(const core::GgufReader& reader,
                                        std::string* error_msg = nullptr,
                                        std::string* warning_msg = nullptr,
                                        TemplateRelease* release = nullptr);

[[nodiscard]] constexpr std::string_view ChatTemplateId(
    TemplateRelease release) noexcept {
  return release == TemplateRelease::k1214
             ? "deepseek-v4.1-flash-1214-compiled-v1"
             : "deepseek-v4.1-flash-1017-compiled-v1";
}

/// The GGUF chat templates the formatter is pinned to, by SHA-256: the 1017
/// template it was first pinned to, Unsloth's 1214 release, and DeepSeek's
/// own `chat_template.jinja` of each release, which a GGUF converted from the
/// official repository carries. Each renders the release's fixtures byte for
/// byte (`chat_goldens.py --template`) and maps every reasoning effort as the
/// formatter does. Unsloth's 1017 template is not pinned: it maps effort
/// "medium" to 62 and rejects "minimal" and "xhigh", which the formatter
/// renders as 75, 50, and 75.
struct PinnedTemplate {
  std::string_view sha256;
  TemplateRelease release;
};

inline constexpr PinnedTemplate kPinnedTemplates[] = {
    {"6f9bd1f87d9dad376b4c79683934b4254396d826ae514ab0244efa904ce1d1a4",
     TemplateRelease::k1017},
    {"0bafd715f47eba5e428028ee0f274e4774c9b15f4aae5bc31195b32c6eeb6b74",
     TemplateRelease::k1214},
    // deepseek-ai/DeepSeek-V4.1-Flash-1017 at 08c8657f.
    {"95b7033a693b321ceaefb6f89ad07d1e0cf2b095305711f934a4ac649456739d",
     TemplateRelease::k1017},
    // deepseek-ai/DeepSeek-V4.1-Flash-1214 at 1589ebaa.
    {"fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
     TemplateRelease::k1214},
};

/// The SHA-256 of the official `encoding.py` each release's fixtures come from.
inline constexpr std::string_view kEncoder1017Sha256 =
    "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2";
inline constexpr std::string_view kEncoder1214Sha256 =
    "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f";

[[nodiscard]] constexpr std::string_view EncoderReferenceSha256(
    TemplateRelease release) noexcept {
  return release == TemplateRelease::k1214 ? kEncoder1214Sha256
                                           : kEncoder1017Sha256;
}

}  // namespace gufo::models::deepseek_v41_flash

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_CHAT_TEMPLATE_HPP_

#ifndef GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_
#define GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/model/reasoning.hpp"

namespace gufo::tokenization {

using ChatRole = ext::ChatRole;
using ChatImageInput = ext::ChatImageInput;
using ChatToolCall = ext::ChatToolCall;
using ChatMessage = ext::ChatMessage;
using ChatTool = ext::ChatTool;

[[nodiscard]] constexpr std::string_view ToString(ChatRole role) noexcept {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      return "system";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "user";
}

/// The literals that frame a native Qwen tool call. QwenChatTemplate renders
/// historical calls with these, and ScanQwenToolCall reads the same bytes
/// back, so the wire format cannot change in one direction only (#290).
struct QwenToolSyntax {
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kFunctionOpen = "<function=";
  static constexpr std::string_view kFunctionClose = "</function>";
  static constexpr std::string_view kParameterOpen = "<parameter=";
  static constexpr std::string_view kParameterClose = "</parameter>";
  /// The exact canonical opener the renderer writes. Requests constrained to
  /// the native dialect admit this spelling as an implicit reasoning boundary.
  static constexpr std::string_view kNativeCallOpen = "<tool_call>\n<function=";
  /// The opener of a runner whose ToolGrammarSyntax drops the newline, as
  /// MiMo's template does; its grammar ends reasoning at this header.
  static constexpr std::string_view kCompactCallOpen = "<tool_call><function=";
};

/// One parameter exactly as the model wrote it, before the API surface decides
/// whether it is a string or JSON.
struct QwenToolCallParameter {
  std::string name;    ///< Spelled between "<parameter=" and ">".
  std::string value;   ///< Framing newlines removed (none when verbatim).
  bool framed{false};  ///< The opening newline frame was present.
  /// Bytes of the scanned text consumed through this parameter. Recovery
  /// resumes here when the API surface rejects this parameter.
  std::size_t progress{0};
};

/// One call exactly as written, before schema interpretation.
struct QwenToolCallSyntax {
  std::string name;
  std::vector<QwenToolCallParameter> parameters;
  /// The parameter whose value ran to the end of the scan without a closing
  /// delimiter. `value` holds back a possible partial closing delimiter.
  std::optional<QwenToolCallParameter> unfinished;
  /// False for the "<tool_call>{json}</tool_call>" compatibility form.
  bool native{true};
  /// Payload of a JSON-form call whose closing envelope was found.
  std::string json_payload;
  /// Opened as the canonical QwenToolSyntax::kNativeCallOpen form.
  bool canonical_header{false};
  /// Both closing tags and every parameter delimiter were present.
  bool complete{false};
};

/// One scan step over a response. The caller keeps quote state and schema
/// interpretation; this result carries only the dialect bytes.
struct QwenToolCallScan {
  bool matched{false};  ///< `text` begins with QwenToolSyntax::kCallOpen.
  /// Bytes of `text` consumed before scanning resumes when the call is not
  /// accepted into the API output.
  std::size_t progress{0};
  /// Bytes of `text` belonging to a complete envelope.
  std::size_t end{0};
  std::optional<QwenToolCallSyntax> call;  ///< Absent when nothing parsed.
};

/// Scans the Qwen call beginning at `text[0]`, if any. Schema interpretation,
/// argument coercion and OpenAI shaping stay with the API surface. With
/// `verbatim_values`, for a model whose values carry no framing newlines
/// (`<parameter=k>VALUE</parameter>`, as MiMo writes them), every value runs to
/// the first "</parameter>" and keeps all its bytes.
[[nodiscard]] QwenToolCallScan ScanQwenToolCall(std::string_view text,
                                                bool verbatim_values = false);

enum class QwenReasoningEffort : std::uint8_t {
  kLow,
  kMedium,  ///< Qwen3.8 only.
  kHigh,    ///< Qwen4 only.
  kXHigh,
};

/// The chat protocol a Qwen model was trained on.
enum class QwenChatDialect : std::uint8_t {
  /// Qwen3.8 (27B, Flash-Next): one leading system turn, tool results as
  /// `<tool_response>` blocks in a user turn, `<think>\n...\n</think>\n\n`.
  kQwen38,
  /// Qwen4 (`encoding_qwen4.py`): a reasoning-effort system turn, system and
  /// tool turns in place, tight `<think>...</think>` blocks, and each data
  /// segment tokenized on its own.
  kQwen4,
};

/// Formatting options for rendering a conversation into a text prompt.
struct ChatTemplateOptions {
  QwenChatDialect dialect{QwenChatDialect::kQwen38};
  bool add_generation_prompt{true};
  bool enable_thinking{true};
  QwenReasoningEffort reasoning_effort{QwenReasoningEffort::kXHigh};
  bool preserve_thinking{true};
  bool add_vision_id{false};
  std::size_t max_output_bytes{1024ULL * 1024ULL};  ///< 1 MiB upper bound
};

/// A byte span of the rendered prompt that came from a message. Content is
/// tokenized as text, never as framing: a `<|im_end|>` a client sends is the
/// character string the client wrote, not a turn end inside the prompt (#383).
struct ContentSpan {
  std::size_t offset{0};
  std::size_t size{0};
};

/// Longest Qwen3.8 vocabulary entry in bytes (Flash-Next GGUF, 248,320
/// tokens). A prompt of N tokens cannot render to more than N times this.
inline constexpr std::size_t kMaxRenderedBytesPerToken = 128;

/// Rendered-prompt bound for a session of `context_tokens`: any prompt that
/// fits the context passes, never below the 1 MiB default.
[[nodiscard]] std::size_t RenderedPromptBoundBytes(
    std::uint32_t context_tokens) noexcept;

/// Suffix opened for a new assistant turn, outside the stable conversation.
[[nodiscard]] std::string_view GenerationPrompt(
    bool enable_thinking, QwenChatDialect dialect = QwenChatDialect::kQwen38);

/// Resolve CLI/API controls against the official template defaults.
/// Qwen3.8: provider-neutral minimal/high/max map to native low/xhigh/xhigh.
/// Qwen4: minimal/low map to low, medium/high to high (its default) and
/// xhigh/max to xhigh; thinking off is effort `off`.
[[nodiscard]] ChatTemplateOptions ResolveQwenChatOptions(
    const ReasoningOptions& reasoning, bool add_vision_id = false,
    QwenChatDialect dialect = QwenChatDialect::kQwen38);

/// Deterministic, bounded Qwen ChatML formatter.
class QwenChatTemplate {
public:
  enum class Profile : std::uint8_t {
    kLegacyChatMl,
    kQwen38Reasoning,
    kQwen4Encoding,
  };

  ~QwenChatTemplate() = default;

  QwenChatTemplate(const QwenChatTemplate&) = delete;
  QwenChatTemplate& operator=(const QwenChatTemplate&) = delete;
  QwenChatTemplate(QwenChatTemplate&&) noexcept = default;
  QwenChatTemplate& operator=(QwenChatTemplate&&) noexcept = default;

  /// Creates a chat template by extracting the template string from GGUF
  /// metadata.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Validates that a Qwen3.8 or Qwen4 artifact carries a recognized, pinned
  /// chat template. Other Qwen model revisions retain their legacy formatter.
  [[nodiscard]] static bool ValidateGgufTemplate(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Creates a default Qwen ChatML template formatter.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateDefault(
      std::string_view raw_template = "");

  [[nodiscard]] std::string_view GetTemplateString() const noexcept {
    return template_string_;
  }
  [[nodiscard]] std::string_view GetTemplateSha256() const noexcept {
    return template_sha256_;
  }
  [[nodiscard]] Profile GetProfile() const noexcept { return profile_; }
  [[nodiscard]] QwenChatDialect GetDialect() const noexcept {
    return profile_ == Profile::kQwen4Encoding ? QwenChatDialect::kQwen4
                                               : QwenChatDialect::kQwen38;
  }
  [[nodiscard]] std::string_view GetTemplateId() const noexcept;

  [[nodiscard]] static constexpr std::string_view
  OfficialTemplateSha256() noexcept {
    return "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
  }

  /// `Qwen/Qwen3.8-27B` `chat_template.jinja` at `37561816` (also
  /// `Qwen/Qwen3.8-Flash-Next` at `812d96e1`): the official template with
  /// `{% generation %}` markers; it renders the same bytes as
  /// `OfficialTemplateSha256()`.
  [[nodiscard]] static constexpr std::string_view
  OfficialGenerationTemplateSha256() noexcept {
    return "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375";
  }

  [[nodiscard]] static constexpr std::string_view
  UnslothArtifactTemplateSha256() noexcept {
    return "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce";
  }

  /// `Qwen/Qwen4-35B-A3B` `tokenizer-compat/chat_template.jinja`.
  [[nodiscard]] static constexpr std::string_view
  OfficialQwen4TemplateSha256() noexcept {
    return "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0";
  }

  /// `unsloth/Qwen4-35B-A3B-GGUF` tokenizer.chat_template.
  [[nodiscard]] static constexpr std::string_view
  UnslothQwen4TemplateSha256() noexcept {
    return "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78";
  }

  /// `ggml-org/Qwen4-35B-A3B-GGUF` tokenizer.chat_template.
  [[nodiscard]] static constexpr std::string_view
  GgmlOrgQwen4TemplateSha256() noexcept {
    return "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f";
  }

  /// The dialect of a GGUF artifact's recognized template; Qwen3.8 for any
  /// other template.
  [[nodiscard]] static QwenChatDialect DialectOf(
      const core::GgufReader& reader) noexcept;

  /// Formats a list of messages into a deterministic UTF-8 prompt string.
  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  /// When Qwen4 reorders tool results, rendered_order borrows the input
  /// messages in the same order as their image offsets. Other dialects
  /// preserve image order and leave rendered_order empty.
  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
      const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
      std::vector<std::size_t>* image_offsets = nullptr,
      std::size_t* stable_prefix_bytes = nullptr,
      std::vector<ContentSpan>* content_spans = nullptr,
      std::vector<const ChatMessage*>* rendered_order = nullptr);

  /// Formats messages and tokenizes the rendered prompt with the given
  /// tokenizer.
  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  /// The rendered prompt's bytes from `begin` to `end` as tokens: message
  /// content is read as text and everything else as framing (#383), so a
  /// control token a client spelled stays the characters it wrote. `begin` must
  /// fall on a token boundary. A slice that spells no vocabulary token gets the
  /// plain framing reading, which is what ordinary prompts get.
  /// Qwen4 reads every content span on its own, as its reference encoder
  /// tokenizes each data segment separately.
  [[nodiscard]] static std::vector<TokenId> EncodeRendered(
      const QwenTokenizer& tokenizer, std::string_view rendered,
      std::size_t begin, std::size_t end,
      std::span<const ContentSpan> content_spans,
      const TokenizerOptions& options,
      QwenChatDialect dialect = QwenChatDialect::kQwen38);

private:
  QwenChatTemplate(std::string template_str, std::string template_sha256,
                   Profile profile)
      : template_string_(std::move(template_str)),
        template_sha256_(std::move(template_sha256)),
        profile_(profile) {}

  std::string template_string_;
  std::string template_sha256_;
  Profile profile_{Profile::kLegacyChatMl};
};

}  // namespace gufo::tokenization

#endif  // GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_

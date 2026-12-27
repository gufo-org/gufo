#include "src/serving/text/model/cpp/generation_markup.hpp"

#include <array>
#include <span>
#include <string_view>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::server {
namespace {

constexpr std::array<std::string_view, 1> kToolMarkers{
    tokenization::QwenToolSyntax::kCallOpen,
};
using ToolCloserSet = std::span<const std::string_view>;

// Closers eligible for removal immediately after an accepted call. Standalone
// closers and XML remain literal; the declared-tool envelope rule is separate.
constexpr std::array<std::string_view, 4> kQwenClosers{
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // The client's envelope, whose block rules already strip it whole.
    "</invoke>",
};
constexpr std::array<std::string_view, 6> kToolClosers{
    // Qwen family.
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // Envelope dialects the clients and harness prompts render; Qwen models
    // echo these back verbatim, so they are framing here too.
    "</invoke>",
    "</function_results>",
    "</tool_calls>",
};

}  // namespace

GenerationMarkup SelectGenerationMarkup(const std::optional<std::string>& id) {
  using Format = sampling::JsonConstraint::ToolFormat;
  // The JSON fallback has no native counterpart in llama.cpp. Its grammar
  // leaves text before <tool_call> unconstrained, where Qwen models still
  // write their native call syntax; keep recognizing it there.
  if (!id || *id == ext::BuiltinToolDialectId(Format::kJson))
    return {
        .markers = kToolMarkers,
        // Mirror the markers: stripping follows the dialect the request
        // admitted, the client's envelope excepted, which no dialect admits
        // and every one of them parses.
        .closers =
            id ? ToolCloserSet(kQwenClosers) : ToolCloserSet(kToolClosers),
        .qwen_calls = true,
    };
  if (*id == ext::BuiltinToolDialectId(Format::kQwen)) {
    static constexpr std::array<std::string_view, 1> qwen{
        tokenization::QwenToolSyntax::kCallOpen};
    // A native function header, rather than a bare marker mentioned in prose,
    // permits the implicit reasoning boundary used by llama.cpp's native
    // parsers.
    static constexpr std::array<std::string_view, 1> header{
        tokenization::QwenToolSyntax::kNativeCallOpen};
    return {
        .markers = qwen,
        .reasoning_markers = header,
        .closers = kQwenClosers,
        .qwen_calls = true,
        .native = true,
        // Qwen's llama.cpp PEG uses `reasoning << content`: `<<` consumes
        // space().
        .reasoning_separator = " \t\r\n\f\v",
    };
  }
  const auto* dialect = ext::FindToolDialect(*id);
  if (dialect == nullptr)
    return {};
  return {
      .markers = dialect->markers,
      .reasoning_markers = dialect->reasoning_markers,
      .closers = dialect->closers,
      .dialect = dialect,
      .native = true,
  };
}

GenerationMarkup RequestMarkup(const AdmittedTools& admitted) {
  auto markup = SelectGenerationMarkup(admitted.dialect);
  markup.qwen_verbatim_values = admitted.qwen_verbatim_values;
  markup.unenforced_values = !admitted.enforces_arguments;
  // The runner's grammar ends reasoning only at its compact header, so the
  // parser must end it there, or the call stays in the reasoning.
  static constexpr std::array<std::string_view, 1> compact_header{
      tokenization::QwenToolSyntax::kCompactCallOpen};
  if (markup.qwen_calls && markup.native && admitted.qwen_compact_call_header)
    markup.reasoning_markers = compact_header;
  return markup;
}

}  // namespace gufo::server

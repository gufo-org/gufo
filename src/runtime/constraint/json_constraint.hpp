#ifndef GUFO_CORE_JSON_CONSTRAINT_HPP_
#define GUFO_CORE_JSON_CONSTRAINT_HPP_

#include <bitset>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_schema_lexeme.hpp"

namespace gufo::sampling {

class JsonSchemaWork;
struct JsonSchemaRegexCache;

// Byte grammar: token boundaries may split UTF-8 characters and JSON escapes.
// Programs and vocabulary tries are immutable and shared; stacks belong to a
// request and are copied along with its sampler during speculative
// verification.
class JsonConstraint {
public:
  // Grammars built into core. kQwen is the descriptor that Syntax() returns;
  // a provider whose call syntax is neither describes it with ToolSyntax
  // instead of adding an entry here.
  enum class ToolFormat { kJson, kQwen };
  // How JSON-shaped native arguments spell JSON values. The defaults are JSON;
  // schema semantics (types, bounds, finite values, required and closed
  // properties) are the same in every spelling. Numbers, true, false, null,
  // braces, brackets, ':' and ',' keep their JSON spelling.
  struct ValueSyntax {
    // Both empty: JSON strings with escapes. Both set: a string is raw UTF-8
    // text between these delimiters, without escapes, which therefore cannot
    // contain string_close.
    std::string string_open;
    std::string string_close;
    // Object keys are written unquoted, ending at ':', when they are
    // nonempty, hold none of :{}[], have no surrounding whitespace and do not
    // begin like a string. Other keys keep the quoted string form.
    bool bare_keys{false};
    // JSON's insignificant whitespace between tokens. Without it, values are
    // compact.
    bool whitespace{true};
    // Object members in sorted key order instead of schema order.
    bool sorted_keys{false};
    // The root object of a closed schema (a tool's parameters) with its
    // members in any order, each at most once, instead of schema order:
    // for models that write arguments in their own order.
    bool any_order_root{false};
    // The root object as keyword arguments, `k='v', n=3`, without braces.
    // Root strings, booleans and null may also use Python's spelling; nested
    // values stay JSON. Property names must be identifiers.
    bool keyword_root{false};
    auto operator<=>(const ValueSyntax&) const = default;
  };
  // Arguments as one tagged parameter per top-level property, in any order:
  //   parameter_open KEY raw_value_open TEXT value_close parameter_separator
  //   parameter_open KEY typed_value_open JSON value_close parameter_separator
  // TEXT is raw and ends at the first value_close. When both openers are
  // equal the tag carries no type (as Qwen's): a parameter admitting strings
  // is raw text and the parser decides types from the schema; undeclared
  // parameters are then not admitted. Otherwise (as DeepSeek's string="true"
  // and string="false") raw and JSON values are both admitted where the
  // schema allows them. A key ends at the first byte of raw_value_open, which
  // typed_value_open must share.
  //
  // With value_close_prefix and value_close_suffix (both nonempty, and
  // value_close empty), each value's closer repeats its key instead, as in
  // MiniMax-M3.1's `<city>Recife</city>`:
  //   value_close_prefix KEY value_close_suffix
  // A declared key's raw TEXT ends at its own closer, and a closer naming
  // another key is refused. An undeclared key (additional properties) cannot
  // be matched: its raw TEXT ends at the first value_close_prefix, and its
  // closer admits any key that ends at the first byte of value_close_suffix.
  //
  // With xml_item (needing equal openers and per-key closers), a typed value
  // is spelled as MiniMax-M3.1's to_xml writes it and llama.cpp's MiniMax-M3
  // grammar admits it (common/parsers/minimax-m3.cpp at 1579b025): a schema
  // that may be a string is raw TEXT; an object declaring properties is its
  // members, `parameter_open KEY raw_value_open VALUE Close(KEY)`, required
  // ones in schema order and then optional ones in any order; an array is any
  // number of `parameter_open xml_item raw_value_open VALUE Close(xml_item)`;
  // a union is one of its alternatives; any other value is JSON. Elements are
  // separated by llama.cpp's SPACE_RULE, which may also end a container.
  struct TaggedArguments {
    std::string parameter_open;
    std::string raw_value_open;
    std::string typed_value_open;
    std::string value_close;
    std::string parameter_separator;
    std::string value_close_prefix;
    std::string value_close_suffix;
    std::string xml_item;
    // The closer of `key`'s value: value_close, or the per-key closer.
    [[nodiscard]] std::string Close(std::string_view key) const;
    auto operator<=>(const TaggedArguments&) const = default;
  };
  // A native call written as
  //   open name_prefix NAME name_suffix ARGUMENTS close
  // With block_close, calls share one block: open, calls joined by
  // call_separator, block_close.
  // ARGUMENTS is either `tagged` parameters or, without them, the tool's
  // parameter object spelled by `values`.
  //
  // JSON-shaped arguments: each parallel call repeats `open`, ordinary text may
  // precede a call and, without a response format, follow it, and a required
  // call may only be preceded by llama.cpp's bounded SPACE_RULE.
  //
  // Tagged arguments follow llama.cpp's native parsers: calls end the output
  // and a required call may be preceded by whitespace. With an empty
  // block_close each parallel call repeats `open` after optional SPACE_RULE
  // whitespace, which may also follow the last call. Otherwise parallel calls
  // share one block that block_close ends.
  struct ToolSyntax {
    std::string open;
    std::string name_prefix;
    std::string name_suffix;
    // If either is set, the name is written again after name_suffix:
    // repeat_prefix NAME repeat_suffix.
    std::string repeat_prefix;
    std::string repeat_suffix;
    std::string close;
    // Written before each call after the first.
    std::string call_separator;
    std::string block_close;
    // Bytes that end a function name for the parser; a tool whose name holds
    // one cannot be constrained (std::invalid_argument).
    std::string name_delimiters;
    ValueSyntax values;
    std::optional<TaggedArguments> tagged;
    // A complete call header (`open` + `name_prefix`) written inside the
    // reasoning phase ends it, as for the Qwen grammar.
    bool reasoning_header{false};
    auto operator<=>(const ToolSyntax&) const = default;
  };
  // The descriptor of a built-in native format; kJson has none
  // (std::invalid_argument). A provider variant can copy one and change its
  // tag text.
  static const ToolSyntax& Syntax(ToolFormat format);
  // Where a request is in the grammar: opaque, immutable and shared, so a
  // sampler copy or a speculative rollback copies one pointer. A default state
  // is empty, as is one whose input the grammar refused.
  class State {
  public:
    State() = default;
    [[nodiscard]] bool empty() const noexcept { return !stacks_; }
    void clear() noexcept { stacks_.reset(); }
    friend bool operator==(const State& a, const State& b) {
      return a.stacks_ == b.stacks_ ||
             (a.stacks_ && b.stacks_ && *a.stacks_ == *b.stacks_);
    }

  private:
    friend class JsonConstraint;
    friend class ConstraintVocabulary;
    friend struct TokenConstraint;
    struct Stack {
      std::vector<std::uint32_t> symbols;
      std::string lexeme;
      // Wide native argument sets retain only the subset chosen by this
      // request.
      std::vector<std::uint64_t> used_parameters;
      auto operator<=>(const Stack&) const = default;
    };
    using Stacks = std::vector<Stack>;
    explicit State(Stacks stacks)
        : stacks_(stacks.empty()
                      ? nullptr
                      : std::make_shared<const Stacks>(std::move(stacks))) {}
    [[nodiscard]] const Stacks& Get() const {
      static const Stacks kNone;
      return stacks_ ? *stacks_ : kNone;
    }
    std::shared_ptr<const Stacks> stacks_;
  };
  using Sequence = std::vector<std::uint32_t>;
  using Rule = std::vector<Sequence>;

  // Work left for the schemas of one request, taken in their order. Beyond it
  // a strict schema is refused and a non-strict tool gets open arguments.
  // Cached grammars count too, so the outcome is a function of the request.
  struct RequestWork {
    RequestWork();
    std::uint64_t left;
  };
  // Response formats pass open_objects: as in llama.cpp, an object then admits
  // extra keys after its declared properties when additionalProperties is
  // true or a schema, or when it declares no properties. Omitting
  // additionalProperties beside properties still closes the object. Tool
  // admission and argument recovery keep closed objects.
  static std::shared_ptr<const JsonConstraint> Compile(
      const json::Value& schema, bool strict, bool open_objects = false,
      RequestWork* request = nullptr);
  static std::shared_ptr<const JsonConstraint> Object();
  // Resolve a local JSON pointer using the same rules as schema compilation.
  // Throws invalid_argument for malformed or missing references.
  static const json::Value* ResolveReference(const json::Value& root,
                                             const json::Value& reference,
                                             JsonSchemaWork& work);
  static const json::Value* ResolveReference(const json::Value& root,
                                             const json::Value& reference);
  // Native models always retain native parameter tags. Unsupported tool
  // schemas use best-effort arguments without relaxing response-format schemas.
  // Tool choice changes the call envelope, not this cached argument grammar.
  static std::shared_ptr<const JsonConstraint> ToolParameters(
      const json::Value& schema, bool strict, ToolFormat format,
      RequestWork* request = nullptr);
  // Best-effort native framing for non-strict tools with no declared argument
  // types. It preserves the model's native string/DSML typed-value semantics.
  static std::shared_ptr<const JsonConstraint> OpenToolParameters(
      ToolFormat format);
  // The same tool argument contract in a provider-described syntax; the
  // ToolFormat overloads are these for Syntax(format). Tagged arguments keep
  // the native routes above. JSON-shaped arguments compile the parameter
  // object in `syntax.values`: a schema this cannot enforce is
  // std::invalid_argument when strict; otherwise its supported parts are
  // kept, and a schema with no usable object becomes any object in that
  // syntax.
  static std::shared_ptr<const JsonConstraint> ToolParameters(
      const json::Value& schema, bool strict, const ToolSyntax& syntax,
      RequestWork* request = nullptr);
  static std::shared_ptr<const JsonConstraint> OpenToolParameters(
      const ToolSyntax& syntax);
  // Prefixes `answer` with a reasoning phase that ends at `close` (or, for a
  // grammar with `reasoning_header` calls, at a complete call header). With an
  // empty `open` the phase is already open, as when the prompt opened it. A
  // non-empty `open` is the provider's complete opener (it may span tokens and
  // include whitespace): the output either starts with it and reasons, or
  // starts with the answer; `open_required` drops the direct answer. A
  // non-zero `strict` is a length of `close`: once the phase has written that
  // much of it, it must write the rest. ConstrainChatRequest uses both for a
  // banned call after earlier ones on a runner whose grammar close extends the
  // parser's (Inkling): the thought, then a text block. An empty `close`, a
  // `strict` past its end or a required empty `open` is std::invalid_argument.
  static std::shared_ptr<const JsonConstraint> WithReasoning(
      std::shared_ptr<const JsonConstraint> answer,
      std::string_view close = "</think>", std::string_view open = {},
      std::size_t strict = 0, bool open_required = false);
  using Tool = std::pair<std::string, std::shared_ptr<const JsonConstraint>>;
  static std::shared_ptr<const JsonConstraint> WithTools(
      std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
      bool required, bool parallel = false,
      ToolFormat format = ToolFormat::kJson);
  // Tool choice for a provider-described call syntax. Argument grammars
  // normally come from ToolParameters with the same syntax.
  static std::shared_ptr<const JsonConstraint> WithTools(
      std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
      bool required, bool parallel, const ToolSyntax& syntax);
  // Free text that never writes the call marker: a request that allows no
  // calls after earlier ones, where a model that still reaches for a tool must
  // answer in text instead of returning raw call markup as content. A
  // non-empty `end` ends the text: nothing may follow it (Inkling's
  // <|end_message|>, so a second block cannot open with a function name).
  static std::shared_ptr<const JsonConstraint> WithoutTools(
      ToolFormat format = ToolFormat::kJson, std::string_view end = {});
  static std::shared_ptr<const JsonConstraint> WithoutTools(
      const ToolSyntax& syntax, std::string_view end = {});

  struct WhitespaceStyle {
    std::string after_open;
    std::string after_colon;
    std::string after_comma;
    std::string before_close;
    bool has_open{false};
    bool has_colon{false};
    bool has_comma{false};
    bool has_close{false};
  };

  // `steps`, when given, receives the expansion work of the start state.
  [[nodiscard]] State Start(std::size_t* steps = nullptr) const;
  [[nodiscard]] State Advance(const State& state, unsigned char byte) const;
  [[nodiscard]] bool Complete(const State& state) const;
  /// Deterministic literal bytes required next from `state`, stopping before
  /// any grammar choice, completion, or reasoning span. When `style` is set,
  /// optional JSON whitespace (`SPACE_RULE`) before a single forced byte is
  /// bridged using the observed formatting style.
  [[nodiscard]] std::string ForcedPrefix(const State& state,
                                         std::size_t max_bytes = 128,
                                         const WhitespaceStyle* style = nullptr,
                                         char previous_byte = '\0') const;
  [[nodiscard]] const std::string& prompt() const { return prompt_; }

private:
  JsonConstraint() = default;
  friend class JsonConstraintCompiler;
  friend class ConstraintVocabulary;
  friend class SamplerState;
  friend struct TokenConstraint;
  static std::shared_ptr<const JsonConstraint> BuildTools(
      std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
      bool required, bool parallel, const ToolSyntax* syntax,
      bool forbid_calls = false, std::string_view forbid_end = {});
  static std::shared_ptr<const JsonConstraint> NativeToolParameters(
      const json::Value& schema, bool strict, const ToolSyntax& syntax,
      JsonSchemaRegexCache& regex_cache);
  using Stack = State::Stack;
  using Stacks = State::Stacks;
  Stacks CanonicalMaskState(const Stacks& state, std::size_t token_bytes) const;
  Stacks Expand(Stacks state, std::size_t* steps = nullptr) const;
  Stacks Advance(const Stacks& state, unsigned char byte) const;
  static bool Complete(const Stacks& state);
  bool InReasoning(const Stacks& state) const;
  // Whether `state` is still in the WithReasoning phase, or its opener.
  bool InReasoning(const State& state) const;
  std::vector<Rule> rules_;
  std::vector<std::bitset<256>> classes_;
  std::vector<std::shared_ptr<const JsonSchemaLexeme>> lexemes_;
  // Only outer native parameter lists use these sets; their values remain
  // ordinary JSON/string rules, so sets never nest within a request stack.
  struct ArgumentSet {
    Sequence members;
    std::vector<std::uint64_t> required;
  };
  std::vector<ArgumentSet> argument_sets_;
  std::uint32_t root_{0};
  std::string prompt_;
  bool stop_only_when_complete_{true};
  bool automatic_tools_{false};
  std::string reasoning_tool_prefix_;
  std::uint32_t reasoning_tool_root_{0};
  // WithReasoning's rules and lexemes are numbered from these on.
  std::uint32_t reasoning_rules_{UINT32_MAX};
  std::uint32_t reasoning_lexemes_{UINT32_MAX};
  // What the schemas took to compile, an upper bound for the grammar's size.
  std::uint64_t work_{0};
};

class ConstraintVocabulary {
public:
  struct Piece {
    std::string text;
    bool stop{false};
  };
  using Reader = std::function<Piece(std::uint32_t)>;
  explicit ConstraintVocabulary(std::uint32_t size, const Reader& reader);

  [[nodiscard]] std::vector<std::uint8_t> Allowed(
      const JsonConstraint& grammar, const JsonConstraint::State& state) const;
  [[nodiscard]] JsonConstraint::State Accept(const JsonConstraint& grammar,
                                             const JsonConstraint::State& state,
                                             std::uint32_t token) const;
  [[nodiscard]] bool Allows(const JsonConstraint& grammar,
                            const JsonConstraint::State& state,
                            std::uint32_t token) const;
  /// Greedily tokenizes `bytes` through the vocabulary trie (longest allowed
  /// match per step), returning up to `max_tokens` valid continuations from
  /// `state`.
  [[nodiscard]] std::vector<std::uint32_t> TokenizeForcedPrefix(
      const JsonConstraint& grammar, const JsonConstraint::State& state,
      std::string_view bytes, std::size_t max_tokens) const;
  [[nodiscard]] std::string_view PieceText(std::uint32_t token) const noexcept {
    return token < pieces_.size() ? std::string_view(pieces_[token].text)
                                  : std::string_view{};
  }
  [[nodiscard]] std::size_t size() const { return pieces_.size(); }

private:
  friend struct TokenConstraint;
  using Stacks = JsonConstraint::State::Stacks;
  [[nodiscard]] std::vector<std::uint8_t> Allowed(const JsonConstraint& grammar,
                                                  const Stacks& state) const;
  struct Node {
    std::uint32_t child{UINT32_MAX};
    std::uint32_t sibling{UINT32_MAX};
    std::uint32_t token{UINT32_MAX};
    unsigned char byte{0};
  };
  std::vector<Node> trie_{1};
  std::vector<Piece> pieces_;
  std::vector<std::uint32_t> next_token_;
  std::vector<std::uint32_t> reasoning_boundary_tokens_;
  std::size_t max_token_bytes_{0};
};

/// A vocabulary mask packed 32 tokens per word (bit `t % 32` of word
/// `t / 32` admits token t). `restricts` is false when every token is allowed.
struct TokenBitmask {
  std::vector<std::uint32_t> words;
  bool restricts{false};
};

struct TokenConstraint {
  std::shared_ptr<const JsonConstraint> grammar;
  std::shared_ptr<const ConstraintVocabulary> vocabulary;
  [[nodiscard]] std::shared_ptr<const std::vector<std::uint8_t>> Allowed(
      const JsonConstraint::State& state) const;
  /// The packed mask of a state whose mask is already cached, without
  /// building one; null when it is not cached.
  [[nodiscard]] std::shared_ptr<const TokenBitmask> LookupCachedBitmask(
      const JsonConstraint::State& state) const;

private:
  using Stacks = JsonConstraint::State::Stacks;
  static constexpr std::size_t kMaskCacheEntries = 128;
  struct MaskEntry {
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
    std::shared_ptr<const TokenBitmask> bits;
  };
  struct CacheSlot {
    MaskEntry entry;
    std::list<Stacks>::iterator lru;
  };
  [[nodiscard]] MaskEntry LookupOrBuild(
      const JsonConstraint::State& state) const;
  mutable std::mutex mutex_;
  mutable Stacks initial_state_;
  mutable std::list<Stacks> lru_;
  mutable std::map<Stacks, CacheSlot> masks_;
};

}  // namespace gufo::sampling

#endif

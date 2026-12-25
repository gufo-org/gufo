#include "src/runtime/constraint/json_constraint.hpp"

#include <gufo/json_grammar.h>

#include <algorithm>
#include <charconv>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint_describe.hpp"
#include "src/runtime/constraint/json_unicode_sets.hpp"

namespace gufo::sampling {
namespace {

std::string_view View(const std::uint8_t* data, std::size_t len) {
  return {reinterpret_cast<const char*>(data), len};
}

GufoJsonText Text(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// One call into the Rust implementation: its callbacks, the text it writes,
// and the exceptions its status stands for.
class Call {
public:
  Call() = default;
  Call(const Call&) = delete;
  Call& operator=(const Call&) = delete;

  operator const GufoJsonCalls*() const { return &calls_; }

  static void Write(void* context, const std::uint8_t* data,
                    std::size_t len) noexcept {
    auto& call = *static_cast<Call*>(context);
    call.failure_.Guard([&] { call.text.assign(View(data, len)); });
  }

  void Check(GufoJsonStatus status) const {
    failure_.Rethrow();
    switch (status) {
      case GUFO_JSON_COMPLETE:
        return;
      case GUFO_JSON_REJECTED:
        throw std::invalid_argument("JSON Schema: " + text);
      case GUFO_JSON_EMPTY:
        throw JsonSchemaEmpty("JSON Schema: " + text);
      case GUFO_JSON_ARGUMENT:
        throw std::invalid_argument(text);
      case GUFO_JSON_UNREADABLE:
        throw std::runtime_error(text);
      case GUFO_JSON_RUNTIME:
        throw ConstraintRuntimeError(text);
      case GUFO_JSON_RANGE:
        throw std::out_of_range("token is outside the constraint vocabulary");
      case GUFO_JSON_NO_MEMORY:
        throw std::bad_alloc();
      case GUFO_JSON_STOPPED:
      case GUFO_JSON_INVALID:
      case GUFO_JSON_INTERNAL:
        break;
    }
    throw std::logic_error("JSON grammar failed");
  }

  std::string text;

private:
  static int Sets(void* context, const std::uint8_t* pattern, std::size_t len,
                  GufoJsonRangeFn add, GufoJsonStringFn add_string,
                  void* sink) noexcept {
    auto& call = *static_cast<Call*>(context);
    return call.failure_.Guard(GUFO_JSON_SET_FAILED, [&] {
      return detail::ResolveUnicodeSet(View(pattern, len), add, add_string,
                                       sink);
    });
  }

  core::ffi::CallbackFailure failure_;
  GufoJsonCalls calls_{this, Write, Sets};
};

GufoJsonToolSyntax Syntax(const JsonConstraint::ToolSyntax& syntax) {
  static const JsonConstraint::TaggedArguments kNone;
  const auto& values = syntax.values;
  const auto& tags = syntax.tagged ? *syntax.tagged : kNone;
  return {
      .open = Text(syntax.open),
      .name_prefix = Text(syntax.name_prefix),
      .name_suffix = Text(syntax.name_suffix),
      .repeat_prefix = Text(syntax.repeat_prefix),
      .repeat_suffix = Text(syntax.repeat_suffix),
      .close = Text(syntax.close),
      .call_separator = Text(syntax.call_separator),
      .block_close = Text(syntax.block_close),
      .name_delimiters = Text(syntax.name_delimiters),
      .string_open = Text(values.string_open),
      .string_close = Text(values.string_close),
      .parameter_open = Text(tags.parameter_open),
      .raw_value_open = Text(tags.raw_value_open),
      .typed_value_open = Text(tags.typed_value_open),
      .value_close = Text(tags.value_close),
      .parameter_separator = Text(tags.parameter_separator),
      .value_close_prefix = Text(tags.value_close_prefix),
      .value_close_suffix = Text(tags.value_close_suffix),
      .xml_item = Text(tags.xml_item),
      .bare_keys = values.bare_keys,
      .whitespace = values.whitespace,
      .sorted_keys = values.sorted_keys,
      .any_order_root = values.any_order_root,
      .keyword_root = values.keyword_root,
      .tagged = syntax.tagged.has_value(),
      .reasoning_header = syntax.reasoning_header,
  };
}

// The syntax of `format`, or none for the JSON envelope.
const JsonConstraint::ToolSyntax* Native(JsonConstraint::ToolFormat format) {
  return format == JsonConstraint::ToolFormat::kJson
             ? nullptr
             : &JsonConstraint::Syntax(format);
}

GufoJsonGrammar* Arguments(const json::Value& schema, bool strict,
                           const GufoJsonToolSyntax* syntax,
                           JsonConstraint::RequestWork* request) {
  const auto text = schema.dump();
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(gufo_json_grammar_arguments(Text(text), strict, syntax,
                                         request ? &request->left : nullptr,
                                         call, &grammar));
  return grammar;
}

GufoJsonGrammar* OpenArguments(const GufoJsonToolSyntax* syntax) {
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(gufo_json_grammar_open_arguments(syntax, call, &grammar));
  return grammar;
}

GufoJsonGrammar* ForbidTools(const GufoJsonToolSyntax* syntax,
                             std::string_view end) {
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(
      gufo_json_grammar_without_tools(syntax, Text(end), call, &grammar));
  return grammar;
}

}  // namespace

std::string JsonConstraint::TaggedArguments::Close(std::string_view key) const {
  return value_close_prefix.empty()
             ? value_close
             : value_close_prefix + std::string(key) + value_close_suffix;
}

const JsonConstraint::ToolSyntax& JsonConstraint::Syntax(ToolFormat format) {
  // Native envelope approach: llama.cpp common/parsers/qwen3-coder.cpp at
  // 6a2743f028f78bfb88a7189607b49bde30df3769.
  static const ToolSyntax qwen{
      .open = "<tool_call>",
      .name_prefix = "\n<function=",
      .name_suffix = ">\n",
      .close = "</function>\n</tool_call>",
      .tagged =
          TaggedArguments{
              .parameter_open = "<parameter=",
              .raw_value_open = ">\n",
              .typed_value_open = ">\n",
              .value_close = "\n</parameter>\n",
          },
      .reasoning_header = true,
  };
  if (format == ToolFormat::kQwen)
    return qwen;
  throw std::invalid_argument("the JSON tool format has no native syntax");
}

JsonConstraint::State::State(GufoJsonState* state)
    : state_(state ? std::shared_ptr<const GufoJsonState>(
                         state,
                         [](const GufoJsonState* owned) {
                           gufo_json_state_free(
                               const_cast<GufoJsonState*>(owned));
                         })
                   : nullptr) {}

bool JsonConstraint::State::Equal(const State& a, const State& b) {
  return gufo_json_state_equal(a.state_.get(), b.state_.get()) != 0;
}

JsonConstraint::JsonConstraint(std::shared_ptr<const GufoJsonGrammar> grammar)
    : grammar_(std::move(grammar)) {
  const auto info = gufo_json_grammar_info(grammar_.get());
  prompt_ = View(info.prompt.data, info.prompt.len);
  stop_only_when_complete_ = info.stop_only_when_complete != 0;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::Own(
    GufoJsonGrammar* grammar) {
  if (!grammar)
    return nullptr;
  const std::shared_ptr<const GufoJsonGrammar> handle(
      grammar, [](const GufoJsonGrammar* owned) {
        gufo_json_grammar_free(const_cast<GufoJsonGrammar*>(owned));
      });
  // An entry is only found while its object, and so the grammar, exists.
  static std::mutex mutex;
  static std::unordered_map<const void*, std::weak_ptr<const JsonConstraint>>
      known;
  const auto* id = gufo_json_grammar_info(grammar).id;
  const std::lock_guard lock(mutex);
  if (const auto found = known.find(id); found != known.end())
    if (auto constraint = found->second.lock())
      return constraint;
  std::erase_if(known, [](const auto& item) { return item.second.expired(); });
  std::shared_ptr<const JsonConstraint> constraint(new JsonConstraint(handle));
  known.insert_or_assign(id, constraint);
  return constraint;
}

JsonConstraint::RequestWork::RequestWork() : left(gufo_json_request_work()) {}

std::shared_ptr<const JsonConstraint> JsonConstraint::Compile(
    const json::Value& schema, bool strict, bool open_objects,
    RequestWork* request) {
  const auto text = schema.dump();
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(gufo_json_grammar_response(Text(text), strict, open_objects,
                                        request ? &request->left : nullptr,
                                        call, &grammar));
  return Own(grammar);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::Object() {
  static const auto object = [] {
    Call call;
    GufoJsonGrammar* grammar = nullptr;
    call.Check(gufo_json_grammar_object(call, &grammar));
    return Own(grammar);
  }();
  return object;
}

const json::Value* JsonConstraint::ResolveReference(
    const json::Value& root, const json::Value& reference) {
  struct Walk {
    core::ffi::CallbackFailure failure;
    const json::Value* target;
    static void Step(void* context, const std::uint8_t* data,
                     std::size_t len) noexcept {
      auto& walk = *static_cast<Walk*>(context);
      walk.failure.Guard([&] {
        if (walk.target)
          walk.target = Child(*walk.target, View(data, len));
      });
    }
    static const json::Value* Child(const json::Value& value,
                                    std::string_view key) {
      if (!value.is_array())
        return value.find(std::string(key));
      std::size_t index = 0;
      const auto* end = key.data() + key.size();
      const auto result = std::from_chars(key.data(), end, index);
      return result.ec == std::errc{} && result.ptr == end &&
                     index < value.size()
                 ? &value.items()[index]
                 : nullptr;
    }
  } walk{{}, &root};
  Call call;
  // A reference that is not a string is no pointer either.
  const auto status = gufo_json_reference(
      Text(reference.is_string() ? std::string_view(reference.str()) : ""),
      Walk::Step, &walk, call);
  walk.failure.Rethrow();
  // A missing value comes before a bad escape in a later segment.
  if (!walk.target)
    throw std::invalid_argument("JSON Schema: local reference does not exist");
  call.Check(status);
  return walk.target;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::ToolParameters(
    const json::Value& schema, bool strict, ToolFormat format,
    RequestWork* request) {
  if (const auto* syntax = Native(format))
    return ToolParameters(schema, strict, *syntax, request);
  return Own(Arguments(schema, strict, nullptr, request));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::ToolParameters(
    const json::Value& schema, bool strict, const ToolSyntax& syntax,
    RequestWork* request) {
  const auto native = sampling::Syntax(syntax);
  return Own(Arguments(schema, strict, &native, request));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::OpenToolParameters(
    ToolFormat format) {
  if (const auto* syntax = Native(format))
    return OpenToolParameters(*syntax);
  return Object();
}

std::shared_ptr<const JsonConstraint> JsonConstraint::OpenToolParameters(
    const ToolSyntax& syntax) {
  const auto native = sampling::Syntax(syntax);
  return Own(OpenArguments(&native));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithReasoning(
    std::shared_ptr<const JsonConstraint> answer, std::string_view close,
    std::string_view open, std::size_t strict, bool open_required) {
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(gufo_json_grammar_with_reasoning(answer->grammar_.get(),
                                              Text(close), Text(open), strict,
                                              open_required, call, &grammar));
  return Own(grammar);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::BuildTools(
    const JsonConstraint* answer, const std::vector<Tool>& tools, bool required,
    bool parallel, const ToolSyntax* syntax) {
  std::vector<GufoJsonTool> views;
  views.reserve(tools.size());
  for (const auto& [name, arguments] : tools)
    views.push_back({Text(name), arguments->grammar_.get()});
  std::optional<GufoJsonToolSyntax> native;
  if (syntax)
    native = sampling::Syntax(*syntax);
  Call call;
  GufoJsonGrammar* grammar = nullptr;
  call.Check(gufo_json_grammar_with_tools(
      answer ? answer->grammar_.get() : nullptr, views.data(), views.size(),
      required, parallel, native ? &*native : nullptr, call, &grammar));
  return Own(grammar);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, ToolFormat format) {
  return BuildTools(answer.get(), tools, required, parallel, Native(format));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, const ToolSyntax& syntax) {
  return BuildTools(answer.get(), tools, required, parallel, &syntax);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    ToolFormat format, std::string_view end) {
  if (const auto* syntax = Native(format))
    return WithoutTools(*syntax, end);
  return Own(ForbidTools(nullptr, end));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    const ToolSyntax& syntax, std::string_view end) {
  const auto native = sampling::Syntax(syntax);
  return Own(ForbidTools(&native, end));
}

JsonConstraint::State JsonConstraint::Start() const {
  Call call;
  GufoJsonState* state = nullptr;
  call.Check(gufo_json_state_start(grammar_.get(), call, &state));
  return State(state);
}

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte) const {
  Call call;
  GufoJsonState* next = nullptr;
  call.Check(gufo_json_state_advance(grammar_.get(), state.state_.get(), byte,
                                     call, &next));
  return State(next);
}

bool JsonConstraint::Complete(const State& state) const {
  return gufo_json_state_complete(state.state_.get()) != 0;
}

bool JsonConstraint::InReasoning(const State& state) const {
  return gufo_json_state_in_reasoning(grammar_.get(), state.state_.get()) != 0;
}

std::string JsonConstraint::ForcedPrefix(const State& state,
                                         std::size_t max_bytes,
                                         const WhitespaceStyle* style,
                                         char previous_byte) const {
  // A place that was seen keeps its data pointer, also with no whitespace.
  const auto seen = [](bool has, const std::string& text) {
    return has ? Text(text) : GufoJsonText{};
  };
  GufoJsonWhitespace whitespace{};
  if (style)
    whitespace = {.after_open = seen(style->has_open, style->after_open),
                  .before_close = seen(style->has_close, style->before_close),
                  .after_colon = seen(style->has_colon, style->after_colon),
                  .after_comma = seen(style->has_comma, style->after_comma)};
  Call call;
  call.Check(gufo_json_state_forced_prefix(
      grammar_.get(), state.state_.get(), max_bytes,
      style ? &whitespace : nullptr, static_cast<std::uint8_t>(previous_byte),
      Call::Write, call));
  return std::move(call.text);
}

std::string DescribeJsonConstraint(const JsonConstraint& grammar) {
  Call call;
  call.Check(
      gufo_json_grammar_describe(grammar.grammar_.get(), Call::Write, call));
  return std::move(call.text);
}

ConstraintVocabulary::ConstraintVocabulary(std::uint32_t size,
                                           const Reader& reader)
    : size_(size) {
  struct Source {
    core::ffi::CallbackFailure failure;
    const Reader& reader;
    Piece piece;
    static int Read(void* context, std::uint32_t token, GufoJsonText* text,
                    std::uint8_t* stop) noexcept {
      auto& source = *static_cast<Source*>(context);
      return source.failure.Guard(1, [&] {
        source.piece = source.reader(token);
        *text = Text(source.piece.text);
        *stop = source.piece.stop;
        return 0;
      });
    }
  } source{{}, reader, {}};
  Call call;
  GufoJsonVocabulary* vocabulary = nullptr;
  const auto status =
      gufo_json_vocabulary_new(size, Source::Read, &source, call, &vocabulary);
  source.failure.Rethrow();
  call.Check(status);
  vocabulary_ = {
      vocabulary, [](const GufoJsonVocabulary* owned) {
        gufo_json_vocabulary_free(const_cast<GufoJsonVocabulary*>(owned));
      }};
}

std::string_view ConstraintVocabulary::PieceText(
    std::uint32_t token) const noexcept {
  const auto text = gufo_json_vocabulary_text(vocabulary_.get(), token);
  return View(text.data, text.len);
}

std::vector<std::uint8_t> ConstraintVocabulary::Allowed(
    const JsonConstraint& grammar, const JsonConstraint::State& state) const {
  std::vector<std::uint8_t> mask(size());
  Call call;
  call.Check(gufo_json_vocabulary_mask(
      vocabulary_.get(), grammar.grammar_.get(), state.state_.get(),
      mask.data(), mask.size(), nullptr, nullptr, call));
  return mask;
}

bool ConstraintVocabulary::Allows(const JsonConstraint& grammar,
                                  const JsonConstraint::State& state,
                                  std::uint32_t token) const {
  Call call;
  std::uint8_t allowed = 0;
  call.Check(
      gufo_json_vocabulary_allows(vocabulary_.get(), grammar.grammar_.get(),
                                  state.state_.get(), token, call, &allowed));
  return allowed != 0;
}

JsonConstraint::State ConstraintVocabulary::Accept(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::uint32_t token) const {
  Call call;
  GufoJsonState* next = nullptr;
  call.Check(
      gufo_json_vocabulary_accept(vocabulary_.get(), grammar.grammar_.get(),
                                  state.state_.get(), token, call, &next));
  return next ? JsonConstraint::State(next) : state;
}

std::vector<std::uint32_t> ConstraintVocabulary::TokenizeForcedPrefix(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::string_view bytes, std::size_t max_tokens) const {
  // No token is empty.
  std::vector<std::uint32_t> tokens(std::min(max_tokens, bytes.size()));
  Call call;
  std::size_t count = 0;
  call.Check(gufo_json_vocabulary_tokenize(
      vocabulary_.get(), grammar.grammar_.get(), state.state_.get(),
      Text(bytes), tokens.data(), tokens.size(), call, &count));
  tokens.resize(count);
  return tokens;
}

JsonConstraint::State TokenConstraint::MaskKey(
    const JsonConstraint::State& state) const {
  Call call;
  GufoJsonState* key = nullptr;
  call.Check(gufo_json_state_mask_key(grammar->grammar_.get(),
                                      vocabulary->vocabulary_.get(),
                                      state.state_.get(), call, &key));
  return JsonConstraint::State(key);
}

const TokenConstraint::MaskEntry* TokenConstraint::Find(
    const JsonConstraint::State& state) const {
  const auto slot =
      gufo_json_masks_find(masks_.get(), grammar->grammar_.get(),
                           vocabulary->vocabulary_.get(), state.state_.get());
  return slot < entries_.size() ? &entries_[slot] : nullptr;
}

TokenConstraint::MaskEntry TokenConstraint::LookupOrBuild(
    const JsonConstraint::State& state) const {
  {
    const std::lock_guard lock(mutex_);
    if (!masks_) {
      const auto initial = MaskKey(grammar->Start());
      Call call;
      GufoJsonMasks* masks = nullptr;
      call.Check(gufo_json_masks_new(initial.state_.get(), call, &masks));
      masks_ = {masks, gufo_json_masks_free};
    }
    if (const auto* entry = Find(state))
      return *entry;
  }
  const auto key = MaskKey(state);
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(vocabulary->size());
  auto bits = std::make_shared<TokenBitmask>();
  bits->words.resize((bytes->size() + 31U) / 32U);
  std::uint8_t restricts = 0;
  Call call;
  call.Check(gufo_json_vocabulary_mask(
      vocabulary->vocabulary_.get(), grammar->grammar_.get(), key.state_.get(),
      bytes->data(), bytes->size(), bits->words.data(), &restricts, call));
  bits->restricts = restricts != 0;
  MaskEntry built{std::move(bytes), std::move(bits)};
  const std::lock_guard lock(mutex_);
  if (const auto* entry = Find(state))
    return *entry;
  entries_.resize(GUFO_JSON_MASK_SLOTS);
  const auto slot = gufo_json_masks_insert(masks_.get(), key.state_.get());
  if (slot < entries_.size())
    entries_[slot] = built;
  return built;
}

std::shared_ptr<const std::vector<std::uint8_t>> TokenConstraint::Allowed(
    const JsonConstraint::State& state) const {
  return LookupOrBuild(state).bytes;
}

std::shared_ptr<const TokenBitmask> TokenConstraint::LookupCachedBitmask(
    const JsonConstraint::State& state) const {
  const std::lock_guard lock(mutex_);
  const auto* entry = Find(state);
  return entry ? entry->bits : nullptr;
}

}  // namespace gufo::sampling

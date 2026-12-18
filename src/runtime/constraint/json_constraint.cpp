#include "src/runtime/constraint/json_constraint.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <charconv>
#include <cmath>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "src/formats/json/cpp/json_number_limits.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint_describe.hpp"
#include "src/runtime/constraint/json_schema_grammar_cache.hpp"
#include "src/runtime/constraint/json_schema_regex_cache.hpp"

namespace gufo::sampling {
namespace {
constexpr std::uint32_t kTerminal = 1U << 31;
constexpr std::uint32_t kLexeme = 1U << 30;
constexpr std::uint32_t kArguments = 1U << 29;
constexpr std::uint32_t kLeaf = kTerminal | kLexeme;
constexpr std::size_t kMaxSchemaBytes = 2 * 1024 * 1024;
constexpr std::size_t kMaxRules = 262144;
constexpr std::size_t kMaxDepth = 16;
constexpr std::size_t kMaxStates = 8192;
constexpr std::size_t kMaxStack = 16384;
constexpr std::size_t kMaxWork = 2000000;
// Schema intersections one compiler may form. Each distributes sibling
// constraints into a copy of its operands, so a chain of definitions that
// reference one another several times expands exponentially before the rule
// limit can see it. Schemas within the rule limit form a few per rule.
constexpr std::size_t kMaxConjunctions = 8 * kMaxRules;

[[noreturn]] void Invalid(std::string_view message) {
  throw std::invalid_argument("JSON Schema: " + std::string(message));
}

// Keywords that describe a schema without constraining its values (JSON
// Schema 2020-12 core 8.1.1/8.3 and meta-data vocabulary 9), accepted even in
// strict mode. The Vercel AI SDK always sends "$schema" (#1057).
bool Annotation(std::string_view key) {
  // OpenAPI's "discriminator" (written by Pydantic) names the property a
  // discriminated oneOf already constrains.
  static constexpr std::array<std::string_view, 10> keys{
      "title",    "description", "$schema",  "$comment",  "default",
      "examples", "deprecated",  "readOnly", "writeOnly", "discriminator"};
  return std::ranges::find(keys, key) != keys.end();
}

// Some unsupported applicators admit fields outside "properties". Ignoring
// them must not turn a best-effort tool into a closed, empty object.
bool HasPropertySchemas(const json::Value& schema) {
  for (const auto* name :
       {"patternProperties", "dependentSchemas", "dependencies", "if", "then",
        "else", "oneOf", "allOf"}) {
    if (const auto* value = schema.find(name); value && !value->empty())
      return true;
  }
  return false;
}

bool AdmitsExtraProperties(const json::Value& schema) {
  if (HasPropertySchemas(schema))
    return true;
  const auto* unevaluated = schema.find("unevaluatedProperties");
  return unevaluated && (!unevaluated->is_bool() || unevaluated->as_bool());
}

bool ClosedProperties(const json::Value& schema, bool best_effort) {
  if (best_effort && AdmitsExtraProperties(schema))
    return false;
  const auto* extra = schema.find("additionalProperties");
  if (extra)
    return extra->is_bool() && !extra->as_bool();
  const auto* unevaluated = schema.find("unevaluatedProperties");
  return best_effort && unevaluated && unevaluated->is_bool() &&
         !unevaluated->as_bool();
}

std::string RegexLiteral(std::string_view text) {
  std::string result;
  for (unsigned char byte : text) {
    if (byte < 0x20) {
      constexpr char hex[] = "0123456789abcdef";
      result += "\\x";
      result += hex[byte >> 4];
      result += hex[byte & 15];
    } else {
      if (std::string_view("^$\\.*+?()[]{}|/").find(byte) !=
          std::string_view::npos)
        result += '\\';
      result += static_cast<char>(byte);
    }
  }
  return result;
}
}  // namespace

const json::Value* JsonConstraint::ResolveReference(
    const json::Value& root, const json::Value& reference) {
  if (!reference.is_string() ||
      (reference.str() != "#" && !reference.str().starts_with("#/")))
    Invalid("only local JSON pointer references are supported");
  const auto* target = &root;
  std::string_view pointer(reference.str());
  pointer.remove_prefix(1);
  while (!pointer.empty()) {
    pointer.remove_prefix(1);
    const auto slash = pointer.find('/');
    const auto segment = pointer.substr(0, slash);
    std::string decoded;
    for (std::size_t i = 0; i < segment.size(); ++i) {
      if (segment[i] == '~') {
        if (++i == segment.size() || (segment[i] != '0' && segment[i] != '1'))
          Invalid("invalid JSON pointer escape");
        decoded += segment[i] == '0' ? '~' : '/';
      } else
        decoded += segment[i];
    }
    if (target->is_array()) {
      std::size_t index = 0;
      const auto result = std::from_chars(
          decoded.data(), decoded.data() + decoded.size(), index);
      target = result.ec == std::errc{} &&
                       result.ptr == decoded.data() + decoded.size() &&
                       index < target->size()
                   ? &target->items()[index]
                   : nullptr;
    } else
      target = target->find(decoded);
    if (!target)
      Invalid("local reference does not exist");
    if (slash == std::string_view::npos)
      break;
    pointer.remove_prefix(slash);
  }
  return target;
}

class JsonConstraintCompiler {
public:
  // DescribeJsonConstraint's text; the compiler may read the grammar.
  static std::string Describe(const JsonConstraint& grammar);
  using Sequence = JsonConstraint::Sequence;
  using Rule = JsonConstraint::Rule;
  // `values` spells the compiled values; the default is JSON.
  explicit JsonConstraintCompiler(const json::Value& schema, bool strict,
                                  bool tool = false,
                                  bool open_response_objects = false,
                                  JsonConstraint::ValueSyntax values = {},
                                  JsonSchemaRegexCache* regex_cache = nullptr)
      : schema_(schema),
        strict_(strict),
        open_objects_(tool && !strict),
        open_response_objects_(open_response_objects),
        values_(std::move(values)),
        regex_cache_(regex_cache ? regex_cache : &owned_regex_cache_) {
    // Every schema starts with the same JSON rules. Leave room for the
    // character classes that immediately follow the 256 literal bytes.
    grammar_->classes_.reserve(256 + 32);
    grammar_->classes_.resize(256);
    for (unsigned i = 0; i < 256; ++i)
      grammar_->classes_[i].set(i);
    grammar_->rules_.reserve(128);
    ws_ = Optional(Lexeme(JsonSchemaLexeme::Whitespace()));
    const auto digits = Class("0123456789");
    const auto hex = Class("0123456789abcdefABCDEF");
    const auto hex_tail = Seq({hex, hex});
    const auto unicode = Alt({
        Seq({Class("0123456789abcefABCEF"), hex, hex, hex}),
        Seq({Class("dD"), Class("01234567"), hex_tail}),
        Seq({Class("dD"), Class("89abAB"), hex_tail, Literal("\\u"),
             Class("dD"), Class("cdefCDEF"), hex_tail}),
    });
    const auto continuation = Range(0x80, 0xbf);
    const auto character = Alt({
        Range(0x20, 0x21),
        Range(0x23, 0x5b),
        Range(0x5d, 0x7f),
        Seq({Range(0xc2, 0xdf), continuation}),
        Seq({Byte(0xe0), Range(0xa0, 0xbf), continuation}),
        Seq({Range(0xe1, 0xec), continuation, continuation}),
        Seq({Byte(0xed), Range(0x80, 0x9f), continuation}),
        Seq({Range(0xee, 0xef), continuation, continuation}),
        Seq({Byte(0xf0), Range(0x90, 0xbf), continuation, continuation}),
        Seq({Range(0xf1, 0xf3), continuation, continuation, continuation}),
        Seq({Byte(0xf4), Range(0x80, 0x8f), continuation, continuation}),
        Seq({Byte('\\'), Class("\"\\/bfnrt")}),
        Seq({Literal("\\u"), unicode}),
    });
    string_ = Seq({Byte('"'), Repeat(character), Byte('"')});
    // As in llama.cpp, the exponent is also an integral part.
    constexpr auto kDigits = kMaxJsonNumberDigits;
    const auto positive =
        Alt({Byte('0'), Seq({Range('1', '9'), AtMost(digits, kDigits - 1)})});
    integer_ = Seq({Optional(Byte('-')), positive});
    const auto fraction = Seq({Byte('.'), digits, AtMost(digits, kDigits - 1)});
    const auto exponent = Seq({Class("eE"), Optional(Class("+-")), positive});
    number_ = Seq({integer_, Optional(fraction), Optional(exponent)});
    bool_ = Alt({Literal("true"), Literal("false")});
    null_ = Literal("null");
    key_ = string_;
    if (values_.string_open.empty() != values_.string_close.empty())
      Invalid("string delimiters must both be set or both be empty");
    if (!values_.whitespace)
      ws_ = Seq({});
    if (!values_.string_open.empty() && !values_.keyword_root)
      string_ = StringValue(json::Value::object());
    if (values_.bare_keys)
      key_ = BareKey({});
    if (values_.keyword_root && (values_.string_open.size() != 1 ||
                                 values_.string_open != values_.string_close))
      Invalid("keyword arguments quote strings with one byte");
  }

  std::shared_ptr<const JsonConstraint> Compile(
      bool object_only, bool ignore_unknown_keys = false) {
    ignore_unknown_keys_ = ignore_unknown_keys && open_objects_;
    if (object_only && values_.keyword_root) {
      grammar_->root_ = Seq({ws_, GenericKeywords(), ws_});
      grammar_->prompt_ = "Respond with keyword arguments.";
    } else if (object_only) {
      grammar_->root_ = Seq({ws_, GenericObject(kMaxDepth), ws_});
      grammar_->prompt_ = "Respond with a single valid JSON object.";
    } else {
      const auto* root = &schema_;
      std::set<const json::Value*> roots;
      while (const auto* reference = root->find("$ref")) {
        if (!roots.insert(root).second)
          Invalid("root reference cycle");
        root = Reference(*reference);
      }
      // An anyOf whose every branch is an object is an object too: agent
      // frameworks send one branch per tool, Pydantic a discriminated oneOf.
      // A branch without a type takes the object type of the schema around
      // it, as Visit conjoins them. References make the schema a DAG: memoize
      // each node so the walk stays linear in the schema, not exponential in
      // its depth.
      std::map<std::tuple<const json::Value*, bool, std::size_t>, bool> known;
      const auto object_root = [&](const auto& self, const json::Value& node,
                                   bool inherited, std::size_t depth) -> bool {
        const json::Value* schema = &node;
        std::set<const json::Value*> seen;
        while (schema->is_object()) {
          const auto* reference = schema->find("$ref");
          if (!reference)
            break;
          if (!seen.insert(schema).second)
            Invalid("root reference cycle");
          schema = Reference(*reference);
        }
        if (depth > 16 || !schema->is_object())
          return false;
        const auto key = std::tuple(schema, inherited, depth);
        if (const auto found = known.find(key); found != known.end())
          return found->second;
        const auto* type = schema->find("type");
        if (type && !IsObjectType(*type))
          return known[key] = false;
        const auto* any = schema->find("anyOf");
        if (const auto* one = schema->find("oneOf");
            !any && one && Discriminated(*one, type || inherited))
          any = one;
        if (!any)
          return known[key] = type || inherited;
        return known[key] =
                   any->is_array() && !any->empty() &&
                   std::ranges::all_of(any->items(), [&](const auto& branch) {
                     return self(self, branch, type || inherited, depth + 1);
                   });
      };
      if (!object_root(object_root, *root, false, 0))
        Invalid("the root must have type object, or be an anyOf of objects");
      grammar_->root_ = Seq({ws_, Visit(schema_, 0), ws_});
      grammar_->prompt_ =
          "Respond with a single JSON object matching this JSON Schema:\n" +
          schema_.dump();
    }
    return Finish();
  }

private:
  std::shared_ptr<const JsonConstraint> Finish() {
    // Native parameters need the same productivity check as JSON. Otherwise
    // an impossible required field can admit its tag and then dead-end.
    // A recursive schema must have a finite witness. References that recurse
    // without first consuming input are invalid for a predictive grammar.
    std::vector<bool> productive(grammar_->rules_.size()), nullable(productive);
    const auto is_productive = [&](std::uint32_t symbol) {
      if (symbol & kLeaf)
        return true;
      if (symbol & kArguments) {
        const auto& arguments =
            grammar_->argument_sets_.at(symbol & ~kArguments);
        for (std::size_t i = 0; i < arguments.members.size(); ++i)
          if ((arguments.required[i / 64] & (1ULL << (i % 64))) &&
              !productive[arguments.members[i]])
            return false;
        return true;
      }
      return static_cast<bool>(productive[symbol]);
    };
    const auto is_nullable = [&](std::uint32_t symbol) {
      if (symbol & kLeaf)
        return false;
      if (symbol & kArguments) {
        const auto& arguments =
            grammar_->argument_sets_.at(symbol & ~kArguments);
        // Every member starts with a nonempty native parameter tag.
        return std::ranges::all_of(arguments.required,
                                   [](auto word) { return word == 0; });
      }
      return static_cast<bool>(nullable[symbol]);
    };
    bool changed = true;
    while (changed) {
      changed = false;
      for (std::size_t id = 0; id < grammar_->rules_.size(); ++id) {
        for (const auto& sequence : grammar_->rules_[id]) {
          const bool p = std::ranges::all_of(sequence, is_productive);
          const bool n = std::ranges::all_of(sequence, is_nullable);
          changed |= (p && !productive[id]) || (n && !nullable[id]);
          productive[id] = productive[id] || p;
          nullable[id] = nullable[id] || n;
        }
      }
    }
    std::vector<unsigned char> visited(grammar_->rules_.size());
    auto check = [&](auto&& self, std::uint32_t id) -> void {
      if (visited[id] == 1)
        Invalid("reference cycle does not consume input");
      if (visited[id] == 2)
        return;
      visited[id] = 1;
      for (const auto& sequence : grammar_->rules_[id]) {
        for (const auto symbol : sequence) {
          if (symbol & kLeaf)
            break;
          if (symbol & kArguments) {
            for (const auto member :
                 grammar_->argument_sets_.at(symbol & ~kArguments).members)
              self(self, member);
          } else {
            self(self, symbol);
          }
          if (!is_nullable(symbol))
            break;
        }
      }
      visited[id] = 2;
    };
    for (std::size_t id = 0; id < grammar_->rules_.size(); ++id)
      check(check, id);
    if (!productive[grammar_->root_])
      throw JsonSchemaEmpty("JSON Schema: schema has no finite value");
    // Discard impossible alternatives before they can admit dead prefixes.
    for (auto& rule : grammar_->rules_)
      std::erase_if(rule, [&](const auto& sequence) {
        return std::ranges::any_of(
            sequence, [&](auto symbol) { return !is_productive(symbol); });
      });
    (void)grammar_->Start();
    return std::move(grammar_);
  }

public:
  std::shared_ptr<const JsonConstraint> ToolParameters(
      const JsonConstraint::TaggedArguments& tags, bool best_effort = false) {
    ignore_unknown_keys_ = best_effort && !strict_;
    // Native envelope/typed-parameter approach: llama.cpp common/parsers/
    // qwen3-coder.cpp and deepseek.cpp at
    // 6a2743f028f78bfb88a7189607b49bde30df3769. Unlike an injected JSON
    // envelope, this retains the syntax already taught by each model's chat
    // template.
    const bool untyped_tags = tags.raw_value_open == tags.typed_value_open;
    const auto* root = NativeSchema(schema_);
    if (!root)
      return {};
    // Object-level unions/finite values need the loose native route.
    if (root->member_str("type") != "object" || root->contains("anyOf") ||
        root->contains("const") || root->contains("enum"))
      return {};
    const auto* properties = root->find("properties");
    if (!properties || !properties->is_object())
      return {};
    const bool open = !strict_ && !ClosedProperties(*root, best_effort) &&
                      (root->contains("additionalProperties") ||
                       (best_effort && AdmitsExtraProperties(*root)));
    // Qwen has no type flag for wildcard parameters. Unknown names are text
    // in its parser: emitting native tags would turn 1/true/null/[]/{} into
    // strings. Preserve JSON types instead of guessing from their spelling.
    if (open && untyped_tags)
      return {};
    if (const auto* extra = root->find("additionalProperties");
        extra && !extra->is_bool() &&
        !(best_effort && AdmitsExtraProperties(*root)))
      return {};
    std::set<std::string> required;
    if (const auto* fields = root->find("required")) {
      if (!fields->is_array())
        return {};
      for (const auto& field : fields->items()) {
        if (!field.is_string() || !properties->contains(field.str()))
          return {};
        required.insert(field.str());
      }
    }
    std::vector<std::pair<std::string, std::uint32_t>> members;
    for (const auto& [name, original] : properties->members()) {
      if (name.empty() || name.find_first_of("<>\"=\r\n") != std::string::npos)
        return {};
      // The loose route handles literal names outside this simple subset.
      if (untyped_tags && (std::string_view(" \t\f\v").find(name.front()) !=
                               std::string_view::npos ||
                           std::string_view(" \t\f\v").find(name.back()) !=
                               std::string_view::npos))
        return {};
      const std::string close = tags.Close(name);
      // A typeless const/enum takes the types of its values, as in Visit.
      const auto* native = NativeSchema(original);
      const auto* schema = native ? &ValueTyped(*native) : nullptr;
      const auto* type = schema ? schema->find("type") : nullptr;
      if (!type || !type->is_string() || schema->contains("anyOf")) {
        // Strict unions use the loose native route below.
        if (strict_)
          return {};
        // Agent harnesses routinely declare unions. Switching the whole
        // request to a JSON envelope contradicts the chat template and the
        // native calls in history; long conversations then mix both syntaxes
        // (#383). Keep native framing as llama.cpp common/parsers/
        // qwen3-coder.cpp does at 46ca246de: a union admitting strings is raw
        // text, and the HTTP parser tries its typed alternatives first.
        const auto types = ValueTypes(original);
        if (types.none())
          return {};
        const bool text = types[kStringType];
        std::uint32_t typed = 0;
        if (!text || !untyped_tags) {
          bool supported = true;
          try {
            auto probe = JsonConstraintCompiler(schema_, strict_, true, false,
                                                {}, regex_cache_);
            probe.ignore_unknown_keys_ = ignore_unknown_keys_;
            (void)probe.Visit(original, 1);
          } catch (const std::invalid_argument&) {
            supported = false;
          }
          typed = supported ? Visit(original, 1) : GenericValue(kMaxDepth);
        }
        const auto raw = Optional(
            Lexeme(JsonSchemaLexeme::RawString(json::Value::object(), close)));
        std::uint32_t value;
        if (untyped_tags) {
          value =
              Seq({Literal(tags.parameter_open + name + tags.raw_value_open),
                   text ? raw : typed});
        } else {
          const auto open = tags.parameter_open + name;
          Sequence choices;
          if (text)
            choices.push_back(Seq({Literal(open + tags.raw_value_open), raw}));
          if (types.count() > (text ? 1U : 0U))
            choices.push_back(
                Seq({Literal(open + tags.typed_value_open), typed}));
          value = Alt(choices);
        }
        members.emplace_back(
            name, Seq({value, Literal(close + tags.parameter_separator)}));
        continue;
      }
      const bool string = type->str() == "string";
      std::uint32_t value;
      if (string) {
        Sequence choices;
        if (schema->contains("const") || schema->contains("enum")) {
          auto values = schema->contains("enum")
                            ? schema->find("enum")->items()
                            : json::Value::Array{*schema->find("const")};
          for (const auto& item : values) {
            if ((item.str() + close).find(close) != item.str().size())
              return {};
            if (ValueFor(*schema, item))
              choices.push_back(Literal(item.str()));
          }
          value = Alt(choices);
        } else {
          // A regex may require the raw parameter delimiter itself. Its
          // intersection with native framing could then be empty even though
          // the JSON schema is satisfiable. Use the loose native route.
          if (schema->contains("pattern"))
            return {};
          const auto matcher =
              regex_cache_->RawString(StringPredicate(*schema), close);
          value = Lexeme(matcher);
          if (matcher->Check("").complete)
            value = Optional(value);
        }
      } else if (best_effort) {
        // An unsupported keyword elsewhere must not erase this parameter's
        // supported nested constraints. Probe separately: a failed Visit can
        // leave unfinished recursive rules in its compiler.
        bool supported = true;
        try {
          auto probe = JsonConstraintCompiler(schema_, strict_, true, false, {},
                                              regex_cache_);
          probe.ignore_unknown_keys_ = ignore_unknown_keys_;
          (void)probe.Visit(original, 1);
        } catch (const std::invalid_argument&) {
          supported = false;
        }
        value = supported                 ? Visit(original, 1)
                : type->str() == "array"  ? GenericArray(kMaxDepth)
                : type->str() == "object" ? GenericObject(kMaxDepth)
                                          : Primitive(type->str());
      } else {
        value = Visit(original, 1);
      }
      const auto open = tags.parameter_open + name +
                        (string ? tags.raw_value_open : tags.typed_value_open);
      members.emplace_back(name,
                           Seq({Literal(open), value,
                                Literal(close + tags.parameter_separator)}));
    }
    const auto body = Arguments(members, required);
    grammar_->root_ =
        open ? Seq({body, Repeat(OpenToolParameter(tags, *properties))}) : body;
    return Finish();
  }

  // Native parameters for schemas ToolParameters cannot enforce exactly, as
  // llama.cpp common/parsers/qwen3-coder.cpp and deepseek.cpp build them: only
  // the root object's declared properties are parameters, a parameter
  // admitting strings is raw text, and other values follow the supported parts
  // of their schema. The request keeps the template's native syntax instead of
  // a JSON envelope.
  std::shared_ptr<const JsonConstraint> LooseToolParameters(
      const JsonConstraint::TaggedArguments& tags) {
    ignore_unknown_keys_ = true;
    const bool qwen = tags.raw_value_open == tags.typed_value_open;
    const std::string key_end =
        tags.raw_value_open.substr(0, 1) + std::string("\r\n");
    // A root reference is followed as ToolParameters does; other roots that
    // are not objects declare no parameters, as in llama.cpp.
    const auto* root = &schema_;
    std::set<const json::Value*> seen;
    while (const auto* reference = root->find("$ref")) {
      if (!seen.insert(root).second)
        break;
      try {
        root = Reference(*reference);
      } catch (const std::invalid_argument&) {
        break;
      }
    }
    const auto* properties = root->find("properties");
    if (!properties || !properties->is_object() || root->contains("oneOf") ||
        root->contains("const") || root->contains("enum"))
      properties = nullptr;
    std::set<std::set<std::string>> required_alternatives;
    if (const auto* any = root->find("anyOf")) {
      if (properties)
        required_alternatives =
            RequiredAlternatives(*any, *properties, key_end);
      if (required_alternatives.empty())
        properties = nullptr;
    }
    std::set<std::string> required;
    if (const auto* fields = root->find("required");
        properties && fields && fields->is_array())
      for (const auto& field : fields->items())
        if (field.is_string() && properties->contains(field.str()))
          required.insert(field.str());
    static const auto kNone = json::Value::object();
    std::vector<std::pair<std::string, std::uint32_t>> members;
    for (const auto& [name, original] :
         (properties ? *properties : kNone).members()) {
      // A name holding the tag's own delimiter cannot be read back. Other
      // names, including surrounding spaces, are written literally as llama.cpp
      // does; the parser matches declared names exactly.
      if (name.empty() || name.find_first_of(key_end) != std::string::npos) {
        required.erase(name);
        continue;
      }
      const std::string close = tags.Close(name);
      auto types = ValueTypes(original);
      if (types.none())
        types.set();
      const bool text = types[kStringType];
      std::uint32_t typed = 0;
      if (!text || !qwen) {
        // Probe separately, including productivity: an unsatisfiable value
        // is guidance here and must not make the whole tool uncallable.
        bool supported = true;
        try {
          auto probe = JsonConstraintCompiler(schema_, strict_, true, false, {},
                                              regex_cache_);
          probe.ignore_unknown_keys_ = true;
          probe.grammar_->root_ = probe.Visit(original, 1);
          (void)probe.Finish();
        } catch (const std::invalid_argument&) {
          supported = false;
        }
        typed = supported ? Visit(original, 1) : GenericValue(kMaxDepth);
      }
      auto raw = Optional(
          Lexeme(JsonSchemaLexeme::RawString(json::Value::object(), close)));
      // A plain string keeps the finite values, lengths and formats
      // ToolParameters enforces, so another parameter needing this route
      // never relaxes it. Patterns stay raw, as on both routes.
      if (types.count() == 1 && text) {
        try {
          const auto* native = NativeSchema(original);
          const auto* schema = native ? &ValueTyped(*native) : nullptr;
          const auto* type = schema ? schema->find("type") : nullptr;
          if (type && type->is_string() && type->str() == "string" &&
              !schema->contains("anyOf") && !schema->contains("pattern")) {
            if (schema->contains("const") || schema->contains("enum")) {
              const auto values =
                  schema->contains("enum")
                      ? schema->find("enum")->items()
                      : json::Value::Array{*schema->find("const")};
              Sequence choices;
              bool literal = true;
              for (const auto& item : values) {
                literal = literal && item.is_string() &&
                          (item.str() + close).find(close) == item.str().size();
                if (literal && ValueFor(*schema, item))
                  choices.push_back(Literal(item.str()));
              }
              if (literal && !choices.empty())
                raw = Alt(choices);
            } else {
              const auto matcher =
                  regex_cache_->RawString(StringPredicate(*schema), close);
              raw = matcher->Check("").complete ? Optional(Lexeme(matcher))
                                                : Lexeme(matcher);
            }
          }
        } catch (const std::invalid_argument&) {
        }
      }
      std::uint32_t value;
      if (qwen) {
        value = Seq({Literal(tags.parameter_open + name + tags.raw_value_open),
                     text ? raw : typed});
      } else {
        const auto open = tags.parameter_open + name;
        Sequence choices;
        if (text)
          choices.push_back(Seq({Literal(open + tags.raw_value_open), raw}));
        if (types.count() > (text ? 1U : 0U))
          choices.push_back(
              Seq({Literal(open + tags.typed_value_open), typed}));
        value = Alt(choices);
      }
      members.emplace_back(
          name, Seq({value, Literal(close + tags.parameter_separator)}));
    }
    grammar_->root_ = Arguments(members, required, required_alternatives);
    return Finish();
  }

  std::shared_ptr<const JsonConstraint> OpenToolParameters(
      const JsonConstraint::TaggedArguments& tags) {
    grammar_->root_ = Repeat(OpenToolParameter(tags, json::Value::object()));
    return Finish();
  }

private:
  // Tagged parsers get field types from the root properties. Alternatives
  // here can change only which of those fields must occur.
  static std::set<std::set<std::string>> RequiredAlternatives(
      const json::Value& any, const json::Value& properties,
      std::string_view key_end) {
    if (!any.is_array())
      return {};
    std::set<std::set<std::string>> alternatives;
    for (const auto& branch : any.items()) {
      if (!branch.is_object() ||
          std::ranges::any_of(branch.members(), [](const auto& member) {
            return member.first != "required" && !Annotation(member.first);
          }))
        return {};
      std::set<std::string> names;
      if (const auto* fields = branch.find("required")) {
        if (!fields->is_array())
          return {};
        for (const auto& name : fields->items()) {
          if (!name.is_string() || !properties.contains(name.str()) ||
              name.str().empty() ||
              name.str().find_first_of(key_end) != std::string::npos)
            return {};
          names.insert(name.str());
        }
      }
      alternatives.insert(std::move(names));
    }
    return alternatives;
  }

  // Native models choose argument order. Keep the small-object grammar, but
  // represent wide objects with a request-local subset instead of compiling
  // all 2^N subsets or forcing declaration order. Required fields and one-use
  // parameter names keep the same contract in both representations.
  std::uint32_t Arguments(
      const std::vector<std::pair<std::string, std::uint32_t>>& members,
      const std::set<std::string>& required,
      const std::set<std::set<std::string>>& required_alternatives = {}) {
    if (members.size() > 10) {
      if (!required_alternatives.empty()) {
        std::set<std::set<std::string>> remaining;
        for (auto names : required_alternatives) {
          std::erase_if(
              names, [&](const auto& name) { return required.contains(name); });
          if (names.empty())
            return Arguments(members, required);
          remaining.insert(std::move(names));
        }
        // Wide lists have a request-local state per alternative. Bound the
        // initial expansion to the same budget as the ordinary matcher.
        if (remaining.size() > kMaxStates / members.size())
          Invalid("native argument alternatives exceed the state limit");
        Sequence alternatives;
        for (auto names : remaining) {
          names.insert(required.begin(), required.end());
          alternatives.push_back(Arguments(members, names));
        }
        return Alt(alternatives);
      }
      JsonConstraint::ArgumentSet arguments;
      arguments.required.resize((members.size() + 63) / 64);
      for (std::size_t i = 0; i < members.size(); ++i) {
        arguments.members.push_back(members[i].second);
        if (required.contains(members[i].first))
          arguments.required[i / 64] |= 1ULL << (i % 64);
      }
      const auto id = grammar_->argument_sets_.size();
      grammar_->argument_sets_.push_back(std::move(arguments));
      return Seq({static_cast<std::uint32_t>(kArguments | id)});
    }
    const auto mask = [&](const std::set<std::string>& names) {
      unsigned result = 0;
      for (unsigned i = 0; i < members.size(); ++i)
        if (names.contains(members[i].first))
          result |= 1U << i;
      return result;
    };
    const auto common = mask(required);
    std::set<unsigned> requirements;
    for (const auto& names : required_alternatives)
      requirements.insert(common | mask(names));
    if (requirements.empty())
      requirements.insert(common);
    std::map<unsigned, std::uint32_t> suffixes;
    auto suffix = [&](auto&& self, unsigned used) -> std::uint32_t {
      if (auto found = suffixes.find(used); found != suffixes.end())
        return found->second;
      Rule alternatives;
      for (unsigned i = 0; i < members.size(); ++i) {
        if (used & (1U << i))
          continue;
        alternatives.push_back(
            {members[i].second, self(self, used | (1U << i))});
      }
      if (std::ranges::any_of(requirements, [&](unsigned needed) {
            return (used & needed) == needed;
          }))
        alternatives.push_back({});
      return suffixes[used] = New(std::move(alternatives));
    };
    return suffix(suffix, 0);
  }

  std::uint32_t OpenToolParameter(const JsonConstraint::TaggedArguments& tags,
                                  const json::Value& properties) {
    const bool qwen = tags.raw_value_open == tags.typed_value_open;
    // Dynamic names must survive the native parser's trimming and cannot
    // contain tag/attribute delimiters. Values retain literal UTF-8 text.
    auto name_schema = json::parse(
        R"({"type":"string","pattern":"^[^<>\"=\\s](?:[^<>\"=\\r\\n]*[^<>\"=\\s])?$"})");
    if (!properties.empty()) {
      std::string excluded = "^(?!(?:";
      bool separator = false;
      for (const auto& [name, value] : properties.members()) {
        (void)value;
        if (separator)
          excluded += '|';
        separator = true;
        excluded += RegexLiteral(name);
      }
      excluded += ")$)";
      name_schema["pattern"] =
          excluded + name_schema.find("pattern")->str().substr(1);
    }
    const auto name = Lexeme(JsonSchemaLexeme::RawString(
        name_schema, tags.raw_value_open.substr(0, 1)));
    // A per-key closer cannot be tied to a name the grammar does not know:
    // raw text ends at its prefix and the closer admits any such name.
    const bool keyed = !tags.value_close_prefix.empty();
    const std::string& close =
        keyed ? tags.value_close_prefix : tags.value_close;
    const auto raw = Optional(
        Lexeme(JsonSchemaLexeme::RawString(json::Value::object(), close)));
    const auto value = qwen ? Seq({Literal(tags.raw_value_open), raw})
                            : Alt({Seq({Literal(tags.raw_value_open), raw}),
                                   Seq({Literal(tags.typed_value_open),
                                        GenericValue(kMaxDepth)})});
    const auto& suffix = tags.value_close_suffix;
    const auto parameter = Literal(tags.parameter_open);
    const auto closer = keyed
                            ? Seq({Literal(close),
                                   Lexeme(JsonSchemaLexeme::RawString(
                                       name_schema, suffix.substr(0, 1))),
                                   Literal(suffix + tags.parameter_separator)})
                            : Literal(close + tags.parameter_separator);
    return Seq({parameter, name, value, closer});
  }

  // JSON value kinds a parameter admits, as llama.cpp common/json-schema.cpp
  // value_types() computes them: unions add, untyped schemas admit all.
  static constexpr std::size_t kStringType = 0;
  using ValueTypeSet = std::bitset<6>;
  // Kinds already computed for a union or intersection during one call, by
  // schema node and the depth it was reached at. Within a call the result is
  // a function of these alone, so a definition that a union or intersection
  // names many times (or that names itself) is classified once per depth
  // instead of once per path: the work stays polynomial in the schema size
  // and every answer, including the depth cap's, is unchanged.
  using ValueTypeMemo =
      std::map<std::pair<const json::Value*, std::size_t>, ValueTypeSet>;
  ValueTypeSet ValueTypes(const json::Value& schema) const {
    ValueTypeMemo memo;
    return ValueTypes(schema, 0, memo);
  }
  ValueTypeSet ValueTypes(const json::Value& schema, std::size_t depth,
                          ValueTypeMemo& memo) const {
    static constexpr std::array<std::string_view, 6> kNames{
        "string", "number", "boolean", "null", "array", "object"};
    const auto of = [&](const json::Value& value) {
      ValueTypeSet types;
      types.set(value.is_string()   ? 0
                : value.is_number() ? 1
                : value.is_bool()   ? 2
                : value.is_null()   ? 3
                : value.is_array()  ? 4
                                    : 5);
      return types;
    };
    if (schema.is_bool())
      return schema.as_bool() ? ValueTypeSet().set() : ValueTypeSet();
    if (!schema.is_object() || depth > kMaxDepth)
      return ValueTypeSet().set();
    if (const auto* reference = schema.find("$ref")) {
      try {
        if (const auto* target = Reference(*reference))
          return ValueTypes(*target, depth + 1, memo);
      } catch (const std::invalid_argument&) {
      }
      return ValueTypeSet().set();
    }
    if (const auto* value = schema.find("const"))
      return of(*value);
    if (const auto* values = schema.find("enum");
        values && values->is_array()) {
      ValueTypeSet types;
      for (const auto& value : values->items())
        types |= of(value);
      return types;
    }
    if (const auto* type = schema.find("type")) {
      ValueTypeSet types;
      const auto add = [&](const json::Value& name) {
        if (!name.is_string())
          return;
        const auto spelling = name.str() == "integer" ? "number" : name.str();
        for (std::size_t i = 0; i < kNames.size(); ++i)
          types[i] = types[i] || kNames[i] == spelling;
      };
      if (type->is_array())
        for (const auto& name : type->items())
          add(name);
      else
        add(*type);
      return types;
    }
    const std::pair key{&schema, depth};
    for (const auto* name : {"anyOf", "oneOf"}) {
      if (const auto* choices = schema.find(name);
          choices && choices->is_array()) {
        if (const auto found = memo.find(key); found != memo.end())
          return found->second;
        ValueTypeSet types;
        for (const auto& choice : choices->items())
          types |= ValueTypes(choice, depth + 1, memo);
        return memo[key] = types;
      }
    }
    if (schema.contains("properties") ||
        (schema.contains("additionalProperties") &&
         !(schema.find("additionalProperties")->is_bool() &&
           schema.find("additionalProperties")->as_bool())))
      return ValueTypeSet().set(5);
    if (const auto* parts = schema.find("allOf"); parts && parts->is_array()) {
      if (const auto found = memo.find(key); found != memo.end())
        return found->second;
      auto types = ValueTypeSet().set();
      for (const auto& part : parts->items())
        types &= ValueTypes(part, depth + 1, memo);
      return memo[key] = types;
    }
    if (schema.contains("items") || schema.contains("prefixItems"))
      return ValueTypeSet().set(4);
    if (schema.contains("pattern") || schema.contains("minLength") ||
        schema.contains("maxLength"))
      return ValueTypeSet().set(kStringType);
    return ValueTypeSet().set();
  }

  const json::Value* NativeSchema(const json::Value& original) const {
    const auto* schema = &original;
    const json::Value* type = nullptr;
    std::set<const json::Value*> seen;
    while (const auto* ref = schema->find("$ref")) {
      if (!seen.insert(schema).second)
        return nullptr;
      for (const auto& [key, value] : schema->members()) {
        if (key == "$ref" || key == "$defs" || Annotation(key))
          continue;
        if (strict_)
          return nullptr;
        if (key == "$id" || key == "definitions")
          continue;
        if (key != "type" || (type && !EqualValue(*type, value)))
          return nullptr;
        type = &value;
      }
      schema = Reference(*ref);
    }
    if (type && (!schema->contains("type") ||
                 !EqualValue(*type, *schema->find("type"))))
      return nullptr;
    return schema;
  }

  json::Value StringPredicate(const json::Value& schema) const {
    if (ignore_unknown_keys_) {
      if (const auto* format = schema.find("format");
          format && format->is_string()) {
        try {
          (void)JsonSchemaLexeme::Format(format->str());
        } catch (const std::invalid_argument&) {
          return Without(schema, {"format"});
        }
      }
    }
    return schema;
  }

  static std::uint32_t Byte(unsigned char byte) { return kTerminal | byte; }
  std::uint32_t New(Rule rule = {}) {
    if (grammar_->rules_.size() >= kMaxRules)
      Invalid("compiled grammar exceeds the rule limit");
    grammar_->rules_.push_back(std::move(rule));
    return static_cast<std::uint32_t>(grammar_->rules_.size() - 1);
  }
  std::uint32_t Seq(Sequence sequence) {
    // An initializer list would copy the sequence even with std::move.
    Rule rule;
    rule.push_back(std::move(sequence));
    return New(std::move(rule));
  }
  std::uint32_t Alt(const Sequence& alternatives) {
    Rule rule;
    rule.reserve(alternatives.size());
    for (auto id : alternatives)
      rule.push_back({id});
    return New(std::move(rule));
  }
  std::uint32_t Class(std::string_view characters) {
    auto& bits = grammar_->classes_.emplace_back();
    for (unsigned char byte : characters)
      bits.set(byte);
    return kTerminal | (grammar_->classes_.size() - 1);
  }
  std::uint32_t Range(unsigned first, unsigned last) {
    auto& bits = grammar_->classes_.emplace_back();
    for (unsigned c = first; c <= last; ++c)
      bits.set(c);
    return kTerminal | (grammar_->classes_.size() - 1);
  }
  std::uint32_t Literal(std::string_view value) {
    Sequence chunks;
    for (std::size_t offset = 0; offset < value.size(); offset += 64) {
      const auto chunk = value.substr(offset, 64);
      Sequence bytes;
      bytes.reserve(chunk.size());
      for (unsigned char byte : chunk)
        bytes.push_back(Byte(byte));
      chunks.push_back(Seq(std::move(bytes)));
    }
    return Seq(std::move(chunks));
  }
  std::uint32_t Optional(std::uint32_t rule) {
    Rule alternatives(2);
    alternatives.back().push_back(rule);
    return New(std::move(alternatives));
  }
  std::uint32_t Repeat(std::uint32_t rule) {
    const auto id = New();
    grammar_->rules_[id] = {{}, {rule, id}};
    return id;
  }
  std::uint32_t Exact(std::uint32_t item, std::size_t count) {
    Sequence parts;
    while (count) {
      if (count & 1)
        parts.push_back(item);
      count >>= 1;
      if (count)
        item = Seq({item, item});
    }
    return Seq(std::move(parts));
  }
  std::uint32_t AtMost(std::uint32_t item, std::size_t count) {
    if (!count)
      return Seq({});
    if (count == 1)
      return Optional(item);
    // All counts 0..N: pairs cover the even counts; a final item covers the
    // odd counts. For even N the longest pair sequence must have no extra item.
    if (count & 1)
      return Seq({AtMost(Seq({item, item}), count / 2), Optional(item)});
    return Alt({AtMost(item, count - 1), Exact(item, count)});
  }
  std::uint32_t GenericValue(std::size_t depth) {
    if (generic_values_.contains(depth))
      return generic_values_.at(depth);
    Sequence alternatives{string_, number_, bool_, null_};
    if (depth) {
      alternatives.push_back(GenericArray(depth));
      alternatives.push_back(GenericObject(depth));
    }
    return generic_values_[depth] = Alt(alternatives);
  }
  std::uint32_t GenericArray(std::size_t depth) {
    const auto value = GenericValue(depth - 1);
    const auto tail = Repeat(Seq({ws_, Byte(','), ws_, value}));
    return Seq({Byte('['), ws_, Optional(Seq({value, tail})), ws_, Byte(']')});
  }
  // Any keyword arguments: identifiers, `=`, any JSON value.
  std::uint32_t GenericKeywords() {
    auto predicate = json::Value::object();
    predicate["pattern"] = "^[A-Za-z_][A-Za-z0-9_]*$";
    const auto key = Lexeme(JsonSchemaLexeme::RawString(predicate, "="));
    const auto member =
        Seq({key, Byte('='), RootValue(GenericValue(kMaxDepth))});
    return Optional(Seq({member, Repeat(Seq({ws_, Byte(','), ws_, member}))}));
  }
  // A root value in a keyword argument may also be written as Python does.
  std::uint32_t RootValue(std::uint32_t json_value) {
    return Alt({json_value, PythonString(json::Value::object()),
                Literal("True"), Literal("False"), Literal("None")});
  }
  // A quoted root string as raw text, so it cannot hold its own quote.
  std::uint32_t PythonString(const json::Value& predicate) {
    const auto raw = regex_cache_->RawString(predicate, values_.string_close);
    auto text = Lexeme(raw);
    if (raw->Check("").complete)
      text = Optional(text);
    return Seq(
        {Literal(values_.string_open), text, Literal(values_.string_close)});
  }
  static bool IsIdentifier(std::string_view name) {
    if (name.empty() || std::isdigit(static_cast<unsigned char>(name[0])))
      return false;
    return std::ranges::all_of(
        name, [](unsigned char c) { return std::isalnum(c) || c == '_'; });
  }
  bool Keywords(std::size_t depth) const {
    return values_.keyword_root && depth == 0;
  }
  std::uint32_t GenericObject(std::size_t depth) {
    const auto value = GenericValue(depth - 1);
    const auto member = Seq({key_, ws_, Byte(':'), ws_, value});
    const auto members =
        Seq({member, Repeat(Seq({ws_, Byte(','), ws_, member}))});
    return Seq({Byte('{'), ws_, Optional(members), ws_, Byte('}')});
  }
  static bool MatchesType(const json::Value& value, std::string_view type) {
    if (type == "object")
      return value.is_object();
    if (type == "array")
      return value.is_array();
    if (type == "string")
      return value.is_string();
    if (type == "boolean")
      return value.is_bool();
    if (type == "null")
      return value.is_null();
    if (type == "number")
      return value.is_number();
    if (type == "integer")
      return value.is_number() &&
             std::floor(value.as_double()) == value.as_double();
    return false;
  }
  static bool EqualValue(const json::Value& a, const json::Value& b) {
    if (a.is_number() && b.is_number())
      return a.as_double() == b.as_double();
    if (a.is_object() && b.is_object()) {
      if (a.size() != b.size())
        return false;
      return std::ranges::all_of(a.members(), [&](const auto& member) {
        const auto* other = b.find(member.first);
        return other && EqualValue(member.second, *other);
      });
    }
    if (a.is_array() && b.is_array())
      return a.size() == b.size() &&
             std::equal(a.items().begin(), a.items().end(), b.items().begin(),
                        EqualValue);
    return a.dump() == b.dump();
  }
  const json::Value& Store(json::Value schema) {
    if (derived_.size() >= kMaxRules)
      Invalid("schema expansion exceeds its resource budget");
    derived_.push_back(std::move(schema));
    return derived_.back();
  }
  static json::Value Without(const json::Value& schema,
                             std::initializer_list<std::string_view> keys) {
    auto result = json::Value::object();
    for (const auto& [key, value] : schema.members())
      if (std::ranges::find(keys, key) == keys.end())
        result.append_member(key, value);
    return result;
  }
  static json::Value Constraints(const json::Value& schema) {
    auto result = json::Value::object();
    for (const auto& [key, value] : schema.members())
      if (!Annotation(key))
        result.append_member(key, value);
    return result;
  }
  json::Value Conjoin(const json::Value& left, const json::Value& right,
                      unsigned depth = 0) {
    if (depth > 64)
      Invalid("schema intersection exceeds its reference budget");
    if (++conjunctions_ > kMaxConjunctions)
      Invalid("schema intersection exceeds its resource budget");
    Keys(left);
    Keys(right);
    if (const auto* ref = left.find("$ref"))
      return Conjoin(Conjoin(*Reference(*ref), Without(left, {"$ref", "$defs"}),
                             depth + 1),
                     right, depth + 1);
    if (const auto* ref = right.find("$ref"))
      return Conjoin(left,
                     Conjoin(*Reference(*ref),
                             Without(right, {"$ref", "$defs"}), depth + 1),
                     depth + 1);
    if (const auto* any = left.find("anyOf")) {
      auto result = json::Value::object();
      auto branches = json::Value::array();
      const auto siblings = Conjoin(Without(left, {"anyOf"}), right, depth + 1);
      for (const auto& branch : any->items()) {
        try {
          branches.push_back(Conjoin(siblings, branch, depth + 1));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (branches.empty())
        throw JsonSchemaEmpty("JSON Schema: schema intersection is empty");
      result["anyOf"] = std::move(branches);
      return result;
    }
    if (right.contains("anyOf"))
      return Conjoin(right, left, depth + 1);
    if (const auto* format = right.find("format");
        format && left.contains("format") &&
        !EqualValue(*left.find("format"), *format)) {
      if (!format->is_string())
        Invalid("format must be a string");
      return Conjoin(
          left,
          Conjoin(Without(right, {"format"}),
                  JsonSchemaLexeme::Format(format->str()), depth + 1),
          depth + 1);
    }
    auto result = left;
    for (const auto& [key, value] : right.members()) {
      const auto* previous = left.find(key);
      if (Annotation(key) || !previous) {
        result[key] = value;
        continue;
      }
      if (EqualValue(*previous, value))
        continue;
      if (key == "minimum" || key == "exclusiveMinimum" || key == "minLength" ||
          key == "minItems" || key == "maximum" || key == "exclusiveMaximum" ||
          key == "maxLength" || key == "maxItems") {
        if (!previous->is_number() || !value.is_number())
          Invalid("bounds must be numbers");
        const bool lower = key.starts_with("min") || key == "exclusiveMinimum";
        result[key] = lower
                          ? std::max(previous->as_double(), value.as_double())
                          : std::min(previous->as_double(), value.as_double());
      } else if (key == "multipleOf") {
        result[key] = JsonSchemaLexeme::IntersectMultipleOf(*previous, value);
      } else if (key == "pattern") {
        if (!previous->is_string() || !value.is_string())
          Invalid("pattern must be a string");
        result[key] = "(?=[\\s\\S]*(?:" + previous->str() +
                      "))(?=[\\s\\S]*(?:" + value.str() + "))";
      } else if (key == "required") {
        if (!previous->is_array() || !value.is_array())
          Invalid("required must be an array");
        for (const auto& field : value.items())
          if (std::ranges::none_of(previous->items(), [&](const auto& old) {
                return EqualValue(old, field);
              }))
            result[key].push_back(field);
      } else if (key == "enum") {
        if (!previous->is_array() || !value.is_array())
          Invalid("enum must be an array");
        result[key] = json::Value::array();
        for (const auto& item : previous->items())
          if (std::ranges::any_of(value.items(), [&](const auto& other) {
                return EqualValue(item, other);
              }))
            result[key].push_back(item);
        if (result[key].empty())
          throw JsonSchemaEmpty("JSON Schema: enum intersection is empty");
      } else if (key == "type") {
        auto types = [](const json::Value& t) {
          return t.is_array() ? t.items() : json::Value::Array{t};
        };
        auto common = json::Value::array();
        const auto add = [&](const json::Value& name) {
          if (!std::ranges::any_of(common.items(), [&](const auto& existing) {
                return EqualValue(existing, name);
              }))
            common.push_back(name);
        };
        for (const auto& a : types(*previous))
          for (const auto& b : types(value))
            if (EqualValue(a, b))
              add(a);
            else if ((a.str() == "number" && b.str() == "integer") ||
                     (a.str() == "integer" && b.str() == "number"))
              add("integer");
        if (common.empty())
          throw JsonSchemaEmpty(
              "JSON Schema: schema constraints have no common type");
        result[key] = common.size() == 1 ? common.items()[0] : common;
      } else if (key == "items") {
        result[key] = Conjoin(*previous, value, depth + 1);
      } else if (key == "properties") {
        if (!previous->is_object() || !value.is_object())
          Invalid("properties must be an object");
        const bool left_closed = left.contains("additionalProperties") &&
                                 left.find("additionalProperties")->is_bool() &&
                                 !left.find("additionalProperties")->as_bool();
        const bool right_closed =
            right.contains("additionalProperties") &&
            right.find("additionalProperties")->is_bool() &&
            !right.find("additionalProperties")->as_bool();
        auto properties = json::Value::object();
        for (const auto& [name, child] : previous->members()) {
          if (const auto* other = value.find(name))
            properties.append_member(name, Conjoin(child, *other, depth + 1));
          else if (!right_closed)
            properties.append_member(name, child);
        }
        if (!left_closed)
          for (const auto& [name, child] : value.members())
            if (!previous->contains(name))
              properties.append_member(name, child);
        result[key] = std::move(properties);
      } else {
        if (key == "const")
          throw JsonSchemaEmpty("JSON Schema: const intersection is empty");
        Invalid("incompatible schema constraints for " + key);
      }
    }
    if (const auto* properties = result.find("properties")) {
      auto allowed = json::Value::object();
      for (const auto& [name, child] : properties->members()) {
        const auto permits = [&](const json::Value& schema) {
          const auto* closed = schema.find("additionalProperties");
          const auto* fields = schema.find("properties");
          return !closed || !closed->is_bool() || closed->as_bool() ||
                 (fields && fields->contains(name));
        };
        if (permits(left) && permits(right))
          allowed.append_member(name, child);
      }
      result["properties"] = std::move(allowed);
    }
    return result;
  }
  // Finite enum/const values still have to satisfy every sibling constraint.
  // Return objects in schema property order, independent of enum key order.
  std::optional<json::Value> ValueFor(const json::Value& schema,
                                      const json::Value& value,
                                      std::size_t depth = 0) {
    if (depth > 256)
      Invalid("enum/const reference expansion exceeds its resource budget");
    auto result = value;
    if (const auto* ref = schema.find("$ref")) {
      auto referenced = ValueFor(*Reference(*ref), value, depth + 1);
      if (!referenced)
        return {};
      result = std::move(*referenced);
    }
    if (const auto* any = schema.find("anyOf")) {
      bool matched = false;
      for (const auto& branch : any->items()) {
        try {
          if (auto candidate = ValueFor(branch, value, depth + 1)) {
            result = std::move(*candidate);
            matched = true;
            break;
          }
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (!matched)
        return {};
    }
    if (const auto* type = schema.find("type")) {
      if (type->is_string()
              ? !MatchesType(value, type->str())
              : !std::ranges::any_of(type->items(), [&](const auto& t) {
                  return MatchesType(value, t.str());
                }))
        return {};
    }
    if (const auto* enumeration = schema.find("enum");
        enumeration &&
        !std::ranges::any_of(enumeration->items(), [&](const auto& item) {
          return EqualValue(value, item);
        }))
      return {};
    if (const auto* constant = schema.find("const");
        constant && !EqualValue(value, *constant))
      return {};
    if (value.is_string() || value.is_number()) {
      // An untyped schema can admit both strings and numbers; cache each kind.
      auto& check = value_checks_[{&schema, value.is_string()}];
      if (!check)
        check = value.is_string()
                    ? regex_cache_->String(StringPredicate(schema))
                    : JsonSchemaLexeme::Number(schema, false);
      if (!check->AcceptValue(value))
        return {};
    } else if (value.is_array()) {
      if ((schema.contains("minItems") &&
           value.size() < schema.find("minItems")->as_size()) ||
          (schema.contains("maxItems") &&
           value.size() > schema.find("maxItems")->as_size()))
        return {};
      if (const auto* items = schema.find("items")) {
        result = json::Value::array();
        for (const auto& item : value.items()) {
          auto candidate = ValueFor(*items, item, depth + 1);
          if (!candidate)
            return {};
          result.push_back(std::move(*candidate));
        }
      }
    } else if (value.is_object()) {
      if (const auto* required = schema.find("required"))
        for (const auto& key : required->items())
          if (!value.contains(key.str()))
            return {};
      static const auto no_properties = json::Value::object();
      const auto* properties = schema.find("properties");
      const auto* additional = schema.find("additionalProperties");
      if (!properties && additional)
        properties = &no_properties;
      if (properties) {
        result = json::Value::object();
        for (const auto& [name, child] : properties->members()) {
          if (const auto* item = value.find(name)) {
            auto candidate = ValueFor(child, *item, depth + 1);
            if (!candidate)
              return {};
            result.append_member(name, std::move(*candidate));
          }
        }
        for (const auto& [name, item] : value.members())
          if (!properties->contains(name)) {
            if (ClosedProperties(schema, ignore_unknown_keys_))
              return {};
            if (additional && additional->is_object() &&
                !(ignore_unknown_keys_ && AdmitsExtraProperties(schema))) {
              auto candidate = ValueFor(*additional, item, depth + 1);
              if (!candidate)
                return {};
              result.append_member(name, std::move(*candidate));
            } else
              result.append_member(name, item);
          }
      }
    }
    return result;
  }
  std::uint32_t ValueLiteral(const json::Value& value, bool root = false) {
    if (root && values_.keyword_root) {
      if (value.is_string()) {
        auto choices = Sequence{Literal(value.dump())};
        if (value.str().find(values_.string_close) == std::string::npos &&
            value.str().find('\\') == std::string::npos)
          choices.push_back(Literal(values_.string_open + value.str() +
                                    values_.string_close));
        return Alt(choices);
      }
      if (value.is_bool())
        return Alt({Literal(value.dump()),
                    Literal(value.as_bool() ? "True" : "False")});
      if (value.is_null())
        return Alt({Literal("null"), Literal("None")});
    }
    if (value.is_string() && !values_.string_open.empty() &&
        !values_.keyword_root) {
      if (value.str().find(values_.string_close) != std::string::npos)
        Invalid("string value cannot be written in this value syntax");
      return Literal(values_.string_open + value.str() + values_.string_close);
    }
    if (!value.is_object() && !value.is_array())
      return Literal(value.dump());
    Sequence parts{Byte(value.is_object() ? '{' : '['), ws_};
    bool comma = false;
    auto separator = [&] {
      if (comma)
        parts.insert(parts.end(), {ws_, Byte(','), ws_});
      comma = true;
    };
    if (value.is_object()) {
      for (const auto& [name, item] : Members(value)) {
        separator();
        parts.insert(parts.end(), {KeyLiteral(name), ws_, Byte(':'), ws_,
                                   ValueLiteral(*item)});
      }
    } else {
      for (const auto& item : value.items()) {
        separator();
        parts.push_back(ValueLiteral(item));
      }
    }
    parts.insert(parts.end(), {ws_, Byte(value.is_object() ? '}' : ']')});
    return Seq(std::move(parts));
  }
  std::uint32_t Primitive(std::string_view type, bool root = false) {
    if (root && values_.keyword_root) {
      if (type == "string")
        return StringValue(json::Value::object(), true);
      if (type == "boolean")
        return Alt({bool_, Literal("True"), Literal("False")});
      if (type == "null")
        return Alt({null_, Literal("None")});
    }
    if (type == "string")
      return string_;
    if (type == "integer")
      return integer_;
    if (type == "number")
      return number_;
    if (type == "boolean")
      return bool_;
    if (type == "null")
      return null_;
    Invalid("unsupported or missing type");
  }
  std::uint32_t Lexeme(std::shared_ptr<const JsonSchemaLexeme> lexeme) {
    const auto symbol = kLexeme | grammar_->lexemes_.size();
    grammar_->lexemes_.push_back(std::move(lexeme));
    return static_cast<std::uint32_t>(symbol);
  }
  // A string satisfying a JSON string predicate, in the value syntax.
  std::uint32_t StringValue(const json::Value& predicate, bool root = false) {
    if (values_.string_open.empty() || values_.keyword_root) {
      const auto json_string = Lexeme(regex_cache_->String(predicate));
      return root && values_.keyword_root
                 ? Alt({json_string, PythonString(predicate)})
                 : json_string;
    }
    const auto raw = regex_cache_->RawString(predicate, values_.string_close);
    auto text = Lexeme(raw);
    if (raw->Check("").complete)
      text = Optional(text);
    return Seq(
        {Literal(values_.string_open), text, Literal(values_.string_close)});
  }
  // The first UTF-8 character of a quoted string, which no bare key begins
  // with.
  std::string_view StringStart() const {
    if (values_.string_open.empty())
      return "\"";
    const auto lead = static_cast<unsigned char>(values_.string_open.front());
    const std::size_t length = lead < 0x80   ? 1
                               : lead < 0xe0 ? 2
                               : lead < 0xf0 ? 3
                                             : 4;
    return std::string_view(values_.string_open)
        .substr(0, std::min(length, values_.string_open.size()));
  }
  bool BareKeyName(std::string_view name) const {
    constexpr std::string_view kSpace = " \t\r\n\f\v";
    return !name.empty() && name.find_first_of(":{}[],") == std::string::npos &&
           kSpace.find(name.front()) == std::string_view::npos &&
           kSpace.find(name.back()) == std::string_view::npos &&
           !name.starts_with(StringStart());
  }
  // A dynamic bare key other than the declared names.
  std::uint32_t BareKey(const std::set<std::string>& excluded) {
    std::string pattern = "^";
    if (!excluded.empty()) {
      pattern += "(?!(?:";
      bool separator = false;
      for (const auto& name : excluded) {
        if (separator)
          pattern += '|';
        separator = true;
        pattern += RegexLiteral(name);
      }
      pattern += ")$)";
    }
    std::string start;
    for (const unsigned char byte : StringStart()) {
      if (std::string_view("\\]^-[").find(static_cast<char>(byte)) !=
          std::string_view::npos)
        start += '\\';
      start += static_cast<char>(byte);
    }
    pattern +=
        "[^:{}\\[\\],\\s" + start + "](?:[^:{}\\[\\],]*[^:{}\\[\\],\\s])?$";
    auto predicate = json::Value::object();
    predicate["pattern"] = std::move(pattern);
    return Lexeme(JsonSchemaLexeme::RawString(predicate, ":"));
  }
  std::uint32_t KeyLiteral(const std::string& name, bool keyword = false) {
    if (values_.keyword_root)
      return Literal(keyword ? name : json::Value(name).dump());
    if (values_.bare_keys && BareKeyName(name))
      return Literal(name);
    if (values_.string_open.empty())
      return Literal(json::Value(name).dump());
    if (name.find(values_.string_close) != std::string::npos)
      Invalid("property name cannot be written in this value syntax");
    return Literal(values_.string_open + name + values_.string_close);
  }
  std::vector<std::pair<std::string, const json::Value*>> Members(
      const json::Value& object) const {
    std::vector<std::pair<std::string, const json::Value*>> members;
    for (const auto& [name, value] : object.members())
      members.emplace_back(name, &value);
    if (values_.sorted_keys)
      std::ranges::sort(members, {}, &decltype(members)::value_type::first);
    return members;
  }
  // Compile an unsigned interval using shared digit prefixes. Work grows with
  // the number of digits, not the number of integers between the bounds.
  std::uint32_t DigitsBetween(std::string_view low, std::string_view high) {
    if (low.empty())
      return Seq({});
    if (low.find_first_not_of('0') == std::string_view::npos &&
        high.find_first_not_of('9') == std::string_view::npos)
      return Seq(Sequence(low.size(), Range('0', '9')));
    if (low.front() == high.front())
      return Seq(
          {Byte(low.front()), DigitsBetween(low.substr(1), high.substr(1))});
    Sequence choices;
    const std::string zeros(low.size() - 1, '0');
    const std::string nines(low.size() - 1, '9');
    choices.push_back(
        Seq({Byte(low.front()), DigitsBetween(low.substr(1), nines)}));
    if (low.front() + 1 < high.front()) {
      Sequence middle{Range(low.front() + 1, high.front() - 1)};
      middle.insert(middle.end(), low.size() - 1, Range('0', '9'));
      choices.push_back(Seq(std::move(middle)));
    }
    choices.push_back(
        Seq({Byte(high.front()), DigitsBetween(zeros, high.substr(1))}));
    return Alt(choices);
  }
  std::uint32_t UnsignedInterval(const std::string& low,
                                 const std::optional<std::string>& high) {
    // An open end stops at llama.cpp's 16 digits, or at the bound's length.
    const auto top = high.value_or(std::string(
        std::max<std::size_t>(kMaxJsonNumberDigits, low.size()), '9'));
    Sequence choices;
    for (std::size_t length = low.size(); length <= top.size(); ++length) {
      const auto first =
          length == low.size() ? low : "1" + std::string(length - 1, '0');
      const auto end = length == top.size() ? top : std::string(length, '9');
      if (first <= end)
        choices.push_back(DigitsBetween(first, end));
    }
    if (choices.empty())
      throw JsonSchemaEmpty(
          "JSON Schema: numeric bounds describe an empty interval");
    return Alt(choices);
  }
  std::uint32_t Integer(const json::Value& schema) {
    std::optional<double> minimum, maximum;
    for (const auto* key :
         {"minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"}) {
      const auto* value = schema.find(key);
      if (!value)
        continue;
      if (!value->is_number() || !std::isfinite(value->as_double()))
        Invalid(std::string(key) + " must be finite");
      const double number = value->as_double();
      const bool lower = std::string_view(key).ends_with("Minimum") ||
                         std::string_view(key) == "minimum";
      double rounded = lower ? std::ceil(number) : std::floor(number);
      auto& bound = lower ? minimum : maximum;
      if (!bound || (lower ? rounded > *bound : rounded < *bound))
        bound = rounded;
    }
    if (!minimum && !maximum)
      return integer_;
    // JSON stores finite doubles. Fixed notation gives the exact represented
    // integer even for bounds outside int64, without a narrowing conversion.
    auto decimal = [](double value) {
      std::array<char, 512> buffer;
      auto [end, error] =
          std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                        std::abs(value), std::chars_format::fixed, 0);
      if (error != std::errc{})
        Invalid("numeric bound cannot be represented");
      return std::string(buffer.data(), end);
    };
    auto increment = [](std::string value) {
      for (auto i = value.size(); i > 0; --i) {
        if (value[i - 1] != '9') {
          ++value[i - 1];
          return value;
        }
        value[i - 1] = '0';
      }
      return "1" + value;
    };
    auto decrement = [](std::string value) {
      for (auto i = value.size(); i > 0; --i) {
        if (value[i - 1] != '0') {
          --value[i - 1];
          break;
        }
        value[i - 1] = '9';
      }
      if (value.size() > 1 && value.front() == '0')
        value.erase(0, 1);
      return value;
    };
    struct Bound {
      bool negative;
      std::string digits;
    };
    auto bound = [&](std::optional<double> value, const char* exclusive,
                     bool lower) -> std::optional<Bound> {
      if (!value)
        return {};
      Bound result{*value < 0, decimal(*value)};
      const auto* excluded = schema.find(exclusive);
      if (excluded && excluded->as_double() == *value) {
        if (result.digits == "0") {
          result = {!lower, "1"};
        } else if (lower == result.negative) {
          result.digits = decrement(result.digits);
          if (result.digits == "0")
            result.negative = false;
        } else {
          result.digits = increment(result.digits);
        }
      }
      return result;
    };
    const auto low = bound(minimum, "exclusiveMinimum", true);
    const auto high = bound(maximum, "exclusiveMaximum", false);
    auto compare = [](const std::string& a, const std::string& b) {
      return a.size() != b.size() ? (a.size() < b.size() ? -1 : 1)
                                  : a.compare(b);
    };
    if (low && high &&
        (low->negative != high->negative
             ? !low->negative
             : (low->negative ? compare(low->digits, high->digits) < 0
                              : compare(low->digits, high->digits) > 0)))
      throw JsonSchemaEmpty(
          "JSON Schema: numeric bounds describe an empty interval");
    Sequence choices;
    if (!high || !high->negative) {
      choices.push_back(
          UnsignedInterval(low && !low->negative ? low->digits : "0",
                           high ? std::optional(high->digits) : std::nullopt));
    }
    if (!low || low->negative) {
      choices.push_back(Seq(
          {Byte('-'),
           UnsignedInterval(high && high->negative ? high->digits : "1",
                            low ? std::optional(low->digits) : std::nullopt)}));
    }
    if ((!low || low->negative || low->digits == "0") &&
        (!high || !high->negative))
      choices.push_back(Literal("-0"));
    return Alt(choices);
  }
  static bool IsObjectType(const json::Value& type) {
    if (type.is_string())
      return type.str() == "object";
    return type.is_array() && !type.empty() &&
           std::ranges::all_of(type.items(), [](const auto& name) {
             return name.is_string() && name.str() == "object";
           });
  }
  // The schema behind plain references, or nullptr when a reference has
  // sibling constraints, is malformed or cycles.
  const json::Value* Resolved(const json::Value& schema) const {
    const auto* result = &schema;
    std::set<const json::Value*> seen;
    try {
      while (result->is_object()) {
        const auto* ref = result->find("$ref");
        if (!ref)
          break;
        if (!seen.insert(result).second ||
            !Constraints(Without(*result, {"$ref", "$defs"})).empty())
          return nullptr;
        result = Reference(*ref);
      }
    } catch (const std::invalid_argument&) {
      return nullptr;
    }
    return result;
  }
  // A oneOf of objects that each require one property whose const/enum
  // values no other branch shares (a discriminated union, as Pydantic and
  // one-branch-per-tool frameworks write it) admits exactly what the same
  // anyOf admits: no value can match two branches.
  bool Discriminated(const json::Value& choices, bool object) const {
    if (!choices.is_array() || choices.empty())
      return false;
    std::vector<const json::Value*> branches;
    for (const auto& choice : choices.items()) {
      const auto* branch = Resolved(choice);
      if (!branch || !branch->is_object())
        return false;
      if (const auto* type = branch->find("type");
          type ? !IsObjectType(*type) : !object)
        return false;
      branches.push_back(branch);
    }
    const auto* names = branches.front()->find("required");
    if (!names || !names->is_array())
      return false;
    for (const auto& name : names->items()) {
      if (!name.is_string())
        continue;
      std::vector<json::Value::Array> tags;
      std::size_t total = 0;
      for (const auto* branch : branches) {
        const auto* required = branch->find("required");
        const auto* properties = branch->find("properties");
        const auto* property = properties && properties->is_object()
                                   ? properties->find(name.str())
                                   : nullptr;
        if (!property || !required || !required->is_array() ||
            std::ranges::none_of(required->items(), [&](const auto& field) {
              return EqualValue(field, name);
            }))
          break;
        const auto* schema = Resolved(*property);
        if (!schema || !schema->is_object())
          break;
        if (const auto* value = schema->find("const"))
          tags.push_back({*value});
        else if (const auto* values = schema->find("enum");
                 values && values->is_array() && !values->empty())
          tags.push_back(values->items());
        else
          break;
        total += tags.back().size();
      }
      if (tags.size() != branches.size() || total > 1000)
        continue;
      bool disjoint = true;
      for (std::size_t i = 0; disjoint && i < tags.size(); ++i)
        for (std::size_t j = i + 1; disjoint && j < tags.size(); ++j)
          for (const auto& a : tags[i])
            if (std::ranges::any_of(
                    tags[j], [&](const auto& b) { return EqualValue(a, b); }))
              disjoint = false;
      if (disjoint)
        return true;
    }
    return false;
  }
  bool DiscriminatedOneOf(const json::Value& schema) const {
    const auto* one = schema.find("oneOf");
    const auto* type = schema.find("type");
    return one && !schema.contains("anyOf") &&
           Discriminated(*one, type && IsObjectType(*type));
  }
  // A const or enum without a type takes the types of its values, as JSON
  // Schema allows: a branch per tool often names its tool {"const":"t3"}.
  // Keywords for other types do not apply to those values and are dropped,
  // so {"const":5,"minLength":2} is the number 5.
  const json::Value& ValueTyped(const json::Value& schema) {
    if (!schema.is_object() || schema.contains("type") ||
        (!schema.contains("const") && !schema.contains("enum")))
      return schema;
    auto inferred = json::Value::array();
    const auto add = [&](const json::Value& value) {
      const char* name = value.is_object()   ? "object"
                         : value.is_array()  ? "array"
                         : value.is_string() ? "string"
                         : value.is_bool()   ? "boolean"
                         : value.is_number() ? "number"
                                             : "null";
      if (!std::ranges::any_of(inferred.items(), [&](const auto& listed) {
            return listed.str() == name;
          }))
        inferred.push_back(json::Value(name));
    };
    if (const auto* value = schema.find("const"))
      add(*value);
    if (const auto* values = schema.find("enum"); values && values->is_array())
      for (const auto& value : values->items())
        add(value);
    if (inferred.empty())
      return schema;
    const auto has = [&](std::string_view name) {
      return std::ranges::any_of(inferred.items(), [&](const auto& listed) {
        return listed.str() == name;
      });
    };
    auto typed = json::Value::object();
    for (const auto& [key, value] : schema.members()) {
      const bool applies =
          key == "properties" || key == "required" ||
                  key == "additionalProperties"
              ? has("object")
          : key == "items" || key == "minItems" || key == "maxItems"
              ? has("array")
          : key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
                  key == "exclusiveMaximum" || key == "multipleOf"
              ? has("number")
          : key == "pattern" || key == "format" || key == "minLength" ||
                  key == "maxLength"
              ? has("string")
              : true;
      if (applies)
        typed.append_member(key, value);
    }
    typed["type"] =
        inferred.size() == 1 ? inferred.items().front() : std::move(inferred);
    return Store(std::move(typed));
  }
  void Keys(const json::Value& schema) {
    if (!schema.is_object())
      Invalid("each schema must be an object");
    static const std::set<std::string_view> allowed{"type",
                                                    "properties",
                                                    "required",
                                                    "additionalProperties",
                                                    "items",
                                                    "minItems",
                                                    "maxItems",
                                                    "enum",
                                                    "const",
                                                    "anyOf",
                                                    "$defs",
                                                    "$ref",
                                                    "minimum",
                                                    "maximum",
                                                    "exclusiveMinimum",
                                                    "exclusiveMaximum",
                                                    "multipleOf",
                                                    "pattern",
                                                    "format",
                                                    "minLength",
                                                    "maxLength"};
    for (const auto& [key, value] : schema.members()) {
      if (!allowed.contains(key) && !Annotation(key) && !ignore_unknown_keys_ &&
          !(key == "oneOf" && DiscriminatedOneOf(schema)))
        Invalid("unsupported keyword: " + key);
      if ((key == "title" || key == "description" || key == "$schema" ||
           key == "$comment") &&
          !value.is_string())
        Invalid(key + " must be a string");
      if (key == "anyOf" && (!value.is_array() || value.empty()))
        Invalid("anyOf needs at least one branch");
    }
  }
  std::uint32_t Visit(const json::Value& schema, std::size_t depth) {
    if (const auto found = compiled_.find(&schema); found != compiled_.end())
      return found->second;
    const auto id = New();
    compiled_[&schema] = id;
    try {
      const auto body = VisitBody(schema, depth);
      grammar_->rules_[id] = {{body}};
    } catch (const JsonSchemaEmpty&) {
      grammar_->rules_[id] = {};
    }
    return id;
  }
  void CountStrings(std::string_view value) {
    string_characters_ += std::ranges::count_if(
        value, [](unsigned char c) { return (c & 0xc0) != 0x80; });
    if (string_characters_ > 120000)
      Invalid(
          "property/definition names and enum/const strings exceed 120000 "
          "characters");
  }
  void CountValueStrings(const json::Value& value) {
    if (value.is_string())
      CountStrings(value.str());
    else if (value.is_array())
      for (const auto& item : value.items())
        CountValueStrings(item);
    else if (value.is_object())
      for (const auto& [name, item] : value.members()) {
        CountStrings(name);
        CountValueStrings(item);
      }
  }
  std::uint32_t VisitBody(const json::Value& schema, std::size_t depth) {
    if (!schema.is_object())
      Invalid("each schema must be an object");
    if (depth > kMaxDepth)
      Invalid("maximum schema depth is 16");
    Keys(schema);
    if (const auto* defs = schema.find("$defs")) {
      if (!defs->is_object())
        Invalid("$defs must be an object");
      for (const auto& [name, value] : defs->members()) {
        CountStrings(name);
        Visit(value, depth);
      }
    }
    // A discriminated oneOf is its anyOf; Keys refused any other oneOf
    // unless unknown keys are ignored.
    if (DiscriminatedOneOf(schema)) {
      auto any = Without(schema, {"oneOf", "$defs"});
      any["anyOf"] = *schema.find("oneOf");
      return Visit(Store(std::move(any)), depth);
    }
    if (const auto* ref = schema.find("$ref")) {
      const auto siblings = Constraints(Without(schema, {"$ref", "$defs"}));
      return siblings.empty()
                 ? Visit(*Reference(*ref), depth)
                 : Visit(Store(Conjoin(*Reference(*ref), siblings)), depth);
    }
    if (const auto* any = schema.find("anyOf")) {
      if (!any->is_array() || any->size() == 0)
        Invalid("anyOf needs at least one branch");
      const auto siblings = Constraints(Without(schema, {"anyOf", "$defs"}));
      Sequence branches;
      for (const auto& value : any->items()) {
        try {
          // The shared properties come first, as the schema declares them.
          branches.push_back(
              Visit(siblings.empty() ? value : Store(Conjoin(siblings, value)),
                    depth + 1));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      return Alt(branches);
    }
    if (const auto& typed = ValueTyped(schema); &typed != &schema)
      return Visit(typed, depth);
    const auto* type = schema.find("type");
    // An unconstrained leaf is a valid JSON Schema, not a reason to discard
    // the requirements on its containing array/object.
    if (!type && open_objects_ && Constraints(schema).empty())
      return GenericValue(kMaxDepth - depth);
    std::vector<std::string> types;
    if (type && type->is_string())
      types.push_back(type->str());
    else if (type && type->is_array() && !type->empty()) {
      // Like llama.cpp, each listed type contributes an alternative. Validate
      // names here so malformed arrays cannot grow the union beyond 7 types.
      static constexpr std::array<std::string_view, 7> names{
          "object", "array", "string", "integer", "number", "boolean", "null"};
      for (const auto& value : type->items()) {
        if (!value.is_string())
          Invalid("type members must be strings");
        if (std::ranges::find(names, value.str()) == names.end())
          Invalid("unsupported or missing type");
        if (std::ranges::find(types, value.str()) != types.end())
          Invalid("type members must be unique");
        types.push_back(value.str());
      }
    } else
      Invalid("type must be a string or nonempty type array");
    const bool object = std::ranges::find(types, "object") != types.end();
    const bool array = std::ranges::find(types, "array") != types.end();
    for (const auto& [key, value] : schema.members()) {
      (void)value;
      if ((key == "properties" || key == "required" ||
           key == "additionalProperties") &&
          !object)
        Invalid("object keyword on a non-object schema");
      if ((key == "items" || key == "minItems" || key == "maxItems") && !array)
        Invalid("array keyword on a non-array schema");
      if ((key == "minimum" || key == "maximum" || key == "exclusiveMinimum" ||
           key == "exclusiveMaximum" || key == "multipleOf") &&
          std::ranges::find(types, "integer") == types.end() &&
          std::ranges::find(types, "number") == types.end())
        Invalid("numeric constraint on a non-numeric schema");
      if ((key == "pattern" || key == "format" || key == "minLength" ||
           key == "maxLength") &&
          std::ranges::find(types, "string") == types.end() &&
          !(ignore_unknown_keys_ && key == "format"))
        Invalid("string constraint on a non-string schema");
    }
    if (schema.contains("enum") || schema.contains("const")) {
      // Validate the entire underlying schema even when the finite choices
      // would otherwise hide malformed properties, items or predicates.
      const auto& base = Store(Without(schema, {"enum", "const", "$defs"}));
      Visit(base, depth);
      json::Value::Array values;
      if (const auto* enumeration = schema.find("enum")) {
        if (!enumeration->is_array() || enumeration->size() == 0)
          Invalid("enum must be a nonempty array");
        values = enumeration->items();
      } else
        values.push_back(*schema.find("const"));
      enum_values_ += values.size();
      if (enum_values_ > 1000)
        Invalid("maximum enum/const value count is 1000");
      Sequence choices;
      std::size_t enum_characters = 0;
      for (const auto& value : values) {
        CountValueStrings(value);
        if (!std::ranges::any_of(
                types, [&](const auto& t) { return MatchesType(value, t); }))
          Invalid("enum/const value does not match its type");
        if (value.is_string()) {
          enum_characters += std::ranges::count_if(
              value.str(), [](unsigned char c) { return (c & 0xc0) != 0x80; });
          if (values.size() > 250 && enum_characters > 15000)
            Invalid(
                "an enum with more than 250 entries is limited to 15000 string "
                "characters");
        }
        if (const auto* constant = schema.find("const");
            constant && !EqualValue(value, *constant))
          continue;
        try {
          if (auto canonical = ValueFor(base, value))
            choices.push_back(ValueLiteral(*canonical, depth == 1));
        } catch (const JsonSchemaEmpty&) {
        }
      }
      if (choices.empty())
        throw JsonSchemaEmpty(
            "JSON Schema: enum/const has no value satisfying its constraints");
      return Alt(choices);
    }
    Sequence alternatives;
    for (const auto& name : types) {
      try {
        if (name == "object")
          alternatives.push_back(Object(schema, depth));
        else if (name == "array")
          alternatives.push_back(Array(schema, depth));
        else if ((name == "integer" && schema.contains("multipleOf")) ||
                 (name == "number" &&
                  (schema.contains("minimum") || schema.contains("maximum") ||
                   schema.contains("exclusiveMinimum") ||
                   schema.contains("exclusiveMaximum") ||
                   schema.contains("multipleOf"))))
          alternatives.push_back(
              Lexeme(JsonSchemaLexeme::Number(schema, name == "integer")));
        else if (name == "string" &&
                 (schema.contains("pattern") || schema.contains("format") ||
                  schema.contains("minLength") || schema.contains("maxLength")))
          alternatives.push_back(
              StringValue(StringPredicate(schema), depth == 1));
        else if (name == "integer")
          alternatives.push_back(Integer(schema));
        else
          alternatives.push_back(Primitive(name, depth == 1));
      } catch (const JsonSchemaEmpty&) {
        // An impossible type branch must not discard the other alternatives.
      }
    }
    return Alt(alternatives);
  }
  const json::Value* Reference(const json::Value& reference) const {
    return JsonConstraint::ResolveReference(schema_, reference);
  }
  std::uint32_t Object(const json::Value& schema, std::size_t depth) {
    static const auto empty_properties = json::Value::object();
    const auto* properties = schema.find("properties");
    if (!properties)
      properties = &empty_properties;
    const auto* additional = schema.find("additionalProperties");
    // As in llama.cpp common/json-schema.cpp, an object declaring properties
    // without additionalProperties stays closed, including nested tool values.
    // Otherwise a misspelled key can become an unbounded string (#1126).
    const bool closed =
        ClosedProperties(schema, ignore_unknown_keys_) ||
        ((open_objects_ || open_response_objects_) && !additional &&
         schema.contains("properties") &&
         !(ignore_unknown_keys_ && AdmitsExtraProperties(schema)));
    if (!properties->is_object() ||
        (additional && !additional->is_bool() && !additional->is_object()))
      Invalid("invalid object properties or additionalProperties");
    if (!closed && !open_objects_ && !open_response_objects_)
      Invalid("objects require properties and additionalProperties: false");
    const bool keywords = Keywords(depth);
    if (keywords && !closed)
      Invalid("keyword arguments need a closed parameter object");
    const char assign = keywords ? '=' : ':';
    const auto braces = [&](std::uint32_t inner) {
      return keywords ? Seq({inner})
                      : Seq({Byte('{'), ws_, inner, ws_, Byte('}')});
    };
    properties_ += properties->size();
    if (properties_ > 5000)
      Invalid("maximum property count is 5000");
    std::set<std::string> required;
    if (const auto* fields = schema.find("required")) {
      if (!fields->is_array())
        Invalid("required must be an array");
      for (const auto& field : fields->items()) {
        if (!field.is_string() || !properties->contains(field.str()) ||
            !required.insert(field.str()).second)
          Invalid("required contains an unknown or duplicate property");
      }
    }
    if (strict_ && required.size() != properties->size())
      Invalid(
          "strict schemas require every property (use null for optional "
          "values)");
    // Two suffix states represent whether a comma is needed. Optional fields
    // remain in schema order without enumerating every property subset.
    std::array<std::uint32_t, 2> suffix{Seq({}), Seq({})};
    if (!closed) {
      // Open-object approach: llama.cpp common/json-schema-to-grammar.cpp at
      // e358d59178377be4c58ba567925e05faadbccb57. Retain declared field schemas
      // and allow extra keys after them. Exclude declared names from
      // the wildcard rule: otherwise an extra, incorrectly typed duplicate
      // could overwrite the validated field. Match decoded Unicode so JSON
      // escapes cannot bypass the exclusion.
      std::uint32_t key = key_;
      if (values_.bare_keys) {
        std::set<std::string> declared;
        for (const auto& [name, value] : properties->members()) {
          (void)value;
          declared.insert(name);
        }
        key = BareKey(declared);
      } else if (!properties->empty()) {
        std::string pattern = "^(?!(?:";
        bool separator = false;
        for (const auto& [name, value] : properties->members()) {
          (void)value;
          if (separator)
            pattern += '|';
          separator = true;
          pattern += RegexLiteral(name);
        }
        pattern += ")$)";
        auto predicate = json::Value::object();
        predicate["pattern"] = std::move(pattern);
        key = StringValue(predicate);
      }
      const auto value =
          additional && additional->is_object() &&
                  !(ignore_unknown_keys_ && AdmitsExtraProperties(schema))
              ? Visit(*additional, depth + 1)
              : GenericValue(kMaxDepth - depth);
      const auto member = Seq({key, ws_, Byte(assign), ws_, value});
      const auto tail = Repeat(Seq({ws_, Byte(','), ws_, member}));
      suffix = {Optional(Seq({member, tail})), tail};
    }
    std::vector<std::uint32_t> members;
    std::vector<std::size_t> required_at;
    for (const auto& [key, value] : Members(*properties)) {
      CountStrings(key);
      if (required.contains(key))
        required_at.push_back(members.size());
      if (keywords && !IsIdentifier(key))
        Invalid("property name cannot be written as a keyword argument");
      members.push_back(Seq(
          {KeyLiteral(key, keywords), keywords ? Seq({}) : ws_, Byte(assign),
           keywords ? Seq({}) : ws_, Visit(*value, depth + 1)}));
    }
    // Index 0 starts the object; index 1 follows a member and needs a comma.
    using Next = std::array<std::uint32_t, 2>;
    const auto step = [&](unsigned comma, std::uint32_t member,
                          std::uint32_t next) {
      Sequence sequence;
      if (comma)
        sequence = {ws_, Byte(','), ws_};
      sequence.insert(sequence.end(), {member, next});
      return sequence;
    };
    // after[p]: members from p onwards in schema order, then extra keys.
    std::vector<Next> after(members.size() + 1);
    after.back() = suffix;
    for (std::size_t p = members.size(); p-- > 0;)
      for (unsigned comma = 0; comma < 2; ++comma) {
        Rule rule{step(comma, members[p], after[p + 1][1])};
        if (!std::ranges::binary_search(required_at, p))
          rule.push_back(Sequence{after[p + 1][comma]});
        after[p][comma] = New(std::move(rule));
      }
    // llama.cpp common/json-schema-to-grammar.cpp _build_object_rule writes
    // required properties first, then optional ones in schema order. Accept
    // both orders. They differ only when optional "early" members precede the
    // last required one: after every required member, one of those selects
    // llama.cpp's order. Each choice depends on the next key, so a value is
    // never matched twice and the rules stay linear in the member count.
    const std::size_t last = required_at.empty() ? 0 : required_at.back();
    if (required_at.empty() || last + 1 == required_at.size())
      return braces(after[0][0]);
    std::vector<std::size_t> early;
    for (std::size_t p = 0; p < last; ++p)
      if (!std::ranges::binary_search(required_at, p))
        early.push_back(p);
    // any_early[j]: early members from j onwards in order, then the members
    // after `last`; some_early[j] reads at least one early member.
    std::vector<Next> any_early(early.size() + 1), some_early(early.size());
    any_early.back() = after[last + 1];
    for (std::size_t j = early.size(); j-- > 0;)
      for (unsigned comma = 0; comma < 2; ++comma) {
        const auto read = step(comma, members[early[j]], any_early[j + 1][1]);
        any_early[j][comma] =
            New(Rule{read, Sequence{any_early[j + 1][comma]}});
        Rule rule{read};
        if (j + 1 < early.size())
          rule.push_back({some_early[j + 1][comma]});
        some_early[j][comma] = New(std::move(rule));
      }
    // spine: the required members read so far, with no optional member yet.
    Next spine;
    for (unsigned comma = 0; comma < 2; ++comma)
      spine[comma] = New(Rule{Sequence{after[last + 1][comma]},
                              Sequence{some_early[0][comma]}});
    for (std::size_t i = required_at.size(); i-- > 0;) {
      // Optional members between the previous required member and this one
      // continue in schema order once at least one of them is read.
      const std::size_t begin = i ? required_at[i - 1] + 1 : 0;
      const std::size_t end = required_at[i];
      std::vector<Next> block(end - begin);
      for (std::size_t q = end; q-- > begin;)
        for (unsigned comma = 0; comma < 2; ++comma) {
          Rule rule{step(comma, members[q], after[q + 1][1])};
          if (q + 1 < end)
            rule.push_back({block[q + 1 - begin][comma]});
          block[q - begin][comma] = New(std::move(rule));
        }
      Next next;
      for (unsigned comma = 0; comma < 2; ++comma) {
        Rule rule{step(comma, members[end], spine[1])};
        if (begin < end)
          rule.push_back({block[0][comma]});
        next[comma] = New(std::move(rule));
      }
      spine = next;
    }
    return braces(spine[0]);
  }
  std::uint32_t Array(const json::Value& schema, std::size_t depth) {
    // Best effort reads a missing items schema as any value, like `items: {}`:
    // one untyped array must not drop the rest of a tool's arguments.
    static const json::Value kAnyItem = json::Value::object();
    const auto* items = schema.find("items");
    if (!items && !ignore_unknown_keys_)
      Invalid("arrays require an items schema");
    if (!items)
      items = &kAnyItem;
    auto bound = [&](const char* name, std::size_t fallback) {
      const auto* value = schema.find(name);
      if (!value)
        return fallback;
      if (!value->is_number() || value->as_double() < 0 ||
          value->as_double() > std::numeric_limits<std::uint32_t>::max() ||
          std::floor(value->as_double()) != value->as_double())
        Invalid("array bounds must be nonnegative 32-bit integers");
      return value->as_size();
    };
    const auto minimum = bound("minItems", 0);
    const auto maximum =
        bound("maxItems", std::numeric_limits<std::uint32_t>::max());
    if (minimum > maximum)
      throw JsonSchemaEmpty("JSON Schema: minItems exceeds maxItems");
    const auto item = Visit(*items, depth + 1);
    if (maximum == 0)
      return Seq({Byte('['), ws_, Byte(']')});
    const auto additional = Seq({ws_, Byte(','), ws_, item});
    const auto required = minimum ? minimum - 1 : 0;
    const auto tail = schema.contains("maxItems")
                          ? AtMost(additional, maximum - required - 1)
                          : Repeat(additional);
    auto members = Seq({item, Exact(additional, required), tail});
    if (!minimum)
      members = Optional(members);
    return Seq({Byte('['), ws_, members, ws_, Byte(']')});
  }
  const json::Value& schema_;
  bool strict_;
  bool open_objects_;
  // Response schemas permit open objects while keeping untyped leaves and
  // unsupported keywords as errors.
  bool open_response_objects_;
  bool ignore_unknown_keys_{false};
  JsonConstraint::ValueSyntax values_;
  JsonSchemaRegexCache owned_regex_cache_;
  JsonSchemaRegexCache* regex_cache_;
  std::shared_ptr<JsonConstraint> grammar_{new JsonConstraint};
  std::uint32_t ws_, string_, key_, integer_, number_, bool_, null_;
  std::map<std::size_t, std::uint32_t> generic_values_;
  std::map<const json::Value*, std::uint32_t> compiled_;
  std::deque<json::Value> derived_;
  std::map<std::pair<const json::Value*, bool>,
           std::shared_ptr<const JsonSchemaLexeme>>
      value_checks_;
  std::size_t properties_{0}, enum_values_{0}, string_characters_{0};
  std::size_t conjunctions_{0};
};

std::shared_ptr<const JsonConstraint> JsonConstraint::Compile(
    const json::Value& schema, bool strict, bool open_objects) {
  auto serialized = schema.dump();
  if (serialized.size() > kMaxSchemaBytes)
    Invalid("maximum schema size is 2 MiB");
  std::tuple key{std::move(serialized), strict, open_objects};
  // Bounded cache; compile outside the lock so unrelated HTTP requests proceed.
  static JsonSchemaGrammarCache<decltype(key)> cache;
  if (auto cached = cache.Lookup(key))
    return cached;
  auto grammar = JsonConstraintCompiler(schema, strict, false, open_objects)
                     .Compile(false);
  return cache.Insert(std::move(key), std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::Object() {
  static const auto grammar = [] {
    const json::Value schema;
    return JsonConstraintCompiler(schema, false).Compile(true);
  }();
  return grammar;
}

namespace {

// The JSON argument grammar every tool route validates a schema with first.
struct ToolSchemaValidation {
  json::Value normalized;
  std::shared_ptr<const JsonConstraint> grammar;
  bool best_effort{false};
  // An untyped, open schema: any argument object, before route exceptions.
  bool open_untyped{false};
};

ToolSchemaValidation ValidateToolSchema(
    const json::Value& schema, bool strict,
    JsonSchemaRegexCache* regex_cache = nullptr) {
  ToolSchemaValidation result;
  const auto* properties = schema.find("properties");
  const auto* additional = schema.find("additionalProperties");
  const bool untyped = !strict && (!properties || properties->empty()) &&
                       (!additional || additional->is_bool());
  auto& normalized = result.normalized;
  normalized = schema;
  // A root reference already supplies the object schema. Injecting an empty,
  // closed sibling object would intersect away its declared arguments.
  if (!strict && !normalized.contains("$ref")) {
    if (!normalized.contains("type"))
      normalized["type"] = "object";
    // Finite object values also supply their own fields.
    if (!normalized.contains("const") && !normalized.contains("enum")) {
      if (!normalized.contains("properties"))
        normalized["properties"] = json::Value::object();
      if (!normalized.contains("additionalProperties"))
        normalized["additionalProperties"] = false;
    }
  }
  auto& grammar = result.grammar;
  auto& best_effort = result.best_effort;
  // As in llama.cpp, a required call uses the same argument grammar as an
  // optional one; tool_choice only decides whether a call must happen.
  try {
    // Validation-only on native models; generic JSON models keep this grammar.
    grammar =
        JsonConstraintCompiler(normalized, strict, true, false, {}, regex_cache)
            .Compile(false);
  } catch (const std::invalid_argument&) {
    if (strict)
      throw;
    best_effort = true;
    // Unsupported non-strict keywords are guidance, but must not discard
    // supported nested requirements, bounds or finite values.
    try {
      grammar = JsonConstraintCompiler(normalized, strict, true, false, {},
                                       regex_cache)
                    .Compile(false, true);
    } catch (const std::invalid_argument&) {
      grammar.reset();
    }
  }
  const bool preserve_root =
      grammar && (schema.contains("const") || schema.contains("enum") ||
                  schema.contains("anyOf") || schema.contains("$ref"));
  const bool open =
      additional && additional->is_bool() && additional->as_bool();
  // Use the same untyped decision on both routes: a JSON-only neighbor must
  // not turn a best-effort tool into an empty-arguments grammar (#324).
  result.open_untyped = grammar && untyped && !preserve_root &&
                        !ClosedProperties(schema, best_effort) &&
                        (best_effort || open);
  return result;
}

}  // namespace

std::shared_ptr<const JsonConstraint> JsonConstraint::ToolParameters(
    const json::Value& schema, bool strict, ToolFormat format) {
  if (format != ToolFormat::kJson)
    return ToolParameters(schema, strict, Syntax(format));
  // Ordinary agent tools may explicitly allow extra nested properties. Keep
  // their requirements/types without relaxing strict output schemas.
  using Key = std::tuple<std::string, bool>;
  static JsonSchemaGrammarCache<Key> cache;
  Key key{schema.dump(), strict};
  if (std::get<0>(key).size() > kMaxSchemaBytes)
    Invalid("maximum schema size is 2 MiB");
  if (auto cached = cache.Lookup(key))
    return cached;
  auto validation = ValidateToolSchema(schema, strict);
  auto& grammar = validation.grammar;
  if (validation.open_untyped)
    grammar = Object();
  if (!grammar && !strict)
    grammar = Object();
  return cache.Insert(std::move(key), std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::OpenToolParameters(
    ToolFormat format) {
  if (format == ToolFormat::kJson)
    return Object();
  return OpenToolParameters(Syntax(format));
}

namespace {

void CheckTaggedArguments(const JsonConstraint::TaggedArguments& tags) {
  // A closer is value_close or, instead, both per-key parts.
  const bool keyed = !tags.value_close_prefix.empty();
  if (tags.parameter_open.empty() || tags.raw_value_open.empty() ||
      tags.typed_value_open.empty() ||
      tags.raw_value_open.front() != tags.typed_value_open.front() ||
      tags.value_close.empty() != keyed ||
      keyed == tags.value_close_suffix.empty())
    Invalid(
        "tagged arguments need nonempty tags whose value openers share their "
        "first byte, and value_close or value_close_prefix/_suffix");
}

}  // namespace

std::shared_ptr<const JsonConstraint> JsonConstraint::ToolParameters(
    const json::Value& schema, bool strict, const ToolSyntax& syntax) {
  if (syntax.tagged)
    CheckTaggedArguments(*syntax.tagged);
  // Only the argument spelling decides this grammar.
  using Key = std::tuple<std::string, bool, std::optional<TaggedArguments>,
                         ValueSyntax>;
  static JsonSchemaGrammarCache<Key> cache;
  Key key{schema.dump(), strict, syntax.tagged,
          syntax.tagged ? ValueSyntax{} : syntax.values};
  if (std::get<0>(key).size() > kMaxSchemaBytes)
    Invalid("maximum schema size is 2 MiB");
  if (auto cached = cache.Lookup(key))
    return cached;
  JsonSchemaRegexCache regex_cache;
  auto validation = ValidateToolSchema(schema, strict, &regex_cache);
  const auto& normalized = validation.normalized;
  auto& grammar = validation.grammar;
  auto& best_effort = validation.best_effort;
  if (syntax.tagged) {
    // Native tags retain the syntax already taught by each model's chat
    // template, unlike an injected JSON envelope.
    const auto& tags = *syntax.tagged;
    const bool untyped_tags = tags.raw_value_open == tags.typed_value_open;
    const bool open_untyped = validation.open_untyped &&
                              !(untyped_tags && HasPropertySchemas(schema));
    if (open_untyped) {
      grammar = OpenToolParameters(syntax);
    } else if (grammar) {
      try {
        grammar = JsonConstraintCompiler(normalized, strict, true, false, {},
                                         &regex_cache)
                      .ToolParameters(tags, best_effort);
      } catch (const std::invalid_argument&) {
        if (strict)
          throw;
        grammar.reset();
        best_effort = true;
      }
    }
    if (!grammar && best_effort && open_untyped)
      grammar = OpenToolParameters(syntax);
    // Never switch a native model to a JSON envelope: one tool's schema would
    // change every call's syntax and contradict the chat template and history
    // (#383). Keep native tags and enforce what they can carry, as llama.cpp.
    if (!grammar) {
      try {
        grammar = JsonConstraintCompiler(normalized, strict, true, false, {},
                                         &regex_cache)
                      .LooseToolParameters(tags);
      } catch (const std::invalid_argument&) {
        grammar = OpenToolParameters(syntax);
      }
    }
  } else {
    if (validation.open_untyped) {
      grammar = OpenToolParameters(syntax);
    } else if (grammar) {
      // The JSON grammar validated the schema; spell the same contract
      // natively.
      try {
        grammar = JsonConstraintCompiler(normalized, strict, true, false,
                                         syntax.values, &regex_cache)
                      .Compile(false, best_effort);
      } catch (const std::invalid_argument&) {
        if (strict)
          throw;
        grammar.reset();
      }
    }
    // A native syntax has no second call form to fall back to: a best-effort
    // tool keeps its envelope with any argument object.
    if (!grammar && !strict)
      grammar = OpenToolParameters(syntax);
  }
  return cache.Insert(std::move(key), std::move(grammar));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::OpenToolParameters(
    const ToolSyntax& syntax) {
  if (syntax.tagged)
    CheckTaggedArguments(*syntax.tagged);
  using Key = std::pair<std::optional<TaggedArguments>, ValueSyntax>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const JsonConstraint>> cache;
  const Key key{syntax.tagged, syntax.tagged ? ValueSyntax{} : syntax.values};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
  }
  const auto schema = json::Value::object();
  auto grammar = syntax.tagged ? JsonConstraintCompiler(schema, false)
                                     .OpenToolParameters(*syntax.tagged)
                               : JsonConstraintCompiler(schema, false, true,
                                                        false, syntax.values)
                                     .Compile(true);
  const std::lock_guard lock(mutex);
  if (const auto found = cache.find(key); found != cache.end())
    return found->second;
  return cache.emplace(key, std::move(grammar)).first->second;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithReasoning(
    std::shared_ptr<const JsonConstraint> answer, std::string_view close,
    std::string_view open, std::size_t strict, bool open_required) {
  if (close.empty())
    throw std::invalid_argument("reasoning close delimiter must not be empty");
  if (strict >= close.size())
    throw std::invalid_argument("strict reasoning close must end inside it");
  if (open_required && open.empty())
    throw std::invalid_argument(
        "a required reasoning opener must not be empty");
  // Cache separately from schema compilation. No mutable phase belongs to the
  // model or cache: the normal grammar stack carries it through sampler copies,
  // draft rejection and request restart.
  using Key = std::tuple<std::shared_ptr<const JsonConstraint>, std::string,
                         std::string, std::size_t, bool>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const JsonConstraint>> cache;
  Key key{answer, std::string(close), std::string(open), strict, open_required};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
  }
  auto grammar = std::shared_ptr<JsonConstraint>(new JsonConstraint(*answer));
  grammar->reasoning_rules_ = static_cast<std::uint32_t>(answer->rules_.size());
  grammar->reasoning_lexemes_ =
      static_cast<std::uint32_t>(answer->lexemes_.size());
  if (!answer->reasoning_tool_prefix_.empty()) {
    using End = JsonSchemaLexeme::ReasoningEnd;
    const auto lexeme = [&](End end) {
      const auto id =
          static_cast<std::uint32_t>(kLexeme | grammar->lexemes_.size());
      grammar->lexemes_.push_back(JsonSchemaLexeme::Reasoning(
          answer->reasoning_tool_prefix_, end, std::string(close)));
      return id;
    };
    Rule roots{{lexeme(End::kExplicit), answer->root_},
               {lexeme(End::kTool), answer->reasoning_tool_root_}};
    if (grammar->automatic_tools_) {
      roots.push_back({});
      roots.push_back({lexeme(End::kUnfinished)});
    }
    grammar->root_ = grammar->rules_.size();
    grammar->rules_.push_back(std::move(roots));
  } else {
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + close.size());
    for (std::size_t prefix = 0; prefix < close.size(); ++prefix) {
      // Automatic calls must not turn a natural reasoning-only stop into a
      // mandatory call. The request's output cap also remains independent.
      if (grammar->automatic_tools_)
        grammar->rules_[base + prefix].push_back({});
      std::vector<std::bitset<256>> transitions(close.size() + 1);
      for (unsigned byte = 0; byte < 256; ++byte) {
        std::string candidate(close.substr(0, prefix));
        candidate += static_cast<char>(byte);
        std::size_t matched = std::min(candidate.size(), close.size());
        while (matched && !candidate.ends_with(close.substr(0, matched)))
          --matched;
        transitions[matched].set(byte);
      }
      for (std::size_t matched = 0; matched <= close.size(); ++matched) {
        // Past `strict` bytes of the close, only its next byte continues.
        if (transitions[matched].none() ||
            (strict && prefix >= strict && matched != prefix + 1))
          continue;
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(transitions[matched]);
        grammar->rules_[base + prefix].push_back(
            {static_cast<std::uint32_t>(terminal),
             matched == close.size()
                 ? answer->root_
                 : base + static_cast<std::uint32_t>(matched)});
      }
    }
    grammar->root_ = base;
  }
  if (!open.empty()) {
    // Reasoning is not open yet: the output either starts with the provider's
    // opener, then reasons, or (unless the opener is required) answers
    // directly.
    Sequence opened;
    for (const unsigned char byte : open)
      opened.push_back(kTerminal | byte);
    opened.push_back(grammar->root_);
    if (open_required)
      grammar->rules_.push_back({std::move(opened)});
    else
      grammar->rules_.push_back({{answer->root_}, std::move(opened)});
    grammar->root_ = grammar->rules_.size() - 1;
  }
  const std::lock_guard lock(mutex);
  if (const auto found = cache.find(key); found != cache.end())
    return found->second;
  if (cache.size() >= 16)
    cache.erase(cache.begin());
  return cache.emplace(std::move(key), std::move(grammar)).first->second;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, ToolFormat format) {
  return BuildTools(std::move(answer), std::move(tools), required, parallel,
                    format == ToolFormat::kJson ? nullptr : &Syntax(format));
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, const ToolSyntax& syntax) {
  // A call may end without a close literal when its arguments are one JSON
  // object after a name suffix: the object's last brace ends it (Mistral's
  // [TOOL_CALLS]NAME[ARGS]{...}). Tagged and keyword arguments have no such
  // end.
  const bool ends_itself = !syntax.name_suffix.empty() && !syntax.tagged &&
                           !syntax.values.keyword_root;
  if (syntax.open.empty() || (syntax.close.empty() && !ends_itself))
    Invalid("a tool syntax needs open and close literals");
  return BuildTools(std::move(answer), std::move(tools), required, parallel,
                    &syntax);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    ToolFormat format, std::string_view end) {
  return BuildTools(nullptr, {}, false, false,
                    format == ToolFormat::kJson ? nullptr : &Syntax(format),
                    /*forbid_calls=*/true, end);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    const ToolSyntax& syntax, std::string_view end) {
  if (syntax.open.empty())
    Invalid("a tool syntax needs an open literal");
  return BuildTools(nullptr, {}, false, false, &syntax, /*forbid_calls=*/true,
                    end);
}

// Without a syntax, calls use the JSON envelope a non-native model is
// instructed to write.
std::shared_ptr<const JsonConstraint> JsonConstraint::BuildTools(
    std::shared_ptr<const JsonConstraint> answer, std::vector<Tool> tools,
    bool required, bool parallel, const ToolSyntax* syntax, bool forbid_calls,
    std::string_view forbid_end) {
  if (tools.empty() && !forbid_calls)
    return answer;
  using Key =
      std::tuple<std::shared_ptr<const JsonConstraint>, std::vector<Tool>, bool,
                 bool, std::optional<ToolSyntax>, bool, std::string>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const JsonConstraint>> cache;
  const Key key{answer,
                std::move(tools),
                required,
                parallel,
                syntax ? std::optional<ToolSyntax>(*syntax) : std::nullopt,
                forbid_calls,
                std::string(forbid_end)};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
  }
  const bool plain_answer = !answer;
  auto grammar = std::shared_ptr<JsonConstraint>(
      new JsonConstraint(answer ? *answer : *Object()));
  grammar->stop_only_when_complete_ = !plain_answer && !parallel;
  grammar->automatic_tools_ = plain_answer && !required;
  Rule alternatives;
  if (!required && answer)
    alternatives.push_back({answer->root_});
  auto check_capacity = [&](std::size_t rules, std::size_t classes,
                            std::size_t lexemes,
                            std::size_t argument_sets = 0) {
    auto fits = [](std::size_t current, std::size_t extra) {
      return current <= kMaxRules && extra <= kMaxRules - current;
    };
    if (!fits(grammar->rules_.size(), rules) ||
        !fits(grammar->classes_.size(), classes) ||
        !fits(grammar->lexemes_.size(), lexemes) ||
        !fits(grammar->argument_sets_.size(), argument_sets))
      Invalid("combined tool grammar exceeds its resource budget");
  };
  auto literal = [&](std::string_view text) {
    check_capacity(1, 0, 0);
    Sequence bytes;
    for (unsigned char byte : text)
      bytes.push_back(kTerminal | byte);
    const auto id = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({std::move(bytes)});
    return id;
  };
  const bool tagged = syntax && syntax->tagged;
  // Tagged calls in one shared block (DeepSeek's) or one block each (Qwen's).
  const bool block = syntax && !syntax->block_close.empty();
  const std::string separator = syntax ? syntax->call_separator : "";
  const std::string_view marker =
      syntax ? std::string_view(syntax->open) : "<tool_call>";
  const auto end =
      literal(syntax ? std::string_view(syntax->close) : "}</tool_call>");
  // llama.cpp SPACE_RULE: empty, one space, or 1–2 newlines followed by up to
  // 20 spaces/tabs (common/json-schema-to-grammar.cpp).
  auto space_rule = [&] {
    const auto space = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    const auto single_space = literal(" ");
    const auto newline = literal("\n");
    const auto double_newline = literal("\n\n");
    std::bitset<256> indentation;
    indentation.set(' ');
    indentation.set('\t');
    const auto indent =
        static_cast<std::uint32_t>(kTerminal | grammar->classes_.size());
    grammar->classes_.push_back(indentation);
    auto padding = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    for (unsigned count = 0; count < 20; ++count) {
      const auto next = static_cast<std::uint32_t>(grammar->rules_.size());
      grammar->rules_.push_back({{}, {indent, padding}});
      padding = next;
    }
    grammar->rules_[space].push_back({single_space});
    grammar->rules_[space].push_back({newline, padding});
    grammar->rules_[space].push_back({double_newline, padding});
    return space;
  };
  const auto calls = static_cast<std::uint32_t>(grammar->rules_.size());
  grammar->rules_.push_back({});
  // In tool-only mode ordinary text remains unconstrained until a canonical
  // call marker. The small prefix automaton is carried by the request grammar,
  // including across tokens, speculative rollback and sampler copies.
  auto text = [&](std::uint32_t target) {
    check_capacity(marker.size(), marker.size() * 256, 0);
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + marker.size());
    for (std::size_t prefix = 0; prefix < marker.size(); ++prefix) {
      grammar->rules_[base + prefix].push_back({});
      std::vector<std::bitset<256>> transitions(marker.size() + 1);
      for (unsigned byte = 0; byte < 256; ++byte) {
        std::string candidate(marker.substr(0, prefix));
        candidate += static_cast<char>(byte);
        auto matched = std::min(candidate.size(), marker.size());
        while (matched && !candidate.ends_with(marker.substr(0, matched)))
          --matched;
        transitions[matched].set(byte);
      }
      for (std::size_t matched = 0; matched <= marker.size(); ++matched) {
        if (transitions[matched].none() ||
            (matched == marker.size() && target == UINT32_MAX))
          continue;
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(transitions[matched]);
        grammar->rules_[base + prefix].push_back(
            {static_cast<std::uint32_t>(terminal),
             matched == marker.size()
                 ? target
                 : base + static_cast<std::uint32_t>(matched)});
      }
    }
    return base;
  };
  const auto prose = plain_answer && !forbid_calls ? text(calls) : UINT32_MAX;
  if (forbid_calls) {
    // Text whose automaton never completes the marker; a complete
    // `forbid_end` ends it. The states are the proper prefixes of both
    // literals, each byte moving to the longest suffix that is one.
    std::vector<std::string> states{""};
    for (const std::string_view literal : {marker, forbid_end})
      for (std::size_t length = 1; length < literal.size(); ++length)
        if (std::ranges::find(states, literal.substr(0, length)) ==
            states.end())
          states.emplace_back(literal.substr(0, length));
    check_capacity(states.size() + 1, states.size() * 256, 0);
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + states.size());
    const auto ended = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{}});
    for (std::size_t state = 0; state < states.size(); ++state) {
      grammar->rules_[base + state].push_back({});
      std::map<std::uint32_t, std::bitset<256>> transitions;
      for (unsigned byte = 0; byte < 256; ++byte) {
        const auto candidate = states[state] + static_cast<char>(byte);
        if (candidate.ends_with(marker))
          continue;
        if (!forbid_end.empty() && candidate.ends_with(forbid_end)) {
          transitions[ended].set(byte);
          continue;
        }
        std::size_t next = 0;
        for (std::size_t other = 1; other < states.size(); ++other)
          if (states[other].size() > states[next].size() &&
              candidate.ends_with(states[other]))
            next = other;
        transitions[base + static_cast<std::uint32_t>(next)].set(byte);
      }
      for (const auto& [target, bytes] : transitions) {
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(bytes);
        grammar->rules_[base + state].push_back(
            {static_cast<std::uint32_t>(terminal), target});
      }
    }
    grammar->root_ = base;
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
    if (cache.size() >= 16)
      cache.erase(cache.begin());
    return cache.emplace(key, std::move(grammar)).first->second;
  }
  // As in llama.cpp's DeepSeek V4 and Qwen3-Coder parsers, calls end the
  // output: parallel calls share one DeepSeek block, Qwen calls may follow
  // each other, and no text may follow them. Text after a call is where
  // echoed framing used to leak into content (#383, #438).
  const bool qwen = tagged && !block;
  const bool ends_output = tagged || block || !plain_answer;
  auto after = ends_output ? static_cast<std::uint32_t>(grammar->rules_.size())
               : parallel  ? prose
                           : text(UINT32_MAX);
  if (ends_output) {
    grammar->rules_.push_back({{}});
    if (qwen) {
      const auto space = space_rule();
      grammar->rules_[after] = {{space}};
      if (parallel)
        grammar->rules_[after].push_back(
            {space, literal(separator + std::string(marker)), calls});
    } else if (parallel && !block) {
      const auto begin = literal(separator + std::string(marker));
      grammar->rules_[after].push_back({begin, calls});
    }
  }
  if (block) {
    const auto finish = literal(syntax->block_close);
    const auto tail = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.push_back({{finish, after}});
    if (parallel) {
      if (separator.empty())
        grammar->rules_[tail].push_back({calls});
      else
        grammar->rules_[tail].push_back({literal(separator), calls});
    }
    after = tail;
  }
  std::map<const JsonConstraint*, std::uint32_t> imported;
  if (answer)
    imported.emplace(answer.get(), answer->root_);
  // Native headers may end the reasoning phase.
  const bool reasoning_header = syntax && syntax->reasoning_header;
  if (reasoning_header) {
    grammar->reasoning_tool_prefix_ = syntax->open + syntax->name_prefix;
    grammar->reasoning_tool_root_ = grammar->rules_.size();
    grammar->rules_.push_back({});
  }
  for (const auto& [name, arguments] : std::get<std::vector<Tool>>(key)) {
    if (syntax &&
        name.find_first_of(syntax->name_delimiters) != std::string::npos)
      Invalid("function name cannot be written in this tool syntax: " + name);
    const std::string repeated =
        syntax && (!syntax->repeat_prefix.empty() ||
                   !syntax->repeat_suffix.empty())
            ? syntax->repeat_prefix + name + syntax->repeat_suffix
            : std::string();
    const auto begin = literal(
        syntax ? syntax->name_prefix + name + syntax->name_suffix + repeated
               : "{\"name\":" + json::Value(name).dump() + ",\"arguments\":");
    const auto header_tail =
        syntax ? name + syntax->name_suffix + repeated : name;
    if (const auto found = imported.find(arguments.get());
        found != imported.end()) {
      grammar->rules_[calls].push_back({begin, found->second, end, after});
      if (reasoning_header) {
        const auto named = literal(header_tail);
        grammar->rules_[grammar->reasoning_tool_root_].push_back(
            {named, found->second, end, after});
      }
      continue;
    }
    check_capacity(arguments->rules_.size(), arguments->classes_.size(),
                   arguments->lexemes_.size(),
                   arguments->argument_sets_.size());
    const auto rules = grammar->rules_.size();
    const auto classes = grammar->classes_.size();
    const auto lexemes = grammar->lexemes_.size();
    const auto argument_sets = grammar->argument_sets_.size();
    grammar->classes_.insert(grammar->classes_.end(),
                             arguments->classes_.begin(),
                             arguments->classes_.end());
    grammar->lexemes_.insert(grammar->lexemes_.end(),
                             arguments->lexemes_.begin(),
                             arguments->lexemes_.end());
    for (auto set : arguments->argument_sets_) {
      for (auto& member : set.members)
        member += rules;
      grammar->argument_sets_.push_back(std::move(set));
    }
    for (auto rule : arguments->rules_) {
      for (auto& sequence : rule)
        for (auto& symbol : sequence)
          symbol = (symbol & kTerminal)
                       ? kTerminal | ((symbol & ~kTerminal) + classes)
                   : (symbol & kLexeme)
                       ? kLexeme | ((symbol & ~kLexeme) + lexemes)
                   : (symbol & kArguments)
                       ? kArguments | ((symbol & ~kArguments) + argument_sets)
                       : symbol + rules;
      grammar->rules_.push_back(std::move(rule));
    }
    const auto root = static_cast<std::uint32_t>(arguments->root_ + rules);
    imported.emplace(arguments.get(), root);
    grammar->rules_[calls].push_back({begin, root, end, after});
    if (reasoning_header) {
      const auto named = literal(header_tail);
      grammar->rules_[grammar->reasoning_tool_root_].push_back(
          {named, root, end, after});
    }
  }
  if (plain_answer && !required)
    alternatives.push_back({prose});
  else if (syntax)
    // A provider call starts at its marker. Unbounded whitespace would let a
    // model refuse a required call with newlines until its token limit.
    alternatives.push_back({space_rule(), literal(marker), calls});
  else
    alternatives.push_back({literal(marker), calls});
  check_capacity(1, 0, 0);
  grammar->root_ = grammar->rules_.size();
  grammar->rules_.push_back(std::move(alternatives));
  const std::lock_guard lock(mutex);
  if (const auto found = cache.find(key); found != cache.end())
    return found->second;
  if (cache.size() >= 16)
    cache.erase(cache.begin());
  return cache.emplace(key, std::move(grammar)).first->second;
}

JsonConstraint::State JsonConstraint::Expand(State pending) const {
  State output;
  std::size_t work = 0;
  while (!pending.empty()) {
    if (++work > kMaxWork || pending.size() + output.size() > kMaxStates)
      throw ConstraintRuntimeError("JSON grammar state limit exceeded");
    auto stack = std::move(pending.back());
    pending.pop_back();
    if (stack.symbols.empty() || (stack.symbols.back() & kLeaf)) {
      output.push_back(std::move(stack));
      continue;
    }
    const auto rule = stack.symbols.back();
    stack.symbols.pop_back();
    if (rule & kArguments) {
      const auto& arguments = argument_sets_.at(rule & ~kArguments);
      if (stack.used_parameters.empty())
        stack.used_parameters.resize(arguments.required.size());
      if (stack.symbols.size() + 2 > kMaxStack)
        throw ConstraintRuntimeError("JSON grammar stack limit exceeded");
      bool complete = true;
      for (std::size_t word = 0; word < arguments.required.size(); ++word)
        complete &= (stack.used_parameters[word] & arguments.required[word]) ==
                    arguments.required[word];
      for (std::size_t i = 0; i < arguments.members.size(); ++i) {
        const auto bit = 1ULL << (i % 64);
        if (stack.used_parameters[i / 64] & bit)
          continue;
        if (pending.size() + output.size() >= kMaxStates)
          throw ConstraintRuntimeError("JSON grammar state limit exceeded");
        auto next = stack;
        next.used_parameters[i / 64] |= bit;
        next.symbols.push_back(rule);
        next.symbols.push_back(arguments.members[i]);
        pending.push_back(std::move(next));
      }
      if (complete) {
        stack.used_parameters.clear();
        pending.push_back(std::move(stack));
      }
      continue;
    }
    const auto& choices = rules_.at(rule);
    for (const auto& sequence : choices) {
      if (stack.symbols.size() + sequence.size() > kMaxStack)
        throw ConstraintRuntimeError("JSON grammar stack limit exceeded");
      // The final alternative owns the popped stack and its buffers.
      auto next = &sequence == &choices.back() ? std::move(stack) : stack;
      next.symbols.insert(next.symbols.end(), sequence.rbegin(),
                          sequence.rend());
      pending.push_back(std::move(next));
    }
  }
  std::ranges::sort(output);
  output.erase(std::unique(output.begin(), output.end()), output.end());
  return output;
}

JsonConstraint::State JsonConstraint::Start() const {
  State pending(1);
  pending.front().symbols.push_back(root_);
  return Expand(std::move(pending));
}

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte) const {
  State next;
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if (symbol & kLexeme) {
      const auto& lexeme = lexemes_.at(symbol & ~kLexeme);
      if (!lexeme->AllowsByte(byte))
        continue;
      auto lexeme_state = stack.lexeme;
      const auto result = lexeme->Advance(lexeme_state, byte);
      if (!result.prefix && !result.complete)
        continue;
      Stack candidate{stack.symbols, std::move(lexeme_state),
                      stack.used_parameters};
      if (result.complete) {
        if (result.prefix)
          next.push_back(candidate);
        candidate.symbols.pop_back();
        candidate.lexeme.clear();
      }
      next.push_back(std::move(candidate));
    } else if (classes_.at(symbol & ~kTerminal).test(byte)) {
      next.push_back(stack);
      next.back().symbols.pop_back();
    }
  }
  return Expand(std::move(next));
}

bool JsonConstraint::Complete(const State& state) const {
  return std::ranges::any_of(
      state, [](const auto& stack) { return stack.symbols.empty(); });
}

bool JsonConstraint::InReasoning(const State& state) const {
  // Until the close or a call header completes, some stack still holds a
  // reasoning rule or lexeme, even where another reads the close's last byte.
  return std::ranges::any_of(state, [&](const auto& stack) {
    return std::ranges::any_of(stack.symbols, [&](std::uint32_t symbol) {
      if (symbol & kLexeme)
        return (symbol & ~kLexeme) >= reasoning_lexemes_;
      return !(symbol & (kTerminal | kArguments)) && symbol >= reasoning_rules_;
    });
  });
}

JsonConstraint::State JsonConstraint::CanonicalMaskState(
    const State& state, std::size_t token_bytes) const {
  auto canonical = state;
  for (auto& stack : canonical)
    if (!stack.symbols.empty() && (stack.symbols.back() & kLexeme))
      lexemes_.at(stack.symbols.back() & ~kLexeme)
          ->CanonicalMaskState(stack.lexeme, token_bytes);
  std::ranges::sort(canonical);
  canonical.erase(std::unique(canonical.begin(), canonical.end()),
                  canonical.end());
  return canonical;
}

ConstraintVocabulary::ConstraintVocabulary(std::uint32_t size,
                                           const Reader& reader) {
  if (size == 0 || size > 1048576)
    throw std::invalid_argument("constraint vocabulary size is unsupported");
  pieces_.reserve(size);
  // Flat links avoid tiny heap allocations. Temporary dense indexes accelerate
  // high-fanout prefixes during construction; retained traversal needs only
  // the compact child lists.
  trie_.reserve(std::min<std::size_t>(size * 4ULL, 4000000));
  next_token_.resize(size, UINT32_MAX);
  std::vector<std::uint32_t> dense_ids{0};
  dense_ids.reserve(trie_.capacity());
  std::vector<std::array<std::uint32_t, 256>> dense(1);
  dense.front().fill(UINT32_MAX);
  std::size_t total_bytes = 0;
  for (std::uint32_t token = 0; token < size; ++token) {
    pieces_.push_back(reader(token));
    const auto& piece = pieces_.back();
    if (piece.stop || piece.text.empty() ||
        piece.text.find('<') != std::string::npos)
      reasoning_boundary_tokens_.push_back(token);
    total_bytes += piece.text.size();
    if (total_bytes > 64 * 1024 * 1024)
      throw std::invalid_argument("constraint vocabulary exceeds 64 MiB");
    if (piece.stop || piece.text.empty())
      continue;
    if (piece.text.size() > 4096)
      throw std::invalid_argument(
          "constraint vocabulary token exceeds 4096 bytes");
    max_token_bytes_ = std::max(max_token_bytes_, piece.text.size());
    std::uint32_t node = 0;
    for (unsigned char byte : piece.text) {
      auto index = dense_ids[node];
      auto child = index == UINT32_MAX ? trie_[node].child : dense[index][byte];
      if (index == UINT32_MAX) {
        unsigned searched = 0;
        while (child != UINT32_MAX && trie_[child].byte != byte) {
          child = trie_[child].sibling;
          ++searched;
        }
        if (searched >= 8 && dense.size() < 8192) {
          index = static_cast<std::uint32_t>(dense.size());
          dense_ids[node] = index;
          auto& entries = dense.emplace_back();
          entries.fill(UINT32_MAX);
          for (auto edge = trie_[node].child; edge != UINT32_MAX;
               edge = trie_[edge].sibling)
            entries[trie_[edge].byte] = edge;
        }
      }
      if (child == UINT32_MAX) {
        if (trie_.size() >= 4000000)
          throw std::invalid_argument(
              "constraint token trie exceeds its node limit");
        child = static_cast<std::uint32_t>(trie_.size());
        const auto sibling = trie_[node].child;
        trie_[node].child = child;
        if (index != UINT32_MAX)
          dense[index][byte] = child;
        trie_.push_back({UINT32_MAX, sibling, UINT32_MAX, byte});
        dense_ids.push_back(UINT32_MAX);
      }
      node = child;
    }
    next_token_[token] = trie_[node].token;
    trie_[node].token = token;
  }
}

std::vector<std::uint8_t> ConstraintVocabulary::Allowed(
    const JsonConstraint& grammar, const JsonConstraint::State& state) const {
  if (std::ranges::any_of(state, [&](const auto& stack) {
        return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
               grammar.lexemes_.at(stack.symbols.back() & ~kLexeme)
                   ->PlainReasoning(stack.lexeme);
      })) {
    // Neither native boundary can begin without '<'. Most vocabulary entries
    // are therefore provably valid without walking their bytes. Boundary,
    // empty and stop tokens still use the complete grammar, including tokens
    // that contain both a boundary and constrained output.
    std::vector<std::uint8_t> mask(pieces_.size(), 1);
    for (const auto token : reasoning_boundary_tokens_)
      mask[token] = Allows(grammar, state, token);
    return mask;
  }
  std::vector<std::uint8_t> mask(pieces_.size());
  if (grammar.Complete(state)) {
    for (std::size_t i = 0; i < pieces_.size(); ++i)
      mask[i] = pieces_[i].stop ||
                (grammar.automatic_tools_ && pieces_[i].text.empty());
    if (grammar.stop_only_when_complete_)
      return mask;
  }
  // Intern the grammar states reached while walking the token trie. Long word
  // tokens share both trie prefixes and string-body transitions; expanding a
  // pushdown state once per byte edge would otherwise dominate decode time.
  constexpr auto kRejected = UINT32_MAX - 1;
  constexpr std::size_t kMaxLiveStates = 8191;  // 8192 including rejection.
  struct CachedState {
    const JsonConstraint::State& state;
    bool direct;
    std::array<std::uint32_t, 256> next;
    CachedState(const JsonConstraint::State& s, const JsonConstraint& grammar)
        : state(s), direct(std::ranges::any_of(s, [&](const auto& stack) {
            return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
                   !grammar.lexemes_.at(stack.symbols.back() & ~kLexeme)
                        ->CacheTransitions();
          })) {
      next.fill(UINT32_MAX);
    }
  };
  // Map keys own the states. Their references survive later insertions.
  std::map<JsonConstraint::State, std::uint32_t> intern;
  std::deque<CachedState> states;
  const auto initial = intern.emplace(state, 0).first;
  states.emplace_back(initial->first, grammar);
  std::size_t work = 0;
  // Numeric predicates retain their scalar text; strings use compact lexer/DFA
  // states. Walk numeric branches with depth-bounded scratch rather than
  // allocating a 256-way transition table for every vocabulary prefix.
  auto direct = [&](auto&& self, std::uint32_t node,
                    const JsonConstraint::State& current) -> void {
    if (++work > kMaxWork)
      throw ConstraintRuntimeError("JSON token mask work limit exceeded");
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      auto next = grammar.Advance(current, trie_[child].byte);
      if (!next.empty())
        self(self, child, next);
    }
  };
  auto walk = [&](auto&& self, std::uint32_t node,
                  std::uint32_t current) -> void {
    if (states[current].direct) {
      direct(direct, node, states[current].state);
      return;
    }
    if (++work > kMaxWork)
      throw ConstraintRuntimeError("JSON token mask work limit exceeded");
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      const auto byte = trie_[child].byte;
      auto& transition = states[current].next[byte];
      if (transition == UINT32_MAX) {
        auto next = grammar.Advance(states[current].state, byte);
        if (next.empty()) {
          transition = kRejected;
          continue;
        }
        if (states.size() >= kMaxLiveStates && !intern.contains(next)) {
          // Cache capacity is an optimization limit, not a language limit.
          direct(direct, child, next);
          continue;
        }
        auto [found, inserted] =
            intern.try_emplace(std::move(next), states.size());
        transition = found->second;
        if (inserted) {
          states.emplace_back(found->first, grammar);
        }
      }
      if (transition != kRejected)
        self(self, child, transition);
    }
  };
  walk(walk, 0, 0);
  if (std::ranges::none_of(mask, [](auto value) { return value != 0; }))
    throw ConstraintRuntimeError("JSON constraint has no valid token");
  return mask;
}

JsonConstraint::State ConstraintVocabulary::Accept(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if ((piece.stop || (grammar.automatic_tools_ && piece.text.empty())) &&
      grammar.Complete(state))
    return state;
  if (piece.stop || piece.text.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  auto next = state;
  for (unsigned char byte : piece.text)
    next = grammar.Advance(next, byte);
  if (next.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  return next;
}

bool ConstraintVocabulary::Allows(const JsonConstraint& grammar,
                                  const JsonConstraint::State& state,
                                  std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if (grammar.stop_only_when_complete_ && grammar.Complete(state))
    return piece.stop;
  if (piece.stop)
    return grammar.Complete(state);
  if (piece.text.empty())
    return grammar.automatic_tools_ && grammar.Complete(state);
  auto next = state;
  for (const unsigned char byte : piece.text) {
    next = grammar.Advance(next, byte);
    if (next.empty())
      return false;
  }
  return true;
}

TokenConstraint::MaskEntry TokenConstraint::LookupOrBuild(
    const JsonConstraint::State& state) const {
  auto canonical =
      grammar->CanonicalMaskState(state, vocabulary->max_token_bytes_);
  {
    const std::lock_guard lock(mutex_);
    if (initial_state_.empty())
      initial_state_ = grammar->CanonicalMaskState(
          grammar->Start(), vocabulary->max_token_bytes_);
    if (const auto found = masks_.find(canonical); found != masks_.end()) {
      lru_.splice(lru_.begin(), lru_, found->second.lru);
      return found->second.entry;
    }
  }
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(
      vocabulary->Allowed(*grammar, canonical));
  auto bits = std::make_shared<TokenBitmask>();
  bits->words.assign((bytes->size() + 31U) / 32U, 0U);
  for (std::size_t i = 0; i < bytes->size(); ++i) {
    if ((*bytes)[i] != 0)
      bits->words[i >> 5] |= (std::uint32_t{1} << (i & 31U));
    else
      bits->restricts = true;
  }
  MaskEntry entry{std::move(bytes), std::move(bits)};
  const std::lock_guard lock(mutex_);
  if (const auto found = masks_.find(canonical); found != masks_.end()) {
    lru_.splice(lru_.begin(), lru_, found->second.lru);
    return found->second.entry;
  }
  // Each entry holds a byte and a bit mask of the whole vocabulary (about
  // 280 KiB for a 248K-token model). Long tool calls revisit at most a few
  // dozen canonical states, so 128 entries keep them without unbounded RAM.
  if (masks_.size() >= kMaskCacheEntries) {
    // Every request needs the initial mask, even when the model state is
    // cached. Keep it within the LRU budget instead of rebuilding the entire
    // vocabulary mask after each completed native call.
    auto victim = std::prev(lru_.end());
    if (*victim == initial_state_ && victim != lru_.begin())
      --victim;
    masks_.erase(*victim);
    lru_.erase(victim);
  }
  auto [slot, inserted] =
      masks_.emplace(std::move(canonical), CacheSlot{std::move(entry), {}});
  (void)inserted;
  lru_.push_front(slot->first);
  slot->second.lru = lru_.begin();
  return slot->second.entry;
}

std::shared_ptr<const std::vector<std::uint8_t>> TokenConstraint::Allowed(
    const JsonConstraint::State& state) const {
  return LookupOrBuild(state).bytes;
}

std::shared_ptr<const TokenBitmask> TokenConstraint::LookupCachedBitmask(
    const JsonConstraint::State& state) const {
  auto canonical =
      grammar->CanonicalMaskState(state, vocabulary->max_token_bytes_);
  const std::lock_guard lock(mutex_);
  const auto found = masks_.find(canonical);
  if (found == masks_.end())
    return nullptr;
  lru_.splice(lru_.begin(), lru_, found->second.lru);
  return found->second.entry.bits;
}

std::string JsonConstraintCompiler::Describe(const JsonConstraint& grammar) {
  std::string out;
  const auto number = [&](std::uint64_t value) {
    out += std::to_string(value);
    out += ' ';
  };
  const auto bytes = [&](const std::bitset<256>& set) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (std::size_t i = 0; i < 256; i += 4)
      out += kHex[(set[i] ? 1 : 0) | (set[i + 1] ? 2 : 0) |
                  (set[i + 2] ? 4 : 0) | (set[i + 3] ? 8 : 0)];
    out += '\n';
  };
  out += "root ";
  number(grammar.root_);
  out += "\nprompt " + json::Value(grammar.prompt_).dump() + "\nflags ";
  number(grammar.stop_only_when_complete_);
  number(grammar.automatic_tools_);
  number(grammar.reasoning_tool_root_);
  number(grammar.reasoning_rules_);
  number(grammar.reasoning_lexemes_);
  out += json::Value(grammar.reasoning_tool_prefix_).dump() + '\n';
  for (std::size_t i = 0; i < grammar.rules_.size(); ++i) {
    out += "rule ";
    number(i);
    for (const auto& sequence : grammar.rules_[i]) {
      out += "| ";
      for (const auto symbol : sequence)
        number(symbol);
    }
    out += '\n';
  }
  for (std::size_t i = 0; i < grammar.classes_.size(); ++i) {
    out += "class ";
    number(i);
    bytes(grammar.classes_[i]);
  }
  // Lexemes are opaque; their alphabet and verdicts on probes that
  // cover strings, numbers, raw text and reasoning stand in for them.
  static const std::array<std::string_view, 24> kProbes{
      "",         "\"",   "\"a\"",         "\"\\u00e9\"", "\"abcdefgh\"",
      "a",        "abc",  "x</parameter>", "0",           "-0",
      "1",        "-1",   "1.5",           "1e3",         "12345678901",
      "-0.25",    "true", "null",          " ",           "\n\t ",
      "</think>", "plan", "<tool_call>",   "\"x\" "};
  for (std::size_t i = 0; i < grammar.lexemes_.size(); ++i) {
    const auto& lexeme = *grammar.lexemes_[i];
    out += "lexeme ";
    number(i);
    number(lexeme.CacheTransitions());
    for (const auto probe : kProbes) {
      const auto match = lexeme.Check(probe);
      out += match.prefix ? 'p' : '-';
      out += match.complete ? 'c' : '-';
    }
    out += ' ';
    std::bitset<256> alphabet;
    for (std::size_t byte = 0; byte < 256; ++byte)
      alphabet[byte] = lexeme.AllowsByte(static_cast<unsigned char>(byte));
    bytes(alphabet);
  }
  for (std::size_t i = 0; i < grammar.argument_sets_.size(); ++i) {
    out += "arguments ";
    number(i);
    for (const auto member : grammar.argument_sets_[i].members)
      number(member);
    out += "| ";
    for (const auto required : grammar.argument_sets_[i].required)
      number(required);
    out += '\n';
  }
  return out;
}

std::string DescribeJsonConstraint(const JsonConstraint& grammar) {
  return JsonConstraintCompiler::Describe(grammar);
}
}  // namespace gufo::sampling

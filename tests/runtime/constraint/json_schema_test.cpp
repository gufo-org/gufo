// Patterns, formats, strings and numbers of a JSON schema as a caller of
// JsonConstraint sees them, with ICU's sets: each schema compiles and matches
// the listed texts, or fails with its exception type and message. The Rust
// tests of json_grammar cover what no caller sees.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace {

using gufo::json::Value;
using gufo::sampling::JsonConstraint;
using gufo::sampling::JsonSchemaEmpty;

constexpr std::uint32_t kAny = UINT32_MAX;
constexpr std::string_view kOk = "ok";

int failures = 0;

std::string Show(std::string_view text) {
  std::string out;
  for (const unsigned char c : text.substr(0, 80)) {
    if (c >= 0x20 && c < 0x7f && c != '\\') {
      out += static_cast<char>(c);
    } else {
      char buffer[8];
      std::snprintf(buffer, sizeof(buffer), "\\x%02x", c);
      out += buffer;
    }
  }
  if (text.size() > 80)
    out += "... (" + std::to_string(text.size()) + " bytes)";
  return out;
}

void Fail(const std::string& what) {
  ++failures;
  std::fprintf(stderr, "json_schema_test: %s\n", what.c_str());
}

// "ok", or which exception the call threw and its message.
template<class F>
std::string Run(F&& call) {
  try {
    call();
    return std::string(kOk);
  } catch (const JsonSchemaEmpty& e) {
    return std::string("empty: ") + e.what();
  } catch (const std::invalid_argument& e) {
    return std::string("invalid: ") + e.what();
  } catch (const std::exception& e) {
    return std::string("other: ") + e.what();
  }
}

std::string Invalid(std::string_view reason) {
  return "invalid: JSON Schema: " + std::string(reason);
}

// The object needs its member, and the member has no value.
constexpr std::string_view kNoValue = "schema has no finite value";

std::string Empty(std::string_view reason) {
  return "empty: JSON Schema: " + std::string(reason);
}

// ---- Values ----

// A value of one schema, as the only member of an object.
class ValueGrammar {
public:
  // `base` is a schema that the value satisfies too.
  explicit ValueGrammar(const Value& schema, const Value* base = nullptr) {
    Value object = Value::object();
    if (base)
      object["$defs"]["base"] = *base;
    object["type"] = "object";
    object["properties"]["a"] = schema;
    object["required"] = Value::array();
    object["required"].push_back("a");
    object["additionalProperties"] = false;
    grammar_ = JsonConstraint::Compile(object, true);
    start_ = Advance(grammar_->Start(), "{\"a\":");
  }

  // Whether the value can go on after `text`, and whether it can end there.
  struct Match {
    bool prefix{false};
    bool complete{false};
  };
  [[nodiscard]] Match Check(std::string_view text) const {
    const auto state = Advance(start_, text);
    Match match;
    if (state.empty())
      return match;
    match.complete = grammar_->Complete(Advance(state, "}"));
    // Whitespace and the brace may also follow a finished value.
    constexpr std::string_view kAfter = "} \t\r\n";
    for (int byte = 0; byte < 256 && !match.prefix; ++byte)
      match.prefix =
          kAfter.find(static_cast<char>(byte)) == kAfter.npos &&
          !grammar_->Advance(state, static_cast<unsigned char>(byte)).empty();
    return match;
  }

private:
  [[nodiscard]] JsonConstraint::State Advance(JsonConstraint::State state,
                                              std::string_view text) const {
    for (const unsigned char byte : text) {
      if (state.empty())
        break;
      state = grammar_->Advance(state, byte);
    }
    return state;
  }

  std::shared_ptr<const JsonConstraint> grammar_;
  JsonConstraint::State start_;
};

// ---- Patterns ----

// 'y' if the pattern accepts `text`, 'p' if it is a live prefix, 'd' if no
// accepted string starts with it.
char Match(const ValueGrammar& grammar, std::string_view text) {
  auto quoted = Value(std::string(text)).dump();
  if (grammar.Check(quoted).complete)
    return 'y';
  quoted.pop_back();
  return grammar.Check(quoted).prefix ? 'p' : 'd';
}

using Texts = std::vector<std::pair<std::string_view, char>>;

// Strings of at most `maximum` codepoints that match one or two patterns.
void Regex(const std::vector<std::string>& patterns, std::uint32_t maximum,
           std::string_view expected, Texts texts = {}) {
  std::string name = "regex";
  auto schema = Value::object();
  schema["type"] = "string";
  auto base = schema;
  for (const auto& pattern : patterns)
    name += " /" + Show(pattern) + "/";
  if (!patterns.empty())
    schema["pattern"] = patterns[0];
  if (patterns.size() > 1) {
    base["pattern"] = patterns[1];
    schema["$ref"] = "#/$defs/base";
  }
  if (maximum != kAny) {
    name += " max " + std::to_string(maximum);
    schema["maxLength"] = static_cast<double>(maximum);
  }
  std::optional<ValueGrammar> grammar;
  const auto got = Run(
      [&] { grammar.emplace(schema, patterns.size() > 1 ? &base : nullptr); });
  if (got != expected)
    return Fail(name + ": " + got + ", expected " + std::string(expected));
  for (const auto& [text, want] : texts)
    if (const char result = grammar ? Match(*grammar, text) : '-';
        result != want)
      Fail(name + " on \"" + Show(text) + "\": " + result + ", expected " +
           want);
}

void Anchored(std::string_view atom, Texts texts) {
  Regex({"^" + std::string(atom) + "$"}, kAny, kOk, texts);
}

// Classes and properties as ECMAScript's Unicode mode defines them, with
// ICU's sets.
void Classes() {
  Anchored("\\d", {{"", 'p'}, {"5", 'y'}, {"\xd9\xa3", 'd'}, {"a", 'd'}});
  Anchored("\\D", {{"5", 'd'}, {"\xd9\xa3", 'y'}, {"a", 'y'}});
  Anchored("\\w", {{"_", 'y'}, {"Z", 'y'}, {"\xc3\xa9", 'd'}});
  Anchored("\\W", {{"_", 'd'}, {"\xc3\xa9", 'y'}});
  Anchored("\\s", {{" ", 'y'},
                   {"\t", 'y'},
                   {"\n", 'y'},
                   {"\xc2\xa0", 'y'},
                   {"\xef\xbb\xbf", 'y'},
                   {"\xe2\x80\xa8", 'y'},
                   {"\xc2\x85", 'd'},
                   {"a", 'd'}});
  Anchored("\\S", {{"\xc2\x85", 'y'}, {" ", 'd'}, {"\xf0\x9f\x98\x80", 'y'}});
  // The dot excludes line terminators only.
  Anchored(".", {{"\t", 'y'},
                 {"\xc2\x85", 'y'},
                 {"\xf0\x9f\x98\x80", 'y'},
                 {"\n", 'd'},
                 {"\r", 'd'},
                 {"\xe2\x80\xa8", 'd'}});
  Anchored("[^x]", {{"x", 'd'}, {"\n", 'y'}});
  Regex({"^[]$"}, kAny, Empty(kNoValue));
  Anchored("[^]", {{"\n", 'y'}, {"\xf0\x9f\x98\x80", 'y'}});
  Anchored("[\\s\\S]", {{"\n", 'y'}});
  Anchored("\\p{L}", {{"\xc3\xa9", 'y'}, {"\xce\xb1", 'y'}, {"5", 'd'}});
  Anchored("\\p{Lu}", {{"A", 'y'}, {"a", 'd'}});
  Anchored("\\P{N}", {{"a", 'y'}, {"5", 'd'}, {"\xd9\xa3", 'd'}});
  Anchored("\\p{Script=Greek}", {{"\xce\xb1", 'y'}, {"a", 'd'}});
  // Escapes and literals.
  Anchored("\\u00e9", {{"\xc3\xa9", 'y'}});
  Anchored("\xc3\xa9", {{"\xc3\xa9", 'y'}});
  Anchored("\\u{1F600}", {{"\xf0\x9f\x98\x80", 'y'}});
  Anchored("\\ud83d\\ude00", {{"\xf0\x9f\x98\x80", 'y'}});
  Anchored("\\u{10FFFF}", {{"\xf4\x8f\xbf\xbf", 'y'}});
  Anchored("\\x41", {{"A", 'y'}});
  Anchored("\\cJ", {{"\n", 'y'}});
  Anchored("\\0", {{std::string_view("\0", 1), 'y'}});
  Anchored("[\\b]", {{"\b", 'y'}});
  Anchored("\\.", {{".", 'y'}, {"a", 'd'}});
  Anchored("\\/", {{"/", 'y'}});
  Anchored("[\\d-]", {{"-", 'y'}, {"5", 'y'}});
  Anchored("[a\\-z]", {{"-", 'y'}, {"z", 'y'}, {"b", 'd'}});
  Anchored("[a-]", {{"-", 'y'}, {"a", 'y'}});
  Anchored("(?:ab)", {{"a", 'p'}, {"ab", 'y'}});
  // Assertions.
  Regex({"^\\b$"}, kAny, Empty(kNoValue));
  Anchored("\\B", {{"", 'y'}});
  Anchored("^", {{"", 'y'}});
  Regex({"^(?=a)$"}, kAny, Empty(kNoValue));
  Anchored("(?!b)", {{"", 'y'}});
  Regex({"^(?=a){2}"}, kAny, kOk, {{"a", 'y'}, {"b", 'd'}});
  // Unanchored patterns match anywhere; every pattern must hold.
  Regex({"a"}, kAny, kOk, {{"xax", 'y'}, {"b", 'p'}});
  Regex({"a", "b"}, 4, kOk,
        {{"a", 'p'}, {"ab", 'y'}, {"ba", 'y'}, {"xaxb", 'y'}});
  Regex({"^a", "b$"}, kAny, kOk, {{"ab", 'y'}, {"axb", 'y'}, {"ba", 'd'}});
  Regex({}, kAny, kOk, {{"", 'y'}, {"\xf4\x8f\xbf\xbf", 'y'}});
}

void Fixtures() {
  Anchored("(?!.*--)[a-z0-9-]{3,12}",
           {{"ab", 'p'}, {"abc-def", 'y'}, {"abc--def", 'd'}});
  Anchored("(?=.*\\d)(?=.*[A-Z]).{8,}",
           {{"Passw0rdX", 'y'}, {"password", 'p'}});
  Regex({"\\bword\\b"}, kAny, kOk, {{"a word.", 'y'}, {"sword", 'p'}});
  Regex({"(?:a|ab)(?:c|bcd)d"}, kAny, kOk,
        {{"abc", 'p'}, {"abcd", 'y'}, {"abbcdd", 'y'}, {"acd", 'y'}});
  Anchored("(?:(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\.){3}\\d{1,3}",
           {{"255.255.255.255", 'y'}, {"256.1.1.1", 'd'}});
  Anchored("\\$\\d+(?:\\.\\d\\d)?",
           {{"$5", 'y'}, {"$5.2", 'p'}, {"$5.25", 'y'}});
  Anchored("(?:(?:a{0,3}b){0,4}c)+",
           {{"ab", 'p'}, {"bbbc", 'y'}, {"aaabaaabaaabaaabc", 'y'}});
  Anchored("\\p{Lu}\\p{Ll}*(?: \\p{Lu}\\p{Ll}*)*",
           {{"Hello World", 'y'}, {"hello", 'd'}});
  Anchored("[\\u0400-\\u04ff\\s]+",
           {{"\xd0\x9f\xd1\x80 \xd0\xb8", 'y'}, {"a", 'd'}});
}

// Sets of strings match no codepoint, but stay distinct from the empty set.
void StringProperties() {
  Regex({"\\p{RGI_Emoji_Flag_Sequence}"}, kAny, Empty(kNoValue));
  Regex({"^\\p{Emoji_Keycap_Sequence}$"}, kAny, Empty(kNoValue));
  Anchored("[^\\p{RGI_Emoji_Flag_Sequence}]",
           {{"", 'p'}, {"a", 'y'}, {"\xe2\x8c\x9a", 'y'}});
  Regex({"[^\\p{RGI_Emoji_Flag_Sequence}]*a[^\\p{RGI_Emoji_Flag_Sequence}]*"},
        3, kOk, {{"x", 'p'}, {"aaa", 'y'}, {"aaaa", 'd'}});
  Anchored("[\\p{RGI_Emoji}a]+",
           {{"\xe2\x8c\x9a", 'y'}, {"aaaa", 'y'}, {"1\xef\xb8\x8f", 'd'}});
  Anchored("(?:[\\p{Basic_Emoji}]|x)*",
           {{"", 'y'}, {"xx", 'y'}, {"\xe2\x8c\x9a", 'y'}});
  Regex({"\\P{RGI_Emoji}"}, kAny, kOk, {{"a", 'y'}, {"\xe2\x8c\x9a", 'p'}});
  for (const char* pattern :
       {"[\\p{RGI_Emoji_Flag_Sequence}-a]", "[a-\\p{Emoji_Keycap_Sequence}]"})
    Regex({pattern}, kAny, Invalid("invalid regex character range"));
}

// Ill-formed UTF-8 in a pattern decodes to U+FFFD per maximal subpart, as
// in ICU.
void IllFormed() {
  constexpr std::string_view kReplacement = "\xef\xbf\xbd";
  const auto times = [&](int n) {
    std::string text;
    for (int i = 0; i < n; ++i)
      text += kReplacement;
    return text;
  };
  for (const auto& [pattern, count] :
       std::initializer_list<std::pair<const char*, int>>{
           {"\xff", 1},
           {"\xe2\x82", 1},
           {"[\xf0\x9f]", 1},
           {"\xc0\xaf", 2},
           {"\xed\xa0\x80", 3}}) {
    const auto accepted = times(count);
    Anchored(pattern, {{accepted, 'y'}});
    if (count > 1)
      Anchored(pattern, {{times(count - 1), 'p'}});
  }
  Anchored("a\xc3", {{"a" + std::string(kReplacement), 'y'}});
}

// Rejections beyond the crate's own tests, as the C++ exception and message;
// \p{...} goes through ICU.
void Rejections() {
  for (const auto& [pattern, reason] :
       std::initializer_list<std::pair<const char*, const char*>>{
           {"(", "truncated regex"},
           {"[", "truncated regex"},
           {"\\", "truncated regex"},
           {"\\p{", "truncated regex"},
           {"a**", "regex repetition has no preceding atom"},
           {"a{", "invalid regex repetition"},
           {"a{,2}", "invalid regex repetition"},
           {"\\k", "unsupported regex escape or backreference"},
           {"\\-", "unsupported regex escape or backreference"},
           {"(?<n>a)", "unsupported regex group, lookbehind or inline flag"},
           {"(?i)a", "unsupported regex group, lookbehind or inline flag"},
           {"\\p{Nope}", "invalid regex Unicode property"},
           {"\\p{Script=Nope}", "invalid regex Unicode property"},
           {"[z-a]", "invalid regex character range"},
           {"\\ud800$", "unpaired surrogate in regex"},
           {"[^\\ud83d]", "unpaired surrogate in regex"},
           {"\\x4$", "invalid regex Unicode escape"},
           {"(\\b)+",
            "regex assertions in unbounded or large repetitions are "
            "unsupported"},
           {"(?=a)*",
            "regex assertions in unbounded or large repetitions are "
            "unsupported"},
           {"^(?:x(?=y)|y(?!x))+$",
            "regex assertions in unbounded or large "
            "repetitions are unsupported"},
       })
    Regex({pattern}, kAny, Invalid(reason));
}

void Limits() {
  std::string empty_groups;
  for (int i = 0; i < 4096; ++i)
    empty_groups += "(?:)";
  Regex({empty_groups}, kAny, kOk, {{"", 'y'}});
  Regex({empty_groups + "a"}, kAny, Invalid("regex exceeds 16384 bytes"));
  Regex({std::string(32, '(') + "a" + std::string(32, ')')}, kAny, kOk,
        {{"a", 'y'}});
  Regex({std::string(33, '(') + std::string(33, ')')}, kAny,
        Invalid("regex nesting exceeds 32 levels"));
  Regex({"a{4294967294}", "a{4294967295}"}, kAny,
        Invalid("regex repetition is too large"));
  Regex({"^[ab]*a[ab]{12}$"}, kAny,
        Invalid("compiled regex exceeds the state budget"));
  // Under a bound the same language fits.
  Regex({"^[ab]*a[ab]{12}$"}, 12, Empty(kNoValue));
  Regex({"(?:(?:(?:a|b|c|d){1,20}x){1,20}y){1,20}"}, kAny, kOk);
}

// ---- String lexemes ----

const char* Name(ValueGrammar::Match match) {
  return match.prefix ? (match.complete ? "PC" : "P")
                      : (match.complete ? "C" : "-");
}

using Checks = std::vector<std::pair<std::string_view, const char*>>;

void CheckAll(const std::string& name, const ValueGrammar& grammar,
              Checks checks) {
  for (const auto& [text, expected] : checks)
    if (const auto got = Name(grammar.Check(text));
        std::string_view(got) != expected)
      Fail(name + " on \"" + Show(text) + "\": " + got + ", expected " +
           expected);
}

// The keywords of `schema` for a value of `type`.
Value Typed(std::string_view schema, const char* type) {
  auto value = gufo::json::parse(schema);
  value["type"] = type;
  return value;
}

void Check(std::string_view schema, const char* type, std::string_view expected,
           Checks checks) {
  std::optional<ValueGrammar> grammar;
  const auto got = Run([&] { grammar.emplace(Typed(schema, type)); });
  const auto name = std::string(type) + " " + std::string(schema);
  if (got != expected)
    return Fail(name + ": " + got + ", expected " + std::string(expected));
  if (grammar)
    CheckAll(name, *grammar, checks);
}

void String(std::string_view schema, std::string_view expected,
            Checks checks = {}) {
  Check(schema, "string", expected, checks);
}

void Strings() {
  // Escapes count as the character they spell; ill-formed UTF-8, unpaired
  // surrogates and control bytes are dead.
  String("{}", kOk,
         {{"\"", "P"},
          {"\"\"", "C"},
          {"\"a\"", "C"},
          {"\"\\u00e9\\u00E9\xc3\xa9\"", "C"},
          {"\"\\ud83d\\ude00\"", "C"},
          {"\"\\u0000\\n\\/\\\"\"", "C"},
          {"\"\xe0\xa0", "P"},
          {"\"\\ud83d\"", "-"},
          {"\"\\ud83d\\u0041\"", "-"},
          {"\"\\udc00\"", "-"},
          {"\"\\x\"", "-"},
          {"\"\x01\"", "-"},
          {"\"\xff\"", "-"},
          {"\"\xc0\xaf\"", "-"},
          {"\"\xed\xa0\x80\"", "-"},
          {"x", "-"},
          {"\"a\"b", "-"}});
  // Lengths count codepoints.
  String(R"({"minLength":2})", kOk,
         {{"\"a\"", "-"},
          {"\"ab\"", "C"},
          {"\"\xc3\xa9\"", "-"},
          {"\"\\ud83d\\ude00\"", "-"},
          {"\"\\u0000\"", "-"}});
  String(R"({"maxLength":3})", kOk,
         {{"\"abc\"", "C"}, {"\"abcd\"", "-"}, {"\"\xf0\x9f\x98\x80\"", "C"}});
  String(R"({"minLength":1,"maxLength":1})", kOk,
         {{"\"\"", "-"}, {"\"\\ud83d\\ude00\"", "C"}, {"\"ab\"", "-"}});
  String(R"({"pattern":"^(?:ab)*c$","maxLength":5})", kOk,
         {{R"("ababc")", "C"},
          {R"("ababa)", "-"},
          {R"("abab\u0061)", "-"},
          {R"("x)", "-"}});
  String(R"({"maxLength":1048576})", kOk, {{"\"a\"", "C"}});
  String(R"({"minLength":1048576})", kOk, {{"\"a", "P"}, {"\"a\"", "-"}});
  // An unanchored pattern keeps any prefix alive; an anchored one does not.
  String(R"({"pattern":"\\d"})", kOk,
         {{"\"ab\"", "-"}, {"\"1.2.3.4\"", "C"}, {"\"\xe0\xa0", "P"}});
  String(R"({"pattern":"^[a-z]+$"})", kOk,
         {{"\"\"", "-"},
          {"\"abc\"", "C"},
          {"\"\xc3\xa9\"", "-"},
          {"\"\xe0\xa0", "-"}});
  String(R"({"pattern":"^\\p{L}{2,}$"})", kOk,
         {{"\"Ab\"", "C"}, {"\"a\"", "-"}, {"\"\xc3\xa9\"", "-"}});
  String(R"({"pattern":"^[\\u00e9a]$"})", kOk,
         {{"\"\xc3\xa9\"", "C"}, {"\"\\u00e9\"", "C"}, {"\"\\u00E9\"", "C"}});
  String(R"({"pattern":"^a","format":"uuid"})", kOk,
         {{"\"a", "P"}, {"\"ab\"", "-"}});
  String(R"({"format":"hostname","minLength":253})", kOk);
  constexpr auto kLengths =
      "string lengths must be nonnegative integers up to 1048576";
  for (const auto& [schema, error] :
       std::initializer_list<std::pair<const char*, std::string>>{
           {R"({"minLength":4,"maxLength":2})", Empty(kNoValue)},
           {R"({"minLength":-1})", Invalid(kLengths)},
           {R"({"maxLength":1.5})", Invalid(kLengths)},
           {R"({"maxLength":1048577})", Invalid(kLengths)},
           {R"({"minLength":"2"})", Invalid(kLengths)},
           {R"({"minLength":null})", Invalid(kLengths)},
           {R"({"pattern":"("})", Invalid("truncated regex")},
           {R"({"pattern":5})", Invalid("pattern must be a string")},
           {R"({"format":"color"})", Invalid("unsupported string format")},
           {R"({"format":null})", Invalid("format must be a string")},
           {R"({"format":"hostname","minLength":254})", Empty(kNoValue)},
           {R"({"minLength":300,"format":"ipv4"})", Empty(kNoValue)},
           {R"({"pattern":"^[0-9]{3}$","format":"ipv4"})", Empty(kNoValue)},
           {R"({"pattern":"^a{3}$","maxLength":2})", Empty(kNoValue)},
       })
    String(schema, error);
}

// ---- Number lexemes ----

void Number(std::string_view schema, bool integer, std::string_view expected,
            Checks checks = {},
            std::initializer_list<std::pair<const char*, bool>> values = {}) {
  const auto* type = integer ? "integer" : "number";
  Check(schema, type, expected, checks);
  // A constant value may have any spelling.
  for (const auto& [text, accepted] : values) {
    auto constant = Typed(schema, type);
    constant["const"] = gufo::json::parse(text);
    const auto got = Run([&] { ValueGrammar{constant}; });
    if ((got == kOk) != accepted)
      Fail(std::string(type) + " " + std::string(schema) + " with " + text +
           ": " + got);
  }
}

void Numbers() {
  // Bounded values are written as plain decimals: no exponent, no leading
  // zeros, at most 16 significant digits.
  Number(R"({"minimum":-1e300})", false, kOk,
         {{"", "P"},
          {"-", "P"},
          {"0", "PC"},
          {"-0", "PC"},
          {"00", "-"},
          {"01", "-"},
          {"1.", "P"},
          {"1.0", "PC"},
          {"-1.5", "PC"},
          {"999.999", "PC"},
          {"1e3", "-"},
          {"1E3", "-"},
          {"+1", "-"},
          {".5", "-"},
          {"--1", "-"},
          {"0.000000000000000000001", "-"}},
         {{"1e3", true}, {"1e-7", true}, {"-1e22", true}, {"\"1\"", false}});
  Number("{}", true, kOk,
         {{"0", "C"}, {"-0", "C"}, {"1000", "PC"}, {"1.", "-"}, {"1.0", "-"}},
         {{"1.0", true},
          {"1e1", true},
          {"-1e22", true},
          {"0.5", false},
          {"1e-7", false}});
  Number(R"({"minimum":1,"maximum":10,"multipleOf":0.5})", false, kOk,
         {{"-", "-"},
          {"0", "-"},
          {"0.5", "-"},
          {"1", "PC"},
          {"1.", "P"},
          {"1.0", "PC"},
          {"1.5", "PC"},
          {"10", "PC"},
          {"10.5", "-"},
          {"11", "-"}},
         {{"1e1", true}, {"1e3", false}, {"0.5", false}});
  Number(R"({"minimum":1,"maximum":10,"multipleOf":0.5})", true, kOk,
         {{"1.5", "-"}, {"2.5", "-"}, {"3", "C"}});
  Number(R"({"exclusiveMinimum":-1.5,"exclusiveMaximum":2.5})", false, kOk,
         {{"-", "P"}, {"-1", "PC"}, {"-1.5", "-"}, {"2", "PC"}, {"2.5", "-"}},
         {{"1e-7", true}, {"-2.5", false}});
  Number(R"({"maximum":1e3,"multipleOf":3})", true, kOk,
         {{"-1", "P"}, {"1", "P"}, {"3", "PC"}, {"10", "P"}, {"1000", "-"}},
         {{"0", true}, {"1e3", false}});
  Number(R"({"minimum":1,"maximum":1})", false, kOk,
         {{"1", "PC"}, {"1.", "P"}, {"1.0", "PC"}, {"1.5", "-"}},
         {{"1.0", true}});
  Number(R"({"minimum":1,"exclusiveMinimum":1})", false, kOk,
         {{"1", "P"}, {"1.0", "P"}, {"1.5", "PC"}},
         {{"1", false}, {"10", true}});
  Number(R"({"minimum":1.1,"maximum":1.9})", false, kOk,
         {{"1", "P"}, {"1.0", "-"}, {"1.5", "PC"}, {"2", "-"}});
  Number(R"({"minimum":123.456,"maximum":123.456})", false, kOk,
         {{"1", "P"}, {"123.456", "PC"}});
  Number(R"({"multipleOf":0.3})", true, kOk,
         {{"1", "P"}, {"3", "PC"}, {"0.3", "-"}});
  Number(R"({"multipleOf":1e-3})", false, kOk, {{"123.456", "PC"}},
         {{"1e-7", false}});
  // Bounds and steps beyond the digit cap.
  Number(R"({"minimum":1e300,"multipleOf":1e-300})", false, kOk,
         {{"0", "-"}, {"1", "P"}, {"1000", "P"}}, {{"1e300", true}});
  Number(R"({"minimum":-1e-300,"maximum":1e-300,"multipleOf":1e-301})", false,
         kOk, {{"0", "PC"}, {"-0", "PC"}, {"1", "-"}});
  Number(R"({"minimum":0.30000000000000004,"maximum":0.4,"multipleOf":0.1})",
         false, kOk, {{"0", "P"}, {"0.3", "-"}, {"0.4", "PC"}});
  for (const auto& [schema, integer, error] :
       std::initializer_list<std::tuple<const char*, bool, std::string>>{
           {R"({"multipleOf":0})", false,
            Invalid("multipleOf must be positive")},
           {R"({"multipleOf":-2})", false,
            Invalid("multipleOf must be positive")},
           {R"({"minimum":"1"})", false,
            Invalid("minimum must be a finite number")},
           {R"({"maximum":null})", false,
            Invalid("maximum must be a finite number")},
           {R"({"multipleOf":true})", false,
            Invalid("multipleOf must be a finite number")},
           {R"({"minimum":2,"maximum":1})", false, Empty(kNoValue)},
           {R"({"minimum":1,"exclusiveMaximum":1})", false, Empty(kNoValue)},
           {R"({"minimum":0.5,"maximum":0.5})", true, Empty(kNoValue)},
           {R"({"minimum":1.1,"maximum":1.9})", true, Empty(kNoValue)},
           {R"({"exclusiveMinimum":0,"exclusiveMaximum":0.1,"multipleOf":0.1})",
            false, Empty(kNoValue)},
       })
    Number(schema, integer, error);
}

void Formats() {
  const std::string long_label = "\"" + std::string(64, 'a') + ".com\"";
  for (const auto& [format, checks] :
       std::initializer_list<std::pair<const char*, Checks>>{
           {"date",
            {{"\"2024-02-29\"", "C"},
             {"\"2000-02-29\"", "C"},
             {"\"2023-02-29\"", "-"},
             {"\"1900-02-29\"", "-"},
             {"\"2024-04-31\"", "-"},
             {"\"2024-13-01\"", "-"}}},
           {"date-time",
            {{"\"2023-12-31T00:00:00+01:00\"", "C"},
             {"\"2023-12-31t23:59:60.5z\"", "C"},
             {"\"2023-12-31 00:00:00Z\"", "-"}}},
           {"duration",
            {{"\"P1W\"", "C"},
             {"\"PT1.5S\"", "C"},
             {"\"P1Y2M3DT4H5M6S\"", "C"},
             {"\"P\"", "-"},
             {"\"PT\"", "-"},
             {"\"P1WT1H\"", "-"}}},
           {"ipv6",
            {{"\"::\"", "C"},
             {"\"::1\"", "C"},
             {"\"2001:db8::8a2e:370:7334\"", "C"},
             {"\"::ffff:192.0.2.1\"", "C"},
             {"\"1:2:3:4:5:6:7:8:9\"", "-"},
             {"\"1::2::3\"", "-"}}},
           {"hostname",
            {{"\"example.com.\"", "C"},
             {"\"-a.com\"", "-"},
             {long_label, "-"}}},
       })
    String(std::string(R"({"format":")") + format + "\"}", kOk, checks);
}

}  // namespace

int main() {
  Classes();
  Fixtures();
  StringProperties();
  IllFormed();
  Rejections();
  Limits();
  Strings();
  Numbers();
  Formats();
  if (failures) {
    std::fprintf(stderr, "json_schema_test: %d failures\n", failures);
    return EXIT_FAILURE;
  }
  std::printf("json_schema_test: expected results match\n");
  return EXIT_SUCCESS;
}

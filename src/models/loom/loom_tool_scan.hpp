// Tool calls in a Loom package's own syntax, read and written by Gufo.
//
// A package whose calls Gufo's host can parse streams them as the model
// writes them: the runner hands the raw call text to the host
// (LoomRunner::RawCallsLocked), and the host reads it with the dialect the
// runner names (ToolDialectId). Qwen XML and Hermes are built into the host;
// the other formats with JSON-shaped arguments (loom_dialect.hpp: a call
// written as open name_prefix NAME name_suffix ARGUMENTS close, ARGUMENTS the
// parameter object in the syntax's ValueSyntax) register a dialect here,
// parsed by ScanCalls. WriteCalls spells the package reader's parsed calls in
// the same syntax, for calls that did not stream raw.
#ifndef GUFO_LOOM_TOOL_SCAN_HPP_
#define GUFO_LOOM_TOOL_SCAN_HPP_

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::loom {

using Syntax = sampling::JsonConstraint::ToolSyntax;

namespace scan {

// Where a value read stopped: complete, at the end of the text (it may still
// be completed), or at text it cannot be (malformed).
enum class Read { kDone, kEnd, kBad };

// The byte count of `delimiter`'s longest prefix that `text` ends with.
inline std::size_t PartialSuffix(std::string_view text,
                                 std::string_view delimiter) {
  for (std::size_t size = std::min(text.size(), delimiter.size() - 1); size > 0;
       --size)
    if (delimiter.starts_with(text.substr(text.size() - size)))
      return size;
  return 0;
}

// Reads one value in `values`' spelling at `text[*at]` into JSON. Strings are
// raw text between the syntax's delimiters (or JSON strings, which a model
// may also write); keys are bare, quoted or delimited. `*at` advances past
// what was read. With kEnd and a string being read, `*open` holds its text so
// far (without a possible partial closing delimiter).
class ValueReader {
public:
  ValueReader(std::string_view text,
              const sampling::JsonConstraint::ValueSyntax& values)
      : text_(text), values_(values) {}

  Read Value(std::size_t* at, json::Value* out, std::string* open = nullptr) {
    Space(at);
    if (*at >= text_.size())
      return Read::kEnd;
    const char c = text_[*at];
    if (c == '{')
      return Object(at, out);
    if (c == '[')
      return Array(at, out);
    if (Delimited() && Starts(*at, values_.string_open)) {
      std::string text;
      const Read read = DelimitedString(at, &text, open);
      if (read == Read::kDone)
        *out = json::Value(std::move(text));
      return read;
    }
    if (c == '"' || (Starts(*at, "'") && values_.keyword_root)) {
      std::string text;
      const Read read = QuotedString(at, &text, open);
      if (read == Read::kDone)
        *out = json::Value(std::move(text));
      return read;
    }
    return Scalar(at, out);
  }

  // Members of an object whose `{` is at `*at`, reporting each one complete
  // to `member(key, value)` as it is read.
  template<class Member>
  Read Members(std::size_t* at, Member&& member, std::string* open_key,
               std::string* open_value) {
    if (*at >= text_.size())
      return Read::kEnd;
    if (text_[*at] != '{')
      return Read::kBad;
    ++*at;
    for (bool first = true;; first = false) {
      Space(at);
      if (*at >= text_.size())
        return Read::kEnd;
      if (text_[*at] == '}') {
        ++*at;
        return Read::kDone;
      }
      if (!first) {
        if (text_[*at] != ',')
          return Read::kBad;
        ++*at;
        Space(at);
      }
      std::string key;
      if (const Read read = Key(at, &key); read != Read::kDone)
        return read;
      Space(at);
      if (*at >= text_.size())
        return Read::kEnd;
      if (text_[*at] != ':')
        return Read::kBad;
      ++*at;
      json::Value value;
      std::string partial;
      const Read read = Value(at, &value, &partial);
      if (read == Read::kEnd && open_key != nullptr && !partial.empty()) {
        *open_key = key;
        *open_value = std::move(partial);
      }
      if (read != Read::kDone)
        return read;
      member(std::move(key), std::move(value));
    }
  }

  void Space(std::size_t* at) const {
    while (*at < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[*at])) != 0)
      ++*at;
  }

private:
  [[nodiscard]] bool Delimited() const {
    return !values_.string_open.empty() && !values_.string_close.empty();
  }
  [[nodiscard]] bool Starts(std::size_t at, std::string_view prefix) const {
    return text_.substr(at).starts_with(prefix);
  }
  Read Object(std::size_t* at, json::Value* out) {
    json::Value object = json::Value::object();
    const Read read = Members(
        at,
        [&](std::string key, json::Value value) {
          object[key] = std::move(value);
        },
        nullptr, nullptr);
    if (read == Read::kDone)
      *out = std::move(object);
    return read;
  }

  Read Array(std::size_t* at, json::Value* out) {
    json::Value array = json::Value::array();
    ++*at;
    for (bool first = true;; first = false) {
      Space(at);
      if (*at >= text_.size())
        return Read::kEnd;
      if (text_[*at] == ']') {
        ++*at;
        *out = std::move(array);
        return Read::kDone;
      }
      if (!first) {
        if (text_[*at] != ',')
          return Read::kBad;
        ++*at;
      }
      json::Value value;
      if (const Read read = Value(at, &value); read != Read::kDone)
        return read;
      array.push_back(std::move(value));
    }
  }

  Read Key(std::size_t* at, std::string* key) {
    if (*at >= text_.size())
      return Read::kEnd;
    if (Delimited() && Starts(*at, values_.string_open))
      return DelimitedString(at, key, nullptr);
    if (text_[*at] == '"')
      return QuotedString(at, key, nullptr);
    if (!values_.bare_keys)
      return Read::kBad;
    // A bare key ends at ':'; it holds none of :{}[], and no space.
    const std::size_t begin = *at;
    while (*at < text_.size() && text_[*at] != ':') {
      const char c = text_[*at];
      if (c == '{' || c == '}' || c == '[' || c == ']' || c == ',' ||
          std::isspace(static_cast<unsigned char>(c)) != 0)
        return *at == begin ? Read::kBad : Read::kDone;
      ++*at;
    }
    if (*at >= text_.size())
      return Read::kEnd;
    if (*at == begin)
      return Read::kBad;
    *key = std::string(text_.substr(begin, *at - begin));
    return Read::kDone;
  }

  Read DelimitedString(std::size_t* at, std::string* out, std::string* open) {
    const std::size_t begin = *at + values_.string_open.size();
    const std::size_t end = text_.find(values_.string_close, begin);
    if (end == std::string_view::npos) {
      if (open != nullptr) {
        auto partial = text_.substr(std::min(begin, text_.size()));
        partial.remove_suffix(PartialSuffix(partial, values_.string_close));
        *open = std::string(partial);
      }
      *at = text_.size();
      return Read::kEnd;
    }
    *out = std::string(text_.substr(begin, end - begin));
    *at = end + values_.string_close.size();
    return Read::kDone;
  }

  // A JSON string (or, in keyword arguments, Python's single-quoted one).
  Read QuotedString(std::size_t* at, std::string* out, std::string* open) {
    const char quote = text_[*at];
    std::size_t i = *at + 1;
    while (i < text_.size() && text_[i] != quote)
      i += text_[i] == '\\' ? 2 : 1;
    if (i >= text_.size()) {
      if (open != nullptr) {
        // Only what decodes on its own: an escape near the end (\uXXXX is
        // the longest) may still be incomplete.
        auto raw = text_.substr(*at + 1);
        if (const auto escape = raw.rfind('\\');
            escape != std::string_view::npos && escape + 6 > raw.size())
          raw = raw.substr(0, escape);
        try {
          *open = json::parse("\"" + std::string(raw) + "\"").str();
        } catch (...) {
          open->clear();
        }
      }
      *at = text_.size();
      return Read::kEnd;
    }
    std::string json(text_.substr(*at, i + 1 - *at));
    if (quote == '\'') {
      json.front() = json.back() = '"';
    }
    try {
      *out = json::parse(json).str();
    } catch (...) {
      return Read::kBad;
    }
    *at = i + 1;
    return Read::kDone;
  }

  // Whether `word` is a JSON number. One json::parse refuses is out of its
  // range (1e400, or an integer of 400 digits): it stays text, so that the
  // call survives with its digits.
  static bool IsNumber(std::string_view word) {
    const auto digits = [&word] {
      const auto count =
          std::min(word.find_first_not_of("0123456789"), word.size());
      word.remove_prefix(count);
      return count;
    };
    if (word.starts_with('-'))
      word.remove_prefix(1);
    const bool zero = word.starts_with('0');
    if (const auto count = digits(); count == 0 || (zero && count > 1))
      return false;
    if (word.starts_with('.')) {
      word.remove_prefix(1);
      if (digits() == 0)
        return false;
    }
    if (word.starts_with('e') || word.starts_with('E')) {
      word.remove_prefix(1);
      if (word.starts_with('+') || word.starts_with('-'))
        word.remove_prefix(1);
      if (digits() == 0)
        return false;
    }
    return word.empty();
  }

  // A number, true, false or null (Python's True, False and None in keyword
  // arguments). It ends where the next value separator starts.
  Read Scalar(std::size_t* at, json::Value* out) {
    const std::size_t begin = *at;
    while (*at < text_.size() && text_[*at] != ',' && text_[*at] != '}' &&
           text_[*at] != ']' && text_[*at] != ')' &&
           std::isspace(static_cast<unsigned char>(text_[*at])) == 0 &&
           !(Delimited() && Starts(*at, values_.string_open)))
      ++*at;
    if (*at >= text_.size())
      return Read::kEnd;
    std::string word(text_.substr(begin, *at - begin));
    if (values_.keyword_root) {
      if (word == "True")
        word = "true";
      else if (word == "False")
        word = "false";
      else if (word == "None")
        word = "null";
    }
    if (word.empty())
      return Read::kBad;
    try {
      *out = json::parse(word);
    } catch (...) {
      if (!IsNumber(word))
        return Read::kBad;
      *out = json::Value(std::move(word));
      return Read::kDone;
    }
    return out->is_object() || out->is_array() || out->is_string()
               ? Read::kBad
               : Read::kDone;
  }

  std::string_view text_;
  const sampling::JsonConstraint::ValueSyntax& values_;
};

// One top-level argument: strings keep their text, other values are JSON with
// each number spelled as the model wrote it.
inline ext::ScannedToolArgument Argument(std::string key, json::Value value) {
  if (value.is_string())
    return {.name = std::move(key), .value = value.str(), .is_string = true};
  return {.name = std::move(key),
          .value = value.dump(json::Value::Numbers::kAsParsed),
          .is_string = false};
}

}  // namespace scan

namespace scan {

// Whether `text`, the start of a tagged value, may still end as a JSON value
// other than a string.
inline bool MayBecomeJson(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front())) != 0)
    text.remove_prefix(1);
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())) != 0)
    text.remove_suffix(1);
  if (text.empty() || text.front() == '{' || text.front() == '[' ||
      text.find_first_not_of("+-.0123456789eE \t\r\n") ==
          std::string_view::npos)
    return true;
  for (const std::string_view literal : {"true", "false", "null"})
    if (literal.starts_with(text))
      return true;
  return false;
}

// A tagged value carries no type: JSON that is not a string counts as JSON,
// all else as text. The host decides by the declared schema where there is one,
// so either way the value keeps the model's own spelling: a JSON file written
// to a string argument keeps its layout, and 1.50 its digits.
inline ext::ScannedToolArgument TaggedArgument(std::string key,
                                               std::string_view text) {
  bool is_json = MayBecomeJson(text);
  if (is_json) {
    try {
      (void)json::parse(text);
    } catch (const std::exception&) {
      is_json = false;  // text that only looked like JSON
    }
  }
  return {.name = std::move(key),
          .value = std::string(text),
          .is_string = !is_json};
}

// Reads tagged arguments (<arg_key>K</arg_key><arg_value>V</arg_value>...)
// at `text[*at]`, with or without white space between tags, up to the call's
// `close`. An open value is reported only once it can no longer be JSON, so a
// streamed string never turns into another type.
inline Read TaggedMembers(std::string_view text,
                          const sampling::JsonConstraint::TaggedArguments& tags,
                          std::string_view close, std::size_t* at,
                          ext::ScannedToolCall* call) {
  const auto space = [&] {
    while (*at < text.size() &&
           std::isspace(static_cast<unsigned char>(text[*at])) != 0)
      ++*at;
  };
  const std::string_view open = tags.raw_value_open;
  const std::size_t split = open.find("><") + 1;  // 0: one tag
  const auto key_close = split == 0 ? open : open.substr(0, split);
  const auto value_open = split == 0 ? std::string_view() : open.substr(split);
  for (;;) {
    space();
    const auto rest = text.substr(*at);
    if (!rest.starts_with(tags.parameter_open)) {
      if (rest.starts_with(close))
        return Read::kDone;
      return std::string_view(tags.parameter_open).starts_with(rest) ||
                     close.starts_with(rest)
                 ? Read::kEnd
                 : Read::kBad;
    }
    *at += tags.parameter_open.size();
    const auto key_end = text.find(key_close, *at);
    if (key_end == std::string_view::npos)
      return Read::kEnd;
    std::string key(text.substr(*at, key_end - *at));
    if (key.empty())
      return Read::kBad;
    *at = key_end + key_close.size();
    if (!value_open.empty()) {
      space();
      const auto tag = text.substr(*at);
      if (!tag.starts_with(value_open))
        return value_open.starts_with(tag) ? Read::kEnd : Read::kBad;
      *at += value_open.size();
    }
    const auto value_end = text.find(tags.value_close, *at);
    if (value_end == std::string_view::npos) {
      auto value = text.substr(*at);
      value.remove_suffix(PartialSuffix(value, tags.value_close));
      if (!MayBecomeJson(value))
        call->unfinished = ext::ScannedToolArgument{
            .name = std::move(key), .value = std::string(value)};
      return Read::kEnd;
    }
    call->arguments.push_back(
        TaggedArgument(std::move(key), text.substr(*at, value_end - *at)));
    *at = value_end + tags.value_close.size();
  }
}

}  // namespace scan

// Mistral calls, [TOOL_CALLS]NAME[ARGS]{...} or, with an id,
// [TOOL_CALLS]NAME[CALL_ID]ID[ARGS]{...}, where each bracketed marker is one
// control token. The host looks for calls only from a '<', so the raw text
// carries a call's header under other names, and without the id.
inline constexpr std::string_view kMistralFormat = "mistral";
inline constexpr std::string_view kMistralCalls = "[TOOL_CALLS]";

inline Syntax MistralStreamSyntax() {
  return {
      .open = "<[TOOL_CALLS]>",
      .name_suffix = "<[ARGS]>",
      .close = "",
      .name_delimiters = "<",
  };
}

// Respells call headers only. The same control tokens in prose, in a header
// that never completes or inside an argument's string (a model that writes
// about its own format) are text, and stay as written.
class MistralRespell {
public:
  // `raw` is the text of whole tokens: a marker that ordinary tokens spell
  // piece by piece is not one of these, and stays as written.
  std::string Feed(std::string_view raw) {
    std::string out;
    while (!raw.empty()) {
      if (raw.starts_with(kMistralCalls) && !in_string_) {
        out += Take();
        in_ = In::kName;
        Hold(&raw, kMistralCalls.size());
        continue;
      }
      if (in_ == In::kName && raw.starts_with(kId)) {
        in_ = In::kId;
        Hold(&raw, kId.size());
        continue;
      }
      if ((in_ == In::kName || in_ == In::kId) && !name_.empty() &&
          raw.starts_with(kArgs)) {
        in_ = In::kOpen;
        Hold(&raw, kArgs.size());
        continue;
      }
      const char c = raw.front();
      const bool space = std::isspace(static_cast<unsigned char>(c)) != 0;
      if (in_ == In::kOpen && c == '{') {
        out += "<[TOOL_CALLS]>" + name_ + "<[ARGS]>";
        held_.clear();
        name_.clear();
        in_ = In::kArguments;
      }
      if (in_ == In::kText || in_ == In::kArguments) {
        if (in_ == In::kArguments)
          Track(c);
        out += c;
        raw.remove_prefix(1);
        continue;
      }
      Hold(&raw, 1);
      if (in_ == In::kName)
        name_ += c;
      // Not a header: a name or an id holds no space and ends soon, and only
      // the arguments' brace follows [ARGS].
      if (in_ == In::kOpen ? !space
                           : space || c == '<' || held_.size() > kMaxHeader)
        out += Take();
    }
    return out;
  }

  // The start of a header, as written, when the text ends inside it.
  std::string Take() {
    in_ = In::kText;
    depth_ = 0;
    name_.clear();
    return std::exchange(held_, {});
  }

private:
  enum class In { kText, kName, kId, kOpen, kArguments };
  static constexpr std::string_view kArgs = "[ARGS]";
  static constexpr std::string_view kId = "[CALL_ID]";
  static constexpr std::size_t kMaxHeader = 512;

  void Hold(std::string_view* raw, std::size_t size) {
    held_ += raw->substr(0, size);
    raw->remove_prefix(size);
  }

  // Follows the arguments' JSON to the brace that closes them.
  void Track(char c) {
    if (in_string_) {
      if (escaped_)
        escaped_ = false;
      else if (c == '\\')
        escaped_ = true;
      else if (c == '"')
        in_string_ = false;
    } else if (c == '"') {
      in_string_ = true;
    } else if (c == '{' || c == '[') {
      ++depth_;
    } else if ((c == '}' || c == ']') && --depth_ == 0) {
      in_ = In::kText;
    }
  }

  In in_{In::kText};
  std::string held_;
  std::string name_;
  std::size_t depth_{0};
  bool in_string_{false};
  bool escaped_{false};
};

// Reads every call of `syntax` (JSON-shaped arguments) in `text`, which starts
// at the first of `markers`: the host's ToolDialect::scan_tool_calls
// contract. Text between calls is content; a call that is not well formed is
// content too, unless it is the last one and `partial` (it may yet complete).
inline void ScanCalls(const Syntax& syntax, std::string_view text,
                      std::span<const std::string_view> markers,
                      std::vector<ext::ScannedToolCall>* calls,
                      std::vector<std::pair<std::size_t, std::size_t>>* spans,
                      bool partial) {
  scan::ValueReader reader(text, syntax.values);
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t begin = std::string_view::npos;
    std::string_view marker;
    for (const auto m : markers) {
      const auto at = text.find(m, cursor);
      if (at < begin) {
        begin = at;
        marker = m;
      }
    }
    if (begin == std::string_view::npos)
      return;
    std::size_t at = begin + marker.size();
    ext::ScannedToolCall call;
    const auto expect = [&](std::string_view part) {
      if (text.substr(at).starts_with(part)) {
        at += part.size();
        return scan::Read::kDone;
      }
      return part.starts_with(text.substr(at)) ? scan::Read::kEnd
                                               : scan::Read::kBad;
    };
    scan::Read read = expect(syntax.name_prefix);
    std::size_t name_end = std::string_view::npos;
    if (read == scan::Read::kDone) {
      name_end =
          text.find_first_of(syntax.name_delimiters.empty()
                                 ? std::string_view("{")
                                 : std::string_view(syntax.name_delimiters),
                             at);
      if (!syntax.name_suffix.empty())
        name_end = std::min(name_end, text.find(syntax.name_suffix, at));
      if (name_end == std::string_view::npos) {
        read = scan::Read::kEnd;
      } else {
        call.name = std::string(text.substr(at, name_end - at));
        if (syntax.tagged) {  // line breaks may surround the name
          call.name.erase(call.name.find_last_not_of(" \t\r\n") + 1);
          call.name.erase(0, call.name.find_first_not_of(" \t\r\n"));
        }
        at = name_end;
        read =
            call.name.empty() ? scan::Read::kBad : expect(syntax.name_suffix);
      }
    }
    if (read == scan::Read::kDone && !syntax.repeat_prefix.empty()) {
      read = expect(syntax.repeat_prefix);
      if (read == scan::Read::kDone)
        read = expect(call.name);
      if (read == scan::Read::kDone)
        read = expect(syntax.repeat_suffix);
    }
    std::string open_key, open_value;
    if (read == scan::Read::kDone && syntax.tagged) {
      read =
          scan::TaggedMembers(text, *syntax.tagged, syntax.close, &at, &call);
    } else if (read == scan::Read::kDone) {
      if (syntax.values.whitespace)
        reader.Space(&at);
      read = reader.Members(
          &at,
          [&](std::string key, json::Value value) {
            call.arguments.push_back(
                scan::Argument(std::move(key), std::move(value)));
          },
          &open_key, &open_value);
    }
    if (read == scan::Read::kDone) {
      std::size_t close = at;
      reader.Space(&close);
      at = close;
      read = expect(syntax.close);
    }
    if (read == scan::Read::kDone) {
      call.complete = true;
      call.valid = true;
      if (spans != nullptr)
        spans->emplace_back(begin, at);
      calls->push_back(std::move(call));
      cursor = at;
      continue;
    }
    if (read == scan::Read::kEnd && partial) {
      // The one unfinished call: its closed arguments and a string still
      // being written.
      if (!call.name.empty() && name_end != std::string_view::npos) {
        if (!open_key.empty())
          call.unfinished = ext::ScannedToolArgument{
              .name = open_key, .value = open_value, .is_string = true};
        calls->push_back(std::move(call));
      }
      return;
    }
    // Not a call: the marker is content.
    cursor = begin + marker.size();
  }
}

namespace scan {

// `value` in `values`' spelling; false when a string cannot be spelled (it
// holds the closing delimiter).
inline bool Write(const json::Value& value,
                  const sampling::JsonConstraint::ValueSyntax& values,
                  std::string* out) {
  const bool delimited =
      !values.string_open.empty() && !values.string_close.empty();
  const auto string = [&](const std::string& text) {
    if (!delimited) {
      *out += json::Value(text).dump();
      return true;
    }
    if (text.find(values.string_close) != std::string::npos)
      return false;
    *out += values.string_open + text + values.string_close;
    return true;
  };
  const char* separator = values.whitespace ? ", " : ",";
  if (value.is_string())
    return string(value.str());
  if (value.is_object()) {
    std::vector<std::pair<std::string, const json::Value*>> members;
    for (const auto& [key, member] : value.members())
      members.emplace_back(key, &member);
    if (values.sorted_keys)
      std::ranges::sort(members, {},
                        &std::pair<std::string, const json::Value*>::first);
    *out += '{';
    bool first = true;
    for (const auto& [key, member] : members) {
      if (!first)
        *out += separator;
      first = false;
      const bool bare =
          values.bare_keys && !key.empty() &&
          key.find_first_of(":{}[], \t\r\n\"") == std::string::npos &&
          !(delimited && key.starts_with(values.string_open));
      if (bare)
        *out += key;
      else
        *out += json::Value(key).dump();
      *out += values.whitespace ? ": " : ":";
      if (!Write(*member, values, out))
        return false;
    }
    *out += '}';
    return true;
  }
  if (value.is_array()) {
    *out += '[';
    bool first = true;
    for (const auto& item : value.items()) {
      if (!first)
        *out += separator;
      first = false;
      if (!Write(item, values, out))
        return false;
    }
    *out += ']';
    return true;
  }
  *out += value.dump(json::Value::Numbers::kAsParsed);
  return true;
}

}  // namespace scan

// `arguments` in `tags`; false when one holds a tag that would end it.
inline bool WriteTagged(const json::Value& arguments,
                        const sampling::JsonConstraint::TaggedArguments& tags,
                        std::string* out) {
  for (const auto& [key, value] : arguments.members()) {
    const auto text = value.is_string()
                          ? value.str()
                          : value.dump(json::Value::Numbers::kAsParsed);
    if (key.empty() || key.find('<') != std::string::npos ||
        text.find(tags.value_close) != std::string::npos)
      return false;
    *out += tags.parameter_open + key +
            (value.is_string() ? tags.raw_value_open : tags.typed_value_open) +
            text + tags.value_close;
  }
  return true;
}

// The package reader's calls (a JSON array of {"function":{"name",
// "arguments"}}) spelled in `syntax`, as the model would have written them.
// A call whose arguments it cannot spell is dropped with a log line, as
// unreadable ones are.
inline std::string WriteCalls(const Syntax& syntax,
                              std::string_view calls_json) {
  if (calls_json.empty())
    return {};
  std::string markup;
  try {
    const auto calls = json::parse(calls_json);
    bool first = true;
    for (const auto& call : calls.items()) {
      const auto* function = call.find("function");
      if (function == nullptr)
        continue;
      const auto name = function->member_str("name");
      const auto text = function->member_str("arguments");
      json::Value arguments;
      try {
        arguments = json::parse(text);
      } catch (...) {
        arguments = json::Value();
      }
      std::string spelled;
      if (!arguments.is_object() || name.empty() ||
          name.find_first_of(syntax.name_delimiters) != std::string::npos ||
          !(syntax.tagged ? WriteTagged(arguments, *syntax.tagged, &spelled)
                          : scan::Write(arguments, syntax.values, &spelled))) {
        std::fprintf(stderr,
                     "loom: dropped a tool call the package's syntax cannot "
                     "spell (%s)\n",
                     name.c_str());
        continue;
      }
      if (!first)
        markup += syntax.call_separator;
      first = false;
      markup += syntax.open + syntax.name_prefix + name + syntax.name_suffix;
      if (!syntax.repeat_prefix.empty())
        markup += syntax.repeat_prefix + name + syntax.repeat_suffix;
      markup += spelled + syntax.close;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "loom: dropped unreadable tool calls: %s\n",
                 error.what());
  }
  return markup;
}

}  // namespace gufo::loom

#endif  // GUFO_LOOM_TOOL_SCAN_HPP_

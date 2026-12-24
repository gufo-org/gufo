#pragma once

// The "ledger" tool dialect: an invented provider dialect the host does not
// build in, which tests register to cover registered (extension) dialects
// without a real model. Shared by the constraint, generation-parse and chat
// API suites.

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/text.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::test {

inline void LedgerExpect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

// An invented provider dialect, absent from ToolFormat and distinct from the
// Qwen, DeepSeek and Gemma framings, with non-JSON value framing:
// `<<invoke:NAME>>{key:«text»,n:1,o:{k:true},a:[1]}<</invoke>>`.
constexpr std::string_view kLedgerOpen = "<<invoke:";
constexpr std::string_view kLedgerClose = "<</invoke>>";

// Reads ledger values into JSON. kShort: the text ends inside the value.
class LedgerReader {
public:
  enum class Read { kOk, kBad, kShort };
  explicit LedgerReader(std::string_view text, std::size_t pos)
      : text_(text), pos_(pos) {}
  [[nodiscard]] std::size_t pos() const { return pos_; }
  [[nodiscard]] bool AtEnd() const { return pos_ >= text_.size(); }
  [[nodiscard]] char Peek() const { return text_[pos_]; }
  void Skip() { ++pos_; }
  [[nodiscard]] std::string_view Rest() const { return text_.substr(pos_); }

  // A string's text, or its prefix so far when it is still open.
  Read String(std::string* out) {
    constexpr std::string_view open = "«", close = "»";
    if (!Rest().starts_with(open))
      return Read::kBad;
    const auto end = text_.find(close, pos_ + open.size());
    *out = std::string(
        text_.substr(pos_ + open.size(), end == std::string_view::npos
                                             ? std::string_view::npos
                                             : end - pos_ - open.size()));
    if (end == std::string_view::npos)
      return Read::kShort;
    pos_ = end + close.size();
    return Read::kOk;
  }
  Read Key(std::string* out) {
    if (AtEnd())
      return Read::kShort;
    if (Rest().starts_with("«"))
      return String(out);
    const auto end = text_.find(':', pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    *out = std::string(text_.substr(pos_, end - pos_));
    if (out->empty() || out->find_first_of("{}[],") != std::string::npos)
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }
  Read Value(gufo::json::Value* out, int depth = 0) {
    if (AtEnd())
      return Read::kShort;
    if (depth > 16)
      return Read::kBad;
    if (Rest().starts_with("«")) {
      std::string text;
      const auto read = String(&text);
      *out = gufo::json::Value(std::move(text));
      return read;
    }
    if (Peek() == '{' || Peek() == '[') {
      const bool object = Peek() == '{';
      const char end = object ? '}' : ']';
      *out = object ? gufo::json::Value::object() : gufo::json::Value::array();
      Skip();
      if (AtEnd())
        return Read::kShort;
      if (Peek() == end) {
        Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (object) {
          if (const auto read = Key(&key); read != Read::kOk)
            return read;
          if (AtEnd())
            return Read::kShort;
          if (Peek() != ':')
            return Read::kBad;
          Skip();
        }
        gufo::json::Value item;
        if (const auto read = Value(&item, depth + 1); read != Read::kOk)
          return read;
        if (object)
          (*out)[key] = std::move(item);
        else
          out->push_back(std::move(item));
        if (AtEnd())
          return Read::kShort;
        if (Peek() == end) {
          Skip();
          return Read::kOk;
        }
        if (Peek() != ',')
          return Read::kBad;
        Skip();
      }
    }
    // A scalar ends at the next structural byte.
    const auto end = text_.find_first_of(",}]", pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    try {
      *out = gufo::json::parse(text_.substr(pos_, end - pos_));
    } catch (...) {
      return Read::kBad;
    }
    if (out->is_string() || out->is_object() || out->is_array())
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }

private:
  std::string_view text_;
  std::size_t pos_;
};

inline void ScanLedgerToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  LedgerExpect(markers.size() == 1 && markers.front() == kLedgerOpen,
               "the scanner receives its own markers");
  using Read = LedgerReader::Read;
  std::size_t cursor = 0;
  while ((cursor = text.find(kLedgerOpen, cursor)) != std::string_view::npos) {
    const auto begin = cursor;
    gufo::ext::ScannedToolCall call;
    const auto name_end = text.find(">>", begin + kLedgerOpen.size());
    if (name_end == std::string_view::npos)
      return;  // Nothing is known until the name ends.
    call.name = std::string(text.substr(begin + kLedgerOpen.size(),
                                        name_end - begin - kLedgerOpen.size()));
    LedgerReader reader(text, name_end + 2);
    // Top-level members are read one at a time so a partial call reports the
    // members already closed and a string still open.
    const auto members = [&]() -> Read {
      if (reader.AtEnd())
        return Read::kShort;
      if (reader.Peek() != '{')
        return Read::kBad;
      reader.Skip();
      if (!reader.AtEnd() && reader.Peek() == '}') {
        reader.Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (const auto read = reader.Key(&key); read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ':')
          return Read::kBad;
        reader.Skip();
        gufo::json::Value value;
        const auto read = reader.Value(&value);
        if (read == Read::kShort && value.is_string() && partial)
          call.unfinished = gufo::ext::ScannedToolArgument{
              .name = key, .value = value.get_str(), .is_string = true};
        if (read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ',' && reader.Peek() != '}')
          return Read::kBad;
        call.arguments.push_back(
            {.name = key,
             .value = value.is_string()
                          ? value.get_str()
                          : value.dump(gufo::json::Value::Numbers::kAsParsed),
             .is_string = value.is_string()});
        reader.Skip();
        if (text[reader.pos() - 1] == '}')
          return Read::kOk;
      }
    };
    auto read = members();
    if (read == Read::kOk) {
      const auto rest = reader.Rest();
      if (rest.starts_with(kLedgerClose)) {
        call.valid = call.complete = true;
        cursor = reader.pos() + kLedgerClose.size();
        if (spans)
          spans->emplace_back(begin, cursor);
        calls->push_back(std::move(call));
        continue;
      }
      read = kLedgerClose.starts_with(rest) ? Read::kShort : Read::kBad;
    }
    // Only a call later text could still complete is reported unfinished; a
    // malformed one is rejected outright.
    if (read == Read::kShort && partial)
      calls->push_back(std::move(call));
    return;
  }
}

inline gufo::sampling::JsonConstraint::ToolSyntax LedgerSyntax() {
  return {
      .open = std::string(kLedgerOpen),
      .name_suffix = ">>",
      .close = std::string(kLedgerClose),
      .name_delimiters = ">",
      .values = {.string_open = "«",
                 .string_close = "»",
                 .bare_keys = true,
                 .whitespace = false,
                 .sorted_keys = true},
      .reasoning_header = true,
  };
}

inline void RegisterLedgerToolDialect() {
  gufo::ext::RegisterToolDialect({
      .markers = {kLedgerOpen},
      .reasoning_markers = {kLedgerOpen},
      .closers = {kLedgerClose},
      .scan_tool_calls = &ScanLedgerToolCalls,
      .id = "ledger",
      .syntax = LedgerSyntax(),
  });
}

}  // namespace gufo::test

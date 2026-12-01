// Minimal JSON reader for config.json and safetensors headers. Objects keep
// insertion order. Numbers are kept as double plus the integer value when
// exact.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::qwen3_reranker::json {

struct Member;

struct Value {
  enum class Kind {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject
  } kind{Kind::kNull};
  bool b{false};
  double num{0};
  std::string str;
  std::vector<Value> arr;
  std::vector<Member> obj;

  [[nodiscard]] const Value* Find(std::string_view key) const;
  [[nodiscard]] bool IsString() const { return kind == Kind::kString; }
  [[nodiscard]] bool IsNumber() const { return kind == Kind::kNumber; }
  [[nodiscard]] bool IsObject() const { return kind == Kind::kObject; }
  [[nodiscard]] bool IsArray() const { return kind == Kind::kArray; }
};

struct Member {
  std::string first;
  Value second;
};

inline const Value* Value::Find(std::string_view key) const {
  for (const auto& kv : obj) {
    if (kv.first == key)
      return &kv.second;
  }
  return nullptr;
}

class Parser {
public:
  explicit Parser(std::string_view text) : s_(text) {}
  Value Parse() {
    Value v = ParseValue();
    SkipWs();
    if (pos_ != s_.size())
      Fail("trailing characters");
    return v;
  }

private:
  [[noreturn]] void Fail(const char* what) const {
    throw std::runtime_error(std::string("json: ") + what + " at offset " +
                             std::to_string(pos_));
  }
  void SkipWs() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\n' ||
                                s_[pos_] == '\t' || s_[pos_] == '\r'))
      ++pos_;
  }
  Value ParseValue() {
    SkipWs();
    if (pos_ >= s_.size())
      Fail("unexpected end");
    const char c = s_[pos_];
    Value v;
    if (c == '{') {
      v.kind = Value::Kind::kObject;
      ++pos_;
      SkipWs();
      if (Peek() == '}') {
        ++pos_;
        return v;
      }
      for (;;) {
        SkipWs();
        std::string key = ParseString();
        SkipWs();
        Expect(':');
        Value child = ParseValue();
        v.obj.push_back(Member{std::move(key), std::move(child)});
        SkipWs();
        if (Peek() == ',') {
          ++pos_;
          continue;
        }
        Expect('}');
        return v;
      }
    }
    if (c == '[') {
      v.kind = Value::Kind::kArray;
      ++pos_;
      SkipWs();
      if (Peek() == ']') {
        ++pos_;
        return v;
      }
      for (;;) {
        v.arr.push_back(ParseValue());
        SkipWs();
        if (Peek() == ',') {
          ++pos_;
          continue;
        }
        Expect(']');
        return v;
      }
    }
    if (c == '"') {
      v.kind = Value::Kind::kString;
      v.str = ParseString();
      return v;
    }
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      v.kind = Value::Kind::kBool;
      v.b = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      v.kind = Value::Kind::kBool;
      return v;
    }
    if (s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return v;
    }
    const std::size_t start = pos_;
    while (pos_ < s_.size() &&
           (std::string_view("+-0123456789.eE").find(s_[pos_]) !=
            std::string_view::npos))
      ++pos_;
    if (start == pos_)
      Fail("unexpected character");
    v.kind = Value::Kind::kNumber;
    v.num = std::strtod(std::string(s_.substr(start, pos_ - start)).c_str(),
                        nullptr);
    return v;
  }
  char Peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  void Expect(char c) {
    if (Peek() != c)
      Fail("unexpected token");
    ++pos_;
  }
  std::string ParseString() {
    Expect('"');
    std::string out;
    while (pos_ < s_.size() && s_[pos_] != '"') {
      char c = s_[pos_++];
      if (c == '\\') {
        if (pos_ >= s_.size())
          Fail("bad escape");
        const char e = s_[pos_++];
        switch (e) {
          case 'n':
            out += '\n';
            break;
          case 't':
            out += '\t';
            break;
          case 'r':
            out += '\r';
            break;
          case 'b':
            out += '\b';
            break;
          case 'f':
            out += '\f';
            break;
          case 'u': {
            if (pos_ + 4 > s_.size())
              Fail("bad \\u");
            unsigned cp = static_cast<unsigned>(std::strtoul(
                std::string(s_.substr(pos_, 4)).c_str(), nullptr, 16));
            pos_ += 4;
            if (cp < 0x80)
              out += static_cast<char>(cp);
            else if (cp < 0x800) {
              out += static_cast<char>(0xC0 | (cp >> 6));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              out += static_cast<char>(0xE0 | (cp >> 12));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            break;
          }
          default:
            out += e;
            break;
        }
      } else {
        out += c;
      }
    }
    Expect('"');
    return out;
  }

  std::string_view s_;
  std::size_t pos_{0};
};

inline Value Parse(std::string_view text) {
  return Parser(text).Parse();
}

}  // namespace gufo::models::qwen3_reranker::json

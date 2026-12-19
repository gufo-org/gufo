#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

#include <string>

#include "src/models/nemochonk_nano/text/nemochonk_json.hpp"

namespace nemochonk::text::dialect {

namespace {

namespace g = ::gufo::ext;

enum class R { kOk, kIncomplete, kBad };

// Matches `lit` at *p. kIncomplete when the text ends while still a prefix of
// it.
R Expect(std::string_view t, std::size_t* p, std::string_view lit) {
  const std::size_t avail = t.size() - *p;
  if (avail >= lit.size()) {
    if (t.compare(*p, lit.size(), lit) != 0)
      return R::kBad;
    *p += lit.size();
    return R::kOk;
  }
  return t.compare(*p, avail, lit.substr(0, avail)) == 0 ? R::kIncomplete
                                                         : R::kBad;
}

bool IsSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}
void SkipSpace(std::string_view t, std::size_t* p) {
  while (*p < t.size() && IsSpace(t[*p]))
    ++*p;
}

// Skips one JSON string starting at its opening quote.
R SkipString(std::string_view t, std::size_t* p) {
  std::size_t i = *p + 1;
  while (i < t.size()) {
    const char c = t[i];
    if (c == '"') {
      *p = i + 1;
      return R::kOk;
    }
    if (static_cast<unsigned char>(c) < 0x20)
      return R::kBad;
    if (c == '\\') {
      if (i + 1 >= t.size())
        return R::kIncomplete;
      if (t[i + 1] == 'u') {
        if (i + 6 > t.size())
          return R::kIncomplete;
        i += 6;
      } else {
        i += 2;
      }
    } else {
      ++i;
    }
  }
  return R::kIncomplete;
}

R SkipValue(std::string_view t, std::size_t* p, int depth);

// Skips an object or array starting at its bracket, with JSON whitespace
// between tokens.
R SkipContainer(std::string_view t, std::size_t* p, char close, int depth) {
  if (depth > 128)
    return R::kBad;
  std::size_t i = *p + 1;
  bool first = true;
  for (;;) {
    SkipSpace(t, &i);
    if (i >= t.size())
      return R::kIncomplete;
    if (t[i] == close && first) {
      *p = i + 1;
      return R::kOk;
    }
    if (!first) {
      if (t[i] == close) {
        *p = i + 1;
        return R::kOk;
      }
      if (t[i] != ',')
        return R::kBad;
      ++i;
      SkipSpace(t, &i);
      if (i >= t.size())
        return R::kIncomplete;
    }
    first = false;
    if (close == '}') {
      if (t[i] != '"')
        return R::kBad;
      if (const auto r = SkipString(t, &i); r != R::kOk)
        return r;
      SkipSpace(t, &i);
      if (i >= t.size())
        return R::kIncomplete;
      if (t[i] != ':')
        return R::kBad;
      ++i;
      SkipSpace(t, &i);
    }
    if (const auto r = SkipValue(t, &i, depth + 1); r != R::kOk)
      return r;
  }
}

R SkipValue(std::string_view t, std::size_t* p, int depth) {
  if (*p >= t.size())
    return R::kIncomplete;
  const char c = t[*p];
  if (c == '"')
    return SkipString(t, p);
  if (c == '{')
    return SkipContainer(t, p, '}', depth);
  if (c == '[')
    return SkipContainer(t, p, ']', depth);
  for (const std::string_view lit :
       {std::string_view("true"), std::string_view("false"),
        std::string_view("null")})
    if (c == lit[0])
      return Expect(t, p, lit);
  if (c != '-' && (c < '0' || c > '9'))
    return R::kBad;
  std::size_t i = *p;
  while (i < t.size() &&
         (t[i] == '-' || t[i] == '+' || t[i] == '.' || t[i] == 'e' ||
          t[i] == 'E' || (t[i] >= '0' && t[i] <= '9')))
    ++i;
  if (i >= t.size())
    return R::kIncomplete;  // the number may continue
  *p = i;
  return R::kOk;
}

// Decodes a (possibly truncated) JSON string body, holding back an incomplete
// trailing escape.
std::string DecodePartialString(std::string_view body) {
  std::string out;
  for (std::size_t i = 0; i < body.size();) {
    const char c = body[i];
    if (c != '\\') {
      out.push_back(c);
      ++i;
      continue;
    }
    if (i + 1 >= body.size())
      break;
    const char e = body[i + 1];
    if (e == 'u') {
      if (i + 6 > body.size())
        break;
      // A high surrogate waits for its pair.
      json::Value v;
      if (json::Parse("\"" + std::string(body.substr(i, 6)) + "\"", &v)) {
        out += v.str();
      } else if (i + 12 <= body.size()) {
        if (json::Parse("\"" + std::string(body.substr(i, 12)) + "\"", &v)) {
          out += v.str();
          i += 12;
          continue;
        }
      } else {
        break;
      }
      i += 6;
      continue;
    }
    switch (e) {
      case 'n':
        out.push_back('\n');
        break;
      case 't':
        out.push_back('\t');
        break;
      case 'r':
        out.push_back('\r');
        break;
      case 'b':
        out.push_back('\b');
        break;
      case 'f':
        out.push_back('\f');
        break;
      default:
        out.push_back(e);
        break;
    }
    i += 2;
  }
  return out;
}

enum class CallResult { kComplete, kIncomplete, kMalformed };

// One call starting at the marker at p.
CallResult ParseCall(std::string_view t, std::size_t p, bool partial,
                     g::ScannedToolCall* call, std::size_t* end) {
  const auto fail = [](R r) {
    return r == R::kIncomplete ? CallResult::kIncomplete
                               : CallResult::kMalformed;
  };
  std::size_t i = p + kCalls.size();
  const std::size_t name_begin = i;
  while (i < t.size() && t[i] != '<')
    ++i;
  if (i >= t.size())
    return CallResult::kIncomplete;  // still in the name
  const std::string_view name = t.substr(name_begin, i - name_begin);
  if (const auto r = Expect(t, &i, kCallId); r == R::kOk) {
    while (i < t.size() && t[i] != '<')
      ++i;
    if (i >= t.size())
      return CallResult::kIncomplete;
  } else if (r == R::kIncomplete) {
    return CallResult::kIncomplete;
  }
  if (const auto r = Expect(t, &i, kArgs); r != R::kOk)
    return fail(r);
  if (name.empty())
    return CallResult::kMalformed;
  call->name = std::string(name);
  SkipSpace(t, &i);
  if (i >= t.size())
    return CallResult::kIncomplete;
  if (t[i] != '{')
    return CallResult::kMalformed;
  ++i;
  bool first = true;
  for (;;) {
    SkipSpace(t, &i);
    if (i >= t.size())
      return CallResult::kIncomplete;
    if (t[i] == '}') {
      ++i;
      break;
    }
    if (!first) {
      if (t[i] != ',')
        return CallResult::kMalformed;
      ++i;
      SkipSpace(t, &i);
      if (i >= t.size())
        return CallResult::kIncomplete;
    }
    first = false;
    if (t[i] != '"')
      return CallResult::kMalformed;
    const std::size_t key_begin = i;
    if (const auto r = SkipString(t, &i); r != R::kOk)
      return fail(r);
    json::Value key;
    if (!json::Parse(t.substr(key_begin, i - key_begin), &key))
      return CallResult::kMalformed;
    SkipSpace(t, &i);
    if (i >= t.size())
      return CallResult::kIncomplete;
    if (t[i] != ':')
      return CallResult::kMalformed;
    ++i;
    SkipSpace(t, &i);
    if (i >= t.size())
      return CallResult::kIncomplete;
    const std::size_t v_begin = i;
    const auto r = SkipValue(t, &i, 0);
    if (r == R::kBad)
      return CallResult::kMalformed;
    if (r == R::kIncomplete) {
      if (partial && t[v_begin] == '"')
        call->unfinished = g::ScannedToolArgument{
            key.str(), DecodePartialString(t.substr(v_begin + 1)), true};
      return CallResult::kIncomplete;
    }
    g::ScannedToolArgument a;
    a.name = key.str();
    if (t[v_begin] == '"') {
      json::Value s;
      if (!json::Parse(t.substr(v_begin, i - v_begin), &s))
        return CallResult::kMalformed;
      a.value = s.str();
      a.is_string = true;
    } else {
      json::Value v;
      if (!json::Parse(t.substr(v_begin, i - v_begin), &v))
        return CallResult::kMalformed;
      a.value = std::string(t.substr(v_begin, i - v_begin));
      a.is_string = false;
    }
    call->arguments.push_back(std::move(a));
  }
  *end = i;
  call->complete = true;
  call->valid = true;
  return CallResult::kComplete;
}

}  // namespace

std::string_view StreamSpelling(std::string_view spelling) {
  if (spelling == "[TOOL_CALLS]")
    return kCalls;
  if (spelling == "[ARGS]")
    return kArgs;
  if (spelling == "[CALL_ID]")
    return kCallId;
  return spelling;
}

void ScanToolCalls(std::string_view text, std::span<const std::string_view>,
                   std::vector<g::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial) {
  std::size_t p = text.find(kCalls);
  while (p != std::string_view::npos) {
    g::ScannedToolCall call;
    std::size_t end = 0;
    const auto r = ParseCall(text, p, partial, &call, &end);
    if (r == CallResult::kComplete) {
      calls->push_back(std::move(call));
      spans->emplace_back(p, end);
      p = text.find(kCalls, end);
    } else if (r == CallResult::kIncomplete) {
      if (partial && !call.name.empty()) {
        call.complete = false;
        call.valid = true;
        calls->push_back(std::move(call));
      }
      return;
    } else {  // malformed: the marker is text
      p = text.find(kCalls, p + kCalls.size());
    }
  }
}

g::ToolDialect MakeToolDialect() {
  g::ToolDialect t;
  t.id = std::string(kId);
  t.markers = {kCalls};
  // A call written inside a constrained reasoning phase ends it.
  t.reasoning_markers = {kCalls};
  t.scan_tool_calls = &ScanToolCalls;
  auto& s = t.syntax.emplace();
  s.open = std::string(kCalls);
  s.name_suffix = std::string(kArgs);
  // No close: the call ends with its JSON object ([TOOL_CALLS]NAME[ARGS]{...}).
  s.name_delimiters = "<";
  // json.dumps spelling: the template renders call arguments with ", " and
  // ": " in schema order, so whitespace stays allowed and keys unsorted.
  s.values.whitespace = true;
  s.values.sorted_keys = false;
  // The model writes arguments in its own order (official serving constrains
  // non-strict arguments to any object): schema order would trap it in wide
  // schemas, e.g. action, id after a status declared before id.
  s.values.any_order_root = true;
  s.reasoning_header = true;
  return t;
}

}  // namespace nemochonk::text::dialect

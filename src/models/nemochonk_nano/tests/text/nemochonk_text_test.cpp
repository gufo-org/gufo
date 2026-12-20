// Chat template, Gufo request mapping and tool-call dialect of NemoChonk Nano.
// CPU only. The template goldens (goldens/nemochonk_render_cases.json) come
// from tools/nemochonk_gen_goldens.py (jinja2 with transformers' semantics).
//
//   nemochonk_nano_text_test [--model MODEL.gguf]
//
// With --model, the rendered prompt's tokens must also equal the tokenizer's
// encoding of the jinja2 output with special-token parsing.
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_json.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

namespace {

namespace nt = ::nemochonk::text;
namespace json = ::nemochonk::text::json;
namespace dialect = ::nemochonk::text::dialect;
namespace g = ::gufo::ext;

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    ++g_checks;                                                             \
    if (!(cond)) {                                                          \
      ++g_failed;                                                           \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
    }                                                                       \
  } while (false)

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string Str(const json::Value* v) {
  return v != nullptr && v->IsString() ? v->str() : std::string{};
}

/// A golden's message dictionary as the renderer's input.
nt::Message ToMessage(const json::Value& m) {
  nt::Message r;
  r.role = Str(m.Find("role"));
  const json::Value* content = m.Find("content");
  if (content == nullptr || content->IsNull()) {
    r.content_kind = nt::Message::Content::kNone;
  } else if (content->IsString()) {
    r.content = content->str();
  } else if (content->IsArray()) {
    r.content_kind = nt::Message::Content::kParts;
    for (const auto& p : content->items()) {
      const std::string type = Str(p.Find("type"));
      nt::ContentPart part;
      if (type == "text") {
        part.text = Str(p.Find("text"));
      } else if (type == "thinking") {
        part.kind = nt::ContentPart::Kind::kThinking;
        part.text = Str(p.Find("thinking"));
        const json::Value* closed = p.Find("closed");
        part.closed = closed == nullptr || closed->Truthy();
      } else if (type == "image" || type == "image_url" ||
                 type == "media_marker") {
        part.kind = nt::ContentPart::Kind::kImage;
      } else {
        part.kind = nt::ContentPart::Kind::kOther;
        part.text = type;
      }
      r.parts.push_back(std::move(part));
    }
  }
  r.reasoning = Str(m.Find("reasoning_content"));
  if (r.reasoning.empty())
    r.reasoning = Str(m.Find("reasoning"));
  r.tool_call_id = Str(m.Find("tool_call_id"));
  if (const json::Value* p = m.Find("prefix"))
    r.prefix = p->Truthy();
  if (const json::Value* calls = m.Find("tool_calls");
      calls != nullptr && calls->IsArray()) {
    for (const auto& c : calls->items()) {
      nt::ToolCall call;
      call.id = Str(c.Find("id"));
      if (const json::Value* fn = c.Find("function")) {
        call.name = Str(fn->Find("name"));
        if (const json::Value* a = fn->Find("arguments"))
          call.arguments = *a;
      }
      r.tool_calls.push_back(std::move(call));
    }
  }
  return r;
}

void TestRender(const nt::Tokenizer* tok, const std::string& goldens) {
  json::Value root;
  std::string err;
  if (!json::Parse(ReadFile(goldens), &root, &err))
    throw std::runtime_error("goldens: " + err);
  int cases = 0, tokenized = 0;
  for (const auto& c : root.Find("cases")->items()) {
    ++cases;
    const std::string name = Str(c.Find("name"));
    std::vector<nt::Message> messages;
    for (const auto& m : c.Find("messages")->items())
      messages.push_back(ToMessage(m));
    std::vector<json::Value> tools;
    if (const json::Value* t = c.Find("tools"); t != nullptr && t->IsArray())
      tools = t->items();
    nt::RenderOptions options;
    if (const json::Value* e = c.Find("reasoning_effort");
        e != nullptr && e->IsString())
      options.reasoning_effort = e->str();
    if (const json::Value* rf = c.Find("response_format");
        rf != nullptr && !rf->IsNull())
      options.response_format = *rf;
    nt::Rendered rendered;
    std::string error;
    const bool ok = nt::RenderChat(messages, tools, options, &rendered, &error);
    if (const json::Value* expected_error = c.Find("error")) {
      // Template raises keep their message; Jinja's own failures (an
      // undefined value) only need to fail.
      const std::string want = expected_error->str();
      const bool match =
          !ok && (want.starts_with("undefined: ") || error == want);
      CHECK(match);
      if (!match)
        std::fprintf(stderr, "  case %s: want error '%s', got %s '%s'\n",
                     name.c_str(), want.c_str(), ok ? "text" : "error",
                     ok ? rendered.Text().c_str() : error.c_str());
      continue;
    }
    const std::string expected = Str(c.Find("expected"));
    const bool same = ok && rendered.Text() == expected;
    CHECK(same);
    if (!same) {
      std::fprintf(stderr, "  case %s:\n  want: %s\n  got:  %s\n", name.c_str(),
                   expected.c_str(),
                   ok ? rendered.Text().c_str() : ("error " + error).c_str());
      continue;
    }
    if (tok == nullptr || !c.Find("tokenize")->Truthy())
      continue;
    nt::PromptTokens pt;
    CHECK(nt::Tokenize(*tok, rendered, {}, &pt, &error));
    const auto want = tok->Encode(expected, true);
    const bool ids = pt.ids == want;
    CHECK(ids);
    if (!ids)
      std::fprintf(stderr, "  case %s: token ids differ (%zu vs %zu)\n",
                   name.c_str(), pt.ids.size(), want.size());
    ++tokenized;
  }
  std::printf("render: %d golden cases (%d tokenized)\n", cases, tokenized);
}

nt::Rendered RenderRequest(const g::ChatRequest& r) {
  return nt::gufo_adapter::Render(r);
}

/// Image items expand as mistral-common's ImageEncoder writes them.
void TestImageTokens(const nt::Tokenizer& tok) {
  g::ChatRequest r;
  g::ChatMessage m(g::ChatRole::kUser, "ab");
  m.images.push_back({1, nullptr, {}});
  m.images.push_back({2, nullptr, {}});
  r.messages.push_back(m);
  const nt::Rendered rendered = RenderRequest(r);
  const std::vector<nt::ImageTokens> grids{{3, 2}, {1, 1}};
  nt::PromptTokens pt;
  std::string error;
  CHECK(nt::Tokenize(tok, rendered, grids, &pt, &error));
  const auto id = [&](std::string_view s) { return *tok.FindSpecial(s); };
  const nt::TokenId img = id("[IMG]"), brk = id("[IMG_BREAK]"),
                    end = id("[IMG_END]");
  CHECK(img == 10 && brk == 12 && end == 13);
  CHECK(pt.images.size() == 2);
  if (pt.images.size() != 2)
    return;
  const auto at = [&](std::size_t i) {
    return std::vector<nt::TokenId>(pt.ids.begin() + i, pt.ids.begin() + i + 8);
  };
  CHECK(pt.images[0].image == 0 && pt.images[1].image == 1);
  CHECK((at(pt.images[0].first) ==
         std::vector<nt::TokenId>{img, img, img, brk, img, img, img, end}));
  CHECK(pt.images[1].first == pt.images[0].first + 8 + 1);  // "b" between
  CHECK(pt.ids[pt.images[1].first] == img &&
        pt.ids[pt.images[1].first + 1] == end);
  // The same prompt as text with each grid spelled out.
  std::string text = rendered.Text();
  const std::string one = "[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]";
  text.replace(text.find("[IMG]"), 5, one);
  text.replace(text.find("[IMG]", text.find(one) + one.size()), 5,
               "[IMG][IMG_END]");
  CHECK(pt.ids == tok.Encode(text, true));
  // The snapshot before a following user message: through the turn's last
  // image when the template left it in place (a merged message keeps it
  // there), before the turn's [INST] when it moved it first (the merge moves
  // it back), and the whole prompt when more than 64 tokens follow.
  const auto stable = [&](std::string text, std::size_t offset,
                          nt::ImageTokens grid) {
    g::ChatRequest q;
    g::ChatMessage u(g::ChatRole::kUser, std::move(text));
    u.images.push_back({offset, nullptr, {}});
    q.messages.push_back(u);
    nt::PromptTokens out;
    std::string why;
    const std::vector<nt::ImageTokens> one{grid};
    CHECK(nt::Tokenize(tok, RenderRequest(q), one, &out, &why));
    return std::pair{out, out.images.empty() ? 0 : out.images[0].first};
  };
  {
    const auto [kept, first] = stable("look", 0, {2, 2});
    CHECK(kept.stable_prefix_tokens == first + 6);
    const auto [moved, at] = stable("look", 4, {2, 2});
    CHECK(moved.stable_prefix_tokens == at - 1 &&
          moved.ids[at - 1] == id("[INST]"));
    std::string words;
    for (int w = 0; w < 100; ++w)
      words += " word" + std::to_string(w);
    const auto [long_tail, f2] = stable(words, 0, {2, 2});
    CHECK(long_tail.stable_prefix_tokens == 0 && f2 > 0);
  }
  // Every image needs its grid, once.
  CHECK(!nt::Tokenize(tok, rendered, std::vector<nt::ImageTokens>{{1, 1}}, &pt,
                      &error));
}

void TestAdapter() {
  using gufo::ReasoningEffort;
  gufo::ReasoningOptions o;
  CHECK(nt::gufo_adapter::EffortName(o) == "high");
  const std::pair<ReasoningEffort, const char*> map[] = {
      {ReasoningEffort::kMinimal, "low"}, {ReasoningEffort::kLow, "low"},
      {ReasoningEffort::kMedium, "high"}, {ReasoningEffort::kHigh, "high"},
      {ReasoningEffort::kXHigh, "max"},   {ReasoningEffort::kMax, "max"}};
  for (const auto& [effort, name] : map) {
    o.effort = effort;
    CHECK(nt::gufo_adapter::EffortName(o) == name);
  }
  o.enabled = false;
  CHECK(nt::gufo_adapter::EffortName(o) == "low");
  o = {};
  o.enabled = true;
  CHECK(nt::gufo_adapter::EffortName(o) == "high");

  // System and developer messages, a thought, a call and its result.
  g::ChatRequest r;
  r.messages.emplace_back(g::ChatRole::kDeveloper, "Be brief.");
  r.messages.emplace_back(g::ChatRole::kUser, "Weather?");
  g::ChatMessage a(g::ChatRole::kAssistant, "", {}, "Need the tool.");
  a.tool_calls.push_back({"c1",
                          "get_weather",
                          {{"city", "Paris", true}, {"days", "3", false}},
                          std::nullopt});
  r.messages.push_back(a);
  g::ChatMessage t(g::ChatRole::kTool, "{\"t\": 20}");
  t.tool_call_id = "c1";
  r.messages.push_back(t);
  r.tools.push_back(
      {"get_weather", "Weather.",
       R"({"type":"object","properties":{"city":{"type":"string"}}})", ""});
  r.reasoning.effort = gufo::ReasoningEffort::kXHigh;
  const auto text = RenderRequest(r).Text();
  CHECK(
      text ==
      "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": "
      "\"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Weather.\", \"parameters\": {\"type\": \"object\", "
      "\"properties\": {\"city\": {\"type\": \"string\"}}}}}][/"
      "AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": "
      "\"max\"}[/MODEL_SETTINGS][INST]Weather?[/INST][THINK]Need the "
      "tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", "
      "\"days\": 3}</s>[TOOL_RESULTS]{\"t\": 20}[/TOOL_RESULTS]");
  const auto rendered = RenderRequest(r);
  // The shared prefix ends after the tools.
  CHECK(rendered.shared_prefix_items > 0 &&
        rendered.items[rendered.shared_prefix_items - 1].text ==
            "[/AVAILABLE_TOOLS]");
  // tool_choice none hides the tools.
  r.tool_choice = g::ChatRequest::ToolChoice::kNone;
  CHECK(RenderRequest(r).Text().find("[AVAILABLE_TOOLS]") == std::string::npos);

  // A thought after text keeps its place (ordered parts).
  g::ChatRequest p;
  p.messages.emplace_back(g::ChatRole::kUser, "q");
  g::ChatMessage m(g::ChatRole::kAssistant, "AB", {}, "T");
  m.parts = {{false, 1}, {true, 1}, {false, 2}};
  p.messages.push_back(m);
  CHECK(RenderRequest(p).Text().ends_with(
      "[INST]q[/INST]A[THINK]T[/THINK]B</s>"));

  // Images (the GGUF template's and mistral-common's placement): a user
  // turn's single trailing image after text moves first; images stay in
  // place otherwise; tool results keep theirs; other roles refuse them.
  const auto with_images = [](g::ChatRole role, std::string text,
                              std::vector<std::size_t> offsets) {
    g::ChatMessage m(role, std::move(text));
    for (const auto o : offsets)
      m.images.push_back({o, nullptr, {}});
    return m;
  };
  const auto user_images = [&](std::string text,
                               std::vector<std::size_t> offsets) {
    g::ChatRequest r;
    r.messages.push_back(
        with_images(g::ChatRole::kUser, std::move(text), std::move(offsets)));
    return RenderRequest(r).Text();
  };
  CHECK(user_images("look", {0}).ends_with("[INST][IMG]look[/INST]"));
  CHECK(user_images("look", {4}).ends_with("[INST][IMG]look[/INST]"));
  CHECK(user_images("ab", {1, 2}).ends_with("[INST]a[IMG]b[IMG][/INST]"));
  CHECK(user_images("ab", {1}).ends_with("[INST]a[IMG]b[/INST]"));
  CHECK(user_images("", {0}).ends_with("[INST][IMG][/INST]"));
  {
    // Image k of the request is the k-th in message, then offset, order.
    g::ChatRequest r;
    r.messages.push_back(with_images(g::ChatRole::kUser, "ab", {2, 1}));
    const auto rendered = RenderRequest(r);
    std::vector<int> order;
    for (const auto& it : rendered.items)
      if (it.image >= 0)
        order.push_back(it.image);
    CHECK((order == std::vector<int>{0, 1}));
    CHECK(nt::gufo_adapter::Images(r).size() == 2);
    CHECK(nt::gufo_adapter::Images(r)[0] == &r.messages[0].images[1]);
  }
  {
    g::ChatRequest r;
    r.messages.emplace_back(g::ChatRole::kUser, "q");
    g::ChatMessage call(g::ChatRole::kAssistant, "");
    call.tool_calls.push_back({"abcdefghi", "f", {}, std::nullopt});
    r.messages.push_back(call);
    g::ChatMessage result = with_images(g::ChatRole::kTool, "r", {1});
    result.tool_call_id = "abcdefghi";
    r.messages.push_back(result);
    CHECK(RenderRequest(r).Text().ends_with(
        "[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[IMG][/TOOL_RESULTS]"));
  }
  for (const auto role : {g::ChatRole::kSystem, g::ChatRole::kAssistant}) {
    g::ChatRequest r;
    r.messages.emplace_back(g::ChatRole::kUser, "q");
    r.messages.push_back(with_images(role, "x", {0}));
    bool refused = false;
    try {
      (void)RenderRequest(r);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }

  // Response formats: OpenAI's and the Responses API's.
  g::ChatRequest f;
  f.messages.emplace_back(g::ChatRole::kUser, "x");
  f.response_format_json =
      R"({"type":"json_schema","json_schema":{"name":"o","schema":{"type":"object"}}})";
  CHECK(
      RenderRequest(f).Text().find(
          R"([MODEL_SETTINGS]{"json_schema": {"type": "object"}, "reasoning_effort": "high"}[/MODEL_SETTINGS])") !=
      std::string::npos);
  f.response_format_json =
      R"({"type":"json_schema","name":"o","schema":{"type":"array"}})";
  f.response_format_responses = true;
  CHECK(RenderRequest(f).Text().find(R"({"json_schema": {"type": "array"})") !=
        std::string::npos);
}

// ---- tool-call dialect ----

struct Scan {
  std::vector<g::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
};
Scan Run(std::string_view text, bool partial) {
  Scan s;
  dialect::ScanToolCalls(text, {}, &s.calls, &s.spans, partial);
  return s;
}

void TestDialect() {
  const std::string c = std::string(dialect::kCalls);
  const std::string a = std::string(dialect::kArgs);
  // One call, json.dumps spacing.
  {
    const std::string text =
        c + "get_weather" + a +
        R"({"city": "Zürich", "days": 3, "opts": {"x": [1, 2.5, null]}, "ok": true})";
    const auto s = Run(text, false);
    CHECK(s.calls.size() == 1 && s.spans.size() == 1);
    if (s.calls.size() == 1) {
      const auto& k = s.calls[0];
      CHECK(k.complete && k.valid && k.name == "get_weather");
      CHECK(k.arguments.size() == 4);
      if (k.arguments.size() == 4) {
        CHECK(k.arguments[0].name == "city" &&
              k.arguments[0].value == "Zürich" && k.arguments[0].is_string);
        CHECK(k.arguments[1].value == "3" && !k.arguments[1].is_string);
        CHECK(k.arguments[2].value == R"({"x": [1, 2.5, null]})");
        CHECK(k.arguments[3].value == "true");
      }
      CHECK(s.spans[0].first == 0 && s.spans[0].second == text.size());
    }
  }
  // Several calls in a row, text before them, a call id, escapes, empty args.
  {
    const std::string first = c + "a" + a + R"({"s": "q\"\n\u00e9"})";
    const std::string second =
        c + "b" + std::string(dialect::kCallId) + "abc123" + a + "{}";
    const std::string third = c + "c" + a + "\n{ \"n\" : -1.5e3 }";
    const std::string text = first + second + third;
    const auto s = Run(text, false);
    CHECK(s.calls.size() == 3 && s.spans.size() == 3);
    if (s.calls.size() == 3) {
      CHECK(s.calls[0].name == "a" && s.calls[0].arguments.size() == 1 &&
            s.calls[0].arguments[0].value == "q\"\n\xc3\xa9");
      CHECK(s.calls[1].name == "b" && s.calls[1].arguments.empty() &&
            s.calls[1].complete);
      CHECK(s.calls[2].name == "c" && s.calls[2].arguments.size() == 1 &&
            s.calls[2].arguments[0].value == "-1.5e3");
      CHECK(s.spans[1].first == first.size() &&
            s.spans[2].first == first.size() + second.size() &&
            s.spans[2].second == text.size());
    }
  }
  // Malformed calls are text; the next marker is still a call.
  {
    const std::string text = c + "x" + a + "[1, 2]" + c + a + "{}" + c +
                             "bad<oops" + c + "ok" + a + R"({"k": 1})";
    const auto s = Run(text, false);
    CHECK(s.calls.size() == 1 && s.calls[0].name == "ok");
    CHECK(s.spans.size() == 1 && s.spans[0].second == text.size());
    // Malformed JSON inside the object.
    CHECK(Run(c + "f" + a + R"({"k": tru})", false).calls.empty());
    CHECK(Run(c + "f" + a + R"({"k" 1})", false).calls.empty());
    CHECK(Run(c + "f" + a + R"({"k": 1,})", false).calls.empty());
  }
  // A truncated final text has no call.
  CHECK(Run(c + "f" + a + R"({"k": "v)", false).calls.empty());

  // Streaming: every prefix of a two-call text scans as a growing view of the
  // final one.
  {
    const std::string text =
        "Let me check." + c + "search" + a +
        R"({"q": "naïve \"x\"", "limit": 10, "tags": ["a", "b"]})" + c +
        "ping" + a + "{}";
    const std::size_t start = text.find(c);
    const std::string_view from = std::string_view(text).substr(start);
    std::size_t last_args = 0;
    std::size_t last_calls = 0;
    std::string last_unfinished;
    bool grew = true, ok = true;
    for (std::size_t n = 1; n <= from.size(); ++n) {
      const auto s = Run(from.substr(0, n), true);
      std::size_t args = 0;
      for (const auto& k : s.calls)
        args += k.arguments.size();
      if (s.calls.size() < last_calls || args < last_args)
        grew = false;
      if (!s.calls.empty()) {
        const auto& k = s.calls.back();
        if (!k.complete && k.unfinished) {
          if (!k.unfinished->value.starts_with(last_unfinished) &&
              k.unfinished->name == "q")
            grew = false;
          last_unfinished = k.unfinished->value;
        }
        for (const auto& k2 : s.calls)
          ok = ok && k2.valid && (k2.name == "search" || k2.name == "ping");
      }
      last_calls = s.calls.size();
      last_args = args;
    }
    CHECK(grew);
    CHECK(ok);
    const auto partial_name = Run(c + "sea", true);
    CHECK(partial_name.calls.empty());  // the name is not complete yet
    const auto open = Run(c + "search" + a + R"({"q": "hal)", true);
    CHECK(open.calls.size() == 1 && !open.calls[0].complete &&
          open.calls[0].unfinished &&
          open.calls[0].unfinished->value == "hal" && open.spans.empty());
    const auto closed_arg =
        Run(c + "search" + a + R"({"q": "a", "limit": 1)", true);
    CHECK(closed_arg.calls.size() == 1 &&
          closed_arg.calls[0].arguments.size() == 1 &&
          !closed_arg.calls[0].unfinished);
    const auto final = Run(from, false);
    CHECK(final.calls.size() == 2 && final.calls[0].arguments.size() == 3);
  }

  // The dialect registers (markers contain '<', the syntax opens with one).
  const auto d = dialect::MakeToolDialect();
  CHECK(d.id == "nemochonk" && d.syntax && d.syntax->close.empty());
  bool registered = true;
  try {
    g::RegisterToolDialect(d);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "  register: %s\n", e.what());
    registered = false;
  }
  CHECK(registered && g::FindToolDialect("nemochonk") != nullptr);
  CHECK(dialect::StreamSpelling("[TOOL_CALLS]") == dialect::kCalls);
  CHECK(dialect::StreamSpelling("[ARGS]") == dialect::kArgs);
  CHECK(dialect::StreamSpelling("[THINK]") == "[THINK]");
}

}  // namespace

int main(int argc, char** argv) {
  std::unique_ptr<nt::Tokenizer> tok;
  if (argc >= 3 && std::string(argv[1]) == "--model") {
    std::string err;
    tok = nt::Tokenizer::CreateFromGguf(argv[2], &err);
    if (!tok) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
  }
  try {
    TestRender(tok.get(), std::string(NEMOCHONK_TEXT_GOLDENS_DIR) +
                              "/nemochonk_render_cases.json");
    TestAdapter();
    if (tok)
      TestImageTokens(*tok);
    TestDialect();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAILED",
              g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}

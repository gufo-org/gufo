// Prompt views (nemochonk_copy_views.hpp): line numbers, the rewritten texts,
// and, with --model MODEL.gguf, the copies a reply finds in them.
#include "src/models/nemochonk_nano/text/nemochonk_copy_views.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace {

namespace nt = ::nemochonk::text;

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

void LineNumbers() {
  Expect(nt::LineNumberLength("12|x") == 3, "number: bar");
  Expect(nt::LineNumberLength("  7: x") == 4, "number: colon");
  Expect(nt::LineNumberLength("7\tx") == 2, "number: tab");
  Expect(nt::LineNumberLength("12 | x") == 4, "number: spaced bar");
  Expect(nt::LineNumberLength("12 : x") == 0, "number: colon after a space");
  Expect(nt::LineNumberLength("x12|") == 0, "number: not first");
  Expect(nt::LineNumberLength("12345678|x") == 0, "number: too long");
  Expect(nt::LineNumberLength("12") == 0, "number: no mark");
  Expect(nt::LineNumberLength("a: b") == 0, "number: a key");
}

void Views() {
  auto v = nt::ViewsOf("1: int a;\n2: \tb(\"x\");\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "int a;\n\tb(\"x\");\n",
         "views: numbers and their space removed");
  Expect(v.json.size() == 1 && v.json[0] == "int a;\\n\\tb(\\\"x\\\");\\n",
         "views: the same as a JSON body");
  // A tab after the mark is the indentation's, so no space is removed.
  v = nt::ViewsOf("1\t  a\n2\t  b\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "  a\n  b\n",
         "views: tab mark keeps the indentation");
  // One line without a space after its mark: every line keeps its spaces.
  v = nt::ViewsOf("1| a\n2|b\n");
  Expect(v.plain.size() == 1 && v.plain[0] == " a\nb\n",
         "views: spaces kept unless every line has one");
  v = nt::ViewsOf("one line\n");
  Expect(v.plain.empty() && v.json.empty(), "views: a single line has none");
  v = nt::ViewsOf("a\nb\n");
  Expect(v.plain.empty() && v.json.size() == 1 && v.json[0] == "a\\nb\\n",
         "views: unnumbered lines as JSON only");
  v = nt::ViewsOf("text\n1| a\n2| b\nmore\nend\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "a\nb\n" && v.json.size() == 2,
         "views: runs split where numbering starts and stops");
  v = nt::ViewsOf("1: a\r\n2: \r\n3: b\r\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "a\n\nb\n" &&
             v.json.size() == 1 && v.json[0] == "a\\n\\nb\\n",
         "views: \"\\r\\n\" lines as a reply writes them");
}

// The share of a reply's tokens that a copy from the views drafts right (each
// step: the copy's leading tokens that are the reply's next ones; a step
// takes as many as it got right).
double Covered(const nt::CopyViews& views,
               const std::vector<std::int32_t>& head,
               const std::vector<std::int32_t>& reply, bool json) {
  std::vector<std::int32_t> hist = head;
  std::size_t right = 0;
  for (std::size_t i = 0; i + 1 < reply.size();) {
    const auto c = views.Find(hist, reply[i], 4, 16, json);
    std::size_t k = 0;
    while (k < c.tokens.size() && i + 1 + k < reply.size() &&
           c.tokens[k] == reply[i + 1 + k])
      ++k;
    right += k;
    // The step emits the right drafts and the target's own next token.
    for (std::size_t a = 0; a <= k && i + 1 < reply.size(); ++a)
      hist.push_back(reply[i++]);
  }
  return reply.size() > 1 ? static_cast<double>(right) / (reply.size() - 1)
                          : 0.0;
}

std::vector<std::int32_t> Ids(const nt::Tokenizer& tok, std::string_view s) {
  std::vector<nt::TokenId> ids;
  tok.EncodeOrdinary(s, &ids);
  return {ids.begin(), ids.end()};
}

void Copies(const char* model) {
  std::string err;
  std::shared_ptr<const nt::Tokenizer> tok =
      nt::Tokenizer::CreateFromGguf(model, &err);
  if (!tok) {
    std::fprintf(stderr, "FAIL: tokenizer: %s\n", err.c_str());
    ++failures;
    return;
  }
  std::string file, numbered;
  for (int i = 1; i <= 60; ++i) {
    const std::string line = "    total_" + std::to_string(i * 37 % 101) +
                             " += weight[" + std::to_string(i) + "] * \"x\";\n";
    file += line;
    numbered += std::to_string(i) + ": " + line;
  }
  const auto sep = tok->eos_id();
  std::vector<std::uint32_t> prompt;
  for (const auto t : Ids(*tok, "Read the file:\n"))
    prompt.push_back(static_cast<std::uint32_t>(t));
  prompt.push_back(sep);
  for (const auto t : Ids(*tok, numbered))
    prompt.push_back(static_cast<std::uint32_t>(t));
  prompt.push_back(sep);
  nt::CopyViews views(prompt, tok);
  views.Wait();
  Expect(views.ready() && views.tokens() > 0, "copies: views built");
  Expect(views.IsOf(prompt), "copies: of their prompt");
  std::vector<std::uint32_t> other = prompt;
  other.back() = 0;
  Expect(!views.IsOf(other), "copies: not of another prompt");
  std::vector<std::int32_t> head(prompt.begin(), prompt.end());
  // Written back as text, and as the content of a JSON tool call.
  std::string json = "{\"content\":\"";
  for (const char c : file) {
    if (c == '\n')
      json += "\\n";
    else if (c == '"')
      json += "\\\"";
    else
      json += c;
  }
  const double plain = Covered(views, head, Ids(*tok, file), false);
  const double as_json = Covered(views, head, Ids(*tok, json), true);
  std::printf("copies: %.0f%% of a plain and %.0f%% of a JSON rewrite\n",
              plain * 100, as_json * 100);
  Expect(plain > 0.8, "copies: most of the plain rewrite");
  Expect(as_json > 0.8, "copies: most of the JSON rewrite");
  // Unrelated text finds nothing.
  const double none = Covered(
      views, head, Ids(*tok, "The weather is fine today, thanks."), false);
  Expect(none == 0.0, "copies: none in unrelated text");
}

}  // namespace

int main(int argc, char** argv) {
  LineNumbers();
  Views();
  if (argc >= 3 && std::string_view(argv[1]) == "--model")
    Copies(argv[2]);
  if (failures == 0)
    std::printf("nemochonk copy views: ok\n");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

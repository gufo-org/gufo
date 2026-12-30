// Prompt views (prompt_views.hpp): line numbers, the rewritten texts, and the
// copies a reply finds in them.
#include "src/runtime/speculative/prompt_views.hpp"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace gs = gufo::speculative;

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

void LineNumbers() {
  Expect(gs::LineNumberLength("12|x") == 3, "number: bar");
  Expect(gs::LineNumberLength("  7: x") == 4, "number: colon");
  Expect(gs::LineNumberLength("7\tx") == 2, "number: tab");
  Expect(gs::LineNumberLength("12 | x") == 4, "number: spaced bar");
  Expect(gs::LineNumberLength("  7\xE2\x86\x92x") == 6, "number: arrow");
  Expect(gs::LineNumberLength("7\xE2\x86") == 0, "number: part of an arrow");
  Expect(gs::LineNumberLength("12 : x") == 0, "number: colon after a space");
  Expect(gs::LineNumberLength("x12|") == 0, "number: not first");
  Expect(gs::LineNumberLength("12345678|x") == 0, "number: too long");
  Expect(gs::LineNumberLength("12") == 0, "number: no mark");
  Expect(gs::LineNumberLength("a: b") == 0, "number: a key");
}

void Views() {
  auto v = gs::ViewsOf("1: int a;\n2: \tb(\"x\");\n3: }\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "int a;\n\tb(\"x\");\n}\n",
         "views: numbers and their space removed");
  Expect(v.json.size() == 1 && v.json[0] == "int a;\\n\\tb(\\\"x\\\");\\n}\\n",
         "views: the same as a JSON body");
  // A tab after the mark is the indentation's, so no space is removed.
  v = gs::ViewsOf("1\t  a\n2\t  b\n3\t  c\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "  a\n  b\n  c\n",
         "views: tab mark keeps the indentation");
  v = gs::ViewsOf(
      "1\xE2\x86\x92"
      "a\n2\xE2\x86\x92 b\n3\xE2\x86\x92 \n");
  Expect(v.plain.size() == 1 && v.plain[0] == "a\n b\n \n",
         "views: arrow mark keeps the indentation");
  v = gs::ViewsOf("00001| x\n00002| \n00003|   y\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "x\n\n  y\n",
         "views: padded numbers");
  // One line without a space after its mark: every line keeps its spaces.
  v = gs::ViewsOf("1| a\n2|b\n3| c\n");
  Expect(v.plain.size() == 1 && v.plain[0] == " a\nb\n c\n",
         "views: spaces kept unless every line has one");
  v = gs::ViewsOf("one line\n");
  Expect(v.plain.empty() && v.json.empty(), "views: a single line has none");
  v = gs::ViewsOf("a\nb\n");
  Expect(v.plain.empty() && v.json.size() == 1 && v.json[0] == "a\\nb\\n",
         "views: unnumbered lines as JSON only");
  v = gs::ViewsOf("text\n1| a\n2| b\n3| c\nmore\nend\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "a\nb\nc\n" && v.json.size() == 2,
         "views: runs split where numbering starts and stops");
  // `grep -n` leaves lines out; a second file starts over.
  v = gs::ViewsOf("3:a\n9:b\n12:c\n1:d\n2:e\n3:f\n");
  Expect(v.plain.size() == 2 && v.plain[0] == "a\nb\nc\n" &&
             v.plain[1] == "d\ne\nf\n",
         "views: a run's numbers rise");
  // A log's lines start with a number and ':' too, but it does not rise.
  v = gs::ViewsOf("08:59 a\n08:59 b\n09:00 c\n09:00 d\n");
  Expect(v.plain.empty() && v.json.size() == 1 &&
             v.json[0] == "08:59 a\\n08:59 b\\n09:00 c\\n09:00 d\\n",
         "views: timestamps are text");
  v = gs::ViewsOf("1: a\r\n2: \r\n3: b\r\n");
  Expect(v.plain.size() == 2 && v.plain[1] == "a\n\nb\n" &&
             v.json.size() == 2 && v.json[1] == "a\\n\\nb\\n",
         "views: \"\\r\\n\" lines with \"\\n\", as a reply may write them");
  Expect(v.plain.size() == 2 && v.plain[0] == "a\r\n\r\nb\r\n" &&
             v.json.size() == 2 && v.json[0] == "a\\r\\n\\r\\nb\\r\\n",
         "views: and first as they stand");
  // Only the runs that hold a "\r\n" get a second view.
  v = gs::ViewsOf("1| a\n2| b\n3| c\nx\r\ny\r\n");
  Expect(v.plain.size() == 1 && v.plain[0] == "a\nb\nc\n" &&
             v.json.size() == 3 && v.json[1] == "x\\r\\ny\\r\\n" &&
             v.json[2] == "x\\ny\\n",
         "views: a second view only of runs with \"\\r\\n\"");
}

void PlainAlone() {
  for (const std::string_view s :
       {"text\n1| a\n2| b\n3| c\nmore\nend\n9\td\n10\t e\n11\t", "a\nb\n",
        "1: a\n", ""})
    Expect(gs::WithoutLineNumbers(s) == gs::ViewsOf(s).plain,
           "views: the plain ones alone");
  // One view a run, also of a "\r\n" file: PromptLookup examines only its
  // latest candidates, and twice the views would hide half of the files.
  Expect(gs::WithoutLineNumbers(
             "1| a\r\n2| b\r\n3| c\r\nx\n7\td\r\n8\te\r\n9\t") ==
             std::vector<std::string>{"a\nb\nc\n", "d\ne\n"},
         "views: the plain ones alone, with \"\\n\" lines");
}

// Tokens as a byte-level BPE makes them: a word with the space before it, a
// newline with the indentation after it, an escaped character, a byte.
class Tokenizer {
public:
  static constexpr std::uint32_t kControl = 0;

  std::vector<std::uint32_t> Encode(std::string_view s) {
    const auto word = [&](std::size_t i) {
      return i < s.size() &&
             (std::isalnum(static_cast<unsigned char>(s[i])) != 0 ||
              s[i] == '_');
    };
    std::vector<std::uint32_t> ids;
    for (std::size_t i = 0; i < s.size();) {
      std::size_t end = i + 1;
      if (s[i] == '\n') {
        while (end < s.size() && s[end] == ' ')
          ++end;
      } else if (s[i] == '\\' && end < s.size()) {
        ++end;
      } else if (word(i) || (s[i] == ' ' && word(end))) {
        while (word(end))
          ++end;
      }
      const std::string piece(s.substr(i, end - i));
      const auto [it, added] =
          ids_.try_emplace(piece, static_cast<std::uint32_t>(pieces_.size()));
      if (added)
        pieces_.push_back(piece);
      ids.push_back(it->second);
      i = end;
    }
    return ids;
  }
  [[nodiscard]] const std::string& Piece(std::uint32_t id) const {
    return pieces_.at(id);
  }

private:
  std::map<std::string, std::uint32_t> ids_;
  std::vector<std::string> pieces_{"<control>"};
};

gs::ViewTokenizer ForViews(const std::shared_ptr<Tokenizer>& tok) {
  return {.append =
              [tok](std::uint32_t id, std::string& text) {
                if (id == Tokenizer::kControl)
                  return false;
                text += tok->Piece(id);
                return true;
              },
          .encode =
              [tok](std::string_view text, std::vector<std::uint32_t>& ids) {
                const auto more = tok->Encode(text);
                ids.insert(ids.end(), more.begin(), more.end());
              }};
}

// The share of a reply's tokens that a copy from the views drafts right (each
// step: the copy's leading tokens that are the reply's next ones; a step
// takes as many as it got right).
double Covered(const gs::PromptViews& views,
               const std::vector<std::int32_t>& head,
               const std::vector<std::int32_t>& reply, bool json) {
  std::vector<std::int32_t> hist = head;
  std::size_t right = 0;
  for (std::size_t i = 0; i + 1 < reply.size();) {
    const auto c = views.Find(hist, {&reply[i], 1}, 4, 16, json);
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

std::vector<std::int32_t> Ids(Tokenizer& tok, std::string_view s) {
  const auto ids = tok.Encode(s);
  return {ids.begin(), ids.end()};
}

void Copies() {
  const auto tok = std::make_shared<Tokenizer>();
  std::string file, numbered;
  for (int i = 1; i <= 60; ++i) {
    const std::string line = "    total_" + std::to_string(i * 37 % 101) +
                             " += weight[" + std::to_string(i) + "] * \"x\";\n";
    file += line;
    numbered += std::to_string(i) + ": " + line;
  }
  std::vector<std::uint32_t> prompt = tok->Encode("Read the file:\n");
  prompt.push_back(Tokenizer::kControl);
  const auto shown = tok->Encode(numbered);
  prompt.insert(prompt.end(), shown.begin(), shown.end());
  prompt.push_back(Tokenizer::kControl);
  const gs::PromptViews views(prompt, ForViews(tok));
  views.Wait();
  Expect(views.ready() && views.tokens() > 0, "copies: views built");
  Expect(views.IsOf(prompt), "copies: of their prompt");
  std::vector<std::uint32_t> other = prompt;
  other.back() = 1;
  Expect(!views.IsOf(other), "copies: not of another prompt");
  const std::vector<std::int32_t> head(prompt.begin(), prompt.end());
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
  Expect(Covered(views, head, Ids(*tok, file), false) > 0.8,
         "copies: most of the plain rewrite");
  Expect(Covered(views, head, Ids(*tok, json), true) > 0.8,
         "copies: most of the JSON rewrite");
  // Inside a line both views hold the same tokens; the reply's kind decides.
  const auto inside = Ids(*tok, " total_37 += weight[1] *");
  Expect(views.Find(inside, {}, 4, 8, true).json &&
             !views.Find(inside, {}, 4, 8, false).json,
         "copies: at equal length the kind the reply writes");
  Expect(Covered(views, head, Ids(*tok, "The weather is fine today, thanks."),
                 false) == 0.0,
         "copies: none in unrelated text");
}

// A "\r\n" file, written back with "\n" lines or with its own.
void CrlfCopies() {
  const auto tok = std::make_shared<Tokenizer>();
  std::string lf, crlf, numbered;
  for (int i = 1; i <= 60; ++i) {
    const std::string line = "    total_" + std::to_string(i * 37 % 101) +
                             " += weight[" + std::to_string(i) + "];";
    lf += line + "\n";
    crlf += line + "\r\n";
    numbered += std::to_string(i) + ": " + line + "\r\n";
  }
  std::vector<std::uint32_t> prompt = tok->Encode("Read the file:\n");
  prompt.push_back(Tokenizer::kControl);
  const auto shown = tok->Encode(numbered);
  prompt.insert(prompt.end(), shown.begin(), shown.end());
  prompt.push_back(Tokenizer::kControl);
  const gs::PromptViews views(prompt, ForViews(tok));
  views.Wait();
  const std::vector<std::int32_t> head(prompt.begin(), prompt.end());
  Expect(Covered(views, head, Ids(*tok, lf), false) > 0.8,
         "crlf: most of a rewrite with \"\\n\" lines");
  Expect(Covered(views, head, Ids(*tok, crlf), false) > 0.8,
         "crlf: most of a rewrite that keeps the \"\\r\\n\"");
}

// A run of equal lines: the copy comes from where enough of them follow.
void Repeats() {
  const auto tok = std::make_shared<Tokenizer>();
  std::string numbered;
  for (int i = 1; i <= 40; ++i)
    numbered += std::to_string(i) + ": x = x + 1;\n";
  const gs::PromptViews views(tok->Encode(numbered), ForViews(tok));
  views.Wait();
  const auto reply = Ids(*tok, "x = x + 1;\nx = x + 1;\n");
  const auto copy = views.Find(reply, {}, 4, 32, false);
  Expect(copy.match == reply.size() && copy.tokens.size() == 32,
         "repeats: a full copy");
}

// PromptLookup's rules on the views: the context's match, resuming.
void Lookups() {
  const auto tok = std::make_shared<Tokenizer>();
  const auto prompt = tok->Encode(
      "1: a b c d e f g h\n2: i j k l m n o p\n3: q r s t u v w x\n");
  gs::ViewLookup views;
  Expect(!views.built() && views.Find({}, {}, 4, 0, 8, false).match == 0,
         "lookup: nothing before it is built");
  // Before the build: its thread uses the test's tokenizer, which has no lock.
  const auto reply = Ids(*tok, "a b c d e f g h\ni j k l");
  views.Build(prompt, ForViews(tok));
  Expect(views.built(), "lookup: built");
  gs::ViewCopy copy;
  for (int i = 0; i < 1000 && copy.match == 0; ++i) {
    copy = views.Find(reply, {}, 12, 0, 4, false);
    if (copy.match == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  Expect(copy.match == 13 && copy.tokens == Ids(*tok, " m n o p"),
         "lookup: what follows the match");
  Expect(views.Find(reply, {}, 12, 13, 4, false).match == 0 &&
             views.Find(reply, {}, 12, 12, 4, false).match == 13,
         "lookup: only a longer match than the context's");
  Expect(views.Find(reply, copy.tokens, 12, 0, 4, false).tokens ==
             Ids(*tok, "\nq r s"),
         "lookup: after uncommitted drafts");
  // Inside a line the prompt has the same tokens; a reply that writes JSON
  // goes on as its view does.
  const auto inside = std::span(reply).subspan(0, 6);
  Expect(views.Find(inside, {}, 4, 0, 8, false).match == 0,
         "lookup: none that the prompt has as well");
  copy = views.Find(inside, {}, 4, 0, 8, true);
  Expect(copy.json && copy.tokens == Ids(*tok, " g h\\ni j k l m"),
         "lookup: a JSON reply's first line");
  const auto escaped = Ids(*tok, "e f g h\\ni j");
  Expect(views.Find(escaped, {}, 4, 0, 2, false).json,
         "lookup: an escape tells the JSON view");
  copy = views.Find(reply, {}, 12, 0, 4, false);
  // An edited line: five tokens are enough where the copy left off, and only
  // after a copy that was mostly kept.
  const auto edited = Ids(*tok, "i j Z l m n o p");
  const auto rejoined = std::span(edited).last(5);
  const auto resumed = [&](std::size_t kept) {
    views.Observe({.json = copy.json, .start = copy.start}, 4, kept);
    return views.Find(rejoined, {}, 12, 0, 4, false).match;
  };
  Expect(resumed(1) == 0 && resumed(2) == 5, "lookup: resumes a kept copy");
  views.Clear();
  Expect(!views.built() && views.Find(reply, {}, 12, 0, 4, false).match == 0,
         "lookup: a new request has none");
}

void Builds() {
  const auto tok = std::make_shared<Tokenizer>();
  const auto prompt = tok->Encode("1: a b c d e\n2: f g h i j\n3: k\n");
  // A tokenizer that fails leaves the request without views.
  auto broken = ForViews(tok);
  broken.encode = [](std::string_view, std::vector<std::uint32_t>&) {
    throw std::runtime_error("no tokens");
  };
  const gs::PromptViews none(prompt, broken);
  none.Wait();
  Expect(!none.ready() && none.tokens() == 0 &&
             none.Find({}, {}, 4, 8, false).match == 0,
         "build: none after an error");
  // Views dropped before their build ends; it holds what it uses.
  std::weak_ptr<Tokenizer> held;
  {
    const auto own = std::make_shared<Tokenizer>();
    held = own;
    const auto ids = own->Encode("1: a b c d e\n2: f g h i j\n3: k\n");
    const gs::PromptViews dropped(ids, ForViews(own));
  }
  for (int i = 0; i < 1000 && !held.expired(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  Expect(held.expired(), "build: lets go of the tokenizer");
}

}  // namespace

int main() {
  LineNumbers();
  Views();
  PlainAlone();
  Copies();
  CrlfCopies();
  Repeats();
  Lookups();
  Builds();
  if (failures == 0)
    std::printf("prompt views: ok\n");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

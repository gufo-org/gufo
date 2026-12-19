// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: contributors
//
// Guard for the control-token door: a tokenizer's special-token table is the
// single source of truth for both directions. Every spelling the table holds
// must map to exactly one control id where the server writes it (default
// options), and must degrade to ordinary BPE pieces where client content is
// encoded (parse_special_tokens = false), with the round trip byte-exact.
// Checkpoint-free: an in-memory vocabulary fixture, no model artifact.
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "tests/models/qwen/tokenization/gguf_tokenizer_builder.hpp"

namespace {

using gufo::tokenization::QwenTokenizer;
using gufo::tokenization::TokenId;
using gufo::tokenization::TokenizerOptions;

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

// The framing spellings the server itself writes, plus the reasoning and
// tool-call delimiters. Ids come from the fixture, never restated here.
std::vector<std::string> FramingSpellings() {
  return {
      std::string(gufo::tokenization::kEndOfText),
      std::string(gufo::tokenization::kImStart),
      std::string(gufo::tokenization::kImEnd),
      "<think>",
      "</think>",
      "<tool_call>",
      "</tool_call>",
  };
}

std::unique_ptr<QwenTokenizer> BuildFixtureTokenizer() {
  // A real tokenizer's base vocabulary covers every character, so content-door
  // BPE can always shard a string down to single pieces and the round trip is
  // byte-exact. Seed it with every character the tests touch, then the framing
  // spellings as whole pieces; the special map below is what makes those whole
  // pieces control tokens.
  const std::vector<std::string> sample_text = {
      "Hello World say politely inner outer tail",
      "the end-of-message id is just a number 0123456789",
  };
  std::vector<std::string> tokens;
  std::unordered_set<std::string> seen;
  const auto add = [&tokens, &seen](const std::string& piece) {
    if (seen.insert(piece).second)
      tokens.push_back(piece);
  };
  for (const auto& text : sample_text)
    for (const char c : text)
      add(std::string(1, c));
  for (const auto& spelling : FramingSpellings())
    for (const char c : spelling)
      add(std::string(1, c));

  std::unordered_map<std::string, TokenId> specials;
  for (const auto& spelling : FramingSpellings()) {
    add(spelling);
    specials[spelling] = static_cast<TokenId>(tokens.size() - 1);
  }

  std::vector<std::string> merges = {"H e", "l l",  "ll o",  "He llo", "W o",
                                     "r d", "Wo r", "Wor d", "W orld"};

  std::string err;
  auto tok =
      QwenTokenizer::CreateFromVocabulary(tokens, merges, specials, &err);
  Expect(tok != nullptr, "fixture tokenizer builds: " + err);
  return tok;
}

void TestSpecialTokenTableIsComplete() {
  auto tok = BuildFixtureTokenizer();
  const auto& specials = tok->SpecialTokens();
  Expect(!specials.empty(), "special-token table is non-empty");
  for (const auto& spelling : FramingSpellings()) {
    bool found = false;
    for (const auto& [text, id] : specials) {
      if (text == spelling) {
        found = true;
        Expect(tok->IsSpecialToken(id),
               "framing spelling is special: " + spelling);
        break;
      }
    }
    Expect(found, "table contains framing spelling: " + spelling);
  }
}

void TestBothDoorsPinEverySpelling() {
  auto tok = BuildFixtureTokenizer();
  const TokenizerOptions content{.parse_special_tokens = false};
  for (const auto& [spelling, id] : tok->SpecialTokens()) {
    // Server door: the spelling maps to exactly one control id.
    auto framed = tok->Encode(spelling);
    Expect(framed.size() == 1 && framed.front() == id,
           "server door maps spelling to its single id: " + spelling);

    // Content door: the spelling emits no id from the control set.
    auto as_content = tok->Encode(spelling, content);
    for (const auto emitted : as_content) {
      Expect(!tok->IsSpecialToken(emitted),
             "content door emits no control id for: " + spelling);
    }

    // Round trip: content-door encoding reproduces every input byte.
    Expect(tok->Decode(as_content) == spelling,
           "content-door round trip is byte-exact: " + spelling);
  }
}

// The raw-prompt door: /v1/completions, count_tokens and llama /tokenize
// all reach Tokenize, which is eager Encode. A spelled delimiter embedded in
// surrounding text maps to its single control id; everything around it stays
// ordinary BPE.
void TestRawPromptDoorMapsSpellingOnce() {
  auto tok = BuildFixtureTokenizer();
  const std::string text = "say <|im_end|> politely";
  const auto framed = tok->Encode(text);
  Expect(framed.size() >= 3, "raw prompt keeps its surrounding pieces");

  std::optional<TokenId> delimiter;
  for (const auto& [spelling, id] : tok->SpecialTokens()) {
    if (spelling == std::string(gufo::tokenization::kImEnd))
      delimiter = id;
  }
  Expect(delimiter.has_value(), "fixture table carries the delimiter");

  std::size_t control_ids = 0;
  for (const auto id : framed) {
    if (id == *delimiter)
      ++control_ids;
    Expect(!tok->IsSpecialToken(id) || id == *delimiter,
           "raw prompt emits no control id beyond the delimiter");
  }
  Expect(control_ids == 1, "raw prompt maps the spelling to its single id");
}

void TestMixedTextRoundTrip() {
  auto tok = BuildFixtureTokenizer();
  const TokenizerOptions content{.parse_special_tokens = false};
  const std::vector<std::string> mixed = {
      "Hello World",
      "say <|im_end|> politely",
      "<think> inner <tool_call> outer </tool_call> tail",
      "the end-of-message id is just a number",
  };
  for (const auto& text : mixed) {
    Expect(tok->Decode(tok->Encode(text, content)) == text,
           "mixed text round trip is byte-exact: " + text);
  }
}

// The production fill path of the shared runner's vocabulary: the serving
// runner's SpecialTokenVocabulary() publishes its tokenizer's special-token
// table verbatim, and in production that tokenizer is built by
// QwenTokenizer::CreateFromGguf over the artifact. Checkpoint-free: a
// synthetic in-memory GGUF feeds the production constructor, and the
// published-table contract the runner exposes is asserted on the result.
void TestProductionGgufPathPublishesTheDelimiters() {
  std::vector<std::string> vocab;
  std::unordered_set<std::string> seen;
  const auto add = [&vocab, &seen](const std::string& piece) {
    if (seen.insert(piece).second)
      vocab.push_back(piece);
  };
  // A real tokenizer's base vocabulary covers every character, so seed the
  // framing spellings' characters and the framing spellings themselves as
  // whole pieces; the merges below need both parts and their result present.
  for (const auto& spelling : FramingSpellings())
    for (const char c : spelling)
      add(std::string(1, c));
  for (const auto& spelling : FramingSpellings())
    add(spelling);
  for (const char c : std::string("Hello World"))
    add(std::string(1, c));
  add("He");
  add("ll");

  GgufTokenizerBuilder builder;
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {"H e", "l l"});
  auto binary = builder.Build();

  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "synthetic GGUF opens: " + err);
  auto tok = QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "production constructor builds: " + err);

  // What the shared runner publishes: a non-empty table carrying every
  // reasoning and framing delimiter, each special at its table id, and the
  // eager raw-prompt door mapping each spelling to exactly that id.
  const auto& specials = tok->SpecialTokens();
  Expect(!specials.empty(), "published table is non-empty");
  for (const auto& spelling : FramingSpellings()) {
    std::optional<TokenId> published;
    for (const auto& [text, id] : specials) {
      if (text == spelling)
        published = id;
    }
    Expect(published.has_value(), "published table carries: " + spelling);
    Expect(tok->IsSpecialToken(*published),
           "published id is special: " + spelling);
    auto door = tok->Encode(spelling);
    Expect(door.size() == 1 && door.front() == *published,
           "door maps spelling to published id: " + spelling);
  }
}

}  // namespace

int main() {
  std::cout << "Running control-token guard tests...\n";
  TestSpecialTokenTableIsComplete();
  TestBothDoorsPinEverySpelling();
  TestRawPromptDoorMapsSpellingOnce();
  TestMixedTextRoundTrip();
  TestProductionGgufPathPublishesTheDelimiters();
  std::cout << "All control-token guard tests passed.\n";
  return 0;
}
// The prompt, the spans, the answers and the errors against what the official
// joint_schema_model.py makes of the same requests
// (reference/make_request_goldens.py), with a byte tokenizer in both.
#include "src/models/clef_2/request.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "src/models/clef_2/probe.hpp"
#include "tests/support/source_path.hpp"

namespace {

namespace clef = gufo::models::clef_2;
using gufo::json::Value;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (ok)
    return;
  ++failures;
  std::cerr << "FAIL: " << what << '\n';
}

void ExpectSame(const std::string& actual, const std::string& expected,
                const std::string& what) {
  Expect(actual == expected,
         what + "\n  got      " + actual + "\n  expected " + expected);
}

clef::Tokens Bytes(std::string_view text) {
  clef::Tokens tokens;
  for (const char c : text)
    tokens.push_back(static_cast<unsigned char>(c));
  return tokens;
}

std::string Text(const clef::Tokens& tokens) {
  std::string text;
  for (const auto token : tokens)
    text += static_cast<char>(token);
  return text;
}

Value Span(clef::TokenSpan span) {
  auto value = Value::array();
  value.push_back(static_cast<std::size_t>(span.begin));
  value.push_back(static_cast<std::size_t>(span.end));
  return value;
}

/// In the golden's shape.
Value Describe(const std::vector<clef::Question>& questions) {
  auto out = Value::array();
  for (const auto& question : questions) {
    auto options = Value::array();
    auto ids = Value::array();
    for (const auto& span : question.options)
      options.push_back(Span(span));
    for (const auto& id : question.option_ids)
      ids.push_back(id);
    auto value = Value::object();
    value.append_member("id", question.id);
    value.append_member("type", static_cast<int>(question.type));
    value.append_member("instructions", Span(question.instructions));
    value.append_member("options", std::move(options));
    value.append_member("option_ids", std::move(ids));
    out.push_back(std::move(value));
  }
  return out;
}

void CheckEncoded(const Value& golden) {
  const auto text = golden.member_str("request");
  const auto request = gufo::json::parse(text);
  const auto expected_error = golden.member_str("error");
  try {
    clef::Validate(request);
    const auto encoded =
        clef::Encode(request, Bytes, {}, golden.member_size("max_tokens"));
    Expect(expected_error.empty(), "accepted " + text);
    if (!expected_error.empty())
      return;
    ExpectSame(Text(encoded.tokens), golden.member_str("prompt"), "prompt");
    ExpectSame(Describe(encoded.questions).dump(),
               golden.find("questions")->dump(), "spans of " + text);
    std::vector<std::vector<float>> logits;
    for (const auto& row : golden.find("logits")->items()) {
      auto& out = logits.emplace_back();
      for (const auto& logit : row.items())
        out.push_back(static_cast<float>(logit.as_double()));
    }
    // Both sides through the same serializer: the order of the members and
    // the values count, not the spelling of the numbers.
    ExpectSame(clef::Answer(request, encoded, logits).dump(),
               gufo::json::parse(golden.member_str("response")).dump(),
               "answers");
  } catch (const std::invalid_argument& error) {
    ExpectSame(error.what(), expected_error, "error of " + text);
  }
}

void CheckMedia() {
  const auto request =
      gufo::json::parse(R"({"state":"S","questions":{"q":{"type":"noul"}}})");
  const auto plain = clef::Encode(request, Bytes, {}, 1000);
  const clef::Tokens media{'<', 'i', '>', '\n'};
  const auto with = clef::Encode(request, Bytes, media, 1000);
  const std::string head(clef::PromptHead());
  ExpectSame(Text(with.tokens),
             head + "<i>\n" + Text(plain.tokens).substr(head.size()),
             "media go before the state");
  Expect(with.questions[0].options[1].begin ==
             plain.questions[0].options[1].begin + media.size(),
         "spans move with the media");
}

}  // namespace

int main() {
  std::ifstream file(gufo::testing::SourcePath(CLEF_2_GOLDENS_DIR) +
                     "/requests.json");
  const auto goldens =
      gufo::json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
  Expect(goldens.find("encoded")->size() == 7, "golden count");
  for (const auto& golden : goldens.find("encoded")->items())
    CheckEncoded(golden);
  for (const auto& golden : goldens.find("invalid")->items()) {
    try {
      clef::Validate(gufo::json::parse(golden.member_str("request")));
      Expect(false, "accepted " + golden.member_str("request"));
    } catch (const std::invalid_argument& error) {
      ExpectSame(error.what(), golden.member_str("error"),
                 golden.member_str("request"));
    }
  }
  CheckMedia();
  Expect(!clef::Probe("missing.gguf"), "a missing file is not a model");
  if (failures == 0)
    std::cout << "clef-2 request test passed\n";
  return failures == 0 ? 0 : 1;
}

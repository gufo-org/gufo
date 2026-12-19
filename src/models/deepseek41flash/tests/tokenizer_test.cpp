// DeepSeek V4.1 Flash tokenizer: request text is counted bytes, so a NUL
// tokenizes as a byte instead of ending the prompt.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runtime/native_internal.h"
#include "tests/support/source_path.hpp"

namespace {

using namespace std::string_view_literals;

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void PutU64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void PutString(std::vector<std::uint8_t>& out, const std::string& text) {
  PutU64(out, text.size());
  out.insert(out.end(), text.begin(), text.end());
}

void PutStringArray(std::vector<std::uint8_t>& out, const std::string& key,
                    const std::vector<std::string>& items) {
  PutString(out, key);
  PutU32(out, 9);  // array
  PutU32(out, 8);  // of strings
  PutU64(out, items.size());
  for (const auto& item : items)
    PutString(out, item);
}

// GPT-2 byte-level BPE spells byte `b` as this codepoint, in UTF-8.
std::string ByteSymbol(unsigned b) {
  const auto printable = [](unsigned x) {
    return (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || x >= 174;
  };
  unsigned cp = b;
  if (!printable(b)) {
    cp = 256;
    for (unsigned x = 0; x < b; ++x)
      cp += printable(x) ? 0 : 1;
  }
  std::string out;
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else {
    out += static_cast<char>(0xc0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3f));
  }
  return out;
}

constexpr std::pair<int, std::string_view> kOfficialControlTokens[] = {
    {0, "<｜begin▁of▁sentence｜>"},
    {1, "<｜end▁of▁sentence｜>"},
    {128799, "<｜System｜>"},
    {128803, "<｜User｜>"},
    {128804, "<｜Assistant｜>"},
    {128821, "<think>"},
    {128822, "</think>"},
    {128825, "｜DSML｜"},
    {129264, "<｜deepseek_image｜>"}};
constexpr std::string_view kGrounding = "<｜ref｜>";
constexpr std::pair<int, std::string_view> kGroundingMarkers[] = {
    {129271, "<｜/polygon｜>"}, {129272, "<｜polygon｜>"},
    {129273, "<｜/point｜>"},   {129274, "<｜point｜>"},
    {129275, "<｜/box｜>"},     {129276, "<｜box｜>"},
    {129277, "<｜/ref｜>"},     {129278, "<｜ref｜>"}};
constexpr int kByteBase = 3;
constexpr int kSystem = 128799;
constexpr int kUser = 128803;
constexpr int kAssistant = 128804;
constexpr int kGroundingId = 129278;
constexpr int kVocabSize = 129279;

// A vocabulary with the 256 byte tokens (token `b` is byte `kByteBase + b`),
// the control tokens and the grounding markers at their official ids, and no
// merges.
std::vector<std::uint8_t> VocabGguf(bool all_grounding_markers) {
  std::vector<std::string> tokens;
  for (int id = 0; id < kVocabSize; ++id)
    tokens.push_back("<unused_" + std::to_string(id) + ">");
  for (unsigned b = 0; b < 256; ++b)
    tokens[kByteBase + b] = ByteSymbol(b);
  for (const auto& [id, spelling] : kOfficialControlTokens)
    tokens[id] = std::string(spelling);
  tokens[kGroundingId] = std::string(kGrounding);
  if (all_grounding_markers)
    for (const auto& [id, spelling] : kGroundingMarkers)
      tokens[id] = std::string(spelling);
  std::vector<std::uint8_t> out;
  PutU32(out, 0x46554747);  // "GGUF"
  PutU32(out, 3);
  PutU64(out, 0);  // tensors
  PutU64(out, 2);  // metadata
  PutStringArray(out, "tokenizer.ggml.tokens", tokens);
  PutStringArray(out, "tokenizer.ggml.merges", {});
  out.resize((out.size() + 31) / 32 * 32, 0);
  return out;
}

std::vector<int> Take(ds41_tokens* tokens) {
  std::vector<int> out(tokens->v, tokens->v + tokens->len);
  ds41_tokens_free(tokens);
  return out;
}

std::vector<int> Bytes(std::string_view text) {
  std::vector<int> out;
  for (const char c : text)
    out.push_back(kByteBase + static_cast<unsigned char>(c));
  return out;
}

std::vector<ds41_text_span> RequestSpans(const gufo::json::Value& golden,
                                         std::size_t prompt_size) {
  std::vector<ds41_text_span> request;
  std::size_t at = 0;
  for (const auto& span : golden.find("special_spans")->items()) {
    const auto begin = span.items()[0].as_size();
    const auto end = span.items()[1].as_size();
    if (begin > at)
      request.push_back({at, begin - at});
    at = end;
  }
  if (prompt_size > at)
    request.push_back({at, prompt_size - at});
  return request;
}

struct TempVocab {
  char path[sizeof "/tmp/ds41_tokenizer_XXXXXX"] = "/tmp/ds41_tokenizer_XXXXXX";
  ds41_model model{};
  ds41_vocab* vocab = nullptr;

  bool Open(bool all_grounding_markers) {
    const int fd = mkstemp(path);
    const auto bytes = VocabGguf(all_grounding_markers);
    if (fd < 0 || write(fd, bytes.data(), bytes.size()) !=
                      static_cast<ssize_t>(bytes.size())) {
      std::perror("ds41 tokenizer_test: temp file");
      return false;
    }
    close(fd);
    ds41_model_open(&model, path);
    vocab = ds41_vocab_create(&model);
    return true;
  }

  ~TempVocab() {
    if (vocab != nullptr)
      ds41_vocab_destroy(vocab);
    ds41_model_close(&model);
    unlink(path);
  }
};

}  // namespace

int main() {
  TempVocab text_vocab;
  TempVocab full_vocab;
  if (!text_vocab.Open(false) || !full_vocab.Open(true))
    return 1;
  ds41_vocab* vocab = text_vocab.vocab;

  const auto plain = [&](std::string_view text) {
    ds41_tokens tokens{};
    ds41_vocab_tokenize(vocab, text.data(), text.size(), &tokens);
    return Take(&tokens);
  };
  const auto rendered = [&](std::string_view text) {
    ds41_tokens tokens{};
    ds41_vocab_tokenize_rendered_chat(vocab, text.data(), text.size(), &tokens);
    return Take(&tokens);
  };
  const auto grounded_in = [](ds41_vocab* in, std::string_view text,
                              const ds41_text_span* literal, size_t n_literal) {
    ds41_tokens tokens{};
    ds41_vocab_tokenize_rendered_chat(in, text.data(), text.size(), &tokens,
                                      literal, n_literal, true);
    return Take(&tokens);
  };
  const auto grounded = [&](std::string_view text,
                            const ds41_text_span* literal, size_t n_literal) {
    return grounded_in(vocab, text, literal, n_literal);
  };

  const auto rendered_with_literal = [&](std::string_view text,
                                         ds41_text_span literal) {
    ds41_tokens tokens{};
    ds41_vocab_tokenize_rendered_chat(vocab, text.data(), text.size(), &tokens,
                                      &literal, 1);
    return Take(&tokens);
  };

  const std::string_view text = "A\0B\0\0C"sv;
  Expect(plain(text) == Bytes(text), "plain text tokenizes past a NUL");

  // Pieces follow the official pre-tokenizer (tokenizer.json, checked with
  // its pre_tokenize_str): a symbol or punctuation run keeps its newlines,
  // numbers split by three, and the classes are Unicode's. Each case is the
  // byte offset where the last piece starts.
  constexpr std::pair<std::string_view, std::size_t> kLastPiece[] = {
      {"x 🦉\n\n"sv, 1},               // "x", " 🦉\n\n"
      {"café 東京 🦉\n\nName"sv, 19},  // ..., " 🦉\n\n", "Name"
      {"x 中文。\n\n"sv, 8},           // "x", " ", "中文", "。\n\n"
      {"a1234"sv, 4},                  // "a", "123", "4"
      {"a  b"sv, 2},                   // "a", " ", " b"
      {"a\n\n  b"sv, 4},               // "a", "\n\n", " ", " b"
      {"東京タワー・ア"sv, 18},        // "東京タワー", "・", "ア"
      {"١٢٣٤"sv, 6},                   // "١٢٣", "٤"
      {"x²³"sv, 1},                    // "x", "²³"
      {"a\u00a0\u00a0b"sv, 3},         // "a", NBSP, NBSP "b"
      {"e\u0301\u0301x"sv, 0},         // marks join the letters
      {"\0\0a"sv, 1},                  // NUL, NUL "a"
      {"end.\r\n\r\n"sv, 3},           // "end", ".\r\n\r\n"
  };
  for (const auto& [piece_text, start] : kLastPiece)
    Expect(ds41_last_piece_start(piece_text.data(), piece_text.size()) == start,
           "the last piece of \"" + std::string(piece_text) + "\" starts at " +
               std::to_string(start));

  std::vector<int> chat = {kUser};
  for (int b : Bytes("x\0y"sv))
    chat.push_back(b);
  chat.push_back(kAssistant);
  Expect(rendered("<｜User｜>x\0y<｜Assistant｜>"sv) == chat,
         "a control token after a NUL is still read");

  std::vector<int> system_chat = {kSystem};
  for (int b : Bytes("rule"sv))
    system_chat.push_back(b);
  system_chat.push_back(kUser);
  system_chat.push_back(kByteBase + 'q');
  system_chat.push_back(kAssistant);
  Expect(
      rendered("<｜System｜>rule<｜User｜>q<｜Assistant｜>"sv) == system_chat,
      "a system block opens with token 128799, not five text pieces");

  const std::string_view spelled = "<｜System｜>"sv;
  Expect(rendered_with_literal("a<｜System｜>b"sv, {1, spelled.size()}) ==
             Bytes("a<｜System｜>b"sv),
         "request text that spells the system token stays text");
  const std::string_view image = "<｜deepseek_image｜>"sv;
  Expect(rendered_with_literal("a<｜deepseek_image｜>b"sv, {1, image.size()}) ==
             Bytes("a<｜deepseek_image｜>b"sv),
         "request text that spells the image placeholder stays text");

  // The counted text ends before the spelling does.
  const std::string_view think = "<think>";
  Expect(rendered(think.substr(0, think.size() - 1)) ==
             Bytes(think.substr(0, think.size() - 1)),
         "a spelling cut by the text's end stays text");

  Expect(rendered(kGrounding) == Bytes(kGrounding),
         "a grounding marker is text by default");
  Expect(grounded(kGrounding, nullptr, 0) == std::vector<int>{kGroundingId},
         "a grounding marker is a control token when asked");
  const ds41_text_span request{0, kGrounding.size()};
  Expect(grounded(kGrounding, &request, 1) == Bytes(kGrounding),
         "a grounding marker inside request text stays text");
  const std::string_view polygon = "<｜polygon｜>";
  Expect(grounded(polygon, nullptr, 0) == Bytes(polygon),
         "a grounding marker missing from the vocabulary stays text");

  const auto check_control_ids = [&](const char* prompt_path,
                                     const char* id_path, const char* release,
                                     std::size_t want_cases, auto&& tokenize) {
    std::ifstream prompts(gufo::testing::SourcePath(prompt_path),
                          std::ios::binary);
    std::ifstream ids(gufo::testing::SourcePath(id_path), std::ios::binary);
    Expect(prompts && ids, std::string(release) + ": the fixtures open");
    if (!prompts || !ids)
      return;
    const auto prompt_doc = gufo::json::parse(
        std::string{std::istreambuf_iterator<char>(prompts), {}});
    const auto id_doc =
        gufo::json::parse(std::string{std::istreambuf_iterator<char>(ids), {}});
    const auto is_control_id = [](int id) {
      return id < kByteBase || id >= 128000;
    };
    std::size_t cases = 0;
    for (const auto& golden : prompt_doc.find("cases")->items()) {
      const std::string name =
          std::string(release) + " " + golden.member_str("name");
      const std::string prompt = golden.member_str("expected");
      const auto* official =
          id_doc.find("control_ids")->find(golden.member_str("name"));
      if (official == nullptr) {
        Expect(false, name + ": has official control ids");
        continue;
      }
      std::vector<int> want;
      for (const auto& id : official->items())
        want.push_back(static_cast<int>(id.as_size()));
      std::vector<int> got;
      for (const int id : tokenize(prompt, golden))
        if (is_control_id(id))
          got.push_back(id);
      Expect(got == want, name + ": control tokens match the official ids");
      ++cases;
    }
    Expect(cases == want_cases,
           std::string(release) + ": every fixture case was compared");
  };
  check_control_ids(
      GUFO_DS41_CHAT_GOLDENS_1017, GUFO_DS41_CONTROL_IDS, "1017", 15,
      [&](const std::string& prompt, const auto&) { return rendered(prompt); });
  check_control_ids(GUFO_DS41_CHAT_GOLDENS_1214, GUFO_DS41_CONTROL_IDS_1214,
                    "1214", 23,
                    [&](const std::string& prompt, const auto& golden) {
                      const auto request = RequestSpans(golden, prompt.size());
                      return grounded_in(full_vocab.vocab, prompt,
                                         request.data(), request.size());
                    });

  if (failures != 0)
    return 1;
  std::printf("tokenizer: ok\n");
  return 0;
}

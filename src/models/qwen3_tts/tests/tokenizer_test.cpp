#include "src/models/qwen3_tts/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "tests/support/model_path.hpp"

namespace {

constexpr std::string_view kText =
    "The boy who lived. Mr. and Mrs. Dursley, of number four, Privet Drive, "
    "were proud to say that they were perfectly normal, thank you very much. "
    "They were the last people you'd expect to be involved in anything strange "
    "or mysterious, because they just didn't hold with such nonsense.";

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL qwen3_tts_tokenizer_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

}  // namespace

int main(int argc, char** argv) {
  // Needs no model. Unspaced text still starts early: a cut before
  // punctuation that follows a letter.
  Check(gufo::models::qwen3_tts::StableTextPrefix("\u4f60\u597d\uff0c\u4e16") ==
            6,
        "CJK punctuation does not start a stable piece");
  Check(gufo::models::qwen3_tts::StableTextPrefix("hello") == 0 &&
            gufo::models::qwen3_tts::StableTextPrefix("hi there") == 2 &&
            gufo::models::qwen3_tts::StableTextPrefix("hi\nthere") == 2 &&
            gufo::models::qwen3_tts::StableTextPrefix("hi.\nthere") == 0,
        "stable prefix cuts only where no pre-token spans the cut");
  const std::filesystem::path model_root =
      argc > 1 ? std::filesystem::path(argv[1])
               : gufo::testing::ModelPath("qwen3-tts", "QWEN3_TTS_MODEL_ROOT");
  if (!std::filesystem::is_regular_file(model_root / "vocab.json")) {
    std::cerr
        << "SKIP qwen3_tts_tokenizer_test: external model is unavailable\n";
    return 77;
  }

  gufo::models::qwen3_tts::Tokenizer tokenizer;
  std::string error;
  Check(
      gufo::models::qwen3_tts::Tokenizer::Load(model_root, &tokenizer, &error),
      error);
  std::vector<std::uint32_t> ids;
  Check(tokenizer.EncodeAssistantPrompt(kText, &ids, &error), error);
  const std::vector<std::uint32_t> expected = {
      151644, 77091, 198,   785,   8171,   879,   12163,  13,    4392,
      13,     323,   17618, 13,    422,    1723,  3179,   11,    315,
      1372,   3040,  11,    15438, 295,    16150, 11,     1033,  12409,
      311,    1977,  429,   807,   1033,   13942, 4622,   11,    9702,
      498,    1602,  1753,  13,    2379,   1033,  279,    1537,  1251,
      498,    4172,  1720,  311,   387,    6398,  304,    4113,  14888,
      476,    25382, 11,    1576,  807,    1101,  3207,   944,   3331,
      448,    1741,  40802, 13,    151645, 198,   151644, 77091, 198,
  };
  Check(ids == expected, "assistant prompt differs from official tokenizer");

  // Live text: pieces cut at StableTextPrefix, the first encoded inside the
  // assistant prompt and the rest alone (as the runtime does), must give the
  // prompt of the whole text wherever the arriving chunks split it.
  constexpr std::array<std::string_view, 19> kLive = {
      kText,
      "Wait.\n\nThen go.\r\nNow: 3.14, $5.00 -- done!\n",
      "Tabs\tand  double  spaces,\t\tand trailing   ",
      "  leading spaces and it's, we'll, they'd",
      "\n\nleading line breaks, as LLM output often starts",
      "Hello\u2014world \u2014 em\u2014dashes...?! (quoted) \"yes\"",
      "\u4f60\u597d\uff0c\u4e16\u754c\u3002\u6211\u4eec\u8d70\u5427\uff01"
      "\u597d",
      "Qwen3 TTS \u662f\u4e00\u4e2a\u6a21\u578b\uff0c\u5f88\u597d\u3002"
      "\u300c\u5f15\u7528\u300d\u7ee7\u7eed",
      "Caf\u00e9 vs cafe\u0301\uff0c and \u00a0nbsp \u3000ideographic",
      "a\u3000  b\u3000\u3000 c",
      "emoji \U0001F600 then words",
      "x",
      "a\n b\n\tc. d!\n\ne",
      "\u4f60\u597d\n\u4e16\u754c\r\n42\n\n7\u3002x\n",
      "\u0928\u092e\u0938\u094d\u0924\u0947\n\u0915\u0948\u0938\u0947",
      "\u00b2\nx \u2163\ny",
      "Numbers 12345 and 1,000,000 and 0.5",
      "ends with punctuation.\n",
      "\u0928\u092e\u0938\u094d\u0924\u0947\u0964 \u0915\u0948\u0938\u0947",
  };
  std::size_t live_cases = 0;
  for (const std::string_view text : kLive) {
    std::vector<std::uint32_t> whole;
    Check(tokenizer.EncodeAssistantPrompt(text, &whole, &error), error);
    const auto check_pieces = [&](const std::vector<std::size_t>& cuts) {
      std::string pending;
      std::vector<std::string> pieces;
      std::size_t begin = 0;
      for (const std::size_t cut : cuts) {
        pending.append(text.substr(begin, cut - begin));
        const std::size_t stable =
            gufo::models::qwen3_tts::StableTextPrefix(pending);
        if (stable != 0) {
          pieces.push_back(pending.substr(0, stable));
          pending.erase(0, stable);
        }
        begin = cut;
      }
      pending.append(text.substr(begin));
      pieces.push_back(pending);
      std::vector<std::uint32_t> got;
      Check(tokenizer.EncodeAssistantPrompt(pieces.front(), &got, &error),
            error);
      std::vector<std::uint32_t> rest;
      for (std::size_t piece = 1; piece < pieces.size(); ++piece) {
        if (pieces[piece].empty()) {
          continue;
        }
        std::vector<std::uint32_t> ids;
        Check(tokenizer.Encode(pieces[piece], &ids, &error), error);
        rest.insert(rest.end(), ids.begin(), ids.end());
      }
      got.insert(got.end() - 5, rest.begin(), rest.end());
      Check(got == whole, "live tokens differ for: " + std::string(text));
      ++live_cases;
    };
    for (std::size_t cut = 0; cut <= text.size(); ++cut) {
      check_pieces({cut});
    }
    std::vector<std::size_t> bytes;
    for (std::size_t cut = 1; cut < text.size(); ++cut) {
      bytes.push_back(cut);
    }
    check_pieces(bytes);
  }
  std::cout << "PASS qwen3_tts_tokenizer_test live_cases=" << live_cases
            << '\n';
  std::cout << "PASS qwen3_tts_tokenizer_test tokens=" << ids.size() << '\n';
  return 0;
}

#include "src/models/qwen3_tts/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_tts/text_stream.hpp"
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

  // Live text: tokenizing pieces as they arrive must give the IDs of the
  // whole text, wherever the pieces split it, and the text must sit between
  // the empty assistant prompt's first three and last five tokens.
  constexpr std::array<std::string_view, 12> kLive = {
      kText,
      "Wait.\n\nThen go.\r\nNow: 3.14, $5.00 -- done!\n",
      "Tabs\tand  double  spaces,\t\tand trailing   ",
      "  leading spaces and it's, we'll, they'd",
      "Hello\u2014world \u2014 em\u2014dashes...?! (quoted) \"yes\"",
      "\u4f60\u597d\uff0c\u4e16\u754c\u3002 \u6211\u4eec\u8d70\u5427\uff01",
      "Caf\u00e9 vs cafe\u0301 and \u00a0nbsp \u3000ideographic",
      "emoji \U0001F600 then words",
      "x",
      "a\n b\n\tc. d!\n\ne",
      "Numbers 12345 and 1,000,000 and 0.5",
      "ends with punctuation.\n",
  };
  std::vector<std::uint32_t> frame;
  Check(tokenizer.EncodeAssistantPrompt("", &frame, &error), error);
  Check(frame.size() == 8, "empty assistant prompt has 8 tokens");
  std::size_t live_cases = 0;
  for (const std::string_view text : kLive) {
    std::vector<std::uint32_t> whole;
    Check(tokenizer.Encode(text, &whole, &error), error);
    std::vector<std::uint32_t> wrapped(frame.begin(), frame.begin() + 3);
    wrapped.insert(wrapped.end(), whole.begin(), whole.end());
    wrapped.insert(wrapped.end(), frame.end() - 5, frame.end());
    std::vector<std::uint32_t> prompt;
    Check(tokenizer.EncodeAssistantPrompt(text, &prompt, &error), error);
    Check(prompt == wrapped,
          "assistant prompt wraps the text tokens: " + std::string(text));
    const auto check_pieces = [&](const std::vector<std::size_t>& cuts) {
      gufo::models::qwen3_tts::IncrementalTextTokenizer live(tokenizer);
      std::vector<std::uint32_t> got;
      std::size_t begin = 0;
      for (const std::size_t cut : cuts) {
        live.Append(text.substr(begin, cut - begin));
        Check(live.Drain(false, &got, &error), error);
        begin = cut;
      }
      live.Append(text.substr(begin));
      Check(live.Drain(true, &got, &error), error);
      Check(got == whole && live.empty(),
            "live tokens differ for: " + std::string(text));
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

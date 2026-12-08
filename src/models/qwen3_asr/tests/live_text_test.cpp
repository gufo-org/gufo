#include "src/models/qwen3_asr/live_text.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace qwen3_asr = gufo::models::qwen3_asr;

namespace {

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_asr_live_text_test: " << message << '\n';
    std::exit(1);
  }
}

void CheckLiveText() {
  using qwen3_asr::LiveFinalSuffix;
  using qwen3_asr::StableLivePrefix;
  // Agreement stops before the word touching the audio frontier.
  Check(StableLivePrefix("Hi there frie", "Hi there friend") == "Hi there",
        "stable prefix ends at the last agreed word");
  Check(StableLivePrefix("Hel", "Hello").empty(),
        "one unfinished ASCII word is held back");
  // Each case joins `sent + suffix` and must not revise or repeat a word.
  const struct {
    std::string_view sent;
    std::string_view final_text;
    std::string_view joined;
  } cases[] = {
      {"", "Hello there", "Hello there"},
      {"Hello", "Hello there", "Hello there"},
      {"Uh huh. Oh", "Uh huh. Oh yeah, yeah.", "Uh huh. Oh yeah, yeah."},
      // The first word is revised.
      {"Hi", "Hey there", "Hi there"},
      {"Hi there", "Hey there friend", "Hi there friend"},
      // A later word is revised; "in" must not match inside "listening".
      {"listening to him, but in", "listening to him, but and his solo",
       "listening to him, but in his solo"},
      // Text without spaces advances by characters, never inside one.
      {"\u7b2c1\u4e2a", "\u7b2c\u4e00\u4e2a\u4eba", "\u7b2c1\u4e2a\u4eba"},
      // The final text resumes after as many characters as were sent, even
      // when a revision inserted one: two sent, so 2 of the final's 4 follow.
      {"\u4f60\u597d", "\u4f60\u4eec\u597d\u554a", "\u4f60\u597d\u597d\u554a"},
      // A CJK run after a space counts by characters too.
      {"Python \u662f\u4e00\u79cd", "Python \u662f\u4e00\u95e8\u7f16\u7a0b",
       "Python \u662f\u4e00\u79cd\u7f16\u7a0b"},
      // Hangul is written with spaces: whole words, not syllables.
      {"\uc800\ub294 \ud559\uc0dd\uc785\ub2c8\ub2e4",
       "\uc800\ub294 \ud559\uc0dd\uc774\uc57c \uadf8\ub9ac\uace0",
       "\uc800\ub294 \ud559\uc0dd\uc785\ub2c8\ub2e4 \uadf8\ub9ac\uace0"},
      // Accented Latin words stay whole words.
      {"caf\u00e9 ol", "cafe olive oil", "caf\u00e9 ol oil"},
      // Plane-2 CJK Extension B counts per character, while Plane-1 non-CJK
      // symbols stay grouped with their word.
      {"\U00020000\U00020001", "\U00020000\U00020002\U00020003",
       "\U00020000\U00020001\U00020003"},
      {"go\U0001F600", "run\U0001F600 fast", "go\U0001F600 fast"},
      // The final text is shorter than what was sent.
      {"Hello there", "Hello", "Hello there"},
  };
  for (const auto& test : cases) {
    const std::string joined =
        std::string(test.sent) + LiveFinalSuffix(test.sent, test.final_text);
    Check(joined == test.joined,
          "live suffix of \"" + std::string(test.sent) + "\" then \"" +
              std::string(test.final_text) + "\" joins as \"" + joined + "\"");
  }
}

}  // namespace

int main() {
  CheckLiveText();
  std::cout << "PASS qwen3_asr_live_text_test\n";
  return 0;
}

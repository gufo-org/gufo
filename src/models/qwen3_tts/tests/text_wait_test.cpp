// CPU contracts of the limits on how long a live utterance keeps its batch
// slot while it waits for text. Time is made up here, so nothing sleeps.
#include "src/models/qwen3_tts/text_wait.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using gufo::models::qwen3_tts::TextWait;
using namespace std::chrono_literals;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_tts_text_wait_test: " << message << '\n';
    std::exit(1);
  }
}

/// A slot and its clock, starting well after the clock's epoch.
struct Slot {
  TextWait wait;
  TextWait::Clock::time_point now{std::chrono::hours(100)};
  TextWait::Clock::time_point text_seen{};

  [[nodiscard]] std::string Error() { return wait.Count(now, text_seen); }

  /// Waits for `gap`, then gets text. Returns the error just before it.
  std::string WaitForText(TextWait::Clock::duration gap) {
    wait.Begin(now);
    now += gap;
    std::string error = Error();
    text_seen = now;
    return error;
  }
};

const std::string kTotalError =
    "Qwen3-TTS waited 10 minutes in total for text input";

void TestOneWaitStallsAfterTenSeconds() {
  Slot slot;
  slot.wait.Begin(slot.now);
  slot.now += 10s - 1ns;
  Check(slot.Error().empty(), "a wait below 10 s goes on");
  slot.now += 1ns;
  Check(slot.Error() == TextWait::kStalledError, "a wait of 10 s stalls");
  // Part of a word arrived: the slot still waits, but is not stalled.
  slot.text_seen = slot.now;
  Check(slot.Error().empty(), "part of a word restarts the stall timeout");
  slot.now += 10s;
  Check(slot.Error() == TextWait::kStalledError, "and it stalls again");
}

void TestSlowClientReachesTheTotalLimit() {
  // A word every nine seconds never stalls.
  Slot slot;
  int words = 0;
  std::string error;
  while ((error = slot.WaitForText(9s)).empty()) {
    ++words;
    Check(words < 1000, "a slow client must reach the total limit");
  }
  Check(error == kTotalError, "a slow client fails with the total limit");
  Check(words == 66, "600 s hold 66 whole waits of 9 s");
}

void TestTotalLimitIsExact() {
  Slot slot;
  for (int i = 0; i < 66; ++i) {
    Check(slot.WaitForText(9s).empty(), "waits below the total go on");
  }
  slot.wait.Begin(slot.now);
  slot.now += 6s - 1ns;
  Check(slot.Error().empty(), "just below 600 s goes on");
  slot.now += 1ns;
  Check(slot.Error() == kTotalError, "600 s in total fails");
}

void TestLettersOfOneWordCountInTotal() {
  // One wait whose text keeps arriving without completing a token.
  Slot slot;
  slot.wait.Begin(slot.now);
  for (int i = 0; i < 119; ++i) {
    slot.now += 5s;
    Check(slot.Error().empty(), "a word that arrives slowly goes on");
    slot.text_seen = slot.now;
  }
  slot.now += 5s;
  Check(slot.Error() == kTotalError, "one long wait reaches the total");
}

void TestPollingDoesNotChangeTheTotal() {
  // The runner looks for text every few milliseconds during a wait.
  Slot slot;
  int looks = 0;
  slot.wait.Begin(slot.now);
  while (slot.Error().empty()) {
    slot.now += 5ms;
    slot.text_seen = slot.now;
    Check(++looks <= 120000, "600 s are 120000 looks of 5 ms");
  }
  Check(looks == 120000, "looking often does not count a wait twice");
}

void TestSpeakingDoesNotCount() {
  Slot slot;
  for (int i = 0; i < 1000; ++i) {
    Check(slot.WaitForText(200ms).empty(), "short waits go on");
    slot.now += 1h;  // The slot speaks.
  }
}

void TestNormalClientsStayBelow() {
  // Five tokens per second for the 1700 tokens of the longest utterance, with
  // 25 pauses of almost the stall timeout.
  Slot model;
  for (int token = 1; token <= 1700; ++token) {
    Check(model.WaitForText(token % 68 == 0 ? 9900ms : 200ms).empty(),
          "a slow language model with pauses never reaches the limit");
  }
  // A language model with three tokens per second and the same text.
  Slot slow;
  for (int token = 1; token <= 1700; ++token) {
    Check(slow.WaitForText(333ms).empty(), "three tokens per second go on");
  }
  // A person who types a token per second for more than nine minutes.
  Slot typist;
  for (int token = 1; token <= 590; ++token) {
    Check(typist.WaitForText(1s).empty(), "live typing goes on");
  }
}

}  // namespace

int main() {
  TestOneWaitStallsAfterTenSeconds();
  TestSlowClientReachesTheTotalLimit();
  TestTotalLimitIsExact();
  TestLettersOfOneWordCountInTotal();
  TestPollingDoesNotChangeTheTotal();
  TestSpeakingDoesNotCount();
  TestNormalClientsStayBelow();
  return 0;
}

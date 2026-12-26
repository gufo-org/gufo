// CPU contracts of when a stream sends its next chunk. Time is made up here,
// so nothing sleeps.
#include "src/models/qwen3_tts/stream_chunks.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using gufo::models::qwen3_tts::kFrameAudio;
using gufo::models::qwen3_tts::NextStreamChunkFrames;
using gufo::models::qwen3_tts::SendsChunkEarly;
using namespace std::chrono_literals;
using Time = std::chrono::nanoseconds;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_tts_stream_chunks_test: " << message << '\n';
    std::exit(1);
  }
}

struct Playback {
  Time dry{};       // All silence after the stall.
  Time dry_late{};  // The part of it in the second half.
  std::size_t chunks{};
};

/// `voices` streams of 200 frames. A frame of all takes `step`, each chunk
/// `chunk` more, and the GPU stalls for `stall` once, after five frames.
Playback Play(std::size_t voices, Time step, Time chunk, Time stall) {
  struct Voice {
    std::size_t emitted{};
    Time audio_end{};
  };
  constexpr std::size_t kFrames = 200;
  std::vector<Voice> all(voices);
  const Time frame_time = step + (chunk * voices);
  Playback result;
  Time now{};
  for (std::size_t frame = 1; frame <= kFrames; ++frame) {
    now += step + (frame == 5 ? stall : Time{});
    for (Voice& voice : all) {
      const std::size_t pending = frame - voice.emitted;
      if (pending < NextStreamChunkFrames(voice.emitted) &&
          !SendsChunkEarly(voice.emitted, voice.audio_end - now, frame_time)) {
        continue;
      }
      now += chunk;
      if (voice.emitted != 0 && now > voice.audio_end) {
        result.dry += now - voice.audio_end;
        if (frame > kFrames / 2) {
          result.dry_late += now - voice.audio_end;
        }
      }
      voice.audio_end =
          std::max(voice.audio_end, now) + (pending * kFrameAudio);
      voice.emitted = frame;
      ++result.chunks;
    }
  }
  return result;
}

void TestChunkGrowth() {
  std::vector<std::size_t> sizes;
  for (std::size_t emitted = 0; sizes.size() < 10; emitted += sizes.back()) {
    sizes.push_back(NextStreamChunkFrames(emitted));
  }
  Check(sizes == std::vector<std::size_t>{1, 1, 2, 3, 4, 6, 9, 14, 16, 16},
        "chunks do not grow as documented");
}

void TestEarlyChunks() {
  Check(!SendsChunkEarly(0, -1s, 20ms), "the first chunk was sent early");
  Check(SendsChunkEarly(4, 20ms, 20ms), "a stream about to run dry waited");
  Check(!SendsChunkEarly(4, 200ms, 20ms), "a stream with audio left hurried");
  // One voice that ran dry once, where single frames keep up.
  Check(SendsChunkEarly(4, -500ms, 20ms), "a late stream waited");
  Check(!SendsChunkEarly(4, -500ms, 92ms) && !SendsChunkEarly(4, 20ms, 92ms),
        "single frames were sent although they cannot keep up");
  // The limit is the audio of a frame, for one with little left and a late one.
  for (const Time left : {Time{20ms}, Time{-500ms}}) {
    Check(SendsChunkEarly(4, left, kFrameAudio - 1ns),
          "a stream waited although single frames just keep up");
    Check(!SendsChunkEarly(4, left, kFrameAudio),
          "single frames were sent although they gain nothing");
  }
}

void TestLateStreamsCatchUp() {
  // Four voices beside a text model: 45 ms a frame, 12 ms a chunk. Single
  // frames take 93 ms for 80 ms of audio.
  const Playback four = Play(4, 45ms, 12ms, 500ms);
  Check(four.dry_late == Time{}, "late streams never caught up");
  Check(four.chunks < 4 * 40, "late streams kept sending short chunks");
  // One voice sends its frames early after a stall and is late only once.
  const Playback one = Play(1, 18ms, 5ms, 500ms);
  Check(one.dry > Time{} && one.dry < 500ms, "a stall cost more than it took");
  Check(one.dry_late == Time{}, "one voice stayed late");
}

}  // namespace

int main() {
  TestChunkGrowth();
  TestEarlyChunks();
  TestLateStreamsCatchUp();
  return 0;
}

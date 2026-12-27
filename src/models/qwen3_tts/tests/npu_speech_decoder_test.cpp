// The codec decoder of `--npu` against the GPU's on codes of the GPU's speech
// encoder, and its samples when they come in pieces, in several slots or after
// a reference against those of one call. Skips (77) without the model or the
// GPU. Usage: qwen3_tts_npu_speech_decoder_hip_test <wav> [Base model dir]; the
// model defaults to $QWEN3_TTS_BASE_MODEL, else $GUFO_MODELS_DIR/qwen3-tts.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_encoder_runtime.hpp"
#include "src/models/qwen3_tts/npu/speech_decoder_npu.hpp"
#include "tests/support/model_path.hpp"

namespace tts = gufo::models::qwen3_tts;

int main(int argc, char** argv) {
  const std::string model =
      argc > 2 ? std::string(argv[2])
               : gufo::testing::ModelPath("qwen3-tts", "QWEN3_TTS_BASE_MODEL")
                     .string();
  if (argc < 2 || model.empty()) {
    std::printf("SKIP: set GUFO_MODELS_DIR or QWEN3_TTS_BASE_MODEL\n");
    return 77;
  }
  std::ifstream in(argv[1], std::ios::binary);
  const std::vector<char> raw((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
  tts::AudioBuffer audio;
  std::string error;
  if (raw.empty() ||
      !tts::DecodeWav(std::as_bytes(std::span(raw)), &audio, &error)) {
    std::printf("SKIP: no recording (%s)\n", error.c_str());
    return 77;
  }
  tts::hip::SpeechEncoderOutput encoded;
  tts::hip::SpeechDecoderOutput expected, whole;
  {
    auto encoder = tts::hip::SpeechEncoderHipRuntime::Create(model, &error);
    auto gpu = tts::hip::SpeechDecoderHipRuntime::Create(model, &error);
    if (!encoder || !gpu || !encoder->Encode(audio, &encoded, &error)) {
      std::printf("SKIP: %s\n", error.c_str());
      return 77;
    }
    if (!gpu->Decode(encoded.codes, encoded.codes.size() / 16, &expected,
                     nullptr, &error)) {
      std::printf("FAIL: %s\n", error.c_str());
      return 1;
    }
  }
  const std::span<const std::uint32_t> codes = encoded.codes;
  const std::size_t frames = codes.size() / 16;
  auto npu = tts::npu::SpeechDecoderNpuRuntime::Create(model, &error);
  if (!npu) {
    std::printf("SKIP: %s\n", error.c_str());
    return 77;
  }
  if (!npu->Decode(codes, frames, &whole, nullptr, &error) ||
      whole.samples.size() != expected.samples.size()) {
    std::printf("FAIL: %s\n", error.c_str());
    return 1;
  }
  double noise = 0, power = 0;
  for (std::size_t i = 0; i < whole.samples.size(); ++i) {
    noise += std::pow(double(whole.samples[i]) - expected.samples[i], 2);
    power += std::pow(double(expected.samples[i]), 2);
  }
  const double snr = 10 * std::log10(power / noise);
  std::printf("%zu frames, %.1f dB from the GPU's\n", frames, snr);
  int failures = !(snr > 30);

  if (npu->overlaps_talker()) {
    // Six slots, more than one team of threads, with other codes each; the
    // first are those from above, some frames at a time.
    constexpr std::size_t kSlots = 6;
    std::vector<std::vector<std::uint32_t>> streams;
    std::vector<std::vector<float>> alone(kSlots), pieces(kSlots);
    for (std::size_t s = 0; s < kSlots; ++s) {
      auto& stream = streams.emplace_back(codes.begin(), codes.end());
      std::ranges::rotate(stream, stream.begin() + std::ptrdiff_t(16 * s));
      tts::hip::SpeechDecoderOutput out;
      failures += !npu->Decode(stream, frames, &out, nullptr, &error);
      alone[s] = std::move(out.samples);
    }
    failures += alone[0] != whole.samples;
    for (std::size_t at = 0; at < frames;) {
      const std::size_t end = std::min(frames, at + 1 + at % 7);
      for (std::size_t s = 0; s < kSlots; ++s) {
        tts::hip::SpeechDecoderOutput out;
        failures += !npu->DecodeIncrementalSlot(
            s, std::span(streams[s]).first(16 * end), end, at, &out, &error);
        pieces[s].insert(pieces[s].end(), out.samples.begin(),
                         out.samples.end());
      }
      at = end;
    }
    if (pieces != alone) {
      std::printf("FAIL: pieces of a stream differ from the whole\n");
      ++failures;
    }
    // A reference's frames give no samples, now or when it is known. The
    // decoder starts anew every 300 frames, with 25 of them as context.
    std::vector<std::uint32_t> speech;
    while (speech.size() < std::size_t(340 * 16))
      speech.insert(speech.end(), codes.begin(), codes.end());
    speech.resize(340 * 16);
    failures += !npu->Decode(speech, 340, &whole, nullptr, &error);
    for (const std::size_t reference : {5, 62, 280, 300, 309, 5, 309}) {
      tts::hip::SpeechDecoderOutput out, rest;
      npu->PrepareReference(std::span(speech).first(16 * reference));
      failures += !npu->DecodeAfterReferenceSlot(
          1, std::span(speech).first(16 * (reference + 3)), reference + 3,
          reference, &out, &error);
      failures += !npu->DecodeIncrementalSlot(1, speech, 340, reference + 3,
                                              &rest, &error);
      out.samples.insert(out.samples.end(), rest.samples.begin(),
                         rest.samples.end());
      if (!std::ranges::equal(out.samples, std::span<const float>(whole.samples)
                                               .subspan(reference * 1920))) {
        std::printf("FAIL: samples after %zu frames of a reference differ\n",
                    reference);
        ++failures;
      }
    }
  }
  std::printf("%s %s\n", failures ? "FAIL" : "PASS", error.c_str());
  return failures != 0;
}

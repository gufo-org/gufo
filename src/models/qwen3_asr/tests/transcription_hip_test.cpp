#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/source_path.hpp"

namespace {

namespace qwen3_asr = gufo::models::qwen3_asr;
namespace qwen3_asr_hip = gufo::models::qwen3_asr::hip;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL qwen3_asr_transcription_hip_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

std::vector<std::byte> ReadBytes(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    Fail("cannot open " + path.string());
  }
  std::vector<char> chars((std::istreambuf_iterator<char>(input)),
                          std::istreambuf_iterator<char>());
  std::vector<std::byte> result(chars.size());
  for (std::size_t index = 0; index < chars.size(); ++index) {
    result[index] =
        static_cast<std::byte>(static_cast<unsigned char>(chars[index]));
  }
  return result;
}

}  // namespace

int main() {
  const std::filesystem::path model_root =
      gufo::testing::ModelPath("qwen3-asr", "QWEN3_ASR_MODEL_ROOT");
  if (model_root.empty()) {
    std::cerr << "SKIP qwen3_asr_transcription_hip_test: no model given\n";
    return 77;
  }
  Check(std::filesystem::is_regular_file(model_root / "config.json"),
        "no config.json in " + model_root.string());

  const std::vector<std::byte> wav =
      ReadBytes(gufo::testing::SourcePath(GUFO_QWEN3_ASR_RECORDING));
  std::string error;
  auto runtime = qwen3_asr_hip::TranscriptionHipRuntime::Create(
      model_root.string(), 512U, &error);
  Check(runtime != nullptr, error);
  qwen3_asr::TranscriptionResult result;
  Check(runtime->Transcribe(
            qwen3_asr::TranscriptionRequest{
                .wav = wav,
                .context = {},
                .language = std::nullopt,
                .max_new_tokens = 128,
            },
            {}, &result, &error),
        error);
  constexpr std::string_view kExpected =
      "It is said with truth that every building is constructed stone by "
      "stone, and the same may be said of knowledge. Extract.";
  Check(result.language == "English", "language must match official output");
  Check(result.text == kExpected, "transcript must match official output");
  Check(result.generated_ids.size() == 29U,
        "generated token count must match official output");
  Check(result.audio_tokens == 130U && result.prompt_tokens == 145U,
        "audio and prompt shape must match official output");
  // Launches that stop at once change nothing but the time. When drafting gives
  // up, normal decoding produces the same text.
  const auto check_dispatch = [&](const qwen3_asr_hip::DraftDispatch& dispatch,
                                  bool gives_up) {
    const std::size_t stops = runtime->DraftStops();
    const std::size_t failures = runtime->DraftFailures();
    runtime->SetDraftDispatch(dispatch);
    qwen3_asr::TranscriptionResult stopped;
    Check(runtime->Transcribe({.wav = wav, .max_new_tokens = 128}, {}, &stopped,
                              &error),
          error);
    runtime->SetDraftDispatch({});
    Check(stopped.text == result.text &&
              stopped.generated_ids == result.generated_ids,
          "stopped drafting changes the transcript");
    Check(runtime->DraftStops() > stops, "no launch was stopped");
    Check(runtime->DraftFailures() - failures == (gives_up ? 1U : 0U),
          "a request gives up drafting at most once, and only at the limit");
  };
  check_dispatch({.workgroups = 160, .polls = 0, .max_launches = ~0U}, false);
  check_dispatch({.workgroups = 160, .polls = 0, .max_launches = 3}, true);
  qwen3_asr::AudioBuffer audio;
  Check(qwen3_asr::DecodeWav(wav, &audio, &error), error);
  const auto mono = qwen3_asr::ResampleMono16k(audio);
  std::vector<float> long_audio;
  for (int i = 0; i < 4; ++i) {
    long_audio.insert(long_audio.end(), mono.begin(), mono.end());
  }
  qwen3_asr::TranscriptionResult longer;
  std::string streamed;
  Check(runtime->Transcribe({.max_new_tokens = 128,
                             .pcm16k = long_audio,
                             .on_text =
                                 [&](std::string_view text) {
                                   Check(text.starts_with(streamed),
                                         "streamed transcript only appends");
                                   streamed = text;
                                   return true;
                                 }},
                            {}, &longer, &error),
        "long recording: " + error);
  Check(longer.chunks > 1 && streamed == longer.text &&
            longer.audio_samples == long_audio.size(),
        "long recording streams without exceeding the context");
  const auto chunks = qwen3_asr::SplitAudio(
      long_audio, qwen3_asr::AudioSamplesForTokenBudget(512 - 15 - 128));
  std::string expected_long;
  std::vector<std::uint32_t> expected_ids;
  for (const auto& chunk : chunks) {
    qwen3_asr::TranscriptionResult part;
    Check(runtime->Transcribe(
              {.max_new_tokens = 128,
               .pcm16k = std::span<const float>(long_audio)
                             .subspan(chunk.offset, chunk.samples)},
              {}, &part, &error),
          "independent chunk: " + error);
    expected_long += part.text;
    expected_ids.insert(expected_ids.end(), part.generated_ids.begin(),
                        part.generated_ids.end());
  }
  Check(longer.text == expected_long && longer.generated_ids == expected_ids,
        "long recording equals isolated chunk inference and merge");
  qwen3_asr::TranscriptionResult cancelled;
  int updates = 0;
  Check(!runtime->Transcribe(
            {.wav = wav,
             .max_new_tokens = 128,
             .on_text = [&](std::string_view) { return ++updates < 3; }},
            {}, &cancelled, &error) &&
            cancelled.generated_ids.empty() && updates == 3 &&
            cancelled.timings.queue_ms >= 0.0,
        "cancellation interrupts decode and returns no successful partial "
        "result");
  qwen3_asr::TranscriptionResult recovered;
  Check(runtime->Transcribe({.wav = wav, .max_new_tokens = 128}, {}, &recovered,
                            &error) &&
            recovered.generated_ids == result.generated_ids,
        "runtime remains reproducible after cancellation");
  const std::vector<std::byte> malformed(9, std::byte{'x'});
  qwen3_asr::TranscriptionResult rejected;
  qwen3_asr::TranscriptionResult failed;
  Check(!runtime->Transcribe({.wav = malformed, .max_new_tokens = 128}, {},
                             &rejected, &error) &&
            rejected.invalid_audio &&
            !runtime->Transcribe({.wav = wav, .max_new_tokens = 0}, {}, &failed,
                                 &error) &&
            !failed.invalid_audio,
        "only undecodable audio is reported as invalid audio");
  const auto concurrent = [&](std::string context) {
    qwen3_asr::TranscriptionResult output;
    std::string failure;
    Check(runtime->Transcribe(
              {.wav = wav, .context = context, .max_new_tokens = 128}, {},
              &output, &failure),
          "concurrent transcription: " + failure);
    return output;
  };
  auto first = std::async(std::launch::async, concurrent, "");
  auto second = std::async(std::launch::async, concurrent, "Names: Gufo.");
  const auto first_output = first.get();
  const auto second_output = second.get();
  Check(
      first_output.generated_ids == result.generated_ids &&
          second_output.generated_ids ==
              concurrent("Names: Gufo.").generated_ids,
      "concurrent frontend/chunk scheduling preserves independent transcripts");
  // Each call reports its gate waits, within its wall time; the two contend
  // for the one GPU turn, so one of them waits longer than a lone call.
  for (const auto* output :
       {static_cast<const qwen3_asr::TranscriptionResult*>(&result),
        &first_output, &second_output}) {
    Check(output->timings.queue_ms >= 0.0 &&
              output->timings.queue_ms <= output->timings.total_ms,
          "queue wait is reported and part of the total");
  }
  std::cout << "queue_ms lone " << result.timings.queue_ms << " concurrent "
            << first_output.timings.queue_ms << ' '
            << second_output.timings.queue_ms << '\n';
  Check(std::max(first_output.timings.queue_ms,
                 second_output.timings.queue_ms) > result.timings.queue_ms,
        "concurrent calls wait for the GPU turn");

  // 8-way concurrent batching must preserve bit-identical generated tokens.
  std::vector<std::future<qwen3_asr::TranscriptionResult>> batch_futures;
  batch_futures.reserve(8U);
  for (int i = 0; i < 8; ++i) {
    batch_futures.push_back(std::async(std::launch::async, concurrent,
                                       i % 2 == 0 ? "" : "Names: Gufo."));
  }
  const auto expected_ctx_ids = concurrent("Names: Gufo.").generated_ids;
  for (int i = 0; i < 8; ++i) {
    const auto out = batch_futures[i].get();
    Check(out.generated_ids ==
              (i % 2 == 0 ? result.generated_ids : expected_ctx_ids),
          "8-way concurrent batching must preserve exact token IDs");
  }
  Check(runtime->PeakDecodeBatchSize() > 1U,
        "8-way concurrent batching must execute batched decode steps (B > 1)");

  // Idle-release + mid-decode KV copy-on-growth parity: wait briefly so the
  // worker frees extra slots on idle, then run two concurrent requests. The
  // prompt for 15.5 s of audio, the 3 tokens that open a transcript and 32
  // tokens of headroom fit a 256-token extra slot, which grows to 512
  // mid-decode.
  {
    std::vector<float> growing(mono.begin(), mono.end());
    growing.insert(growing.end(), mono.begin(),
                   mono.begin() + 11 * qwen3_asr::kAudioSampleRate / 2);
    const auto transcribe = [&] {
      qwen3_asr::TranscriptionResult output;
      std::string failure;
      Check(runtime->Transcribe({.max_new_tokens = 128, .pcm16k = growing}, {},
                                &output, &failure),
            "growing transcription: " + failure);
      return output;
    };
    const auto lone = transcribe();
    std::cout << "growing prompt " << lone.prompt_tokens << " generated "
              << lone.generated_ids.size() << '\n';
    Check(lone.prompt_tokens + 3U + 32U <= 256U &&
              lone.prompt_tokens + lone.generated_ids.size() > 256U,
          "the request must cross 256 tokens while it decodes");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto g0 = std::async(std::launch::async, transcribe);
    auto g1 = std::async(std::launch::async, transcribe);
    const auto out0 = g0.get();
    const auto out1 = g1.get();
    Check(out0.generated_ids == lone.generated_ids &&
              out1.generated_ids == lone.generated_ids,
          "idle-release and mid-decode KV growth must preserve exact tokens");
  }

  // Native LiveTranscription with single-pass speculative prefix verification.
  Check(runtime->SupportsLiveTranscription(),
        "GPU runtime must support live transcription");
  auto live = runtime->CreateLiveTranscription(
      {.rate = qwen3_asr::kAudioSampleRate}, &error);
  Check(live != nullptr, "create live transcription: " + error);
  std::string live_concat;
  const auto on_live = [&](std::string_view delta) {
    live_concat += delta;
    return true;
  };
  constexpr std::size_t kLiveStep = qwen3_asr::kAudioSampleRate / 10U;
  for (std::size_t offset = 0U; offset < mono.size(); offset += kLiveStep) {
    const std::size_t count = std::min(kLiveStep, mono.size() - offset);
    Check(live->Push(std::span<const float>(mono.data() + offset, count),
                     on_live, &error),
          "live push: " + error);
  }
  Check(live->Finish(on_live, &error), "live finish: " + error);
  Check(live->text() == live_concat && !live->text().empty(),
        "live text must equal exact concatenation of emitted deltas");

  // A live stream ends with the text of a recording of the same audio:
  // pieces are cut where Transcribe cuts them, also when one push holds
  // several pieces, and a language reaches the stream (#1812).
  const auto stream = [&](std::span<const float> audio, std::size_t step,
                          std::optional<std::string> language) {
    auto session = runtime->CreateLiveTranscription(
        {.rate = qwen3_asr::kAudioSampleRate, .language = std::move(language)},
        &error);
    Check(session != nullptr, "create live transcription: " + error);
    std::string deltas;
    const auto append = [&](std::string_view delta) {
      deltas += delta;
      return true;
    };
    for (std::size_t offset = 0U; offset < audio.size(); offset += step) {
      Check(session->Push(
                audio.subspan(offset, std::min(step, audio.size() - offset)),
                append, &error),
            "live push: " + error);
    }
    Check(session->Finish(append, &error), "live finish: " + error);
    Check(session->text() == deltas, "live deltas concatenate to the text");
    return deltas;
  };
  const auto recording = [&](std::span<const float> audio,
                             std::optional<std::string> language) {
    qwen3_asr::TranscriptionResult output;
    Check(runtime->Transcribe({.language = std::move(language),
                               .max_new_tokens = 256,
                               .pcm16k = audio},
                              {}, &output, &error),
          "recording: " + error);
    return output;
  };
  const auto long_recording = recording(long_audio, std::nullopt);
  Check(long_recording.chunks > 1, "the long recording spans pieces");
  Check(stream(long_audio, kLiveStep, std::nullopt) == long_recording.text,
        "a streamed long recording ends with the recording's text");
  Check(stream(long_audio, long_audio.size(), std::nullopt) ==
            long_recording.text,
        "one push of several pieces ends with the recording's text");
  // Forcing another language than the speech changes the text, so a stream
  // that dropped the language would decode the English of `result`. Greedy
  // ties in the translation may still resolve differently than in the
  // recording, so only the language is checked.
  Check(recording(mono, "Spanish").text != result.text,
        "a forced language changes the text");
  Check(stream(mono, mono.size(), "es") != result.text,
        "a live stream decodes in the requested language");

  // Live max_new_tokens option limits each live piece's output budget.
  {
    auto capped = runtime->CreateLiveTranscription(
        {.rate = qwen3_asr::kAudioSampleRate, .max_new_tokens = 8U}, &error);
    Check(capped != nullptr, "create capped live transcription: " + error);
    Check(capped->Push(
              mono, [](std::string_view) { return true; }, &error) &&
              capped->Finish([](std::string_view) { return true; }, &error),
          "capped live stream runs cleanly: " + error);
    Check(!capped->text().empty() && capped->text().size() < result.text.size(),
          "live max_new_tokens must bound generated output");
  }

  // Live cancellation aborts promptly and leaves the runtime healthy.
  {
    std::atomic<bool> cancel_flag{true};
    auto cancelled_live = runtime->CreateLiveTranscription(
        {.rate = qwen3_asr::kAudioSampleRate,
         .is_cancelled = [&] { return cancel_flag.load(); }},
        &error);
    Check(cancelled_live != nullptr, "create cancellable live session");
    std::string cancel_error;
    Check(!cancelled_live->Push(
              mono, [](std::string_view) { return true; }, &cancel_error),
          "cancelled live session must abort Push");
    qwen3_asr::TranscriptionResult after_live_cancel;
    Check(runtime->Transcribe({.wav = wav, .max_new_tokens = 128}, {},
                              &after_live_cancel, &error) &&
              after_live_cancel.generated_ids == result.generated_ids,
          "runtime remains healthy after live cancellation");
  }

  // Open live sessions are bounded by kMaxLiveSessions and released on close.
  // Close the stream from the parity check first so the cap starts empty.
  live.reset();
  {
    std::vector<std::unique_ptr<gufo::ext::LiveTranscription>> sessions;
    sessions.reserve(qwen3_asr_hip::TranscriptionHipRuntime::kMaxLiveSessions);
    for (std::size_t i = 0U;
         i < qwen3_asr_hip::TranscriptionHipRuntime::kMaxLiveSessions; ++i) {
      auto session = runtime->CreateLiveTranscription(
          {.rate = qwen3_asr::kAudioSampleRate}, &error);
      Check(session != nullptr, "open live session within cap: " + error);
      sessions.push_back(std::move(session));
    }
    std::string cap_error;
    Check(runtime->CreateLiveTranscription(
              {.rate = qwen3_asr::kAudioSampleRate}, &cap_error) == nullptr,
          "opening beyond kMaxLiveSessions must fail");
    sessions.pop_back();
    auto reopened = runtime->CreateLiveTranscription(
        {.rate = qwen3_asr::kAudioSampleRate}, &error);
    Check(reopened != nullptr,
          "closing a live session must release its slot: " + error);
  }

  std::cout << "PASS qwen3_asr_transcription_hip_test"
            << " total_ms=" << result.timings.total_ms
            << " features_ms=" << result.timings.feature_extraction_ms
            << " audio_encoder_ms=" << result.timings.audio_encoder_ms
            << " text_decoder_ms=" << result.timings.text_decoder_ms
            << " transcript=\"" << result.text << "\"\n";
  return 0;
}

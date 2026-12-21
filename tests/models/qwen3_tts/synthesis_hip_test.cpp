#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <vector>

#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"
#include "tests/support/model_path.hpp"

int main(int argc, char** argv) {
  namespace tts = gufo::models::qwen3_tts;
  const std::string root =
      argc > 1 ? std::string(argv[1])
               : gufo::testing::ModelPath("qwen3-tts", "QWEN3_TTS_MODEL_ROOT")
                     .string();
  if (!std::filesystem::exists(root + "/model.safetensors"))
    return 77;
  const auto config = tts::LoadModelConfigFromPath(root);
  assert(config);
  std::string error;
  auto runtime = tts::hip::SynthesisHipRuntime::Create(root, 1024,
                                                       config->variant, &error);
  if (!runtime) {
    std::cerr << error << '\n';
    return 1;
  }
  tts::SynthesisRequest request{
      .text =
          "When the first light reaches the harbor, speak gently, with quiet "
          "confidence "
          "and a warm, resonant tone. The boats are still resting beside the "
          "old wooden "
          "pier, and the town is slowly waking to another bright morning. We "
          "will walk "
          "along the shore together and listen to the waves.",
      .language = "english",
      .instruct = "A warm adult voice with clear diction and calm confidence.",
      .max_new_tokens = 64};
  if (config->variant == tts::ModelVariant::kBase) {
    if (argc < 4)
      return 77;
    std::ifstream input(argv[2], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), {});
    assert(!bytes.empty());
    assert(tts::DecodeWav(std::as_bytes(std::span(bytes)),
                          &request.reference_audio, &error));
    // Exercise full ICL: reference codec frames must be consumed, not emitted.
    std::ifstream transcript(argv[3]);
    request.reference_text.assign(std::istreambuf_iterator<char>(transcript),
                                  {});
    assert(!request.reference_text.empty());
  }
  request.sampling.top_k = 20;
  request.sampling.top_p = .85F;
  request.sampling.temperature = .7F;
  request.sampling.predictor_top_k = 30;
  request.sampling.predictor_top_p = .9F;
  request.sampling.predictor_temperature = .8F;
  tts::SynthesisResult buffered, replay, streamed;
  const auto start = std::chrono::steady_clock::now();
  assert(runtime->Generate(request, {}, &buffered, &error));
  const auto buffered_end = std::chrono::steady_clock::now();
  assert(buffered.codes.size() / 16 > 38);
  assert(runtime->Generate(request, {}, &replay, &error));
  assert(buffered.codes == replay.codes && buffered.samples == replay.samples);
  std::vector<float> chunks;
  std::size_t callbacks = 0;
  double first_audio_ms = 0;
  const auto streaming_start = std::chrono::steady_clock::now();
  request.on_audio = [&](std::span<const float> audio) {
    if (callbacks++ == 0)
      first_audio_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - streaming_start)
                           .count();
    chunks.insert(chunks.end(), audio.begin(), audio.end());
    return true;
  };
  assert(runtime->Generate(request, {}, &streamed, &error));
  assert(callbacks > 1 && streamed.samples.empty());
  assert(streamed.codes == buffered.codes &&
         chunks.size() == buffered.samples.size());
  double total_error = 0, maximum_error = 0;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    const double difference =
        std::abs(static_cast<double>(chunks[i]) - buffered.samples[i]);
    total_error += difference;
    maximum_error = std::max(maximum_error, difference);
  }
  assert(total_error / chunks.size() < 1e-5 && maximum_error < 1e-4);
  assert(streamed.sample_count == chunks.size());
  request.on_audio = [](std::span<const float>) { return false; };
  assert(!runtime->Generate(request, {}, &streamed, &error));
  assert(streamed.codes.empty() && streamed.samples.empty());
  request.on_audio = {};
  // Reuse shorter prefixes before replaying the original request. Unused K/V
  // rows may contain another request's data, but causal attention must not read
  // them; this also exercises reuse after cancellation without cache clearing.
  auto shorter = request;
  shorter.text = "A different, shorter sentence.";
  shorter.max_new_tokens = 8;
  assert(runtime->Generate(shorter, {}, &streamed, &error));
  assert(!streamed.codes.empty());
  assert(runtime->Generate(request, {}, &replay, &error));
  assert(replay.codes == buffered.codes && replay.samples == buffered.samples);

  // Continuous-batching parity: run 8 diverse concurrent requests (mixed
  // texts, seeds, frame limits, buffered + streamed, with staggered arrival)
  // plus 1 mid-stream cancel (9 threads across 8 slots to exercise dynamic
  // admission and every GEMV batch size 1..8) and verify every surviving
  // request matches its standalone C=1 output bit-for-bit.
  constexpr std::size_t kBatchCount = 8;
  std::array<tts::SynthesisRequest, kBatchCount> batch_reqs{
      request, request, request, request, request, request, request, request};
  batch_reqs[0].sampling.seed = 42;
  batch_reqs[0].max_new_tokens = 24;
  batch_reqs[1].text =
      "Good morning from the valley, your service window is confirmed.";
  batch_reqs[1].sampling.seed = 101;
  batch_reqs[1].max_new_tokens = 18;
  batch_reqs[2].text =
      "Let me check our schedule right away for Friday afternoon.";
  batch_reqs[2].sampling.seed = 202;
  batch_reqs[2].max_new_tokens = 28;
  batch_reqs[3].text = "Thanks for calling, we will see you soon.";
  batch_reqs[3].sampling.seed = 303;
  batch_reqs[3].max_new_tokens = 14;
  batch_reqs[4].text =
      "The boats are still resting beside the old wooden pier.";
  batch_reqs[4].sampling.seed = 404;
  batch_reqs[4].max_new_tokens = 20;
  batch_reqs[5].text = "Speak gently, with quiet confidence and a warm tone.";
  batch_reqs[5].sampling.seed = 505;
  batch_reqs[5].max_new_tokens = 16;
  batch_reqs[6].text = "The town is slowly waking to another bright morning.";
  batch_reqs[6].sampling.seed = 606;
  batch_reqs[6].max_new_tokens = 22;
  batch_reqs[7].text = "We will walk along the shore and listen to the waves.";
  batch_reqs[7].sampling.seed = 707;
  batch_reqs[7].max_new_tokens = 15;

  std::array<tts::SynthesisResult, kBatchCount> c1_refs;
  for (std::size_t i = 0; i < kBatchCount; ++i) {
    assert(runtime->Generate(batch_reqs[i], {}, &c1_refs[i], &error));
    assert(!c1_refs[i].codes.empty() && !c1_refs[i].samples.empty());
  }

  std::array<tts::SynthesisResult, kBatchCount> c8_results;
  std::array<std::vector<float>, kBatchCount> c8_stream_pcm;
  std::array<std::string, kBatchCount> c8_errors;
  std::array<bool, kBatchCount> c8_ok{};
  // Requests 2 and 6 exercise concurrent streaming alongside buffered peers.
  for (const std::size_t stream_idx : {std::size_t{2}, std::size_t{6}}) {
    batch_reqs[stream_idx].on_audio =
        [&, stream_idx](std::span<const float> audio) {
          c8_stream_pcm[stream_idx].insert(c8_stream_pcm[stream_idx].end(),
                                           audio.begin(), audio.end());
          return true;
        };
  }
  tts::SynthesisRequest cancelled_req = request;
  cancelled_req.sampling.seed = 808;
  cancelled_req.max_new_tokens = 48;
  cancelled_req.on_audio = [](std::span<const float>) { return false; };
  tts::SynthesisResult cancelled_res;
  std::string cancelled_err;
  bool cancelled_ok = true;

  const auto c8_start = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  threads.reserve(kBatchCount + 1);
  for (std::size_t i = 0; i < kBatchCount; ++i) {
    threads.emplace_back([&, i] {
      if (i >= 5) {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
      }
      c8_ok[i] =
          runtime->Generate(batch_reqs[i], {}, &c8_results[i], &c8_errors[i]);
    });
  }
  threads.emplace_back([&] {
    cancelled_ok =
        runtime->Generate(cancelled_req, {}, &cancelled_res, &cancelled_err);
  });
  for (auto& t : threads) {
    t.join();
  }
  const double c8_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - c8_start)
                           .count();
  assert(!cancelled_ok && cancelled_res.codes.empty() &&
         cancelled_res.samples.empty());
  for (std::size_t i = 0; i < kBatchCount; ++i) {
    if (!c8_ok[i]) {
      std::cerr << "concurrent slot " << i << " failed: " << c8_errors[i]
                << '\n';
    }
    assert(c8_ok[i]);
    assert(c8_results[i].codes == c1_refs[i].codes);
    if (i == 2 || i == 6) {
      assert(c8_stream_pcm[i].size() == c1_refs[i].samples.size());
      double max_diff = 0.0;
      for (std::size_t s = 0; s < c8_stream_pcm[i].size(); ++s) {
        max_diff = std::max(max_diff,
                            std::abs(static_cast<double>(c8_stream_pcm[i][s]) -
                                     c1_refs[i].samples[s]));
      }
      assert(max_diff < 1e-4);
    } else {
      assert(c8_results[i].samples == c1_refs[i].samples);
    }
  }

  // A request cancelled while every slot is busy must end at once instead of
  // waiting for a slot. Its cancellation check runs only on its own thread.
  {
    std::array<tts::SynthesisResult, kBatchCount> busy_results;
    std::array<std::string, kBatchCount> busy_errors;
    std::array<tts::SynthesisRequest, kBatchCount> busy_reqs = batch_reqs;
    std::atomic<std::size_t> busy_done{0};
    std::vector<std::thread> busy;
    for (std::size_t i = 0; i < kBatchCount; ++i) {
      busy_reqs[i].on_audio = {};
      busy_reqs[i].max_new_tokens = 48;
      busy.emplace_back([&, i] {
        (void)runtime->Generate(busy_reqs[i], {}, &busy_results[i],
                                &busy_errors[i]);
        busy_done.fetch_add(1);
      });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::atomic<bool> cancel{false};
    std::atomic<bool> checked_elsewhere{false};
    tts::SynthesisResult queued_result;
    std::string queued_error;
    std::thread queued([&] {
      const auto owner = std::this_thread::get_id();
      const bool ok = runtime->Generate(
          request,
          [&, owner] {
            if (std::this_thread::get_id() != owner)
              checked_elsewhere = true;
            return cancel.load();
          },
          &queued_result, &queued_error);
      assert(!ok && queued_result.codes.empty());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    cancel = true;
    queued.join();
    const std::size_t finished_first = busy_done.load();
    for (auto& t : busy)
      t.join();
    if (finished_first != 0)
      std::cerr << "queued cancel waited for " << finished_first
                << " busy request(s)\n";
    assert(finished_first == 0);
    assert(!checked_elsewhere);
  }

  // After the worker returns to idle (freeing extra slots), verify that a
  // fresh concurrent burst re-allocates compact extra slots, grows slot 1's
  // KV cache mid-decode across its initial power-of-two capacity boundary,
  // and still matches a standalone C=1 reference bit-for-bit. Extra slots
  // start at the next power of two >= prompt + 32 tokens (135 -> 256 for the
  // Base fixture), so 64 frames never cross it; 192 frames do.
  {
    tts::SynthesisRequest grow_request = request;
    grow_request.max_new_tokens = 192;
    tts::SynthesisResult grow_reference;
    const bool grow_reference_ok =
        runtime->Generate(grow_request, {}, &grow_reference, &error);
    assert(grow_reference_ok);
    // Fails the test if sampling ends before the capacity boundary.
    assert(grow_reference.codes.size() / 16 > 121);
    std::array<tts::SynthesisResult, 2> grow_results;
    std::array<std::string, 2> grow_errors;
    std::array<bool, 2> grow_ok{};
    std::thread t0([&] {
      grow_ok[0] = runtime->Generate(grow_request, {}, &grow_results[0],
                                     &grow_errors[0]);
    });
    std::thread t1([&] {
      grow_ok[1] = runtime->Generate(grow_request, {}, &grow_results[1],
                                     &grow_errors[1]);
    });
    t0.join();
    t1.join();
    for (std::size_t i = 0; i < 2; ++i) {
      if (!grow_ok[i]) {
        std::cerr << "kv-growth slot " << i << " failed: " << grow_errors[i]
                  << '\n';
      }
      assert(grow_ok[i]);
      assert(grow_results[i].codes == grow_reference.codes);
      assert(grow_results[i].samples == grow_reference.samples);
    }
  }

  std::cout
      << "PASS synthesis replay/stream/cancel/batched-c8 frames="
      << buffered.codes.size() / 16 << " buffered_ms="
      << std::chrono::duration<double, std::milli>(buffered_end - start).count()
      << " first_audio_ms=" << first_audio_ms << " c8_ms=" << c8_ms
      << " stream_waveform_mae=" << total_error / chunks.size()
      << " max_error=" << maximum_error << '\n';
}

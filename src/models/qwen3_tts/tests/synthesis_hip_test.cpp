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
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/source_path.hpp"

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

  // Live text (dual-track). Audio must not depend on when the text arrives:
  // all at once, word by word with pauses, or in pieces that split words.
  // A request whose text stalls must not hold back a concurrent one, must
  // resume exactly where it stopped, and fails once it stalls too long.
  {
    using Clock = std::chrono::steady_clock;
    using gufo::ext::TtsTextInput;
    struct Piece {
      std::string text;
      std::chrono::milliseconds at;
    };
    // Serves `pieces`, each once its time has come, then the end.
    const auto feed = [](std::vector<Piece> pieces, bool end = true) {
      auto next = std::make_shared<std::size_t>(0);
      auto start = std::make_shared<Clock::time_point>();
      return [pieces = std::move(pieces), next, start, end](
                 std::string* chunk, std::chrono::milliseconds wait) {
        if (*start == Clock::time_point{})
          *start = Clock::now();
        if (*next == pieces.size()) {
          if (end)
            return TtsTextInput::kEnd;
          std::this_thread::sleep_for(wait);
          return TtsTextInput::kWaiting;
        }
        const auto due = *start + pieces[*next].at;
        if (Clock::now() < due) {
          std::this_thread::sleep_until(std::min(due, Clock::now() + wait));
          if (Clock::now() < due)
            return TtsTextInput::kWaiting;
        }
        *chunk = pieces[(*next)++].text;
        return TtsTextInput::kText;
      };
    };
    const std::string text =
        "Good afternoon. Your table for four is ready,\nand the chef "
        "recommends the soup -- it costs $4.50 today!";
    std::vector<Piece> words;
    std::size_t begin = 0;
    for (std::size_t i = 1; i <= text.size(); ++i) {
      if (i == text.size() || text[i] == ' ') {
        words.push_back({text.substr(begin, i - begin),
                         std::chrono::milliseconds(25 * words.size())});
        begin = i;
      }
    }
    std::vector<Piece> splits;
    for (std::size_t i = 0; i < text.size(); i += 7)
      splits.push_back({text.substr(i, 7), std::chrono::milliseconds(0)});

    tts::SynthesisRequest live = request;
    live.text.clear();
    live.max_new_tokens = 160;
    if (config->variant == tts::ModelVariant::kBase)
      live.speaker_embedding_only = true;
    const auto run = [&](std::vector<Piece> pieces, std::vector<float>* pcm,
                         tts::SynthesisResult* out, std::string* run_error,
                         bool end = true) {
      tts::SynthesisRequest r = live;
      r.next_text = feed(std::move(pieces), end);
      r.on_audio = [pcm](std::span<const float> audio) {
        pcm->insert(pcm->end(), audio.begin(), audio.end());
        return true;
      };
      return runtime->Generate(r, {}, out, run_error);
    };
    tts::SynthesisResult whole_result, word_result, split_result;
    std::vector<float> whole_pcm, word_pcm, split_pcm;
    assert(run({{text, std::chrono::milliseconds(0)}}, &whole_pcm,
               &whole_result, &error));
    assert(whole_result.codes.size() / 16 > 20);
    assert(run(words, &word_pcm, &word_result, &error));
    assert(run(splits, &split_pcm, &split_result, &error));
    assert(word_result.codes == whole_result.codes);
    assert(split_result.codes == whole_result.codes);
    assert(word_pcm == whole_pcm && split_pcm == whole_pcm);

    // Upstream greedy parity against official qwen_tts (022e286b) with
    // non_streaming_mode=False (see
    // src/models/qwen3_tts/tests/reference_contract.json "live_greedy"). "Yes."
    // encodes to 2 text tokens: text[0] ("Yes") in prefill, text[1] (".") on
    // step 1, tts_eos on step 2, and tts_pad from step 3 onward, so the first
    // 5-8 greedy frames cover every dual-track phase.
    {
      constexpr std::array<std::uint32_t, 5 * 16> kCustomVoiceCodes{
          1995, 1159, 355,  22,  1174, 1093, 625,  1814, 1058, 905,  1846, 1247,
          1677, 889,  812,  901, 279,  1627, 1212, 1689, 783,  2020, 1699, 419,
          935,  231,  218,  15,  1405, 499,  1187, 646,  1123, 528,  1160, 908,
          325,  323,  71,   465, 1850, 2036, 1247, 1625, 67,   329,  1904, 1265,
          1123, 518,  210,  331, 1621, 1264, 1670, 496,  155,  1487, 772,  141,
          1919, 289,  1259, 536, 1273, 645,  1800, 339,  1830, 954,  1679, 926,
          1621, 79,   946,  315, 1508, 23,   374,  130,
      };
      constexpr std::array<std::uint32_t, 6 * 16> kVoiceDesignCodes{
          29,   733,  887,  370,  492,  671,  393,  122, 2019, 661, 632,
          1608, 42,   205,  1406, 217,  1123, 1639, 704, 1789, 71,  1793,
          715,  122,  470,  112,  933,  1008, 102,  439, 1439, 132, 1099,
          1592, 1875, 1685, 721,  685,  631,  122,  557, 500,  259, 883,
          869,  679,  395,  113,  1679, 468,  1287, 915, 204,  975, 2019,
          898,  249,  2007, 557,  823,  1452, 13,   751, 1839, 390, 1158,
          1093, 677,  293,  964,  1048, 212,  853,  905, 1508, 437, 287,
          1422, 85,   554,  737,  1651, 1351, 287,  705, 1441, 283, 1041,
          1643, 1222, 1014, 1790, 223,  153,  44,   748,
      };
      constexpr std::array<std::uint32_t, 8 * 16> kBaseXvectorCodes{
          1995, 1486, 897,  22,   1153, 278,  1751, 1484, 92,   177,  743,
          796,  1384, 1087, 1225, 1309, 215,  1039, 1871, 1670, 947,  1153,
          1751, 2029, 160,  1004, 1035, 823,  1108, 1654, 1772, 1750, 1521,
          1039, 604,  1459, 1027, 1347, 1579, 428,  564,  240,  1657, 1882,
          527,  468,  10,   924,  690,  1039, 1871, 1518, 1795, 1985, 1579,
          428,  632,  240,  1657, 1047, 1713, 1529, 82,   803,  690,  1039,
          1871, 279,  1795, 1153, 725,  428,  993,  240,  743,  1382, 1555,
          1529, 1772, 803,  951,  1039, 1871, 575,  145,  1153, 725,  1893,
          160,  1673, 743,  1377, 527,  1647, 812,  1175, 333,  2025, 825,
          10,   455,  299,  1419, 23,   367,  1230, 1507, 1045, 230,  561,
          1481, 184,  1083, 1005, 387,  903,  927,  655,  345,  609,  688,
          446,  499,  395,  964,  679,  1025, 315,
      };
      tts::SynthesisRequest greedy_live;
      greedy_live.language = "english";
      greedy_live.sampling.sample = false;
      greedy_live.sampling.predictor_sample = false;
      greedy_live.sampling.repetition_penalty = 1.05F;
      std::span<const std::uint32_t> expected;
      const char* variant_name = "custom_voice";
      if (config->variant == tts::ModelVariant::kCustomVoice) {
        greedy_live.speaker = "vivian";
        expected = kCustomVoiceCodes;
        variant_name = "custom_voice";
      } else if (config->variant == tts::ModelVariant::kVoiceDesign) {
        greedy_live.instruct =
            "A warm adult voice with clear diction and calm confidence.";
        expected = kVoiceDesignCodes;
        variant_name = "voice_design";
      } else {
        assert(config->variant == tts::ModelVariant::kBase);
        greedy_live.speaker_embedding_only = true;
        const std::filesystem::path fixture_wav =
            std::filesystem::path(
                gufo::testing::SourcePath(GUFO_QWEN3_TTS_SPEECH_FIXTURES)) /
            "clear-english-voice.wav";
        std::ifstream wav_in(fixture_wav, std::ios::binary);
        std::vector<char> wav_bytes((std::istreambuf_iterator<char>(wav_in)),
                                    {});
        assert(!wav_bytes.empty());
        assert(tts::DecodeWav(std::as_bytes(std::span(wav_bytes)),
                              &greedy_live.reference_audio, &error));
        expected = kBaseXvectorCodes;
        variant_name = "base_xvector";
      }
      const std::size_t expected_frames = expected.size() / 16;
      greedy_live.max_new_tokens = expected_frames;
      greedy_live.next_text = feed({{"Yes", std::chrono::milliseconds(0)},
                                    {".", std::chrono::milliseconds(0)}});
      tts::SynthesisResult greedy_result;
      assert(runtime->Generate(greedy_live, {}, &greedy_result, &error));
      assert(greedy_result.codes.size() == expected.size());
      std::size_t semantic_matches = 0;
      std::size_t total_matches = 0;
      for (std::size_t idx = 0; idx < expected.size(); ++idx) {
        if (static_cast<std::uint32_t>(greedy_result.codes[idx]) ==
            expected[idx]) {
          ++total_matches;
          if (idx % 16 == 0) {
            ++semantic_matches;
          }
        }
      }
      std::cout << "live_upstream_greedy variant=" << variant_name
                << " semantic=" << semantic_matches << '/' << expected_frames
                << " total=" << total_matches << '/' << expected.size()
                << std::endl;
      assert(semantic_matches == expected_frames);
      assert(total_matches >= expected.size() / 10);
    }

    // Stall after two words for 1.5 s beside a regular request.
    std::vector<Piece> stalled{words.begin(), words.begin() + 2};
    for (auto it = words.begin() + 2; it != words.end(); ++it)
      stalled.push_back({it->text, it->at + std::chrono::milliseconds(1500)});
    tts::SynthesisResult stalled_result, peer_result;
    std::vector<float> stalled_pcm;
    std::string stalled_error, peer_error;
    bool stalled_ok = false;
    Clock::time_point stalled_end, peer_end;
    std::thread stalled_thread([&] {
      stalled_ok = run(stalled, &stalled_pcm, &stalled_result, &stalled_error);
      stalled_end = Clock::now();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    tts::SynthesisRequest peer = batch_reqs[1];
    peer.on_audio = {};
    const bool peer_ok = runtime->Generate(peer, {}, &peer_result, &peer_error);
    peer_end = Clock::now();
    stalled_thread.join();
    assert(peer_ok && stalled_ok);
    assert(peer_result.codes == c1_refs[1].codes &&
           peer_result.samples == c1_refs[1].samples);
    assert(peer_end < stalled_end);
    assert(stalled_result.codes == whole_result.codes);
    assert(stalled_pcm.size() == whole_pcm.size());

    // Live requests leave one slot for the rest: eight that stall cannot
    // hold back a regular request, and each still speaks the whole text.
    {
      constexpr std::size_t kLive = 8;
      std::vector<tts::SynthesisResult> live_results(kLive);
      std::vector<std::vector<float>> live_pcm(kLive);
      std::vector<std::string> live_errors(kLive);
      std::vector<Clock::time_point> live_end(kLive);
      std::array<bool, kLive> live_ok{};
      std::vector<std::thread> threads;
      for (std::size_t i = 0; i < kLive; ++i) {
        threads.emplace_back([&, i] {
          live_ok[i] =
              run(stalled, &live_pcm[i], &live_results[i], &live_errors[i]);
          live_end[i] = Clock::now();
        });
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      tts::SynthesisResult reserved_result;
      std::string reserved_error;
      tts::SynthesisRequest reserved = batch_reqs[1];
      reserved.on_audio = {};
      assert(
          runtime->Generate(reserved, {}, &reserved_result, &reserved_error));
      const auto reserved_end = Clock::now();
      for (auto& thread : threads)
        thread.join();
      assert(reserved_result.codes == c1_refs[1].codes);
      for (std::size_t i = 0; i < kLive; ++i) {
        assert(live_ok[i] && live_results[i].codes == whole_result.codes);
        assert(reserved_end < live_end[i]);
      }
    }

    // A cancelled text input ends the request.
    tts::SynthesisRequest cancelled_live = live;
    cancelled_live.next_text = [](std::string* chunk,
                                  std::chrono::milliseconds) {
      static bool first = true;
      if (!std::exchange(first, false)) {
        return TtsTextInput::kCancelled;
      }
      *chunk = "Hello there ";
      return TtsTextInput::kText;
    };
    tts::SynthesisResult cancelled_live_result;
    assert(
        !runtime->Generate(cancelled_live, {}, &cancelled_live_result, &error));
    assert(cancelled_live_result.codes.empty());

    // Speech that ends (here at max_new_tokens) while text is still open
    // fails instead of dropping the rest.
    {
      std::vector<Piece> late{words.begin(), words.begin() + 3};
      late.push_back({" end.", std::chrono::milliseconds(3000)});
      tts::SynthesisRequest short_live = live;
      short_live.max_new_tokens = 4;
      short_live.next_text = feed(std::move(late));
      tts::SynthesisResult short_result;
      std::string short_error;
      assert(!runtime->Generate(short_live, {}, &short_result, &short_error));
      assert(short_error.find("ended before its text") != std::string::npos);
    }

    // Text that stops arriving fails the request after the stall timeout,
    // counted from the last text: a word still arriving byte by byte (4 s
    // here) is not a stall.
    std::vector<Piece> dripped{words.begin(), words.begin() + 3};
    const std::string unfinished = " Supercalif";
    for (std::size_t i = 0; i < 8; ++i)
      dripped.push_back(
          {unfinished.substr(i, 1),
           dripped[2].at + std::chrono::milliseconds(500 * (i + 1))});
    tts::SynthesisResult timeout_result;
    std::vector<float> timeout_pcm;
    std::string timeout_error;
    const auto timeout_start = Clock::now();
    assert(!run(dripped, &timeout_pcm, &timeout_result, &timeout_error,
                /*end=*/false));
    const auto timeout_s =
        std::chrono::duration<double>(Clock::now() - timeout_start).count();
    assert(timeout_error.find("stalled") != std::string::npos);
    assert(timeout_s >= 14.0 && timeout_s < 17.0);
    assert(!timeout_pcm.empty());

    // Voice cloning with a transcript (full ICL) reads the whole text first,
    // then speaks as if it had been given at once.
    if (config->variant == tts::ModelVariant::kBase) {
      tts::SynthesisRequest icl = request;
      icl.text = text;
      icl.max_new_tokens = 96;
      tts::SynthesisResult icl_whole, icl_live;
      assert(runtime->Generate(icl, {}, &icl_whole, &error));
      icl.text.clear();
      icl.next_text = feed(words);
      assert(runtime->Generate(icl, {}, &icl_live, &error));
      assert(icl_live.codes == icl_whole.codes &&
             icl_live.samples == icl_whole.samples);
    }
    std::cout << "PASS live text frames=" << whole_result.codes.size() / 16
              << " stall_timeout_s=" << timeout_s << '\n';
  }

  std::cout
      << "PASS synthesis replay/stream/cancel/batched-c8 frames="
      << buffered.codes.size() / 16 << " buffered_ms="
      << std::chrono::duration<double, std::milli>(buffered_end - start).count()
      << " first_audio_ms=" << first_audio_ms << " c8_ms=" << c8_ms
      << " stream_waveform_mae=" << total_error / chunks.size()
      << " max_error=" << maximum_error << '\n';
}

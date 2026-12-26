#include <algorithm>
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
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speaker_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"
#include "src/models/qwen3_tts/hip/talker_runtime.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/source_path.hpp"

namespace {

namespace qwen3_tts = gufo::models::qwen3_tts;

// Upstream's greedy live codes for a cloned voice (speaker embedding of
// clear-english-voice.wav), up to the end of the speech. See "base_xvector"
// under "live_greedy" in reference_contract.json. To make them again, with
// upstream at 022e286b (from src/models/qwen3_tts/tests/reference):
//   python3 generate_artifacts.py --variant base_xvector --live --greedy
//     --text "See you tomorrow at nine." --language english
//     --ref-audio <repository>/tests/functional/fixtures/audio/
//       clear-english-voice.wav
//     --max-new-tokens 80 --reference-root <upstream checkout>
//     --dependency-root <its site-packages> --model <Base checkpoint>
//     --out <directory>
constexpr const char* kCloneText = "See you tomorrow at nine.";
constexpr std::size_t kCloneTextTokens = 6;
constexpr std::array<std::uint32_t, 3 + kCloneTextTokens + 5> kCloneTokens{
    151644, 77091, 198,    9830, 498,    16577, 518,
    11627,  13,    151645, 198,  151644, 77091, 198};
constexpr std::array<std::uint32_t, 30 * 16> kCloneCodes{
    1995, 1486, 897,  1394, 1055, 1543, 1751, 1804, 488,  240,  743,  146,
    996,  1953, 599,  206,  215,  1039, 604,  1459, 171,  1153, 1579, 1811,
    996,  240,  1358, 146,  1555, 1866, 0,    397,  1521, 1039, 604,  1459,
    2047, 74,   1579, 1296, 1615, 1179, 288,  1630, 527,  715,  85,   1435,
    690,  1039, 1871, 1518, 1795, 449,  725,  2029, 1172, 103,  743,  362,
    1713, 781,  812,  803,  690,  1039, 1871, 575,  145,  69,   725,  1908,
    1615, 1584, 743,  823,  1713, 1529, 376,  1401, 951,  1039, 604,  990,
    1027, 407,  853,  1296, 1615, 1741, 743,  55,   1108, 1857, 1150, 1023,
    543,  157,  951,  6,    343,  1747, 1271, 695,  219,  241,  1004, 243,
    121,  1896, 185,  1748, 1035, 1062, 529,  8,    149,  747,  1228, 916,
    763,  591,  1237, 1076, 1141, 366,  214,  1395, 1575, 685,  1291, 1111,
    147,  476,  864,  150,  1950, 1338, 2006, 1014, 1984, 777,  1023, 616,
    1173, 205,  1396, 1111, 1361, 237,  828,  14,   1562, 1721, 831,  67,
    408,  1074, 1163, 2014, 774,  176,  1092, 1827, 558,  569,  492,  1924,
    1673, 1467, 264,  256,  20,   1471, 608,  38,   1009, 1297, 354,  74,
    407,  516,  141,  1815, 1754, 384,  1417, 68,   55,   1869, 219,  621,
    1252, 607,  1018, 77,   448,  270,  614,  342,  1296, 1414, 25,   710,
    1518, 317,  1007, 1088, 397,  263,  192,  1111, 1254, 1270, 139,  767,
    152,  121,  759,  632,  105,  2043, 385,  383,  397,  1115, 1315, 1111,
    845,  1725, 31,   554,  688,  534,  1493, 580,  519,  91,   994,  626,
    318,  88,   2038, 770,  688,  668,  105,  79,   521,  1075, 1179, 1541,
    1191, 1832, 566,  1168, 1262, 794,  916,  532,  57,   749,  1416, 609,
    561,  279,  96,   916,  1029, 340,  625,  367,  1119, 307,  1750, 1330,
    884,  22,   419,  1085, 1963, 1634, 883,  856,  372,  1085, 564,  961,
    1512, 129,  1514, 190,  342,  1839, 609,  1499, 1532, 845,  883,  1126,
    1187, 381,  745,  822,  1949, 359,  581,  809,  1032, 321,  697,  1306,
    1268, 253,  1000, 242,  708,  809,  352,  5,    1472, 411,  1254, 1230,
    943,  1625, 577,  930,  1794, 1697, 1691, 167,  217,  612,  1730, 1993,
    319,  152,  135,  1835, 416,  370,  384,  255,  1106, 22,   38,   127,
    385,  309,  166,  57,   1665, 630,  1116, 416,  1134, 512,  1095, 255,
    606,  815,  634,  240,  1540, 914,  1,    702,  189,  222,  569,  421,
    967,  506,  347,  430,  1711, 782,  703,  138,  1646, 929,  357,  1716,
    1649, 806,  1224, 17,   643,  35,   988,  1483, 1976, 735,  1612, 57,
    364,  778,  827,  369,  1645, 869,  1186, 1805, 1630, 638,  1416, 1699,
    1265, 1830, 1690, 829,  151,  101,  228,  1433, 464,  758,  1993, 1381,
    153,  623,  798,  832,  1659, 154,  1024, 120,  1106, 773,  907,  714,
    1897, 1039, 1219, 1004, 258,  429,  1913, 832,  1711, 1083, 1530, 621,
    313,  766,  1428, 421,  313,  1016, 1663, 1785, 1594, 736,  1109, 987,
    97,   1772, 145,  1385, 61,   1580, 2016, 461,  1289, 531,  1871, 1198,
    482,  1200, 1298, 1508, 217,  280,  737,  229,  1881, 16,   348,  906,
};

enum class LiveLayout { kUpstream, kFirstTokenTwice, kNoEndToken };

struct ReplayedCodes {
  /// Codes that are not the talker's own choice after the codes before them.
  std::size_t other_choices{0};
  /// How far a code is below the talker's first choice, in logits.
  float worst_main_gap{0.0F};
  float worst_other_gap{0.0F};
  /// All gaps of the fifteen other groups together.
  float other_gap_sum{0.0F};
};

/// Feeds `codes` to the talker as if it had chosen them, with the text of
/// kCloneTokens in `layout`, and asks it for its own choice at every step.
ReplayedCodes ReplayClone(qwen3_tts::hip::TalkerHipRuntime& talker,
                          std::span<const float> speaker,
                          std::span<const std::uint32_t> codes,
                          LiveLayout layout) {
  constexpr std::size_t kGroups = 16;
  constexpr std::uint32_t kCodebook = 2048;
  constexpr float kRepetitionPenalty = 1.05F;
  std::string error;
  qwen3_tts::hip::VoiceClonePromptInput input;
  input.input_ids = kCloneTokens;
  input.speaker_embedding = speaker;
  input.language = "english";
  input.icl_mode = false;
  input.dual_track = true;
  qwen3_tts::hip::TalkerPromptOutput prompt;
  assert(talker.BuildVoiceClonePrompt(input, &prompt, &error));

  // The prompt holds the first text token; each frame brings one more.
  std::vector<std::vector<float>> text_rows;
  const auto text = std::span(kCloneTokens).subspan(3, kCloneTextTokens);
  for (std::size_t i = layout == LiveLayout::kFirstTokenTwice ? 0 : 1;
       i < text.size(); ++i) {
    assert(talker.ProjectTextTokens(text.subspan(i, 1),
                                    &text_rows.emplace_back(), &error));
  }
  if (layout != LiveLayout::kNoEndToken)
    text_rows.push_back(prompt.tts_eos);

  ReplayedCodes result;
  const std::uint32_t end = talker.TalkerEosTokenId();
  qwen3_tts::hip::TalkerPrefillOutput step;
  assert(talker.Prefill(prompt.embeddings, prompt.tokens, &step, &error));
  std::vector<bool> spoken(step.logits.size());
  const std::size_t frames = codes.size() / kGroups;
  for (std::size_t frame = 0; frame <= frames; ++frame) {
    // Greedy sampling of the first group, as the runtime does it.
    const auto score = [&](std::uint32_t token) {
      const float logit = step.logits[token];
      if (!spoken[token])
        return logit;
      return logit < 0.0F ? logit * kRepetitionPenalty
                          : logit / kRepetitionPenalty;
    };
    std::uint32_t best = 0;
    for (std::uint32_t token = 1; token < step.logits.size(); ++token) {
      const bool allowed = token < kCodebook || (token == end && frame >= 2);
      if (allowed && score(token) > score(best))
        best = token;
    }
    const std::uint32_t main = frame < frames ? codes[frame * kGroups] : end;
    result.other_choices += main != best ? 1 : 0;
    result.worst_main_gap =
        std::max(result.worst_main_gap, score(best) - score(main));
    if (frame == frames)
      break;
    spoken[main] = true;

    const auto given = codes.subspan(frame * kGroups, kGroups);
    std::vector<std::uint32_t> chosen;
    assert(talker.PredictCodeFrame(step.last_hidden, main, &chosen, &error));
    qwen3_tts::hip::CodePredictorOutput trace;
    assert(talker.PredictCodeFrameTrace(step.last_hidden, main, &trace, &error,
                                        given));
    const std::size_t vocabulary = trace.logits.size() / (kGroups - 1);
    for (std::size_t group = 1; group < kGroups; ++group) {
      result.other_choices += chosen[group] != given[group] ? 1 : 0;
      const auto logits =
          std::span(trace.logits).subspan((group - 1) * vocabulary, vocabulary);
      const float gap =
          *std::ranges::max_element(logits) - logits[given[group]];
      result.worst_other_gap = std::max(result.worst_other_gap, gap);
      result.other_gap_sum += gap;
    }
    const std::span<const float> row =
        frame < text_rows.size() ? text_rows[frame] : prompt.tts_pad;
    assert(talker.DecodeCodeFrame(given, row, &step, &error));
  }
  return result;
}

/// The prompt must carry the token of the requested language. Neither check of
/// CheckLiveClone sees a wrong one: the logits hardly change, and the replay
/// builds its prompt the same way.
void CheckLanguageRow(qwen3_tts::hip::TalkerHipRuntime& talker,
                      std::span<const float> speaker) {
  // codec_language_id and codec_think_id of upstream's config.json.
  constexpr std::array<std::pair<std::string_view, std::uint32_t>, 10>
      kLanguages{{{"chinese", 2055},
                  {"english", 2050},
                  {"german", 2053},
                  {"italian", 2070},
                  {"portuguese", 2071},
                  {"spanish", 2054},
                  {"japanese", 2058},
                  {"korean", 2064},
                  {"french", 2061},
                  {"russian", 2069}}};
  constexpr std::uint32_t kThink = 2154;
  // After three role rows: think, think_bos, language.
  constexpr std::size_t kThinkRow = 3;
  constexpr std::size_t kLanguageRow = 5;
  std::string error;
  const std::size_t hidden = talker.TalkerHiddenSize();
  // A frame differs from the frame with the think token just as the prompt's
  // two rows do: all other parts of both sums are equal.
  const auto frame = [&](std::uint32_t token) {
    std::array<std::uint32_t, 16> codes{};
    codes[0] = token;
    std::vector<float> row;
    assert(talker.BuildCodeFrameEmbedding(codes, std::vector<float>(hidden),
                                          &row, &error));
    return row;
  };
  const std::vector<float> think = frame(kThink);
  std::vector<std::vector<float>> frames;
  for (const auto& [name, token] : kLanguages)
    frames.push_back(frame(token));
  for (const auto& [requested, requested_token] : kLanguages) {
    qwen3_tts::hip::VoiceClonePromptInput input;
    input.input_ids = kCloneTokens;
    input.speaker_embedding = speaker;
    input.language = requested;
    input.icl_mode = false;
    input.dual_track = true;
    qwen3_tts::hip::TalkerPromptOutput prompt;
    assert(talker.BuildVoiceClonePrompt(input, &prompt, &error));
    const auto rows = std::span<const float>(prompt.embeddings);
    std::array<float, kLanguages.size()> distance{};
    for (std::size_t i = 0; i < kLanguages.size(); ++i) {
      for (std::size_t x = 0; x < hidden; ++x) {
        const float in_prompt =
            rows[kLanguageRow * hidden + x] - rows[kThinkRow * hidden + x];
        const float difference = in_prompt - (frames[i][x] - think[x]);
        distance[i] += difference * difference;
      }
    }
    const auto nearest = std::ranges::min_element(distance) - distance.begin();
    std::cout << "live_clone language=" << requested
              << " in_prompt=" << kLanguages[nearest].first
              << " distance=" << distance[nearest] << std::endl;
    assert(kLanguages[nearest].second == requested_token);
  }
}

/// Checks the live text of a cloned voice against upstream and against the
/// talker itself. Comparing free-running codes with upstream's would not do:
/// two choices can be so close that a rounding change swaps them, and every
/// later code follows from that one.
void CheckLiveClone(const std::string& root,
                    const qwen3_tts::AudioBuffer& reference,
                    const std::vector<std::uint32_t>& live_codes) {
  std::string error;
  auto encoder = qwen3_tts::hip::SpeakerEncoderHipRuntime::Create(root, &error);
  assert(encoder);
  qwen3_tts::hip::SpeakerEncoderOutput speaker;
  assert(encoder->Encode(reference, &speaker, &error));
  auto talker = qwen3_tts::hip::TalkerHipRuntime::Create(root, 1024, &error);
  assert(talker);
  CheckLanguageRow(*talker, speaker.embedding);
  const auto replay = [&](std::string_view name,
                          std::span<const std::uint32_t> codes,
                          LiveLayout layout) {
    const ReplayedCodes result =
        ReplayClone(*talker, speaker.embedding, codes, layout);
    std::cout << "live_clone " << name << " layout=" << static_cast<int>(layout)
              << " other_choices=" << result.other_choices
              << " worst_main_gap=" << result.worst_main_gap
              << " worst_other_gap=" << result.worst_other_gap
              << " other_gap_sum=" << result.other_gap_sum << std::endl;
    return result;
  };

  // Upstream's codes are at or near the talker's first choice. Over five
  // texts and two versions of the speaker features that round differently, the
  // worst gap was 0.38 for the first group and 2.5 for the others. With the
  // first text token fed twice this text gives 8.7 and 12.
  // A wrong speaker embedding makes many gaps a little larger. The sum over
  // the other groups shows it more clearly than the worst gap: it was 22 to 27
  // with rounding or added noise, and at least 57 with the embedding halved,
  // shifted or missing.
  constexpr float kMainMargin = 1.0F;
  constexpr float kOtherMargin = 4.0F;
  constexpr float kOtherSumMargin = 40.0F;
  const ReplayedCodes upstream =
      replay("upstream", kCloneCodes, LiveLayout::kUpstream);
  assert(upstream.worst_main_gap <= kMainMargin);
  assert(upstream.worst_other_gap <= kOtherMargin);
  assert(upstream.other_gap_sum <= kOtherSumMargin);
  const ReplayedCodes twice =
      replay("upstream", kCloneCodes, LiveLayout::kFirstTokenTwice);
  assert(twice.worst_main_gap > kMainMargin);
  assert(twice.worst_other_gap > kOtherMargin);

  // The live request must have fed its text in this layout: then each of its
  // codes is what the talker chooses here, bit for bit. This also sees a
  // missing end token, which moves the logits less than the margin.
  assert(!live_codes.empty() && live_codes.size() % 16 == 0);
  assert(replay("live", live_codes, LiveLayout::kUpstream).other_choices == 0);
  assert(
      replay("live", live_codes, LiveLayout::kFirstTokenTwice).other_choices >
      0);
  assert(replay("live", live_codes, LiveLayout::kNoEndToken).other_choices > 0);
}

}  // namespace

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
    const std::filesystem::path fixtures =
        gufo::testing::SourcePath(GUFO_QWEN3_TTS_SPEECH_FIXTURES);
    std::ifstream input(argc > 3 ? std::filesystem::path(argv[2])
                                 : fixtures / "clear-english-voice.wav",
                        std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), {});
    assert(!bytes.empty());
    assert(tts::DecodeWav(std::as_bytes(std::span(bytes)),
                          &request.reference_audio, &error));
    // Exercise full ICL: reference codec frames must be consumed, not emitted.
    std::ifstream transcript(argc > 3 ? std::filesystem::path(argv[3])
                                      : fixtures / "clear-english-voice.txt");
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
    // src/models/qwen3_tts/tests/reference_contract.json "live_greedy"). For
    // CustomVoice and VoiceDesign, "Yes." encodes to 2 text tokens: text[0]
    // ("Yes") in prefill, text[1] (".") on step 1, tts_eos on step 2, and
    // tts_pad from step 3 onward, so the first 5-6 greedy frames cover every
    // dual-track phase. A cloned voice goes through CheckLiveClone.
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
        greedy_live.max_new_tokens = 80;
        // Two pieces, so that the text really arrives while it speaks.
        const std::string clone_text = kCloneText;
        greedy_live.next_text =
            feed({{clone_text.substr(0, 8), std::chrono::milliseconds(0)},
                  {clone_text.substr(8), std::chrono::milliseconds(200)}});
        tts::SynthesisResult live;
        assert(runtime->Generate(greedy_live, {}, &live, &error));
        assert(live.codes.size() < greedy_live.max_new_tokens * 16);
        CheckLiveClone(root, greedy_live.reference_audio,
                       {live.codes.begin(), live.codes.end()});
      }
      // The cloned voice has its own check above.
      if (!expected.empty()) {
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

    // Voice cloning with a transcript (full ICL) speaks a text that ends
    // before it covers the reference as if it had been given at once.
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

      // A longer text starts once transcript and text cover every reference
      // codec row. One token short of that, exactly there and beyond it, the
      // codes do not depend on how the text arrived.
      tts::Tokenizer tokenizer;
      assert(tts::Tokenizer::Load(root, &tokenizer, &error));
      const auto tokens = [&](const std::string& value) {
        std::vector<std::uint32_t> ids;
        assert(tokenizer.Encode(value, &ids, &error));
        return ids.size();
      };
      // `count` words of one token each.
      const auto words_of = [&](std::size_t count) {
        constexpr std::array<const char*, 12> kWords{
            " the",  " old", " man", " and",   " his",   " dog",
            " walk", " to",  " the", " river", " every", " day"};
        std::vector<Piece> pieces;
        std::string joined;
        for (std::size_t i = 0; i < count; ++i) {
          const std::string word =
              i == 0 ? "Today" : kWords[(i - 1) % kWords.size()];
          pieces.push_back({word, std::chrono::milliseconds(0)});
          joined += word;
        }
        assert(tokens(joined) == count);
        return std::pair(pieces, joined);
      };
      const auto speak = [&](std::vector<Piece> pieces,
                             tts::SynthesisResult* out, bool end = true) {
        tts::SynthesisRequest r = icl;
        r.max_new_tokens = 40;
        r.next_text = feed(std::move(pieces), end);
        return runtime->Generate(r, {}, out, &error);
      };
      const std::size_t needed = tts::SpeechFrames(icl.reference_audio) + 1 -
                                 tokens(icl.reference_text);
      std::cout << "live_icl needs " << needed << " text tokens\n";
      for (const std::size_t count :
           {needed - 1, needed, needed + 1, needed + 30}) {
        const auto [pieces, joined] = words_of(count);
        tts::SynthesisResult once, one_by_one, split, given;
        assert(speak({{joined, std::chrono::milliseconds(0)}}, &once));
        assert(speak(pieces, &one_by_one));
        std::vector<Piece> parts;
        for (std::size_t i = 0; i < joined.size(); i += 7)
          parts.push_back({joined.substr(i, 7), std::chrono::milliseconds(i)});
        assert(speak(parts, &split));
        assert(!once.codes.empty());
        assert(one_by_one.codes == once.codes && split.codes == once.codes);
        assert(one_by_one.samples == once.samples &&
               split.samples == once.samples);
        tts::SynthesisRequest r = icl;
        r.next_text = {};
        r.text = joined;
        r.max_new_tokens = 40;
        assert(runtime->Generate(r, {}, &given, &error));
        std::size_t same = 0;
        const std::size_t size =
            std::min(given.codes.size(), once.codes.size());
        for (std::size_t i = 0; i < size; ++i)
          same += given.codes[i] == once.codes[i] ? 1U : 0U;
        std::cout << "live_icl tokens=" << count << " same_as_http=" << same
                  << '/' << given.codes.size() << '\n';
        assert(count >= needed || given.codes == once.codes);
      }

      // The last word comes late: speech starts before it once the reference
      // is covered, and only after it one token earlier.
      for (const std::size_t count : {needed, needed + 1}) {
        auto pieces = words_of(count).first;
        pieces.push_back({" again", std::chrono::milliseconds(2500)});
        const auto begin_time = Clock::now();
        Clock::duration first_audio{};
        tts::SynthesisRequest r = icl;
        r.max_new_tokens = 40;
        r.next_text = feed(pieces);
        r.on_audio = [&](std::span<const float>) {
          if (first_audio == Clock::duration{})
            first_audio = Clock::now() - begin_time;
          return true;
        };
        tts::SynthesisResult result;
        assert(runtime->Generate(r, {}, &result, &error));
        // The last word so far may still grow, so it is not counted yet.
        assert((first_audio < std::chrono::milliseconds(2500)) ==
               (count == needed + 1));
      }

      // Waiting for the first text holds no slot, but stalls all the same,
      // also when a transcript longer than its audio needs the whole text.
      tts::SynthesisResult ignored;
      const std::string transcript = icl.reference_text;
      for (const bool long_transcript : {false, true}) {
        if (long_transcript) {
          icl.reference_text = words_of(needed + 200).second;
          tts::SynthesisResult read_whole, given;
          assert(speak(words_of(20).first, &read_whole));
          tts::SynthesisRequest r = icl;
          r.next_text = {};
          r.text = words_of(20).second;
          r.max_new_tokens = 40;
          assert(runtime->Generate(r, {}, &given, &error));
          assert(read_whole.codes == given.codes);
        }
        const auto stall_start = Clock::now();
        assert(!speak(words_of(5).first, &ignored, /*end=*/false));
        const auto stall_time = Clock::now() - stall_start;
        assert(error.find("stalled") != std::string::npos);
        assert(stall_time >= std::chrono::seconds(10) &&
               stall_time < std::chrono::seconds(12));
      }
      icl.reference_text = transcript;
      tts::SynthesisRequest gone = icl;
      gone.next_text = [sent = false](std::string* chunk,
                                      std::chrono::milliseconds) mutable {
        if (std::exchange(sent, true))
          return TtsTextInput::kCancelled;
        *chunk = "Hello there ";
        return TtsTextInput::kText;
      };
      assert(!runtime->Generate(gone, {}, &ignored, &error));
      assert(error.find("cancelled") != std::string::npos);

      // The frame count follows from the length of the audio, also for one
      // sample around a whole frame; a wrong count fails the request.
      const auto full_reference = icl.reference_audio;
      const std::size_t frame = full_reference.sample_rate * 2 / 25;
      for (const std::size_t samples :
           {(frame * 30) - 1, frame * 30, (frame * 30) + 1, (frame * 41) + 777,
            std::size_t{49999}}) {
        icl.reference_audio = full_reference;
        icl.reference_audio.samples.resize(samples * full_reference.channels);
        const auto pieces =
            words_of(tts::SpeechFrames(icl.reference_audio) + 1).first;
        if (!speak(pieces, &ignored)) {
          std::cerr << "reference of " << samples << ": " << error << '\n';
          assert(false);
        }
        assert(!ignored.codes.empty());
      }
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

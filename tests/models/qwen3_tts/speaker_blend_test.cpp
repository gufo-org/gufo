#include "src/models/qwen3_tts/speaker_blend.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using gufo::models::qwen3_tts::BlendSpeakerEmbeddings;
using gufo::models::qwen3_tts::ParseVoiceBlend;
using gufo::models::qwen3_tts::VoiceBlendTerm;
using gufo::models::qwen3_tts::WeightedSpeakerEmbedding;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

double Norm(std::span<const float> values) {
  double sum_sq = 0.0;
  for (const float v : values) {
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  return std::sqrt(sum_sq);
}

double Cosine(std::span<const float> a, std::span<const float> b) {
  double dot = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return dot / (Norm(a) * Norm(b));
}

void TestParseVoiceBlend() {
  std::vector<VoiceBlendTerm> terms;
  std::string error;

  Check(ParseVoiceBlend("ryan+aiden", &terms, &error),
        "equal-weight two-voice blend parses");
  Check(terms.size() == 2, "two terms parsed");
  Check(terms[0].name == "ryan" && terms[1].name == "aiden", "names preserved");
  Check(std::abs(terms[0].weight - 0.5F) < 1e-6F &&
            std::abs(terms[1].weight - 0.5F) < 1e-6F,
        "equal default weights normalize to 0.5");

  Check(ParseVoiceBlend("sam_warm:3+sam_empathetic:1", &terms, &error),
        "explicit weights normalize");
  Check(terms.size() == 2 && std::abs(terms[0].weight - 0.75F) < 1e-6F &&
            std::abs(terms[1].weight - 0.25F) < 1e-6F,
        "3:1 weights normalize to 0.75 and 0.25");

  Check(ParseVoiceBlend("a:0.2+b:0.3+c:0.5", &terms, &error),
        "three-voice blend parses");
  Check(terms.size() == 3 && std::abs(terms[2].weight - 0.5F) < 1e-6F,
        "three-voice weights preserved");

  Check(ParseVoiceBlend("v1+v2+v3+v4+v5+v6+v7+v8", &terms, &error),
        "eight-voice blend at limit parses");
  Check(terms.size() == 8, "eight terms returned");

  for (const char* invalid : {
           "ryan",
           "",
           "+ryan",
           "ryan+",
           "ryan++aiden",
           "ryan:+aiden",
           "ryan:0+aiden:1",
           "ryan:-0.5+aiden:1",
           "ryan:nan+aiden:1",
           "ryan:inf+aiden:1",
           "ryan:0.5x+aiden:0.5",
           "ryan: 0.5+aiden:0.5",
           "ry an+aiden",
           "v1+v2+v3+v4+v5+v6+v7+v8+v9",
       }) {
    Check(!ParseVoiceBlend(invalid, &terms, &error), invalid);
    Check(terms.empty(), "failed parse clears output");
  }
}

void TestGeodesicSlerp() {
  // Orthogonal speaker vectors with distinct L2 norms (10 and 20).
  const std::vector<float> e0{10.0F, 0.0F, 0.0F, 0.0F};
  const std::vector<float> e1{0.0F, 20.0F, 0.0F, 0.0F};
  std::vector<float> out;
  std::string error;

  // Midpoint t=0.5: equal 45-degree angle to both and norm == 15.0 (not 11.18
  // from naive LERP!).
  const std::vector<WeightedSpeakerEmbedding> mid{
      {.embedding = e0, .weight = 0.5F},
      {.embedding = e1, .weight = 0.5F},
  };
  Check(BlendSpeakerEmbeddings(mid, &out, &error), "midpoint SLERP succeeds");
  Check(out.size() == 4, "output dim matches");
  Check(std::abs(Norm(out) - 15.0) < 0.15,
        "SLERP preserves interpolated hypersphere norm");
  const double cos0 = Cosine(out, e0);
  const double cos1 = Cosine(out, e1);
  Check(std::abs(cos0 - std::sqrt(0.5)) < 0.01 &&
            std::abs(cos1 - std::sqrt(0.5)) < 0.01,
        "midpoint SLERP bisects angle equally");

  // Monotonic progression across weights 0.25 -> 0.5 -> 0.75.
  double prev_cos0 = 1.0;
  double prev_cos1 = 0.0;
  for (const float w1 : {0.25F, 0.5F, 0.75F}) {
    const std::vector<WeightedSpeakerEmbedding> pair{
        {.embedding = e0, .weight = 1.0F - w1},
        {.embedding = e1, .weight = w1},
    };
    Check(BlendSpeakerEmbeddings(pair, &out, &error), "sweep SLERP succeeds");
    const double c0 = Cosine(out, e0);
    const double c1 = Cosine(out, e1);
    Check(c0 < prev_cos0 && c1 > prev_cos1,
          "SLERP cosine moves monotonically from e0 to e1");
    const double expected_norm = (1.0 - w1) * 10.0 + w1 * 20.0;
    Check(std::abs(Norm(out) - expected_norm) < 0.2,
          "SLERP tracks target norm across sweep");
    prev_cos0 = c0;
    prev_cos1 = c1;
  }

  // Nearly collinear fallback (cos > 0.9995).
  const std::vector<float> col0{10.0F, 0.0F, 0.0F, 0.0F};
  const std::vector<float> col1{20.0F, 0.01F, 0.0F, 0.0F};
  const std::vector<WeightedSpeakerEmbedding> collinear{
      {.embedding = col0, .weight = 0.5F},
      {.embedding = col1, .weight = 0.5F},
  };
  Check(BlendSpeakerEmbeddings(collinear, &out, &error),
        "collinear SLERP fallback succeeds");
  Check(std::abs(Norm(out) - 15.0) < 0.15, "collinear norm preserved");

  // Nearly antipodal fallback (cos == -1).
  const std::vector<float> anti0{10.0F, 0.0F, 0.0F, 0.0F};
  const std::vector<float> anti1{-10.0F, 0.0F, 0.0F, 0.0F};
  const std::vector<WeightedSpeakerEmbedding> antipodal{
      {.embedding = anti0, .weight = 0.5F},
      {.embedding = anti1, .weight = 0.5F},
  };
  Check(BlendSpeakerEmbeddings(antipodal, &out, &error),
        "antipodal fallback succeeds");
  Check(std::abs(Norm(out) - 10.0) < 0.15, "antipodal fallback preserves norm");

  // Three-voice weighted spherical centroid.
  const std::vector<float> e2{0.0F, 0.0F, 12.0F, 0.0F};
  const std::vector<WeightedSpeakerEmbedding> triple{
      {.embedding = e0, .weight = 1.0F},
      {.embedding = e1, .weight = 1.0F},
      {.embedding = e2, .weight = 1.0F},
  };
  Check(BlendSpeakerEmbeddings(triple, &out, &error),
        "three-voice spherical blend succeeds");
  const double expected_triple_norm = (10.0 + 20.0 + 12.0) / 3.0;
  Check(std::abs(Norm(out) - expected_triple_norm) < 0.2,
        "three-voice blend preserves average norm");
  Check(std::abs(Cosine(out, e0) - Cosine(out, e1)) < 0.02 &&
            std::abs(Cosine(out, e1) - Cosine(out, e2)) < 0.02,
        "equal-weight orthogonal triple has equal angle to each basis");
}

void TestInvalidInputs() {
  const std::vector<float> zero{0.0F, 0.0F};
  const std::vector<float> v2{1.0F, 0.0F};
  const std::vector<float> v3{1.0F, 0.0F, 0.0F};
  std::vector<float> out;
  std::string error;

  Check(!BlendSpeakerEmbeddings({}, &out, &error), "empty input rejected");
  const std::vector<WeightedSpeakerEmbedding> mismatch{
      {.embedding = v2, .weight = 1.0F},
      {.embedding = v3, .weight = 1.0F},
  };
  Check(!BlendSpeakerEmbeddings(mismatch, &out, &error),
        "dimension mismatch rejected");
  const std::vector<WeightedSpeakerEmbedding> zero_norm{
      {.embedding = zero, .weight = 1.0F},
      {.embedding = v2, .weight = 1.0F},
  };
  Check(!BlendSpeakerEmbeddings(zero_norm, &out, &error),
        "zero-norm vector rejected");
  const std::vector<WeightedSpeakerEmbedding> bad_weight{
      {.embedding = v2, .weight = -1.0F},
      {.embedding = v2, .weight = 1.0F},
  };
  Check(!BlendSpeakerEmbeddings(bad_weight, &out, &error),
        "negative weight rejected");
}

}  // namespace

int main() {
  TestParseVoiceBlend();
  TestGeodesicSlerp();
  TestInvalidInputs();
  std::cout << "PASS qwen3_tts_speaker_blend_test\n";
  return 0;
}

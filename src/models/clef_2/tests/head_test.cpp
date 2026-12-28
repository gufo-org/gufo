// The joint schema head on given hidden states against the official head in
// F32 with the same Q8_0 weights (reference/make_head_golden.py). Needs a GPU
// and the Q8_0 GGUF in GUFO_CLEF_2_MODEL.
#include "src/models/clef_2/head.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "tests/support/source_path.hpp"

namespace {

namespace clef = gufo::models::clef_2;

constexpr std::uint32_t kTokens = 5000;
constexpr std::uint32_t kWidth = 2048;
constexpr std::uint32_t kVocabulary = 248320;
constexpr int kSkipped = 77;
/// F32 rounding; measured 6.4e-6.
constexpr double kLogitError = 5e-5;

std::uint32_t Mix(std::uint32_t index) {
  std::uint32_t value = index * 2654435761U;
  value ^= value >> 16;
  value *= 2246822519U;
  return value ^ (value >> 13);
}

clef::EncodedRequest Request() {
  clef::EncodedRequest request;
  for (std::uint32_t i = 0; i < kTokens; ++i)
    request.tokens.push_back(Mix(i + 7) % kVocabulary);
  std::uint32_t position = 100;
  std::uint32_t index = 0;
  const auto next = [&] {
    const auto length = 1 + Mix(index) % 19;
    const clef::TokenSpan span{position, position + length};
    position += length + Mix(index + 1000) % 5;
    ++index;
    return span;
  };
  for (const int count : {300, 2, 5, 11, 2, 3, 64, 2}) {
    clef::Question question;
    question.type =
        static_cast<clef::QuestionType>(request.questions.size() % 3);
    question.instructions = next();
    for (int i = 0; i < count; ++i)
      question.options.push_back(next());
    request.questions.push_back(std::move(question));
  }
  return request;
}

std::vector<float> Hidden() {
  std::vector<float> hidden(std::size_t{kTokens} * kWidth);
  for (std::uint32_t i = 0; i < hidden.size(); ++i)
    hidden[i] = static_cast<float>(Mix(i) / 4294967296.0 * 8 - 4) *
                static_cast<float>(1 + i / kWidth % 7);
  return hidden;
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_CLEF_2_MODEL");
  int devices = 0;
  if (path == nullptr || hipGetDeviceCount(&devices) != hipSuccess ||
      devices == 0) {
    std::cout << "skipped: needs a GPU and GUFO_CLEF_2_MODEL\n";
    return kSkipped;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  const auto head =
      reader ? clef::JointHead::Load(*reader, kTokens, &error) : nullptr;
  if (!head) {
    std::cerr << "FAIL: " << error << '\n';
    return 1;
  }
  std::ifstream file(gufo::testing::SourcePath(CLEF_2_GOLDENS_DIR) +
                     "/head.json");
  const auto golden =
      gufo::json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
  const auto request = Request();
  const auto hidden = Hidden();
  float* device = nullptr;
  hipStream_t stream = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&device),
                hidden.size() * sizeof(float)) != hipSuccess ||
      hipMemcpy(device, hidden.data(), hidden.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipStreamCreate(&stream) != hipSuccess) {
    std::cerr << "FAIL: device setup\n";
    return 1;
  }
  int failures = 0;
  // One pass, and passes whose borders cut spans.
  for (const std::uint32_t pass : {kTokens, 1777U}) {
    head->Begin(request);
    for (std::uint32_t at = 0; at < kTokens; at += pass)
      head->Consume(at, std::min(pass, kTokens - at),
                    device + std::size_t{at} * kWidth, stream);
    const auto logits = head->Finish();
    double worst = 0;
    const auto& expected = golden.find("logits")->items();
    if (logits.size() != expected.size()) {
      std::cerr << "FAIL: question count\n";
      return 1;
    }
    for (std::size_t q = 0; q < logits.size(); ++q) {
      if (logits[q].size() != expected[q].size()) {
        std::cerr << "FAIL: option count of question " << q << '\n';
        return 1;
      }
      for (std::size_t o = 0; o < logits[q].size(); ++o) {
        const double difference =
            std::abs(logits[q][o] - expected[q].items()[o].as_double());
        worst = std::isfinite(difference) ? std::max(worst, difference) : 1e9;
      }
    }
    std::cout << "passes of " << pass << ": largest logit difference " << worst
              << '\n';
    if (worst > kLogitError) {
      ++failures;
      std::cerr << "FAIL: above " << kLogitError << '\n';
    }
  }
  (void)hipStreamDestroy(stream);
  (void)hipFree(device);
  return failures == 0 ? 0 : 1;
}

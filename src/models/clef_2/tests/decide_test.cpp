// Whole requests on the Q8_0 GGUF against the official implementation in F32
// (reference/run_official.py). Needs a GPU, GUFO_CLEF_2_MODEL and, for the
// image request, GUFO_CLEF_2_MMPROJ.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <string>

#include "src/models/clef_2/runner.hpp"
#include "tests/support/source_path.hpp"

namespace {

using gufo::json::Value;
constexpr int kSkipped = 77;

/// The probabilities of an answer by option.
std::map<std::string, double> Probabilities(const Value& answer) {
  if (const auto* yes = answer.find("noul"))
    return {{"true", yes->as_double()}, {"false", 1 - yes->as_double()}};
  std::map<std::string, double> out;
  for (const auto& [option, p] : answer.find("probabilities")->members())
    out[option] = p.as_double();
  return out;
}

const std::string& Top(const std::map<std::string, double>& probabilities) {
  return std::ranges::max_element(
             probabilities, {},
             [](const auto& option) { return option.second; })
      ->first;
}

}  // namespace

int main() {
  const char* model = std::getenv("GUFO_CLEF_2_MODEL");
  const char* projector = std::getenv("GUFO_CLEF_2_MMPROJ");
  int devices = 0;
  if (model == nullptr || hipGetDeviceCount(&devices) != hipSuccess ||
      devices == 0) {
    std::cout << "skipped: needs a GPU and GUFO_CLEF_2_MODEL\n";
    return kSkipped;
  }
  std::string error;
  const auto runner = gufo::models::clef_2::CreateRunner(
      {.model_root = model,
       .projector_path = projector == nullptr ? "" : projector,
       .maximum_context_tokens = gufo::models::clef_2::kDefaultContext},
      &error);
  if (!runner) {
    std::cerr << "FAIL: " << error << '\n';
    return 1;
  }
  std::ifstream file(gufo::testing::SourcePath(CLEF_2_GOLDENS_DIR) +
                     "/decide.json");
  const auto golden =
      gufo::json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
  int failures = 0;
  const auto fail = [&](const std::string& what) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  };
  for (const auto& entry : golden.find("requests")->items()) {
    const auto id = entry.member_str("id");
    const auto& request = *entry.find("request");
    if (request.contains("images") && projector == nullptr) {
      std::cout << id << ": skipped without GUFO_CLEF_2_MMPROJ\n";
      continue;
    }
    // The limit per request is about twice the difference of the first
    // qualified run; most of it is the quantization (QUALITY.md).
    const double limit = entry.find("limit")->as_double();
    const auto response = runner->Decide(request);
    if (response.find("usage")->member_size("input_tokens") !=
        entry.member_size("input_tokens"))
      fail(id + ": token count");
    double worst = 0;
    for (const auto& [question, expected] : entry.find("answers")->members()) {
      const auto actual =
          Probabilities(*response.find("answers")->find(question));
      const auto wanted = Probabilities(expected);
      for (const auto& [option, p] : wanted)
        worst = std::max(worst, std::abs(actual.at(option) - p));
      if (Top(actual) != Top(wanted))
        fail(id + "/" + question + ": another answer");
    }
    std::cout << id << ": largest difference " << worst << '\n';
    if (!(worst <= limit))
      fail(id + ": above " + std::to_string(limit));
    // The same request again: nothing of the first may remain.
    if (runner->Decide(request).dump() != response.dump())
      fail(id + ": a repeated request differs");
  }
  return failures == 0 ? 0 : 1;
}

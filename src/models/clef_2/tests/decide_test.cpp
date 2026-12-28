// Whole requests on either GGUF against the official implementation in F32
// (reference/run_official.py). Needs a GPU, GUFO_CLEF_2_MODEL and, for the
// image request, GUFO_CLEF_2_MMPROJ.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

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

/// Answers `requests` as the server does: what a batch leaves is offered again.
/// Returns how many the first batch took.
std::size_t InBatches(gufo::ext::DecisionRunner& runner,
                      std::vector<const Value*> requests,
                      std::vector<std::string>* out) {
  out->assign(requests.size(), "");
  std::size_t first = 0;
  for (std::size_t done = 0; done < requests.size();) {
    const auto rest = std::span(requests).subspan(done);
    const auto taken = runner.DecideBatch(
        rest.first(std::min(rest.size(), runner.MaxBatch())),
        [&](std::size_t index, Value answer, std::exception_ptr failure) {
          auto& text = out->at(done + index);
          if (!text.empty()) {
            text = "answered twice";
            return;
          }
          try {
            if (failure)
              std::rethrow_exception(failure);
            text = answer.dump();
          } catch (const std::exception& e) {
            text = std::string("failed: ") + e.what();
          }
        });
    if (done == 0)
      first = taken;
    done += taken;
  }
  return first;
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
  auto runner = gufo::models::clef_2::CreateRunner(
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
  const bool packs = runner->MaxBatch() > 1;
  int failures = 0;
  // The short requests, longest first, and their answers.
  std::vector<std::pair<std::size_t, const Value*>> short_requests;
  std::map<const Value*, std::string> alone;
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
    // About twice the difference of the first run. It is large for requests
    // with undecided questions, where official BF16 differs too (QUALITY.md).
    // Q4_K_M, the file that cannot pack, has a wider one where it needs it.
    const auto* q4 = packs ? nullptr : entry.find("limit_q4");
    const double limit = (q4 ? q4 : entry.find("limit"))->as_double();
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
    }
    std::cout << id << ": largest difference " << worst << '\n';
    if (!(worst <= limit))
      fail(id + ": above " + std::to_string(limit));
    // The same request again: nothing of the first may remain.
    if (runner->Decide(request).dump() != response.dump())
      fail(id + ": a repeated request differs");
    if (entry.member_size("input_tokens") <= 600 && !request.contains("images"))
      short_requests.emplace_back(entry.member_size("input_tokens"), &request);
    alone[&request] = response.dump();
  }
  std::ranges::sort(short_requests, std::greater{},
                    &std::pair<std::size_t, const Value*>::first);

  // The media that /v1/models lists.
  if (runner->Media().images != (projector != nullptr) || runner->Media().audio)
    fail("it takes images with a projector, and never audio");

  // Requests that arrive together get the same answers. An invalid one gets
  // its own error and takes nothing from the others.
  const Value invalid = Value::object();
  std::vector<const Value*> requests;
  for (const auto& [size, request] : short_requests)
    requests.push_back(request);
  const auto check = [&](gufo::ext::DecisionRunner& used,
                         const std::vector<const Value*>& offered,
                         std::size_t taken, const std::string& what) {
    std::vector<std::string> answers;
    const auto first = InBatches(used, offered, &answers);
    if (first != (packs ? taken : 1))
      fail(what + ": the first batch took " + std::to_string(first));
    for (std::size_t i = 0; i < offered.size(); ++i) {
      const bool same = offered[i] == &invalid
                            ? answers[i].starts_with("failed: ")
                            : answers[i] == alone.at(offered[i]);
      if (!same)
        fail(what + ": request " + std::to_string(i) + ": " + answers[i]);
    }
  };
  check(*runner, requests, requests.size(), "together");
  requests.insert(requests.begin() + 1, &invalid);
  check(*runner, requests, 1, "an invalid request second");
  requests.erase(requests.begin() + 1);

  // A context below the sum of the requests: the pass takes what fits.
  runner.reset();
  const auto small = gufo::models::clef_2::CreateRunner(
      {.model_root = model, .maximum_context_tokens = 700}, &error);
  if (!small) {
    std::cerr << "FAIL: " << error << '\n';
    return 1;
  }
  std::size_t rows = 0;
  std::size_t fit = 0;
  for (const auto& [size, request] : short_requests) {
    if (rows += size; rows > 700)
      break;
    ++fit;
  }
  if (fit < 2 || fit == short_requests.size())
    fail("the short requests do not fill a context of 700 tokens");
  check(*small, requests, fit, "a small context");
  return failures == 0 ? 0 : 1;
}

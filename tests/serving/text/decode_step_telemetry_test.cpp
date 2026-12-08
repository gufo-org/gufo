#include <iostream>
#include <stdexcept>
#include <string>

#include "src/ext/text.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/step_result.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Run() {
  gufo::ext::TextDecodeStep step;
  step.draft_rounds = 2;
  step.draft_tokens = 9;
  step.draft_accepted_tokens = 5;
  step.draft_verified_tokens = 7;
  step.prefix_cold_misses = 3;
  step.tail_cold_misses = 2;
  step.prefix_stall_nanoseconds = 11'000'000;
  step.tail_stall_nanoseconds = 4'000'000;

  gufo::server::TextGenerationBackend::Result result;
  gufo::server::AccumulateDecodeStep(result, step);
  Require(result.draft_tokens == 9 && result.draft_accepted_tokens == 5 &&
              result.draft_verified_tokens == 7,
          "draft counters did not reach the request result");
  Require(result.prefix_cold_misses == 3 && result.tail_cold_misses == 2 &&
              result.prefix_stall_nanoseconds == 11'000'000 &&
              result.tail_stall_nanoseconds == 4'000'000,
          "SSD step counters did not reach the request result");

  result.prompt_tokens = 10;
  result.prefill_tokens = 10;
  result.completion_tokens = 8;
  const std::string log = gufo::server::GenerationLogDetails(result);
  for (const auto* field :
       {"prefix_cold_misses=3", "tail_cold_misses=2", "prefix_stall_ms=11.0",
        "tail_stall_ms=4.0", "draft_proposed=9", "draft_verified=7"}) {
    if (log.find(field) == std::string::npos)
      throw std::runtime_error(std::string("log omitted ") + field + ": " +
                               log);
  }
  std::cout << "decode_step_telemetry_test: PASS\n";
}

}  // namespace

int main() {
  try {
    Run();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "decode_step_telemetry_test: " << error.what() << '\n';
    return 1;
  }
}

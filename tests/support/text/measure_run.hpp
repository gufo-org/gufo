#ifndef GUFO_TESTS_SUPPORT_TEXT_MEASURE_RUN_HPP_
#define GUFO_TESTS_SUPPORT_TEXT_MEASURE_RUN_HPP_

#include <cstddef>
#include <string_view>

#include "src/runtime/sampling/sampling.hpp"
#include "tests/support/text/text_generation_backend.hpp"

namespace gufo::cli {

/// What a benchmark run does with the prompt cache.
struct RunCache {
  bool reuse = false;
  bool capture = false;
};

/// One run of `gufo bench`, as `Engine::measure` in
/// src/cli/dispatch/src/text_engine.rs asks for it.
inline server::TextGenerationBackend::Result MeasureRun(
    server::TextGenerationBackend& backend, std::string_view prompt,
    std::size_t tokens, const sampling::SamplingConfig& sampling,
    RunCache cache) {
  return backend
      .start_complete(prompt, tokens, sampling, {}, /*stream_output=*/false,
                      /*ignore_eos=*/true, "bench", {}, false,
                      /*cache_prompt=*/cache.reuse, /*cache_persist=*/false,
                      /*cache_capture=*/cache.capture)
      ->Wait();
}

}  // namespace gufo::cli

#endif  // GUFO_TESTS_SUPPORT_TEXT_MEASURE_RUN_HPP_

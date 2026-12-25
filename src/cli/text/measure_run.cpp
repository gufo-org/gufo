#include "src/cli/text/measure_run.hpp"

namespace gufo::cli {

server::TextGenerationBackend::Result MeasureRun(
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

#ifndef GUFO_CLI_TEXT_MEASURE_RUN_HPP_
#define GUFO_CLI_TEXT_MEASURE_RUN_HPP_

#include <cstddef>
#include <string_view>

#include "src/runtime/sampling/sampling.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::cli {

/// What a benchmark run does with the prompt cache. Without `capture` it takes
/// no checkpoint, which could split a prefill pass.
struct RunCache {
  bool reuse = false;
  bool capture = false;
};

/// One run of `gufo bench` on a loaded backend: no answer text and no end of
/// text. It has a source file of its own, so a test can link it without the
/// extension registry that the commands need.
server::TextGenerationBackend::Result MeasureRun(
    server::TextGenerationBackend& backend, std::string_view prompt,
    std::size_t tokens, const sampling::SamplingConfig& sampling,
    RunCache cache);

}  // namespace gufo::cli

#endif  // GUFO_CLI_TEXT_MEASURE_RUN_HPP_

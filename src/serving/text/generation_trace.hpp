#ifndef GUFO_SERVING_TEXT_GENERATION_TRACE_HPP_
#define GUFO_SERVING_TEXT_GENERATION_TRACE_HPP_

#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/scheduled_text_request.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server {

struct GenerationTrace {
  json::Value record;
  std::string prompt;
  /// The end offset of each piece delivered to the consumer, which the
  /// output parser read one at a time.
  std::vector<std::size_t> piece_ends;
};

GenerationTrace StartGenerationTrace(
    const detail::ScheduledRequest& request, const TextModelRunner& runner,
    std::optional<TextGenerationBackend::InitialOutputState> initial);

void WriteGenerationTrace(GenerationTrace trace,
                          const TextGenerationScheduler::Result& result,
                          const std::exception_ptr& failure);

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_GENERATION_TRACE_HPP_

#ifndef GUFO_SERVER_GENERATION_TRACE_HPP_
#define GUFO_SERVER_GENERATION_TRACE_HPP_

#include <gufo/text_scheduler.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::server::detail {

struct SchedulerLane;

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
};

/// Keeps the record in `lane`. Call it on the submitting thread, in the
/// request's Trace::RequestScope, before the scheduler takes the prompt.
void StartTrace(SchedulerLane& lane, std::uint64_t id, std::size_t token_limit);
/// Writes the record of `lane`, if it has one. `piece_ends`: the end of each
/// piece delivered to the consumer, which the output parser read one at a
/// time.
void EndTrace(SchedulerLane& lane, const GufoSchedulerEvent& end,
              bool cancelled, std::span<const std::size_t> piece_ends);

}  // namespace gufo::server::detail

#endif  // GUFO_SERVER_GENERATION_TRACE_HPP_

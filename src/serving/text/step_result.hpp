#ifndef GUFO_SERVING_TEXT_STEP_RESULT_HPP_
#define GUFO_SERVING_TEXT_STEP_RESULT_HPP_

namespace gufo::server {

/// Adds one decode step's speculative, lookup and expert-streaming counters to
/// the request's accumulated result. The fields are identical on the runner's
/// step and on the result, so the scheduler keeps one accumulation site here
/// instead of repeating it in every scheduling path.
template<typename Result, typename Step>
inline void AccumulateDecodeStep(Result& result, const Step& step) {
  result.draft_rounds += step.draft_rounds;
  result.draft_tokens += step.draft_tokens;
  result.draft_accepted_tokens += step.draft_accepted_tokens;
  result.draft_verified_tokens += step.draft_verified_tokens;
  result.lookup_tokens += step.lookup_tokens;
  result.lookup_accepted_tokens += step.lookup_accepted_tokens;
  result.prefix_cold_misses += step.prefix_cold_misses;
  result.tail_cold_misses += step.tail_cold_misses;
  result.prefix_stall_nanoseconds += step.prefix_stall_nanoseconds;
  result.tail_stall_nanoseconds += step.tail_stall_nanoseconds;
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_STEP_RESULT_HPP_

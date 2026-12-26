#ifndef GUFO_SCHED_PREFILL_UNIT_HPP_
#define GUFO_SCHED_PREFILL_UNIT_HPP_

#include <cstddef>

namespace gufo::sched {

/// The text scheduler's prompt granularity. A prompt within it runs unsplit
/// beside decoders, a layered pass gets at most one group per unit of its
/// tokens (arXiv 2510.08055, section 4.4), and a long prompt alone stops after
/// each unit while a short peer or a capture waits. While a session is free, a
/// lone prompt keeps the profile's pass width, so an arrival waits at most one
/// such pass.
inline constexpr std::size_t kPrefillUnitTokens = 512;

}  // namespace gufo::sched

#endif  // GUFO_SCHED_PREFILL_UNIT_HPP_

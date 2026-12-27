#ifndef GUFO_SERVER_SCHEDULER_POLICY_HPP_
#define GUFO_SERVER_SCHEDULER_POLICY_HPP_

#include <chrono>
#include <cstddef>

#include "src/runtime/sched/prefill_unit.hpp"

namespace gufo::server {

inline constexpr std::size_t kDefaultMaxOutputBytes =
    static_cast<std::size_t>(1024) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytes =
    static_cast<std::size_t>(64) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytesTotal =
    static_cast<std::size_t>(256) * 1024;

struct TextSchedulerPolicy {
  /// Internal cadence; idle monitoring performs no work during inference.
  std::chrono::milliseconds device_probe_interval{std::chrono::seconds(5)};
  /// Internal bound after which a still-queued stream reports its start, so
  /// transports can keep the connection alive while it waits.
  std::chrono::milliseconds stream_start_delay{std::chrono::seconds(5)};
  std::size_t max_pending_requests{16};
  std::size_t max_pending_requests_per_client{4};
  std::size_t max_output_bytes_per_request{kDefaultMaxOutputBytes};
  std::size_t max_buffered_output_bytes_per_request{
      kDefaultMaxBufferedOutputBytes};
  std::size_t max_buffered_output_bytes_total{
      kDefaultMaxBufferedOutputBytesTotal};
  std::chrono::milliseconds request_timeout{0};
  /// A scheduler that has work but starts no work unit and completes no
  /// pending capture for this long is reported as a lost device. Zero
  /// disables it.
  std::chrono::milliseconds stall_timeout{0};
  bool log_progress{false};
  /// Internal prompt granularity of the scheduling policy
  /// (sched::kPrefillUnitTokens); tests shrink it to keep prompts small.
  std::size_t prefill_unit_tokens{sched::kPrefillUnitTokens};
  /// How often an idle scheduler lets the pool return memory only running
  /// work holds (TextRunnerPool::Idle): a /proc/meminfo read when nothing is
  /// held.
  std::chrono::milliseconds idle_interval{std::chrono::seconds(1)};
  /// A restore that would stop running decoders longer than this, and longer
  /// than `restore_beside_rounds` of their decode rounds, copies beside them
  /// instead (RunBesideDecoders). Shorter ones run inline: a worker hands them
  /// back only after the current decode round, so a restore shorter than a
  /// round would wait longer for it than it stops the decoders. A 224 MB
  /// DeepSeek restore beside its decode rounds raised that request's TTFT
  /// from 0.10 to 0.15 s and shortened no pause.
  std::chrono::microseconds restore_beside_decoders_after{
      std::chrono::milliseconds(10)};
  double restore_beside_rounds{1.0};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_SCHEDULER_POLICY_HPP_

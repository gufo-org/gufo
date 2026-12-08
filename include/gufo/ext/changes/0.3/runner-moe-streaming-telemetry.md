# Runner MoE streaming verification telemetry

Extend `ext::TextDecodeStep` with the MoE streaming verification counters:
- `draft_verified_tokens`: drafted proposals inside the verified prefix; it
  equals `draft_tokens` unless a runner truncates verification.
- `prefix_cold_misses` and `tail_cold_misses`: cold expert demand reads during
  speculative verification, split at the accepted prefix.
- `prefix_stall_nanoseconds` and `tail_stall_nanoseconds`: hard-read stall time
  behind those two halves.

The fields default to zero, so runners that do not stream experts keep their
existing behavior. Serving aggregates the counters into its per-request
result and generation log. Extensions must rebuild against the updated text
runner interface.

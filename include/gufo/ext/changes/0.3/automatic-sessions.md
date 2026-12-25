# Automatic session count

Additive (`src/ext/text.hpp`): a server started without `--sessions` opens the
number of sessions the provider names.

- `TextProvider::default_sessions` is that number, 1 unless set. A provider
  raises it when a lone request is as fast with several sessions open and its
  runner reports `TextRunnerResourceClaim::demand_mapped_state_bytes`. The host
  opens fewer where they do not fit, and one when no state is demand-mapped.
- A streamed model's experts stay in memory beside several sessions, as beside
  one: `expert_stream::Store::FullGrantBytes()` is the grant that caches them
  all, and the sessions share what it leaves.
- `TextSchedulingProfile::pass_tokens` bounds a lone prompt only while another
  request is likely to arrive (requests ran side by side within the last
  minute), no longer whenever a session is free. A lone prompt otherwise takes
  the runner's own widest passes with several sessions, as with one.
- `TextRunnerOptions::automatic_sessions` tells the runner factory that
  `session_count` is that number rather than one the user asked for. The host
  may create fewer states than `session_count` then.

Migration: none. Both members are appended after the existing ones, so
positional and designated initialization keep compiling after rebuilding, and a
provider that sets neither keeps one session.

# Prompts inside another prompt's pass

Additive (`src/runtime/sched/profile.hpp`, `src/ext/text.hpp`): a runner may let
short prompts prefill between the layers of a longer one's pass.

- `TextSchedulingProfile::nested_prefill_groups` is the number of layer groups
  between which other sessions may prefill, normally one per layer. Zero, the
  default, keeps a prompt that arrives during a pass waiting for its end.
- `TextRunnerState::SetPrefillYield` takes a third, optional argument, and
  `TextRunnerState::WantsPrefillYield()` asks it: a runner with
  `nested_prefill_groups` calls it once at every layer boundary, and drains the
  device and yields only where it returns true.

Migration: none. The field is appended after the existing ones, and a runner
that leaves it zero gets the calls it got before. A runner that sets it must keep
a prompt pass's scratch intact while another session's pass runs inside it.

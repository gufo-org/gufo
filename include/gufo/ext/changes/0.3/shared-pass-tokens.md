# Shorter prefill passes beside decoders

Additive: `TextSchedulingProfile::shared_pass_tokens`
(`src/runtime/sched/profile.hpp`) bounds the prompt tokens of one pass while
other sessions decode. It is for runners that cannot split a pass into layer
groups. A prompt with nobody to stall keeps `pass_tokens`. The default, zero,
keeps `pass_tokens` in both cases.

Migration: none.

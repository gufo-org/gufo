# Minimum prompt length for checkpoints

Additive: `TextRunnerRamCacheOptions::min_prompt_tokens`
(`include/gufo/ext/text.hpp`), default 0. The text pool keeps no RAM or disk
checkpoint for prompts shorter than it; they still reuse retained checkpoints
and their session's live state. `ParseRamCacheOption` leaves it at 0.

Migration: none.

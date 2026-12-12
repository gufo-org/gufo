# Shared prefix checkpoints

Additive: `TextPreparedPrompt::shared_prefix_tokens` (`src/ext/text.hpp`)
ends the prefix new conversations are expected to repeat verbatim, such as
leading system turns, or is zero for none, the default. The prompt cache may
keep a checkpoint there so the next conversation resumes at its end. No
existing declaration changes.

Migration: none. Runners that leave it zero keep the previous behavior.

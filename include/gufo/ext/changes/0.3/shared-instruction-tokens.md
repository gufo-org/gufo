# Shared instruction checkpoints

Additive: `TextModelRunner::SharedInstructionTokens` (`src/ext/text.hpp`)
reports where a prompt's leading instructions (a system message) end, or zero
for none; the default returns zero. The runner pool keeps a cache checkpoint
there when the instructions span 1,024 tokens or more. No existing declaration
changes.

Migration: none.

# The media a decision model accepts

Additive: `DecisionRunner::Media()` (`src/ext/decision.hpp`) returns a new
`DecisionMedia` with `images` and `audio`. `/v1/models` lists exactly those
beside text. The default is both for a runner whose `Multimodal()` is true and
none for others, as listed before.

`MemoryNeed::later_bytes` (`src/ext/memory_need.hpp`) now also stands for what an
engine on the NPU opens at the first request that needs it. Its type and default
do not change.

Migration: none. A runner that accepts images but no audio, or audio but no
images, should override `Media()`.

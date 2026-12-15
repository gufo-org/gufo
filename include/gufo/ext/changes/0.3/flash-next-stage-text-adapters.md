# Flash-Next text LoRA for extension stages

Custom stages and weight sources still refuse text LoRA by default. To opt in, return `kTextAdapters` from `ext::qwen::qwen4exp::Stages::Hooks()`. A custom weight source alone cannot opt in. The engine refuses adapters on a Hadamard-folded base or when it cannot read the base GGUF metadata. Steering and routed expert updates still require the built-in traversal.

Keep the base tensor names, shapes and basis. `Linear` and `LinearGroup` must leave the input intact and write plain F32 projections on the stage stream. Both attention stages must call their defaults. A custom `MoeFfn` can delegate to the default or `SharedExpert`, or call `DefaultStages::AddAdapter(ctx, id, x, out, rows)` on its own shared projections. Apply the gate and up updates before SwiGLU and the down update after the down projection. Call it once per projection with the unmodified context and all rows of the `MoeFfn` call, and never between a side `SharedExpert` and `JoinSide`, since the update's scratch is shared. On an adapted pass the engine rejects partial calls and any site claimed twice, whether through `AddAdapter` or a delegated default, and fails the pass if the stage skips a shared update active in that pass. The check proves coverage, not that the right buffers were passed.

Additive: `gufo/ext/families/qwen/models/flash_next/stages.hpp` adds `StageHook::kTextAdapters` and `DefaultStages::AddAdapter`. Stages that do not set the bit keep today's refusal and behavior. The header is a no-promise `families/` path, so the earlier read of `Hooks()` below does not advance the series.

Migration: Gufo reads `Hooks()` once at model load, before `Attach`. Make sure the mask does not depend on attachment state.

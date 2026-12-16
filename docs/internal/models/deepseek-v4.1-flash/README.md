# DeepSeek V4.1 Flash implementation notes

Developer detail behind the [public model page](../../../models/deepseek-v4.1-flash.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md) · [ROCm](ROCM.md)

The engine lives in `src/models/deepseek41flash/`; its sources and their
provenance are listed in
[UPSTREAM.md](../../../../src/models/deepseek41flash/UPSTREAM.md). Tools for the
oracle, the Engram tables and the expert-store sidecars are in
`tools/models/deepseek41flash/`.

## Text adapters

`--lora` accepts factors for `blk.N.attn_output_b.weight`,
`blk.N.ffn_down_shexp.weight`, `blk.N.ffn_down_exps.weight` and (on the Engram
layers) `blk.N.engram_kv.weight`, and refuses a file with any other tensor. A
routed expert pair must have as many experts as the loaded model. DSpark keeps
its original weights; the adapted target verifies its proposals.

Prefill adds a token's six routed updates to the shared expert's output in one
launch; decode and verification update each routed row. Neither groups rows by
expert, so a pair above rank 4 does not get the grouped F16 matrix kernel in
prefill. Sessions verify in one pass only when their selections match.

A request whose adapted logits are not finite fails on its own. A scale large
enough to overflow the residual usually does not reach that check: the norms
flatten it to equal logits, and the reply is garbage.

`deepseek41flash.text_lora` checks each projection, batching and failures on a
real model named by `GUFO_DS41_MODEL`.

## Evidence

`artifacts/oracle/` holds the token ids of the 3K and 18.5K teacher-forced
texts and the oracle's scores on them for `UD-IQ2_XXS` with each Engram table.
`artifacts/bench.json` holds the benchmark card's measurements.
`artifacts/tp2/` holds the [TP2 pair](ROCM.md#tp2-pair) benchmark runs and
the one-host runs beside them.

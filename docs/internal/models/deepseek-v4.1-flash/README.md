# DeepSeek V4.1 Flash implementation notes

Developer detail behind the [public model page](../../../models/deepseek-v4.1-flash.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md) · [ROCm](ROCM.md)

The engine lives in `src/models/deepseek41flash/`; its sources and their
provenance are listed in
[UPSTREAM.md](../../../../src/models/deepseek41flash/UPSTREAM.md). Tools for the
oracle, the Engram tables and the expert-store sidecars are in
`tools/models/deepseek41flash/`.

## Evidence

`artifacts/oracle/` holds the token ids of the 3K and 18.5K teacher-forced
texts and the oracle's scores on them for `UD-IQ2_XXS` with each Engram table.
`artifacts/bench.json` holds the benchmark card's measurements.
`artifacts/tp2/` holds the [TP2 pair](ROCM.md#tp2-pair) benchmark runs and
the one-host runs beside them.

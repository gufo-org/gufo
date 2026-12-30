# Benchmarks

Every model's measured speed, against its reference project, is on the
[benchmarks page](https://gufo.blog/benchmarks). This page explains what the
numbers mean and how to measure your own.

## What is measured

Every number comes from a release-mode build on an AMD Strix Halo with 128 GiB
of memory, unless its table names another machine, and each one carries the
date it was measured. Some Strix Halo rows are copied from Gorgon Halo runs;
each model's benchmark card names them. Each model has
its own page there, such as
[Qwen3.8 Flash-Next](https://gufo.blog/benchmarks/qwen3-8-flash-next),
generated from the results file the model keeps.

- **Prefill** (pp) is how fast Gufo reads the prompt, in tokens per second.
  Text models use a 2,048-token prompt.
- **Decode** (tg) is how fast it writes the answer: 128 generated tokens per
  request, with thinking off and greedy decoding.
- **Concurrent** rows run several requests at once and add up their decode
  speeds.
- **Depth** rows start from a long conversation already in the context, because
  decoding slows as the context grows.

Measurements go through the HTTP server, as a client would see them, and
repeat the same workload on the reference project of each model: llama.cpp
for the Qwen, Inkling 2 Mini and DeepSeek models. A comparison the reference
can't run is marked N/A; a cell still being measured is marked TODO.

Speculative modes are faster on text that is easy to predict. The tables say
when a row includes repetitive output, so a peak isn't mistaken for a typical
rate.

## Quality comes first

A speedup counts only if the output stays correct. Each model has a quality
report that compares Gufo with an independent implementation of the original
model, token by token, and checks that speculative decoding with greedy
sampling produces exactly the autoregressive output. The model pages link to
these reports.

## Measure your own

`gufo bench` measures a model without a server, in the style of llama.cpp's
`llama-bench`:

```sh
gufo bench --model "$MODEL" --n-prompt 2048 --n-gen 128
gufo bench --model "$MODEL" --n-prompt 2048 --n-gen 128 --n-depth 32768
```

For results comparable with the published ones, use a release build, close
other GPU work, and let the machine cool between runs, because sustained load
lowers its clock speeds. Run each case a few times and compare medians.

The full method, the benchmark driver and the reference builds are in the
[benchmark methodology](internal/benchmarks.md).

# Qwen3-Reranker-0.6B implementation notes

Developer detail behind the [public model page](../../../models/qwen3-reranker-0.6b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Forward pass](FORWARD.md) · [Experiments](EXPERIMENTS.md)

Supported target: `Qwen/Qwen3-Reranker-0.6B` revision `e61197ed45024b0e`, the
single-file BF16 `model.safetensors` with its tokenizer files
(`models.lock.json`), or the pinned Q8_0 GGUF published by ggml-org, not
Qwen
(`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` revision `a02f48bb`, file
`qwen3-reranker-0.6b-q8_0.gguf`) with the same tokenizer files. The probe claims a directory whose `config.json` names
`Qwen3ForCausalLM`, that holds `model.safetensors` or the GGUF (holding both
is an ambiguous-weights error), and whose
`chat_template.jinja` (or README, or directory name) marks it as the reranker;
a plain Qwen3 language model is not claimed. Resolve then refuses any shape
other than 28 layers, hidden 1,024, 16 query and 8 KV heads of 128,
intermediate 3,072 and tied embeddings.

## Origin

The engine, kernels, prompt and tests come from the MIT-licensed
`headbouyJB/qwen3-reranker-gufo` extension at `c9fe5fd` (0.1.0), built
against Gufo `f79f98a0`. Its authors contribute it here under Gufo's license.
The bf16 GEMM is derived from Gufo's blocked BF16 WMMA GEMM
(`tools/bench/bf16_gemm_bench.hip`); the first attention kernel was Gufo's
Qwen3.8 WMMA causal kernel (`src/families/qwen/kernels/attention_wmma.hip`),
since replaced by the packed kernel in `hip/rr_attn.hpp`. The golden passages
are sections of Gufo's own documentation at `c14cef2d`. Changes made here:

- Layout and names: sources at the model root, `gufo::models::qwen3_reranker`,
  repository include paths, 80-column format. No arithmetic changed.
- `config.json`, the probe and the safetensors header are read with the core
  readers (`gufo/ext/json.hpp`, `gufo/ext/safetensors.hpp`) instead of a
  private JSON parser.
- No runtime environment variables. The micro-batch budget is fixed at 49,152
  tokens and 98,304 attention key slots,
  the shared prefix and the last-layer trim are always on, and the
  pre-canonical tiling path is gone. A request's `truncate` alone decides
  whether an over-length pair is cut. Profiling and margin dumps moved to
  `qwen3_reranker_bench`.
- The prompt frame is built from the shared Qwen control tokens
  (`kImStart`, `kImEnd`); the rendered text is checked against
  `tests/goldens/render.json` from `reference/run_official.py`.
- The query, instruction and document are tokenized as text: a control-token
  string in them is not a control token, unlike the model card's snippet
  (FORWARD.md, "Prompt"). The goldens follow (`run_official.py refresh`).
- Tests take `--model` on the command line and the goldens directory is
  compiled in, as for Inkling 2 Mini.
- The host and HIP tiers link `gufo_core`.

## Serving

`provider.cpp` registers the rerank provider; on a build without HIP,
`extension.cpp` registers probe and resolve only, so `gufo diagnose` and the
probe work without a GPU.

The runner (`runner.cpp`) takes the whole request in one call:

1. Joins each input's text parts; an image, audio or video part is
   `kUnsupportedInput`, naming the input.
2. Builds every pair's prompt on up to 8 threads (tokenizing is stateless).
   A pair over 8,192 tokens is `kInputTooLong` with `failed_index`, unless
   the request sets `truncate`.
3. Tokenizes the template head through `<Document>:` once and shares it when
   every pair starts with exactly those tokens and its canonical boundary has
   that length; otherwise every pair runs its own prefix. The scores are the
   same bits either way.
4. Scores all pairs under one device mutex (one request on the GPU at a
   time) and returns `sigmoid(margin)` in fp32.

A HIP error that leaves the device unusable (illegal address, launch failure,
device gone, ...) is `kDeviceLost`; the runner then refuses every later
request and reports `device_lost()`. Other HIP errors are `kFailed`.
Cancellation is polled between layers.

## Numerical contract

The forward pass is in [FORWARD.md](FORWARD.md). Every speed change keeps each
output bit: the byte gate dumps the fp32 margins of all 447 golden pairs and
compares their bit patterns with the previous build's.

```sh
for s in g120 g40 long; do
  qwen3_reranker_bench --model DIR --ids src/models/qwen3_reranker/tests/goldens/$s/hf_ids.json \
    --out new/$s.json
done
python3 src/models/qwen3_reranker/tests/oracle/bytecmp.py old new
```

Any difference fails. A deliberate change of the arithmetic instead
re-qualifies against the tolerances in [QUALITY.md](QUALITY.md) and starts a
new baseline.

## Tests and tools

| Target | What it checks |
| --- | --- |
| `qwen3_reranker_probe_test` | Probe and resolve on synthetic model directories (CPU, CTest `qwen3_reranker.probe`) |
| `qwen3_reranker_prompt_test [--model DIR]` | Rendered template text against `tests/goldens/render.json` (CPU, CTest `qwen3_reranker.prompt`); with a model (`--model` or `GUFO_QWEN3_RERANKER_MODEL`, as in the `qwen3-reranker-gpu` run) also the token IDs of all 447 golden pairs against the HF tokenizer, including the 705-token NFD pair, truncation and special tokens in documents |
| `qwen3_reranker_engine_test --model DIR [--full] [--max-tokens N]` | GPU: accuracy and rank rules against the fp32 reference on the three golden sets, and every guarantee in [QUALITY.md](QUALITY.md#exactness-guarantees) bit for bit; `--full` adds the 8,192-token pairs. CTest `qwen3_reranker.engine` (label `qwen3-reranker-gpu`) runs it with `--full` and the model directory in `GUFO_QWEN3_RERANKER_MODEL`, and skips without one |
| `qwen3_reranker_bench --model DIR --ids IDS` | GPU: timing (`--repeat`, `--replicate`, `--profile` per stage), margin dumps (`--out`) for the byte gate, and the variations the guarantees cover (`--batch`, `--no-trim`, `--order`, `--shared-prefix`) |
| `tests/oracle/bytecmp.py A B` | Byte gate between two dumps or two directories of dumps |
| `tests/oracle/compare_ref.py DUMP REF PAIRS` | A dump against the fp32 reference: error statistics, top-1, top-5, Kendall tau |
| `reference/run_official.py` | `render`: the template goldens; `goldens`: the golden sets from the HF tokenizer and fp32 transformers runs; `refresh`: the token IDs from the committed pairs, and the fp32 transformers margins of every pair whose IDs changed (or of all, with `--all`) |

The engine test and the prompt test's token checks need the model: Devlab
runs `qwen3-reranker-gpu` from the checked package, with the model directory
in `GUFO_QWEN3_RERANKER_MODEL`, when the model's paths change and on release
runs. Both read the goldens through `tests/support/source_path.hpp`, so the
bundle's copy is found off the build host. PR CI
builds the host code with HIP off and runs the two CPU tests; Windows builds
run in `devlab-windows` and releases.

## Possible improvements

Exact, not done yet:

- **GEMM epilogue latency.** About 20 µs per block of latency-bound epilogue
  work that one block per CU cannot hide (qkv takes 288 ms on the
  40 × 1,070 request); see [EXPERIMENTS.md](EXPERIMENTS.md#open).
- **Attention.** 54% of its ceiling, bound by the register file (4 waves per
  SIMD), LDS reads, the diagonal VALU step (16 ms) and one barrier per 32-key
  chunk.
- **4B and 8B.** Sharded safetensors and the other shapes; the 8B has its own
  `lm_head`.

Not exact, not taken: f16 GEMM inputs (rounds 75,227 projection weights),
hipBLASLt (its algorithm choice follows the batch); see
[EXPERIMENTS.md](EXPERIMENTS.md#not-taken).

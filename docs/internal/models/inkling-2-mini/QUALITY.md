# Inkling 2 Mini quality

Strix Halo (gfx1151, ROCm 10.1), Unsloth `UD-Q4_K_XL` revision `8078d149`,
Gufo `94ef8903` and later (November 24, 2026) unless noted.

## Logits against llama.cpp

Teacher forcing over the first 9,300 WikiText-2 test tokens against llama.cpp
`94f3af3d0` on the CPU backend, same GGUF (llama.cpp's `inkling2_loop`
layout). KL over the reference's top 64 plus a tail bucket; lower is better.

| Engine | mean KL | max KL | top-1 |
| --- | --- | --- | --- |
| Gufo prefill path | 1.593e-3 | 0.179 | 97.96% |
| Gufo decode path (one token per call) | 1.609e-3 | | 98.11% |
| llama.cpp HIP backend, same file | 1.832e-3 | | 97.87% |

| Positions | Gufo prefill | Gufo decode | llama.cpp HIP |
| --- | --- | --- | --- |
| 0–1,023 | 1.134e-3 | 1.049e-3 | 1.469e-3 |
| 1,024–4,095 | 1.526e-3 | 1.585e-3 | 1.602e-3 |
| 4,096–8,191 | 1.676e-3 | 1.635e-3 | 2.001e-3 |
| 8,192–9,299 | 1.893e-3 | 2.095e-3 | 2.181e-3 |

The chunk-invariant prefill (below) changed the prefill path from 1.554e-3
(max 0.254, top-1 98.02%); the ranges move both ways, so it reads as rounding
noise. The router and loop-controller decode copies are exact BF16; the
imported extension's F16 copies scored the same within noise.

```sh
inkling2_oracle --model GGUF --text wiki.test.raw --n 9300 --tokenize-only --ids-out ids.bin
llama_dump GGUF ids.bin ref.bin 16 512            # tests/oracle/llama_dump.cpp, CPU, ~20 min
inkling2_oracle --model GGUF --ids ids.bin --ref ref.bin --n 9300 --out ours.bin [--single]
python3 src/models/inkling2/tests/oracle/compare_dumps.py ref.bin ours.bin 1024 4096 8192
```

### Text adapters

On December 12, 2026, the updated [factor storage rule](../../../cli/text.md) put all 98 AtomicChat Uncensored tensors in F16, with two values rounding to zero in two tensors. On the rank-512 build, `inkling2_dflash2_lora_test` accepted 22 of 30 greedy and 18 of 27 sampled drafts with AtomicChat, and 8 of 26 greedy and 10 of 27 sampled drafts with the converted rank-100 electroglyph adapter. The 49-site generated test reached 7.61e-8 maximum absolute error. Earlier results below used the previous cutoff.

On December 12, 2026, the indexed tile build before the revised F16 storage cutoff passed `inkling2_text_lora_test` with rank 16 at the first routed down projection and the first attention output. Across 49 sites, the small-row oracle measured at most 7.613e-8 absolute error for FP32 outputs and combines; F16 pair rows passed their separate rounding bound. The 520-token prefill matched across 511/512 splits, and a checkpoint at token 300 of 600 matched a prefill stopped there. With AtomicChat Uncensored (rank 1), `inkling2_dflash2_lora_test` accepted 21 of 35 greedy and 19 of 27 sampled drafts on the adapted target.

On December 12, 2026, the dense tile build before the revised F16 storage cutoff passed `inkling2_text_lora_test`. The fixture's `blk.0.attn_output` is now rank 16, so it splits in decode and takes the F16 tile in prefill. The maximum absolute error was 7.873e-8 across 49 sites at ranks 1, 2, 3 and 16 (small-row oracle). The 520-token prefill was identical across 511/512 splits, and split decode overwrote all 16 rank entries of the slot's scratch. With AtomicChat Uncensored (rank 1), `inkling2_dflash2_lora_test` passed with 21 of 35 greedy and 19 of 27 sampled drafts accepted on the adapted target.

On December 12, 2026, the split decode build before the revised F16 storage cutoff passed `inkling2_text_lora_test` with a maximum absolute error of 7.7645e-8 across 49 generated sites at ranks 1, 2, 3 and 8. The only rank-8 site, `blk.0.attn_output`, replaced all eight NaNs in the slot’s scratch with finite values during single-token decode. With AtomicChat Uncensored, `inkling2_dflash2_lora_test` passed with 21 of 35 greedy and 19 of 27 sampled drafts accepted on the adapted target.

As of December 11, 2026: the same comparison with a GGUF LoRA applied on both
sides (llama.cpp `1579b025`, CPU backend; Gufo `712900ff`) over 512 tokens of
English documentation prose. "Pi" is a GGUF holding only the `attn_output`
factor tensors (rank 48) and the metadata of AtomicChat's published
`Inkling-2-Mini-Pi-LoRA-F16.gguf`; Gufo rejects that file's `attn_q`, `attn_k`
and `attn_v` factors. The synthetic adapters are seeded rank-8 Gaussian
factors for `token_embd` and every block's `ffn_down_exps`; the strong ones
have four times the update.

| Adapter | Gufo prefill | Gufo decode path | Gufo prefill against stock llama.cpp |
| --- | --- | --- | --- |
| none | 2.633e-3 | 2.914e-3 | |
| Pi `attn_output` | 2.752e-3 | 2.897e-3 | 1.560e-2 |
| synthetic | 2.064e-3 | 1.858e-3 | 4.025e-3 |
| synthetic, strong | 3.304e-3 | 3.368e-3 | 1.804e-2 |
| synthetic, strong, second seed | 2.807e-3 | | 1.655e-2 |

Mean KL; top-1 agreement stays between 98.05% and 99.02%. Against the adapted
reference, Gufo's error stays near the stock 2.6e-3 to 2.9e-3, while the
update moves the logits about 2 to 6 times as far. Over 128-token ranges the
stock error alone varies from 6.9e-4 to 4.2e-3; the strong adapter's higher
mean comes from its last range (6.1e-3, one position at 0.146), and its
second seed does not repeat it. `inkling2_text_lora_test` checks each update
kernel against an FP64 reference of the factors (maximum absolute error
7.90e-8).

```sh
llama_dump GGUF ids.bin ref.bin 16 512 - 0 ADAPTER.gguf
inkling2_oracle --model GGUF --ids ids.bin --ref ref.bin --n 512 --out ours.bin --lora ADAPTER.gguf [--single]
```

## Tokenizer and template

The whole WikiText-2 test set tokenizes to the same 312,991 ids as
`llama-tokenize`. `inkling2_text_test` passes 8,354 tokenizer goldens (HF
tokenizer) and chat-template goldens (`transformers`). The GGUF's template is
byte-identical to the official `chat_template.jinja`.

## Exactness guarantees

Each holds bit for bit and is checked by a test:

| Guarantee | Check |
| --- | --- |
| A prompt split into any chunks, or a restored prefix plus a tail, equals one prefill | `inkling2_cache_test`: 22 chunkings of 1,853 tokens and 26 of 5,000 (1- to 1,025-token tails, splits at 2,047 to 3,000, thirds, 37-token chunks) and restores, logits and 4 decode steps; `inkling2_oracle` dumps of 9,300 tokens equal for 2,048-, 3,000-, 4,096- and 8,192-token passes |
| A restore continues as the uninterrupted session, also into a used slot | `inkling2_cache_test`, 48 tokens after 8,792 |
| Layered prefill, with decodes or prefills in its yields, equals an unsplit run | `inkling2_cache_test`, `inkling2_spec_test` (7 sessions decoding in an 8th's yields) |
| Batched decode of 2–8 sessions equals each session alone | `inkling2_spec_test`, `inkling2_bench --verify` |
| Verification rows (2–64) equal one-token decodes; greedy and seeded sampled drafted output equals AR | `inkling2_spec_test --draft`, `inkling2_bench --spec`; HTTP hashes |
| The drafter's proposals after a restore equal those of a session that prefilled | `inkling2_cache_test --draft` |

Chunk invariance needs two kernel rules on gfx1151. First, prefill attention's
16-key softmax steps start at absolute multiples of 16. Second,
`v_wmma_f32_16x16x16_f16` is not exact for zero products: the A entries that
meet a zero B entry change the result (37% of outputs in a standalone test),
while a whole zero column leaves C exact. So each row's own causal step and
its window's first step are summed on the VALU with masked V zeroed. A
one-token prompt chunk takes the prompt path; decoding uses `Engine::Decode`.

## Functional suites

`tests/functional/run.py --sampling-preset provider --thinking-off-reasons`,
with DSpark, vision and a 32,768-token context: all 23 suites in
`functional/devlab.json` pass (`cache-bridge` with `--cache-ram-bytes
2147483648`). Responses are identical with and without DSpark, and across the
round's builds (85 of 85 matched requests).

Model behaviour, not Gufo: the template has no thinking-off switch, so
`enable_thinking: false` selects level 0, where the model still writes a 29- to
345-token thought (as with llama.cpp). Suites outside the Devlab list that
assert no reasoning, or exact text with thinking off, fail on that. Pi's edit
task loops on `bash` in about 1 of 12 sampled runs, as often as the
distributions predict (llama.cpp's match within 0.5 nats).

## Benchmark method

[Benchmarks](BENCHMARKS.md) come from `tools/bench/model-bench.py` with
[`artifacts/bench.json`](artifacts/bench.json): HTTP on both sides, greedy,
seed 1, thinking off. For Gufo that means `--think off`, where the model may
still think briefly; llama.cpp gets `--reasoning off`.

| | Gufo | llama.cpp |
| --- | --- | --- |
| Build | `result/bin/gufo` (`nix build`) at `a925c950` (`.gufo-wrapped` SHA-256 `8f7f6be2…`), December 30, 2026, Gorgon Halo | `4c92c5bfb` (master with #32694, #32704, #32799, #32833), ROCm 10.1 build, SHA-256 `be1e917f…`, November 24, 2026, Strix Halo |
| Server | `serve llm --think off --max-pending-per-client 8`, DFlash2 `--speculative dflash2 --dflash-model` | `-ngl 999 -fa on --cache-reuse 0 --cache-ram 0 --jinja --reasoning off` |

Model files: `Inkling-2-Mini-UD-Q4_K_XL.gguf` (SHA-256 `e6427665…`, revision
`8078d149`) and `Inkling-2-Mini-DFlash2-Q4_K_M.gguf`; the retired DSpark tables
(November 26, `1d61903a`) used `dspark-Inkling-2-Mini-Q8_0.gguf` (`3da00cf7…`).
Platform profile `performance`. Completion hashes cover the streamed reasoning,
because Inkling spends the timed tokens thinking. Greedy DFlash2 output equals
AR at the nine measured depths (mixed text) and at all five concurrencies.
At 524,288 tokens the published rows have prefixes of different lengths, so that
depth was compared in a separate pair of runs with one prompt.

The pinned `.#llama-cpp-reference` (b11069) predates Inkling. No llama.cpp
build loads the DSpark drafter (`joint_proj.weight` is 5,120 × 768 in the
file, 2,816 × 768 in llama.cpp's DSpark loader; the Inkling drafter's support,
llama.cpp #32218, is not merged). Its DSpark and loading cells are N/A
(declared `unsupported` in [`benchmarks.json`](benchmarks.json)).

```sh
FILES="--gguf Inkling-2-Mini-UD-Q4_K_XL.gguf --draft Inkling-2-Mini-DFlash2-Q4_K_M.gguf"
tools/bench/bench-model.py inkling-2-mini
python3 tools/bench/model-bench.py --model inkling-2-mini $FILES run --target reference \
  --reference-binary llama.cpp/build-rocm/bin/llama-server --table single-ar,multi-ar,memory --fresh
python3 tools/bench/model-bench.py --model inkling-2-mini render
```

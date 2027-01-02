# DeepSeek V4.1 Flash quality

**The GPU engine matches an independent port of the official forward on the
same weights: teacher-forced perplexity within 0.01 nats per token and 93-95%
argmax agreement on 3K and 18.5K tokens of real text.** Greedy DSpark and
prompt-lookup output is token-identical to plain decoding.

## Oracle

`tools/models/deepseek41flash/reference.py` ports the official
`inference/model.py` and `inference/engram.py` of DeepSeek-V4.1-Flash-1017 to
plain PyTorch. It dequantizes the same GGUF (`quants.py`, bit-exact with
llama.cpp's dequantizers) and keeps the official FP8 window KV and FP4
compressed and indexer KV quantization, so the comparison measures the engine,
not the quantization. It runs one sequence in FP32 activations: prefill at
position 0, then single-token steps.

The texts are 2,999 and 18,499 tokens of repository documentation and source
([token ids](artifacts/oracle/)). Past 16,384 tokens layer 20's candidate
blocks start masking the rescoring layers, so the 18.5K text covers both
regimes. `compare_logits.py --oracle` reports, against the oracle's per-token
NLL and argmax: perplexity, the mean NLL difference with its standard error
over 100-token blocks, the mean absolute difference, and argmax agreement.

## Teacher-forced scores

Streamed `UD-IQ2_XXS` with the `MXFP8` Engram, December 3, 2026, on the
in-tree build. `batched` prefills the text in 2,048-token batches;
`decode` evaluates it one token at a time
(`ds41_load_probe MODEL --decode IDS [--batch] --out DIR`):

| Positions | Path | Perplexity | Top-1 | Mean ΔNLL ± s.e. | Mean \|ΔNLL\| | Argmax agreement |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,999 | oracle | 6.194 | 58.6% | | | |
| 2,999 | batched | 6.201 | 58.9% | +0.0011 ± 0.0042 | 0.124 | 93.4% |
| 2,999 | decode | 6.151 | 59.0% | −0.0069 ± 0.0048 | 0.121 | 93.4% |
| 18,499 | oracle | 5.708 | 60.9% | | | |
| 18,499 | batched | 5.721 | 61.0% | +0.0023 ± 0.0015 | 0.103 | 94.9% |

Each row equals the extension's last measurement on the same text and path to
the reported digits. Neither path is biased: the mean differences are within
1.6 standard errors of zero.

With the `Q5_K` Engram (December 4, 2026), against the oracle over the same
weights and Engram:

| Positions | Path | Perplexity | Top-1 | Mean ΔNLL ± s.e. | Mean \|ΔNLL\| | Argmax agreement |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,999 | oracle | 6.167 | 58.8% | | | |
| 2,999 | batched | 6.151 | 58.8% | −0.0025 ± 0.0050 | 0.131 | 93.9% |
| 2,999 | decode | 6.165 | 59.2% | −0.0003 ± 0.0048 | 0.119 | 93.8% |
| 18,499 | oracle | 5.712 | 61.1% | | | |
| 18,499 | batched | 5.718 | 60.9% | +0.0012 ± 0.0016 | 0.103 | 94.6% |

The oracle's perplexity with either Engram is within 0.5% on both texts.

Batched logits are bit-identical between 2,048-, 4,096- and 8,192-token
batches: the FP16 prefill kernels sum in weight-row order regardless of the
batch. `--batch` with `--out` holds a batch's logits in host memory (2.1 GB at
4,096 tokens), so cap a streamed engine's cache with `--expert-cache-bytes`.

## Bounded replay

Prompts run the decoder layers over their last 140 positions only, as
DeepInfer does with its V4.1 defaults ([ROCm design](ROCM.md#prefill)).
`ds41_load_probe --replay-check 256` prefills all but the last 256 tokens once
over every position and once with the bounded replay, then scores the last
256 teacher-forced after each:

| Prompt | NLL, every position | NLL, replay | Top-1 agreement | Mean KL (max) |
| --- | ---: | ---: | ---: | ---: |
| Documentation, 8,863 tokens | 1.9495 | 1.9488 | 255 / 256 | 0.00097 (0.0135) |
| Source, 8,192 tokens | 0.4029 | 0.4106 | 254 / 256 | 0.0023 (0.10) |
| Source, 23,848 tokens | 0.2147 | 0.2159 | 254 / 256 | 0.00021 (0.0073) |

Measured on ISTA-DASLab's `IQ1_M` build during development.

## Exactness

- **DSpark and prompt lookup.** The target evaluates the anchor and the drafts
  in one batch with single-token arithmetic per row, and the request's sampler
  draws every row, so drafts never change the output. `--spec-check` keeps
  verification rows bit-identical to serial decode at widths 8, 12 and 16,
  also on 3K and 18.5K histories, and two joint sessions keep 168 of 168 rows
  bit-identical to their isolated evaluations.
- **Prompt passes.** A reply does not depend on how its prompt was divided
  ([where a pass ends](ROCM.md#prefill)). `--split-check LEN:W,W,...` reads one
  prompt in the given passes and compares the logits and four decode steps with
  the first division's, bit for bit. On January 2, 2027, with `UD-IQ2_XXS` and
  `UD-Q2_K_XL`, 13 random divisions that obey the rule were identical; last
  passes of 2 to 15 rows all differed, and those of 16, 17, 18, 24, 32, 33, 64,
  140 and 141 did not. `deepseek41flash.prefill_plan` checks the rule. Over
  HTTP, replies and log probabilities are the same alone, beside other requests
  and from a cached prefix.
- **Token selection.** `deepseek41flash.head_screen` checks the sketch's bound
  on every row and the selected token against the whole head, greedy and
  drawn by key. A request sampled by temperature alone gives the same text for
  a seed on one machine and on a pair, with and without DSpark; that text
  differs from the one versions before December 24, 2026 gave.
- **Packed weights.** `deepseek41flash.q8_levels` checks that a packed `Q8_0`
  matrix decodes to the same values and that every matvec and dense product
  over it gives the bits of the `Q8_0` one. The loader makes the first check
  for every matrix it packs.
- **Drafter.** `dspark_reference.py` recomputes a draft on the CPU from the
  inputs `ds41_load_probe --dspark-dump` writes; the drafts match the GPU
  exactly, and the head logits agree to cosine 0.9995-0.9998.
- **Kernels.** `deepseek41flash.attention` checks the attention kernels
  against FP64 (≤ 7e-7 relative); `hc_state_pass` and `mmq_typed` check the
  fused HC, router and `Q8_0` kernels bit for bit against their unfused forms;
  the router at 1, 2, 3, 4, 5, 8, 13, 16 and 32 tokens. With the preloaded
  multi-token router, one host's greedy DSpark set (12 prompts) and its
  sampled set (seeded, logprobs, 8K and 20K histories, 15 requests) keep the
  previous build's hashes, as they do with prefill attention at six waves per
  SIMD and the indexer scores at ten.
  On the TP2 pair the three changes together keep the 12 AR and DSpark
  replies and all 15 sampled hashes, equal to one host's, in each of two
  servers per build.

## TP2 exactness

A [TP2 pair](ROCM.md#tp2-pair) is exact by construction: each rank computes
whole output rows with the kernels and sum order one host uses, and the ranks
copy each other's rows instead of adding partial sums, so every activation is
bit-identical to one host's. Nothing in the pair goes through the precision
gate. Measured December 15-16, 2026 with `UD-Q2_K_XL`, greedy:

- **Decode.** The 12-prompt × 400-token greedy set gives the same output
  hashes on the pair as on one host (first four `8f6ab7ea`, `d3d55094`,
  `7ae3b50e`, `ba35da2a`), plain and with DSpark, on every run.
- **Long prompts.** Prompts of 5,474 and 12,030 tokens, prefilled in 8,192-row
  passes with overlapped gathers, then decoded: `c394482ad56b064b` and
  `a4aa617fe4a1be01`, equal to one host's.
- **One host.** The 128-slot routed tiles also run on one host. Against `main`,
  alternated main / branch / main / branch with a 90 GiB expert cache, both long
  prompts and all 12 greedy prompts gave identical hashes on every leg.
- **Unequal pair.** On December 27, 2026, with `UD-Q4_K_XL` on a 128 and a
  192 GiB host, nine replies of 16 to 384 tokens after prompts of up to 38,896
  had the text and the log probabilities of the 192 GiB host alone, eight greedy
  and one seeded. With DSpark, eight more replies drawn at temperature 1 had the
  text they have without it.
- **Several sessions.** On January 2, 2027, on the unequal pair, two to eight
  users at once got the text and log probabilities each gets alone, greedy and
  seeded (temperature 1, and 0.8 with top-p 0.9), with and without DSpark. The
  functional suites of this model pass with `--sessions 4`, `batch` included,
  except two that a pair does not pass without this change either. `cache-edits`
  finds no checkpoint to resume from, since a pair reads its prompts in one
  pass. `prefill-scheduling` needs a short request's first token before the last
  progress report of an 8,850-token prompt: with DSpark that held in 3 of 6
  runs before and in none of 6 now, without it in none of 3 on either build. The
  token itself comes as early (848 ms, and 827 ms beside 20,000 tokens).
- **Tests.** `distributed_tp_queue_gather_test` runs both ranks in one process
  over a loopback and checks queued multi-block gathers and two started
  gathers in flight byte for byte; `mmq_typed` checks the routed kernel at both
  tile widths against its reference.

**Sampled DSpark.** Only the rank holding the drafter has a sampled block's
proposal distributions, so that rank verifies the block exactly as one host
does: it drafts with the request's sampler, accepts or corrects each row
against the target row (p/q acceptance, residual draw) and draws the token
after the accepted prefix, consuming the same draws in the same order. It
then sends the other rank the outcome (`ds41_tp_outcome` in
`runtime/tp_dspark.h`: accepted rows, the next token, the draft-argmax count
and the RNG state, 32 bytes), and that rank records the same tokens, with
logprobs from its own identical target rows, and takes the RNG state. A
sampled block's share (`ds41_tp_block`) also carries the RNG state after
drafting, so a cycle that verifies no drafts draws its token on both ranks
alike. A failure on the drafting rank travels in the outcome with its
message; a constraint's runtime failure is raised as such on both ranks.
Greedy blocks keep their 24-byte share and send no outcome.

Measured December 16, 2026: nine
seeded sampled requests (four prompts × temperatures 0.6-1.0 with top-p 0.95
or top-k 40, one prompt with two more seeds, one with logprobs), two seeded
long prompts (8,192 and 20,000 tokens, top-p 0.95) and four greedy prompts
gave identical text, logprobs and draft counts (rounds, drafted, accepted) on
one host and on the pair, on every run: three pair runs with the drafter on
rank 0 and one with it on rank 1, where rank 0 adopts and serves the tokens.
Greedy hashes equal `main` on the pair and on one host.

**Prefill and link changes, December 17, 2026.** The grid checkpoints kept to
pass ends, the routed mid gather in parts of the expert-sorted rows and the
rank processes kept off the link's interrupt CPUs change no arithmetic: the
ranged routed launches run the same tiles with the same products as one
launch, and one host calls the unranged entry point. On the pair with all
three, the 12 greedy prompts (plain and DSpark) give the one-host hashes
`d2d57e22`, `f15c5e48`, `c01e052b`, `e86c6721`, ... `530ddcb4`, the 5,475- and
12,024-token long prompts give `51781aeb4997adb6` and `6d1aad1e485c9362`, and
the 15-request sampled DSpark set above gives one host's hashes (`92d23bb6`
... `91f9e23c`) on every run. Each intermediate build gave the same long
hashes. `mmq_typed` checks the routed kernel's full launch against its
reference, and that the ranged, sorted launches in three parts (pair and
single projection) equal the full launch bit for bit. One host, alternated
with `main` (four legs of both long prompts and the 12 greedy prompts, then
six legs of the long prompts): identical hashes on every leg.

Before this, a sampled DSpark request on the pair verified greedy blocks, so
its tokens followed the drafter's learned widths and changed from run to run
with the same seed; and every such request failed at its end (HTTP 500, *TP
ranks ran different model calls*): when a cycle evaluated its pending token
before a one-token step, the runner left its position one short, which a
greedy request's own selection on rank 1 hid. The runner now counts it.

## Chat template

`src/models/deepseek41flash/tests/fixtures/encoding-1017.json` (15
conversations) and `encoding-1214.json` (those 15 and 7 more) hold prompts
rendered by each release's official `encoding/encoding.py`: chat and thinking
modes, every reasoning effort, history with and without tools, parallel calls
whose results arrive out of order, a mid-conversation system message, Unicode
and escapes, images in user and tool messages, text blocks, and grounding
markers in assistant history. `tools/models/deepseek41flash/chat_goldens.py`
writes them, and `--check` fails when a file differs from its encoder.
`deepseek41flash.chat_template` renders every case byte for byte.

The two encoders give the same prompt text for all 22 cases, and for 20,000
random conversations apart from malformed ones. The 1214 encoder also records
which spans are control tokens. It differs from 1017 in one place: grounding
markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>` and their closers)
in an assistant's content, reasoning and call arguments are control tokens, as
the model wrote them. Everywhere else request text stays text.
The formatter follows the artifact's template hash: a 1214 GGUF reads those
markers as control tokens, and every other GGUF keeps today's tokens. On the
real vocabulary, 1017 mode gives the same token IDs as before for all 22 cases.

The pinned template hashes (`kPinnedTemplates`) are Unsloth's 1214 template,
the 1017 template the formatter was first pinned to, and DeepSeek's own
`chat_template.jinja` of each release (`deepseek-template-RELEASE.jinja`),
which a GGUF converted straight from the official repository carries (#2090).
`chat_goldens.py --template T --out encoding-RELEASE.json` renders a
release's cases with a template through Jinja2 and a thinking prompt at every
API reasoning effort; a template is pinned only when every prompt matches and
every effort gets the formatter's budget. Unsloth's 1214 template and both
official templates pass; the first 1017 template is not among the fixtures.
Unsloth's 1017 template matches all 15 cases but fails the
efforts (`medium` renders 62, `minimal` and `xhigh` raise), so it stays
unpinned and renders as 1017 with a warning.

## Tokenizer

Request text goes through the official pre-tokenizer of `tokenizer.json`: three
`Split` stages (`\p{N}{1,3}`, the CJK and kana ranges, then the main pattern),
each over the previous stage's pieces, with ICU's general categories and
`White_Space` for `\s`. Until #2064 every non-ASCII character outside the CJK
ranges counted as a letter, so a symbol or punctuation run such as `🦉` or `。`
lost its trailing newlines to the next piece and took different merges. Over
158,393 strings (the repository's text in 6,000-character chunks and random
mixtures of 21 Unicode classes; 19.6M tokens) the token IDs and the start of
the last piece match the official pre-tokenizer and BPE model on every string;
the earlier split differed on 20,737 of them, all but two (DEL control
characters) holding non-ASCII text.

## Vision

`vision_reference.py` runs the official preprocessing, ViT and aligner on the
CPU in the official BF16 dtype; `ds41_vision_probe` writes the GPU span. Every
grid matches, and the padded pixels are byte-identical to PIL's. Over six
images (the official examples and synthetic extremes, 189-1,001 tokens) the
GPU span is 1.5-4.3% RMS from the BF16 reference, with median row cosine
0.9999. That is BF16 rounding sensitivity: on the official carrots example the
official BF16 forward itself is 5.66% from its FP32 forward, and the GPU span
5.55%.

Image positions route with the gates' image bias (`exp_probs_b_vl`), which
the Unsloth GGUF carries, and take no Engram term.

`reference.py run --image START=span.npy` takes `vision_reference.py` spans
and follows the official `Transformer.forward` for them: the span overwrites
its embeddings, routes with the image bias and gets no Engram contribution.
On the 1214 `UD-IQ2_XXS` it explains `messages-image-counts` (#2064). Asked
for the last of a blue and a red swatch after "café 東京 🦉", the oracle names
blue (log-probability −0.49 against red's −0.96) on the official encoder's
399 tokens. On Windows Gufo named blue with the one extra token of the old
pre-tokenizer and names red (−0.34 against −1.24) with the same 399 tokens,
so the answer is within precision of a tie; the 1017 projector answered red.
For the last of red, blue the oracle gives blue by 8.1 nats and Gufo by 5.8,
so the suite asks DeepSeek in that order.

## Benchmark method

[Benchmarks](BENCHMARKS.md) come from `tools/bench/model-bench.py` with
[`artifacts/bench.json`](artifacts/bench.json): HTTP, greedy, seed 1,
`--think off`. Gufo is `result/bin/gufo` from `nix build` at `94c194fb`
(`.gufo-wrapped` SHA-256 `65289a32…`), served as `serve llm --think off
--max-pending-per-client 8`, with `--speculative dspark --dspark-model` for
DSpark. Experts stream because the model does not fit memory; no streaming
option is passed.

Files: Unsloth `UD-IQ2_XXS` at `dfcee0ec`, the five backbone shards and the
`Q5_K` Engram as the sixth, on a Samsung 990 PRO; the expert-tails sidecar
(`pack_expert_tails.py`) on a second NVMe drive; Lucebox's
`DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf` at `ba58445f`. Tuned
profile `accelerator-performance`, GPU DPM level `auto`, Tctl 47.5 °C before the
first table. A fresh server per table; the expert cache starts cold, so each
table's first rows include its warm-up.

Deep-context prefill varies between runs of the same build by up to 15%
(the extension at 32,768 tokens: 918 and 1,057 tok/s), so the single-user
tables average three runs. Against the extension (0.7.0, same Gufo revision,
same files), four alternated runs at 16,384-131,072 tokens differ by +0.1 to
+1.3% in prefill and −0.1 to +0.4% in decode.

llama.cpp `59b716523` (ROCm, `gfx1151`), the only other engine that loads
this build, cannot fill the reference columns
(declared `unsupported` in [`benchmarks.json`](benchmarks.json)). It runs with
`-ngl 999 -cmoe -lm mmap --moe-cache-mib 92160`: experts stay in the mapped
files and a 90 GiB cache serves decode. Without `-lm mmap` it pins the experts
and runs out of memory while loading. On the benchmark's 7,800-word tokenizer
probe it aborts (`MUL_MAT_ID`: no kernel image is available for execution on
the device). With an 8 GiB cache it decodes a short prompt at 3.6 tok/s from a cold
page cache; with the 90 GiB cache a 2,048-token prompt was still prefilling
after about 7 minutes: prefill batches
read their experts from the mapped files, and the cache leaves about 20 GiB of
page cache for a 154 GiB backbone.

```sh
FILES="--gguf DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf \
  --dspark DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf"
python3 tools/bench/model-bench.py --model deepseek-v4.1-flash --gufo result/bin/gufo $FILES \
  run --target gufo --fresh --repetitions 3 --table single-ar,single-drafter
python3 tools/bench/model-bench.py --model deepseek-v4.1-flash --gufo result/bin/gufo $FILES \
  run --target gufo --fresh --table multi-ar,multi-drafter,loading,memory \
  --drop-caches "sync; echo 3 > /proc/sys/vm/drop_caches"
python3 tools/bench/model-bench.py --model deepseek-v4.1-flash render
```

`multi-drafter` compares each completion with an isolated AR run; measure that
reference first with a `--config` copy of `bench.json` whose `multi-drafter`
has `"modes": ["ar"]` and `"concurrency": [1]`.

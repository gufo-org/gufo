# Qwen4 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen4-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Qwen4-35B-A3B ships as a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md). Its engine in
`src/models/qwen4_35b_a3b` started as a copy of Flash-Next's, generalized to
this model's shapes and formats; the two extensions share no code, and each
probe claims only its own width. Supported target:
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** and **UD-Q8_K_XL** (two shards
each), revision `b068eeccbecf` (Unsloth Dynamic 3.5, December 28, 2026), with
each file's built-in MTP block, the separate Q8_0 MTP file (registered for Q4)
and the BF16 vision projector.

Results dated before December 28, 2026 used revision `400b9113d44d` or older.
Against it, only shard 1 of each file changed; shard 2, the MTP file and the
projector are byte-identical, and tensor names and shapes are the same:

- UD-Q4_K_XL stores `output` as Q8_0 instead of Q6_K and `token_embd` as Q8_0
  instead of IQ4_NL. Another 451 tensors keep their type with re-quantized
  values.
- UD-Q8_K_XL stores 114 tensors as BF16 instead of Q8_0: `output`,
  `token_embd`, `ssm_beta_alpha`, the HC mixers' `down_inject` and the output
  mixer. All of them run at the stored precision (below).

The shapes against Flash-Next's (`Config::Profile()`):

| | Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| Trunk layers | 48 | 40 |
| Hidden width | 2560 | 2048 |
| HC rank | 320 | 256 |
| Query heads (2 KV heads, 256 wide) | 24 | 16 |
| Gated DeltaNet value heads (16 key heads, 128 wide) | 48 | 32 |
| Experts, routed per token | 512, 10 | 256, 8 |
| Expert and shared-expert FF | 640 | 512 |
| PLE head width | 160 | 128 |

Attention, indexer, DeltaNet head and PLE n-gram shapes are the same.

## Loading

- The converter writes `hc_*_down_inject`, `attn_qkv_gate` and
  `ssm_beta_alpha` as one weight each, `[down | inject]`, `[qkv | gate]` and
  `[beta | alpha]` (llama.cpp `conversion/qwen4exp.py`). The binder slices
  their rows, so the uploader and kernels see the separate tensors.
- The Unsloth mix uses formats the HIP kernels do not decode. The upload
  re-encodes them on the host, in parallel:
  - IQ4_NL `token_embd` (Q4 before Dynamic 3.5) → Q8_0 (exact; same blocks and
    scale, int8 code book);
  - F16 `ple_conv1d` → F32.
- The engram (PLE) table binds as IQ4_NL, Q8_0, BF16 or Q5_0, and stays on disk
  unless the storage is slow and it fits in RAM (`ChooseNgramPlacement`). The
  public page covers [choosing, swapping and sharing it](../../../models/qwen4-35b-a3b.md#engram-table).
- The Q6_K `ffn_down_exps` of layers 16–39 are kept as stored: the routed
  vector and MMQ kernels decode Q6_K, and every WMMA pass sends those rows to
  the 128-row `RoutedDownF16Kernel` (also in narrower passes, through a
  second tile map), which expands each lane's K16 half to byte codes with
  its one scale. The 16/48-row kernel rejects Q6_K: its rows differed from
  the 128-row kernel's in about 1 of 10,000 F16 outputs, which would make
  prefill depend on the chunking.
- llama.cpp's own Q8_0 conversion (`ggml-org/Qwen4-35B-A3B-GGUF`) keeps the
  HC mixers' `down` and `up` at BF16 among Q8_0 projections. The upload
  re-encodes them as Q8_0 like the rest of the file (`Uploader::KeepsMixer`
  tells the two files apart by the layer's own projections).
- **UD-Q8_K_XL** keeps the attention, SSM, shared-expert and HC mixer
  projections, the head and the token embedding in BF16 (routed experts and the
  PLE table are Q8_0). The target rounds none of them to Q8_0:
  - The HC mixers' `down` and `up` are held only in the lossless 12.25-bit
    form (`DeviceTensor::packed`). Decode passes of up to 12 rows run the
    single-launch mixer over it (`HcMixWeights::kC12`), prefill the F16 matrix
    kernels.
  - The head keeps its BF16 rows (`DeviceModel::output_bf16`). Screened decode
    rows scan its sketch and multiply only the rows that can be selected
    (`bf16_head_screen.hip.cpp`), with the full head's logits bit for bit;
    other rows run the full head over its 12.25-bit copy. The MTP draft tables
    and DFlash2 read a Q8_0 copy: the target verifies what they propose.

  The upload narrows the other projections to F16
  (`DeviceTensor::f16_projection`), stacked
  as `attn_qkv` and `ssm_in` like the Q8_0 ones: exact from 2^-14 to 65504,
  F16 subnormals below (0.2% of these weights; 1e-6 flush to zero). The GPU
  holds them in one or two lossless forms instead of plain F16 rows:
  - `DeviceTensor::c12`, 12.25 bits per weight, for every pass the other form
    doesn't take. Prefill runs it on the F16 WMMA routes of the Q8_0 weights
    (`qwen4exp.f16_projection_ops` checks that both give the same bytes).
  - `DeviceTensor::c11`, about 10.9 bits per weight, for decode passes of up to
    eight rows, or four where a weight row is 4,096 wide (`SmallGemmC11`). It Huffman-codes the exponents, after
    [DFloat11](https://arxiv.org/abs/2504.11651); `c11_weights.hpp` describes
    the format. Projections with fewer than 2,048 rows don't get one.

  A tensor that doesn't fit the 12.25-bit form keeps its F16 rows, and so does
  every tensor when an extension supplies the stages or the weights. The
  indexer and PLE stay BF16, as on Q4.
- Decode graphs of both files, of one to eight rows, run beside one launch on the
  side stream that reads the step's weights into Strix Halo's 32 MiB cache
  (`StepReader`). It follows the step through the launches' marks (`StepMark`)
  and progress counters, stays at most 28 MiB ahead (14 while another process
  decodes too, which it tells from the speed of the last 16 steps), and sits out
  128 steps when the step doesn't advance beside it. The launches load those weights
  nontemporally, so the cache stays the reader's. Other files, eager passes and
  passes with a LoRA adapter read ahead with the fixed `Prefetch` launches.
- The Q8_0 routed experts of UD-Q8_K_XL have a prefill kernel of their own:
  `RoutedPairQ8F16Kernel` computes 128 output rows of both projections and the
  SwiGLU in one launch.
- For one to eight decode rows, or one to five with a K-quant down projection,
  `mul_mat_vec_moe_fused` computes the gate, up and down projections of every
  row's eight experts in one launch and reads an expert that rows share once.
  One row's Q8_0 shared expert runs the same way. The launch's 16 to 36
  workgroups wait for each other, so all of them have to fit on the GPU at once,
  beside the reader's four.
- The model file's MTP block of UD-Q8_K_XL is BF16, routed experts and HC
  mixers too; those are re-encoded as Q8_0 at upload.
- A Q6_K output head (UD-Q4_K_XL before Dynamic 3.5) keeps its codes, stored with the upper four bits apart.
  Whole rows run `qwen4exp_mmq_q6_K_dense_vec_preq` in launches of up to eight
  rows, so a row's logits do not depend on the batch width; screened rows get
  the same logits for the tokens the sketch (`head_sketch.hpp`) lets
  through. A Q8_0 re-encoding of it feeds
  only the MTP draft-vocabulary tables.

## Text adapters

The 40 trunk layers accept GGUF LoRA pairs on `attn_q` (query and gate interleaved by head), `attn_k`, `attn_v` and `attn_output` for full attention, `attn_qkv_gate` and `ssm_out` for GDN, `ffn_gate_shexp`, `ffn_up_shexp` and `ffn_down_shexp` for the shared expert, and `ffn_down_exps` for the routed experts. The fused GDN pair spans the full 12,288-column row in file order. Separate `attn_qkv` and `attn_gate` pairs, alpha and beta controls, routed expert gate and up pairs and MTP targets cause registration to fail.

A separate `output.weight` accepts a dense pair from hidden width to vocabulary size. The target adds the update to FP32 logits before sampling or saving a checkpoint. Packed verification uses the same FP32 arithmetic as single-token decode.

Input updates run before Q/K normalization, RoPE and KV storage or before GDN convolution and recurrence. Only layers with an input update split those fused prefill operations. Packed verification updates the full row batch once before any session reads it. Shared gate and up updates land before SwiGLU. Only layers with one leave the fused Q8_0 gate, up and SwiGLU launch in decode and verification, and keep the FP32 FFN input where the fused prefill mixer could otherwise omit it. MTP and DFlash2 use their original weights. See measurements for [mixer inputs](BENCHMARKS.md#attention-and-gdn-input-adapters-december-12-2026) and [shared gate and up](BENCHMARKS.md#shared-expert-gate-and-up-adapters-december-12-2026).

## DFlash2

The shared engine's drafter (`src/families/qwen/qwen4exp_engine/dflash2.*`,
`rocm/dflash2*`) runs
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0 since revision `e2d57346`; weights unchanged since `cb9d9b2`; five GQA layers, 2048 wide, 16 query and 2 KV heads of
128, FFN 6144, blocks of 8, a 256-rank selector over the 16 best
candidates), converted by `tools/models/qwen4_35b_a3b/convert_dflash2.py` and quantized
with llama.cpp's `llama-quantize ... Q4_K_M`. Gufo installs that GGUF from
[gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF)
(Q4_K_M and BF16; its card records the recipe); the loader reads only
DFlash2 GGUFs.
The kernels are Flash-Next's (themselves Inkling 2 Mini's), compiled for each
drafter's widths (`d2::kShapes`: Flash-Next's and this one); the loader takes
the GGUF's widths and refuses others. Their attention tiles hold four query
heads, so each of this drafter's KV heads runs as two blocks of four that
read the same K/V rows.

- Features: the drafter reads each target layer's mixed read, the
  hyper-connection mix the attention of layers 20, 24, 28, 32 and 36 consumes
  (the GGUF's `dflash.target_feature` = `hc_mixed`, which the converter
  writes; `Executor::CaptureDflash` copies `s_.mixed`, and those layers keep
  their F32 mix in wide prefill). Without the key, a drafter of this shape
  still reads the mixed read (Unsloth's `MTP/dflash-*.gguf`, the same tensors,
  omits it) and Flash-Next's reads its four-stream mean. The fused decode mixer writes the same bits as the
  batch path (`hc_mix_ops_test`), so a row's feature does not depend on its
  batch. The checkpoint's SGLang taps are not public; candidate
  definitions, every draft verified, thinking on, greedy (ggml-org Q8_0
  target), GSM8K tokens per step: four-stream residual mean (Flash-Next's)
  3.67, its RMS-normalized form 3.54, stream 0 2.46, streams normalized then
  averaged 4.98, mixed read 5.81 (the card: 5.8), the mixed read one layer
  earlier 3.07.
- Block attention is causal: the checkpoint's `is_causal` becomes
  `dflash.attention.causal`, which the loader reads (Inkling's and
  Flash-Next's drafters are non-causal). Causal against non-causal, mixed
  read: 5.81 against 5.50.
- Widths: a session's own widths maximise its long-run rate
  (`ChooseDflash2WidthAtRate`, `Dflash2Rate`;
  `Dflash2PolicyTable::long_run_rate`) instead of each cycle's tokens per
  cost. Traces of every position's acceptance (all drafts
  verified, one token kept per step) replay any width rule offline with the
  measured costs; the replay matched measured runs within 0.5 tokens/s and
  priced the rate rule at +1.1 %, measured +1.3 % greedy and +1.6 % sampled
  (5 seeds; Q8_0 target). With a perfect width the same traces give 113.7 tokens/s against
  95.7: the drafter's top probability, not the rule, limits the width. The
  priors and costs are measured on the UD-Q4_K_XL target
  (`ModelTraits::dflash2_policy`, `src/models/qwen4_35b_a3b/traits.cpp`);
  several sessions' costs are Flash-Next's, scaled.
- Disk cache: a cached state holds the drafter's encoded window, which its
  weights produce, so with DFlash2 the compatibility identity carries
  `draft_backend=qfn-dflash2-v1` and the drafter artifact's fingerprint
  (its GGUF's cached GgufIdentityHex). Before, a cache written
  with one drafter restored its window into another. Measured on a 7,960-token
  second turn: restored from disk after a restart, same text and drafts as
  the warm turn (193 against 192 kept); with the other drafter artifact a
  miss. Warm and cold text differ here exactly as AR's do (decoded history
  against prefill; the qwen4exp engine's, not the drafter's).
- Multi-session costs: `qwen4_35b_a3b_gpu_probe --cost-audit 0` measured
  verification passes of s sessions x 1 row at 17.1, 22.0, 27.0, 32.0 and
  37.0 ms (s = 1, 2, 4, 6, 8) and 2.27-2.50 ms per further row; the scaled
  Flash-Next `base` overstates 2-8 sessions by 18-48 %. Replacing it changed
  aggregate decode by +0.3 % (2 users), +0.1 % (4) and -1.0 % (8; 21 prompts,
  greedy, alternated twice, same text), so the table stays.
- `k_gemv_q6k<4, 2, 8>` (17-32 rows) unrolled its four sub-blocks into 256
  VGPRs and 24 spilled; it now rolls them like wider batches (no drafter
  kernel uses scratch).

## Grammar forced tokens

A `json_schema` or tool grammar often fixes the next bytes: keys,
separators, closing braces, a single enum value. `SamplerState::DraftGrammarTokens`
tokenizes those **forced tokens**, and every mode verifies them in the pass
that checks the next token (#1774):

- MTP and DFlash2 append them after the drafter's tokens (#1780). An MTP step
  that backs off to AR verifies them too.
- AR (`--speculative off`) sessions verify up to 8 rows per pass
  (`Executor::Options::max_verify`, checked on the host with the sampler's
  own selection) for a constrained request decoding alone. A sampled request
  takes each row's draw as a one-token step would and undoes the draw that
  ends the span, so its reply does not change; with log probabilities it keeps
  one-token steps. The runner
  sets `constrained_multi_token_decode`, so the scheduler sends only those
  requests through `DecodeStep`. Snapshots, hidden rows and the cache
  identity keep `max_speculative == 1`; admission counts the 7 rollback rows.
- Before the first `,` of a one-line object, drafts space it like the `:`
  already seen. Sampled requests keep their drafts, so their seeded draws
  don't change.

Verification keeps the target's own choice at every row, and verification rows
are byte-identical to one-token decode rows (MTP output matches AR). Output
tokens therefore match one-token steps; a forced byte string that the model
tokenizes differently is a rejected draft, not a different output. As of
December 2026, UD-Q8_K_XL, greedy, `reasoning_effort: "none"`: a 34-token
router reply decodes in 447 ms instead of 969 (AR) and 337 ms instead of
393 (MTP); DFlash2 is unchanged.

## Chat protocol

Qwen4 is trained on `encoding_qwen4.py`, not the Qwen3.8 template.
`QwenChatDialect::kQwen4` follows the encoder:
- a reasoning-effort system turn (`low`, `high`, `xhigh`, `off`);
- system and `tool` turns in place, and tool results reordered by `tool_call_id`;
- tight `<think>…</think>` blocks;
- every data segment tokenized on its own, without NFC; a pre-token that is a vocabulary entry stays one token (tiktoken, `ignore_merges`).

The goldens in `tests/fixtures/chat_template_hf_goldens.json` (`qwen4`) come
from the official encoder and `tiktoken.model` through
`tools/qwen-flash/qwen4_chat_goldens.py`. They pin rendered bytes, and the
token ids too when `GUFO_QWEN4_GGUF` points at the GGUF.

## MTP draft vocabulary extension

The small MTP head scores the first 98,304 output rows plus a 1,024-row
table of each request's own rare tokens (`draft_vocab.hpp`). The prefix
covers English and code. Text in most other languages lies largely above
it: in Qwen4-35B-A3B's own replies, 10-22% of the tokens in languages
written in Latin script and 34-64% in Cyrillic, Greek, Arabic, Han and Kana.
Such a reply fills the table within a sentence or two, and 80-100% of its
draft steps fall back to the full head.

`ModelTraits::DraftExtension` lets a model give the table up to 16 disjoint
token groups. A request's table takes a group in whole once the request
commits one of the group's trigger tokens. The rows are held once on the
device, in Q4_K for a Q8_0 head like the prefix copy, and every extended
table scores them in place. Like the prefix, they are read through a two-bit
sketch, and only rows near the largest logit of both get their exact one.
Qwen4-35B-A3B uses `ScriptDraftExtension`
(`script_extension.cpp`), one group per writing system:

- **Groups.** Latin holds every non-special token above the prefix that is
  a Latin word or word piece, with an optional leading space. Each other
  script (Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic scripts,
  Thai, Georgian, Hangul, Kana, Han) holds the tokens above the prefix with
  one of its letters. A token with letters of two scripts joins the first
  group in that order, so Kana takes mixed Kana-Han tokens.
- **Triggers.** Any token, in the prefix or above it, holding a letter of
  the group's script. For Latin, the letter has to be outside ASCII ("é",
  "ř"), so English and code keep their table until they write one.
- **Size.** In Qwen4-35B-A3B's vocabulary the groups hold 148,649 tokens:
  Latin 48,313, Han 51,158, Cyrillic 18,064, Arabic 8,718, Hangul 6,541,
  Thai 5,683, Kana 5,303 and fewer than 2,600 for each of the others. The
  shared rows take about 163 MiB and their two-bit sketch 82 MiB.

The rule reads only token text, so it needs no corpus. I also tried two
data-driven alternatives offline: k-means clusters of the `output.weight`
rows (256-1,024 clusters) and per-language lists from the model's own
replies. I replayed `DraftVocab` over 408 traced requests in 17 languages.
Neither came close: the clusters group tokens by meaning across languages,
not by language, and the lists from 16 replies per language were too small.

Only proposals change: the target verifies every drafted token over the
full vocabulary, so greedy output is unchanged. A batch spaces small-head
rows by its widest table; the batch logits buffer fits every group, so a
request keeps the head it chose whatever shares its batch.

As of December 2026, against `main` at 8 sessions, 22 languages with
2 prompts each, the A/B legs alternated `main`, branch, branch, `main`:
- Greedy decode at one session rose 8.2% [7.3, 9.2] over the 20 languages
  that are not English. Every language gained, from +3% to +14%. English and
  code were unchanged, and every greedy reply was byte-identical.
- Seeded sampling at one session rose 3.3% [2.6, 4.0] (400 request pairs).
- Eight concurrent seeded requests in mixed languages rose 3.3% [2.7, 3.9].
  Each request's text was the same alone and in the batch.

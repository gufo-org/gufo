# Qwen4 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen4-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Qwen4-35B-A3B ships as a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md). Its engine in
`src/models/qwen4_35b_a3b` started as a copy of Flash-Next's, generalized to
this model's shapes and formats; the two extensions share no code, and each
probe claims only its own width. Supported target:
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** and **UD-Q8_K_XL** (two shards
each), revision `400b9113d44d` (Qwen's December 7, 2026 MTP update in
shard 1), with each file's built-in MTP block, the
separate Q8_0 MTP file (registered for Q4) and the BF16 vision projector.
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
  - IQ4_NL `token_embd` → Q8_0 (exact; same blocks and scale, int8 code book);
  - F16 `ple_conv1d` → F32.
- The Q6_K `ffn_down_exps` of layers 16–39 are kept as stored: the routed
  vector and MMQ kernels decode Q6_K, and every WMMA pass sends those rows to
  the 128-row `RoutedDownF16Kernel` (also in narrower passes, through a
  second tile map), which expands each lane's K16 half to byte codes with
  its one scale. The 16/48-row kernel rejects Q6_K: its rows differed from
  the 128-row kernel's in about 1 of 10,000 F16 outputs, which would make
  prefill depend on the chunking.
- llama.cpp's own Q8_0 conversion (`ggml-org/Qwen4-35B-A3B-GGUF`) keeps the
  HC mixers' `down` and `up` at BF16. The upload re-encodes them as Q8_0, the
  format the fast mixer paths read (`Executor::FusedMixer` in decode, the
  wide W8A8 route in prefill); at BF16 they would run as separate kernels.
- **UD-Q8_K_XL** keeps the attention, SSM, shared-expert and HC mixer
  projections in BF16 (routed experts, head and embeddings are Q8_0). The HC
  mixers are re-encoded as Q8_0, as above (mean KL against the F32 oracle
  0.0380 with F16 HC up rows, 0.0435 with Q8_0, for tg 32.0 -> 34.6). The
  upload narrows the others to F16 rows (`DeviceTensor::f16_projection`), stacked
  as `attn_qkv` and `ssm_in` like the Q8_0 ones: exact from 2^-14 to 65504,
  F16 subnormals below (0.2% of these weights; 1e-6 flush to zero). Prefill
  runs them on the Q8_0 F16 WMMA routes with F16 rows in place of decoded
  codes (`DenseWeights::kF16`; `qwen4exp.f16_projection_ops` checks the two
  give the same bytes), decode on the F16 GEMV with a lane's whole row in
  flight. The indexer and PLE stay BF16, as on Q4.
- The Q8_0 routed experts of UD-Q8_K_XL have no paired gate/up kernel: wide
  prefill runs gate and up as two 128-token-tile `RoutedDownF16Kernel<Q8_0>`
  launches and an F16 SwiGLU.
- The model file's MTP block of UD-Q8_K_XL is BF16, routed experts and HC
  mixers too; those are re-encoded as Q8_0 at upload.
- The Q6_K output head is kept as stored: every head row runs
  `qwen4exp_mmq_q6_K_dense_vec_preq` in launches of up to eight rows, so a row's
  logits do not depend on the batch width. A Q8_0 re-encoding of it feeds
  only the MTP draft-vocabulary tables.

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
  their F32 mix in wide prefill). Without the key a drafter reads
  Flash-Next's four-stream mean. The fused decode mixer writes the same bits as the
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
  (`ChooseDflash2WidthAtRate`, `Dflash2Rate`; this model's
  `Dflash2PolicyTable::long_run_rate`) instead of each cycle's tokens per
  cost, which Flash-Next keeps. Traces of every position's acceptance (all drafts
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
table of each request's own rare tokens (`draft_vocab.hpp`). Text in
languages written with accented Latin letters mostly lies above the prefix,
so it fills that table within a sentence or two and most of its draft steps
fall back to the full head. `ModelTraits::DraftExtension` lets a model name
a fixed token set that a request's table takes in whole once the request
commits one of its trigger tokens; the rows are held once on the device and
shared by every extended table.

Qwen4-35B-A3B's set (`draft_extension.cpp`) was derived from the model's own
output:

1. Generate 150 greedy Czech replies with the served model (articles,
   advice, how-tos and chat over a fixed topic list, 50 of them with
   reasoning) and tokenize each reply.
2. Count every non-special token above the prefix (23,850 of 130,361
   tokens, 2,314 distinct).
3. Take every token above the prefix whose text holds a Czech or Slovak
   accented letter (5,755), plus every unaccented counted token, most
   frequent first (1,404, `kCzechTokens`).
4. Check the result on 48 other Czech replies (prose, chat, reasoning and
   mixed code; different prompts) by replaying `DraftVocab`'s rules: the
   share of draft cycles that may use the small head is 30.1% without an
   extension, 61.5% with the accented tokens alone and 98.7% with both.

Only tokens holding a letter that Czech and Slovak use and Spanish, French,
Portuguese, Polish and German do not (č, ď, ě, ň, ř, š, ť, ů, ž, ľ, ĺ, ŕ)
trigger the extension. Those languages share the acute vowels and some word
pieces with the set, but under seeded sampling they decoded no faster with
it, so they keep their table and decode exactly as without the extension;
so does English that uses the list's markdown or emoji. Tokens are matched
by their decoded text, so another vocabulary gets a smaller set rather than
a wrong one. Another language would follow the same steps with its own
letters and replies.

A request's table takes rare tokens until its first trigger, so it can
already hold tokens the extension also scores. Extending the table empties
those slots: a token proposed from two rows would carry two candidate
masses, which sampled verification rejects as malformed.

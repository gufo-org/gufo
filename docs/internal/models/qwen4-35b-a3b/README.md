# Qwen4 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen4-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Qwen4-35B-A3B ships as a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md). Its engine in
`src/models/qwen4_35b_a3b` started as a copy of Flash-Next's, generalized to
this model's shapes and formats; the two extensions share no code, and each
probe claims only its own width. Supported target:
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** (two shards), revision
`85a51187d937`, with its shared Q8_0 MTP block and BF16 vision projector.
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
  - Q6_K `ffn_down_exps` of layers 16–39 → Q8_0;
  - F16 `ple_conv1d` → F32.
- The Q6_K output head is kept as stored: every head row runs
  `qwen4exp_mmq_q6_K_dense_vec_preq` in launches of up to eight rows, so a row's
  logits do not depend on the batch width. A Q8_0 re-encoding of it feeds
  only the MTP draft-vocabulary tables.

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

Accented tokens and Latin-letter word pieces trigger the extension;
markdown, emoji and other-script tokens of the list do not, so English text
that uses them keeps its table. Tokens are matched by their decoded text, so
another vocabulary gets a smaller set rather than a wrong one. Another
language would follow the same steps with its own letters and replies.

# Qwen4 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen4-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Qwen4-35B-A3B ships as a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md). Its engine in
`src/models/qwen4_35b_a3b` started as a copy of Flash-Next's, generalized to
this model's shapes and formats; the two extensions share no code, and each
probe claims only its own width. Supported target:
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** and **UD-Q8_K_XL** (two shards
each), revision `85a51187d937`, with each file's built-in MTP block, the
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
  - Q6_K `ffn_down_exps` of layers 16–39 → Q8_0;
  - F16 `ple_conv1d` → F32.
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
- Bartowski's Q6_K GGUF uses Q4_0 for 17 tensors in the built-in MTP block
  (layer 40). The upload re-encodes Q4_0 projections as Q8_0 without changing
  their values. Both formats carry one F16 scale per block, and an int8 holds
  each Q4_0 code unchanged. The mixer `inject` rows decode directly to F32.
  To check a GGUF with Q4_0 MTP weights, set `GUFO_QWEN4_Q4_0_GGUF` and run
  `qwen4exp.weight_formats`. It checks the first and last rows of every Q4_0
  tensor against the CPU reference decoder.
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

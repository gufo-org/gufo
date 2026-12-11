# Inkling 2 Mini

Inkling 2 Mini is Thinking Machines' 26B mixture-of-experts model that reads text and images and writes text. Gufo runs Unsloth's UD-Q4_K_XL GGUF, which keeps the checkpoint's native NVFP4 experts.

## Files

| File | Needed for |
| --- | --- |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | Text |
| `mmproj-BF16.gguf` | Images |
| `Inkling-2-Mini-DFlash2-Q4_K_M.gguf` | DFlash2 |

```sh
gufo model install inkling-2-mini
```

## Run

```sh
gufo serve llm --model inkling-2-mini
```

Pass `--mmproj PATH` to accept images. Requests name the model `inkling-2-mini`. Without `--context`, a session gets the model's native context of 1,048,576 tokens; state for the eight full-attention layer visits takes 32 KiB per token and is mapped only as a conversation grows.

## Text adapters

Use `--lora PATH` to register a GGUF text adapter, then select it per request with the server's `lora` field ([request and default scales](../internal/server.md#text-adapters)). Inkling accepts `token_embd.weight`, `blk.N.attn_output.weight` and `blk.N.ffn_down_exps.weight` for physical blocks 0–23. Core blocks use their factors on all three passes. The target applies embedding updates before normalization and substitutes projected image rows afterward. DFlash2 keeps its original weights and uses features from the selected target, which verifies its proposals.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| DFlash2 | `--dflash-model PATH` | incoai's DFlash2 drafter proposes seven tokens in one pass, choosing a path through its 16 best candidates per position; one step checks them and keeps those the model agrees with. |

DFlash2 returns exactly AR's tokens, greedy or sampled; it changes only the
speed. Requests decoding together (`--sessions` above 1) draft together and
are checked in one shared step.

It also proposes copies of earlier text (code, a file being edited, a quote),
up to 64 tokens per step, reported in `timings` as `lookup_n`/`lookup_n_accepted`.

`gufo model install` fetches the drafter and prints the file's path for
`--dflash-model`. The file is incoai's drafter
converted to GGUF and quantized with incoai's Q4_K_M recipe, published in
[`gufo-org/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/gufo-org/Inkling-2-Mini-DFlash2-GGUF).

Gufo no longer runs the model's own DSpark drafter (Unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`): `--speculative dspark` and
`--dspark-model` are refused. DFlash2 decoded 16% faster on a mix of 14 short
prompts (code, JSON, SQL, prose, translation) and 14 to 26% faster in the
[benchmarks](../internal/models/inkling-2-mini/BENCHMARKS.md#dflash2); only on
questions about a ~10,000-token pasted source file was DSpark 5 to 12% faster.

## Sampling

The defaults are the upstream `generation_config.json`'s: temperature 1 and no
top-k, top-p or min-p truncation. Requests can override each value.

## Thinking

Thinking is on by default at effort `high`. `reasoning_effort` and
`chat_template_kwargs.enable_thinking` follow the
[reasoning controls](../server.md#reasoning-controls); each effort selects the
chat template's level:

| Effort | `none` | `minimal` | `low` | `medium` | `high` | `xhigh`, `max` |
| --- | --- | --- | --- | --- | --- | --- |
| Level | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 |

Inkling can't switch thinking off: at level 0 (`none`, or
`enable_thinking: false`) it still usually writes a short thought (29 to 345
tokens on short prompts as of November 2026), and the reply may carry
`reasoning_content`, as with llama.cpp.

`tool_choice: "required"`, named functions and `response_format` let the
model think first, then force the call or the JSON; a required call gets one
thought, so the model can't keep reopening thoughts until the token limit.

The prompt matches Thinking Machines' renderer (`tml-renderers`); the model can
think again mid-answer. Responses and Messages return one item or block per
thought and answer text, in order; Chat Completions joins the thoughts in
`reasoning_content`. To keep the conversation cached, send them back in order
(in Chat Completions as `{"type": "thinking", "thinking": "..."}` parts).

## Tools and structured output

Tool arguments are generated with their keys (nested ones too) in sorted
order, the order the template declares tools and re-renders calls in; the
model writes them that way.

A grammar sees each token's own bytes, so it describes the thought as written
after the prompt's header: `<|content_thinking|>`, then
`<|end_message|><|message_model|><|content_text|>` before the answer. Without
a thought the model writes the JSON right after the header, streamed as the
answer.

## Performance

As of November 26, 2026, on Strix Halo with greedy decoding and thinking off,
compared with llama.cpp's HIP backend on the same weights:

| Workload | Gufo | llama.cpp HIP |
| --- | --- | --- |
| Prefill, 2,048-token prompt | 2,296 tokens/s | 347 tokens/s |
| Decode, one user | 47.4 tokens/s | 22.0 tokens/s |
| Decode, one user, 131,072 tokens of context | 24.3 tokens/s | 7.7 tokens/s |
| Decode, 8 users, in total | 189.7 tokens/s | 68.3 tokens/s |

llama.cpp can't load the DFlash2 drafter yet. As of November 30, on eight chat
prompts with the DFlash2 Q4_K_M drafter, one user decodes 91.8 tokens/s (AR
52.3) and 8 users 148 in total (AR 117).

The [benchmarks](../internal/models/inkling-2-mini/BENCHMARKS.md) give every
measurement, and the [quality report](../internal/models/inkling-2-mini/QUALITY.md)
compares the output with llama.cpp's CPU reference.

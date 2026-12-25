# Text model options

`gufo serve llm`, `gufo chat` and `gufo prompt` share these options: the model
and its memory, adapters, sampling, reasoning and speculative decoding.

## Model and memory

- `--model`, `-m`: a [model ID](../models/README.md#model-files), which also
  loads the model's drafter and image projector, or a GGUF file. For sharded
  files, pass the first shard. An extension's provider can also accept a model
  directory.
- `--no-download` (server only): fail when the model of that ID is not
  installed. Without it, `gufo serve` downloads the model first.
- `--context`, `-c`: tokens per request. The default is the model's native
  context.
- `--sessions`, `-j` (server only): the most requests that compute at the same
  time. By default the model decides: up to 4, and 1 for DeepSeek and Loom.
  More requests wait their turn.

  Except with those two, a request takes memory as its conversation grows, not
  for a full context at the start. Requests
  share the memory left after loading: one runs when its prompt and the first
  8,192 generated tokens fit, and waits otherwise. If running requests fill the
  memory, the newest pauses, its state moves to the RAM cache, and it goes on
  from there once there is room. `/props` reports the longest prompt as
  `max_prompt_tokens`. With DeepSeek and Loom, each session reserves memory for
  a full context, so lower `--context` to fit more.

## Prompt input

These options are for `gufo prompt`; `--system` and `--cpu` also work with
`gufo chat`.

- `--prompt`, `-p`: the prompt text. Words given without an option are
  joined to it with spaces.
- `--file`, `-f`: read the prompt from a file. With `--prompt` as well, the
  file comes first, then a newline and the text.
- `--system`: system instructions, placed before the prompt.
- `--raw`: send the text as it is, without the model's chat template. It
  can't be combined with `--image`.
- `--no-display-prompt`: print only the reply, not the prompt before it.
- `--max-tokens`, `-n`: 128 by default for `gufo prompt` and `gufo chat`.
- `--cpu`: run on the CPU even when a GPU is available. Only some Qwen models
  have a CPU path, without images or speculative decoding; the others refuse
  it.

## Adapters

`--lora`, `--lora-scaled`, `--lora-init-without-apply`, `--steering-ablation`
and `--steering-addition` register LoRA adapters and steering vectors; see
[LoRA and steering](../lora.md).

## Sampling

Each value is a default; requests can override it.

| Option | Effect |
| --- | --- |
| `--temperature` | Randomness. 0 is greedy: always the most likely token. |
| `--top-p`, `--top-k`, `--min-p` | Keep only likely tokens: by probability mass, by count, or relative to the best token. |
| `--min-keep` | Keep at least this many tokens after those filters. |
| `--seed` | Repeatable sampling. |
| `--repeat-penalty`, `--repeat-last-n` | Discourage tokens from the last N, to stop loops. |
| `--frequency-penalty`, `--presence-penalty` | Discourage tokens by how often, or whether, they were used. |
| `--max-tokens`, `-n` | Most tokens to generate. The server's default is until the model stops or the context is full. |

## Reasoning

- `--think on|off|auto`: whether the model thinks before answering. `auto`
  uses the model's default.
- `--reasoning-effort`: `auto`, `minimal`, `low`, `medium`, `high`, `xhigh`
  or `max`. Effort is an instruction to the model, not a token limit.
- `--reasoning-budget N` (server only): stop thinking after N tokens.
- `--preserve-thinking on|off|auto`: keep earlier turns' reasoning in the
  conversation, at the cost of context.

## Speculative decoding

[Speculative decoding](../speculative.md) explains how drafting works and when
it helps.

A smaller **draft** proposes tokens and the model checks them in one pass.
Greedy output is identical to decoding without a draft; sampled output follows
the same distribution.

- `--speculative`: `off`, or the mode a model offers: `dflash2`
  ([Qwen3.8 27B](../models/qwen3.8-27b.md),
  [Qwen3.8 Flash-Next](../models/qwen3.8-flash-next.md),
  [Inkling 2 Mini](../models/inkling-2-mini.md),
  [Qwen4 35B-A3B](../models/qwen4-35b-a3b.md)), `mtp` ([Qwen3.8
  Flash-Next](../models/qwen3.8-flash-next.md), Qwen4 35B-A3B; DFlash2 is
  the default), `dspark`
  ([DeepSeek V4.1 Flash](../models/deepseek-v4.1-flash.md)).
- `--dflash-model`, `--mtp-model`, `--dspark-model`: the draft file. Without
  `--speculative`, `--dspark-model` selects `dspark`, else `--dflash-model`
  selects `dflash2`, else `--mtp-model` selects `mtp`. An installed model's ID
  passes its installed drafter unless you give `--speculative off`, a draft
  file, `--cpu` or `--tp-world-size 2`.
- `--draft-tokens`, `--min-draft-tokens`, `--draft-policy`: deprecated and
  ignored; they will be removed. Each model sets how many tokens it proposes.

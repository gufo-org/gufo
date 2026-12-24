# Loom packages

Gufo serves the text models published by
[loom-fun](https://huggingface.co/loom-fun) on Hugging Face, using AMD's
[Loom](https://github.com/ROCm/hrx-system) kernels. They work with the same
APIs as Gufo's other models.

> **Experimental.** Loom support is new, and some things may not work as
> expected yet. For example, requests with tools or JSON schemas currently
> decode without the draft model, so they run slower
> ([details](https://github.com/gufo-org/gufo/issues/1334)). Please
> [report](https://github.com/gufo-org/gufo/issues) anything else you hit.

## Supported models

Any loom-fun text package, including Qwen3, Qwen3.5, Qwen3.8, gemma, gpt-oss,
Llama 3.2 and more. New packages work without a Gufo update. Image
generation packages aren't supported.

## Run

```sh
gufo serve llm --model loom-fun/unsloth-Qwen3.5-2B-loom
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-2B","messages":[{"role":"user","content":"Hello!"}]}'
```

The first start [downloads](README.md#model-files) the package and the weights
it names. In requests, use the model ID that `/v1/models` lists (here
`Qwen/Qwen3.5-2B`). `gufo model update`, `remove` and `verify` take the same
repository name.

Useful options:

- `--sessions N` and `--context N`: how many requests run at once, and how
  long each can be.
- `--cache-disk DIR`: keep the prompt cache across restarts.
- `--speculative off`: load the package without its drafter, which also saves
  the drafter's memory. A package with one drafts by default; the load log then
  says `speculative=package`.

Requests that set no sampling fields use the defaults the package ships, as
Gufo's other models use theirs. For Qwen4 35B-A3B that is temperature 1, top-p
0.95 and top-k 20, with thinking on or off. A package that ships none answers
greedily. For greedy output, start with `--temperature 0` or send
`"temperature": 0`. The startup log and `/props` show the values in use.

Most packages return no logits, so Gufo can't constrain or score their output.
On those, a request with `response_format`, a required or named tool,
`logprobs` or a repetition, frequency or presence penalty gets a 400 error that
names the option. So does `min_p`, unless the package samples it itself.
`tool_choice: "auto"` works with every package, but without logits the arguments
aren't held to the tool's schema, even with `"strict": true`. A value may then not
match its declared type, so check the arguments before you run the tool.

A request that sets a reasoning budget gets a 400 error when Gufo doesn't know
how the package's model ends its reasoning, unless the model answers without
reasoning. Leave the budget out for such a package.

`preserve_thinking` works with packages whose chat template has that switch,
such as Qwen4 35B-A3B. NemoChonk Nano always keeps earlier reasoning.

## Platforms

Loom runs on Linux and Windows, on the Strix Halo GPU, and needs no ROCm.

- Building from source also builds the Loom runtime, which needs CMake 3.26
  (4.2 on Windows), Python 3.12 and network access. To skip Loom, pass
  `-DGUFO_EXTENSIONS=<list>` without it.
- In a container, add `--security-opt seccomp=unconfined --ulimit memlock=-1`.
- On Windows, turn on Developer Mode, or keep `TMP` on the same drive as your
  models.
- A Loom model and a non-Loom model can't share one `gufo serve`; run them in
  separate servers.

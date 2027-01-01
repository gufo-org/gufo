# Qwen3.8 Flash-Next

Qwen3.8 Flash-Next is a mixture-of-experts model that reads text and images and
writes text. Gufo runs its Q4 GGUF, sped up with incoai's DFlash2 draft model.
The model's own multi-token prediction (MTP) head also works. DFlash2 is the
default, and which of the two is faster depends on the work; see
[Performance](#performance).

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (four shards) | Text |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` ([incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)) | DFlash2 |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | MTP (optional) |

## Run

```sh
gufo serve llm --model flash-next-q4 --sessions 2 --context 32768
gufo chat --model flash-next-q4
```

The first `gufo serve` [downloads](README.md#model-files) the weights, the
DFlash2 drafter and the image projector. Commands given the model's ID load all
three. To use files of your own, pass the path of the first shard; Gufo finds
the others. The fourth shard is the engram table (`IQ4_NL`, 28.8 GB). You can
[swap it](qwen4-35b-a3b.md#engram-table) for `Q8_0` or `BF16` from this model's
repository, marked `4 4`; the quality gain is not measured for this model.

To run the MTP head instead, add `--speculative mtp`. It is an optional 2.8 GB
file: a first start with that option downloads it, and `gufo model install
flash-next-q4 --component mtp` adds it later. [Two machines](../two-machines/README.md)
can share the model, with the head's path given as `--mtp-model`.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | `--speculative off` | The model produces one token per step. |
| DFlash2 (default) | none with the model ID, else `--dflash-model PATH` | A small draft model proposes seven tokens in one pass from the model's own hidden states; the model checks as many of them as pay off. |
| MTP | `--speculative mtp`, with `--mtp-model PATH` for a file of your own | The MTP head proposes up to seven tokens; the model checks them in one pass and keeps the ones it agrees with. |

DFlash2 always proposes a whole block of seven tokens, which costs about a
fourteenth of a decode step, and then checks only the prefix that is likely to
be kept: it learns from each request's outcomes how often its proposals at
each confidence are accepted. Greedy requests decoding together share one
draft pass, and the checked tokens go to the requests most likely to keep
them. In tool calls and JSON, it drafts only tokens the grammar admits.

MTP adapts how many tokens it proposes, up to seven. When proposals keep
failing, a request falls back to AR for a while.

Both modes also propose copies of earlier text from the same conversation, which
speeds up answers that repeat code, tool output or a previous reply. A request
decoding alone can check up to 64 copied tokens in one pass. The `timings`
object in a response reports copies as `lookup_n` and `lookup_n_accepted`.

With greedy decoding, MTP and DFlash2 produce exactly the AR output. With
sampling, all modes follow the same distribution, but the same seed gives
different text. A seeded request repeats its text in either mode, whether or
not its prompt comes from the cache and whatever else decodes beside it.

## Thinking

Thinking is on by default, with `xhigh` effort, and earlier reasoning is kept
in the conversation. Change this per request with the
[reasoning controls](../server/text.md#reasoning).

## Long context

The model's native context is 262,144 tokens. For a larger `--context`, start
the server with `--enable-yarn`; without it Gufo refuses, and at or below
262,144 the flag is an error, since it would change nothing.

**YaRN** stretches the model's position encoding to cover more tokens. Requests that stay within 262,144 tokens run unchanged; longer ones use the smallest whole stretch factor that fits, up to context / 262,144 (1.5625 for `--context 409600`). Larger factors change the output more. As of October 2026, multiple-choice accuracy stayed within noise from factor 1.5625 to 3.875.

Gufo reserves memory for the configured context at startup: about 27.5 KiB per token
with MTP. DFlash2 adds a fixed 62 MiB per session, whatever the context.

## Text adapters

Flash-Next takes [GGUF LoRA adapters and steering vectors](../lora.md). You can target the language model head (`output.weight`) when it is separate from `token_embd.weight`.

## Images

Gufo finds `mmproj-BF16.gguf` next to the target; pass `--mmproj PATH` to use
another location. Images work the same way as for
[Qwen3.8 27B](qwen3.8-27b.md#images), with every decoding mode.

## Performance

As of December 30, 2026, measured on Strix Halo:

| Workload | Speed |
| --- | --- |
| Prefill, AR | 1,683 to 1,892 tokens/s |
| Decode, one user, DFlash2, new text | 52 to 61 tokens/s |
| Decode, one user, DFlash2, copied text | up to 174 tokens/s |
| Decode, 8 concurrent users, DFlash2, new text | 178 tokens/s in total |

In the same runs, with 2,048-token prompts and greedy decoding, MTP was 1–6%
faster than DFlash2 on new text for one to eight users. On copied text MTP was
6% faster for one user, and DFlash2 1–2% faster for two to eight.

As of December 1, 2026, on eight chat prompts with thinking on, DFlash2
decodes 5% faster than MTP for one greedy user, 11% faster with default
sampling and 10–22% faster for four or eight users; on a 30K shared context
it matches MTP. MTP stays ahead on follow-up turns that rework earlier
answers (4% in a third "summarize" turn).

The [benchmarks](https://gufo.blog/benchmarks/qwen3-8-flash-next) compare
with llama.cpp. As of November 4, 2026, on four prose and code texts (2,479
positions), Gufo picks the same next token as an independent F32 reference 95.1%
of the time (mean KL 0.03409). Agreement with the original unquantized model is
unqualified, and on a test image the image encoder is 6.47% from the Transformers
BF16 encoder, above the 5% limit ([quality report](../internal/models/qwen3.8-flash-next/QUALITY.md)).

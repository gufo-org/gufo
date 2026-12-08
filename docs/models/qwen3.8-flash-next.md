# Qwen3.8 Flash-Next

Qwen3.8 Flash-Next is a mixture-of-experts model that reads text and images and
writes text. Gufo runs its Q4 GGUF, sped up with incoai's DFlash2 draft model.
The model's own multi-token prediction (MTP) head also works, but DFlash2 is
faster, most of all for sampling and several users; see [Performance](#performance)
and the [out-of-core guide](../internal/models/qwen3.8-flash-next/README.md#out-of-core-experts).

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (four shards) | Text |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` ([incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)) | DFlash2 |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | MTP (optional) |

```sh
gufo model install flash-next-q4
```

It installs the weights, the DFlash2 drafter and the image projector, and
prints the drafter's path. Add `--component mtp` for the 2.6 GB MTP head.

## Run

Pass the model ID, or the path of the first shard; Gufo finds the others.

```sh
DFLASH=~/.local/share/gufo/models/flash-next-q4/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
gufo chat --model flash-next-q4 --dflash-model "$DFLASH"
gufo serve llm --model flash-next-q4 --speculative dflash2 \
  --dflash-model "$DFLASH" --sessions 2 --context 32768
```

With the MTP head instead:

```sh
MTP=~/.local/share/gufo/models/flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
gufo serve llm --model flash-next-q4 --speculative mtp \
  --mtp-model "$MTP" --sessions 2 --context 32768
```

`--memory-budget-gb N` streams routed experts from disk and sizes the expert
cache from what remains; `--ssd-stats` reports it,
`--shadow-prefetch-streak`/`--shadow-prefetch-max-rank` tune shadow prefetch,
and the [internal guide](../internal/models/qwen3.8-flash-next/README.md#out-of-core-experts)
has the 64 GiB profile.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| DFlash2 (recommended) | `--speculative dflash2 --dflash-model PATH` | A small draft model proposes seven tokens in one pass from the model's own hidden states; the model checks as many of them as pay off. |
| MTP | `--speculative mtp --mtp-model PATH` | The MTP head proposes up to seven tokens; the model checks them in one pass and keeps the ones it agrees with. |

DFlash2 proposes a seven-token block (about a fourteenth of a decode step) and
checks only the likely prefix, learning acceptance by confidence; greedy
requests share one draft pass whose checked tokens go to the likely keepers.
Tool calls and JSON draft only grammar-admitted tokens.

MTP adapts how many tokens it proposes, up to seven. When
proposals keep failing, a request falls back to AR for a while.

Both modes also propose copies of earlier conversation text, which speeds up
answers that repeat code, tool output or a previous reply; a lone request can
check up to 64 copied tokens per pass, reported as `lookup_n` and
`lookup_n_accepted`.

Greedy MTP and DFlash2 produce exactly the AR output; sampling follows the same
distribution, but the same seed gives different text. A seeded request repeats
its text in either mode, cached prompt or not.

## Thinking

Thinking is on by default, with `xhigh` effort, and earlier reasoning is kept
in the conversation. Change this per request with the
[reasoning controls](../server.md#reasoning-controls).

## Long context

Native context is 262,144 tokens. `--enable-yarn` with a larger `--context`
allows more; the flag is an error at or below 262,144.

**YaRN** stretches position encoding to cover more tokens. Requests within
262,144 tokens run unchanged; longer ones use the smallest whole factor up to
context / 262,144 (1.5625 at 409600). Larger factors change output more;
multiple-choice accuracy stayed within noise from 1.5625 to 3.875 (Oct 2026).

Memory grows with context in use: about 27.5 KiB/token with MTP, reserved at
start; DFlash2 adds a fixed 62 MiB per session whatever the context.

## Images

Gufo finds `mmproj-BF16.gguf` next to the target; pass `--mmproj PATH` to use
another location. Budgeted (`--memory-budget-gb`) serving suppresses automatic
vision loading unless `--mmproj` is explicit. Images work the same way as for
[Qwen3.8 27B](qwen3.8-27b.md#images), with every decoding mode.

## Performance

As of October 18, 2026, on Strix Halo:

| Workload | Speed |
| --- | --- |
| Prefill, AR | 1,801.01 tokens/s |
| Decode, one user, MTP | up to 116.93 tokens/s |
| Decode, 8 concurrent users, MTP | 245.81 tokens/s in total |

As of December 1, 2026, on eight chat prompts with thinking on, DFlash2
decodes 5% faster than MTP for one greedy user, 11% faster with default
sampling and 10–22% faster for four or eight users; on a 30K shared context
it matches MTP. MTP stays ahead on follow-up turns that rework earlier
answers (4% in a third "summarize" turn).

The [full benchmarks](../internal/models/qwen3.8-flash-next/BENCHMARKS.md)
compare with llama.cpp. The
[quality report](../internal/models/qwen3.8-flash-next/QUALITY.md) covers
accuracy against the reference and between modes.

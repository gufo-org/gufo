# Speculative decoding

A text model normally writes one token per step. With speculative decoding a
small **drafter** guesses the next few tokens and the model checks all of them
in one step, so a good guess yields several tokens for the price of one.

## How it works

Each step has two parts:

1. The drafter proposes a short run of tokens. It is much smaller than the
   model, so the guess is cheap.
2. The model reads the whole run in one pass, the way it reads a prompt, and
   keeps the guessed tokens up to the first one it disagrees with. In that
   same pass it writes its own token at the first disagreement, so every
   step makes progress even when the whole guess is wrong.

![The drafter proposes four tokens; the model checks them in one pass, keeps the first two, replaces the third with its own token and drops the rest.](figures/speculative-decoding.svg)

*Figure 1. One step: the drafter guesses, the model keeps what it agrees with and adds one token of its own.*

The model decides every token, so the answer doesn't depend on the drafter's
quality, only the speed does. With greedy decoding the output is exactly the
output without a drafter. With sampling it follows the same distribution,
although on most models the same seed gives different text.

## Methods

| Method | Drafter | Models |
| --- | --- | --- |
| DFlash2 | A separate small drafter file, `--dflash-model` | [Qwen3.8 27B](models/qwen3.8-27b.md), [Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md), [Inkling 2 Mini](models/inkling-2-mini.md), [Qwen4 35B-A3B](models/qwen4-35b-a3b.md) |
| MTP | The model's own multi-token prediction head, shipped as a separate file, `--mtp-model` | [NemoChonk Nano](models/nemochonk-nano.md), Qwen3.8 Flash-Next, Qwen4 35B-A3B |
| DSpark | A separate drafter file, `--dspark-model` | [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md) |

Where a model offers both, start with DFlash2, the default. Neither method
always wins: on Qwen4 35B-A3B, DFlash2 is faster for several users and MTP for
summaries of a pasted document of 30,000 tokens or more; on Qwen3.8 Flash-Next,
MTP is slightly faster for most greedy requests that write new text. Each model
page gives its numbers.

On top of the drafter, Qwen3.8 27B, Qwen3.8 Flash-Next and Inkling 2 Mini also
propose **copies of earlier text** from the same conversation: when the answer
repeats code, a file being edited or a quote, the model checks up to 64 copied
tokens in one step. You don't turn this on. Qwen3.8 27B does it only while a
request decodes alone. NemoChonk Nano and DeepSeek V4.1 Flash also draft from
earlier text.

## Run it

Serving a model by its ID drafts with no extra option: `gufo serve`
[downloads](models/README.md#model-files) the model's default drafter with the
model, and loads it at every start.

```sh
gufo serve llm --model qwen4-35b-a3b-q4                     # DFlash2
gufo serve llm --model qwen4-35b-a3b-q4 --speculative mtp   # its MTP head
gufo serve llm --model qwen4-35b-a3b-q4 --speculative off   # one token per step
```

MTP heads of models that default to DFlash2 are optional: a first start with
`--speculative mtp` downloads the head too, and `gufo model install ID
--component mtp` adds it to an installed model. With both installed, DFlash2
runs unless you pass `--speculative mtp`.

Name a drafter file yourself for a model given by its path, and on
[two machines](two-machines/README.md) (`--tp-world-size 2`), where nothing is
added to your options.

- `--speculative` picks the method: `off`, `dflash2`, `mtp` or `dspark`, among
  those the model offers.
- `--dflash-model`, `--mtp-model` and `--dspark-model` give the drafter file.
  Without `--speculative`, `--dspark-model` selects DSpark,
  `--dflash-model` DFlash2 and `--mtp-model` MTP.
- Each model sets how many tokens its drafter proposes (DFlash2 adapts it, up
  to seven). `--draft-tokens`, `--min-draft-tokens` and `--draft-policy` are
  ignored and will be removed.

The drafter's weights take memory on top of the model's; the model pages list
their sizes.

## When it helps

Drafting pays off when the next tokens are easy to guess: code, structured
output such as JSON, answers that quote the prompt, and plain prose. It helps
less when:

- **Many users decode at once.** A batch of requests already keeps the GPU
  busy, so the gain per user shrinks. Qwen3.8 27B, for example, decodes up
  to 71.6 tokens/s for one user with DFlash2 and 128 tokens/s in total for
  eight.
- **The text is hard to predict**, such as creative writing at a high
  temperature: more guesses are rejected.
- **The context is very long.** Every step attends over the whole context,
  so a rejected guess costs more; on Qwen4 35B-A3B, MTP overtakes DFlash2
  when summarizing a long pasted document.

## Check acceptance

Every text response's `timings` object reports the drafter's work:

| Field | Meaning |
| --- | --- |
| `draft_rounds` | Steps that checked a guess |
| `draft_n`, `draft_n_accepted` | Tokens the drafter proposed, and how many the model kept |
| `lookup_n`, `lookup_n_accepted` | The same for copies of earlier text, when there were any |

`draft_n_accepted / draft_n` is the acceptance rate. `GET /slots` shows it
for each running request (see [server operations](server/operations.md)). A
long request whose acceptance stays far above the model's usual rate is often
repeating itself.

To measure the speed itself, compare `gufo bench` runs with and without
`--speculative`; see [measuring](cli/measure.md).

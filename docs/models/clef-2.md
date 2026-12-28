# Clef-2

Clef-2 is Cloudflare's decision model. It reads a state, which is any text or
JSON and optionally images, and answers typed questions about it: yes or no,
one of several options, or a level on a scale. Every option gets a probability,
and one pass over the prompt answers all questions. Gufo serves it through
`gufo serve decision` and `gufo decide`.

## Files

The first `gufo serve` [downloads](README.md#model-files) the model. The files
are the GGUFs of `ggml-org/Clef-2-GGUF`, which hold the Qwen4-35B-A3B backbone,
its n-gram table and the decision head. Qwen4-35B-A3B's own GGUF cannot stand
in for the backbone: its weights differ.

| Model | Experts | Download |
| --- | --- | ---: |
| `clef-2-q4` | Q4_K | 33.0 GB |
| `clef-2-q8` | Q8_0 | 49.1 GB |

Both downloads come with the image projector (0.9 GB). `clef-2-q4` is the usual
choice. `clef-2-q8` needs 16 GB more memory; it is faster for longer prompts
(from about 1,000 tokens) and for several short requests at once, and its
probabilities are slightly closer to those of the official model.

## Run

```sh
gufo serve decision --model clef-2-q4    # or clef-2-q8
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model":"clef-2",
       "state":{"ticket":"I was charged twice and my rent is due tomorrow."},
       "questions":{
         "refund":{"type":"noul","instructions":"Does the customer ask for money back?"},
         "team":{"type":"choice","instructions":"Who should answer?",
                 "criteria":{"billing":"Payments and refunds","technical":"Outages and bugs"}},
         "urgency":{"type":"score","instructions":"How urgent is this?",
                    "criteria":["can wait","this week","today"]}}}'
```

`gufo decide --model clef-2-q4 --request request.json` answers without HTTP.

## Requests

- `state` is required and may be any JSON value.
- `questions` maps an id to a question. `type` is `noul` (yes or no), `choice`
  or `score`. `instructions` is the question; without it the id is the question.
- `criteria` is required for a choice, as an object from option to description,
  and for a score, as the list of levels from low to high. For a `noul` it may
  replace the descriptions of `true` and `false`.
- `images` is a list of base64 data URLs (PNG, JPEG or WebP). Web addresses are
  refused, because requests are answered one after another and a slow download
  would hold up the others. Without the projector an image returns 400.
- `videos` are not supported and return 400.

## Answers

- `noul`: the probability of yes.
- `choice`: the most probable option, its probability as `confidence`, and the
  probability of every option.
- `score`: the expected level, the probability of the most probable level as
  `confidence`, the levels as `legend`, and the probability of every level.

Probabilities have four decimals. `usage.input_tokens` counts the whole prompt.

## Limits

The prompt holds up to 16,384 tokens by default, as in the official
implementation; `--context` changes this. A state that does not fit is cut at
its end without an error. Questions that do not fit return 400.

With `clef-2-q8`, short requests that arrive together share a pass: several clients
get more answers per second, with the same answers. In a single burst of four,
the slowest answer comes earlier, but the median one later.

The model has no audio input, although `/v1/models` lists audio for every
decision model that takes images.

Speed, memory and accuracy are in the
[benchmarks](../internal/models/clef-2/BENCHMARKS.md) and
[quality](../internal/models/clef-2/QUALITY.md) pages.

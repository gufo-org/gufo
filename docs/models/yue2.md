# YuE2 3B

YuE2 writes a song from a style description and lyrics: it plans an ABC score,
then generates 48 kHz stereo audio that follows it. You can edit the score and
generate again.

## Licence

The YuE2 code is Apache-2.0, but the weights are **CC BY-NC 4.0** with an
extra permission for individual creators: individuals may monetise the songs
they make; companies need a commercial licence from HKUST / M-A-P. Gufo doesn't
ship the weights.

## Files

YuE2 needs two directories: the model and an audio decoder. `YuE2-Vae` is the
decoder for listening; `YuE2-Vae-legacy` is the one behind the published
WildSongBench scores.

The first `gufo serve` of `yue2-3b` or `yue2-3b-legacy`
[downloads](README.md#model-files) both and puts the decoder in the model's
`vae` directory, where Gufo looks for it. To download by hand instead:

```sh
hf download m-a-p/YuE2-3B --revision 8f24312f187763b9854adeec87e437e2b03bbff1 \
  --exclude "assets/*" --exclude "*.whl" --local-dir models/YuE2-3B
hf download m-a-p/YuE2-Vae --revision 152733a19ad43aa67e367f9b5503ef8075bb5126 \
  --exclude "assets/*" --local-dir models/YuE2-Vae
```

Gufo also finds `YuE2-Vae` next to the model directory, or a saved pipeline
directory (`pipeline.json` naming both). Pass `--vae-model DIR` to choose
another decoder.

## Run

YuE2 runs on the experimental audio generation server. Songs take minutes, so
the server runs them as jobs:

```sh
gufo serve audio-generation --model yue2-3b
curl -sS http://127.0.0.1:8080/v1/audio/music -H 'Content-Type: application/json' \
  -d '{"model":"yue2-3b","prompt":"English, warm piano pop, expressive female voice, 88 BPM",
       "lyrics":"[Verse]\n...\n[Chorus]\n..."}'
```

1. `POST /v1/audio/music` creates a job and returns its `id` (202). Send
   `Prefer: wait` to get the WAV in the same response instead.
2. `GET /v1/audio/music/{id}` reports its status, phase and progress.
3. `GET /v1/audio/music/{id}/content` downloads the WAV.
4. `GET /v1/audio/music/{id}/score` downloads the ABC score.
5. `DELETE /v1/audio/music/{id}` cancels the job and deletes its files.

Write lyrics with section tags such as `[Verse]` and `[Chorus]`; leave them out
for an instrumental. The model chooses the length and stops on its own, at most
after 360 s; `duration` sets a shorter maximum. There are no tempo, key or
language fields: put them in the prompt or in the score.

| Field | Meaning |
| --- | --- |
| `score` | Play this ABC score instead of planning one |
| `plan_only` | Write the score and stop; the job has no audio |
| `guidance` | Classifier-free guidance; default 1 (off), 1.01 with planning off |
| `steps` | Acoustic solver steps (default 32) |
| `seed` | Seed (default 831001, upstream's) |
| `gufo.planning` | `full` plans a score with chords (default), `melody` a melody only, `off` no score |

To edit a song, request it with `plan_only`, edit the score, then request it
again with `score`. `gufo` also takes `abc_<field>` and `semantic_<field>`
overrides of each stage's sampling, where the field is `temperature`, `top_p`,
`top_k`, `repetition_penalty`, `penalty_window`, `min_tokens` or `max_tokens`.
The job's `gufo.phase` is `plan`, `semantic`, `acoustic` or `decode`;
`gufo.total` is 0 while the model is still choosing the length. A job whose
model hit a token budget reports `gufo.finish: "truncated"`; its audio still
plays. `GET /v1/models` lists the fields and options the model accepts. The
other request and job fields are in the
[server reference](../server/media.md#media-jobs).

## How it runs

The four upstream stages run on the GPU: planning and semantic tokens on the
autoregressive half of the model, a 32-step midpoint flow-matching solve on its
non-autoregressive half, and the FP32 Oobleck decoder. Each stage is checked
against the upstream CPU reference: as of December 12, 2026, the planning and
semantic logits match it at cosine 0.99989 or better with the same top token,
the acoustic latents within 1.016% relative error and the decoder within 6.1e-7. A seed
repeats Gufo's own song, not upstream's, because sampling uses a different
random generator. These checks measure agreement with upstream, not musical
quality; see the [implementation notes](../internal/models/yue2/README.md) and
[quality report](../internal/models/yue2/QUALITY.md).

## Performance

As of December 30, 2026, measured on Gorgon Halo under Linux, a 43.6-second song
from a supplied 227-token score takes 22.3 s: 11.8 s for the semantic tokens,
9.5 s for the acoustic solve and 0.8 s for the decoder. Planning a score first adds
the planning stage, about 20 s for a 930-token score. See the
[benchmarks](https://gufo.blog/benchmarks/yue2).

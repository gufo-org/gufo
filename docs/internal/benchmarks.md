# Benchmark methodology

How benchmark numbers are produced, compared and retained. The public summary
is [benchmarks](../benchmarks.md). Measure release binaries (`nix build`, then
`result/bin`). Per-model results and qualification gaps live in:

- [Clef-2](models/clef-2/BENCHMARKS.md)
- [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash/BENCHMARKS.md)
- [EmbeddingGemma 2](models/embeddinggemma-2/BENCHMARKS.md)
- [Inkling 2 Mini](models/inkling-2-mini/BENCHMARKS.md)
- [Loom packages](models/loom/BENCHMARKS.md)
- [MiniMax H3](models/minimax-h3/BENCHMARKS.md)
- [Qwen-Image-2.1](models/qwen-image-2.1/BENCHMARKS.md)
- [Qwen3.8 27B](models/qwen3.8-27b/BENCHMARKS.md)
- [Qwen3.8 Flash-Next](models/qwen3.8-flash-next/BENCHMARKS.md)
- [Qwen3-ASR](models/qwen3-asr/BENCHMARKS.md)
- [Qwen3-Reranker-0.6B](models/qwen3-reranker-0.6b/BENCHMARKS.md)
- [Qwen3-TTS](models/qwen3-tts/BENCHMARKS.md)
- [Qwen4 35B-A3B](models/qwen4-35b-a3b/BENCHMARKS.md)
- [YuE2](models/yue2/BENCHMARKS.md)

## Model benchmark driver

`tools/bench/model-bench.py` measures the tables of a model's `BENCHMARKS.md`
over HTTP for Gufo and for the reference project of its category (llama.cpp
for the LLMs), records the results in the model's
[results file](#results-file), and renders the tables and SVG charts between
the `<!-- bench:<id> -->` markers from it. Workloads and table layouts are
declared in `docs/internal/models/<model>/artifacts/bench.json`; the
`benchmark-model` skill in `.agents/skills` describes the procedure.

Companion and studio models (ASR, TTS, image, embedding, reranking,
decisions) run through the same driver with `--weights` set to their snapshot
directory or GGUF, for Gufo only; `tools/bench/bench-model.py <model>` finds the weights, unloads
llama-swap, waits for the GPU to cool and contains each table. ASR, TTS,
image and decision tables also write [samples](#samples).

Reference runtimes are explicitly selected Nix packages, excluded from Gufo,
the normal development shell and hosted checks:

| Reference | Package | Executable |
| --- | --- | --- |
| Qwen AR / DFlash2 | `.#llama-cpp-reference` | `llama-server` |
| Flash-Next MTP | `.#llama-cpp-mtp-reference` | `llama-server-mtp` |
| Inkling 2 Mini AR | none yet: a llama.cpp `4c92c5bfb` ROCm build, passed with `--reference-binary` | `llama-server` |

For example, enter the development shell and add only the needed baseline:

```sh
nix develop
nix shell .#llama-cpp-reference .#llama-cpp-mtp-reference
python3 tools/bench/model-bench.py --model qwen3.8-flash-next --gguf "$MODEL" \
  --mtp "$MTP" run --target reference --table single-drafter
```

New or refreshed text-model cards use the same pp2048 prose/copying prompts
for single-user d0 and concurrency, with tg128. The driver shares their prompt
generator and records prompt hashes. C1 should cross-check d0; investigate
input, cache, controller and timing differences before attributing a gap to
batching. Short repeated-word corpora remain useful quality probes, but their
rates cannot replace these matched workloads.

For decode comparisons, set `prefill_first: true` in the concurrency table.
Prepare every session with the full prompt and one output token, wait for all
preparations, then time identical tg128 requests with prefix reuse. The driver
pins llama.cpp slots and rejects replay exceeding four prompt tokens. This keeps
peers' long prefills outside llama.cpp's elapsed generation timer; Gufo reports
active decode time. Preserve a separate fresh AR completion-hash control.

Nothing timed is a server's first request of its shape. Before the timed
repetitions of each single-user depth, the driver sends one discarded request
at that depth: the same prefix and a pp2048 turn of its own text, with the
table's output length. Each concurrency level's own server runs the table's
`warmup` rounds (default 1) of that cohort before timing: a prepared cohort
warms up prepared, then decodes 16 tokens. Without them, the first request at
a new depth ran up to 30% slow on DeepSeek V4.1, which streams experts from
disk, and the first decode after loading measured 15-23% low. They replace the
per-server startup request, which warmed only d0's shape. `run --warmup N`
sets both counts; 0 times cold starts, for experiments only. Each run's notes
record the count. Cells stay the mean (± sd above one repetition): once the
cold sample is excluded the repetitions are warm, and at the default single
repetition mean and median are the same sample.

## Samples

A companion or studio model's run also writes what it produced, so readers
can hear and see the output the numbers belong to. They live in
`docs/internal/models/<model>/samples/`, beside `benchmarks.json`, and the
website syncs both from `main`:

- `samples.json` (`"schema": "gufo-benchmark-samples/1"`) lists each sample:
  its `id`, `kind` (`transcription`, `speech`, `image` or `decision`), file
  (`audio` or `image`), what produced it (input text, prompt, seed, steps,
  size, variant) and its timings. A `decision` sample is an
  [example](#decision-models) with its questions and answers. A page must
  escape every text in the file.
- Audio is Opus (32 kb/s for a recording, 48 kb/s for generated speech) and
  images WebP at quality 82, so a model's samples stay under 2 MiB.
- `words` are live captions: each word with the time, from the start of the
  audio, that Qwen3-ASR's live transcription (`/v1/realtime`) sent it while
  the audio streamed at its own pace. They show what a listener reading live
  captions sees, delay included. Generated speech is captioned the same way,
  which also shows whether it says its input. Qwen3-ASR returns no word
  timestamps, so no caption is aligned after the fact.

Only recordings the repository may publish are used: the ASR sample is
`tests/functional/fixtures/audio/clear-english-voice.wav`, and the TTS Base
voice is cloned from it. `python3 tools/ci/check-benchmarks.py` checks that
every listed file exists, no other file is in `samples/`, and the directory
stays within its size budget.

## Results file

Each model's results live in one file,
`docs/internal/models/<model>/benchmarks.json` (`"schema": "gufo-benchmarks/2"`,
[JSON Schema](../../schemas/benchmarks.schema.json)). It is the source
gufo.blog/benchmarks publishes from `main`: a push to `main` that changes a
results file or the benchmark schemas sends the `gufo-benchmarks` dispatch
(`.github/workflows/benchmarks-website.yml`), and gufo-org/website syncs the
pages from that revision.

A **Loom package**, a model loom-fun publishes on Hugging Face that Gufo's
core `loom` extension serves, keeps its file in
`docs/internal/loom/<package>/benchmarks.json`, with a rendered
`BENCHMARKS.md` beside it. Its `model.package` names the package's Hugging Face
`repo` and the `revision` measured, so the website can show the results on the
package's catalogue entry. `tools/ci/check-benchmarks.py` checks these files
like the models' files, and the release freshness gate requires a new run of
every package when `src/models/loom/` changes. It does not read
`docs/internal/models/loom/benchmarks.json`, which holds older numbers of other
packages.

A results file holds:

- `model`: id (the directory name), name, category, summary, optional
  `short`, `format`, `notes` and `variants`, `sources`, the path globs of the
  code the model runs on, and for an LLM `max_context`, its native context in
  tokens (the GGUF context length; required in every /2 file), and `drafter`,
  the drafter its published serving command runs (`mtp`, `dflash2`,
  `dspark`). `default_variant` names the variant the highlights show (the
  first of `variants` when absent). Highlights are not in
  the file: they derive from the category profile (see
  [Comparable categories](#comparable-categories)).
- `hosts`: machine fingerprints by `fingerprintId`, each with its `platform`
  (see [Platforms](#platforms)). Results migrated from
  older cards keep only the fields their card states (`gpuArchitecture`,
  `osName`, `rocmVersion`) under a descriptive key, and their run notes say
  which provenance the card lacked; their `platform` is Strix Halo, the only
  gfx1151 platform measured before the field existed.
- `engines`: Gufo (`subject`) and each reference project (`reference`).
- `runs`: one measurement session of one engine build: `version` (Gufo commit
  or reference build), date, host, server command, notes, and for Gufo
  `dirty`, `build` and `patch_id`, the rebase-stable identity of the measured
  working copy against `--base` (`gufo.benchmarks.code_patch_id`; see the
  [freshness gate](testing.md#benchmark-freshness-gate)).
- `suites`: one per rendered table, `id` = marker id. A suite names its
  `fixed` parameters, the `axes` that vary across its rows, its `metrics` and
  the `compare` engine. Each result is one engine at one axis point, with a
  `status` (`measured`, `todo`, `unsupported` with a `reason`, or
  `inconclusive`), its `run` (required when measured or inconclusive; an
  unsupported result may name the run that found it unmeasurable), metric
  values (`value`, `sd`, `n`, and `digits`, the decimals it was reported with
  when not 2). A reference cell declared unmeasurable by hand is `unsupported`
  with `"declared": true` and no run. Every run is referenced by a result and
  every host by a run. A suite's optional
  `display` changes only the Markdown: `columns` shows an axis as column
  groups, `ratio` adds a speed ratio between two of its values, `labels`
  renames an axis header, `units` shows a metric in another unit of the same
  dimension.

Raw per-sample data that is never rendered (counts, completion hashes, cohort
reports) is `evidence`. It stays local, next to the run logs, and is never
committed or attached to a pull request: an in-tree `benchmarks.json` carries
none, and no model directory has an `artifacts/evidence/` directory.
model-bench `run`, `record` and `declare` write it under their `--log-dir`
(default `artifacts/model-bench/`, ignored by Git) as
`evidence/<model>/<run-id>.json` (`"schema": "gufo-benchmark-evidence/1"`):
the run's own `evidence` and a `results` list of `{suite, params, evidence}`
for the results naming that run. An `--artifacts-dir` experiment keeps its
evidence apart, in `evidence/<model>/artifacts-dir/<key>/`, where `<key>` is
derived from the experiment directory's path, so it never collides with or
merges into the model's own evidence (`--config` alone still writes the
model's `benchmarks.json`, and so its evidence directory). They read it back,
so a speculative serving run finds the isolated AR completion hashes measured
earlier on the same machine; on a fresh checkout, or in a new experiment
directory, measure C1 AR first. model-bench also moves inline `evidence` of an
extension's `benchmarks.json` (`--bench-dir`) to the local directory when it
writes that file: benchmarking never pushes evidence, in gufo or in an
extension. The check rejects inline
`evidence` in an in-tree file and an `artifacts/evidence/` directory beside
it. The schema keeps `evidence` optional on runs and results, so readers and
extension files may still carry it inline.

### Platforms

A platform is one hardware product line: Strix Halo (Ryzen AI Max 3xx,
Radeon 8060S/8050S), Gorgon Halo (Ryzen AI Max 4xx, Radeon 8065S) and Strix
Point (gfx1150). Gorgon Halo is also gfx1151 but faster, so numbers are
compared only within one platform. Every in-tree host records `platform`;
model-bench `run` and `record` derive it from the fingerprint with
`PLATFORM_RULES` in `tools/gufo/benchmarks/core.py` and stop on hardware no
rule names, so new hardware adds a rule first. A result's platform is its
run's host's; results without a run belong to the model's default
`model.platform` (Strix Halo when absent). One engine can hold a result at the
same params on each platform, and a new run replaces only the result on its
own platform. The check rejects a subject result and its `compare` reference
at the same params that share no platform. Highlights show the model's
default platform.

A card may opt in to one exception: `model.reference_platform` names the
platform its reference engine was measured on when that is not the default.
Those reference results then stand in the default platform's tables and gains.
Use it only for platforms of close performance, and say in the card where each
engine ran; every host still records its own platform.

Each table shows one platform. `<!-- bench:<suite> -->` renders the default
platform; results on another platform render only in
`<!-- bench:<suite>@<platform-slug> -->` (for example
`<!-- bench:single-ar@gorgon-halo -->`), and the check fails while a marked
suite has results on a platform without its marker. Publish Strix Halo as
the default; measure a reference on the same platform as the Gufo run it is
compared with.

Metric, parameter and category ids, labels and units are defined once in
[`schemas/benchmark-metrics.json`](../../schemas/benchmark-metrics.json).
Metric ids name no unit and values are in base units (seconds, bytes, tok/s);
a metric's `display_unit` says how tables show it. The `model_variant`
parameter is a row axis over `model.variants`; a suite measuring one variant
sets its `variant` field instead. Its
profiles say, per category, what is tracked, when to re-measure, and which
suites are required; a required id `R` is met by the suite `R` or by
per-variant suites `R-<variant>`. `python3 tools/ci/check-benchmarks.py`
(part of `nix flake check`) validates every results file against the registry
and checks that each `BENCHMARKS.md` table is rendered from it; required
suites with only `TODO` results are reported, and a `BENCHMARKS.md` with
`bench` markers but no results file fails. In-tree files need non-empty
`model.sources` and a summary that is no longer the `TODO` placeholder. The
library behind it and the driver is `tools/gufo/benchmarks/` (standard
library only).

To add an LLM, run the driver once to create the file, then fill in
`model`. Categories without a model-bench runner (music, video, 3D) measure
with their own tooling and add each run with
`model-bench.py --model <model> record --input <file>`: a
`gufo-benchmark-record/1` file naming the engine, run date, command and notes,
new suites and results. `record` takes a Gufo run's commit, `dirty` and code
`patch_id` from the checkout and the host from `gufo diagnose --fingerprint
--json`, and writes nothing unless the whole file validates. `render` then
fills every marker whose suite has no model-bench layout with the generic
table: axis columns, then each metric per engine with a gain column. A
`bench.json` table with `"layout": "generic"` keeps its suites in the generic
table as well, so `run` writes into tables published before the model had a
workload spec (Qwen4-35B-A3B) without changing their layout. A new metric,
parameter or category is an entry in the registry, not a schema change.
Declare a reference cell the reference cannot measure with
`model-bench.py --model <model> declare --table <id> --reason "<why>"`.

A table goes in `benchmarks.json` when each of its cells is one engine
build's value at one parameter point, so the renderer rebuilds it and derives
the gains. Every other table stays hand-written outside the markers:
comparisons of two Gufo builds (a pull request against main, before and after
a change), paired changes against a stock request in the same process (the
text LoRA overhead tables), fits derived from other suites' results (cache cost
calibration), ratios across platforms or to a hardware ceiling, profiles,
kernel microbenchmarks and quality results. Another platform is no reason to
keep a table by hand: its results go in the same file under a
`@<platform-slug>` marker, as the Qwen3.8 27B Strix Point table does.

The re-measure rule: before a release, the `benchmarks.json` of each model
whose `model.sources` changed since the previous release holds a Gufo run made
since that release, whatever was merged after it (for a single `perf` pull
request, or a `feat` one touching kernel paths, a new run is advisory), that re-measures every measured point
of its derived highlights at depths up to 131,072 (without any, one of the
profile's required suites); deeper canonical depths, up to `max_context`, are
measured in campaigns and releases, not per pull request. Models
reached only through includes
are listed, not required. The `benchmarks-not-affected` label, with the reason
in the pull request body, waives it. The
[freshness gate](testing.md#benchmark-freshness-gate)
(`tools/ci/check-benchmarks-fresh.py`) enforces the rule and the label.

### Comparable categories

Each category profile in `benchmark-metrics.json` defines the canonical
suites every model of that category is measured on: per suite its `axes`,
`metrics`, `fixed` settings and its parameter `grid` (crossed; `"$variants"`
stands for the model's variants) or explicit `points`. Results at the
canonical cells compare across models; other cells are allowed (an extra
depth such as 12,288) but stay outside the comparison. The check reports, as
notices and never as errors, each canonical cell without a measured result,
each suite whose `fixed` settings or metrics differ from the profile's, and a
`bench.json` that measures a drafter other than `model.drafter`.

The LLM depth grid is 0, 4,096, 8,192, 16,384, 32,768, 65,536, 131,072,
262,144, 524,288 and 1,000,000 tokens. Its `context_fit` keeps the depths
where a whole turn (depth, prompt and output) fits `model.max_context`, then
adds the deepest 4,096-aligned depth that still fits. Each depth fits with its
depth tolerance free (`gufo.benchmarks.DEPTH_TOLERANCE`, 0.5% and at least 32
tokens, model-bench's default `depth_tolerance`): a prefix estimated from a
short tokenizer probe can come out that much longer, and the server cannot
exceed the model's context. That gives 258,048 for a 262,144-token model. The
grid stops at 1,000,000, below the 1,040,384 that would fit a 1,048,576-token
model: at that depth greedy decoding can end before its 128 tokens, so a
1,048,576-token model's deepest depth is 1,000,000. A `bench.json` single-user table lists every
canonical depth, each fitting its `context` or `long_context` with the
tolerance free; depths beyond `context` run on a second server started with
`long_context` tokens. `run --context N` caps every server, so a depth that
does not fit `N` is an error: leave it out with `--depths`.

Image models compare at their own recommended steps: `steps` stays a
per-model setting, an axis of the model's suites rather than of the profile's
cells, so each model counts at the steps its serving command uses (Qwen-Image
2.1 at 40, its Turbo variant at 8).

A canonical cell a model cannot fill is `unsupported` with its reason, and
the check counts it as settled.

Speculative decoding is one suite family whatever the drafter:
`single-drafter` and `multi-drafter` (or their `-<variant>` suites), with the
drafter technology in `fixed.drafter` and `mode` = `ar` | `drafter` in multi
tables. A suite named after its drafter (`single-mtp`) is rejected. The
canonical drafter suites always hold the drafter the model serves by
default, `model.drafter`. Results for another drafter the model also
supports go in model-specific suites `single-drafter-<drafter>` and
`multi-drafter-<drafter>` (then `-<variant>`, `-tp2`: `single-drafter-mtp-q8`),
which are published but stay outside the comparison and the highlights; a
canonical suite of another drafter, or a `-<drafter>` suite of the served one,
is an error. In `bench.json`, `speculative` is the served drafter and the
canonical tables measure it; a table of another drafter sets `"drafter": "mtp"`,
is named `<kind>-drafter-mtp`, and runs the `drafters.mtp` block (Gufo
options, reference options and build). Qwen3.8 Flash-Next and Qwen4 35B-A3B
serve DFlash2 and keep their MTP tables this way; `tp2_drafter` names the
drafter their TP=2 tables run, because a pair refuses DFlash2. When
`model.drafter` is set, the profile's `drafter` suites are required; the
check also reads the model's `src/models/*/extension.json` and fails when a
default-installed component that the provider names in
`serving.draft_options` has no matching `model.drafter`, or when the model's
`sources` match no manifest. A model with a `package` may name the drafter
the package brings, which no manifest lists. A `bench.json` that measures
another drafter names its drafter tables `<kind>-drafter-<drafter>` too, so model-bench never
stores them in the canonical suites; it is a notice for now. TODO: it becomes
an error after the DFlash2 re-measurement campaign, once every `bench.json`
measures its model's served drafter. A device comparison
is likewise `devices`, with the device an axis value. A suite whose drafter
or setup Gufo no longer supports keeps its results with `retired: {reason}`:
it renders with the reason and stays out of the required set and the
comparison (Inkling 2 Mini's DSpark suites, #1573).

Highlights derive from the profile's `highlights`: suite, metric, optional
`over` axis (a curve over the canonical cells) and params. All of a model's
highlights show one variant, `model.default_variant` or else the first
listed: a required id `R` resolves to the suite `R`, else to that variant's
`R-<variant>`, and a card whose suite that variant lacks reads not measured
yet rather than showing another variant. For an LLM they are the prefill and
decode curves over the canonical depths and aggregate decode at 8 users. A
model that serves a drafter shows them with it, as users run it: `drafted`
names the suite and params that replace the AR ones. Unmeasured, they read not
measured yet, never another drafter's or the AR numbers. Without
`max_context` (an extension's /1 file), a curve runs over the grid depths the
suite measured. Extensions derive them the same way: a hand-picked list
cannot be compared with another model's. `gufo.benchmarks.highlights` returns
each with its points and results.

### Decision models

Decision models (`gufo serve decision`) define their own request and response
shapes, so the `decision` profile measures what they share: `POST
/v1/systemone` with a text `state`, `noul`, `choice` and `score` questions,
and optionally a picture (`images`) or a recording (`files`). Every model
answers the same requests, from
[`tools/gufo/model_bench/decision/`](../../tools/gufo/model_bench/decision/README.md):

| `workload` | `input_words` | `questions` |
| --- | ---: | ---: |
| `text` | 32, 512, 4,096 | 1 |
| `text` | 512 | 16 |
| `image`: 32 words and a 1024×1024 picture | 32 | 1 |
| `audio`: 32 words and a 10 s recording | 32 | 1 |

Each row reports the median request, the questions answered per second and the
input token throughput. Size is in words because one text gives each model a
different token count; the run's notes list the tokens of each request. A
ticket number at the start of the text differs in every request, so a prompt
cache cannot answer it. There is no concurrency axis: Gufo serializes the
calls of a decision model, so concurrent requests queue and add no throughput.
There is no accuracy metric either: no fixed set is fair to models trained on
different question types. Report accuracy in the model's `QUALITY.md`.

`memory` has one row per kind of input: the server's peak over the longest
text request and the 16-question one, or over a request with a picture or a
recording. A box, a video or another question type is a suite of the model's
own, outside the comparison.

To measure an extension's model, copy
`tools/gufo/model_bench/decision/bench.json` to `<docs>/artifacts/bench.json`
in the extension and fill in the names. For a kind of input the model does not
take, add the reason to its point in `requests` and `memory`:

```json
{"workload": "audio", "input_words": 32, "questions": 1, "unsupported": "The model takes text and pictures."}
```

Then, from a Gufo checkout, with the extension installed:

```sh
python3 tools/bench/model-bench.py --model <model> --gufo result/bin/gufo \
  --bench-dir <extension>/docs --extension NAME=VERSION@REVISION \
  --weights MODEL.gguf --mmproj MMPROJ.gguf \
  run --target gufo --drop-caches "python3 tools/bench/bench-model.py evict MODEL.gguf MMPROJ.gguf"
```

The examples below need `ffmpeg`; `nix develop -c` provides it. The first run
creates `<docs>/benchmarks.json`. The driver refuses a picture
or recording that adds no input tokens, because a server may ignore a field it
does not know. It also sends each `unsupported` request once: the server must
refuse it with an HTTP 4xx or ignore the file, so the reason cannot hide a failure.
A model whose context is too short for a text request marks that point, and
`memory` leaves the request out. An extension with two models has one directory, and one file,
for each.

After the timed requests, the `requests` table also asks the model a few
**examples** and stores them as [samples](#samples), so readers can see what a
decision model answers. They prove nothing in general, so nothing is counted
or averaged over them and no highlight comes from them.

- **Standard examples** are the six in
  `tools/gufo/model_bench/decision/examples.json`: four texts, a picture and a
  recording. Every decision model has them; one whose input the model does not
  take is listed as `unsupported`. A model with a request format of its own
  marks every `text` point `unsupported`; the driver then checks that the
  server refuses each text example and lists it with that reason.
- **Custom examples**, at most six, are optional and chosen by the model's
  author to show what the model is specialized in. They go in `examples` in
  `bench.json`:

```json
{
  "id": "badge",
  "title": "Personal data in a picture",
  "input": "A user wants to post this picture.",
  "image": "artifacts/examples/badge.png",
  "media": "A drawn badge of an invented person, with name, address and phone number.",
  "questions": {"personal": {"type": "noul", "instructions": "Does the picture show personal data?"}},
  "expected": {"personal": true}
}
```

An example holds up to 2,000 characters of text, eight questions and one file
of up to 2 MiB: an `image` (JPEG, PNG or WebP) or an `audio` recording (WAV),
as a path inside the benchmark directory. Commit it before you measure. Use
only material you may publish, and invent any personal or secret data in it.
`expected`, optional, is the answer you expect, written before the run: `true`
or `false` for `noul`, an option for `choice`, a level's number from 0 for
`score`. The model never sees it. An answer matches when a `noul` is on the
expected side of 0.5, a `choice` is the same option, or a `score`, which may be
fractional, rounds to the expected level.

Choose two to four examples of what the model is for, with at least one where
the right answer is no, so they do not only show hits. Do not change an example
or its expected answer after seeing the model's output.

Each stored entry (`"kind": "decision"`) adds the `set` (`standard` or
`custom`), the `run` in `benchmarks.json` that answered and the `answers`
exactly as the server returned them. Never write or edit answers by hand; run
the table again.

### Schema versions

Additive fields keep the current major, and readers ignore unknown fields.
Removing or renaming a field, or changing its meaning, moves to the next
major. `gufo-benchmarks/2` renamed drafter-named suites, made highlights
derived and added `max_context`, `drafter` and `retired`.
`tools/gufo/benchmarks/core.py` `upgrade` reads a `gufo-benchmarks/1` file as
/2 in memory, so `validate` accepts an extension's /1 file; an in-tree /1
file is an error. Upgrade a model directory with

```sh
python3 tools/bench/model-bench.py --model <model> migrate   # or: --bench-dir <dir> migrate
python3 tools/gufo/benchmarks/migrate.py [--check] <model-dir>...
```

It upgrades `benchmarks.json` (renamed suites and `mode` values, drafter in
`fixed`, `max_context` and `drafter` for in-tree models, another drafter's
suites moved to `<kind>-drafter-<drafter>`, TODO suites of the served drafter
when they are missing), rewrites `BENCHMARKS.md` markers and chart links,
renames `artifacts/charts/` files, and in `bench.json` renames drafter-named
tables and workloads by the same rule, merges the canonical depths and sets
`long_context`. A /1 file measuring two drafters, or a /2 file of an earlier
migration whose canonical suites hold another drafter, upgrades by the same
rule; `core.upgrade` without a served drafter (an extension's /1 file) keeps
a lone drafter canonical and names several by their drafter.
Runs, hosts and result values are kept unchanged. A `bench.json` that still
measures a retired drafter is left alone with a warning: take that model's
`bench.json` and `BENCHMARKS.md` from `main`. Then `render`. Readers such as
the website sync accept the current and previous major.

Extensions publish the same file. Run the driver from the extension's
repository with `--bench-dir <dir>` (its `BENCHMARKS.md`, `bench.json` and
`benchmarks.json`) and `--extension NAME=VERSION@REVISION`: every Gufo run
then records `run.extension` and the file carries no `model.sources`. The
extension registry is designed to read it at the release revision, or at an
earlier commit that differs from it only in the results file and Markdown;
that reader is added separately from the file.

## Direct and serving measurements

`gufo bench` measures the model path. Keep model artifact, prompt length,
generation length, context depth, speculative mode, and sampling controls
fixed when comparing runs. `pp2048` means 2,048 new prompt tokens; context
depth is separate from the amount of new prefill work.

`tools/serving/gufo-serving-bench.py` measures HTTP serving with synchronized
requests. It distinguishes server-stage prefill/decode throughput, scheduler
and client TTFT, token ITL, whole-request throughput, and aggregate concurrency
throughput. C1 serving and a direct single-user benchmark are comparable only
when prompt, cache state, sampling, speculation, and timed scope match.

Model tables report the **sum of individual request decode rates** in each
concurrent group, averaged across measured groups. Prefill and queue time
remain in the latency diagnostics. The tables of a TP2 pair divide the group's
output tokens by its wall time instead: a request's decode time leaves out the
time it waits for the others, so sessions that take turns would add up to
several times the real speed. Pending measurements are **TODO**;
comparisons prevented by missing reference features are **N/A**, with a reason.
Whole-request throughput is not a substitute for decode timings.

`--endpoint-profile openai` supports other OpenAI-compatible servers. Missing
server-stage metrics remain null. `--reference-report` compares completion
hashes against an existing C1 reference; category filters select a focused
subset. Qualify acceptance with a fresh server so prompt-cache hits do not
hide work. See [serving benchmark commands](performance.md) for invocation.

`tools/serving/gufo-interface-bench.py` measures the serving interface rather
than the model. It speaks raw HTTP/1.1 to report connect, first response byte,
first SSE event, client TTFT, inter-token gaps with p99 and >10/30/100 ms
counts, events and bytes per read, and the delta between client TTFT and the
server's `usage.gufo.ttft_ms`. That server clock runs from backend entry to
the first selected token, so the delta also holds request parsing, admission
and SSE emission. A small overhead request compares fresh and reused
connections; each stream opens its own. A client-visible stall can then be
attributed to the interface before it is treated as a model regression. It
uses the serving benchmark's prompt, sampling, cache policy and concurrency
levels. The artifact records the served model ID, the source revision and a
prompt SHA-256, and omits hosts, base paths, prompts, generated text, token
IDs and timestamps.

`tools/serving/gufo-mixed-bench.py` measures how decoding requests share the
server with cold prefills. It runs N concurrent decoding requests, N
concurrent long prefills, then mixed shapes (`--shapes 2x2,6x2`, generators x
prefillers) where the prefills start `--lead-s` seconds after the generators.
Each mixed record reports the generators' summed token rate and longest
inter-token gap alone, during the prefill and after it, plus the prefill rate.
Every prompt is unique with `cache_prompt: false`. A window counts only when
each request's streamed pieces match the server's `completion_tokens` within
1% and every generator spans it; otherwise the record is invalid and says why.
The artifact omits the base URL.

`tools/bench/speculative-corpus.py` compares direct autoregressive and
speculative token traces. Request correctness, acceptance, and end-to-end
speed are separate requirements.

## Quality method (matched-token, per position)

Use the independent references and model-owned limits described in
[testing](testing.md). Tokenize once and feed teacher and candidate the same
predetermined history. Compare full next-token distributions before appending
the next evaluation token. Free-running text cannot isolate numerical error
after the first differing choice.

```text
p_t = softmax(teacher_logits)
p_c = softmax(candidate_logits)
KL  = sum_v p_t[v] * (log p_t[v] - log p_c[v])
NLL = -log(p_c[target_token])
```

Record non-finite counts, normalized-logit error, KL, teacher-token
NLL/perplexity, top-1 agreement, and top-k overlap as applicable. Aggregates
are over scored positions. A changed tokenizer, template, suite, or history
changes the comparison identity.

Capability evaluation is separate: [gufo eval](../cli/measure.md) grades free-running
answers through the OpenAI-compatible server.

## Focused kernel measurements

Build development tools with `cmake --preset gpu-test` and
`cmake --build --preset gpu-test --target gufo-kernel-bench tune_hipblaslt`.
They are omitted from the production package.

`gufo-kernel-bench` exercises production HIP entry points without loading a
model. Correctness sentinels run outside the timed interval:

```sh
./build/gpu-test/gufo-kernel-bench --help
./build/gpu-test/gufo-kernel-bench \
  --case decode-attention --context 4096,8192,12288,16384 \
  --warmup 5 --repetitions 30 --json
```

Standalone microbenchmarks under `tools/bench` and model-specific tool folders
report component correctness alongside timing. Their numbers do not replace
end-to-end model measurements. Collect profiler traces separately and use
[the performance guide](performance.md) to identify the limiting operation.

## Reporting and artifact retention

Record model/engine revisions, artifact hashes, hardware/software fingerprint,
power profile and CPU/GPU temperatures, input identity, context, output count,
sampling, concurrency, cache state, oracle identity, and the exact timed scope.
A numerical mismatch or device failure is not a passing result. Add repetitions
when timing noise or a suspected regression requires them.

Checked-in JSON retains fixtures, model provenance, controller calibration,
bounded result summaries and each model's `benchmarks.json`. Serving summaries preserve aggregate metrics,
per-case completion hashes, and the original report digest. Raw samples,
profiler traces, generated tuning databases, and full-logit captures stay in
ignored `artifacts/`, except for independent reference data needed by a
maintained correctness test.

Serving reports exclude endpoint hosts, prompts, generated text, model paths,
raw token IDs, and timestamps. The canonical machine fingerprint excludes
hostnames, usernames, secrets, timestamps, and private paths.
`gufo diagnose --validate-artifact` validates its supported diagnostic schema;
each model/tool owns the validation of its own result schema.

Downloaded tokenizer files and `.direnv` shell state are local artifacts.
Count tracked source, including HIP translation units, with:

```sh
nix run nixpkgs#cloc -- --vcs=git --force-lang=C++,hip
```

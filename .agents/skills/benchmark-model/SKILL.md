---
name: benchmark-model
description: Measure every retained number in a Gufo model's BENCHMARKS.md on RDNA 3.5 hardware (gfx1151 Strix Halo, gfx1150 Strix Point) over HTTP, run the same workload against the reference project's OpenAI-compatible server (llama.cpp, audio.cpp, ...), record every result in the model's benchmarks.json for any model category (LLM, embedding, reranker, decision, ASR, TTS, music, image, video, 3D), and report the gain per cell.
metadata:
  origin: gufo
---

# Benchmark a model

Fill or refresh `docs/internal/models/<model>/BENCHMARKS.md` and its
`benchmarks.json` for one model. Which suites are required, how they are
measured and which external project is the comparison baseline depend on the
model category (`model.category`, a profile of
`schemas/benchmark-metrics.json`): LLM, ASR, TTS, image, embedding,
reranker and decision models with an `artifacts/bench.json` run through the model-bench
driver below; video, music and 3D use their own tools and `model-bench record`. Read the model's `README.md`, `BENCHMARKS.md` and
`QUALITY.md` first, then [docs/internal/benchmarks.md](../../../docs/internal/benchmarks.md)
for methodology. Follow the user's machine, time and Git instructions.

## Start

Establish the model, file paths, requested tables/rows and time budget from the
conversation before asking for missing information. Existing authorization and
paths remain valid. Prefer one warmed sample per point, run only the requested
sweeps, and repeat only to investigate a concrete discrepancy. Prefix setup at
64K/128K dominates runtime; avoid rebuilding it for unrelated checks.

**Never push evidence files.** Raw evidence (per-sample counts, completion
hashes, cohort reports, transcript digests) stays local, next to the run logs
under model-bench's `--log-dir` (`evidence/<model>/<run-id>.json`), and is
never committed, pushed or attached to a pull request. A pull request carries
only `benchmarks.json` and the rendered Markdown; the check rejects inline
`evidence` and any `artifacts/evidence/` directory. This holds for extensions
too: when model-bench writes an extension's `benchmarks.json`, it moves inline
`evidence` to the same local directory.

Record the power profile and starting CPU/GPU temperatures. Paired runs need
the same profile and comparable thermal/warmup conditions. On this host,
check `/sys/firmware/acpi/platform_profile`: Balanced and Performance can
differ materially with identical binaries. Monitor the profile throughout
long sweeps and retain their warmup/cache history.

Prepare each measuring host the same way, and record what you did in the run
notes:

- **Nothing else resident.** If the host runs resident model services (a
  llama-swap proxy, other servers), unload them; never measure beside a
  loaded model. Unload rather than stop a service you do not own: llama-swap
  answers `GET http://<host>:<port>/unload` (POST is 405) and lists loaded
  models at `GET /running`. Check that `/running` is empty and no other
  `gufo` or `llama-server` process holds the GPU before and after every table;
  if something loaded meanwhile, unload it and re-measure that table.
- **One model process per host.** Gufo or the reference, never both. Before
  each launch check for running model servers and free memory; stop a process
  by its PID, never by a name pattern.
- **Contained.** Run the driver, and any other launch, inside
  `systemd-run --user --scope -p MemoryMax=<what the model needs> -p
  TasksMax=4096 -- ...`, so an overrun fails that scope instead of the host.
  A model needing most of the host's memory runs alone.
- **Thermal idle, not fixed sleeps.** Measure the idle GPU edge temperature
  (amdgpu hwmon `edge`) once per host after unloading. Before each table, and
  between the Gufo and reference legs, poll until it is back near that
  baseline (within about 5 °C). Record the platform profile and CPU/GPU
  temperatures at the start and end of every table.
- **No other heavy work.** Build Gufo and the reference before measuring; no
  builds, development shells or large copies on the host while a table runs.
- **Hosts by platform.** Compare only within one platform, and run a Gufo
  table and its reference on the same host. Strix Halo is the default
  published platform; Gorgon Halo and Strix Point results are separate
  platforms in their own `@<platform-slug>` tables. Hosts of one platform use
  the same power profile; if one differs, stop and report it.

Start long runs in the background with output redirected to a log. Inspect
progress and process status at short intervals while continuing independent
work; do not leave a run unreviewed. Before starting, establish
how loading will get cold model files. Use a privileged page-cache drop, or
`POSIX_FADV_DONTNEED` on every target/sidecar file and verify zero resident
pages with `mincore`. Record the method; cold model files do not imply cold
runtime libraries. Skip loading if neither method is available.

## Measurement model

Use **HTTP on both sides** by default so the prompt, timed scope
and transport are identical: Gufo through `gufo serve`, the reference through
its own OpenAI-compatible server. `gufo bench` and the standalone CLIs are
kernel-iteration tools unless the user authorizes a native reference benchmark.
For an authorized native comparison, match prompt tokens, prefill interval,
decode accounting and cache frontier first; label the native timing scope.
Never silently compare it with whole-request HTTP wall time.

The driver is `tools/bench/model-bench.py`. `docs/internal/models/<model>/artifacts/bench.json`
declares the category, variant ids, sweep grid, workloads and reference server
flags; model file paths are passed on the command line. The driver launches
the right server itself on a private port, runs one target at a time, records
every measured row as a result of the model's single results file,
`docs/internal/models/<model>/benchmarks.json` (schema `gufo-benchmarks/2`,
see [docs/internal/benchmarks.md](../../../docs/internal/benchmarks.md#results-file)),
and renders the Markdown tables between `<!-- bench:<table> -->` markers in
`BENCHMARKS.md` from it:

```sh
nix build   # production Gufo binary at result/bin/gufo
FILES="--gguf q4=/path/to/target-q4.gguf --draft q4=/path/to/draft-q4.gguf"
nix develop -c python3 tools/bench/model-bench.py --model <model> tables            # ids and stored results
nix develop -c python3 tools/bench/model-bench.py --model <model> $FILES run --target gufo --table single-ar-q4,single-drafter-q4
nix develop -c nix shell .#llama-cpp-reference -c python3 tools/bench/model-bench.py --model <model> $FILES run --target reference --table single-ar-q4,single-drafter-q4
nix develop -c python3 tools/bench/model-bench.py --model <model> render           # or render --check
python3 tools/ci/check-benchmarks.py --model <model>                                 # the hosted check
```

To measure every Gufo table of a model on one host in one command, use
`tools/bench/bench-model.py <model>`. It builds Gufo, finds the weights under
`GUFO_MODELS_DIR`, and applies the rules above to each table: it unloads and
watches a proxy (`--llama-swap URL`), waits for the GPU to cool, runs each
table in a systemd scope with a deadline, retries a table the proxy
interrupted, and records GPU power, temperature and clock. Single-user depths
start at 4096, because depth 0 is not reliable. Results go to
`artifacts/bench-model/<model>/<run>/bench/benchmarks.json`, and the run's
`SUMMARY.md` lists every table's outcome. Copy the results into the model
directory, then render and check them as above. An extension model runs the
same way with `--model-dir <extension>/docs` and `--extension
NAME=VERSION@REVISION`, after installing that revision with `gufo extension
install` into `GUFO_EXTENSIONS_DIR`. `--weights SET` picks another weight set
of the model (`deepseek-v4.1-flash --weights q2-k-xl`, the TP=2 pair's
model); extra `model-bench run` options such as `--tp-peer-host` or
`--artifact-target gufo-onehost` go after `--`.

Each `run` adds a run (engine build, date, host fingerprint, server command,
notes and, for Gufo, the `patch_id` of the measured code against
`origin/main`) and replaces only the results it measured; raw per-sample data
(counts, completion hashes, cohort reports) goes into the run's local evidence
file, `<--log-dir>/evidence/<model>/<run-id>.json` (default `--log-dir`
`artifacts/model-bench`, ignored by Git), never into `benchmarks.json`.
model-bench reads it back, so speculative serving runs find the AR C1
completion hashes measured on the same machine; on a fresh checkout, measure
C1 AR first. Commit only `benchmarks.json` and the rendered `BENCHMARKS.md`,
together: a `perf` pull request, or a `feat` one touching kernels, must add a
fresh Gufo run for every model whose `model.sources` it changes, with results
at every measured point of its highlights at depths up to 131,072, which
derive from the category profile (without any, in one of the profile's
required suites). Deeper canonical depths, up to `model.max_context`, are
measured in campaigns and releases, not per pull request. Speculative tables
are `single-drafter`/`multi-drafter` whatever the drafter; the drafter is
`fixed.drafter`, and it is always the one the model serves by default
(`model.drafter`). Another drafter the model supports goes in
`single-drafter-<drafter>`/`multi-drafter-<drafter>` tables and suites
(`single-drafter-mtp`), published but outside the comparison and the
highlights. Single-user tables list every canonical depth up to
`model.max_context` (see
[Comparable categories](../../../docs/internal/benchmarks.md#comparable-categories));
missing canonical cells are notices.

`run` flags: `--table <id>[,<id>]` selects tables (without it every table
runs in `bench.json` order; loading and image-encoder are skipped with a
message when they cannot run); `--todo` measures only rows that have a
`TODO` in a cell owned by the target (row-granular: a missing tg cell
re-measures that workload's pp and tg too); `--fresh` discards the table's stored
results for that target instead of merging into them — use it for a full
refresh so an interrupted run cannot leave mixed-date rows; `--repetitions N`
overrides every table's repetition count (mean ± sd above 1);
`--warmup N` overrides the discarded warm-up requests per depth and rounds
per concurrency level (default the table's `warmup`, else 1);
When a reference server is killed mid-table (SIGKILL is the kernel OOM
killer on this host), the driver marks that row and every deeper depth or
larger concurrency `unsupported` with the reason and `render` shows `N/A`
for them, since they are a host limit rather than missing work.
`--depths 0,4096` restricts single-user tables to those depths and
`--mode ar` / `--mode <spec>` restricts to one mode (use it to skip a
reference speculative mode the reference cannot load);
`--drop-caches "<command>"` supplies a checked cache-reset command before
each loading launch; `--config` points at an alternative `bench.json` and
`--artifacts-dir` at a directory whose `benchmarks.json` is read and written
instead of the model's, for experiments (copy the model's file there first to
start from its results). An experiment's evidence goes to its own
`<--log-dir>/evidence/<model>/artifacts-dir/<key>/`, keyed by the experiment
directory, never into the model's evidence; measure C1 AR there before a
speculative run. A depth that
fails is reported, left as it was, and listed in the run notes; the
other depths are still stored. A partial
re-run under changed flags updates only the rows it measured; every row
records the exact server command it ran under. Server logs go to the
ignored `artifacts/model-bench/`. `render` keeps hand-entered Gufo cells that
no stored result covers and prints which rows those are; when a table was skipped
in a refresh, blank those cells to `TODO` by hand rather than leave an old
number next to a fresh reference. Reference cells always come from
`benchmarks.json`. It draws one SVG chart per
table with data into
`docs/internal/models/<model>/artifacts/charts/` (matplotlib, deterministic output),
placed as an image line right after the table. Tables stay the source of
truth for agents; charts are an addition for readers. `--no-charts` skips them.

Starting a new model: copy `assets/llm-bench-template.json` to
`docs/internal/models/<model>/artifacts/bench.json` and
`assets/llm-benchmarks-template.md` to the card, replace the placeholders,
delete the tables the model does not have (and the `speculative` block for a
model without a speculative mode; its loading table then loads AR), and render.
The first `run` creates `benchmarks.json`; fill in its `model.name`,
`summary`, `format`, `sources` (the `src/models/<dir>/**` and
`src/families/<family>/<component>/**` globs the model runs on),
`max_context` and, when it serves one by default, `drafter` by hand.
Highlights derive from the category profile.

Starting a non-LLM model: write its `artifacts/bench.json` from a sibling of
its category when the runner covers it, or copy `assets/record-template.json`,
fill in `model`, the suites and the first results, and `record` it (see
[companion and studio models](#companion-and-studio-models-run-or-measure-then-record)); then put
`<!-- bench:<suite-id> -->` / `<!-- /bench -->` marker pairs in
`BENCHMARKS.md` and `render`.

Extension models use the same driver from the extension's repository:
`--bench-dir <dir>` names the directory holding `BENCHMARKS.md`, `bench.json`
(directly or under `artifacts/`) and `benchmarks.json`, and
`--extension NAME=VERSION@REVISION` records the release on every Gufo run and
drops `model.sources`, for LLM and companion models alike. A file describes
one model in one category, so an extension that serves several (LFM3 text,
LFM3-Audio recognition and synthesis) keeps one `--bench-dir` per model and
category and lists every file in its registry release. A new file starts with
`model` and every suite its category requires, as `todo` results; each table
run then replaces its rows. A recognition model captions its own sample;
other models need `--asr` for Qwen3-ASR.
The template mirrors
the Qwen3.8-Flash-Next card, including which prose belongs next to each
table.

Measure on a Strix Halo host for the published tables (the default
platform), and run the reference on the same platform as the Gufo build it is
compared with: hosts on other platforms (Gorgon Halo, Strix Point) record
their own results, which render only in `<!-- bench:<suite>@<platform-slug> -->`
tables and never share a cell or gain with Strix Halo numbers. `run` and
`record` take the platform from the host fingerprint and stop on hardware
`PLATFORM_RULES` does not name (see
[platforms](../../../docs/internal/benchmarks.md#platforms)).

`bench.json` (`schema: gufo-model-bench/1`) holds: `category`; `model.id`;
`files` (the file roles the CLI must supply, with a description each);
`variants` (id, label, required roles; single-variant models use `default`
and unsuffixed table ids); `sampling`; `speculative` (the served drafter: mode, label, Gufo
arguments with `{role}` placeholders, and which reference mode it is compared
against); `drafters` (other drafters the model supports, same fields; a
table with `"drafter": "mtp"`, named `<kind>-drafter-mtp`, runs
`drafters.mtp`) and `tp2_drafter` (the drafter a TP=2 pair's tables run); `tables` keyed by table id with that table's workload (and
`"layout": "generic"` to keep a published generic table instead of the
model-bench layout), and
`gufo.serve` / `reference.server` + `args` for the two servers. Readiness is
`GET /ready` on Gufo and `GET /health` on llama-server.

Select reference runtimes explicitly: `nix shell .#llama-cpp-reference` for
Qwen AR/DFlash2, or `.#llama-cpp-mtp-reference` for Flash-Next MTP. Combine
the two packages when refreshing both modes. Neither is part of Gufo, the
default dev shell or hosted checks. Preserve the pinned recipes under
`.devops/nix`; do not use ad-hoc builds. A reference whose HTTP payload lacks
stage timings sets `stage_timings: false` and fails before loading; do not
substitute client wall time. Qualify prepared-prefix reuse before publishing C>1.

Request-level timing comes from the response, not the client clock, whenever
the server provides it: Gufo and llama-server both return llama.cpp-compatible
`timings` (`prompt_n` = newly processed tokens, `cache_n` = reused tokens,
`prompt_ms`, `predicted_n`, `predicted_ms`); Gufo adds `usage.gufo` stage
metrics. Servers without timings get client-measured whole-request wall time,
and the table says so.

## Rules for every category

1. Production binary: `nix build`, `./result/bin/gufo`. The driver records
   the Git revision, machine fingerprint, reference tool version, measurement
   date and every server command line (file paths reduced to basenames) in
   each run of `benchmarks.json`. You record by hand, in `artifacts/model-identities.json`
   or the card's prose: the Gufo binary SHA-256 prefix, the model files'
   repository/revision/quantization/hashes, and the reference backend
   (ROCm/Vulkan). Hosts, prompts, generated text and private paths never
   enter Git.
2. Same input, same artifact, same timed scope on both sides: same GGUF or
   safetensors, same prompt or audio file, same output length, same
   seed/temperature, same context depth and same concurrency. Start a fresh
   server per depth sweep or concurrency point; allow only the prefix reuse
   declared by the workload. If a missing reference feature prevents a close
   match, mark those reference cells `N/A` and explain why.
3. Warm up every point, then time. The driver sends one discarded request
   at each single-user depth before its timed repetitions (same prefix, a
   pp2048 turn of its own text), and runs the table's `warmup` rounds
   (default 1) of each concurrency level's cohort on that level's own server,
   prepared cohorts included: preparation, then a 16-token decode. Prepared
   decode cohorts use one output token to finish all prompts before timing
   tg128. `--warmup N` overrides both counts (0 only for cold-start
   experiments); the run notes record it. Single-user
   runs share tokenizer calibration across modes of the same target variant.
   One warmed sample per point is acceptable for a
   sweep; add repetitions when two runs differ by more than about 2% or a
   regression is suspected, and report mean ± sd (the warm-up keeps cold
   first requests out of the mean, so no median is needed). A sample whose generated
   token count is below the requested output length (context overflow, early
   stop) is not a result; the driver rejects it and names the table's
   `context` to raise. Run model jobs sequentially; nothing else on the GPU.
4. Before publishing a speed refresh of unchanged code, run the model's fast
   correctness suite when it has one (Qwen3.8 27B: `nix develop -c python3
   tools/qwen27b/check.py fast`; Flash-Next has no dedicated fast model suite). Contract tests and concurrency
   hashes do not replace independent model qualification; the full
   `QUALITY.md` suites are for changed kernels or models. Greedy speculative output must match AR token
   IDs in the model checks. HTTP runs retain completion hashes: concurrency
   compares them against the Gufo AR C1 reference, while matching single-user
   AR/speculative depth rows allow the same text-consistency check. These hashes
   do not prove original-model accuracy. A mismatch or device fault is not a result.
   Qualify the reference's speculative path against its own AR on the matched
   pp2048 control before a full sweep, including prepared C1 reuse. If that
   equivalence fails, retain compact evidence and mark the comparison `N/A`.
5. A supported cell without a current qualified measurement is `TODO`, never a
   stale number; an unsupported comparison is `N/A`. Keep measurement dates;
   do not sum stage medians into a headline.
6. Results go to `docs/internal/models/<model>/benchmarks.json`. Raw evidence
   stays local beside the run logs and is never committed; traces, audio,
   images and videos stay in the ignored top-level `artifacts/`.

## Results-card format

LLM cards use six sections in this order: single-user AR, single-user
speculative, multiple-user AR, multiple-user speculative, loading time, memory
occupation. Other categories follow their profile's required suites, then
their extra suites, with loading immediately before memory.
Keep only interpretation-critical notes beside the numbers. Exclude thinking
sweeps and image-plus-text prefill from the default text-model card. Keep
`QUALITY.md` concise: key quality metrics/limits, essential reproduction
commands and measurement provenance; link the results in `benchmarks.json`.
Identify the actual implementation and precision behind each quality comparison.
State measured scope beside each guarantee: greedy speculative versus AR,
seeded replay within a fixed configuration, and independent upstream agreement
are different checks. Use model-appropriate metrics (KL/total variation for
distributions, WER for speech recognition, relative L2/cosine/PSNR for tensors
or images), with sample counts and failed gates visible. Reuse retained evidence;
run only missing focused comparisons, and store summaries rather than logits.

Keep the results card numerical and concise. Put model, quantization and mode
in the first column header as well as the row dimension (depth/users/workload).
Throughput headers must say `tok/s`; loading and memory retain seconds and GiB.
Add `---` between each Q4 table/figure and its Q8 counterpart.
Keep acceptance statistics in result evidence, not Markdown columns or charts. Group
mixed/repetitive speculative results into one table and figure per quantization
for single-user depth sweeps and for concurrency. Single-user tables share pp
columns and show separate tg/gain columns per text type; choose the highest
measured pp per engine/depth across the workloads and state this beside the table.
Retain independent workload results and TODO cells. Place **Loading time**
immediately before **Memory occupation**. Put commands and detailed methodology in
`QUALITY.md`; keep only interpretation-critical notes beside the tables.

## Comparison columns

Every headline table carries the reference project next to Gufo:

```
| ... | Gufo <metric> | <ref> <metric> | Gain | ... |
```

- `Gain` is a percentage, positive when Gufo is better:
  - throughput (tok/s, audio s per wall s): `(Gufo / ref − 1) × 100`
  - latency, RTF, wall time, memory: `(ref / Gufo − 1) × 100`
- No difference column: both raw values are visible, and the extra column
  makes wide tables unreadable. When a cell is `mean ± sd`, Gain uses means.
- Name the reference in the header (`llama.cpp pp`, `audio.cpp RTF`).
- `TODO` on either side leaves `Gain` as `TODO`.
- A reference cell the host cannot produce for hardware reasons — the
  reference is OOM-killed at the required context, the model does not fit —
  is `N/A`. Missing reference features that prevent a close comparison are also
  `N/A`, with a concise reason. `TODO` means a supported measurement is pending. Declare `N/A` cells with
  `model-bench.py --model <model> declare --table <table or workload id> [--row <label>]... --reason "<why>"`,
  which stores `unsupported` reference results (every row without `--row`;
  declaring again replaces earlier declarations, never a measured result),
  and state the reason under the table. `render` prints `N/A` there and in
  the matching Gain cell.
- Keep AR comparisons in the dedicated AR table. If the reference lacks a
  speculative mode, mark that mode's cells N/A; do not launch another AR
  sweep for each speculative workload. Existing combined-mode cards label
  their fallback explicitly as `Gain vs <ref> AR`.
- One table per quantization and per mode; never pack `pp / tg` pairs or two
  quantizations into one cell.

The driver package is `tools/gufo/model_bench/` (`cli.py`, `llm.py`,
`store.py`, `render.py`, `charts.py`); `tools/bench/model-bench.py` is a shim.
`store.py` maps each table, target and mode to its suite in `benchmarks.json`;
the generic schema, validator and renderer are in `tools/gufo/benchmarks/`.

Rendered tables sit between `<!-- bench:<table-id> -->` and
`<!-- /bench -->` markers so `render` can replace them in place; the prose
around them (dates, acceptance notes, caveats) is hand-maintained.

## LLM (GGUF text and vision models)

Models: `deepseek-v4.1-flash`, `inkling-2-mini`, `qwen3.8-27b`, `qwen3.8-flash-next`.
Inkling reference: llama.cpp `4c92c5bfb` (the pinned b11069 predates the
model), passed with `--reference-binary`; it cannot load the DFlash2 drafter,
so its DFlash2 and loading cells are N/A. Inkling thinks even with thinking off;
completion hashes include the streamed reasoning.
Qwen reference: **llama.cpp** `llama-server`, same GGUF, ROCm build,
`-ngl 999 -fa on --cache-reuse 0 --cache-ram 0 --jinja --reasoning off`,
`-np C` and total `-c` covering every session's context. `--cache-ram 0`
disables llama-server's separate host snapshot cache; live slot prefix reuse
remains available. On a unified-memory host, avoiding that extra allocation
can decide whether a deep sweep fits. When a reference row
still dies, check `free` and the kernel log before recording `N/A` — a run
that finishes only by evicting and re-reading its mapped weights is not a
speed measurement either.
Gufo: `gufo serve llm --think off --max-pending-per-client 8`, greedy, seed
1; the driver sets `--sessions 1` for single-user tables and `--sessions C`
(llama.cpp `-np C -c 4096·C`) for concurrency tables, and attaches `--mmproj`
for the image-encoder table, or for every table of a variant whose `requires`
lists `mmproj` (LFM3-VL serves only with its projector). The sweep parameters are identical across
the three models so the documents stay comparable.

Tables (append `-<quant>` for several quantizations, e.g. `single-ar-q4`);
place loading immediately before memory in the rendered card:

1. **Single user, autoregressive** (`single-ar`). pp2048 / tg128, C1, the
   canonical depth grid of table 2 (and the extra 12,288), `long_context`
   serving the depths beyond `context`. Depth `d` is a cached conversation prefix: the driver sends
   a user turn of about `d` tokens answered with an 8-token generated reply,
   then the measured request continues that conversation with a new user
   turn of about 2048 tokens that ends with a request for a long continuation
   (so greedy decoding does not stop at EOS before 128 output tokens) and 128
   output tokens; Gufo reuses its prompt snapshot and llama-server its prompt
   cache (`cache_prompt=true`). Neither server
   exposes a tokenizer endpoint, so the driver calibrates the synthetic text
   (`prefix.generator`, seeded) against each server's reported
   `prompt_n`/`cache_n` and accepts a point only when `cache_n` is within
   `depth_tolerance` (at least 32 tokens) of `d` and `prompt_n` within it of
   2048; the actual counts are stored per sample. The table's `context` must
   be the deepest depth + 2048 + 128 plus a calibration margin (512 in the
   shipped configurations). d0 starts fresh; deeper points reuse a prefix.
   Check actual cache/prefill counts before accepting a measurement.
   `Depth | Gufo pp | llama.cpp pp | Gain | Gufo tg | llama.cpp tg | Gain`.
2. **Single user, speculative** (`single-drafter`, whichever drafter the
   published serving command runs: DFlash2 / DSpark / MTP; the suite keeps it
   in `fixed.drafter`). Same depth grid: every canonical depth (0, 4,096 ...
   1,000,000) whose turn fits `model.max_context` with its depth tolerance
   free, plus the deepest 4,096-aligned depth that fits, up to the grid's
   1,000,000 (258,048 for 262,144; 1,000,000 for 1,048,576); `long_context` in `bench.json` starts a second
   server for the depths beyond `context`. `--context` caps every server and
   rejects depths it cannot hold. Retain accepted draft tokens per step in the
   result evidence, without displaying them in the results card. Two workloads, because speculative decoding depends on the
   output: the mixed workload asks for a detailed summary
   and a story (generic prose, `workload: prose`); the repetitive workload
   asks the model to copy the passage word for word (`workload: repetition`).
   Chat models may reason before copying (Inkling 2 Mini spends 256 tokens
   on it even with thinking off); `workload: raw-copy` sends the prefix and
   passage as one text completion (`/v1/completions`) ending in a copy cue,
   so the copy starts at the first generated token. Gufo's text completions
   carry no `gufo` usage block; their prefill follows from the token counts.
   The AR depth table uses the prose task; keep one AR workload for each
   fixed depth and batch configuration instead of repeating it by text category.
   The table's `workloads` map names the `single-drafter` and
   `single-drafter-repetition` workloads, stored as the suite's `workload` axis
   values `mixed` and `repetitive`. The runner measures each
   workload separately; `--todo` selects its missing tg cells or missing shared
   pp. The renderer selects the highest pp per engine/depth, preserving that
   measurement's standard deviation, and recalculates pp gain from the maxima.
   llama.cpp runs the same draft file through `--spec-type draft-dflash`,
   `draft-mtp` (`speculative.reference.args` in
   `bench.json`, otherwise llama.cpp's defaults; tune them only when the
   reference project documents better values, and record the change). When
   the pinned llama.cpp cannot load the sidecar (Qwen3.8-Flash-Next MTP with
   b11069: `check_tensor_dims: tensor 'token_embd.weight' not found`),
   `speculative.reference.server` in `bench.json` can name a parallel build
   for the speculative cells only — `flake.nix` exposes `llama-server-mtp`
   from the pinned ggml-org/llama.cpp#28243 branch — and the card must say the
   speculative reference comes from that branch. Without such a build,
   record the error once and mark its speculative cells `N/A`.
   `Model / depth | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive`.
   Retain proposed/accepted draft counts in result evidence, never in card columns
   or figures. Do not replace a missing speculative reference with another AR
   sweep; mark its cells `N/A` and explain the missing support.
3. **Multiple users, autoregressive**, followed by **4. Multiple users,
   speculative**. Use the **same pp2048 prompts as single-user d0**,
   tg128 and `C = 1,2,4,6,8`; context capacity 4096 per user is sufficient.
   `multi-ar` uses `prompt_tokens: 2048`, `workload: prose`, `modes: ["ar"]`.
   `multi-drafter` inherits `prompt_tokens: 2048` and speculative-only `modes`;
   its mixed/repetitive workloads use `workload: prose` / `repetition` and
   `corpus_layout: homogeneous`. Every user receives the matching d0 prompt.
   The driver shares `turn_prompt` with the depth sweep, records its hash and
   calibration, and rejects wrong prompt counts or short output.

   C1 is a direct check against the single-user d0 row. Compare token counts,
   completion hashes, draft counts and server flags before interpreting timing
   differences. **Do not compare a short repeated-word corpus with a pp2048
   passage-copying task under the same labels.** Legacy short-prompt tables
   require a complete workload refresh, not relabeling old measurements.

   Gufo AR levels share one server with a session per user of the largest
   level (measured identical to a fresh server per level); speculative levels
   and the reference get a fresh server per concurrency. Set `prefill_first: true` and
   `cache_prompt: true`: prepare **every session** with the exact prompt and
   one output token, wait for all preparations, then release the identical
   prompts together for one measured tg128 cohort. Pin llama.cpp requests to
   distinct `id_slot` values in both phases. Validate that each measured
   request reuses the entire prompt (at most four final tokens may be reevaluated)
   and generates all 128 tokens. Retain preparation evidence separately.
   llama.cpp's recurrent checkpoint is four tokens before the prompt frontier;
   other models may only need the final token for logits. This avoids mixing
   Gufo's active decode clock with llama.cpp's elapsed
   generation clock while peers perform long prefills. Do not silently reuse
   old cold-cohort results under this method. Check prepared C1 output/drafts
   against fresh single-user d0 and verify decode overlap in server timings.
   Report the sum of individual request decode rates, averaged across cohorts.
   Group the two
   speculative workloads into one table and figure per quantization; no extra
   AR performance columns or sweeps. Keep useful controller statistics in JSON.

   Save Gufo C1 AR completion hashes once per workload: they are the
   `mode: ar` C1 results of the speculative concurrency suite. The mixed reference can come from the dedicated AR
   C1 measurement; repetitive needs only one AR quality request. Refresh these
   references when prompts, arithmetic, weights, tokenizer or settings change.
   To generate a missing reference, use a temporary `--config` containing that
   workload's `multi-*` table with `modes: ["ar"]`, `concurrency: [1]`,
   `prefill_first: false` and `cache_prompt: false`; keep its prompt recipe.
   Run that table on Gufo and retain only its C1 completion hashes and provenance.
   `--mode ar` alone filters configured modes; it does not add an AR run to a
   speculative-only table.
   Keep a fresh AR hash control independent of the prepared cache path.
   Gufo speculative output must match its AR reference before publishing.
   Cross-engine agreement belongs in `QUALITY.md`, not as an accuracy score.
5. **Loading time** (`loading`). Cold model files to HTTP readiness (`/ready`
   on Gufo, `/health` on llama-server), at the same C1 context capacity and
   speculative mode. `Model / target | Gufo ready (s) | llama.cpp ready (s) | Gain`.
6. **Memory** (`memory`). Peak device-global HIP memory in use
   (`hipMemGetInfo` total − free, the counter Gufo's loader logs as
   `gpu_device_used_mib`, sampled every 250 ms by the driver through the
   `libamdhip64` the Gufo binary links) while pp2048+tg128 and a 16K-prefix
   pp4096+tg128 run, both servers autoregressive at the same context
   capacity, no projector loaded. The idle value before the server starts is
   stored per row. llama-server preallocates its KV cache, so its footprint
   does not grow with the prefix; say so under the table.
   `Workload | Gufo GiB | llama.cpp GiB | Gain`.
Concurrency results keep each level's `gufo-serving-bench` cohort report as
evidence, with the summed decode rate as the metric; speculative suites carry
a `mode` axis, so their Gufo `mode: ar` C1 results are the quality reference.
Single-user, loading and memory results keep each row's actual
`cache_n`/`prompt_n` counts, completion hashes and server command as evidence.
TP=2 pair runs land in the `<table>-tp2` suites with a `tp_ranks` axis.

## Companion and studio models: `run`, or measure then `record`

ASR, TTS, image, embedding and reranking models with an `artifacts/bench.json`
run through the same wrapper as the LLMs, Gufo only. Run it in the dev shell,
whose ffmpeg encodes the samples:

```sh
nix develop -c tools/bench/bench-model.py qwen3-asr --llama-swap http://127.0.0.1:11435
nix develop -c tools/bench/bench-model.py qwen-image-2.1 --tables single-request-turbo,loading
```

The wrapper finds the weights under the models directory by the names in its
`WEIGHTS` table and skips a variant whose directory is missing; a new model
needs an entry there and a `bench.json` copied from a sibling of its category
(`tools/gufo/model_bench/companion.py` dispatches by `model.category`). Each
table starts a fresh server, times its suite and files the results as
`record` would: a suite whose fixed settings, axes or metrics changed is
replaced, and `todo` placeholders give way to the measurement. The wrapper
writes into a copy of the model directory under `--out`; copy
`benchmarks.json` and `samples/` back, `render`, and run
`check-benchmarks.py`.

**Samples.** The same run writes the website's samples to `samples/`
(`samples.json`, `gufo-benchmark-samples/1`): Opus audio and WebP images,
4 MiB per model at most, file names the manifest does not list are deleted.
ASR transcribes a published recording and TTS speaks the table's text; their
captions are the deltas of a real-time `/v1/realtime` transcription, streamed
at the audio's own pace, so each word carries the time a live reader saw it
(Qwen3-ASR returns no word timestamps). TTS captions therefore need Qwen3-ASR
(`--asr`, set by the wrapper). Image samples are the timed table's images.
Only use inputs the repository may publish (the functional-test fixtures with
a stated license); `--no-samples` after `--` skips them. See
[samples](../../../docs/internal/benchmarks.md#samples).

Video, music and 3D models, and any table the runner lacks, measure with the
model's own tools over HTTP on the release binary (Gufo-only stage times from
`usage.gufo`), then record the numbers and render them:

```sh
nix develop -c python3 tools/bench/model-bench.py --model <model> record --input results.json   # --dry-run checks only
nix develop -c python3 tools/bench/model-bench.py --model <model> render                        # generic tables
python3 tools/ci/check-benchmarks.py --model <model>
```

The input (`gufo-benchmark-record/1`; copy `assets/record-template.json`)
names one engine, the run's date, command and notes, any suites the file
lacks, and the results. A Gufo run takes its commit, `dirty` and code
`patch_id` (against `--base`, default `origin/main`) from the checkout and its
host from `gufo diagnose --fingerprint --json`, run through `--gufo` or read
from `--fingerprint FILE`. Record a reference run as a separate input with
`"engine": "<reference>"` and its `run.version`. A result replaces the stored
one with the same engine and params; nothing is written unless the whole file
validates. `model` and `engines` are needed only for a new file. Put raw
samples, hashes and transcript digests in each result's `evidence`: `record`
keeps it locally under `--log-dir`, never in the repository.

Shape each required suite from `profiles.<category>.suites` in
`schemas/benchmark-metrics.json`, and add suites for the model's other
current-state tables (streaming, transports, image inputs, NPU) with registry
ids; add a metric or parameter to the registry only when none fits, named
generically. `display` changes only the Markdown: `columns` turns an axis into
column groups (GPU/NPU side by side, one group per variant), `ratio` adds a
speed ratio between two of its values (`percent` or `times`), `labels`
renames an axis header (`Package` for Loom), `units` shows a metric in
another unit than its `display_unit` (ms, ktok/s). Give a value `digits` when it was
measured with other than two decimals. Tables that compare Gufo builds (main
against a PR, before/after per change, paired adapter costs), profiles, kernel
microbenchmarks, component inventories and quality results stay hand-written
Markdown outside the markers. A required suite never measured holds `todo`
results with a `reason`; never a guessed number.

| Category | Models | Required suites | Reference |
| --- | --- | --- | --- |
| `embedding` | `embeddinggemma-2` | `requests`, `loading`, `memory` | llama.cpp (TODO) |
| `reranker` | `qwen3-reranker-0.6b` | `requests`, `loading`, `memory` | llama.cpp `--reranking` |
| `decision` | none in-tree (extensions: d1-Omni-2B, Clef) | `requests`, `loading`, `memory` | none yet |
| `asr` | `qwen3-asr` | `single-request`, `multi-request`, `loading`, `memory` | audio.cpp |
| `tts` | `qwen3-tts` | `single-request`, `multi-request`, `loading`, `memory` | audio.cpp |
| `music` | `yue2` | `single-request`, `loading`, `memory` | none yet |
| `image` | `qwen-image-2.1` | `single-request`, `loading`, `memory` | stable-diffusion.cpp or Diffusers |
| `video` | `minimax-h3` | `single-request`, `loading`, `memory` | audio.cpp or Diffusers |
| `3d` | none yet | `single-request`, `loading`, `memory` | the upstream pipeline |

`llm` models without a `bench.json` (`loom`, `qwen4-35b-a3b`, measured with
the package bench or `gufo bench`) also use `record`; prefer adding a
`bench.json` and `run` for their next refresh.

For every category, **loading** is cold model files to the first successful
readiness probe (`load_ready_s`, axis `model_variant`; say when it is
metadata-only readiness); **memory** is the peak during the suite's workload,
the metric the profile requires: `peak_device_memory_bytes` for one resident
server process (LLM, embedding, reranker, decision, ASR, TTS), `peak_resident_bytes`
for generators that load components per phase (music, image, video, 3D).
The companion runner records `peak_device_memory_bytes` as the server's own
footprint, the peak device-global use minus the use before the server started
(the run's note gives that idle value); LLM rows are the absolute peak.
Record values in base units (seconds, bytes) with the decimals they were
reported with as `digits`; the registry's `display_unit` (or a suite's
`display.units`) shows them as ms, MiB or GiB. Measure one warmup and three timed requests per point (median)
unless the workload or the `bench.json` table says otherwise
(`repetitions`, `warmup`), with a fresh server per concurrency point.

### Embedding

`requests`: axes `concurrency`, `inputs`, `input_words`, `input_tokens`;
metrics `request_median_s`, `request_p95_s`, `input_tok_s`, on the inputs of
`tools/models/embedding_gemma2/http_bench.py` (distinct `word<N>` words, the
same each request); `input_tokens` is the request's `usage.prompt_tokens`. The
runner times one warm-up and 20 bursts of C requests per row; throughput is C
requests' tokens over the burst's wall time, median over bursts. Image, audio and video inputs are separate
suites (`image-requests`, `audio-requests`) with a `workload` axis. The
reference is a llama.cpp build with the model and the matching GGUF, same
texts, ratio per row.

### Reranker

`requests`: axes `documents`, `concurrency`; metrics `wall_s` (HTTP round
trip of the whole request), `input_tok_s` (shown as ktok/s), optionally
`documents_per_s`. The documented query and the first N 600-word sections of
`docs/*.md` at `194db882` (the table's `query` and `corpus`, read with `git`),
one warm-up, three timed requests per row. Reference: llama.cpp `--reranking` on the same
payload with a ubatch that holds a whole pair; Q8_0 weights are stated in the
prose.

### Decision

`requests`: axes `workload` (`text`, `image`, `audio`), `input_words`,
`questions`, fixed `concurrency` 1; metrics `request_median_s`,
`decisions_per_s` (questions over the median request), `input_tok_s`.
`memory`: one row per `workload`. The runner sends the checked-in requests of
`tools/gufo/model_bench/decision/` to `/v1/systemone`, one warm-up and ten
timed requests per row; start from the `bench.json` there and keep its points,
since they are the canonical cells. Give a point of an input the model does
not take, or a text too long for its context, an `"unsupported"` reason; the
row shows `N/A`. The runner checks that the server refuses it. Never report an
accuracy here. The table then stores the standard examples, and the author's
`examples` from `bench.json`, with the model's real answers in `samples/`;
never edit an answer. The extension command and the example format are in
[decision models](../../../docs/internal/benchmarks.md#decision-models).

Before the run, suggest custom examples to the model's author:

1. Read the model card, the README and the extension's description to find out
   what the model is specialized in. If it is general purpose, say so, and
   suggest custom examples only if they add something to the standard set.
2. Propose two to four concrete examples for that purpose, each with its
   input, its questions, the expected answers and whether it needs a picture or
   a recording of its own. For a sensitive-data detector: a prompt with made-up
   personal data, a harmless prompt that looks similar, and a picture of a
   document. Include at least one case where the right answer is no, so the
   examples do not only show hits. Invent every name, number and secret, also
   in a picture, and use only material that may be published: draw the picture,
   or ask the author for one of their own.
3. Add them to `bench.json`, with their files under `artifacts/examples/`, only
   after the author agrees, and commit them before the run. Never adjust an
   example or its expected answer after seeing the model's output.
4. After the run, show the author the stored answers and ask before you publish
   them. Publish the whole set or none of it: never drop an example because the
   model missed it.

With no author to ask, as in an unattended run, list the suggestions in the
report and run only the standard set.

### ASR (audio to text)

Reference: **audio.cpp** server (`qwen3_asr` model spec, ROCm),
`/v1/audio/transcriptions`, same WAV, greedy; both transcripts are compared
with the official reference transcript in `QUALITY.md`.

1. `single-request`: axis `audio_s` (the 10 s
   `tests/functional/fixtures/audio/clear-english-voice.wav`); metrics
   `request_median_s`, `rtf`, `realtime_speed_x` (JSON request), `first_text_s`
   (separate `stream=true` request to its first `transcript.text.delta`),
   `audio_encode_s` (features plus encoder), `text_generation_s`, both from
   `Server-Timing` (stage times Gufo-only, never summed into a headline).
2. `multi-request`: axis `concurrency` (1, 2, 4, 8), C streamed requests per
   burst on the same clip; metrics `request_median_s`, `first_text_s`,
   `request_realtime_speed_x` (clip over median request), `realtime_speed_x`
   (C clips over the burst), `gtt_peak_extra_bytes`, `gtt_idle_extra_bytes`
   (`mem_info_gtt_used` over the warm server).
3. `npu`: axes `workload`, `device` with `display.columns: device` and a
   `NPU / GPU` ratio; transcripts must match the GPU.
4. Sample: `transcription.opus`, the clip with live captions.
5. Long-form (over ten minutes) wall time and RTF, and the profile from
   `tools/prof/prof.py --stages qwen-asr`, stay prose until they have suites.

### TTS (text and reference audio to speech)

Reference: **audio.cpp** server (`qwen3_tts` model spec, ROCm),
`/v1/audio/speech`, same text, seed, sampling and variant (CustomVoice /
VoiceDesign / Base ICL); variants audio.cpp does not expose are `N/A`.

1. `loading`: per variant, at the serving context.
2. `single-request`: the documented 37-word paragraph, 64 codec frames
   (5.12 s), buffered WAV; axis `model_variant`, metrics `wall_s`, `rtf`.
3. `streaming`: the same request over PCM HTTP; `first_audio_s`, `wall_s`.
   Streamed and buffered PCM must be identical; seeded runs repeat exactly.
4. `transports`: axis `transport` (PCM HTTP, SSE, WebSocket); byte-identical
   PCM across transports.
5. `multi-request`: axes `concurrency`, `model_variant` (`display.columns:
   model_variant`); `wall_s` per request and the group's `realtime_speed_x`; extra
   GTT in `gtt`. Requests batch frame by frame up to eight slots; report
   queueing beyond them honestly.
6. `concurrent-streaming`: the same, streamed over PCM HTTP; `first_audio_s`,
   `wall_s`, `request_realtime_speed_x`, `realtime_speed_x` per variant.
7. `npu`: axes `model_variant`, `device`, metric `rtf`, ratio `NPU speed / GPU`.
8. Sample: `speech-<variant>.opus`, the `streaming` table's `sample` text after
   one warm-up request, captioned by Qwen3-ASR. Base clones the published ASR
   fixture's voice (`--voice`/`--voice-text` in the variant's `args`).

Natural-EOS duration and intelligibility belong to `QUALITY.md`; profiles
(`tools/prof/prof.py --stages qwen-tts`) stay prose.

### Music generation

`single-request`: one fixed song (`examples/song.json` with
`examples/score.abc`, seed 831001), axis `workload`; metrics `plan_s` (when
planning runs), `semantic_s`, `acoustic_s`, `audio_decode_s`, `wall_s`, from
`gufo serve audio-generation` stage timings. Record each stage as the median
of three runs; a before/after change table stays Markdown. The audio bytes of
a seeded song must repeat exactly; say when a kernel change alters sampling.

### Image generation and editing

Reference: **stable-diffusion.cpp** server on ROCm
(`/v1/images/generations`) with the same checkpoint when it supports the
model; otherwise an OpenAI-compatible wrapper around the official Diffusers
pipeline on ROCm, labelled `Diffusers (ROCm)`. Same prompt, seed, size, steps,
scheduler and guidance.

`single-request` (per variant: `single-request-<variant>`): axes `task`,
`width`, `height`, `steps`; metrics `prompt_encode_s`, `denoise_s`, `vae_s`,
`wall_s`; the canonical points are generation at 512×512, 1024×1024,
1344×1344, 1664×928 and 928×1664 plus an edit with one reference at
1024×1024, default steps, seed 42, C1 (requests are queued, not batched).
Gufo accepts sides that are multiples of 32. Stage times come from the
server log's `prompt_ms`/`denoise_ms`/`vae_ms`. `memory-<variant>`: axes
`width`, `height`, `peak_resident_bytes` (anonymous and shared RSS plus device
memory over idle) per size, from the same requests. Samples:
`image-<variant>-WxH.webp`, one per size. A two-step control is a
separate suite for kernel iteration, never the headline. GPU splits come from
a separate request-only profile and stay prose. Image quality is measured in
`QUALITY.md`.

### Video and 3D generation

Reference for video: **audio.cpp** server (`minimax_h3` model spec) if it
executes on ROCm; verify first and fall back to a labelled wrapper around the
official Diffusers pipeline. Full generation requires the user's explicit
approval and `--allow-full-generation`.

`single-request`: axis `preset` (plus `width`, `height`, `frames` when a
preset does not fix them); metrics `wall_s`, and `prompt_encode_s`,
`denoise_s`, `vae_s` from `tools/gufo/h3_profile.py` phase telemetry.
`memory`: `peak_resident_bytes` per preset. Component inventories (tensor
bytes, never summed as resident together) and one-worker queue behaviour stay
prose. 3D uses the same shape with axis `preset`.

## When to re-measure

A `perf` pull request, or a `feat` one whose diff touches kernel paths
(`*.hip`, kernel directories), must update the `benchmarks.json` of every
model whose `model.sources` it changes, with a Gufo run of the pull request's
code: its `patch_id` equals the code patch-id of the branch, or its `version`
is a commit of the branch with no later code change. Its fresh runs must hold
a result at every measured point of its derived highlights at depths up to
131,072; a model with none measured needs one in a required suite of its
profile. Deeper canonical depths, up to `max_context`, are measured in
campaigns and releases. Re-measure
the other suites the change can affect too; the rest keep their runs. Models reached only through includes are listed for
the author, not required. When a change cannot affect any model's
performance, the maintainer adds the `benchmarks-not-affected` label and the
reason goes in the pull request body. The `PR title` workflow enforces this
rule and the label with `tools/ci/check-benchmarks-fresh.py`; its summary lists
the required models and the command to fix each. Re-measure also on a new
reference build and when a stored result is contradicted by a newer
measurement.

## Finish

Render the tables, run `python3 tools/ci/check-benchmarks.py --model <model>` (it reports required suites that are still TODO), check that every Gufo/reference pair used the same
workload identity, and keep only concise interpretation notes beside them. Put dates, method,
server flags, result provenance and reproduction commands in `QUALITY.md`.
Remove statements the new numbers contradict. Explain any remaining `TODO`
measurements and `N/A` comparisons separately. Update `EXPERIMENTS.md` only when a measurement changes a
retained decision. Summarize per table: Gufo, reference, best and worst gain,
and every cell where completion hashes or transcripts did not match.

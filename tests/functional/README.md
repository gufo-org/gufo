# Model API functional tests

The runners start isolated local servers and check real HTTP responses. Manual
suites use production binaries and local weights. Devlab CI downloads only its
selected models from pinned revisions.

## Loom package smoke check

`family_smoke.py loom` serves a Loom package with its GGUF downloaded
separately and checks one greedy answer and one required tool call (host
sampling from the package's logits). Devlab runs it on Linux and Windows for
`loom-qwen3.5-2b` when `src/models/loom` changes; it has no timing arms.

```sh
python3 tests/functional/family_smoke.py loom --binary build/release/gufo   --model <loom-fun/unsloth-Qwen3.5-2B-loom snapshot>   --checkpoint <unsloth/Qwen3.5-2B-GGUF snapshot>
```

## Embedding, ASR, TTS, image and rerank service checks

`model_services.py` starts an isolated loopback production server, checks readiness
and advertised model identity, runs real HTTP inference, and shuts down its owned
process. These suites are explicit and separate from the text runner's `--suite all`.
They do not download weights or voice recordings. Missing inputs fail the run.
`--model` is a snapshot directory or a single model file, such as a GGUF.
Use `nix develop`, or install `tests/functional/requirements.txt` in a virtualenv.
Build the production binary with `cmake --preset release` and
`cmake --build --preset release --parallel 4` inside the pinned development shell.

```sh
nix develop -c python3 tests/functional/model_services.py embedding \
  --binary build/release/gufo --model models/embeddinggemma-2 \
  --output artifacts/model-services/embedding-1

nix develop -c python3 tests/functional/model_services.py asr \
  --binary build/release/gufo --model models/audio/Qwen3-ASR-1.7B \
  --output artifacts/model-services/asr-1

nix develop -c python3 tests/functional/model_services.py tts \
  --binary build/release/gufo --model models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --variant base \
  --asr-binary /path/to/pinned/gufo --asr-model models/audio/Qwen3-ASR-1.7B \
  --output artifacts/model-services/tts-base-1

nix develop -c python3 tests/functional/model_services.py image \
  --binary build/release/gufo --model models/Qwen-Image-2.1 \
  --lora voxel=models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora clay=models/loras/Qwen-Image-2.1-Clay-Sculpture-Style-3000.safetensors \
  --lora-default clay:0.5 --output artifacts/model-services/image-1

nix develop -c python3 tests/functional/model_services.py music \
  --binary build/release/gufo --model models/YuE2-3B \
  --output artifacts/model-services/music-1

nix develop -c python3 tests/functional/model_services.py rerank \
  --binary build/release/gufo --model models/Qwen3-Reranker-0.6B \
  --output artifacts/model-services/rerank-1
```

Music takes an installed `yue2-3b` directory (its decoder is in `vae/`), the
YuE2-3B snapshot with `YuE2-Vae` beside it, or the decoder
snapshot as `--vae-model DIR` (needed for Hugging Face cache snapshots), and
keeps the server's jobs under the evidence directory. Songs ask for at most 8 seconds,
so the suite takes about a minute. Devlab downloads the decoder as the entry's
`vae_asset`, passes it as `--vae-model`, and starts the entry's `serve`
subcommand (`audio-generation`) where it differs from the service name.

Image takes the complete Qwen-Image-2.1 or Turbo snapshot. `--image-suite smoke`
(Devlab's PR tier) stops after discovery, OpenAI/sdapi parity, seeded replay, one
`/v1/images/edits` request with a reference image, and error recovery; the default `full` adds guidance, image to image, batches, client
payloads and API separation. Pass two `--lora`
adapters and a `--lora-default` to cover adapter selection; without them the
LoRA case is skipped and recorded as not run, so run it with adapters for
changes to adapter handling.

Embedding uses `--embedding-suite smoke` by default, including Devlab's PR tier.
It retains independent reference-vector checks for all four modalities in one
small batch, then checks an invalid clip and successful text recovery. This is
a smoke check, not full model qualification. Select `--embedding-suite full`
for the existing numerical/API suites plus video goldens, sampling/timestamps,
dimensions, concurrent requests, context overflow, cancellation and recovery.
Devlab's full tier selects that suite. Both retain individual request timings;
manual invocations do not qualify performance against main.

The default audio root is the packaged `fixtures/audio/` English WAV and reviewed
transcript, authorized by the maintainer for publication. Override `--audio-root`
only with a folder containing that English pair. ASR generates silence in memory
for its second concurrent input. Base TTS registers the English recording as the
`narrator` ICL clone. Reports retain the fixture hash and expected transcript.
For the other checkpoints, select `--variant custom` with the CustomVoice model
(default speaker `ryan`, override with `--voice`) or `--variant design` with the
VoiceDesign model (fixed English voice instructions). Neither requires a clone.

| Suite | Required checks |
| --- | --- |
| Embedding | The default three-request smoke check covers text, image, video, mixed video/audio/image input, malformed-video rejection and recovery. `--embedding-suite full` retains the text, image, audio and video HTTP suites: independent reference vectors, dimensions, normalization, encodings, batch ordering, concurrent requests, image/audio formats, multiple clips, audio/text/image interleaving, ignored unknown members, llama.cpp `content`/`embd_normalize`, invalid inputs, cancellation and recovery |
| ASR | English transcript WER ≤ 0.15, exact greedy replay, JSON/text/verbose formats, complete SSE matching buffered output, concurrent speech/silence, ignored unknown fields, rejected options (including timestamps and logprobs), malformed WAV recovery, stream cancellation and subsequent valid inference |
| Image | 512 × 512, 8 steps. `--image-suite smoke` keeps discovery, parity, replay, one reference edit, errors and recovery. OpenAI SDK generation equals sdapi `txt2img` pixel for pixel and replays; `cfg_scale` equals `guidance_scale`, and a negative prompt alone stays unguided on both APIs; `lora` defaults, `[]`, two adapters and repeated paths equal their OpenAI `loras`, with unknown and missing paths refused; `img2img` equals `image` + `strength`, including the 0.75 default strength and the init image's size; an `img2img` mask equals the same OpenAI edit mask, inverted and replayed, keeps the start image above it (PSNR at least 30 dB) and refuses a mask of another size; `batch_size` equals `n`; Open WebUI and SillyTavern request bodies; neither API reads the other's fields; sdapi `{"error"}` and OpenAI error shapes; discovery routes and recovery |
| Music | `gufo serve audio-generation` with the model's routes, fields, options and limits in `/v1/models`; 400s for unsupported, unknown, missing and out-of-range fields, undeclared and invalid `gufo` options and a blank score, 404s for unknown models and jobs; a plan-only job whose content is its score; a song from that score as 48 kHz stereo PCM16 within `duration`, non-silent and unclipped, that echoes the score; exact same-seed replay; deleting a running job stops it in the server log; the next job completes |
| Rerank | The five rerank routes return the same scores, with the relevant passage first; a document scores the same bits alone, reordered or beside others; `top_n` with `return_documents`; `instruction` changes the score; an image part is 400 `unsupported_input`; an over-length pair is 400 `context_length_exceeded` and scores with `truncate`; another model ID is 404 `model_not_found`; recovery after the errors. |
| TTS | Voice discovery, valid non-silent mono PCM16 audio at the sample rate of the server's WAV responses, two fixed texts with ASR WER ≤ 0.25, exact same-seed warm replay, WAV/PCM/SSE equality, different concurrent texts/seeds, ignored unknown fields, rejected inputs, stream cancellation and subsequent valid inference |

Audio cancellation must appear against the cancelled request's ID in the server
log; a client closing a response alone does not satisfy the assertion. SSE must
include its terminal event and a complete payload. Tests never retry requests.
The audio checks bound output duration to 0.3–20 seconds and require RMS > 0.001;
TTS requests use checkpoint sampling, fixed seeds and a 180-codec-step cap.

TTS intelligibility requires an explicitly selected ASR evaluator binary. Pin its
revision and checkpoint independently when changing ASR or TTS runtime behavior;
using the same candidate as its own evaluator does not qualify those changes.
A malformed ASR WAV must return `400 invalid_audio_input`, and the server must
recover for the next request.

Every invocation requires a new output directory. `report.json` retains status,
per-case results, request timings and headers (including available server phase
measurements), binary/harness hashes, source revision, weight file metadata and
available download revision metadata. Response bodies, generated WAVs, evaluator
transcripts and server logs stay beside it. Embedding subreports retain individual
requests. Exceptions leave a failed report and return a nonzero exit code.
Timings are observations; this runner does not perform matched baseline timing
qualification. Long recordings, broad language/voice quality and
speaker-similarity scoring remain separate coverage.

Devlab speed comparisons use a pinned main revision and candidate, matching the
runner, toolchain, weights, settings and request histories. `service_phases.py`
uses server-emitted request timings and work counters: ASR `Server-Timing`
phases, TTS synthesis time and codec/audio work, image prompt encoding, denoising
and VAE decoding with the size and step count (a first image, which loads the
weights, and a warm replay), the music runner's job telemetry (a plan-only
score of at most 300 ABC tokens, then an 8-second song from that score and its
warm replay: semantic, acoustic and decoder time with the score and token
counts as work), and embedding request duration
and token/input counts. ASR and TTS arms also time milestones of one WebSocket
session: the first transcript delta and the completion from the commit, and
each sentence's first audio frame and the session's end from the `input.text`
send (`websocket.jsonl` keeps every event). Other client latency and first-output
observations remain separate. Each request and phase retains every paired
repeat at the existing 5% and 10-ms thresholds; mismatched work stays
inconclusive. NPU models
(`*-npu` in `devlab.json`) serve both arms with `--npu`, and an arm whose NPU
programs fall back to a slower path fails. A base without `--npu` runs no arm;
the candidate's NPU timings are then retained as unchecked observations.

Repeat with fresh output directories to check stability. Preserve failed attempts
alongside successful runs. CPU checks for metric and incomplete-stream refusal:

```sh
nix develop -c python3 -m unittest discover -s tests/functional -p test_service_http.py
```

Qwen 27B deep-history recovery uses separate, explicitly selected workloads:

```sh
python3 tests/functional/deep_peers_qwen.py \
  --binary /path/to/production/gufo --model /path/to/qwen27b.gguf \
  --mode ar --source-revision BUILD_SHA --expect-component --out /tmp/qwen-deep
python3 tests/functional/over_ram_qwen.py \
  --binary /path/to/production/gufo --model /path/to/qwen27b.gguf \
  --mode dflash2 --draft /path/to/dflash2.gguf \
  --source-revision BUILD_SHA --expect-component --out /tmp/qwen-over-ram
```

Each starts its own loopback server, retains responses, loaded mode, actual draft
counts and process/host memory samples, and removes only its owned disk cache
after retaining an inventory. Use a new output directory for every invocation.
The deep workload verifies 140K+ tokens, observes a published checkpoint before
SIGKILL, checks newest compatible checkpoint selection after restarts and peers,
and compares recovery with `cache_prompt: false` at temperature zero. The over-RAM
workload verifies a completed cancellation frontier survives short peers and
requires a rewritten final message to wait for successful deeper publication.
That edited fork must select the observed published frontier; it cannot require
a previous live boundary that has no restorable checkpoint.
It fails if that publication race was not exercised. These are correctness
workloads outside hosted model CI; retained phase times do not qualify speed.
CPU evidence-refusal checks run with
`python3 -m unittest discover -s tests/functional -p test_qwen_recovery.py`;
they do not establish model correctness.

Steering vectors (#1923) have a row-isolation check that owns its server. It
writes random ablation and addition control vectors for the model's trunk,
then requires toggled requests and concurrent pairs (stock beside steered,
two steered requests, ablation beside addition) to reproduce each request's
solo tokens and logprob bits, and steered requests to accept drafts when a
drafter is loaded:

```sh
nix develop -c python3 tests/functional/steering_batches.py \
  --output /tmp/steering-batches -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --speculative mtp
```

Run it for each steering engine (qwen4exp, Qwen3.8-27B, Inkling 2) when
steering placement, adapter batching or the speculative paths change.

Qwen 27B cancellation inside a prefill pass has a focused latency regression
check. It disconnects both a cold prompt and a partially completed prompt,
serves a short cached peer, then verifies retained work and resumed output:

```sh
nix develop -c python3 tests/functional/qwen_prefill_cancel.py \
  --output /tmp/qwen-prefill-cancel -- \
  /path/to/production/gufo serve llm --model /path/to/qwen27b.gguf \
  --speculative dflash2 --dflash-model /path/to/draft.gguf
```

Use `--speculative off` for AR. The test owns its loopback server, records each
request's phase timings and rejects a multi-second prefill blocking the short
peer. Apply the usual matched 5% and 10 ms timing gates to its retained results.
Add `--deep-peers` before `--` and serve with `--sessions 4` to fill the other
slots with duplicate deep conversations. This checks that a short request
after cancellation can reuse a redundant slot while another live copy retains
the generated frontier. It also rejects the roughly 280 ms restore stall.

Flash-Next prompt restores have a focused alignment check. Four conversations
place the end of the final user turn on each residue modulo four past the
sparse budget. Each continuation restores that boundary from RAM, and from
`--cache-disk` after a restart, and must equal the same request on a fresh
server byte for byte, with every restore on a multiple of four:

```sh
nix develop -c python3 tests/functional/cache_alignment_qwen38.py \
  --output /tmp/cache-alignment -- \
  /path/to/production/gufo serve llm --model /path/to/flash-next.gguf
```

Add `--mtp-model /path/to/mtp.gguf` before `--` for the MTP mode. The test owns
its servers, cache directory and loopback listener.

A second question about the same long document has a focused disk check.
The first question seeds `--cache-disk`; after a restart, the second question
must restore at least `--min-cached` tokens of the document from disk. Its
greedy reply must equal the same request on a fresh server without a cache:

```sh
nix develop -c python3 tests/functional/cache_document_qwen38.py \
  --output /tmp/cache-document --min-cached 12288 -- \
  /path/to/production/gufo serve llm --model /path/to/flash-next.gguf \
  --context 65536
```

The test owns its servers, cache directory and loopback listener, and retains
each request's usage, timings and server log.

Flash-Next MTP and Qwen27B DFlash2 prompt lookup have a focused runner. It
requires actual accepted copies, compares isolated and C2/C4/C6/C8 requests under greedy and the model's
default sampling, mixes greedy copies with new text at C8, and checks stops
followed by full replay. It also checks top-k 64/65, disabled top-k and a
65-token minimum support across warm replay and stops, covering compact
sampled verification and its complete-vocabulary fallbacks:

```sh
nix develop -c python3 tests/functional/prompt_lookup.py \
  --output /tmp/prompt-lookup -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --speculative mtp --mtp-model /path/to/mtp.gguf
```

For Qwen27B, substitute `--speculative dflash2 --dflash-model /path/to/draft.gguf`.
Use `--max-concurrency 4` before `--` for a focused C2/C4 check; the default
covers C2/C4/C6/C8.

The runner owns its sessions and the loopback listener. It retains individual
request timings and server logs, and stays outside hosted CI and `--suite all`.
The native Flash-Next session test additionally checks full logits, RNG and
snapshot restoration into previously used sessions.
Pass `--mmproj /path/to/mmproj.gguf` with the server command to add image-backed
greedy and sampled copies. These cases require accepted lookup tokens before
client cancellation, confirm the server observed cancellation, and replay the
same output from the cached image prompt without prefill.

`generation_quality.py` validates reviewed coding responses from the sampled
Qwen27B generation controls. It checks generated interval tests plus independent
coverage/input-preservation cases, and retry call counts, delay caps and error behavior.
It requires completed output, so a truncated thinking response cannot pass:

```sh
nix develop -c python3 tests/functional/generation_quality.py \
  /tmp/generation/results.json \
  --thinking-results /tmp/completed-thinking/results.json
```

The reports contain `code` and `code-think` entries from `chat_result`, including
text and finish reason. This executes the reviewed generated Python on the
development host. The requests and measurement scope are recorded in the
[Qwen27B quality notes](../../docs/internal/models/qwen3.8-27b/QUALITY.md#october-21-coding-and-prose-follow-up).

`prompt_lookup_workflows.py` checks extraction, generated URI tests and edits
after a long source archive against an already running Flash-Next MTP server:

```sh
nix develop -c python3 tests/functional/prompt_lookup_workflows.py \
  --base-url http://127.0.0.1:8080 --model MODEL \
  --output /tmp/lookup-workflows --depth 32768 --seed 31
```

Select `--case extract`, `--case uri-tests` or `--case agent-edit` for focused
runs; set the server's context above the requested depth plus 2,048 tokens.
Extraction must return the exact records. Generated Python tests run
against correct code and must detect three deliberate defects. Edits must
preserve every unrelated byte, including literal protocol tags. The edit checks
cached continuation and switching thinking mode, which changes the prefix and
requires prefill. Use `--archive /tmp/lookup-workflows/archive.txt` to retain
the same source input when comparing revisions. These are public substitutes
for PR #613's private cases; they do not reproduce the author's exact prompts.
Run the existing Pi `edit` and `creation` cases for real tool execution, too.

`embeddings.py` checks EmbeddingGemma 2 through the OpenAI SDK against a running `gufo serve embedding`.  It covers the fixture probes against sentence-transformers float32 vectors, input order, base64 and float encodings, Matryoshka `dimensions`, concurrent identical requests, the error shapes, `"truncate": true`, whose vector must equal that of the longest prefix that fits the token limit, and `prompt_name`, whose vector must equal that of the same prompt written by the client.  It is standalone and outside `--suite all`:

```sh
nix develop -c python3 tests/functional/embeddings.py \
  --base-url http://127.0.0.1:8080/v1 --model embeddinggemma-2
```

Flash-Next startup identity checks use a separate runner with an initially empty
artifact-hash cache, as on a fresh container. RAM-only serving must skip full-file
fingerprints and still reuse its prompt. Disk serving must fingerprint the model
and restore the same reply after a restart:

```sh
nix develop -c python3 tests/functional/cache_startup.py \
  --output /tmp/cache-startup-mtp -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --speculative mtp --mtp-model /path/to/mtp.gguf --context 8192
```

Run again with `--speculative off` for AR. `--case ram` or `--case disk` selects
only that lifecycle. For Qwen 27B, add `--model-kind qwen27b` before `--`,
use its target weights, and select `--speculative off` or
`--speculative dflash2 --dflash-model /path/to/draft.gguf` in the server command.
Commands, startup times, request timings, responses and logs
remain in the output directory. This check stays outside hosted model CI.

The cluster workflow uses [impact.json](impact.json) to select suites from changed
paths. Inspect a plan locally without running Gufo:

```sh
python3 tests/functional/impact.py --model flash-next-q4 \
  src/families/qwen/qwen4exp_engine/continuation_adapter.cpp
```

`--repo PATH --base SHA --head SHA` reads a Git diff instead. Renames retain both
old and new ownership. Rules with the highest explicit priority apply; equal
priority rules contribute a union. Unknown paths expand to all compatible
coverage. Suite metadata must cover every name in `suites.py`; dependencies are
deliberately conservative, so even narrow source rules can select many suites.

Suites marked `"tier": "release"` are left out of `impact.py --tier pr` plans
unless a changed path matches their `escalate` patterns; Devlab plans every
suite. Cases that vary a transport (endpoint, stream, tool choice) cover every
option, not every combination: `transports.py` rotates one option per case, and
parse checks use the streamed mode, which must end in the same final parse a
buffered reply returns.

The literal-closer cases from #786 (a lone `</invoke>` and a closer before or
between calls) use the deterministic HTTP fixtures in
`tests/serving/api/openai_chat_test.cpp`, with buffered/streamed and whole/bytewise output.
Qwen27 Q4/Q8 can omit the requested line or call a tool instead, so these parser
checks must not depend on a model following a request to copy tool markup.

`Linux validation` runs on every push to a non-draft PR, like `Repository checks`
(`pull_request`), with the repository's fork approval policy. A newer push cancels
the PR's earlier run. PRs and release-please PRs run the same suites; the `pr`
tier only keeps image generation to one smoke-tested representative, and
release PRs and dispatches (unless they choose `tier: pr`) use `full`.
Maintain/Admin users can dispatch a PR number. Authorization pins its head and
GitHub's merge of it into main. Like `CI`, the GPU jobs build and test that merge
commit with the suites it contains, so tests added on main never run against a
PR binary that predates them. The merge's main parent is the diff base and the
timing baseline.

`devlab_plan.py` selects owners per path using reviewed priority rules in
`devlab.json`, then uses `impact.py` for each selected LLM's affected suites.
Selections from separate paths are combined ([path rules](#path-rules)):

| Changes | Automatic model coverage |
| --- | --- |
| Shared LLM behavior, cache, sampling | Every LLM: Flash-Next Q4/DFlash2, Qwen27 Q4/DFlash2; DeepSeek V4.1/DSpark on the full tier |
| Shared Qwen chat template or vision | Flash-Next Q4/DFlash2 and Qwen27 Q4/DFlash2; DeepSeek V4.1 renders its own template, and hosted `openai_chat_test` covers the shared JSON-fallback tool parser |
| Shared Qwen tokenizer or control tokens | Flash-Next Q4/DFlash2, Qwen4-35B-A3B Q4, Qwen27 Q4/DFlash2, the Qwen-Image representative, Qwen3-Reranker and every TTS model |
| Shared Qwen kernels (`kernels/`, `hip_common/`) | Flash-Next Q4/DFlash2, Qwen4-35B-A3B Q4, Qwen27 Q4/DFlash2, every TTS model and YuE2 |
| Eager Qwen layer (`eager/`) | The Qwen-Image representative, every TTS model and YuE2 |
| Other shared Qwen code (`src/families/qwen/`) | Flash-Next Q4/DFlash2, Qwen4-35B-A3B Q4 and Qwen27 Q4/DFlash2 |
| Private Qwen27, Flash-Next or DeepSeek implementation | That model |
| Embedding, ASR or TTS code, its serving directory and its `src/ext/` contract | Every model in the category, NPU variants included |
| Reranker code, serving and contract | Qwen3-Reranker |
| Two-machine (TP=2) serving, cache event routes | Flash-Next Q4/DFlash2: one device never runs them, so it checks the single-machine path beside them |
| Extension manager (`gufo extension`, `gufo model`) | Qwen3-ASR, the quickest model: every command reads the extension store at startup |
| Shared service host (`src/serving/launch/serve_host/`) | Same as shared infrastructure, plus Qwen3-Reranker and YuE2: every modality's launch may run through it |
| Image generation code | Qwen-Image-2.1-Turbo smoke; both image models in the full tier |
| YuE2 or the shared media jobs and audio-generation capability | YuE2-3B music suite |
| Sources of the core GPU tests (`tests/runtime/hip/`, `mem/`, `cache/`, ...) | The `core-gpu` tests on Flash-Next's job, without suites, speed checks or weights |
| Helpers of the models' GPU tests (`tests/support/`) | The GPU tests of Flash-Next, Qwen27 and EmbeddingGemma 2, without suites |
| Shared infrastructure (shared API, launch and extension code, public headers with code, build and Cargo files) or unmapped paths | Every LLM, embedding, ASR and TTS model and the image representative; DeepSeek V4.1 on the full tier |
| `devlab-linux.yml` and the `linux-build.yml` it calls | Same as shared infrastructure |
| Other workflows, hosted tests, the planner's own tests, tools, schemas, examples and repository configuration | No GPU job in this workflow |
| Documentation, video, decision or H3-only paths | No GPU job in this workflow |

### Path rules

A rule in `devlab.core.json` or a model's `functional/devlab.json` names path
patterns, a priority and the owners (models or categories) they select. `*`
also matches `/`. The highest matching priority applies, and equal priorities
contribute a union:

| Priority | Rules |
| --- | --- |
| 5 | Defaults that select nothing: documentation and the `hosted-only` trees |
| 10 | Shared code: every category, or the core GPU tests |
| 15 | A serving directory: its categories |
| 20 | One model or category; the Qwen family default; exceptions inside a directory |
| 30 | Parts of the Qwen family with other users, and the Devlab runner itself |

A path without a rule selects every category, so a new file is never missed.
`tools/ci/check-devlab-rules.py` (hosted CI and `nix flake check`) then asks for
a rule: it fails on a tracked file no rule matches, on a file that selects an
LLM without a rule in `impact.json`, and on a pattern that matches no file.
Prefer a directory pattern, and the wider owner when in doubt. A file belongs in
`hosted-only` only if no Devlab server or runner uses it. Workflows
are listed one by one, so a new one needs a choice. After editing a rule,
run:

```sh
python3 tools/ci/generate-infrastructure.py --write
python3 tools/ci/check-devlab-rules.py
```

A rule with `"gpu_tests_only": true` runs only its owners' CTest groups that name
it: no suites or speed checks, and no weights when those tests need none.

Models listed under `disabled` in `devlab.core.json`, with a reason, are left
out of the plan and named in the report. Remove the entry to restore the model.

A model's `suites` list in its `functional/devlab.json` limits Devlab to those
suites at every tier; the report counts the others as out of scope. Qwen27 uses
it to run only the suites its runtime changes (cache and checkpoints, batching
and scheduling, DFlash2 with sampling, grammars and stops, vision); Flash-Next
covers the shared Qwen protocol suites. DeepSeek V4.1's list keeps its runtime,
cache, DSpark, template, vision and native tool-call suites; the server-generic
ones (validation, accounting, streaming events, schema shapes, shared-prefix and
rotation cache logic) run on Flash-Next. `tool-reasoning` runs on Flash-Next
only, and `cache-growth` on Flash-Next and Qwen27. Flash-Next has no list and
runs every suite its profile takes.

A model with `"own_paths_on_pr": true` joins its category's shared-change plans
only on the full tier; on PRs it runs when its own paths change. DeepSeek V4.1
sets it: it streams experts from a 280 GiB model and takes the whole device.

A model's `settings` map, keyed by configuration, overrides that
configuration's server settings for the model. DeepSeek V4.1 runs `cache-bridge`
with a 240 MiB `cache_ram_bytes`: its checkpoints are too small for the shared
2 GiB budget to put the suite under pressure, so that budget leaves it
unqualified.

Embedding runs its text, image, audio and video suites; TTS covers Base,
CustomVoice and VoiceDesign. Image generation uses Qwen-Image-2.1-Turbo with the
smoke suite on PRs; the full tier runs the full image suite on both Turbo and
Qwen-Image-2.1. All image requests use 512 × 512 and eight steps, without LoRA
adapters, so the LoRA case is recorded as not run. Manual `ar` adds the selected
LLMs' AR profiles. The manual `benchmark` option adds Flash-Next and its
main/candidate AR depth sweep.
Qwen27 Q8 remains an explicit manual functional qualification outside this bounded
CI selection. Numerical and agent-replay obligations outside the selected suites
remain separate; representative coverage is not all-model qualification.

GitHub-hosted Linux runners build the candidate and main production packages
with Nix, signed public binary caches, Cachix and a shared C/C++/HIP compiler cache.
Both timing arms use the candidate's lock file. The binary artifact records the
authorized revisions and executable checksums. A compressed portable bundle
contains both executables, their pinned ELF loader, shared libraries and gfx1151
BLAS kernel data. The GPU runner downloads directly from Actions artifacts.
A bounded range probe
measures the direct route; when slow, the downloader tests a rootless Cloudflare
WARP MASQUE proxy (`usque` v4.2.1, checksum pinned) and uses it when faster.
Only the binary transfer uses the proxy; runner control and model mirror traffic
keep their existing routes. Temporary credentials and the loopback proxy are
removed after transfer. The original Actions artifact SHA-256 is mandatory.
No release relay or privileged publishing workflow is needed.

A second hosted job, in parallel, builds the candidate's checked package
(`nix build .#checked`): the `gpu-test` configuration (`BUILD_TESTING=ON`,
RelWithDebInfo), which keeps the serving, memory and cache assertions and the
checked Rust profile that the production package compiles out with `NDEBUG`. A
broken runner or cache invariant then aborts the server, which the functional
harness reports, instead of passing silently. Model libraries keep `NDEBUG` in
both builds. The job restores the release compiler cache, whose production
objects it reuses, and keeps its own; its artifact (`linux-devlab-<attempt>-checked`)
carries only the executable and resolves its libraries from the shared runtime.

The checked build also compiles a model's GPU tests when the plan selects them.
A model's `devlab.json` fragment lists groups of CTest labels, each with the
rules that select it and the environment variables that point its tests at the
model's pinned weights:

```json
{"store": "flash-next-q4",
 "ctest": [{"labels": ["qwen4exp-kernels"], "rules": ["shared-qwen4exp"]},
           {"labels": ["qwen38-flash-next-gpu"], "rules": ["private-flash-next"],
            "environment": {"GUFO_MODELS_DIR": "store"}}]}
```

`target` and `draft` name the model's target and draft files in its pinned
assets; `asset` names the asset directory. `store` names a temporary models
directory holding the model's `store` entry as `gufo model` installs it: links
to the files of its target and drafter assets, where
`tests/support/model_path.hpp` finds them. The directory stays outside the
uploaded results.

A group runs when one of its rules selected the model for a changed path
(`unmapped-conservative-fallback` names the rule for unmapped paths), and on
every release (`full`) run. A group with an empty `rules` list runs on release
runs only; it holds the slow weight-backed tests, so a model's own PRs stay
within a few minutes. A label two selected models carry runs once, on the
first model in id order. The groups and their gating:

| Label | Job | Rules |
|---|---|---|
| `core-gpu` | `flash-next-q4` | `shared-infrastructure`, `shared-text`, `text-serving`, `text-optional-features`, `core-gpu-tests`, `gpu-test-support`, unmapped paths |
| `qwen4exp-kernels` | `flash-next-q4`; `qwen27-q4` for the shared Qwen kernels | `shared-qwen4exp`; `shared-qwen-kernels` |
| `<model>-gpu` | the model's job | the model's own rules (`private-qwen27`, `embedding`, ...); `shared-qwen` for the three Qwen LLMs, `shared-qwen-eager` for Qwen-Image |
| `qwen38-flash-next-gpu-slow`, `qwen27b-gpu-slow`, `deepseek41flash-gpu-slow` | the model's job | none: release runs only |

Tests that always skip under CTest (they need command-line arguments or an
adapter no store holds) carry no Devlab label.

`ctest_label_s` in `devlab_costs.json` holds each label's measured seconds; a
job's GPU-test share is the sum for its selected labels.

`ctest_labels` in the plan reaches the hosted build
(`tools/ci/linux-checked.nix`). `tools/ci/ctest_bundle.py` bundles each test of
those labels whose command is an executable built in the tree, with its
arguments, labels, timeout, skip code and environment from CTest. Tests that run
an interpreter from the source tree stay with the CPU checks; any other CTest
property is refused at build time. Fixture files named by the tests'
compile definitions are copied beside them; tests open them through
`tests/support/source_path.hpp` (link `gufo_test_source_path`), which maps the
compiled source root to the bundle's copy. On Devlab, the model's job runs the
labels before its suites (`devlab_run.py --ctest-bundle`), one test at a time in
CTest order, and reports each test; a failure fails the model's correctness, and
skips (exit code 77) are listed. A model's `ctest_s` in `devlab_costs.json`
sizes its GPU-test job. Reproduce the Devlab step from a clean checkout (the
bundle never reads the source tree it was built from):

```sh
nix build --impure --file tools/ci/linux-checked.nix --argstr labels qwen3-reranker-gpu -o result-checked
python3 tools/ci/linux_artifact.py pack --package result-checked \
  --revision "$(git rev-parse HEAD)" --output bundle/checked
python3 tools/ci/ctest_bundle.py run --bundle bundle/checked --label qwen3-reranker-gpu \
  --output reranker-results --env GUFO_QWEN3_RERANKER_MODEL=/models/Qwen3-Reranker-0.6B
```

The large Linux runtime is archived separately and cached under
`$HF_HOME/gufo/runtimes` by SHA-256. Cache hits are hash-checked and unpacked
locally; changed toolchains get a new content hash. Ordinary builds transfer
only the two small executable packages. Windows PRs and manual dispatches use
the same adaptive downloader and run device and per-family model smoke checks.
The GPU runner unpacks and executes the verified bundle directly;
it needs neither Nix nor administrator access and never compiles. Both binaries
share one bundled runtime. Hosted jobs restore dependencies from signed binary
caches; fork PRs need no cache write credentials.

An ephemeral GPU runner needs GPU access and enough disk space for its selected
checkpoints. It does not need mounted models or audio. `devlab_models.py`
downloads only selected assets and necessary drafts/projectors/evaluator weights
from fixed Hugging Face revisions while the hosted bundle builds and downloads.
Linux and Windows inherit the runner's Hugging Face mirror and transfer settings.
Model files and download metadata live under `$HF_HOME/gufo/models`, keyed by
asset and revision, outside the disposable runner workspace. Without `HF_HOME`,
the workflows use the user's standard `.cache/huggingface` directory. Cleanup
preserves the models; logs report existing required files and download duration.
The authorized controller checkout contains the English voice fixture. TTS uses
the main Gufo binary and a pinned ASR checkpoint as its intelligibility
evaluator. Missing downloads or fixtures fail visibly.

The plan's `shards` split the work into GPU jobs, one device each:

- Each LLM is one job, and the embedding, ASR and TTS models (NPU variants
  included) share one. A model splits further only when its measured suite
  seconds in `devlab_costs.json` exceed the 30-minute job budget; its servers
  and paired timing arms then pack into jobs up to the budget.
- Suites marked `"isolation": "server"` in `impact.core.json` get a server of
  their own. They read server-wide cache state (RAM budget, disk turnover,
  shared-prefix leaders) that earlier suites change. Suites marked with another
  name, such as `"isolation": "cache-fill"`, share one server apart from the
  rest: they fill the RAM cache budget, which would refuse later suites'
  checkpoints.
- A model fragment with `"max_jobs": N` runs on at most N devices, since each
  device fetches the model's weights: past the budget, its servers, timing arms
  and GPU tests spread over N jobs, each piece on the least loaded job.
  DeepSeek V4.1 Flash uses 2; `"max_jobs": 1` keeps a model on one device.
- Each model's timing arms run once, on one device.
- The workflow runs one `smoke` matrix job per shard (`devlab_run.py --shard`,
  `devlab_models.py --shard`). The report job merges each shard's newest attempt
  with `devlab_merge.py`; a shard without a summary fails its model. *Re-run
  failed jobs* repeats only the failed shards.
- Suites run in a per-revision order: the plan's `order_seed`, taken from the
  merge commit, reaches `run.py --order-seed`, and each `report.json` records the
  seed and order. A failure that depends on suite order reproduces from them.

Refresh the cost table from a run's `model-functional-*` artifacts or local
results when suites change:

```sh
python3 tests/functional/devlab_costs.py path/to/functional-results
```

Within a job, LLM servers use fresh server/cache histories; service suites use
`model_services.py`. Correctness runs on the checked candidate only
(`devlab_run.py --check-binary`); paired timing compares the release builds of
the candidate and main, and the TTS evaluator stays main's release build. A model failure does not hide other
models or their speed observations. Each LLM's `phases.py` arms exercise startup,
short, long and follow-up requests; `service_phases.py` measures bounded service
histories. Both alternate main/candidate servers for two paired repeats,
with GPU cool-down. Every request and phase retains all measurements; a slowdown
requires both >5% and >10 ms in every repeat. A gated phase that is slower in
both repeats gets two more balanced pairs (one main-first, one candidate-first),
up to six, until it clears or holds in all of them: Devlab arms stall at random
(DeepSeek's prefill drops to a fraction of its rate in about a third of
requests), and one stalled candidate arm per pair must not fail an unrelated PR.
Only phases the plan gates earn confirmation pairs. A phase that is slower in only
some repeats is inconclusive; one that is faster in some repeats and never
slower counts as unchanged. Different output/work counters mark
relevant comparisons incomparable and keep the status incomplete. The plan selects timing gates from production
changes; harness-only changes retain timing observations without gating unrelated
noise. Startup phases gate only loader/configuration/build changes. Missing timing
evidence is always incomplete. Display medians do not determine verdicts.

The hosted report job updates one PR comment with the same correctness and phase
layout for every selected model, selection reasons, known limitations and links
to the run/artifacts. Missing selected groups, missing timing arms or mismatched
revisions cannot pass. Correctness failures and consistently slower server phases
set the advisory status to `failure`; incomplete, incomparable or unavailable evidence
sets `error`. On ordinary and release PRs, complete but noisy timing comparisons keep a
successful status with an explicit warning and retain every observation. HTTP-ready timing uses server
monotonic timestamps at load completion and listener readiness. Comparisons with
older binaries that lack these timestamps retain poll-derived timings as advisory
observations, excluded from the gate. The ordinary PR check remains advisory;
automatic release merging requires it. The optional AR depth benchmark remains observational.

The PR write token stays on hosted runners. Fork runs upload their text report;
`devlab-comment.yml` publishes it from `workflow_run` without executing PR code.
It also maintains the running placeholder. Artifacts retain the plan, asset map,
partial summaries, request bodies, generated audio, server logs and all timing
arms. The client dependencies are pinned in `requirements.txt`; harness imports
are checked before execution. Model correctness stays outside hosted CPU CI.

Planner, report and timing-contract checks run without weights or a GPU:

```sh
python3 -m unittest discover -s tests/functional -p test_impact.py
python3 -m unittest discover -s tests/functional -p test_report.py
python3 -m unittest discover -s tests/functional -p test_devlab.py
```

The startup-loading runner polls health, readiness and generation from process
start. Every answer during the load must be 503 `Loading model`, `/health`
included, with a non-decreasing `progress` and a stage `message`, and the real
server must answer all three after the listener handoff:

```sh
nix develop -c python3 tests/functional/startup_loading.py \
  --output /tmp/startup-loading -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --cache-disk /tmp/startup-loading-disk
```

It fails if no loading answer was observed, so an instant load is not a pass.
`observations.json` keeps every probe with its time; this check stays outside
hosted model CI and `--suite all`.

Device-loss process tests use a separate opt-in runner because each lost-device
case must terminate its server. Build its CMake-owned preload helper, then run
against a production binary and one explicitly selected model/mode:

```sh
nix develop -c cmake --preset cpu-test
nix develop -c cmake --build --preset cpu-test --target device_loss_faults
python3 tests/functional/device_loss.py \
  --fault-library build/cpu-test/libdevice_loss_faults.so \
  --output /tmp/device-loss-check -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --sessions 2 --context 4096 --think off --speculative off
```

It checks recoverable HIP errors, a pending probe's five-second timeout,
buffered/streaming error contracts, idle loss without any HTTP traffic, arrival
while an idle probe stays pending, cleanup avoidance and exit status 75.
Buffered failures return JSON 503. Streams commit HTTP 200 at admission, so a
failure during prefill or after the first token emits a terminal SSE error. A
blocked SSE writer must still trigger the ten-second forced-exit watchdog,
without a health request or peer disconnect. Repeat `--case` for focused checks.
Reports retain commands, loaded mode, actual warm-generation drafts, raw
responses and logs, including failures. These tests inject errors only inside
the child process; they do not establish behavior after a physical GPU reset.
The helper is excluded from normal builds and the runner stays outside hosted
CI and `--suite all`. The existing scheduler/HTTP CPU tests cover sticky loss,
queued peers, skipped invalidation and listener observation during a blocked
write without loading weights.

```sh
nix develop -c python3 tests/functional/run.py \
  --record-baseline --output /tmp/api-baseline --sampling-preset qwen38 \
  --suite tools --suite sampling-defaults --suite batch -- \
  /path/to/baseline/gufo serve llm --model /path/to/model.gguf \
  --mmproj /path/to/mmproj.gguf --sessions 4
```

Then use the candidate binary, a new output directory and
`--baseline /tmp/api-baseline` instead of `--record-baseline`. Keep the model,
server options and suite order identical, with no competing GPU/build work.
Use clean main and the rebased PR with the same production toolchain. Compare
only affected suites. Reuse matching baseline evidence; do not repeat the whole
correctness matrix on main. A baseline must match the revision, harness,
toolchain, weights, settings and preceding cache history.

To qualify a TP=2 pair, give `run.py` a command that starts rank 1 on the
other host with the same arguments plus `--tp-rank 1 --tp-peer ...`, then
`exec`s rank 0 with `--tp-rank 0 --tp-bind ...` in the foreground: the runner
then talks to rank 0 and stops the pair through it. Give `--startup-timeout`
enough time for the slower host's load, and mount `--cache-disk` paths on both
hosts. Every suite runs unchanged against a pair
([TP=2 reference](../../docs/internal/server.md#tp2-across-two-hosts)).

Use `deepseek41` for DeepSeek V4.1. For another model, such as one an extension
serves, use `provider`: `sampling-defaults` then expects the defaults the
server reports in `/props`, in both thinking modes, and writes the thinking
mode instead of a preset's default effort. Qwen-only assertions, such as the
literal marker `tool-edges` requires before a call, are recorded rather than
required. Pass the model's normal speculative options for
DFlash2, MTP or DSpark. Server sampling arguments become the expected defaults;
`--mmproj` enables image cases. Keep informational server logging enabled.

Without `--context`, the runner starts the server with 8192 tokens, or with
the most a selected suite needs: 65536 for `cache-stalls`, 32768 for
`cache-depth` (so for `all`), `cache-transforms` and `cache-pressure`, and 16384 for
`cache-shared-prefix`, `cache-compaction`, `cache-messages-loop` and
`prefill-scheduling`. A smaller explicit `--context` is refused before the
server starts, as is `cache-bridge` or `cache-pressure` without
`--cache-ram-bytes`. When their background requests cannot fill that budget,
their unqualified result suggests a smaller one from the bytes they published;
checkpoints can shrink under a smaller budget, so it may take another step.
LFM3 1.7B fills 268435456 bytes for `cache-bridge` and 134217728 for
`cache-pressure`.

Each invocation tests **one model and one mode**. Model-specific changes need
only the affected target/modes. For shared text changes, run the affected suites
once per row/mode below; no full benchmark sweep is needed.

For correctness capture of slow cold prompts, `--request-timeout SECONDS` sets
the SDK deadline (default 120); `--suite-timeout SECONDS` separately bounds the
whole suite (default 900). The request deadline is retained in both reports and
must match for baseline comparison. Longer deadlines do not change assertions
or timing margins; retain the original timeout failure when investigating it.

| Target | `--speculative` modes | Sidecar option |
| --- | --- | --- |
| Qwen27B Q4_K_XL | `off`, `dflash2` | `--dflash-model` |
| Qwen27B Q8_K_XL | `off`, `dflash2` | `--dflash-model` |
| Flash-Next Q4_K_XL | `off`, `mtp` | `--mtp-model` |
| DeepSeek Flash 0731 | `off`, `dspark` | `--dspark-model` |

Keep the sidecar path in the `off` command to test the explicit override.
`report.json` checks the loaded mode and records observed draft counts; `off`
must perform zero drafts. `state-edges` requires actual draft execution when
enabled, so a loaded-but-unused sidecar cannot qualify that mode. Use the normal
draft limit for this suite. Audio and image/video generation have separate tests.

Both `run.py --suite all` and `openai_sdk.py --suite all` exclude
`cache-compaction`, `cache-transforms`, `cache-pressure` and
`cache-messages-loop`, which need their own RAM, disk and restart settings.
The disk lifecycle runner is standalone and is never invoked by `all`.

| Suite | Checks |
| --- | --- |
| `discovery` | Health, readiness, model ID/context and advertised text/image inputs; no generation |
| `responses` | SDK buffered, streaming and async Responses |
| `logprobs` | Generated-token probabilities on Chat and raw Completions, buffered/streamed, greedy/sampled; verifies unchanged output, usage, candidate limits, finite values and UTF-8 bytes |
| `responses-logprobs` | Responses token probabilities with counts 0/3/20, greedy/sampled, buffered and streamed; unchanged output/usage, SDK accumulation, per-item deltas/done events, finite scores and UTF-8 bytes |
| `stops` | Text, Unicode, reasoning and tool stops; peer isolation |
| `conversation` | Thinking/efforts, images, cancellation and RAM reuse |
| `image-inputs` | PNG, JPEG and WebP uploads in Chat and Responses; URL spellings, bad uploads and recovery; Messages image blocks in a user turn and a tool result |
| `tool-images` | Chat/Responses function and custom-call image outputs; text/image order, image-only output, actual colors, streamed retries, changed pixels, continuation reuse, role/URL errors and unchanged text-only controls |
| `image-count` | 17+ images in one message and across turns; Chat/Responses, sampled thinking/JSON, concurrent colors, limits, cancellation and RAM/disk replay |
| `image-detail` | `detail` `auto` and `low` on a 1536 × 1024 image, where `low` resizes it to 512 × 320, uses fewer prompt tokens, and reuses no image tokens from `auto` |
| `tools` | Required/named/auto, schemas, literal arguments and tool history |
| `auto-tools` | Focused subset for optional tool calls |
| `tool-edges` | Referenced argument types, literal CR, unusual keys, named Responses metadata, foreign tool markers in prose and parallel calls (no DeepSeek text after the call block) |
| `tool-reasoning` | Quoted tags, exact literal arguments, early stops, disabled tools, envelope framing, completed tool-result continuations and warm replay of contaminated history; Chat/Responses |
| `tool-streaming` | Incremental argument arrival and exact assembly in Chat/Responses/Messages; stable IDs, literal framing, thinking, stopped/limited calls and successful retries |
| `reasoning-separator` | No leading separator newlines after reasoning in Chat/Responses, plain/tools/JSON; exact streamed/buffered text, warm retry, continuation and thinking-off paragraph breaks |
| `reasoning-budget` | llama.cpp-compatible budgets: Responses/Chat `reasoning_budget_tokens` (buffered and streamed), the older `thinking_budget_tokens` spelling, and Messages `budget_tokens` cap the ASCII fixture at N tokens while preserving its greedy reasoning prefix; adaptive and `-1` retain the server default, invalid/oversized values fail, sampled requests obey the cap, and replayed capped thinking preserves cache reuse |
| `tool-agent` | Ordinary nested agent schemas, edit/read/finish turns, no protocol switch, limits, stops/retry, images and sampled peers |
| `tool-agent-loop` | Bounded autonomous read/edit/verify loop; each turn checks cache reuse and detects repeated actions |
| `tool-history` | Legacy names, result pairing, current-tool constraints, images, cached retry, stops/limits and sampled peers |
| `messages-tools` | Messages `tool_use` call, `tool_result` replay with cache reuse, buffered and streamed events, and an uncached Chat control of the same prompt |
| `openai-count-tokens` | Chat/Responses counts match complete generation prompt usage with system/history, Unicode, tools, reasoning, structured output and images; streaming request bodies, cold/warm caches, no inference side effects, over-context sizing and errors. Requires `--expected-input-modalities text,image` with a projector, or `text` for image rejection checks |
| `messages-count-tokens` | Counts match complete Messages prompt usage with system/history, Unicode, all tool choices and thinking; cold/warm cache counts, no inference side effects, over-context sizing and request errors |
| `messages-image-counts` | Image counts match buffered/streamed Messages usage, including tool results, warm caches, PNG/JPEG/WebP, multiple images, Unicode and over-context sizing; no inference side effects; text-only models reject image counts and generation. Requires `--expected-input-modalities text,image` with a projector, or `text` for capability rejection checks |
| `tool-untyped` | Open/typed tools, refs and finite values: framing, arguments, streaming, turns, limits, stops/retry and sampled peers |
| `tool-mixed` | JSON-only neighbors, annotated refs, extra keys, URI and nullable arguments across Chat/Responses; images, stops/retry and sampled peers; a union neighbor keeps native calls, so a replayed reasoning/call turn is reused in full |
| `tool-native-schemas` | opencode's tool set beside each schema family that used to force a JSON envelope (pattern, oneOf, allOf, not, open objects), auto and required, strict: native calls, no prompt instruction, typed arguments and full reuse of the generated call; Chat/Responses |
| `tool-choice-cache` | Required/auto/omitted transitions preserve the complete generated call, unchanged-choice controls, prompt-token equality and zero-prefill retries |
| `tool-parameter-order` | Wide native schemas retain intended arguments across declaration orders, all three APIs, streaming, sampling and thinking; includes the 10/11/12-field controls from #641 |
| `tool-native-types` | Focused subset: enum/const/inferred string types, literal delimiters and exact continuation reuse after new literal tool markers; Chat/Responses, text/images |
| `tool-type-unions` | Grist SQL argument unions preserve mixed JSON types in strict and non-strict native calls, Chat/Responses and streaming; malformed strict unions remain HTTP 400 |
| `tool-schema-edges` | Wildcard JSON types, conditional fields, impossible schemas, nested metadata and required-call timing; both APIs, cache, stops and sampled peers |
| `state-edges` | Actual AR/draft execution, tiny thinking budgets, zero-argument tools, schema changes, stops (including inside quoted calls), image retry and failed-request recovery |
| `structured`, `structured-limits` | Request JSON schemas, SDK parsing, limits and stops |
| `sampling-defaults`, `sampling-ranges` | CLI/request overrides, partial/null settings and range validation |
| `batch` | Independent requests across Chat, Responses and Completions; batched short greedy replies match serial ones, with DSpark also free seeded text, copies and tool calls; sessions 1–8 |
| `progress` | Opt-in progress on all text endpoints; output/sampling equality, limits, stops, images, batching and cancel/resume |
| `stream-start` | Plain streams on all text endpoints send headers before a cold prefill completes; a stream queued behind every session sends them after the five-second bound |
| `prefill-scheduling` | Short arrival during a cold prefill: work-aligned arrival, independent per-request timings, unchanged output and no repeated prefill. Requires sessions ≥2 and context ≥16384; not in `all` |
| `long-context` | Longer multi-turn recall, endpoint switching, sampled JSON and cancellation |
| `metrics` | Live slots, Prometheus cache/time/draft counters, uncached work, endpoint totals, queueing and cancellation |
| `cache` | Interrupted text/thinking/tool/image histories, ordinary and legacy tool names, RAM and disk restart; disk checkpoint spacing for a growing conversation and a branch restored after restart |
| `cache-edits` | Reuse earlier work after editing the latest message, shortening an older tool result, or editing an earlier user message and dropping later turns; compare with uncached responses |
| `cache-growth` | Keep cache reuse advancing over several turns when the client omits reasoning; check reasoning replay and thinking-off controls, including Messages thinking blocks, and compare with uncached responses |
| `cache-depth` | Histories beyond 16K, concurrent branches from rewritten replies, a side conversation, resume, unchanged retries and exact uncached controls; use context 32768 and also check sessions 1 |
| `cache-stalls` | Flash-Next AR/MTP: sequential coding/planning prompts with 6.4K/25.6K/55.6K/56K padding and three repeats each, thinking on and tg128. Checks prefix reuse and exact fully cached replay; retains each request's PP/TG and maximum-gap timing gate. Public equivalents of #632, whose prompts were not attached. Devlab runs sessions 2/context 131072: two 262144-token sessions exceed its 100 GiB device at load. Pass context 262144 locally to match #632's capacity; minimum context 65536. Explicit selection only, outside `all` |
| `cache-rotation` | Check cache RAM limits and keep history across conversations and small side requests; compare answers with uncached controls |
| `cache-shared-prefix` | New conversations under one system prompt, one after another, with long and short tasks: from the third on they restore the whole shared prefix; compare answers with uncached controls |
| `cache-bridge` | A chat bridge sends each user message with metadata its history copy drops, under a full RAM budget with small unrelated requests between turns: from the third turn on, reuse reaches the user turn two back; compare answers with uncached controls. Not in `all` |
| `cache-compaction` | A tool history grows near the context limit, then a summary replaces it while system/tools stay; check shared-boundary reuse, unchanged retries, continued growth and exact uncached answers. Requires context ≥ 16384. Not in `all` |
| `cache-transforms` | Clear an old tool result, remove a few hundred late user tokens, or retry/edit after a 10K+ result; restore coherent pre-edit boundaries and compare uncached answers. Requires context ≥ 32768. Not in `all` |
| `cache-pressure` | Fill the RAM budget, compact an abandoned history, resume idle conversations, send volatile headers/UI tasks, then fan out children and resume their parent. Requires a small explicit RAM budget. Not in `all` |
| `cache-messages-loop` | Twelve streamed `/v1/messages` tool-call/result cycles with actual calls and growing history; each request checks reuse and has an uncached Chat control. Requires context ≥ 16384. Not in `all` |
| `system-injection` | System/developer messages after the conversation start, in Chat and Responses: accepted, followed by the model and equal to uncached responses; the hoisted turn's reuse is recorded and the next turn must reuse it in full |
| `cache-concurrency` | Concurrent identical prompts, shared-system fan-out with short and long tasks, short or no shared prefixes, a retained conversation beside a newcomer, and a cancelled leader; check waits, prefill work and uncached answers |

For `discovery` (also included in `all`), pass `--expected-input-modalities text` or `text,image` before
the server command. Projectors can load automatically beside the weights, so
the expectation is explicit rather than inferred from `--mmproj`.

For `image-inputs` and `image-count`, pass the model's `--mmproj`. Both use small
fixed images and are included in `all` only with that option. `image-count`
restarts the server for disk replay; its first four cases are 1/16-image timing
controls usable on older main with `--through-case image-count:image_count_control_16_True`.

`tool-images` also requires `--mmproj`. For matched existing-behavior timing
controls on main, stop at
`--through-case tool-images:tool_images_control_complete`; full candidate runs
continue into the newly supported image-bearing tool outputs. A text-only
model must not qualify the image suite by skipping its assertions.

`image-detail` also requires `--mmproj`. Each of its two requests leaves a new
stable boundary in the RAM cache. Retry copies cannot displace stable
boundaries, as the [cache reference](../../docs/internal/cache.md) describes, so in a full
cache these two boundaries can make a later unchanged retry prefill its
assistant opening again. Select `image-detail` after `image-count`, whose
unchanged retries expect full reuse.

Repeat `--suite` to select affected tests; `--suite all` explicitly runs all. For long
contexts, use server `--context 32768`; actual prompt depth is recorded. `cache`
uses its own disk budget (`--cache-disk-bytes`, 8 GiB by default) and 1 GiB staging
area inside the output directory; the runner removes that disk cache when the run
ends, keeping reports and logs. Its restart checks replay every case after the
whole suite, and disk retention evicts checkpoints unused for a budget of newer
writes, so the budget must hold what the suite publishes before the restart:
about 6 GiB of 130–300 MB checkpoints on Flash-Next, but 15 GiB of 256–676 MB
checkpoints on Qwen27. A model whose checkpoints are that large sets
`cache_disk_bytes` in its `devlab.json` entry; Qwen27 uses 24 GiB.
A model that can't switch thinking off (Inkling 2 Mini: its lowest effort still
thinks) sets `thinking_off_reasons` in its entry; the run passes
`--thinking-off-reasons`. Suites then bound a thinking-off request's thought
with a reasoning budget, give replies that must finish room for it, accept a
thought where they asserted none, and replay it where they check reuse of the
generated frontier (`thinking.py`).
Flash-Next allocates that staging as pinned host memory at startup, beyond its
RAM budget, although its default 1 MiB transfer buffer suffices. The runner
keeps 1 GiB so results stay comparable with retained runs and other models.
For timing controls on revisions predating progress, use `--allow-missing-progress`
with `--record-baseline`. Candidate qualification always requires progress events.
Model runs stay outside hosted CI; CI checks the runner and measurement logic.
The metrics suite reconciles verification-round counts with request timings and
terminal logs, including cancelled requests; AR must report zero rounds and
speculative modes must execute actual rounds.
For metrics changes, run `--suite metrics` with AR and the affected speculative
mode. It checks all three text endpoints and reconciles cancelled work with the
terminal logs. It also checks both slot endpoints, active request identities and
progress, queued-request exclusion, prompt privacy, idle cleanup, and the
in-flight KV ratio. Concurrent shared-prefix requests also check that parked
followers reserve slots and keep newer arrivals queued within `--sessions`.
Scrapes are not recorded as generation requests.

Tool framing is removed when it directly echoes an accepted call or a client
`<invoke name="X">` envelope names a declared tool. Other raw XML, standalone
closers and spelled vocabulary tokens are literal content. A full Qwen call naming
a declared tool inside an unfinished fence or inline backtick span uses the
legacy fallback only if its arguments satisfy the schema. Completed fences and inline
spans keep markers literal; inline spans can cross nonblank lines, but a closing
backtick must arrive before the next blank line. Streaming holds a possible call
inside an open span until the final parse resolves it. These text-only rules
cannot distinguish literal XML naming a declared tool from a failed envelope
attempt, or an unfinished code example from a real call. Actual EOS handling
uses token IDs in the backend.

Server-authored JSON tool and response-format instructions are template framing;
client message content remains literal text, including spelled tool delimiters.
With tools declared, trailing whitespace can be held until the next decoded
piece, so a streamed delta ending in whitespace may arrive one token later.
Cancellation fixtures that stop after a fixed number of deltas can therefore
replay different assistant text from main. Compare those timings using matched
interrupted histories, not a direct baseline for the divergent session; this
also applies to later disk-spacing and cancellation requests in that history.

For repeated screenshot preprocessing (#627), `image_history.py` measures full
RAM-cache retries with 1, 2 and 4 synthetic 1080p screenshots, similar-token text
controls and 128px image controls. It uses only the Python standard library:

```sh
python3 tests/functional/image_history.py --output /tmp/image-history-main -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --mmproj /path/to/mmproj.gguf --sessions 1 --context 32768 \
  --cache-ram-bytes 8589934592 --think off
```

Repeat with the candidate, identical model/mode/options and a fresh output path.
The harness owns host, port and debug logging. It retains every request,
response, per-request queue time, process RSS and preprocessing-cache byte count;
retries require identical output, full prompt reuse and zero prefill. Add
`--turns 1 --kind 1080p --repeats 7` for a focused control. Also add
`--fresh-encoding` to change PNG metadata on each retry while preserving pixels,
tokens and continuation identity: this measures preprocessing misses without
GPU prefill. Add `--image /path/to/1920x1080.png` to check a supplied PNG,
including the digest cost of a larger encoded payload. The native
`qwen_vision_cache_test --capacity-probe` separately
checks the default byte ceiling with 22 resized 1080p images.

For real coding-agent regressions, run `pi_agent.py` against a local server with
`--base-url`, `--model`, `--pi /path/to/pi-0.87.0`, `--server-log`, and a fresh
`--output` directory. Repeat `--case` to select affected tasks;
`--case literal-protocol --passes 1` exercises a real write/read/verify loop
containing literal ChatML vocabulary spellings.
`--case wide-tool --passes 1` loads a fixture extension with a 12-field `todo`
schema and verifies two actual updates and their tool results, covering #641.
Both Chat and Responses require exactly the requested fields, including when
Pi omits `strict`; unrequested default values also fail the test.
It replays #368's five tasks, verifies the generated code independently, and
retains Pi sessions, HTTP/SSE and per-request timings. It executes generated
commands in disposable fixtures using isolated Pi configuration. Use `--passes 1`
for a focused check; the default five passes matches the reported debug workload.
`--conversation --context-file FILE` additionally tests retained long history.

For Claude Code sessions over `/v1/messages`, run `claude_code_agent.py` with
`--base-url`, `--model`, `--claude /path/to/claude`, `--server-log` and a fresh
`--output` directory outside any project that has a `CLAUDE.md` (the CLI would
read it). It runs the real CLI non-interactively with its `Read`, `Write`,
`Edit` and `Bash` tools allowed, an isolated home and configuration, and every
model alias mapped to `--model`, through the same recording proxy. The
`simple`, `tools`, `edit` and `literal-protocol` tasks match Pi's and are
verified the same way: files and generated code directly, the CLI's
stream-json transcript for tool use and framing leaks, and the server log for
completed requests and cache reuse on every later agent turn. Claude Code ends
each request with a `system` message whose copy differs in the next request,
so later turns reuse the prompt up to that message, not the whole previous
prompt.

For image tool results, explicitly select `--case image-read --passes 1` with
a vision-capable model. The task opens a fixture through Pi's real `read`
tool and checks both the returned image pixels and the model's color answer.
Run with `--api openai-responses` and `--api openai-completions` to check both
client transports; retain the wire requests to inspect the image placement.
This image task is excluded from the default text-task list.

For a conversation that **actually grows past 200K tokens through tool results**,
run `agent_long.py --agent pi|opencode --executable PATH --base-url URL
--model NAME --output DIR --min-context 201000 --complex-tools --stress-turns 20`
against a server at its supported context limit (262144 for Flash-Next).
For Pi Responses, add `--api openai-responses --server-log SERVER_LOG`.
It disables compaction and uses one session. The complex tools exercise nested
unions, references, arrays, nullable fields and literal XML/JSON in transactional
updates, with independent state/digest checks. Both Pi and OpenCode execute the
same tools. Every request checks framing, arguments and that cached tokens equal
the previous prompt plus generated tokens; transcripts
and phase timings are retained. No synthetic system-padding counts as growth.
If Pi omits a reasoning-only reply, the report identifies that history change
and verifies reuse through the measured pre-generation boundary instead.
Use `--resume PREVIOUS_OUTPUT` to continue either client's retained session,
including after a server restart. To test cancellation, add `--interrupt tool`
or `--interrupt thinking` to a resumed run. The harness sends SIGINT only after
observing that phase in a live stream and records the interruption separately.
Then resume that output directory without `--interrupt`. The harness preserves
the unfinished task and its files, and requires successful tool execution and
state/digest checks without repeating committed changes. An interrupted run
alone is not a pass. Resume prompts distinguish completed calls for this task
from earlier transactions; the checks still require the file read and catalog
query, even when the model could infer their contents from earlier tasks.
Use `--interrupt-after-tools 5` with `--complex-tools --interrupt tool` to
interrupt the receipt after the transaction has committed. Resuming must
preserve the committed revision and finish the receipt without another apply.

`opencode_agent.py` runs real opencode (`--opencode PATH`, default on `PATH`)
against a local server with `--base-url`, `--model` and a fresh `--output`.
Each task uses isolated opencode configuration and a small stdio MCP server
whose tools carry every schema family `tool-native-schemas` covers, so every
turn declares them beside opencode's own tools. It checks that framing never
reaches content or replayed history, that MCP arguments keep their JSON types,
that tasks complete, and that each next agent request reuses the previous one.

Cache checks use real assistant replies and run cold controls after the warm
history, so the controls cannot hide a missed checkpoint. `cache-edits` checks
latest-message edits, shortened tool results and rewinds. `cache-growth` checks
omitted, preserved and explicitly discarded reasoning, plus thinking off.
Unchanged retries in `cache-growth`, `cache-depth`, `long-context`, reasoning-separator,
tool-history, `tool-choice-cache`, schema edges, state edges, progress and metrics
must prefill nothing, unless the runner's server log shows that memory pressure
refused the retry copy; the retry may then prefill only the assistant opening
after the stable boundary. In agent histories the mutable suffix includes the
final user turn; `tool-history` bounds it with an independent count-tokens
request rather than extra slack, and `tool-choice-cache` does the same per case.
Generic capture failures do not qualify for this exception.
Run `nix develop -c python3 tests/functional/test_long_context.py` to check
that only a capacity refusal in the preceding request's log window permits
the framing suffix; lost context, changed output and unrelated refusals fail.
Run `nix develop -c python3 tests/functional/test_tool_choice.py` to check that
the tool-choice retry may prefill its final user turn only when the server
logged a capacity refusal during the continued request.
Component disk-spacing checks correlate drained publication logs with the
checkpoint IDs captured by their own requests, excluding delayed writes from
earlier suites even when their token counts match.
`cache` also checks `cache_persist: false` across the same restart: a flagged
prompt still reuses RAM within the first server and finds nothing on disk after
the restart, while an unflagged control prompt restores from disk.
`cache-rotation` visits four conversations and eight small side requests; use
`--sessions 1` to verify retention is independent of execution slots. It also
checks the startup RAM cap; byte/record pressure is covered by CPU tests.
`cache-bridge` needs RAM pressure: run it in its own invocation with a budget
that holds at most 16 of its conversation checkpoints, such as
`--cache-ram-bytes 2147483648` for Flash-Next at the default context.
Background requests fill the budget first; a larger budget fails as unqualified.
`cache-concurrency` sends each group at once. With `--sessions 2` or more,
requests sharing a long prefix must wait for one prefill and then prefill only
their own tail; groups sharing little or nothing must not wait. With
`--sessions 1` no request may wait.

`cache-compaction` measures a small tool result to size a larger append for the
loaded tokenizer. The measured history must reach 75–95% of the configured
context, and compaction must drop at least half that capacity. Run explicitly
with `--suite cache-compaction` and server `--context 32768 --sessions 1`.
It preserves the declared tools and system text, replaces all other turns with
a summary, checks reuse at or beyond a coherent system/tools checkpoint measured
by a short warm branch before the large append, then retries
and continues the compacted conversation. Cold controls run after every warm
request. The seed is a genuine model reply; tool calls/results and the summary
are deterministic client-authored fixtures. This covers compaction mechanics,
not a real client's summary generation or retention under RAM/disk pressure.
The [card 01 results](https://github.com/gufo-org/gufo/blob/0fb50ce436044a9687c78635e7afbc2bb65fc6f4/docs/cache-redesign/cards/01-functional-coverage.md#results)
record all scenario families.

Run `cache-transforms` with a roomy RAM budget in its own invocation. Its
retried prompts end with a user turn after a tool result, and Qwen templates
place the stable boundary before such a turn, so under pressure an unchanged
retry prefills that turn as well as the assistant opening. The suite therefore
checks zero-prefill retries without adding pressure.
`cache-pressure` instead runs explicitly with `--cache-ram-bytes 2147483648`,
`--context 32768`, and `--sessions 2` (also supports one session, with sequential
children). It verifies that background requests published at least twice the
configured budget before the measured histories. UI prompts embed actual chat
history, and volatile headers change the first system tokens. Warm histories
and all children finish before cold controls start.

`cache-messages-loop` streams actual model-authored `read_archive` calls and
replays their IDs/typed arguments with deterministic tool results. Compaction
is not performed in this loop. Its final prompt must exceed 10K tokens.
Messages streams expose token usage but not full server phase timings;
request TTFT and draft work are joined from the server log, while the buffered
Chat controls expose full phase timings. Every streamed call/result is checked
against the same uncached rendered prompt, after the entire warm loop.

Disk workloads use a separate runner so their restarts and publication gate
cannot affect other suites:

```sh
nix develop -c cmake --preset cpu-test
nix develop -c cmake --build --preset cpu-test --target cache_disk_faults
nix develop -c python3 tests/functional/cache_lifecycle.py \
  --output /tmp/cache-lifecycle --fault-library build/cpu-test/libcache_disk_faults.so -- \
  /path/to/production/gufo serve llm --model /path/to/model.gguf \
  --context 32768 --sessions 1 --think off --speculative off
```

Repeat `--case restart|tiered|oversized|crash|side-traffic` to select cases. `restart` models
llama-swap stopping and starting a server between turns. `tiered` first warms a
short RAM prefix after restart, then requests a history with a deeper published
disk checkpoint. `oversized` uses 1 MiB staging beneath an observed larger
checkpoint. `crash` uses the CMake-built, child-only preload helper to hold a
private-cache file at `fsync`, verifies queued bytes and the completed HTTP
request, then SIGKILLs that child. Restart may restore only previously published
boundaries. The helper is disarmed for initial publication and is covered by
CPU process tests. Every case owns an 8 GiB disk budget, checks free space and
deletes its cache on completion/failure. Reports and logs remain outside Git.
For the 100K+ case, use `--seed-lines 7300 --minimum-published-tokens 100000`
with context 133760, selecting `oversized` and `crash`. Actual prompt usage,
publication and disk restoration must meet that depth; line count alone is
not evidence. `--publication-timeout 300` allows the large checkpoint to finish
before the deliberate crash without changing request timing gates. The
oversized case waits for the deep publication before graceful shutdown and
still uses 1 MiB staging. Keep the same explicit RAM limit in both modes.
Use `--staging-bytes` to match the staging budget of a reported restart,
tiered or crash workload (default: 2 GiB). This value is recorded in the
report; the oversized case always keeps its 1 MiB staging allocation.
For checkpoints larger than committed RAM, use `--require-over-ram` with
`--case oversized` or `--case side-traffic`. For example, Flash-Next at context 262144 with
`--seed-lines 12500 --minimum-published-tokens 174000` and
`--cache-ram-bytes 4593364992` exercises a 175K seed and a 186K continuation.
The assertion compares the published payload with the server's actual
post-allocation RAM budget; a queued job alone does not qualify the case.
`side-traffic` keeps the system prompt at at most 256 background lines and
places the remaining seed in the user history. After publishing the deep append
and restarting, it alternates four short conversations sharing that system with
one further deep turn, for three rounds. Every deep turn must retain at least
the last published boundary; each new deep publication must advance before the
next round. Cold output controls run after all warm traffic. This covers the
short-peer/deep-history pattern reported in #542; the system-only oversized
fixture cannot establish that behavior.
Known cache-work failures exit nonzero and retain controls/evidence; they are
not skipped, marked as expected passes, or fixed in this test-only card.

Publication-wait regression #617 uses the same process-local fault library,
filtered to hold a manifest after its payload is written. It checks both an
expired recomputation budget and publication before that budget expires:

```sh
nix develop -c python3 tests/functional/publication_wait.py \
  --output /tmp/publication-wait --fault-library build/cpu-test/libcache_disk_faults.so -- \
  /path/to/production/gufo serve llm --model /path/to/flash-next.gguf \
  --mtp-model /path/to/mtp.gguf --speculative mtp --sessions 1 --context 65536
```

The runner uses a fresh 8 GiB disk tier and a 1 GiB RAM budget unless explicitly
set, requires an actual over-RAM publication and disk restore, and retains all
HTTP requests/responses and timings. It removes its own cache after each case.
Use `--case bound --expect cap` only for a matched pre-fix main timing control;
candidate correctness uses the default `bounded` expectation. The bound case
schedules release after 130 seconds and releases earlier if the waiter finishes;
the child-only helper has a longer safety timeout. The bound waiter re-prefills
from the deepest checkpoint it can restore. When RAM is tight, that can be a
shallow seed on disk, so the waiter must match the cold answer and reasoning
mode, not the full reasoning text. The retry must still match cold exactly. The
publication case waits for the scheduler's actual park before starting its
250 ms release timer, then checks the matching request/checkpoint release before
its deadline and a disk restore. These checks stay outside hosted CI and the
routine API suites.

PR #677's staging-reclamation regression reuses this runner with `--case reclaim`
before `--`. It defaults to a 256 MiB RAM cache, requires a retained checkpoint
to release RAM during the deep request, then verifies publication and restoration
of the exact held 50K+ token checkpoint. It also checks the loaded speculative
mode, actual draft work, fewer than 64 prefill tokens and output against a cold
control. A run that never reclaims RAM fails rather than passing on disk use
alone. For example:

```sh
nix develop -c python3 tests/functional/publication_wait.py \
  --case reclaim --output /tmp/publication-reclaim \
  --fault-library build/cpu-test/libcache_disk_faults.so -- \
  /path/to/production/gufo serve llm --model /path/to/flash-next.gguf \
  --mtp-model /path/to/mtp.gguf --speculative mtp --sessions 1 --context 65536
```

Unchanged retries must reproduce the complete output with zero prefill. After a
restart, disk restores may re-prefill less than one 2048-token disk step;
greedy and zero-prefill restores must still reproduce their output. Edited
histories must retain a useful earlier prefix and match their cold answer;
free-form reasoning may vary with prefill chunk shapes. Use the recorded
requests and phase timings to investigate failures, not a full model sweep.

Continuation report rows use `status: "passed"` for successful validation.
`exact` records whether the resumed and follow-up assistant messages both match
their reference hashes; `exact_required` records whether that equality is
required. A sampled disk restore with partial re-prefill can pass with
`exact: false`; greedy and zero-prefill restores still fail on a mismatch.

Every request checks its applicable response format, expected output and timings.
Missing measurements fail. `comparison.json` reports per-request prefill, decode,
queue, restore and wall times, plus server startup/restart. Missing cases,
changed output/token counts or unexpected prefill/cache work fail immediately.
Timing margins remain **both 5% and 10 ms**. One overrun is **inconclusive**, not
proof of regression. Exit codes: **0 pass, 1 fail, 2 inconclusive/unqualified**.

Use the code diff to identify affected paths. Investigate their timing flags;
rerun only affected histories, alternating main and PR. Keep unrelated timing
variance visible without expanding into another full matrix.
`--through-case long-context:long_cancel_replay` replays preceding selected
suites/cases and stops before the next request. Keep the original suite arguments
and server/cache settings. Disk-restore investigations use the `cache` suite.
Combine the original pair and focused follow-ups without discarding results:

```sh
python3 tests/functional/compare.py \
  --pair /tmp/main /tmp/pr --pair /tmp/main-repeat /tmp/pr-repeat \
  --output /tmp/timing-evidence.json
```

Add `--control /tmp/main-repeat /tmp/main-control` for a fresh unchanged-main
control with the same focused history.
Every request/phase is judged separately: all observed candidate times within
margin pass; repeated separation from stable main fails; overlapping or variable
timings stay inconclusive. Sample values and flag counts remain visible for
stall investigation. Faster requests never offset slower ones. Fix regressions;
inconclusive timings remain unqualified. Never widen margins to pass.

Reports and logs survive failures. These checks complement the standard speed
benchmark and numerical quality tests; they do not establish upstream model
parity. A seeded reply, drafted by DSpark or not, is the same alone and beside
other requests; `batch` checks that. API behavior and references are in
[server reference](../../docs/internal/server.md).

`embedding_images.py` checks typed text/image `/v1/embeddings` requests against
the official float32 image fixtures, including mixed batches, multiple images,
the Frigate trailing newline, base64 dimensions, concurrency, PNG/WebP decoding,
invalid image destinations and recovery. It requires Pillow and numpy and stays
outside `--suite all`:

```sh
nix develop -c python3 tests/functional/embedding_images.py \
  --base-url http://127.0.0.1:8080/v1 --output /tmp/image-embeddings.json
```

`embedding_audio.py` adds pinned official audio vectors, decoder/front-end
fixtures, multiple clips, interleaved text/images, ordering, concurrency,
Matryoshka/base64, expanded context bounds and server-observed cancellation.
`family_smoke.py embedding` includes a generated one-second WAV against its
independent official vector. Neither runner downloads recordings.

```sh
nix develop -c python3 tests/functional/embedding_audio.py \
  --base-url http://127.0.0.1:8080/v1 --server-log /path/to/server.log \
  --output /tmp/audio-embeddings.json
```

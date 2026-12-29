# Loom packages in Gufo

`src/models/loom` serves [loom-fun](https://huggingface.co/loom-fun) packages,
AMD Loom's compiled text models, through Gufo's ordinary `TextModelRunner`.
It started as the community
[loom-gufo-extension](https://github.com/loom-fun/loom-gufo-extension)
(release 0.3.6).

```
gufo serve llm --model loom-fun/<name>
 └─ Gufo server, scheduler, prefix cache, parsers   (unchanged)
     └─ loom_runner.cpp: TextModelRunner + cache::Adapter
         └─ loom_text_embed (embed/, C API over Loom's text model layer)
             └─ the package's chat program, tokenizer, kernels and drafter
```

## Who does what

| | Gufo | Loom |
|---|---|---|
| APIs, scheduling, which sessions step together | ✓ | |
| Prefix cache policy (component cache) | ✓ | checkpoints and images it stores |
| Chat rendering, tokenizer, output parsing | | package programs |
| Tool-call parsing | Qwen XML, Hermes, Gemma 4, Inkling 2, Mistral and GLM calls, as they stream | other formats, at the end of the response |
| Kernels: prefill chunks, packed decode epochs, drafted verify | | ✓ |
| KV memory | logs it | allocates and pages it |
| Sampling | with logits: grammars, logprobs, min-p, penalties | otherwise, on device |

Calls that use the model run under one mutex: epochs, prefill and snapshot
captures. A decode loop releases it and asks for it again at once, so the mutex
(`loom_lock.hpp`) is first come, first served: a thread that is waiting gets it
at the next release, after one hold of each thread ahead of it.
`std::recursive_mutex` promises no order, and there the decode loop usually won.

Preparing a request does not take it. Tokenizing uses only the package's
immutable tokenizer. Rendering runs the package's chat program, which shares one
VM process with the epoch functions; that process admits one call at a time but
is free while the device works. `loom_text_embed` therefore submits an epoch,
waits for the device and completes the epoch as three steps, and holds a lock of
its own (first come, first served too) for the first and last only. loom-serve
prepares requests beside an epoch in the same way. Preparing a request renders
up to three prompts (its own, the next turn's and the shared prefix's), each
under one hold. Renders queue among themselves, and each decode step or short
prompt pass lets one start, once its work is on the device: many arriving
requests slow decoding no more than one does. During a prompt pass of 1024
tokens or more, or with no epoch running, they follow each other freely.
Dropping a request takes the model's mutex only once its images were projected.

One Gufo session is one Loom row. Prefill runs in chunks of the package's
prefill capacity; there is no layered prefill.

Images are projected on the first prefill that needs them, and only those that
end after the rows a session already holds. A follow-up turn that restores its
earlier images therefore runs no image work.

A package with a drafter verifies proposals on the device. When a request's
output repeats an earlier stretch of its context (Gufo's prompt-lookup rules,
`speculative::PromptLookup`), the runner proposes the copied tokens instead of
the drafter's; Loom verifies them as it verifies its own, so output is
unchanged. Copied proposals count as drafts, with `lookup` as their subset.
Whether copies pay depends on the package (they speed up Qwen3.5's DFlash
drafter, not Qwen4's MTP drafter), so the runner copies only in epochs of
one row and measures: runs of copying and drafting epochs are compared by
output tokens per millisecond, and copies back off where they lose
(`CopyGate`).

`--speculative off` opens the package with a draft depth of zero, so Loom loads
no drafter and reserves no draft state. A package whose programs cannot run that
way opens with its drafter and decodes without it. An adaptive drafter may
propose fewer tokens than its depth, so draft statistics count the candidates
Loom reports for each row, not the depth.

Reasoning effort is translated to the levels a package declares
(`chat.reasoning_instructions` in `llm_config.json`): a level it lacks becomes
the next higher one it has, else its highest. A package with `"thinking":
"always"`, such as NemoChonk Nano, cannot turn thinking off; a request that
does gets its lowest level, as on Gufo's native engine.

Sampling defaults are the package's own: the `sampling` options of the served
preset in `model.json`, which Loom itself gives the package's chat program,
else `sampling_defaults` or `sampling` in `llm_config.json`. The runner
publishes `temperature`, `top_p` and `top_k` from them in its descriptor, so
server options and request fields override them as for every other model. Each
request then sends its resolved values, neutral ones included: a field left out
of a request takes the package's default, so `top_k: 0` (the whole vocabulary)
must be sent. Qwen's chat program refuses `top_p: 0`, so it's sent as the
smallest value it accepts, which also keeps only the most likely token.

`min_p` is published and sent the same way when the served preset's options
name it, as NemoChonk Nano's do (0.005): that package samples it on the device.
A chat program without it ignores it without an error, so a request that
succeeds proves nothing. Where the preset doesn't name it, `min_p` needs logits,
or a request that sets it is refused, even if the package's sampler has it.

Four limits:

- Default penalties aren't published, because Gufo doesn't send them. The
  package's sampler still applies its own, and the load log says so.
- The defaults are the same with thinking off. Qwen's chat program switches to
  temperature 0.7 and top-p 0.8 when a request turns thinking off, for the
  fields the request leaves out. The body that binds a row's sampling names no
  thinking mode and always sets them, so that switch never applies. `model.json`
  and `llm_config.json` don't state these values; the sampling record
  `loom_text_embed_chat_prepare` returns for such a request holds them, but Gufo
  doesn't read it.
- `gufo prompt` and `gufo chat` don't use a runner's defaults, so they stay
  greedy unless `--temperature` is given.
- Without a seed, the package draws one from its own request counter, so the
  first requests after two restarts can sample the same text.

## Install and load

- **Install.** `gufo model install loom-fun/<name>` resolves the package
  (`loom_source.hpp`, `src/ext/extension_manager/src/model/source.rs`). It
  installs the package revision tagged for this runtime's SDK, `v<sdk>`,
  falling back to the default branch. It also installs every Hugging Face
  origin the card's parameter files come from, at the revision the card
  pins. Every file is checked against the Hub's size and SHA-256.
- **Preset.** Chosen from the first AMD GPU, which libamdf reports the same
  way on Linux and Windows (`loom_text_embed_query_gpu`):

  | GPU | Preset |
  |---|---|
  | gfx1151 | `chat` |
  | gfx1150, gfx1152 | `chat-<target>`, else `chat` |
  | gfx1201 with 24 GB or more | `chat-r9700` |
  | other gfx1201 | `chat-16gb` |
  | anything else | `chat`, with a warning |

- **Logits.** A package that declares `llm.logits` opens with them, and
  reopens without them if its state can't return rows.
- **Parameter files.** A file missing at its card path is looked up by
  origin, at the origin's repository path in the model directory, where
  `gufo model install` puts it (`Locate`, `loom_package.hpp`). Loom then opens a
  private directory of links, `$TMPDIR/gufo_loom_<pid>_*`, shaped like the
  one loom-fetch writes. Missing files are an error that names each one.
- **SDK releases.** Gufo is built for one Loom SDK, pinned in
  `runtime.cmake` and `.devops/nix/hrx/loom-runtime.nix`. A package built for
  another SDK series is refused at install and at load. A new SDK release
  means a new Gufo release, followed by `gufo model update`.

## Memory

All sessions share one KV pool, which Loom allocates and pages. A request
reserves the pages its prompt and output reach. When the pool is short, the
runner releases the oldest prefix-cache checkpoints and tries again.

The pool holds `--sessions` full contexts (`--context`, the package's own by
default), so every session can reach its context at once. It is fixed and
committed at load, except with `--cache-disk`, whose checkpoint images need
elastic backing: device memory then grows as sessions fill the pool.

With `--cache-disk`, checkpoints are images, copies of a session's pages in
the RAM and disk cache. They move between the cache and device pages a piece at
a time, so the host holds no image beyond the RAM cache. A restore frees the
session's pages first, because the pool has no room for both.

At load the runner logs the device memory, the KV pool's share of it and the
tokens the pool holds (`loom_text_embed_memory`). Its resource claim splits
that memory: each session claims an equal share of the KV pool, and the rest
counts as resident weights. Gufo's state ledger does not see the pool's pages,
which Loom pages itself; without `--cache-disk`, the prefix cache's checkpoints
share them.

## Runtime

`loom_api.hpp` loads `libloom_text_embed.so` (`loom_text_embed.dll` on
Windows) when the first package opens, so Gufo runs without it otherwise.

- **No ROCm.** Loom drives the GPU through libamdf, using KFD on Linux and
  WDDM on Windows.
- **One GPU runtime per process.** The provider sets `serving.hip: false`,
  so `serve` makes no HIP call; libamdf and ROCr can't share a process on
  Linux.
- **Build.** `runtime.cmake` uses a `loom-text-embed` pkg-config module when
  one exists (Nix: `.#loom-runtime`). Otherwise it builds the pinned
  hrx-system release with `ExternalProject`.
- **Two halves.** `upstream/` builds the hrx-system libraries (3600 steps) and
  exports them with their headers and link order; `embed/` compiles the shim
  against that export. Changing `embed/` rebuilds the shim only. A new library
  the shim links goes into `upstream/loom_upstream.cmake`.
  `-DGUFO_LOOM_UPSTREAM=<export>` reuses an export.
- **Install location.** The library goes to `<prefix>/lib/gufo` on Linux, or
  beside `gufo.exe` on Windows.

## Limits

- JSON schemas, required or named tools, logprobs, min-p and penalties need a
  package built with logits. Without them, a request that asks for one gets a
  400 that names it (`UnsupportedReason`). Defaults the server was started with
  are not refused: the log says once per load that they are ignored.
- A reasoning budget gets a 400 when the package reasons and its
  end-of-reasoning marker is unknown (the load log says so). There,
  `--reasoning-budget` is ignored with a log line.
- `preserve_thinking` goes to the package's chat program. A program without that
  switch ignores it, as NemoChonk Nano's does, which always keeps the reasoning.
- `"strict": true` on a tool the model may choose to call also needs logits, but
  isn't refused: many clients always send it. Its arguments are unconstrained.
- Without a grammar (`EnforcesToolArguments`), and always for GLM calls, whose
  grammar can't enforce every schema, Gufo's parsers keep an argument that fits
  none of its declared types: JSON as written, other text as a string. A number
  outside the range of a double, such as `1e400`, also becomes a string. Text
  that isn't JSON where the call's own syntax needs it (Hermes, Gemma 4,
  Inkling 2, Mistral) still loses the call, as do `1e400` in a Hermes call, an
  argument given twice with different values and, after an unclosed backtick
  quote, a Qwen call that doesn't fit its schema.
- Greedy output can differ from loom-serve at near-ties, because Loom's
  results depend on batch shape.
- Containers need `--security-opt seccomp=unconfined`.
- On Windows without Developer Mode, the private directory uses hard links,
  so `TMP` must be on the model's drive.

## Tests and results

- **Unit tests, no GPU needed.**
  - `tests/package_test.cpp`: install, presets, files.
  - `tests/runner_logits_test.cpp`: the logits path, against a fake embed
    library.
  - `tests/tool_scan_tests.hpp`: the tool-call scanners, in the same binary.
- **Measured on hardware.**
  - [BENCHMARKS.md](BENCHMARKS.md): throughput.
  - [QUALITY.md](QUALITY.md): per-package conformance.
  - [EXPERIMENTS.md](EXPERIMENTS.md): experiments.

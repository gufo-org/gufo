# Models: new models and features inside a model

This covers `src/models/<m>/`, `src/families/`, `tests/families/`,
`docs/models/`, `docs/internal/models/<m>/` and speculative decoding or
drafters. Model PRs are usually paired with [kernel-perf](kernel-perf.md);
read both. Gufo supports a limited set of models and quants. Adding a model
or quant is a maintainer decision, so confirm the PR is wanted before a deep
review (#1527).

## New model

### Check in the diff

- **Self-contained.**
  - Model code, tests, tools and numerical contracts stay with the model
    (`src/AGENTS.md`). It loads through the extension API.
  - Edits to the CLI, the server or core enums need a reason. Generic
    hooks go through the extension API instead (#1340).
  - Refactoring other models into shared code is not part of adding one
    (#1340).
- **Pins.**
  - Entries go in `extensions.lock` and the model lock, with Hugging Face
    revisions pinned by SHA.
  - Check that every pin still resolves, since upstream repos rewrite history
    (#1614).
- **Vendored code.** `vendored_paths` lists only files actually derived from
  llama.cpp or another project, so everything else stays under clang-format
  (#1640).
- **Fixtures.** Tests reach goldens through `gufo::testing::SourcePath` or the
  bundled goldens directory, never an absolute build path. Devlab runs a
  relocated bundle (#1548, #1640).
- **Bounded memory.** Per-request state has a cap. The reranker's K/V grew
  from 1.6 to 13.9 GiB on 1,000 documents until `max_kv_slots` was added
  (#1548). The model also fits the host budget beside the cache defaults.
- **Supported types.** Unsupported tensor types and quants are rejected
  explicitly. The probe ignores unused appended layers (#1041, #1527).
- **Grammar paths.** Under grammar constraints, tool calls and structured
  output must not block the thinking-start token, which produced empty
  answers (#1340, #1347).
- **Prefill.** Chunked prefill and restored prefix plus tail must equal one
  full prefill (#1340).
- **Scope.** Remove unrelated commits (#759).

### Evidence

- **Docs.**
  - `docs/internal/models/<m>/`: `README.md`, `BENCHMARKS.md`,
    `QUALITY.md` and `EXPERIMENTS.md`, plus `ROCM.md` and `artifacts/` when
    relevant.
  - The public page `docs/models/<m>.md` and its row in
    `docs/models/README.md` (#1614, #1640).
- **Independent reference.** Compare against the reference implementation in
  FP32, for example sentence-transformers cosine for embeddings (#700) or
  transformers goldens for the reranker (#1548). Never compare only against
  gufo itself.
- **Throughput.** Follow `.agents/skills/benchmark-model/SKILL.md`: measure
  over HTTP against the reference project, alternating order.
- **Speculative modes.** Greedy MTP or draft output equals AR output at
  several prompt depths (#1614).
- **Functional profile.** Add the model to the functional profiles (tools,
  cache, cache-depth, long-context) and run them. Report which failures also
  happen on main (#1640, #1712).
- **Tests.** `ctest -L <model>` passes on gfx1151. Windows and the current ROCm
  are checked when the model ships there (#1246, #1410).

## Feature in an existing model

### Check in the diff

- **Every consumer.** A shared kernel, template or context struct may have a
  second copy elsewhere. Qwen4 had its own `QwenImageContext` without the
  override (#1610). Template changes must leave other families' prompts and
  cache reuse alone (#449).
- **Drafter state.**
  - Seeded sampled replay and draft-state save and restore must survive a
    session restore (#603).
  - EOS inside batched drafts is handled exactly as in serial decode (#668).
  - The cache key carries the drafter fingerprint (#1660).
- **Accuracy trade-offs are opt-in.** For example `--enable-yarn` (#350). With
  the feature off, logits must be byte-identical to main.
- **No switches.** Use CLI options or defaults, never env vars (#198, #616).
- **Extension API.** Changes are additive, with a change record (#784, #963).

### Evidence

- **A/B against main** when the PR claims speed or the feature, when on,
  adds work to prefill or decode (#1538: adapted decode slower after a stock
  request). With the feature off, Devlab's timing arms cover it. Matched
  builds and toolchain, one alternating round, per-request timings. Include
  short requests and TTFT, not only aggregate throughput (#445, #613, #961).
- **Speculative corpus.** Greedy output is byte-identical to main. Run
  `docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json` (or the
  model's own corpus) for MTP and DFlash2 on prose, code, JSON and repetitive
  text (#1550, #1660).
- **Accuracy changes.** Perplexity or KL with a confidence interval, and task
  accuracy with paired statistics (#350).
- **Docs.** Update `BENCHMARKS.md`, `QUALITY.md` and the `EXPERIMENTS.md`
  row. When resolving conflicts in the `EXPERIMENTS.md` table, keep both rows
  (#779, #1705).
- **New behavior** gets a functional test, in the release tier when it is
  expensive (#773).

## Common rejections

- Core edits that should have been extension API changes (#1340).
- Stale or missing pins (#1614).
- Slower short requests or TTFT behind a faster aggregate (#445, #613).
- Bundled unrelated changes (#759).
- Env switches instead of options or defaults (#198, #616).

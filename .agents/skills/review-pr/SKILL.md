---
name: review-pr
description: Review a Gufo pull request as a maintainer. Triage it into categories (model, serving, kernel-perf, cache, rust-port, ext-api, platform, formats, infra), claim it, rebase it on main, validate its claims on gfx1151, push fixes to the branch, then approve with evidence, label it and enable auto-merge. Use when asked to review, validate or "take" a PR.
metadata:
  origin: gufo
---

# Review a pull request

This skill encodes how maintainers reviewed the ~900 merged Gufo PRs. Read the repository's
`AGENTS.md` first, unless it is already in context as the project
instructions. This skill does not repeat its rules on testing, timing,
ext-api, Windows layout or commits; it applies them.

## Default flow

Run these in order unless the request says otherwise. "Validate" or "check
this PR" alone means steps 1-6 and a report, with no approval or merge.
Log each step to the [cost report](#cost-report) as you go: start it before
reading the PR, record the triage, and switch the phase whenever your
activity changes.

1. **Read and triage.**
   - Run `gh pr view <n> -R gufo-org/gufo --json
     title,author,body,labels,files,commits,headRefOid,headRepository,headRepositoryOwner,headRefName,isCrossRepository,maintainerCanModify,mergeable,reviews,comments`.
     `-R` is needed outside a git directory, for example in a jj workspace.
   - Read the linked issue, the earlier review rounds and the **Review guide**
     comment (`.github/workflows/review-guide.yml`). That comment holds the
     risk ranking, the blast radius and the checks from
     `tools/ci/review-risk.py` and `tools/ci/review-checks.json`.
   - A first-time fork contributor's workflows wait in `action_required`, so
     there is no comment yet. Generate the guide locally with
     `python3 tools/ci/review-risk.py --base <main> --head <sha>`.
   - [Check for overlap](#overlap-check) with other open PRs. If another
     maintainer is already on it, ask before continuing.
   - Then [triage](#triage) the PR and pass the [scope gate](#scope-gate).
2. **Read the category files** that triage selected, before touching code.
   Each file has a "Check in the diff" list and an "Evidence" list. Skip the
   sections that do not apply; for example, model.md has separate sections
   for new models and for features in an existing model. An Evidence item that
   CI or Devlab already runs on the head is delegated, not repeated (see
   [What CI and Devlab cover](#what-ci-and-devlab-cover)).
3. **Claim.**
   - Post `I'm reviewing this PR (<categories>, <depth>).`
   - Run `gh pr edit <n> --add-reviewer <login> --add-assignee <login>`, where
     `<login>` is the authenticated account (`gh api user -q .login`).
   - If the PR is your own, skip the reviewer request: GitHub refuses
     self-review and self-approval. In that case the final step is a comment,
     not an approval.
4. **Rebase on main and push.** See [Workspace and push](#workspace-and-push).
   Fix the title in the same pass when it:
   - is not a Conventional Commit;
   - names the wrong scope after code moved;
   - misses `!` for a CLI/HTTP/flake break (`tools/ci/check-pr-title.py`).
5. **Validate the claims.** Treat every number, "no behavior change",
   "bit-exact" and "fixes #N" in the description as a claim to check (see
   [Validation](#validation)). Read the whole diff line by line against the
   [shared checklist](#shared-checklist) and the category files. Produce the
   evidence those files list.
6. **Fix and push.** Fix real problems yourself on the branch, one focused
   commit per fix, following the commit rules in `AGENTS.md`.
   - **Fixes:** bugs, missing bounds, broken contracts, incomplete change
     records, missing tests.
   - **Decisions:** trade-offs the author argued for, changed defaults,
     dropped features. These go to the user, not into a fix commit.
   - If the branch cannot be pushed, leave the fix as a `suggestion` block or
     a branch to cherry-pick.
   - Run `check-format.py` on a checkout of the exact commit you push, not on
     a working copy that holds extra local changes.
7. **Close the review** with one of three [outcomes](#outcomes). Do not wait
   for CI or Devlab: auto-merge waits on the required checks, and a failure
   that arrives later is a new task. Cite a check only if it has already
   finished on the head you reviewed. Append the cost report to the review
   body.
8. **Clean up.** Remove temporary workspaces, worktrees, refs and `/tmp`
   leftovers from aborted tests.

### Time budget

Active work, not counting waits the request asked for: light 20 minutes,
standard 1 hour, deep 3 hours. On reaching the budget, stop and report what
is verified, what is left and what each remaining step could find; continue
only after the user (or the orchestrating agent) agrees. Blocking findings
come mostly from reading the diff, reverted-fix tests, removed gates,
targeted tests and reviewer passes; spend the budget there first.

### Outcomes

- **Approve.** Nothing blocking or should-fix remains, and every claim is
  verified or marked unverified with your reason.
  1. Fix change-record problems (`include/gufo/ext/changes/`) on the branch
     first, because records are immutable after merge.
  2. If the PR's runs are `action_required`, approve the runs created by your
     push (look up their IDs after pushing), with
     `gh api -X POST repos/gufo-org/gufo/actions/runs/<id>/approve`. Only do
     this after reading every change to `.github/`, `tools/ci/`, the test
     harness and build scripts: approving runs the fork's code on Devlab's
     self-hosted runners. Without approved runs, auto-merge waits forever on
     `devlab/functional`.
  3. Run `gh pr review <n> --approve --body-file review.md`.
  4. Run `gh pr edit <n> --add-label waiting-ci-to-prod --add-label devlab`,
     plus `ext-api` when the PR touches the promised extension surface.
  5. Run `gh pr merge <n> --auto --squash`.
  6. Confirm with `gh pr view <n> --json reviewDecision,labels,autoMergeRequest`,
     then stop. Do not watch the checks.
- **Comment.** You fixed and pushed the blockers, but a should-fix item stays
  with the author, a decision belongs to the user, or a performance or quality
  claim is unverified.
  - Post `gh pr review <n> --comment --body-file review.md`.
  - Add `ext-api` if it applies. Leave out the CI labels and auto-merge.
- **Request changes.** A blocker remains that you cannot or should not fix
  yourself. Post `gh pr review <n> --request-changes`.

The review body is the report of the whole review, in the shape of
[Writing the review](#writing-the-review). It goes on the PR whatever the
outcome, once every fix is pushed. On your own PR, where GitHub refuses a review, post it
as a comment. When the scope gate stopped the review, nothing goes on the PR
until the user decides. Always report back to the user as well. Product or
design decisions go to the user
before you push: dropping a feature, changing a default, a numerical
trade-off, or accepting a regression.

## Workspace and push

Never touch the user's checkout. Use jj when it is available (`jj version`),
otherwise Git, as `AGENTS.md` says. The steps are the same; only the commands
differ.

| Step | jj | Git |
| --- | --- | --- |
| Fetch | `jj git fetch`, run inside the review workspace, or elsewhere with `--ignore-working-copy` | `git fetch origin` |
| Create the workspace | `jj workspace add <dir> -r main@origin` | `git worktree add --detach <dir> origin/main` |
| Bring in the PR | fetch the fork branch (below), then `jj duplicate <head> --onto main@origin` | `git fetch origin pull/<n>/head:refs/pr/<n>`, then in the worktree `git switch -c review/pr<n> refs/pr/<n>` and `git rebase origin/main` |
| Work on the PR | `jj new <duplicated head>`, or the workspace still builds main | the worktree is on the rebased branch |
| Remove | `jj workspace forget` and delete the directory | `git worktree remove` |

Notes on the jj path:

- jj does not import `pull/<n>/head`. Fetch the fork branch as a remote branch
  instead: `git fetch https://github.com/<owner>/<repo>.git
  <branch>:refs/remotes/<owner>/<branch>`. Run `jj git import` if the repo is
  not colocated.
- Fork commits arrive as immutable remote bookmarks, which is why the PR is
  duplicated rather than rebased.
- A fetch in the main checkout rebases its working copy when a bookmark under
  it was deleted upstream. That is why the fetch runs in the review workspace.

`gh` infers the repository from a git directory. Pass `-R gufo-org/gufo`
whenever you run it elsewhere, for example inside a jj workspace that is not
colocated.

- **History.** Keep the author's commits and authorship. If replaying commit
  by commit conflicts but a merge with main is clean, squash to one commit
  and say so.
- **Main control.** Give the main control build its own workspace or
  worktree at the same main commit. Both legs use one toolchain and build
  environment. With Nix, pin the dev shell to the main revision
  (`nix develop 'git+file://<repo>?rev=<main sha>'`); a plain `nix develop`
  in a directory that is not a git checkout copies the whole tree, build
  directories included, into the store. Without Nix, use the same installed
  compilers and dependencies for both legs.
- **Push.**
  - Use `--force-with-lease=refs/heads/<branch>:<old-sha>`, where the old sha
    is `headRefOid`.
  - For a fork, push to the fork's URL:
    `git push --force-with-lease=refs/heads/<branch>:<old-sha>
    https://github.com/<owner>/<repo>.git "<sha>:refs/heads/<branch>"`.
    Quote the refspec; some shells treat `:` after a variable specially.
  - Whether you may push is `maintainerCanModify`. The fork's own
    `.permissions.push` reads `false` for maintainers and does not apply to PR
    branches.
  - For a fork of a fork, or on a 403, use `gh pr update-branch <n> --rebase`.
  - Pushes that touch `.github/workflows/` need SSH or the `workflow` token
    scope.

## Triage

Give the PR one or more categories, then read `categories/<name>.md` for each
one. Of the merged PRs, about half had one category and most of the rest had
two. Common pairs are kernel-perf + model, serving + rust-port, and
serving + cache.

A category counts when it holds roughly 15% or more of the changed lines.
Leave out `CMakeLists.txt`, READMEs, `AGENTS.md` and release files. Count
test lines toward the category of the code they test.

| Category | Paths (current layout) | Title hints | Share of merged PRs |
| --- | --- | --- | ---: |
| [model](categories/model.md) | `src/models/`, `src/families/`, `tests/families/`, `docs/models/`, `docs/internal/models/`, `src/runtime/speculative/` | `feat(<model>)`, drafters | 36% |
| [serving](categories/serving.md) | `src/protocol/`, `src/serving/`, `src/cli/serve`, `src/runtime/constraint/`, `src/runtime/sampling/`, tool and template parsing, `docs/server/` | `serve`, `server`, `tools`, `json`, `cli` | 35% |
| [kernel-perf](categories/kernel-perf.md) | `*.hip`, `src/runtime/{hip,quant,sched}/`, kernels and executors inside models, `tools/{bench,prof}/` | `perf(...)` | 23% |
| [infra](categories/infra.md) | `.github/`, `tools/ci/`, the `tests/functional/` harness, `cmake/`, `flake.*`, `src/cli/dispatch/src/bench*.rs`, `tools/gufo/`, docs only | `ci`, `build`, `test`, `bench`, `docs` | 18% |
| [cache](categories/cache.md) | `src/runtime/{cache,mem}/`, `src/serving/text/component_text_cache.*`, cache tests, `docs/internal/cache.md`, checkpoints, continuation adapters | `cache`, `mem` | 18% |
| [rust-port](categories/rust-port.md) | `*.rs`, `Cargo.*`, `src/platform/ffi/rust_bundle/` | `refactor(...)` into Rust | 8% |
| [ext-api](categories/ext-api.md) | `include/gufo/ext/`, `src/ext/`, `tests/extensions/`, `extensions.lock` | `ext`, `extensions` | 8% |
| [platform](categories/platform.md) | `src/platform/{os,npu}/`, `*_windows.*`, Windows workflows, ROCm/toolchain inputs | `windows`, `npu`, `hip` | 5% |
| [formats](categories/formats.md) | `src/formats/` (gguf, safetensors, tokenizer, image and audio decoders, json) | `gguf`, `json`, `png`, `audio` | 4% |

Rules beyond the table:

- **ext-api applies by rule, not by share.** Any change to the promised
  surface reads `categories/ext-api.md`, but ext-api does not count toward
  the depth rule below.
- **Read cache.md by effect.** Read it whenever a change decides when
  checkpoints or snapshots are captured, restored or retained, even when no
  cache path changed. Scheduler and serving changes often do.
- **Kernel files inside a model** count as model, but read kernel-perf.md for
  its A/B and precision rules whenever the PR claims speed.
- **No category.** A PR that matches none (about 2%, mostly small CLI or bench
  fixes) gets the shared checklist only.
- **Paths move over time** (for example the split of the old `src/core`), so trust what
  the files do over this table. If the diff touches a new area, say so in the
  review.

Size the effort by risk. Line counts mean the whole PR, without tests.

- **Light:** docs, CI-only changes, or under ~100 lines in one category with
  low Review-guide risk. Read the diff; CI runs the gates. Still remove each
  new gate and run the negative controls; skip the extra runs (A/B,
  functional suites).
- **Standard:** the default flow with the category evidence.
- **Deep:** use [deep mode](#deep-mode) for any of:
  - high Review-guide risk;
  - more than ~300 lines that touch cache code;
  - more than ~500 lines that touch concurrency (threads, locks, the
    scheduler, request grouping) or kernels;
  - three or more categories;
  - any `!` title.

State the categories and the depth in the claim comment, for example
`I'm reviewing this PR (cache + serving, deep).`

### Overlap check

List the open PRs and intersect their file lists with this one:

```sh
gh pr list -R gufo-org/gufo --state open --limit 200 --json number,title,files \
  --jq '.[] | select([.files[].path] | any(. == "<path>")) | "\(.number) \(.title)"'
```

Then check what file lists miss:

- **Claims on shared identifiers.** Grep the candidates' diffs
  (`gh pr diff <m>`) for C ABI operation numbers (`GUFO_CHAT_OP_* = N`), new
  struct fields and `include/gufo/ext/changes/` record names.
- **Semantic overlap.** Look for features in flight that the new path must
  respect, e.g. per-request LoRA adapters against a new shared batch path,
  or a session-retention PR against a new capture switch.

Say which PR should own each overlap, and which one renumbers or adapts.

### Scope gate

Before claiming, ask whether Gufo wants the change at all. Stop and ask the
user when the PR adds something users or extension authors will depend on, and
no maintainer has endorsed it yet:

- **New surface:** a CLI option, request field, endpoint, response field or
  environment variable.
- **Extension hooks:** an addition to the extension API, including hooks
  behind the no-promise `families/` and `experimental/` headers when an
  out-of-tree extension will depend on them.
- **New pieces:** a new model, quant, dependency, crate or subsystem.
- **Changed behavior:** a changed default or a removed feature, including
  behavior that changes without any switch, such as a new wait or a skipped
  snapshot.

What counts as endorsement:

- A maintainer opened or approved the linked issue, or agreed in the PR or a
  discussion, or the user said so in the request.
- A contributor's own rationale in the PR is not endorsement.
- Bug fixes, performance work without new switches or behavior changes,
  refactors, tests and docs pass the gate.

When it stops, post nothing on the PR and hand the user a short brief:

- what the PR adds and who asked for it;
- the overlap with existing options and open PRs;
- the alternatives: an automatic default instead of a switch (see `AGENTS.md`
  on defaults and canonical options), extending an existing option, or an
  extension instead of core;
- the maintenance cost: surface area, test matrix and docs;
- your recommendation.

The brief is preliminary: if the code review later finds something that
changes it, update the brief and tell the user. Continue only after the user
decides. An agent working for another agent returns the brief to it instead
of continuing.

### Deep mode

When asked for a deep review, or after a large fix round:

- Run three independent review passes on the rebased head. Use separate
  reviewer agents when your tool supports them, started in the background
  before your own validation so they run alongside it; otherwise run three
  passes yourself, each starting again from the diff and these files rather
  than from your earlier notes. Give each pass the PR number, the diff range,
  this file and the selected category files, but not your own conclusions.
- Fix what they confirm, push, and run one more round on the fixed head.
  Run a third round only if the second still found a blocker. Report each
  round.
- When a contributor answers an earlier review, the next round re-lists only
  the points still open, keeping their original numbers.

## Validation

Measure only what the diff can affect, and only what CI and Devlab do not
already check on the head.

### What CI and Devlab cover

Every PR head gets these, and auto-merge waits on the required ones:

- **Hosted:** `nix flake check` (format, docs, layout, ext-api, the CPU CTest
  selection), the Linux package and checked builds, the GPU test compile,
  Windows package, CPU checks and extension contracts, and the PR title check.
- **Devlab** (`devlab/functional`, advisory): the GPU CTest labels and
  functional suites that `tests/functional/devlab_plan.py` selects for the
  changed files, on each affected model's representative, plus paired
  main/candidate timing arms that flag a phase more than 5% and 10 ms slower
  in every repeat. Run `python3 tests/functional/devlab_plan.py --repo . --base
  <main> --head <sha> --output plan.json` (seconds, no GPU) to see which
  models, suites, `deferred`/`release_only` groups and CTest labels it will
  run.

Do not repeat these locally. Run locally only the tests of code you change,
the new tests with the fix reverted, removed-gate checks, `check-format.py`
on your own fix commits, and checks for paths the plan does not reach. When
correctness rests on Devlab, say so in the review.

### When to use the GPU

Run model or GPU work only when at least one applies, and only for that item:

- the PR claims a speed, memory or quality change (Devlab timing only flags
  slowdowns and cannot confirm a gain);
- the path is outside Devlab: TP pairs, NPU designs, a model or mode missing
  from the plan, or a fork PR whose runs you will not approve;
- request grouping, batching or scheduling changes (see below);
- new device, pinned or GTT memory: measure it once at the PR's worst
  setting (#1808);
- kernel numerics change: compare against an oracle and main (#1781); a
  functional suite cannot see a precision loss.

Otherwise do not load a model. Never re-measure a Devlab timing flag yourself:
its confirmation pairs already decide it.

- **Boundary smoke first.** Before any sweep, send one request at each size
  the code branches on (chunk, page, 1,024-token prefill, rank caps). In
  #1996 a 15-hour sweep found what one long prompt would have.
- **One A/B round.** One alternating round (main, PR, PR, main) on the shape
  the claim names. Add a round only when the first is within noise and the
  claim matters; otherwise mark it inconclusive and use the Comment outcome.
  Do not add a second shape unless it takes a different code path.
- **Flake fixes.** Make the failure deterministic (fault injection such as an
  `strace` delay, `taskset`, a disk writer) and show one before and after;
  no stress matrices (#2308).
- **Re-reviews and stacks.** A re-review covers the diff since the last
  reviewed head and the open points. Reuse earlier evidence when the paths it
  covered did not change. In a stack, measure once at the top and do not wait
  for lower PRs to merge.

### Running checks

- **Pick targets.** Use `tests/functional/impact.py --repo . --base main
  --head <sha>` and the Review guide. The guide lists every component that
  includes a touched file; build only the test binaries whose code paths the
  diff reaches.
- **Find build targets.** Some CTest names are aliases. Find the real target
  with `ctest --preset <preset> -N -V -R '^<name>(\.|$)' | grep 'Test command'`.
- **Smoke-test harnesses first.** Before a long GPU run, send one request
  through every harness you wrote: check served model names, prompt lengths
  and token caps. Wrap servers in try/finally so an aborted run leaves no
  model loaded.

**No GPU, no model, or not the PR's quant on the host.** Check the hardware
and what is installed first (`gufo` model directories and the model lock).
Measure on the quant you have and say which one. A GPU item from
[When to use the GPU](#when-to-use-the-gpu) that cannot run anywhere is
unverified: say so and close with the Comment outcome.

The checks:

- **Bug fixes and new gates.**
  - Reproduce the bug on main, then show it gone on the PR.
  - The new test must fail with the fix reverted; a test that cannot fail does
    not count.
  - For a PR that adds flags or gates, remove each gate in turn and show a
    test fails. Overlapping gates can mask each other, and short fixtures can
    skip the path a gate guards.
  - Fixture gaps that hid bugs before: periodic data that also passes wrong
    offsets, and an assertion placed where it no longer runs.
  - A finding from code reading may stand without a reproducer when the test
    fakes cannot reach the path. Timebox the attempt (about 15 minutes), then
    label it "from reading the code".
- **Exactness and performance claims.** The method depends on the category:
  kernel-perf.md has the precision gate and the A/B protocol, and cache.md and
  serving.md add per-request timing. Whatever the category:
  - Compare against main at stated SHAs, with release builds and the same
    toolchain.
  - Alternate the order between legs and show every leg.
  - Never accept a lowered quality gate; find the root cause (#1216).
  - If a gain does not reproduce, say so and judge the PR on safety.
  - Check that a reference is fair. A reference with different split points,
    chunking or batching can differ for reasons unrelated to the PR. Match the
    boundaries before calling a difference a bug or noise.
- **Request grouping.** For any change to how requests are batched, grouped or
  scheduled:
  - Send the same prompts serially and concurrently through `serve`, on main
    and on the PR, and compare the greedy output.
  - Model-level probes are not enough: in #1776 they passed while end-to-end
    greedy output diverged.
  - Start a cold server for each phase. A warm prompt cache serves the
    repeated prompts from cache, so the concurrent phase never runs the
    grouped pass it is meant to check (#1776).
- **Functional suites.**
  - Devlab runs the suites its plan selects; do not run them locally.
  - Run a suite yourself only for a model, mode or concurrency the plan does
    not reach, or when your own fix changes that path; confirm drafts ran.
  - For agent-loop or tool-call changes, run a short smoke test with
    `tests/functional/pi_agent.py` and read the tool results. It needs the
    `pi` agent installed; if it is missing, say so under "Not run".
- **Repository gates.** Hosted CI runs all of them on every head; run one
  locally only on your own fix commits, or to reproduce a CI failure. They
  need no GPU:
  - `check-format.py`, `check-source-layout.py`, `check-docs.py`;
  - `check-extension-api.py`, with `--write` after header changes;
  - `check-rust-workspace.py`, `check-rust-abi.py`;
  - `cargo clippy --all-targets -D warnings`, `cargo fmt --check`;
  - `ctest --preset cpu-ci` for the CPU suite.
- **Sanitizers.** `cpu-sanitizer` is ASan and UBSan. There is no TSan preset.
  For lock or thread changes, configure TSan by hand
  (`-DCMAKE_CXX_FLAGS=-fsanitize=thread`) or say it was not run.
- **Host safety.** A large model can fill most of the host's memory.
  - Run only one model-loading process at a time. Check for a running `gufo`
    process and free memory first.
  - Cap the memory and process count of experiments with what the OS offers,
    for example `systemd-run --user --scope -p MemoryMax=…` on Linux.
  - Never start a build, or a dev-shell setup that may build, beside a loaded
    model.
- **CI failures** that have already finished when you start or before you
  post. Do not wait for pending checks.
  - Separate the PR's failures from existing ones. Reproduce on main or cite a
    main run that fails the same way, then open an issue and state that it
    does not block.
  - If you cannot show it is noise, keep the timing flag inconclusive; do not
    explain it away.
  - Skip a job only when the user names it as known-flaky.
- **Numbers about other code.** Throughput or quality figures for code outside
  the PR, such as an out-of-tree extension, are not evidence about Gufo. Do
  not reproduce them. Say so.

## Shared checklist

These apply to every category. They are the findings maintainers raised
most often, most frequent first.

- **Failure paths.** Check exceptions, `bad_alloc`, cancellation, shutdown and
  restart recovery as well as the happy path. Look at lifetimes, buffers the
  GPU still reads, double release, locks held across callbacks, lock order,
  threads joined while still running, and state left half-updated after a
  failure (#688, #738, #1285, #1318, #1549, #1596).
- **Shared and batched work.** One member's failure or cancellation must not
  fail its peers, the way `DecodeBatch` isolates them. A new kind of pass must
  not feed shared estimators (prefill rate, timing models) with numbers that
  mean something else (#1776).
- **Arithmetic.** Check unsigned underflow, narrowing, overflow on large sizes
  and timestamps, and mixed units such as capacity versus bytes used (#752,
  #877, #1549).
- **Accounting and budgets.** New memory must be counted in admission, the
  RAM/GTT ceilings and `--sessions`. Consider capped and uncapped hosts,
  RLIMIT_MEMLOCK and queue limits (#603, #740, #1249, #1251, #1291).
- **Reference behavior.** Say what llama.cpp, the reference project or the
  OpenAI spec does, and justify any difference (#314, #397, #610).
- **Neighboring paths.** A fix for one model, dialect or mode must not break
  another. Check the other templates, the MTP/DFlash paths, cache continuation
  and the vision/text switch (#373, #397, #449, #470).
- **Accuracy default.** The default keeps full accuracy. Lossy speedups are
  opt-in, measured, and in their own commit (#198, #350, #1321).
- **Silent behavior changes** in "no behavior change" PRs: Linux defaults,
  per-call-site flags, buffer sizes, error codes or HTTP statuses. An
  observable status change needs `!` in the title (#738, #1380).
- **Client-controlled work.** It must be bounded by a work budget or memo; a
  depth cap alone is not enough (#1387, #1388).
- **One public surface per concern.** Do not add a second decoder, reader or
  API beside an existing one (#966, #1118).
- **Tests.** The tests that `nix flake check` selects must stay fast, with no
  fixed sleeps, no spawned `git` in the Nix sandbox, and paths through
  `gufo::testing::SourcePath`. New targets must be registered in the PR suite
  list, and help fixtures re-recorded when options change. Expensive
  qualification belongs in the release tier (#773, #1381, #1548, #1741).
- **Layout and scope.** Model code stays in its own folder. Respect the layer
  rules and line caps in `src/AGENTS.md`. Remove unrelated commits, personal
  tooling and fork-specific docs or evidence files (#484, #759, #784). A
  stacked PR states its merge order. A switch that was proven to help becomes
  the default, with no new flag or env var. Each behavior has one canonical
  option name.
- **Docs.** Update docs in the same PR when behavior changes, and keep them
  generic. Ordinary PRs never touch `version.txt` or `CHANGELOG.md`.

## Writing the review

Keep the review in the PR, not only in chat: it records what was checked,
what was pushed, what was measured and what was not run. Write plain prose
with short sections, and state each verified fact once. A finding the author has to act
on goes inline at `file:line` on the head SHA.

Post the review once, after every fix is pushed and every check has
finished, as the closing step of the flow. It opens with a one-paragraph
summary and puts the full report in a collapsed section:

```md
<One paragraph: the outcome and why, the blockers found and fixed (with
commit SHAs), what is left to the author or to maintainers, and what was not
verified.>

<details>
<summary>Full review</summary>

Rebased onto main <sha> (<clean | conflicts in X resolved | squashed: per-commit replay conflicted>) and checked on <hardware, OS, ROCm version>.

**Code.** <What you traced and why it holds: invariants, ownership, lock order, parity with the reference.>

**Blocking (fixed on the branch).** <Each finding with location, failure scenario and fix.>

**Should fix (left to the author).** <Each with location, failure scenario and suggested fix.>

**Nits (non-blocking).**

**Tests.** <Targets and suites run, with the preset. Whether the new test fails with the fix reverted.>

**<Throughput | Quality>.** <Model and quant, exact server/bench settings, builds, order, runs per leg. Table with main / PR / change, both legs shown. Greedy hash or logits identical.>

I pushed <sha> (<title>): <what changed and why, one bullet per fix>.

**Decisions for maintainers.** <Trade-offs the PR makes that are not review fixes.>

Not changed: <smaller notes, each with a reason>. Not run: <anything not measured, and why>.

</details>
```

Leave a blank line after `<summary>` and before `</details>`, or GitHub
does not render the Markdown inside.
Drop the sections that are empty. After the closing `</details>`, append the
[cost report](#cost-report) block unchanged.

- **Findings.** Lead with the blocking ones, tagged `[P1]`/`[P2]` or
  Blocking / Should fix / Nit. Each finding gives the location, a concrete
  failure scenario and the fix. Mark nits as non-blocking.
- **Scope of claims.** Only claim what you ran. Write "from reading the code
  only" or "not re-measured here" when that is the case. Never call a noisy
  timing a pass.
- **Corrections.** If an earlier comment of yours was wrong, correct it openly
  in a new comment.
- **Redact before posting.** The PR is public. Leave out:
  - local paths, home directories, workspace and scratch locations;
  - host names, user names, IP addresses and machine inventories;
  - tokens, credentials, environment variables and config file contents;
  - private repositories, issues, notes or chats, and anything from the
    reviewer's tool memory;
  - raw logs; summarize them and quote only the shortest decisive line.

  Keep what others need to check the work: commit SHAs, test and target
  names, presets, hardware and ROCm version, model and quant names, settings
  and numbers. Model paths become model names, e.g. `Qwen4-35B-A3B
  UD-Q4_K_XL`.
- **Tone.** Thank contributors and keep it brief. Credit co-authors at squash
  when a maintainer rewrote much of the PR.

## Cost report

Every review ends with a machine-readable cost block, so the time spent per
step can be compared across PRs and this skill tuned from evidence. It is
measured by the review itself with `scripts/review_cost.py` (Python standard
library only), never from tool transcripts. The log stays outside the
repository, under `~/.cache/gufo-review-cost/`; `start` starts the phase
clock at `reading`, and a new `start` for the same PR keeps the earlier log.

```sh
C=.agents/skills/review-pr/scripts/review_cost.py   # every call takes --pr
python3 $C start --pr <n> --head <sha>     # before step 1
python3 $C triage --pr <n> --categories cache,serving --depth standard
python3 $C phase --pr <n> setup     # setup reading build test gpu mutant subagent writing other
python3 $C wait --pr <n> lock       # lock host-busy ci user other; ends at the next phase
python3 $C check --pr <n> cpu-ci --delegated CI --why "hosted nix flake check"
python3 $C check --pr <n> cache_streaming_test --ran --why "the fix changes its path"
python3 $C finding --pr <n> P1 --severity blocking --found-by mutant --fixed
python3 $C count --pr <n> --subagents 3 --tool-calls 120  # tokens too, if the harness shows them
python3 $C report --pr <n> --outcome approve > cost.md    # append to the review body
```

- **Phases.** Switch the phase when your own activity changes, not when a
  background job starts: time follows what you wait on. Builds that run tests
  count as `test`; model loads, A/Bs, probes and functional runs count as
  `gpu`; reverted-fix tests and removed gates count as `mutant`. Waiting for a
  lock, another session's GPU job, or the user is a `wait`.
- **Checks.** Record each Evidence item and gate: `--ran`, `--delegated CI` or
  `--delegated Devlab` (with the plan's suite or label), or `--skipped`, each
  with a short reason.
- **Findings.** One `finding` per blocking, should-fix, nit or decision item,
  with the step that found it: `code-reading`, `test`, `new-test`, `gpu`,
  `mutant`, `subagent`, `ci`, `rebase`, `gate` or `other`.
- **Counts.** Give tool-call and token counts only when your harness shows
  them; leave them out rather than guess.
- **Redaction.** The block is public. `report` refuses absolute or home paths,
  IP addresses, e-mail addresses, UUIDs and session ids, local file names
  (`.gguf`, `.log`, ...), private network names and the local user and host
  name. Write reasons with generic labels (`gpu node`, `gfx1151`, a model name)
  and repository-relative paths.
- **Scope gate.** When the gate stops the review, nothing is posted; keep the
  block for the brief instead.
- **Collect.** `python3 $C collect --since <YYYY-MM-DD>` reads the blocks from
  PR comments and reviews with `gh` and prints totals per phase and wait,
  blocking findings per method, delegated checks and reviews over budget;
  `--raw` prints each block as a JSON line.

## Report back

Give the user:

- the outcome: approved with auto-merge, commented, or changes requested;
- the commits you pushed;
- the evidence, with numbers;
- what you did not run;
- any decision you left for them.

Point out durable lessons, such as a new push quirk or a new known flake, so
they can be recorded in `AGENTS.md`, an issue, or this skill.

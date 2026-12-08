---
name: review-pr
description: Review a Gufo pull request as a maintainer. Triage it into categories (model, serving, kernel-perf, cache, rust-port, ext-api, platform, formats, infra), claim it, rebase it on main, validate its claims on gfx1151, push fixes to the branch, then approve with evidence, label it and enable auto-merge. Use when asked to review, validate or "take" a PR.
metadata:
  origin: gufo
---

# Review a pull request

This skill encodes how maintainers reviewed the ~900 merged Gufo PRs, plus the
standing review instructions the owner has given. Read the repository's
`AGENTS.md` first. This skill does not repeat its rules on testing, timing,
ext-api, Windows layout or commits; it applies them.

## Default flow

Run these in order unless the request says otherwise. "Validate" or "check
this PR" alone means steps 1-5 and a report, with no approval or merge.

1. **Read and triage.** Run `gh pr view <n> --json
   title,author,body,labels,files,commits,headRepository,headRepositoryOwner,
   headRefName,isCrossRepository,maintainerCanModify,mergeable,reviews,comments`.
   Read the linked issue, the earlier review rounds and the **Review guide**
   comment (`.github/workflows/review-guide.yml`). That comment is the risk
   ranking, the blast radius and the checks from `tools/ci/review-risk.py` and
   `tools/ci/review-checks.json`. Check whether another open PR overlaps; if so,
   say which one should own the overlap. If another maintainer is already on
   it, ask before continuing. Then [triage](#triage) the PR and read the
   category files it selects.
2. **Claim.** Post `I'm reviewing this PR (<categories>, <depth>).`, then
   `gh pr edit <n> --add-reviewer <me> --add-assignee <me>`, where `<me>` is
   `gh api user -q .login`. If the PR is your own, skip the reviewer request:
   GitHub refuses self-review and self-approval. In that case the final step is
   a comment, not an approval.
3. **Rebase on main and push.** Work in a separate workspace under the
   scratchpad or `../gufo-pr<n>`, never in the user's checkout:
   `jj workspace add` plus `jj duplicate <head> --onto main@origin` (fork
   commits are immutable remote bookmarks), or a git worktree. Keep the
   author's commits and authorship. If replaying commit by commit conflicts but
   a merge with main is clean, squash to one commit and say so. Push with
   `--force-with-lease=refs/heads/<branch>:<old-sha>`. For a fork, push over
   HTTPS with the gh credential and skip the leftover LFS lock hook:
   `git -c lfs.locksverify=false -c credential.helper= -c
   credential.helper='!gh auth git-credential' push
   --force-with-lease=refs/heads/<branch>:<old-sha>
   https://github.com/<owner>/<repo>.git "${sha}:refs/heads/<branch>"`.
   Quote the refspec, because zsh reads `$sha:r` as a modifier. Check
   `gh api repos/<owner>/<repo> -q .permissions.push,.parent.full_name`
   first. For a fork of a fork, or on a 403, use
   `gh pr update-branch <n> --rebase`. Pushes that touch
   `.github/workflows/` need SSH or the `workflow` token scope. Fix the title in the same pass when it
   is not a Conventional Commit, names the wrong scope after code moved, or
   misses `!` for a CLI/HTTP/flake break (`tools/ci/check-pr-title.py`).
4. **Validate the claims.** Treat every number, "no behavior change",
   "bit-exact" and "fixes #N" in the description as a claim to check (see
   [Validation](#validation)). Read the whole diff line by line against the
   [shared checklist](#shared-checklist) and the "Check in the diff" section
   of each category file. Produce the evidence those files list.
5. **Fix and push.** Fix real problems yourself on the branch, one focused
   commit per fix with a Conventional single-line message and no AI
   attribution trailers. If the branch cannot be pushed, leave the fix as a
   `suggestion` block or a branch to cherry-pick. Run `check-format.py` on a
   checkout of the exact commit you push, not on a working copy that holds
   extra local changes.
6. **Approve, label, auto-merge.** Only when nothing blocking remains:
   `gh pr review <n> --approve --body-file review.md`,
   `gh pr edit <n> --add-label waiting-ci-to-prod --add-label devlab`, then
   `gh pr merge <n> --auto --squash`. Add `ext-api` when the PR touches the
   public extension surface (see `AGENTS.md`). Confirm afterwards with
   `gh pr view <n> --json reviewDecision,labels,autoMergeRequest`.
7. **Clean up.** Remove temporary workspaces, worktrees and refs.

If something blocks, do not approve. Post the findings as a review comment
(`gh pr review --comment` or `--request-changes`) and report back to the user.
Product or design decisions go to the user before you push: dropping a
feature, changing a default, a numerical trade-off, or accepting a regression.

## Triage

Give the PR one or more categories, then read `categories/<name>.md` for each
one. Of the merged PRs, about half had one category and most of the rest had
two. Common pairs are kernel-perf + model, serving + rust-port, and
serving + cache. A category counts when it holds roughly 15% or more of the
changed lines, not counting `CMakeLists.txt`, READMEs, `AGENTS.md` and release
files.

| Category | Paths (current layout) | Title hints | Share of merged PRs |
| --- | --- | --- | ---: |
| [model](categories/model.md) | `src/models/`, `src/families/`, `tests/models/`, `docs/models/`, `docs/internal/models/`, `src/runtime/speculative/` | `feat(<model>)`, drafters | 36% |
| [serving](categories/serving.md) | `src/protocol/`, `src/serving/`, `src/cli/serve`, `src/runtime/constraint/`, `src/runtime/sampling/`, tool and template parsing, `docs/server.md` | `serve`, `server`, `tools`, `json`, `cli` | 35% |
| [kernel-perf](categories/kernel-perf.md) | `*.hip`, `src/runtime/{hip,quant,sched}/`, kernels inside models, `tools/{bench,prof}/` | `perf(...)` | 23% |
| [infra](categories/infra.md) | `.github/`, `tools/ci/`, the `tests/functional/` harness, `cmake/`, `flake.*`, `src/cli/bench`, `tools/gufo/`, docs only | `ci`, `build`, `test`, `bench`, `docs` | 18% |
| [cache](categories/cache.md) | `src/runtime/{cache,mem}/`, cache tests, `docs/internal/cache.md`, checkpoints, continuation adapters | `cache`, `mem` | 18% |
| [rust-port](categories/rust-port.md) | `*.rs`, `Cargo.*`, `src/platform/ffi/rust_bundle/` | `refactor(...)` into Rust | 8% |
| [ext-api](categories/ext-api.md) | `include/gufo/ext/`, `src/ext/`, `tests/extensions/`, `extensions.lock` | `ext`, `extensions` | 8% |
| [platform](categories/platform.md) | `src/platform/{os,npu}/`, `*_windows.*`, Windows workflows, `src/core/xdna2/`, ROCm/toolchain inputs | `windows`, `npu`, `hip` | 5% |
| [formats](categories/formats.md) | `src/formats/` (gguf, safetensors, tokenizer, image and audio decoders, json) | `gguf`, `json`, `png`, `audio` | 4% |

A PR that matches none (about 2%, mostly small CLI or bench fixes) gets the
shared checklist only. Paths move over time (for example the `src/core`
split), so trust what the files do over this table. If the diff touches a new
area, say so in the review.

Size the effort by risk:

- **Light.** Docs, CI-only changes, or under ~100 lines in one category with
  low Review-guide risk. Read the diff, run the gates, approve.
- **Standard.** The default flow with the category evidence.
- **Deep.** High Review-guide risk; cache changes over ~300 lines;
  concurrency or kernel changes over ~500 lines; three or more categories; or
  any `!` title. Use [deep
  mode](#deep-mode).

State the categories and the depth in the claim comment, for example
`I'm reviewing this PR (cache + serving, deep).`

### Deep mode

When asked for a deep review, or after a large fix round: spawn three
independent reviewer subagents on the pushed head. Give each the PR number,
the diff range, this file and the selected category files, and not your
own conclusions. Fix what they confirm, push, and repeat until a round
returns nothing or only nits. Report each round. When a contributor answers an earlier review, the next
round re-lists only the points still open, keeping their original numbers.

## Validation

Measure only what the diff can affect. Use `tests/functional/impact.py
--base main --head <sha>` and the Review guide to pick the targets.

- **Bug fixes.** Reproduce the bug on main, then show it gone on the PR. The
  new test must fail with the fix reverted; a test that cannot fail does not
  count. Fixture gaps that hid this before: periodic data that also passes
  wrong offsets, and an assertion placed where it no longer runs.
- **Exactness and performance claims.** The method depends on the category.
  kernel-perf.md has the precision gate and the A/B protocol; cache.md and
  serving.md add per-request timing. Whatever the category:
  - Compare against main at stated SHAs, with release builds and the same
    toolchain.
  - Alternate the order between legs and show every leg.
  - Never accept a lowered quality gate; find the root cause (#1216).
  - If a gain does not reproduce, say so and judge the PR on safety.
- **Functional suites.** Run the affected model and modes from
  `tests/functional/` and confirm drafts actually ran. Do not rerun a suite
  that Devlab already passed on this head. For agent-loop or tool-call
  changes, run a short Pi smoke test (`tests/functional/pi_agent.py`) and
  read the tool results.
- **Repository gates.** Run the ones the diff touches. They need no GPU: `check-format.py`,
  `check-source-layout.py`, `check-extension-api.py` (with `--write` after
  header changes), `check-docs.py`, `check-rust-workspace.py`,
  `check-rust-abi.py`, `cargo clippy --all-targets -D warnings`,
  `cargo fmt --check`, and `cmake --build --preset pr` for the focused CTest
  subset.
- **Host safety.** Run only one model process at a time. Check
  `pgrep -x .gufo-wrapped` and free memory first. Wrap experiments in
  `systemd-run --user --scope -p MemoryMax=… -p TasksMax=…`. Never start
  `nix develop` or a build beside a loaded model.
- **CI failures.** Separate the PR's failures from existing ones. Reproduce on
  main or cite a main run that fails the same way, then open an issue and state
  that it does not block. If you cannot show it is noise, keep the timing flag
  inconclusive; do not explain it away. Skip a job only when the user names it
  as known-flaky.

## Shared checklist

These apply to every category. They are the findings maintainers raised
most often, most frequent first.

- **Failure paths.** Check exceptions, `bad_alloc`, cancellation, shutdown and
  restart recovery as well as the happy path. Look at lifetimes, buffers the
  GPU still reads, double release, locks held across callbacks, lock order,
  threads joined while still running, and state left half-updated after a
  failure (#688, #738, #1285, #1318, #1549, #1596).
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

Keep the review in the PR, not only in chat. Write plain prose with short
sections, and state each verified fact once. A finding the author has to act
on goes inline at `file:line` on the head SHA.

Approval body template:

```md
Rebased onto main <sha> (<clean | conflicts in X resolved | squashed: per-commit replay conflicted>) and checked on gfx1151.

**Code.** <What you traced and why it holds: invariants, ownership, lock order, parity with the reference.>

**Tests.** <Targets and suites run, with the preset. Whether the new test fails with the fix reverted.>

**<Throughput | Quality>.** <Model and quant, exact server/bench settings, builds, order, runs per leg. Table with main / PR / change, both legs shown. Greedy hash or logits identical.>

I pushed <sha> (<title>): <what changed and why, one bullet per fix>.

Not changed: <smaller notes, each with a reason>. Not run: <anything not measured, and why>.
```

- **Findings.** Lead with the blocking ones, tagged `[P1]`/`[P2]` or
  Blocking / Should fix / Nit. Each finding gives the location, a concrete
  failure scenario and the fix. Mark nits as non-blocking.
- **Scope of claims.** Only claim what you ran. Write "from reading the code
  only" or "not re-measured here" when that is the case. Never call a noisy
  timing a pass.
- **Corrections.** If an earlier comment of yours was wrong, correct it openly
  in a new comment.
- **Tone.** Thank contributors and keep it brief. Credit co-authors at squash
  when a maintainer rewrote much of the PR.

## Report back

Give the user: the verdict (approved with auto-merge, comments posted, or
blocked), the commits you pushed, the evidence with numbers, what you did not
run, and any decision you left for them. Record durable lessons in memory,
for example a new fork-push quirk or a new known flake.

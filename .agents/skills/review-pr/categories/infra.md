# Infra: CI, Devlab, test harness, build, bench tools, docs

This covers `.github/`, `tools/ci/`, the `tests/functional/` harness,
`cmake/`, `flake.*`, `src/cli/dispatch/src/bench*.rs`, `tools/gufo/` and docs-only PRs. Read
`docs/internal/ci.md` for the workflow map and `docs/AGENTS.md` for docs PRs.
Devlab runners are ephemeral, and their weights and ccache start cold by
design.

## Check in the diff

- **Workflow semantics.**
  - In a called workflow, `github.event_name` is the caller's event, so check
    `workflow_dispatch` callers (#1384).
  - A step timeout must exceed the cold-run time (#1384).
  - Steps should not run in every job only to skip (#1284).
- **Required checks.** Renaming a required job also updates the ruleset,
  `release-please.yml` and `devlab-comment.yml` (`docs/internal/ci.md`).
- **Fork safety.** Fork PRs never run PR code with secrets. Comments go through
  `workflow_run` (`devlab-comment.yml`).
- **Caches.**
  - A PR never saves main's scope.
  - Pruning spares entries newer than 15 minutes, so it cannot delete what a
    concurrent run is restoring.
  - Delete errors fail the job, except HTTP 404.
  - Keys cover everything that changes the ABI (SDK tarball, toolchain file).
  - Shared caches have a size cap (#1384, #1385, #1386).
  - Warm independent variants with `--keep-going`.
- **Rate limits.** `X-RateLimit-Reset` counts only when `remaining` is 0;
  backoff without that header starts at 60 s (#1389).
- **Timing harness.** Repeats alternate the main/PR order, because main-first
  bias read as "slower" (#1284). Keep the PR tier small and move expensive
  suites to the release tier (#769, #773).
- **Tests.**
  - A moved line must not move an assertion out of the block it guards
    (#810).
  - A new CPU test runs on Windows too; only a test that cannot gets
    `if(NOT WIN32)` around its target.
  - Tests selected by `nix flake check` stay fast and deterministic.
- **Build.**
  - Linux keeps building when a Windows fix lands (#775).
  - A baseline built with the candidate's `package.nix` must still build main
    (#911).
  - No personal tooling in the dev shell (#484).
- **Release files.** Ordinary PRs never touch `version.txt`, `CHANGELOG.md`
  or the release manifest.
- **Docs.**
  - Public docs stay generic: no fork, deployment or evidence files (#784).
  - Respect the split between public docs and `docs/internal`.
  - Figures follow `docs/AGENTS.md`.

## Evidence

- Run `actionlint` with no new findings. Dry-run prune and cleanup scripts
  against the live cache list with deletes stubbed out (#1384, #1385, #1389).
- Run `nix build .#checks.x86_64-linux.tests` or `ctest --preset cpu-ci`,
  plus `check-format.py`, and `check-docs.py` for docs.
- Measure the wall time a new suite or test adds, before and after (#1284).
- Separate runner faults from source faults. "No space left on device" on a
  hosted runner is storage, so show the local pass (#220, #229).
- After merge, verify fork-triggered workflows end to end, for example the
  Devlab comment on a fork PR.

## Common rejections

- Limits set below cold-run times (#1384).
- Assertions that no longer check what they claim (#810).
- Personal preferences in shared tooling (#484).
- Raising suite counts or wall time on every PR when the release tier would do
  (#769, #773).

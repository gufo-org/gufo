<!-- Title: a Conventional Commit, see docs/internal/releasing.md. -->

Closes #

## Problem

<!-- What is wrong or missing, and why it matters. -->

## Change

<!-- What this pull request changes. -->

## Tests

<!-- The commands you ran and their results. -->

## Evidence

<!-- Required when a kernel, model or cache path changes: quality against the
reference and matched timings before and after. Delete otherwise. -->

## Not in this PR

<!-- Related work left for later. Delete if none. -->

---

- [ ] A new model goes in an extension, not here ([core or extension](https://github.com/gufo-org/gufo/blob/main/docs/writing-extensions.md#core-or-extension)).
- [ ] C++ changes pass `tools/ci/check-format.py`.
- [ ] A `perf` change, or a `feat` change to kernels, re-measures the models it touches in their `benchmarks.json` (every `model.highlights` point), or carries the `benchmarks-not-affected` label with the reason above ([benchmark freshness](https://github.com/gufo-org/gufo/blob/main/docs/internal/testing.md#benchmark-freshness-gate)).
- [ ] If this changes `include/gufo/ext/`, it carries the `ext-api` label and a change record ([AGENTS.md](https://github.com/gufo-org/gufo/blob/main/AGENTS.md)).

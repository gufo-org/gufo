# CI workflows

What runs on a pull request, on `main` and at release, and which checks gate a
merge. All workflow files live in `.github/workflows/`. Job and step names start
with a verb; a reusable workflow's jobs appear as `caller / called job`.

| File | Display name | Job | Runner | When |
| --- | --- | --- | --- | --- |
| `checks.yml` | Repository checks | Run CPU and repository checks | GitHub Ubuntu | PRs to main, pushes to main, manual. Source-tree gates (source layout, docs, dependency inventory, Devlab rules) first, in seconds, then bounded CPU, repository and functional-harness tests. |
| `checks.yml` | Repository checks | Warm Linux package cache | GitHub Ubuntu, via `linux-build.yml` | Main and manual only. Builds the production package to fill the shared cache. |
| `warm-caches.yml` | Compiler cache warming | Warm check compiler caches | GitHub Ubuntu | Pushes to main, nightly, manual. Compiles the CPU and Rust checks without running them to fill `main`'s compiler caches. Blocks nothing. |
| `sanitizer.yml` | Sanitizer | CPU suite with AddressSanitizer | GitHub Ubuntu | Nightly on main, at an approximate time, and manual. Runs the CPU suite with AddressSanitizer and UndefinedBehaviorSanitizer. Saves no cache and blocks nothing; the run's summary names the failed tests. |
| `sanitizer.yml` | Sanitizer | Report a failed night | GitHub Ubuntu | After a failed nightly run, not a manual or cancelled one. Opens the issue "Nightly sanitizer run failed", or comments on it while it is open. |
| `linux-build.yml` | Linux build | Linux package, Linux checked package, Linux GPU test compile | GitHub Ubuntu | Reusable. Main cache warming, candidate and baseline packages for comparisons, and on request the candidate's assertion-enabled `.#checked` package and the compile check of its GPU test targets. |
| `windows-build.yml` | Windows build | Windows package | GitHub Windows | Reusable. Builds the native application, runs CPU contracts and verifies the bundle. Called by Windows validation and Windows release. |
| `windows-release.yml` | Windows release | Build / Windows package, Check / Windows CPU checks | GitHub Windows, via `windows-build.yml` | `windows-release` dispatch from Toolboxes' stable release, manual. Builds and checks the release ZIP of a tag on `main`'s caches; Toolboxes downloads the ZIP from the run. |
| `devlab-windows.yml` | Windows validation | Build, then Run Windows model checks | GitHub Windows, then Devlab Windows Strix Halo | PRs to main, pushes to main, manual. GPU diagnostics and model smoke checks on the same run's bundle. On PRs the model checks run only when the Linux plan selects a model or the change touches Windows CI or packaging; the hosted builds always run. |
| `devlab-linux.yml` | Linux validation | Authorize and select checks | GitHub Ubuntu | Non-draft PR updates and manual runs. Pins revisions and plans the affected checks. |
| `devlab-linux.yml` | Linux validation | Build | GitHub Ubuntu, via `linux-build.yml` | When the plan selects work. Builds the candidate and `main` packages, and the checked candidate that correctness runs on. |
| `devlab-linux.yml` | Linux validation | Run Linux model checks | Devlab Linux Strix Halo | Prepares while the hosted build runs, then tests once the packages arrive. |
| `devlab-linux.yml` | Linux validation | Publish results | GitHub Ubuntu | After testing, failures included. Publishes the report and the `devlab/functional` status. |
| `devlab-comment.yml` | Functional reporting | Update PR comment | GitHub Ubuntu | When Linux validation starts or ends. Keeps the PR comment current, also for forks, without running PR code. Does nothing after a skipped run. |
| `closed-pr.yml` | Closed pull request | Stop the checks of a closed PR | GitHub Ubuntu | PR merged or closed. Cancels its running Repository checks, Windows validation and Linux validation by joining their concurrency groups, also a Linux validation started by hand for it. |
| `caches.yml` | Actions caches | Prune caches | GitHub Ubuntu | Reusable after each cache-saving workflow, on PR close, nightly and manual. Deletes closed PRs' caches, superseded per-run entries and, over budget, other refs' large idle entries. Then refills caches `main` lost and reports `main`'s caches and the total. |
| `pr-title.yml` | PR title | Validate PR title | GitHub Ubuntu | PR opened, edited, reopened or updated. |
| `docs-website.yml` | Website docs | Request website development docs | GitHub Ubuntu | Pushes to main that change public docs, manual. Sends `gufo-docs` so gufo.blog refreshes its `development` docs. |
| `release-please.yml` | Release automation | Prepare, merge and publish release | GitHub Ubuntu | Manual. Waits for the required checks, creates the draft release and sends the tag to Toolboxes and the website. Toolboxes publishes the draft. |

## Required checks

The **Required CI** ruleset requires these contexts on `main`:

| Context | From |
| --- | --- |
| Run CPU and repository checks | `checks.yml` |
| Validate PR title | `pr-title.yml` |
| Build / Windows package | `devlab-windows.yml` calling `windows-build.yml` |
| Run Windows model checks | `devlab-windows.yml` |
| `devlab/functional` | Commit status from `devlab-linux.yml` |

A required context is the caller and leaf job name, not the workflow display
name, so renaming a job means updating the ruleset, `release-please.yml`'s check
names and `devlab-comment.yml`'s `workflow_run` subscription in the same change.
Toolboxes starts `windows-release.yml` by its dispatch type and downloads its
`windows-release-<tag>-<attempt>` artifact by name.

Several runs for one push are expected in two workflows. `pr-title.yml` starts
again for every label and title edit because it checks both; it takes seconds
and makes no API request, so cancelling the older run would gain nothing.
`devlab-linux.yml` starts for every label too, but skips all except
`devlab`, in a concurrency group of their own. Adding `devlab` restarts a
running validation even of the same commit: the group cannot tell which commit
that run tests, and a newer one must not wait for it.

`devlab/functional` fails on correctness failures and on checked phases that
are consistently slower than `main`. Missing or incomparable evidence is an
error. Noisy but complete comparisons pass with a visible warning, on ordinary
and release PRs alike. See [testing](testing.md#text-api-functional-tests) for
how checks are selected.

All jobs of all workflows share one hourly quota of GitHub API requests. When it
is spent, a functional run still starts: the pending status only informs, so a
failure to set it is a warning. The result is what merging requires, so
`tools/ci/devlab_status.py` waits for up to 65 minutes to set it and fails the
job otherwise; a manual run waits the same way for its authorization, with the
commits it was started for. The result job also runs after a cancel, and the
next run of the pull request starts after it. It therefore stops waiting when
the run was cancelled or the pull request has a new head. Only a restart for the
same commit can wait longer; a force-cancel ends that. The results of forks come
from `devlab-comment.yml`, which does not wait: at the limit their status stays
missing or pending until that workflow is run again. Jobs that
call the API log the quota's `x-ratelimit-used` and `x-ratelimit-remaining`.

## Caches

Compiler and dependency caches restore and save in separate steps. Saves run
even when the build fails, is cancelled or times out, so a cold run seeds the
cache for its rerun. Long steps have their own time limits below the job's,
which leaves time for the saves.

The Actions cache holds 10 GB per repository. Past that, GitHub evicts the least
recently used entries of any branch, and none can be pinned. `main`'s caches are
what every pull request restores, so the total must never reach the limit,
however many pull requests are open:

- Only `main` saves the compiler, Rust, vcpkg and IRON caches. A pull request's
  rerun starts from `main`'s copy again.
- Every cache of `main` has a cap, in `CAPS` in `tools/ci/prune_caches.py`, and
  `main` holds at most two copies of it: the newest, and the one before until
  the next prune. Twice the caps, 0.5 GB for all other refs and about 0.2 GB for
  the Nix actions come to 9.0 GB. IRON has only one copy in that sum, since its
  key changes only with its pins; the save then needs 0.65 GB more, 9.65 GB.
- The prune deletes any other `gufo-*` entry of `main` above 25 MB, such as a
  retired cache: give a new cache a cap first. Except in a pull request's own
  runs, `caches.yml` uses `main`'s current scripts, so an older run that is still
  finishing does not delete a cache added since.
- Every save first runs `tools/ci/main_caches.py room`, which refuses a third
  copy, and any save while the copies `main` may still add would not fit. The
  bound is constant, so `main` can always refresh again after the next prune. If
  the caches cannot be listed, nothing is saved.
- Refs other than `main` may hold 0.5 GB together, in entries of at most 25 MB:
  compiled NPU designs.
- Two writers cannot ask. The Magic Nix Cache could upload gigabytes when
  `flake.lock` changes, so it stays off, on `main` too, until `main` has a
  compiler cache for the new lock file. The Arch Linux build lives in Toolboxes:
  it reads only in pull requests (`cache-mode: read`), and the budget counts its
  copies on `main`.
- `main`'s workflows each have a concurrency group, so two runs never save the
  same cache at once.

`tests/tools/main_caches_test.py` replays an hour with 60 active pull requests
and 12 pushes, caches at their caps, and the recovery from an evicted set
through these scripts. It expects no eviction and that `main` keeps refreshing.
A new cache of `main` needs a cap and an entry in `SEEDERS` in `main_caches.py`;
the test fails otherwise. `tests/tools/cache_workflows_test.py` fails when a save
step does not check for room.

GitHub also deletes entries unused for 7 days, and a flawed change can still lose
one. After each prune, `main_caches.py report` lists `main`'s entries and the
total in the job summary, and `main_caches.py seed` starts the workflow on `main`
that saves a missing cache, at most every 3 hours and never while another run of
it is active. The nightly run fails when a cache is missing or above its cap, or
when `main` has no room to save.

Cachix may already serve `main`'s package, and then its build fills no compiler
cache. `linux-build.yml` therefore marks the package cache as complete for a
`flake.lock`, and without the marker compiles the package's sources once more
(`tools/ci/linux-cache-seed.nix`). The other caches complete themselves: their
builds compile on every push, so the run after a cancelled one adds what is
missing.

`caches.yml` prunes what is no longer needed:

- After each run, only the newest per-run entry (keys ending in
  `-<run id>-<attempt>`) of each key per branch or PR remains. On `main` only
  the newest entry of each cache does, whatever hashes its key holds.
- Then entries of refs other than `main` are deleted, largest and longest
  idle first (size times idle time), until they hold at most 0.5 GB and the
  cache is below 7 GiB. Thousands of tiny Magic Nix Cache entries go last.
  `main`'s entries are never deleted this way.
- A closed PR's entries are deleted, and other refs' above their cap. Nightly, every ref is swept again, and
  entries of other refs that no run has used for 2 days are deleted.
- An entry created or restored in the last 15 minutes is never pruned, since a
  concurrent run may be downloading it.
- One run deletes at most 100 entries, one per second; the next run or the
  nightly sweep continues. A rate limit (HTTP 429, or a 403 reporting one) is
  retried after `Retry-After`, or `X-RateLimit-Reset` once the hourly quota is
  spent, else after 60 s, doubling. Retries take up to 4 minutes in total, then
  the prune stops with a warning. Any other failed delete, such as
  a missing permission, fails the job; an entry already gone does not.

`tools/ci/prune_caches.py` implements this; its tests stub `gh`.

All jobs of all workflows share one hourly quota of GitHub API requests. A full
list of the caches takes one request per 100 entries, and thousands of tiny Nix
entries made it about 70. The scripts therefore read `main`'s entries in full
and the others by size, largest first, and only until the unread rest cannot
change the decision: usually 4 to 11 requests. Close to a limit they read the
full list as well, up to 90 requests, and entries to evict are only ever chosen from the full list, as is
everything in the nightly sweep. Each script logs how many requests it made and
the quota's `x-ratelimit-used` and `x-ratelimit-remaining`. Do not decide from
`actions/cache/usage` instead: GitHub refreshes it only every few minutes.

Which runs save each cache:

| Cache | Key | `main` | Pull requests | Cap |
| --- | --- | --- | --- | ---: |
| IRON | Exact content | On a miss | Never | 650 MB |
| Linux NPU designs | Exact content | On a miss | On a miss, which means the PR changed the inputs | 25 MB |
| Windows Loom libraries (`gufo-loom-upstream-windows`) | Exact content | On a miss | Never | 40 MB |
| `gufo-vcpkg` | Manifest, TheRock SDK and toolchain file, per run | When the run built a new archive | Never | 200 MB |
| Windows NPU design cache (`gufo-npu-windows`) | IRON pins, per run | When a design was compiled | Never; it saves the compiled designs (`gufo-npu-output-windows`) for its rerun | 30 MB |
| `gufo-ccache`, `gufo-rust` | Toolchain, per run | `warm-caches.yml`, on growth | Never | 550 MB, 650 MB |
| `gufo-package-ccache`, `gufo-checked-ccache` | Toolchain, per run | `linux-build.yml`, on growth | Never | 360 MB, 770 MB |
| `gufo-windows-ccache` (bundle, checks) | Toolchain, per run | On growth | Never | 180 MB, 220 MB |
| `gufo-windows-rust` | Rust toolchain, per run | The checks build, on growth | Never | 300 MB |
| `gufo-aur-ccache` | Per run | Nightly and after a release | Never | 500 MB |

"On growth" means the run added at least 32 MiB, or restored more than the cap,
such as after the cap was lowered. Before the save,
`cache_growth.py check --cap-for` deletes the least recently used files until the
cache fits its cap: ccache marks every entry it hits with the current time. The
Linux Rust cache does not record hits, so past 90% of its cap `warm-caches.yml`
starts it over. Keep the cap of each compiler cache at least 25% above what one build
of `main` uses, as seen in a run that started without a cache. A job warns when
the trim deletes files its own build used: the build has outgrown the cap. The
Rust reset must stay above that size too, or every run compiles from nothing.

The TheRock SDK is not cached: restoring its 1.6 GB took as long as downloading
it (92 s against 86 s, median of 30 jobs). The download is retried and checked
against its SHA-256.

The Linux package caches hold HIP objects as well as C and C++ ones. ccache
alone tracks only the host pass of a HIP compile (and ccache 4.13.6 recorded
no headers for it at all), so a header change could return a stale kernel.
`cmake/hip_ccache_device.py`, enabled by `GUFO_CCACHE_HIP` in the Nix package,
preprocesses the host pass and every GPU target's device pass and adds the
results to the key: a kernel is reused only when everything its compiles read
is unchanged. A pull request that touches no kernel then recompiles none.
A cached kernel object has the same host and device code, data and debug
sections as an uncached one. Only symbol-table sections differ: ccache passes
the compiler its arguments in another order, and clang names each HIP
compilation unit (`__hip_cuid_<hash>`) after a hash of them.

ccache refuses a compile that mixes `-Xarch_host` and `-Xarch_device` and
compiles it uncached. Linux HIP compiles take host-only size options, and
shipped builds add `-Xarch_device -g0`, so every release-package kernel would
be refused (as would sources with device-only options in any build). The
launcher therefore hands ccache each `-Xarch_<name> <value>` pair as
`--gufo-xarch=<name> --gufo-xarch-value=<value>`, which ccache hashes and
passes on, and sets `CCC_OVERRIDE_OPTIONS` so the clang driver restores the
pair in place: clang runs the original command. The job log's `ccache --show-stats` counts any
compile ccache still refuses under "Uncacheable calls"; with `CCACHE_LOGFILE`
set, its log names the reason for each.

`main`'s package build also builds the checked package, and compiles every
test target of that configuration to save `gufo-checked-ccache` for pull
requests; it pushes nothing to Cachix. Wherever the checked package builds, the
Linux GPU test compile job beside it compiles every gpu-test test target
(`tools/ci/linux-checked.nix --arg buildTests true`), the compile check of the
GPU tests that no hosted job runs. It runs in parallel, so Devlab's model
checks, which wait only for the checked package, do not wait for test objects;
`devlab/functional` waits for it and fails when it fails. Its objects are a
superset of the checked package's, so it alone saves the shared cache. The
release package it does push is what a pull request substitutes for its timing
baseline: `tools/ci/linux-baseline.nix` evaluates to `main`'s own derivation
as long as the pull request leaves the package definition and `flake.lock`
alone. If `main`'s build of that commit was cancelled by a newer push or has
not finished, the baseline builds as before, from the compiler cache.

`tools/ci/cache_growth.py` measures what a run added: new files, or files whose
size changed, since the restore. A failed measurement saves. A Linux build saves
only when it built `main`'s own revision: a dispatched Devlab run builds a PR
from `main`'s ref and must not fill `main`'s cache. Likewise
`windows-release.yml` runs on `main`'s ref and restores its caches, but saves
none: a tag's objects must not become `main`'s newest cache.

- **Repository checks** use the compiler cache, Cachix and the Magic Nix Cache.
  On `main` every check comes from Cachix and compiles nothing, so
  `warm-caches.yml` fills `main`'s check compiler caches instead. It builds
  `.#check-tests-compile` and `.#check-rust-compile`, which compile what
  `check-tests` and `check-rust` compile, with the same compilers, flags, cache
  settings and sandbox paths, and run no tests. Their objects are therefore the
  cache entries a PR's checks look up. The workflow pulls from Cachix and never
  pushes, and a newer push to `main` cancels its run after saving what it
  compiled. The Rust cache only ever gains objects, so
  past 90% of its cap the workflow clears it before building.
- **Linux package builds** use the package compiler cache and Cachix. Main's
  warming job exists because PR builds don't push to Cachix. Only a build of
  `main`'s own revision receives the Cachix token and pushes; Devlab builds of
  PR merge commits and runs on other refs only pull.
- **Windows builds** cache IRON, NPU designs, the Loom libraries,
  the compiler cache, the Rust cache and the vcpkg binary cache.
  The Loom libraries (`src/models/loom/upstream`, about 45 minutes to build)
  have their own build step and are saved right after it, so a merge that
  cancels the run later loses nothing. The shim in `embed/` is not part of
  their key: every run compiles it in seconds, and the libraries are saved only
  after it has linked and loaded with them. Only `main` saves them, so a pull
  request that changes their key builds them again on every push.
  Cargo compiles through a pinned sccache. The CPU checks and the package build
  the same crates with the same commands, and `GUFO_CARGO_TARGET_DIR` gives both
  the same target directory path, which sccache's keys include, so they share one
  cache that only the checks save. sccache cannot cache test programs, build
  scripts and procedural macros: every run compiles them. If sccache cannot
  compile two test files at the start, Cargo runs without it. Release builds do not
  use it.
  When the Loom libraries are not cached, `tools/ci/loom_libdrm.py` fetches the
  libdrm archive hrx-system pins with git, because gitlab.freedesktop.org
  refuses archive downloads to CI at times. The bytes and hash check are the same.
- **The Arch Linux package check** (`arch-package.yml`) compiles the source as
  `gufo-<version>/`, and that path is part of every compiler cache key, so a
  release PR misses entries built as any other version. Nightly and after each
  release, `main` builds itself as the predicted next version
  (`tools/ci/next_release_version.py`, release-please's bump rule) and saves
  `gufo-aur-ccache` under `main`, which the release PR restores. HIP sources
  compile through `cmake/hip_ccache_device.py` there too. Only compiler output
  is cached: the Loom runtime is still configured, built and installed on every
  run, so the check keeps testing the recipe's Loom build.
- **Devlab runners** download the verified bundles that the hosted builds
  produce; Windows uses the bundle from the same workflow run.

The native Windows CPU checks build the HIP-off `windows-cpu-test` preset and
run every CPU test (`windows-cpu-ci`) and the Rust unit tests with assertions
enabled. A MinGW Nix package remains for local use only.

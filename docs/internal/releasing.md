# Releasing

How pull request titles drive versions, how a release is cut and published, and
how the extension API is versioned alongside. What a version promises to users
is in [versions](../versions.md).

## Pull request titles

Gufo squash-merges every pull request, so its title becomes the one commit on
`main` and the input to release automation. Titles have this form:

```text
<type>[(optional-scope)][!]: <description>
```

The accepted types are:

| Type | Purpose | Release effect |
| --- | --- | --- |
| `fix` | Correct user-visible behavior | Patch |
| `perf` | Improve user-visible performance | Patch |
| `feat` | Add backward-compatible functionality | Minor |
| `docs` | Change documentation only | None |
| `test` | Change tests only | None |
| `build` | Change the build system or dependencies | None by default |
| `ci` | Change automation only | None |
| `chore` | Repository maintenance | None |
| `refactor` | Restructure code without changing behavior | None |
| `style` | Change formatting without changing behavior | None |
| `revert` | Revert an earlier change | Determined from the reverted change |

Use a short, lowercase scope when it adds ownership context. Examples:

```text
fix(cache): preserve image prefixes after cancellation
perf(qwen): make prompt tokenization linear
feat(server): support constrained JSON output
docs: explain the release policy
feat(server)!: remove the legacy completion endpoint
```

Mark a breaking change with `!` before the colon; a footer in the body is lost
in the squash. `tools/ci/check-pr-title.py` enforces this table, and its test
reads the table and examples from this page.

## Versions

Gufo follows Semantic Versioning over the documented CLI, HTTP API and public
Nix flake outputs. Before 1.0.0, `fix` and `perf` bump the patch, and `feat` and
breaking changes bump the minor. After 1.0.0, breaking changes bump the major;
1.0.0 itself is an explicit decision, never automatic. A release takes the
largest bump among its changes.

Ordinary pull requests never edit `version.txt`, `CHANGELOG.md` or the release
manifest; release automation owns them. Tags are `vX.Y.Z` and never move.

## Cutting a release

First work through the preflight checklist, a pinned issue with the checks that CI
and Devlab don't cover. The [release-preflight
skill](../../.agents/skills/release-preflight/SKILL.md) creates it from the changes
since the last release.

1. A maintainer runs **Release automation** (`release-please.yml`) on `main`
   from the Actions tab; it has no schedule.
2. It opens or updates the release pull request, which bumps `version.txt`,
   `CHANGELOG.md` and the release manifest from the Conventional Commit history.
   That pull request runs the normal CI plus the full Devlab functional tier
   and the Arch Linux package build.
3. The workflow waits up to 160 minutes for the title check, repository checks,
   `devlab/functional` and the Arch Linux package. On any failure, error or
   timeout it leaves the pull request open and comments on it.
4. When everything passes, it squash-merges, creates the tag and a draft
   GitHub Release, and sends the tag as a `gufo-release` dispatch to Toolboxes
   and to the [website](https://github.com/gufo-org/website).
5. Toolboxes attaches the artifacts to the draft and then publishes it, so a
   release is never public without its assets.

The release starts as a draft (`draft` in `release-please-config.json`) because
an immutable release rejects assets added after publication. GitHub creates a
draft's tag only on publication, so `force-tag-creation` creates it up front:
Toolboxes and the website build from that tag.

Nix keeps release and source identity apart. The default package reports
`gufo version development (<revision>)`; the `release` package, built from a
tag, reads `version.txt` and reports `gufo version X.Y.Z (<revision>)`.

### Release text

Right after the draft exists, release automation starts `release-summary.yml`.
It writes two marked parts above the changelog; edit them on the draft while
Toolboxes builds the packages:

- **Summary:** one AI-written paragraph (`tools/release/ai_summary.py`), without
  speed numbers.
- **Performance:** charts and tables that `tools/release/benchmark_gains.py`
  computes from the `benchmarks.json` files of both releases. The overview shows
  gains of 5% or more and leaves out a benchmark that got slower at another
  context size; each model's own part shows every result. Results of one model
  served by two machines (the `-tp2` suites) are named as such, with their
  weights or drafter when those differ. A model whose weights changed isn't
  compared.

The charts are commits under `refs/release-charts/<tag>`, not release assets, so
they don't crowd the downloads and clones don't fetch them. Run the workflow by
hand with `dry_run` off to redo the text: `feedback` rewrites only the summary,
`benchmarks_only` only the Performance part. A re-run replaces manual edits
inside the part it writes.

## Publishing artifacts

Toolboxes' `publish_release.yml` handles the dispatch:

- **Container images:** builds from the tag and pushes `X.Y.Z`, `X.Y` and
  `latest`. Rolling images follow `main` as `edge`.
- **Windows ZIP:** sends the tag as a `windows-release` dispatch to Gufo's
  `windows-release.yml`, which builds it on `main`'s caches with the reusable
  `windows-build.yml`: it sets the version and revision, builds `gufo.exe` without
  assertions and debug checks (`tools/ci/check-release-build.py` verifies the
  ZIP), runs the CPU suite, and
  checks `gufo.exe --version` and diagnostics with only the bundled runtime on
  `PATH`. Toolboxes waits for that run, downloads the ZIP and attaches
  `gufo-vX.Y.Z-windows-x86_64.zip` and its `.sha256` to the Gufo release. This
  doesn't run the Windows Devlab GPU checks.
- **Bundled libraries:** the Windows ZIP and the Linux archive carry the
  import closure of the programs they run (PE normal and delay imports, ELF
  `DT_NEEDED` through the bundled loader), never a whole SDK or Nix closure.
  Two declared lists add what no import table names: every library Gufo opens
  itself, in
  [`src/platform/os/runtime_libraries.json`](../../src/platform/os/runtime_libraries.json)
  (`tools/ci/check-runtime-libraries.py` rejects an undeclared load in
  `src/`), and what the vendor runtimes open, in
  [`tools/ci/vendor-runtime-loads.json`](../../tools/ci/vendor-runtime-loads.json).
  Packaging fails when a declared library is missing, and when a shipped
  vendor binary names an SDK library that is neither bundled nor declared
  unused with its reason (`tools/ci/runtime_bundle.py`). A new `dlopen` or
  `LoadLibrary` therefore needs a registry entry, and a vendor update that
  starts loading a new library fails the package, not a user's run.
- **Debian package:** builds `gufo_<version>-1_amd64.deb` for Debian 13,
  verifies it in a fresh container, and attaches it with its checksum.
- **AUR recipe:** the Arch Linux package is maintained in the AUR by a
  community maintainer, from a recipe on Codeberg. Toolboxes keeps a copy in
  `aur/gufo`; `arch-package.yml` builds it against every release pull request
  in a clean Arch Linux container, with namcap, through Toolboxes'
  `aur_build.yml`, and the release waits for it; a nightly build on `main` as
  the predicted next version warms its compiler cache
  ([ci.md](ci.md)). After publication, Toolboxes
  opens a pull request on the maintainer's Codeberg repository that bumps the
  version, checksum and `.SRCINFO`; the maintainer merges it and pushes to the
  AUR. Toolboxes' `aur/README.md` describes the recipe copy, its sync with
  Codeberg and the token.
- **Publication:** once the images are pushed and all four assets are attached,
  publishes the draft release. A Windows-only or Debian-only manual run doesn't
  publish: publish that draft by hand.

- **Documentation:** the website's `sync-docs.yml` copies the public docs at
  the tag into a new version of [gufo.blog/docs](https://gufo.blog/docs),
  keeping the 10 newest releases, and deploys the site. Between releases,
  `docs-website.yml` refreshes the site's `development` version whenever a
  push to `main` changes the public docs.

Uploading to the Gufo release needs the release GitHub App, installed on Gufo
with Contents write, through `RELEASE_APP_CLIENT_ID` and
`RELEASE_APP_PRIVATE_KEY` in Toolboxes. Uploads never overwrite existing
assets; the workflow's manual inputs rebuild one release, or only its Windows or
Debian assets, for recovery. With immutable releases enabled, recovery works
only while the release is still a draft: a published release's assets are final.

## Extension API versioning

The extension API is versioned separately and sits outside Gufo's release
surface: an extension API break alone doesn't need `!`, while a CLI, HTTP or
public flake break does. The flake's experimental `extensions` argument is
outside the surface too.

The version is `0.MINOR.REVISION`. A revision only adds; a minor bump may break
source compatibility. Extensions request a floor within one minor series. After
1.0, minor bumps are additive and breaking changes bump the major, with an
adapter for the previous major for at least 60 days where feasible and
configure-time deprecation reports. Compatibility means rebuilding from source;
there is no binary ABI promise. Experimental hooks graduate only by explicit
review after 60 unchanged days. API 1.0 stays gated by the RFC criteria (the
measured text surface, an external pilot, a pinned external compatibility
fixture, five additive features and a real 60-day period); no 1.0 claim is made
today.

**Change records.** Every declaration or contract change in the
[SURFACE](../../include/gufo/ext/SURFACE) closure (forwarded core and cache
headers included), the manifest schema or the public CMake contracts needs the
`ext-api` label and one new, descriptively named record under
`include/gufo/ext/changes/<major>.<minor>/`, as the
[record instructions](../../include/gufo/ext/changes/README.md) describe.
Paths reachable only through the no-promise headers under
`include/gufo/ext/experimental/` and `include/gufo/ext/families/`, listed in
[NO_PROMISE](../../include/gufo/ext/NO_PROMISE), stay in `SURFACE` but need no
label or record and don't advance the revision; a path a versioned header also
reaches keeps the rule. All `SURFACE` paths still feed the extension build ID,
so a module rebuilds when any of them changes.
A fix inside `cmake/GufoExtension.cmake` or `cmake/GufoExtensionDiscovery.cmake`
that changes no contract takes the `ext-api-not-affected` label instead, with
the reason in the PR body; it adds no record and keeps the revision.
Records are never edited, renamed or removed. In-tree extensions are fixed in
the same pull request.

**Revision.** [api-series.json](../../include/gufo/ext/api-series.json) sets
`major`, `minor` and `revision_base`; the revision is `revision_base` plus the
number of records in the active series, excluding `baseline.md`. CMake
generates the version header from it, also without Git metadata. Two parallel
additive pull requests each add a record, and merging both advances the revision
twice with no shared counter to reconcile. Branch revisions are provisional: an
extension that needs an unmerged API pins that Gufo revision and picks its floor
after the merge. A breaking change explicitly advances the series in
`api-series.json` and adds a record in the new series; that transition is
reviewed, never inferred.

```sh
python3 tools/ci/check-extension-api.py --write        # after header or include changes
python3 tools/ci/check-extension-api.py --changelog /tmp/gufo-extension-api-changes.md
```

In pull requests, CI runs `check-extension-api.py --base <base-sha> --labels
<labels>`. Its token check counts inline bodies, initializers and CMake and
schema statements; comments and whitespace don't trigger it.

## Extension selection in builds

| Build | Selection |
| --- | --- |
| `nix build` (`.#default`), CMake presets, Devlab | Discovery: every supported in-tree extension |
| `.#release` | `GUFO_EXTENSIONS_FROM_LOCK=ON`: exactly [extensions.lock](../../extensions.lock) |
| The release-tag Windows ZIP | The lock without the extensions that don't support Windows (`tools/windows/release_lock.py`) |
| Toolboxes images | The default package with the release version; `gufo.override { extensionsFromLock = true; }` would select the lock |

The lock is an exact name list, family dependencies included, validated in
every configure. Hosted CPU checks build a real lock-mode executable and reject
artifact-key, option-name and model-ID collisions between shipped and unshipped
extensions. They don't establish HIP behavior or performance: when a change
affects providers, run the functional, numerical and performance gates on the
shipped lock-mode HIP build as well. [Extension build](extension-build.md)
describes selection in full.

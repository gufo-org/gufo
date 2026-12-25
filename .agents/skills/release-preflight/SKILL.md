---
name: release-preflight
description: Create or refresh the pinned GitHub issue with the checklist to work through before a Gufo release. Reads what reached main since the last release tag, predicts the next version, and fills the checklist template with the models, bug reports and breaking changes that release really needs checked. Use when asked to prepare a release, open the preflight checklist, or find out what is left to check before releasing.
metadata:
  origin: gufo
---

# Release preflight checklist

Produce one pinned issue, `Release preflight: vX.Y.Z`, from
[assets/checklist-template.md](assets/checklist-template.md). It lists what a
maintainer checks by hand before running **Release automation**. This skill
writes the list; it doesn't run the checks, tick boxes or start the release.
[releasing.md](../../../docs/internal/releasing.md) describes the release itself.

## 1. Find the range and the version

Work on current `origin/main`, in a clean checkout:

```sh
git fetch origin main --tags
LAST=$(git tag --list 'v*' --sort=-v:refname | head -1)
git log -z --format=%B "$LAST"..origin/main \
  | python3 tools/ci/next_release_version.py "${LAST#v}"
git log --format='%h %s' "$LAST"..origin/main
```

Stop and say so when there are no commits since the tag. Set `LAST` again in every
new shell.

## 2. Fill the lists

Read the commits, and the pull request behind any whose title doesn't show what
it affects. Keep every top-level point of the template; generate the second
level for this release:

| Point | Second level |
| --- | --- |
| Open bug reports | Open issues that report a crash, hang, wrong output or slowdown, from `gh issue list --state open --limit 200`: number and a few words. Include a bug described inside a tracking issue or an improvement proposal, and name an open pull request that fixes it. Leave out feature requests, accepted limits and flaky tests |
| Benchmarks | The models under "Required" that aren't fresh in `python3 tools/ci/check-benchmarks-fresh.py --release --base "$LAST" --head origin/main --title "chore(main): release X.Y.Z" --labels '[]'`. The command exits 1 when it lists any |
| Pi | Every text model whose own or family code changed. All text models when shared serving, cache, scheduling, sampling or tool-call code changed: the paths of the `shared-*` and `text-serving` rules in `tests/functional/devlab.json`. Loom packages count as one entry |
| Two machines | Models that support `--tp-world-size 2`, with the same rule, then the fixed scenarios of the template |
| Models outside Devlab | Models in `docs/internal/models/` without an entry in `tests/functional/devlab.json`, when their own or shared media code changed |
| Breaking changes | Commits with `!`: pull request number and what changes for users. Add changed defaults and suspected breaking changes without `!`, marked as such |

Use the models' public names, the titles in `docs/models/`; the benchmark check
prints folder names. Write "None" under a point whose list is empty, so
that readers can tell it was checked.

Add a top-level point only when a change in the range needs a manual check that
no existing point covers, for example the first release on a new platform. Name
the pull request. Before adding it, look in the workflows and in
`tests/functional/devlab.json`: what CI or Devlab already checks doesn't belong
here. A new mode of a model that Devlab covers can still need a point.

When the pull request with a model's new benchmarks is merged, tick the model's line
and put the pull request's link at its end.

To give a point to someone, end its line with their GitHub login, such as
`- [ ] Qwen3.8 27B @login`. Assign only people the user names: GitHub may notify
them.

Remove the template's HTML comments and fill in `LAST`, `VERSION`, `COMMIT` (the
short `origin/main` revision) and `DATE`.

## 3. Create or refresh the issue

Look for an existing one first:

```sh
gh issue list --state open --search '"Release preflight" in:title' --json number,title
gh issue create --title "Release preflight: vX.Y.Z" --body-file FILE
gh issue pin NUMBER
```

- **None open:** create the issue and pin it.
- **One open for this release:** read its current body and edit that text. Keep
  ticked boxes, assigned people and points people added, and don't restore points they removed.
  Add what is new since the revision named in the issue. When something changed
  after its box was ticked, untick it and say why in the reply. Update the title
  if the expected version changed, and pin the issue if it isn't.
- **One open for a release that is already out:** ask before closing it. GitHub
  allows three pinned issues; ask before unpinning anything else.

Read the issue back, check the title, the pin and the lists, and reply with the
link, the range, the version with the reason for it, and what stands out.

#!/usr/bin/env python3
"""Fail a release that does not re-measure the models its changes touch.

The release pull request runs the gate with `--release` over everything since
the previous release tag, whatever its title. Ordinary pull requests run it
with `--advisory`: the summary is written, the exit status is always 0. Either
way the gate applies when `--release` is given or when the title's
Conventional type is `perf`, or `feat` with a change to a kernel path from
benchmark-kernel-paths.json. It then maps the
changed measured files (gufo.benchmarks.is_measured) to models:

- Direct: a changed file matches a model's `model.sources` globs in
  docs/internal/models/<model>/benchmarks.json at the head, or lies under a
  src/models/<dir>/ that no model claims. Direct models must be fresh.
- Nearby: a model whose own sources lie in a changed component. Listed only.
  Models that only include a changed component (the include graph of
  tools/ci/review-risk.py) are counted.

A changed file counts only when its content does (tools/ci/code_content.py):
files that differ in comments, spacing, test registration or descriptions alone
are listed and left out.

A run is fresh when it is a `gufo` run new to the head's benchmarks.json (a
new run id, or an existing id with a new version or patch-id) that either

- records `patch_id` equal to the code patch-id of merge-base(base, head)..head
  (gufo.benchmarks.code_patch_id; model-bench records the same value for the
  working copy it measured), or
- has a clean `version` that is a commit of the pull request (head --not base)
  with no later commit changing measured code. A merge counts as changing code
  only when a measured file differs from every parent.

A model is fresh when its fresh runs re-measure its headline numbers: a result
of a fresh run at every point of its highlights (derived from the category
profile, `gufo.benchmarks.highlights`: each point a curve such as prefill over
the canonical depths shows, or a single cell) that the head holds measured, at
depths up to GATE_MAX_DEPTH (131,072; deeper canonical depths, up to the
model's max context, are measured in campaigns and releases, not per pull
request), or, for a model with none measured, a result of a fresh run in one of its
category profile's required suites (`R` or `R-<variant>`). A fresh run on any
platform (the host's `platform`) counts; the summary names it.

The label `benchmarks-not-affected` skips the freshness requirement (give the
reason in the pull request body); unreadable benchmarks.json files still fail.

    check-benchmarks-fresh.py --base REV --head REV --title TITLE --labels JSON [--release | --advisory]
    check-benchmarks-fresh.py --print-patch-id [--base REV] [--head REV]
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gufo import benchmarks as bench  # noqa: E402

KERNEL_PATHS = Path(__file__).resolve().with_name("benchmark-kernel-paths.json")
ESCAPE_LABEL = "benchmarks-not-affected"
MODELS_DIR = "docs/internal/models"
TRIGGER_TYPE = re.compile(r"([a-z]+)(?:\([^)]*\))?!?: ")
MODEL_BENCH = "python3 tools/bench/model-bench.py"
# The deepest highlight point a pull request re-measures; deeper ones belong to campaigns and releases.
GATE_MAX_DEPTH = 131072


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RISK = _load("review_risk", "review-risk.py")
TITLE = _load("check_pr_title", "check-pr-title.py")
CONTENT = _load("code_content", "code_content.py")


def git(repo, *args, check=True, input=None):
    """Raw stdout bytes of a git command, or None when it fails and check is False."""
    result = subprocess.run(["git", "-C", str(repo), "-c", "core.quotePath=false", *args],
                            capture_output=True, input=input)
    if result.returncode:
        if check:
            raise SystemExit(f"git {' '.join(args)} failed: "
                             f"{result.stderr.decode('utf-8', 'surrogateescape').strip()}")
        return None
    return result.stdout


def names(repo, *args):
    """A NUL-separated path list from git (`-z` must be among `args`)."""
    out = git(repo, *args)
    return [p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p]


def revs(repo, *args):
    return git(repo, "rev-list", *args).decode().split()


def glob_regex(pattern):
    """Translate a path glob: `**` spans directories, `*` and `?` stay in one."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out)


def matcher(globs):
    regexes = [glob_regex(g) for g in globs]
    return lambda path: any(r.fullmatch(path) for r in regexes)


def trigger(title, files, kernel=None, release=False):
    """Why the gate runs for this title and change, or None."""
    if release:
        return {"reason": "the release pull request", "kernel_files": []}
    if TITLE.validate(title) is not None:
        return None
    kind = TRIGGER_TYPE.match(title)[1]
    if kind == "perf":
        return {"reason": "`perf` title", "kernel_files": []}
    if kind != "feat":
        return None
    table = kernel or json.loads(KERNEL_PATHS.read_text())
    included, excluded = matcher(table["paths"]), matcher(table.get("exclude", []))
    hits = [p for p in files if included(p) and not excluded(p)]
    if not hits:
        return None
    return {"reason": "`feat` title changing kernel paths", "kernel_files": hits}


def parse_json(raw, rev, path):
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        return {"_error": f"{path} at {rev[:12]} is not JSON: {error}"}


def read_json(repo, rev, path):
    return parse_json(git(repo, "show", f"{rev}:{path}", check=False), rev, path)


def read_blobs(repo, rev, paths):
    """path -> blob bytes (None when absent) at `rev`, from one git process."""
    out = git(repo, "cat-file", "--batch",
              input="".join(f"{rev}:{p}\n" for p in paths).encode("utf-8", "surrogateescape"))
    blobs, pos = {}, 0
    for path in paths:
        end = out.index(b"\n", pos)
        header = out[pos:end]
        pos = end + 1
        if header.endswith((b" missing", b" ambiguous")):
            blobs[path] = None
            continue
        _, kind, size = header.split(b" ")
        blobs[path] = out[pos:pos + int(size)] if kind == b"blob" else None
        pos += int(size) + 1
    return blobs


def load_models(repo, head):
    """Model directories at the head: id -> benchmarks.json (or None)."""
    out = git(repo, "ls-tree", "-z", f"{head}:{MODELS_DIR}", check=False) or b""
    paths = {}
    for entry in out.split(b"\0"):
        meta, _, name = entry.partition(b"\t")
        if meta.split(b" ")[1:2] == [b"tree"]:
            name = name.decode("utf-8", "surrogateescape")
            paths[name] = f"{MODELS_DIR}/{name}/benchmarks.json"
    blobs = read_blobs(repo, head, list(paths.values())) if paths else {}
    return {name: parse_json(blobs[path], head, path) for name, path in paths.items()}


def unchanged_content(repo, base, head, files):
    """The changed measured files whose content still counts as the same."""
    code = [p for p in files if bench.is_measured(p)]
    if not code:
        return []
    start = git(repo, "merge-base", base, head).decode().strip()
    before, after = read_blobs(repo, start, code), read_blobs(repo, head, code)
    return [p for p in code if CONTENT.same_content(p, before[p], after[p])]


def affected(files, models, tracked, graph):
    """Direct, unclaimed, nearby and include-only models of a change.

    `models` maps an id to its `model.sources` globs, `tracked` lists the files
    at the head, and `graph` maps a component to the components including it.
    """
    owners = {m: matcher(globs) for m, globs in models.items()}
    code = [p for p in files if bench.is_measured(p)]
    direct = {m: [p for p in code if own(p)] for m, own in owners.items()}
    direct = {m: hits for m, hits in direct.items() if hits}
    unclaimed = {}
    for path in code:
        parts = PurePosixPath(path).parts
        if len(parts) > 3 and parts[:2] == ("src", "models") and not any(
                own(path) for own in owners.values()):
            unclaimed.setdefault("/".join(parts[:3]), []).append(path)

    changed = {c for p in code if (c := RISK.component(p))}
    reached = set().union(*(graph.get(c, set()) for c in changed)) - changed
    homes = {}
    for path in tracked:
        comp = RISK.component(path)
        if comp in changed or comp in reached:
            for m, own in owners.items():
                if own(path):
                    homes.setdefault(m, set()).add(comp)
    nearby = {m: sorted(c & changed) for m, c in homes.items() if m not in direct and c & changed}
    including = {m for m, c in homes.items() if m not in direct and m not in nearby}
    including |= {c for c in reached if c.startswith("src/models/") and c not in unclaimed
                  and not any(c in comps for comps in homes.values())}
    return direct, unclaimed, nearby, len(including)


def _commit(repo, version):
    if not re.fullmatch(r"[0-9a-f]{7,40}", version):
        return None
    out = git(repo, "rev-parse", "--verify", "-q", f"{version}^{{commit}}", check=False)
    return out.decode().strip() if out else None


def later_code_commits(repo, version, head, base):
    """Commits after `version` in the pull request that change measured code."""
    later = revs(repo, "--full-history", "--no-merges", head, f"^{version}", "--not", base,
                 "--", *bench.CODE_PATHSPEC)
    for merge in revs(repo, "--merges", head, f"^{version}", "--not", base):
        # -c lists only the paths that differ from every parent: a clean merge
        # of main takes each file from one side and lists nothing.
        if names(repo, "diff-tree", "-z", "-c", "-r", "--name-only", "--no-commit-id", merge,
                 "--", *bench.CODE_PATHSPEC):
            later.append(merge)
    return later


def new_gufo_runs(before, after):
    old = (before or {}).get("runs") or {} if "_error" not in (before or {}) else {}
    runs = {}
    for rid, run in ((after or {}).get("runs") or {}).items():
        if not isinstance(run, dict) or run.get("engine") != "gufo":
            continue
        previous = old.get(rid)
        if not isinstance(previous, dict) or any(
                previous.get(k) != run.get(k) for k in ("version", "patch_id", "dirty", "date")):
            runs[rid] = run
    return runs


def _point(suite, params):
    shown = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{suite}[{shown}]" if shown else suite


def coverage(doc, fresh, registry):
    """(needed, missing): what fresh runs must re-measure, and what they do not.

    `fresh` is the set of fresh run ids. Every measured point of the
    model's derived highlights at a depth up to GATE_MAX_DEPTH needs a result
    of a fresh run; without any,
    one result of a fresh run in a required suite of the model's profile is
    enough.
    """
    suites = [s for s in doc.get("suites") or [] if isinstance(s, dict)]
    by_id = {s.get("id"): s for s in suites}

    def results(suite):
        # A fresh TODO or unsupported cell re-measures nothing: the published number stays stale.
        return [r for r in (suite or {}).get("results") or [] if isinstance(r, dict) and r.get("run") in fresh
                and r.get("status") in ("measured", "inconclusive")]

    try:
        shown = bench.highlights(doc, registry)
    except (KeyError, TypeError, AttributeError, ValueError):
        shown = []
    points = {_point(h["suite"], p["params"]): (h["suite"], p["params"])
              for h in shown for p in h["points"] if p["result"] is not None
              and not (isinstance(p["params"].get("depth"), int) and p["params"]["depth"] > GATE_MAX_DEPTH)}
    if points:
        covered = {key for key, (suite, params) in points.items()
                   if any(all((r.get("params") or {}).get(k) == v for k, v in params.items())
                          for r in results(by_id.get(suite)))}
        return list(points), [n for n in points if n not in covered]
    try:
        matches = bench.required_suites(doc, registry)
    except (KeyError, TypeError, AttributeError):
        matches = {}
    if not matches:  # a category without required suites: any suite
        needed, pool = ["any suite"], suites
    else:
        pool = [s for group in matches.values() for s in group]
        needed = [f"one of {', '.join(s['id'] for s in pool) or ', '.join(matches)}"]
    return needed, ([] if any(results(s) for s in pool) else needed)


def freshness(repo, base, head, model, doc, patch_id, changed_files, registry=None):
    """(fresh, detail) for one model with a benchmarks.json."""
    path = f"{MODELS_DIR}/{model}/benchmarks.json"
    measured_before = any(isinstance(r, dict) and r.get("engine") == "gufo"
                          for r in (doc.get("runs") or {}).values())
    first = "" if measured_before else " (no Gufo measurement yet: this is its first)"
    if path not in changed_files:
        return False, "benchmarks.json unchanged" + first
    merge_base = git(repo, "merge-base", base, head).decode().strip()
    runs = new_gufo_runs(read_json(repo, merge_base, path), doc)
    if not runs:
        return False, "benchmarks.json changed but adds no new `gufo` run" + first
    in_pr = set(revs(repo, head, "--not", base))
    notes, fresh = [], {}
    hosts = doc.get("hosts") if isinstance(doc.get("hosts"), dict) else {}
    for rid, run in sorted(runs.items()):
        # Any platform re-measures the model; the summary names which one.
        where = bench.host_platform(hosts.get(run.get("host"))) or "unknown platform"
        if patch_id and run.get("patch_id") == patch_id:
            fresh[rid] = f"run `{rid}` ({where}) matches the code patch-id"
            continue
        full = _commit(repo, str(run.get("version") or ""))
        if full in in_pr and not run.get("dirty"):
            later = later_code_commits(repo, full, head, base)
            if not later:
                fresh[rid] = f"run `{rid}` ({where}) measured `{full[:12]}`, the last code commit"
                continue
            notes.append(f"`{rid}` measured `{full[:12]}`, {len(later)} later code commit(s)")
        else:
            reason = ("dirty working copy" if full in in_pr else
                      "version not in this pull request" if run.get("version") else "no version")
            notes.append(f"`{rid}`: patch-id `{str(run.get('patch_id'))[:12]}`, {reason}")
    if not fresh:
        return False, "stale: " + "; ".join(notes)
    needed, missing = coverage(doc, set(fresh), registry or bench.load_registry())
    which = "; ".join(fresh.values())
    if missing:
        return False, (f"{which}, but no fresh result covers {_short(missing, 4)} "
                       f"(needs {len(needed)} headline point(s))")
    return True, f"{which}; re-measures {_short(needed, 4)}"


def evaluate(base, head, title, labels, repo=ROOT, root=None, kernel=None, release=False,
             advisory=False):
    """The gate's result as a dict; `root` is the source tree at the head. An advisory result
    reports what a release would require; its `ok` still says whether that holds."""
    root = root or repo
    files = names(repo, "diff", "-z", "--name-only", "--no-renames", "--no-relative", "--no-ext-diff",
                  f"{base}...{head}")
    why = trigger(title, files, kernel, release)
    result = {"title": title, "trigger": why, "advisory": advisory, "escaped": ESCAPE_LABEL in labels,
              "files": len(files), "direct": [], "nearby": [], "including": 0, "pending": [],
              "unchanged": [], "errors": []}
    if why is None:
        result["ok"] = True
        return result
    try:
        patch_id = bench.code_patch_id(repo, head, base)
    except bench.PatchIdError as error:
        raise SystemExit(str(error)) from error
    result["patch_id"] = patch_id
    docs, sources = {}, {}
    for model, data in sorted(load_models(repo, head).items()):
        if data is None:
            result["pending"].append(model)
        elif "_error" in data:
            result["errors"].append(data["_error"])
        else:
            globs = (data.get("model") or {}).get("sources") or []
            if not globs:
                result["errors"].append(f"{MODELS_DIR}/{model}/benchmarks.json has no model.sources")
            docs[model], sources[model] = data, globs
    registry = bench.load_registry()
    tracked = names(repo, "ls-tree", "-z", "-r", "--name-only", head, "--", "src", "include")
    result["unchanged"] = unchanged_content(repo, base, head, files)
    skipped = set(result["unchanged"])
    direct, unclaimed, nearby, including = affected([p for p in files if p not in skipped], sources, tracked,
                                                    RISK.include_graph(root))
    changed = set(files)
    for model, hits in sorted(direct.items()):
        fresh, detail = freshness(repo, base, head, model, docs[model], patch_id, changed, registry)
        runner = git(repo, "cat-file", "-e", f"{head}:{MODELS_DIR}/{model}/artifacts/bench.json",
                     check=False) is not None
        result["direct"].append({"model": model, "files": hits, "fresh": fresh, "detail": detail,
                                 "category": (docs[model].get("model") or {}).get("category"),
                                 "runner": runner})
    for comp, hits in sorted(unclaimed.items()):
        result["direct"].append({"model": comp, "files": hits, "fresh": False, "category": None,
                                 "detail": "no benchmarks.json claims these sources; the model "
                                           "needs one whose `model.sources` covers them"})
    for model, comps in sorted(nearby.items()):
        fresh, detail = freshness(repo, base, head, model, docs[model], patch_id, changed, registry)
        result["nearby"].append({"model": model, "through": comps, "fresh": fresh, "detail": detail})
    result["including"] = including
    stale = any(not d["fresh"] for d in result["direct"])
    result["ok"] = not result["errors"] and (result["escaped"] or not stale)
    return result


def _short(items, limit=3):
    shown = ", ".join(f"`{i}`" for i in items[:limit])
    return shown + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def fix_command(entry):
    model = entry["model"]
    if model.startswith("src/"):
        return (f"# {model}: add {MODELS_DIR}/<model>/benchmarks.json with "
                f"model.sources [\"{model}/**\"], then measure it")
    if entry.get("runner"):
        return f"{MODEL_BENCH} --model {model} --gufo result/bin/gufo run --target gufo"
    return (f"{MODEL_BENCH} --model {model} record --input <gufo-benchmark-record/1 results>.json"
            f"  # {entry['category'] or 'unknown category'}, no bench.json: measure with its own tool")


def markdown(result):
    lines = ["## Benchmark freshness", ""]
    if result.get("advisory"):
        lines += ["Advisory: only the release pull request must pass this check; it re-measures "
                  "every model changed since the previous release.", ""]
    why = result["trigger"]
    if why is None:
        lines.append("Not triggered: the title is not `perf`, and not `feat` with a kernel change.")
        return "\n".join(lines) + "\n"
    reason = why["reason"]
    if why["kernel_files"]:
        reason += ": " + _short(why["kernel_files"])
    lines += [f"Triggered by {reason}.", "",
              f"Code patch-id: `{result.get('patch_id') or 'none (no measured code change)'}`", ""]
    if result["direct"]:
        lines += ["### Required: models whose sources changed", "",
                  "| Model | Changed sources | Status |", "| --- | --- | --- |"]
        for d in result["direct"]:
            mark = "fresh" if d["fresh"] else "**not fresh**"
            lines.append(f"| `{d['model']}` | {_short(d['files'])} | {mark}: {d['detail']} |")
        lines.append("")
    else:
        lines += ["No model's `model.sources` match the changed files.", ""]
    if result["unchanged"]:
        lines += [f"Not counted, only comments, spacing, test registration or descriptions changed: "
                  f"{_short(result['unchanged'], 5)}.", ""]
    if result["nearby"]:
        lines += ["### Advisory: models with sources in a changed component", "",
                  "| Model | Component | Status |", "| --- | --- | --- |"]
        for d in result["nearby"]:
            mark = "fresh" if d["fresh"] else "not fresh"
            lines.append(f"| `{d['model']}` | {_short(d['through'])} | {mark}: {d['detail']} |")
        lines.append("")
    if result["including"]:
        lines += [f"Advisory: {result['including']} more model(s) include a changed component.", ""]
    if result["pending"]:
        lines += ["Models without `benchmarks.json` yet: " + _short(result["pending"], 20) + ".", ""]
    for error in result["errors"]:
        lines.append(f"- Error (the label does not skip it): {error}")
    if result["errors"]:
        lines.append("")
    stale = [d for d in result["direct"] if not d["fresh"]]
    if stale:
        lines += ["### How to fix", "",
                  "Re-measure each required model on the pull request's final code, covering every "
                  "measured point of its highlights (the category profile's headline curves and cells; "
                  "without any: one of its profile's required suites), then commit the updated "
                  "`docs/internal/models/<model>/benchmarks.json`:", "", "```sh"]
        lines += [fix_command(d) for d in stale]
        lines += ["```", "",
                  "model-bench records the code patch-id of the working copy it measures "
                  "(`--base`, default `origin/main`); check it with "
                  "`python3 tools/ci/check-benchmarks-fresh.py --print-patch-id`. Committing only "
                  "the results keeps the run fresh.", "",
                  f"If the change cannot affect these models' numbers, add the label "
                  f"`{ESCAPE_LABEL}` and give the reason in the pull request body.", ""]
    if result["escaped"] and stale and not result["errors"]:
        lines += [f"PASS: skipped by the `{ESCAPE_LABEL}` label.", ""]
    else:
        lines += ["PASS" if result["ok"] else
                  "NOT FRESH (advisory; the release requires it)" if result.get("advisory") else
                  "FAIL", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main", help="Base revision (default: origin/main)")
    parser.add_argument("--head", default=None,
                        help="Head revision (default: HEAD; the working copy with --print-patch-id)")
    parser.add_argument("--title", help="pull request title")
    parser.add_argument("--labels", default="[]", help="JSON list of label names")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Git repository")
    parser.add_argument("--root", type=Path, help="Source tree at the head (default: --repo)")
    parser.add_argument("--print-patch-id", action="store_true",
                        help="print the code patch-id and exit")
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true",
                      help="apply the gate whatever the title (the release pull request)")
    mode.add_argument("--advisory", action="store_true",
                      help="report only: exit 0 even when a model is not fresh")
    args = parser.parse_args(argv)
    if args.print_patch_id:
        try:
            print(bench.code_patch_id(args.repo, args.head, args.base) or "")
        except bench.PatchIdError as error:
            raise SystemExit(str(error)) from error
        return 0
    if args.title is None:
        parser.error("--title is required")
    labels = json.loads(args.labels)
    if not isinstance(labels, list):
        parser.error("--labels must be a JSON list")
    result = evaluate(args.base, args.head or "HEAD", args.title, labels, args.repo, args.root,
                      release=args.release, advisory=args.advisory)
    text = json.dumps(result, indent=2) + "\n" if args.json else markdown(result)
    sys.stdout.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown(result))
    return 0 if result["ok"] or args.advisory else 1


if __name__ == "__main__":
    raise SystemExit(main())

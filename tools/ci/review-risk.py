#!/usr/bin/env python3
"""Write a review guide for a change: risk ranking, touched components and checks.

The guide is a triage aid, never a merge gate. Everything is recomputed from Git
history, the include graph and the test tree on each run, so it follows merged
PRs without stored data:

- Risk: a logistic ranking from the code lines changed and the earlier fixes to
  the same files, fitted on merged PRs. A PR is "followed by a fix" when fix or
  revert commits within FIX_WINDOW_DAYS change at least MIN_BLAMED_LINES of the
  lines it wrote (SZZ: `git blame` of the lines each fix deletes or changes).
  The guide prints the ranking's AUC on the newest third of settled PRs, fitted
  on the older ones; near 0.5 the ranking is noise.
- Fix rate: per component, lines later blamed by fixes per 1000 lines changed.
- Blast radius: components and models that include a touched component.
- Checks: CTest tests of the mirrored tests/<layer>/<component>/ directories
  (a model's own src/models/<model>/tests/),
  functional suites from tests/functional/impact.py, and reviewed checks from
  tools/ci/review-checks.json.

History follows renames (unlimited rename detection, then unique file names),
so moves such as the src/core split keep per-file history.

    review-risk.py [--base REV] [--head REV] [--json]
"""

import argparse
import bisect
import collections
import fnmatch
import importlib.util
import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
CHECKS = Path(__file__).resolve().with_name("review-checks.json")
HISTORY_DAYS = 180
FIX_WINDOW_DAYS = 30
BACKTEST_SHARE = 1 / 3
MIN_BLAMED_LINES = 3
MIN_COMPONENT_PRS = 8
CODE = re.compile(r"\.(c|cc|cpp|h|hpp|hip|inc|rs|py|cmake|nix)$|(^|/)CMakeLists\.txt$")
BLAMED = re.compile(r"\.(c|cc|cpp|h|hpp|hip|inc|rs)$")
LAYERS = ("protocol", "formats", "runtime", "platform", "serving", "tooling", "ext",
          "models", "families")
DAY = 86400


def git(*args, root=ROOT):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


def component(path):
    """The source component that owns `path`, or None outside src/ and include/."""
    parts = PurePosixPath(path).parts
    if len(parts) >= 3 and parts[0] == "src" and parts[1] in LAYERS + ("cli",):
        return "/".join(parts[:3]) if len(parts) > 3 else "/".join(parts[:2])
    if path.startswith("include/gufo/ext/"):
        return "include/gufo/ext"
    return None


def is_code(path):
    # The root CMakeLists.txt registers every test, so it would count in every PR.
    return (bool(CODE.search(path)) and path != "CMakeLists.txt"
            and not path.startswith("tests/") and "/tests/" not in path)


def commit_type(subject):
    if subject.lower().startswith("revert"):
        return "revert"
    match = re.match(r"([a-z]+)(\([^)]*\))?!?:", subject)
    return match[1] if match else "other"


class History:
    """First-parent history before `base`, with paths renamed to their names at `base`."""

    def __init__(self, base, days=HISTORY_DAYS, root=ROOT):
        self.root = root
        end = int(git("show", "-s", "--format=%ct", base, root=root))
        since = f"--since={end - days * DAY}"
        log = git("log", base, "--first-parent", since, "--numstat", "--no-renames",
                  "--format=@@%H\t%ct\t%s", root=root)
        self.commits = []
        for line in log.splitlines():
            if line.startswith("@@"):
                sha, time, subject = line[2:].split("\t", 2)
                self.commits.append({"sha": sha, "time": int(time), "subject": subject,
                                     "type": commit_type(subject), "files": {}})
            elif line.strip() and self.commits:
                added, deleted, path = line.split("\t", 2)
                lines = sum(int(n) for n in (added, deleted) if n != "-")
                self.commits[-1]["files"][path] = lines
        self.commits.reverse()  # oldest first
        self.end = end
        self.names = self._renames(base, since)
        for commit in self.commits:
            commit["files"] = {self.name(p): n for p, n in commit["files"].items()}

    def _renames(self, base, since):
        """Map each old path to its name at `base`, following rename chains."""
        log = git("-c", "diff.renameLimit=0", "log", base, "--first-parent", since, "-M40%",
                  "--name-status", "--diff-filter=R", "--format=@@%H", root=self.root)
        names = {}
        for block in log.split("@@"):  # newest first
            for line in block.splitlines():
                if line.startswith("R"):
                    _, old, new = line.split("\t")
                    names[old] = names.get(new, new)
        tracked = git("ls-tree", "-r", "--name-only", base, root=self.root).split("\n")
        self.present = set(tracked)
        self.basenames = collections.defaultdict(list)
        for path in tracked:
            self.basenames[path.rsplit("/", 1)[-1]].append(path)
        return names

    def name(self, path):
        path = self.names.get(path, path)
        if path in self.present or not path.startswith("src/"):
            return path
        # File names are unique under src/, so a lone match is the same file.
        matches = self.basenames.get(path.rsplit("/", 1)[-1], [])
        return matches[0] if len(matches) == 1 else path

    def blame_fixes(self):
        """Blamed lines per (introducing commit, path) from each fix's deleted lines."""
        index = {c["sha"]: c for c in self.commits}
        fixes = [c for c in self.commits if c["type"] in ("fix", "revert")]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(self._blame, fixes))
        blamed = collections.Counter()
        for fix, hits in zip(fixes, results):
            for (sha, path), lines in hits.items():
                source = index.get(sha)
                if source and fix["time"] - source["time"] <= FIX_WINDOW_DAYS * DAY:
                    blamed[sha, self.name(path)] += lines
        return blamed

    def _blame(self, fix):
        diff = git("diff", "-U0", "--no-renames", fix["sha"] + "^", fix["sha"], root=self.root)
        ranges, path = collections.defaultdict(list), None
        for line in diff.splitlines():
            if line.startswith("--- "):
                path = line[6:] if line.startswith("--- a/") else None
            elif line.startswith("@@") and path and BLAMED.search(path):
                start, count = re.match(r"@@ -(\d+)(?:,(\d+))?", line).groups()
                count = 1 if count is None else int(count)
                if count:
                    ranges[path].append((int(start), int(start) + count - 1))
        hits = collections.Counter()
        for path, spans in ranges.items():
            args = [arg for a, b in spans for arg in ("-L", f"{a},{b}")]
            try:
                out = git("blame", "--porcelain", "-w", *args, fix["sha"] + "^", "--", path,
                          root=self.root)
            except subprocess.CalledProcessError:
                continue
            for line in out.splitlines():
                match = re.match(r"([0-9a-f]{40}) \d+ \d+", line)
                if match:
                    hits[match[1], path] += 1
        return hits


def features(files, fix_counts):
    code = {p: n for p, n in files.items() if is_code(p)}
    return {"lines": sum(code.values()), "prior_fixes": sum(fix_counts[p] for p in code)}


def vector(row):
    return [math.log1p(row["lines"]), math.log1p(row["prior_fixes"])]


def fit(rows, iterations=2000, rate=0.5, l2=1e-3):
    """Logistic regression on standardized features; returns a scoring function."""
    xs = [vector(r) for r in rows]
    mean = [sum(c) / len(xs) for c in zip(*xs)]
    std = [(sum((v - m) ** 2 for v in c) / len(xs)) ** 0.5 or 1 for c, m in zip(zip(*xs), mean)]
    zs = [[(v - m) / s for v, m, s in zip(x, mean, std)] for x in xs]
    ys = [r["followed_by_fix"] for r in rows]
    weights, bias = [0.0] * len(mean), 0.0
    for _ in range(iterations):
        grad, grad_bias = [l2 * w for w in weights], 0.0
        for z, y in zip(zs, ys):
            error = 1 / (1 + math.exp(-(bias + sum(w * v for w, v in zip(weights, z))))) - y
            grad_bias += error / len(zs)
            grad = [g + error * v / len(zs) for g, v in zip(grad, z)]
        weights = [w - rate * g for w, g in zip(weights, grad)]
        bias -= rate * grad_bias
    return lambda row: bias + sum(w * (v - m) / s for w, v, m, s in
                                  zip(weights, vector(row), mean, std))


def auc(scores, labels):
    pos = sorted(s for s, y in zip(scores, labels) if y)
    neg = sorted(s for s, y in zip(scores, labels) if not y)
    if not pos or not neg:
        return None
    wins = sum(bisect.bisect_left(neg, s) + 0.5 * (bisect.bisect_right(neg, s) -
                                                   bisect.bisect_left(neg, s)) for s in pos)
    return wins / (len(pos) * len(neg))


def history_model(history):
    """Rows of merged PRs, per-component fix rates and the fitted ranking."""
    blamed = history.blame_fixes()
    per_commit = collections.Counter()
    for (sha, _), lines in blamed.items():
        per_commit[sha] += lines
    fix_counts, rows = collections.Counter(), []
    stats = collections.defaultdict(lambda: {"lines": 0, "blamed": 0, "prs": 0})
    for commit in history.commits:
        row = features(commit["files"], fix_counts)
        if commit["type"] in ("fix", "revert"):
            for path in commit["files"]:
                fix_counts[path] += 1
        settled = history.end - commit["time"] > FIX_WINDOW_DAYS * DAY
        if not row["lines"] or not settled:
            continue
        row.update(time=commit["time"], followed_by_fix=per_commit[commit["sha"]] >= MIN_BLAMED_LINES)
        rows.append(row)
        touched = set()
        for path, lines in commit["files"].items():
            name = component(path)
            if name and BLAMED.search(path):
                stats[name]["lines"] += lines
                stats[name]["blamed"] += blamed[commit["sha"], path]
                touched.add(name)
        for name in touched:
            stats[name]["prs"] += 1
    # Fit on older PRs, test on the newest settled ones.
    split = int(len(rows) * (1 - BACKTEST_SHARE))
    train, test = rows[:split], rows[split:]
    backtest = None
    if len(train) > 50 and len(test) > 20:
        score = fit(train)
        backtest = auc([score(r) for r in test], [r["followed_by_fix"] for r in test])
    score = fit(rows)
    rates = {name: 1000 * s["blamed"] / s["lines"] for name, s in stats.items()
             if s["lines"] and s["prs"] >= MIN_COMPONENT_PRS}
    return {"rows": rows, "score": score, "backtest_auc": backtest, "stats": stats,
            "rates": rates, "fix_counts": fix_counts}


def include_graph(root=ROOT):
    """Map each component to the components that include it, transitively."""
    headers = {}
    for path in root.glob("src/**/include/gufo/*.h"):
        headers["gufo/" + path.name] = component(path.relative_to(root).as_posix())
    direct = collections.defaultdict(set)
    for path in list(root.glob("src/**/*")) + list(root.glob("include/**/*")):
        if path.suffix not in {".c", ".cc", ".cpp", ".h", ".hpp", ".hip", ".inc"}:
            continue
        rel = path.relative_to(root).as_posix()
        owner = component(rel)
        if not owner or "/tests/" in rel:
            continue
        for include in re.findall(r'#\s*include\s*[<"]([^">]+)[">]', path.read_text(errors="ignore")):
            target = (component(include) if include.startswith("src/") else
                      "include/gufo/ext" if include.startswith("gufo/ext/") else headers.get(include))
            if target and target != owner:
                direct[target].add(owner)
    closure = {}
    for start in direct:
        seen, stack = set(), [start]
        while stack:
            for user in direct.get(stack.pop(), ()):
                if user not in seen:
                    seen.add(user)
                    stack.append(user)
        closure[start] = seen - {start}
    return closure


GUFO_ADD_TEST_KEYWORDS = {"SOURCES", "LIBS", "INCLUDES", "LABELS", "ARGS", "TIMEOUT", "PROCESSORS",
                          "SKIP_RETURN_CODE", "PROPERTIES"}


def cmake_tests(root=ROOT):
    """Map each CTest name to its test sources and labels."""
    executables, tests, labels = {}, {}, collections.defaultdict(set)
    files = [root / "CMakeLists.txt", *root.glob("cmake/*.cmake"), *root.glob("tests/**/CMakeLists.txt"),
             *root.glob("src/**/CMakeLists.txt"), *root.glob("src/models/*/extension.cmake")]
    parsed = []
    for cmake in files:
        text = re.sub(r"#[^\n]*", "", cmake.read_text(errors="ignore"))
        here = cmake.parent.relative_to(root).as_posix()

        # extension.cmake paths are relative to the extension root, even tests/.
        extension = cmake.name == "extension.cmake"

        def resolve(token, here=here, extension=extension):
            for prefix in ("${PROJECT_SOURCE_DIR}/", "${CMAKE_SOURCE_DIR}/"):
                if token.startswith(prefix):
                    return token[len(prefix):]
            if token.startswith("${CMAKE_CURRENT_SOURCE_DIR}/"):
                token = token.split("/", 1)[1]
                return token if here == "." else f"{here}/{token}"
            if here == "." or (not extension and token.startswith(("tests/", "src/"))):
                return token
            return f"{here}/{token}"

        for name, body in re.findall(r"add_executable\(\s*(\S+)\s+([^)]*)\)", text):
            executables[name] = {resolve(t) for t in body.split() if "." in t}
        # gufo_extension_target(NAME <name> SOURCES ... LINK_LIBRARIES ...) in extension.cmake
        for name, body in re.findall(r"\bgufo_extension_target\(\s*NAME\s+(\S+)\s+([^)]*)\)", text):
            sources = re.search(r"\bSOURCES\s+(.*?)(?:\b[A-Z][A-Z_]+\b\s|$)", body, re.S)
            executables[name] = {resolve(t) for t in (sources[1].split() if sources else ())
                                 if "." in t}
        # gufo_add_test(<name> SOURCES ... LABELS ...) (cmake/GufoTests.cmake)
        for name, body in re.findall(r"\bgufo_add_test\(\s*([\w.-]+)\s+([^)]*)\)", text):
            sections, key = collections.defaultdict(list), None
            for token in body.split():
                if token in GUFO_ADD_TEST_KEYWORDS:
                    key = token
                elif key:
                    sections[key].append(token)
            executables[name] = {resolve(t) for t in sections["SOURCES"] if "." in t}
            tests[name] = set(executables[name])
            labels[name] |= set(sections["LABELS"])
        parsed.append((text, resolve))
    for text, resolve in parsed:
        for name, body in re.findall(r"add_test\(\s*NAME\s+(\S+)\s+COMMAND\s+([^)]*)\)", text):
            if "${" in name:  # a helper's own registration
                continue
            sources = set()
            for token in body.split():
                exe = re.sub(r"\$<TARGET_FILE:([^>]+)>", r"\1", token)
                sources |= executables.get(exe, set())
                if token.endswith(".py"):
                    sources.add(resolve(token))
            tests[name] = sources
        for names, body in re.findall(r"set_tests_properties\(([^)]*?)PROPERTIES([^)]*)\)", text):
            match = re.search(r'LABELS\s+"([^"]+)"', body)
            if match:
                for name in names.split():
                    labels[name] |= set(match[1].split(";"))
    return {name: {"sources": sources, "labels": labels[name]} for name, sources in tests.items()}


def mirror(name):
    """The test directory of a component; a model keeps its tests in src/models/<model>/tests/."""
    if name.startswith("src/models/"):
        return name + "/tests/"
    return "tests/" + name[len("src/"):] + "/" if name.startswith("src/") else None



def component_tests(names, tests):
    """CTest names whose sources live in the mirrored test directories."""
    found = collections.defaultdict(set)
    for test, info in tests.items():
        for name in names:
            prefix = mirror(name)
            if prefix and any(s.startswith(prefix) for s in info["sources"]):
                found[name].add(test)
    return found


def touched_crates(paths, root=ROOT):
    """Cargo package names of the crates that own the changed paths."""
    crates = {}
    for path in paths:
        for parent in PurePosixPath(path).parents:
            manifest = root / parent / "Cargo.toml"
            if str(parent).startswith("src/") and manifest.is_file():
                match = re.search(r'^name\s*=\s*"([^"]+)"', manifest.read_text(), re.M)
                if match:
                    crates.setdefault(component(f"{parent}/Cargo.toml"), set()).add(match[1])
                break
    return crates


def reviewed_checks(paths, table):
    checks = []
    for entry in table["checks"]:
        hit = sorted(p for p in paths if any(fnmatch.fnmatchcase(p, g) for g in entry["paths"]))
        if hit and entry.get("check"):
            checks.append({"check": entry["check"], "paths": hit})
    return checks


def functional_plan(paths, root=ROOT):
    spec = importlib.util.spec_from_file_location("impact", root / "tests/functional/impact.py")
    impact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impact)
    manifest = json.loads((root / "tests/functional/impact.json").read_text())
    return impact.plan(manifest, paths, tier="pr")


def tier(rate, rates):
    ordered = sorted(rates.values())
    if rate is None or len(ordered) < 3:
        return "few data"
    position = bisect.bisect_left(ordered, rate) / len(ordered)
    return "high" if position >= 2 / 3 else "medium" if position >= 1 / 3 else "low"


def review(base, head, root=ROOT, repo=None, history_rev=None):
    repo = repo or root
    diff = git("diff", "--numstat", "--no-renames", base, head, root=repo)
    files = {}
    for line in diff.splitlines():
        added, deleted, path = line.split("\t", 2)
        files[path] = sum(int(n) for n in (added, deleted) if n != "-")
    # Replaying an older change against later history maps its paths to their
    # later names; by default the history ends at the base.
    history = History(history_rev or base, root=repo)
    files = {history.name(p): n for p, n in files.items()}
    model = history_model(history)
    change = features(files, model["fix_counts"])
    scores = sorted(model["score"](r) for r in model["rows"])
    percentile = bisect.bisect_left(scores, model["score"](change)) / len(scores)
    level = "high" if percentile >= 0.85 else "medium" if percentile >= 0.5 else "low"
    lines = sorted(r["lines"] for r in model["rows"])
    fixes = sorted(r["prior_fixes"] for r in model["rows"])
    graph = include_graph(root)
    names = sorted({c for p in files if is_code(p) and (c := component(p))})
    components = []
    for name in names:
        users = graph.get(name, set())
        rate = model["rates"].get(name)
        components.append({
            "component": name, "fix_rate": rate, "tier": tier(rate, model["rates"]),
            "prs": model["stats"][name]["prs"] if name in model["stats"] else 0,
            "included_by": len(users), "models": sorted(u.split("/")[2] for u in users
                                                         if u.startswith("src/models/"))})
    tests = cmake_tests(root)
    crates = touched_crates([p for p in files if is_code(p)], root)
    found = component_tests(names, tests)
    table = json.loads((root / "tools/ci/review-checks.json").read_text())
    plan = functional_plan(sorted(files), root)
    hot = sorted(((model["fix_counts"][p], p) for p in files if is_code(p)),
                 reverse=True)
    return {
        "level": level, "percentile": percentile, "backtest_auc": model["backtest_auc"],
        "history_prs": len(model["rows"]), "lines": change["lines"],
        "prior_fixes": change["prior_fixes"], "median_lines": lines[len(lines) // 2],
        "median_prior_fixes": fixes[len(fixes) // 2], "components": components,
        "tests": {name: sorted(t) for name, t in found.items()},
        "gpu_tests": sorted(t for ts in found.values() for t in ts
                            if tests[t]["labels"] & {"gpu", "hip", "rdna35"}),
        "crates": sorted(c for cs in crates.values() for c in cs),
        "untested": [n for n in names if n.startswith("src/") and not found.get(n)
                     and n not in crates],
        "functional": sorted({(r["profile"], r["suite"]) for r in plan["selected"]}),
        "obligations": sorted({o["check"] for o in plan["obligations"]}),
        "checks": reviewed_checks(sorted(files), table),
        "hot_files": [{"path": p, "fixes": n} for n, p in hot[:5] if n],
    }


def test_filter(names):
    """A ctest -R pattern for whole tests; a doctest suite registers <name>.<case>."""
    return rf"^({'|'.join(names)})(\.|$)"


def markdown(result):
    pct = round(100 * result["percentile"])
    auc_text = (f"backtest AUC {result['backtest_auc']:.2f} on the newest third"
                if result["backtest_auc"] is not None else "too little history for a backtest")
    out = [f"## Review guide: {result['level']} risk ({pct}th percentile)", "",
           f"<sub>Ranked by code lines changed and earlier fixes to the same files, against "
           f"{result['history_prs']} merged PRs from the last {HISTORY_DAYS} days ({auc_text}). "
           f"A triage aid, not a merge gate.</sub>", "",
           "| | This PR | Median merged PR |", "| --- | ---: | ---: |",
           f"| Code lines changed | {result['lines']} | {result['median_lines']} |",
           f"| Earlier fixes to these files | {result['prior_fixes']} | "
           f"{result['median_prior_fixes']} |", ""]
    if result["components"]:
        out += ["### Touched components", "",
                "| Component | Fix rate | Merged PRs | Included by |", "| --- | --- | ---: | --- |"]
        for c in result["components"]:
            rate = f"{c['fix_rate']:.0f}/kLOC ({c['tier']})" if c["fix_rate"] is not None else c["tier"]
            users = f"{c['included_by']} components"
            if c["models"]:
                users += f", models: {', '.join(c['models'])}"
            out.append(f"| `{c['component']}` | {rate} | {c['prs']} | {users} |")
        out += ["", "<sub>Fix rate: lines later changed by fixes within "
                f"{FIX_WINDOW_DAYS} days, per 1000 lines changed.</sub>", ""]
    out += ["### Verify", ""]
    cpu = sorted({t for ts in result["tests"].values() for t in ts} - set(result["gpu_tests"]))
    if cpu:
        out.append(f"- [ ] Component tests: `ctest --preset cpu-test -R '{test_filter(cpu)}'`")
    if result["gpu_tests"]:
        out.append(f"- [ ] GPU component tests: `ctest --preset gpu-full -R '{test_filter(result['gpu_tests'])}'`")
    if result["crates"]:
        out.append(f"- [ ] Rust tests: `cargo test {' '.join('-p ' + c for c in result['crates'])}`")
    for name in result["untested"]:
        out.append(f"- [ ] `{name}` has no tests in `{mirror(name)}`: check the change is covered.")
    for check in result["checks"]:
        out.append(f"- [ ] {check['check']}")
    for obligation in result["obligations"]:
        out.append(f"- [ ] {obligation}")
    if result["functional"]:
        profiles = collections.defaultdict(list)
        for profile, suite in result["functional"]:
            profiles[profile].append(suite)
        out += ["", "<details><summary>Functional suites devlab selects "
                f"({len(result['functional'])})</summary>", ""]
        groups = collections.defaultdict(list)
        for profile, suites in sorted(profiles.items()):
            groups[tuple(suites)].append(profile)
        out += [f"- {', '.join(f'`{p}`' for p in group)}: {', '.join(suites)}"
                for suites, group in groups.items()]
        out += ["", "</details>"]
    if result["hot_files"]:
        out += ["", "### Often-fixed files", ""]
        out += [f"- `{h['path']}`: {h['fixes']} fixes in {HISTORY_DAYS} days"
                for h in result["hot_files"]]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="Base revision (default: merge base with origin/main)")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--root", type=Path, default=ROOT, help="Source tree at the head")
    parser.add_argument("--repo", type=Path, help="Git repository (default: --root)")
    parser.add_argument("--history", help="Revision where history ends (default: --base); "
                        "replays an older change against later history")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    repo = args.repo or args.root
    base = args.base or git("merge-base", "origin/main", args.head, root=repo).strip()
    result = review(base, args.head, args.root, repo, args.history)
    sys.stdout.write(json.dumps(result, indent=2) + "\n" if args.json else markdown(result))


if __name__ == "__main__":
    main()

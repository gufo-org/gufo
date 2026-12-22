#!/usr/bin/env python3
"""Check the source layout rules recorded in tools/ci/source-layout.json.

- Language mixing: no directory under src/ directly holds Rust and C++ sources.
  A component with both is a crate whose C++ facade lives in a child directory.
- Duplicate names: a new C++ source must not reuse the file name of a C++
  source in another directory; quoted includes and searches then name one file.
  Names that existed already are listed in the baseline with their paths.
  Rust modules are exempt: the crate disambiguates `error.rs` or `ffi.rs`.
- Test mirror: tests/<layer>/<component>/ names an existing src/<layer>/<component>/,
  so a source path predicts its test path. A model's tests live in
  src/models/<model>/tests/, never tests/models/; tests/families/ follows its
  own tree, and the shared test directories in NOT_MIRRORED are exempt.
- File size: a source over the line limit must not grow. Files that were over
  it are listed in the baseline with their current length as their cap. C++
  tests under tests/ and src/models/<model>/tests/ count too, even though the
  rest of src/models/ is excluded (vendored code does not), so a suite is
  split by topic before it becomes a monolith.

Duplicate names and file size are ratchets: the baseline only records what
existed, so only regressions fail. A moved file fails at its new path until
the baseline names it. Entries for files that no longer exist are reported as
notes; --tighten removes them and lowers caps after files shrink. It never
raises a cap or adds a name.
"""

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).resolve().with_name("source-layout.json")
RUST = {".rs"}
CPP = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hip", ".hpp", ".inc"}


# Test directories that hold shared harnesses rather than one component's tests.
NOT_MIRRORED = {"extensions", "families", "fixtures", "functional", "support", "tools"}


def tracked_files(root, directory):
    """Return the tracked files under `directory`, as POSIX paths."""
    try:
        output = subprocess.run(["git", "-C", str(root), "ls-files", "-z", directory],
                                check=True, capture_output=True).stdout.decode()
        paths = [path for path in output.split("\0") if path]
    except (OSError, subprocess.CalledProcessError):
        # Source trees without Git metadata (the Nix build) scan the files.
        paths = [path.relative_to(root).as_posix()
                 for path in (root / directory).rglob("*") if path.is_file()]
    return sorted(path for path in paths if (root / path).is_file())


def tracked_sources(root):
    """Return the tracked Rust and C++ sources under src/, as POSIX paths."""
    return [path for path in tracked_files(root, "src") if Path(path).suffix in RUST | CPP]


def tracked_test_sources(root):
    """Return the tracked C++ test sources under tests/, without vendored code."""
    return [path for path in tracked_files(root, "tests")
            if Path(path).suffix in CPP and "/vendor/" not in path]


def mirror_violations(root, tests):
    """Test directories that name no source directory."""
    missing, models = set(), False
    for path in tests:
        parts = Path(path).parts
        if len(parts) >= 2 and parts[1] == "models":
            models = True
            continue
        if len(parts) < 3 or parts[1] in NOT_MIRRORED:
            continue
        mirrored = parts[1:3] if len(parts) > 3 else parts[1:2]
        if not (root / "src").joinpath(*mirrored).is_dir():
            missing.add("/".join(mirrored))
    return [f"tests/{directory}/ has no src/{directory}/. Put a component's tests in "
            f"tests/<layer>/<component>/, matching its source directory."
            for directory in sorted(missing)] + (
        ["tests/models/ holds files. Put a model's tests in src/models/<model>/tests/, "
         "with the model."] if models else [])


def excluded(path, prefixes):
    return any(path.startswith(prefix) for prefix in prefixes)


def model_test(path):
    """A C++ test source of a model, under src/models/<model>/tests/."""
    parts = Path(path).parts
    return (len(parts) > 4 and parts[:2] == ("src", "models") and parts[3] == "tests"
            and Path(path).suffix in CPP and "vendor" not in parts)


def language_mixing(sources):
    """Directories that directly hold both Rust and C++ sources."""
    languages = collections.defaultdict(set)
    for path in sources:
        languages[str(Path(path).parent.as_posix())].add(
            "rust" if Path(path).suffix in RUST else "c++")
    return [f"{directory}/ holds both Rust and C++ sources. Put the C++ facade of a "
            f"crate in a child directory (for example cpp/)."
            for directory, kinds in sorted(languages.items()) if len(kinds) > 1]


def duplicate_groups(sources, baseline):
    """Map each shared file name to its paths, outside the excluded prefixes."""
    groups = collections.defaultdict(list)
    for path in sources:
        name = Path(path).name
        if Path(path).suffix not in CPP or excluded(
                path, baseline["duplicate_names"]["exclude"]):
            continue
        groups[name].append(path)
    return {name: paths for name, paths in groups.items() if len(paths) > 1}


def duplicate_violations(sources, baseline):
    """Return (violations, notes) for the duplicate-name ratchet."""
    allowed = baseline["duplicate_names"]["allowed"]
    violations, notes = [], []
    for name, paths in sorted(duplicate_groups(sources, baseline).items()):
        known = set(allowed.get(name, []))
        for path in paths:
            if path not in known:
                others = ", ".join(other for other in paths if other != path)
                violations.append(
                    f"{path}: the file name {name} is already used by {others}. Name the "
                    f"file after its component; if you moved it, update its path in "
                    f"{BASELINE.name}.")
    for name, paths in sorted(allowed.items()):
        for path in paths:
            if path not in sources:
                notes.append(f"{BASELINE.name} lists {path} under {name}, which no longer "
                             f"exists; run --tighten.")
    return violations, notes


def line_count(root, path):
    with open(root / path, "rb") as handle:
        return sum(1 for _ in handle)


def size_violations(root, sources, baseline):
    """Return (violations, notes) for the file-size ratchet."""
    rules = baseline["file_size"]
    limit, caps = rules["limit"], rules["caps"]
    violations, notes = [], []
    for path in sorted(sources):
        if excluded(path, rules["exclude"]) and not model_test(path):
            continue
        lines = line_count(root, path)
        cap = caps.get(path, limit)
        if lines > cap:
            reason = (f"its cap is {cap} lines" if path in caps
                      else f"new files must stay within {limit} lines")
            violations.append(
                f"{path}: {lines} lines, but {reason}. Split it by responsibility; if "
                f"you moved it, update its path in {BASELINE.name}.")
    for path in sorted(caps):
        if path not in sources:
            notes.append(f"{BASELINE.name} caps {path}, which no longer exists; "
                         f"run --tighten.")
    return violations, notes


def tighten(root, sources, sized, baseline):
    """Drop entries that no longer apply and lower caps to current lengths."""
    groups = duplicate_groups(sources, baseline)
    allowed = {}
    for name, paths in baseline["duplicate_names"]["allowed"].items():
        kept = sorted(path for path in paths if path in groups.get(name, []))
        if len(kept) > 1:
            allowed[name] = kept
    baseline["duplicate_names"]["allowed"] = allowed
    limit = baseline["file_size"]["limit"]
    caps = {}
    for path, cap in baseline["file_size"]["caps"].items():
        if path in sized:
            lines = line_count(root, path)
            if lines > limit:
                caps[path] = min(cap, lines)
    baseline["file_size"]["caps"] = dict(sorted(caps.items()))
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--tighten", action="store_true",
                        help="Remove stale entries and lower caps in the baseline")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    sources = tracked_sources(root)
    sized = set(sources) | set(tracked_test_sources(root))
    if args.tighten:
        baseline = tighten(root, set(sources), sized, baseline)
        args.baseline.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"[check-source-layout] tightened {args.baseline}")
    failed = False
    for title, (violations, notes) in (
            ("language mixing", (language_mixing(sources), [])),
            ("test mirror", (mirror_violations(root, tracked_files(root, "tests")), [])),
            ("duplicate file names", duplicate_violations(set(sources), baseline)),
            ("file size", size_violations(root, sized, baseline))):
        for note in notes:
            print(f"[check-source-layout] note: {note}")
        if violations:
            failed = True
            print(f"[check-source-layout] FAIL: {title}")
            for violation in violations:
                print(f"  {violation}")
        else:
            print(f"[check-source-layout] PASS: {title}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

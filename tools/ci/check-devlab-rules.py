#!/usr/bin/env python3
"""Check that every tracked file has a Devlab rule and every pattern a file.

tests/functional/devlab_plan.py picks the models a pull request runs from the
rules in tests/functional/devlab.json. A path no rule matches still runs every
category, so a new file is never missed; a file left that way makes unrelated
pull requests run every model, so this check asks for a rule:

- Every tracked file matches a rule in devlab.json.
- Every tracked file whose rule selects an LLM matches a rule in impact.json,
  which picks that model's suites. Other files need none there.
- Every pattern in both registries matches a tracked file.

Both registries are generated: rules live in tests/functional/devlab.core.json
and impact.core.json, a model's own in src/models/<model>/functional/.
"""

import argparse
import fnmatch
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/functional"))

import devlab_models  # noqa: E402
import devlab_plan  # noqa: E402
import impact  # noqa: E402

REGENERATE = "python3 tools/ci/generate-infrastructure.py --write"
HELP = {
    "files without a Devlab rule": f"""\
  Each file above would run every model. Choose what a change to it must run:
    - no model (hosted CI covers it): the paths of "hosted-only"
    - every model: the paths of "shared-infrastructure"
    - one category or model: the rule that names it
  Core rules are in tests/functional/devlab.core.json, a model's own in
  src/models/<model>/functional/devlab.json. Prefer a directory pattern
  ("src/serving/new/**"). Then run: {REGENERATE}
  See "Path rules" in tests/functional/README.md.""",
    "files that select an LLM without a suite rule": f"""\
  Each file above runs every suite of the LLMs it selects. Add its path to a
  rule in tests/functional/impact.core.json ("shared-serving" keeps every
  suite) or src/models/<model>/functional/impact.json. Then run:
    {REGENERATE}""",
    "patterns that match no file": f"""\
  The files moved or were deleted. Update or remove each pattern in
  tests/functional/<registry>.core.json or
  src/models/<model>/functional/<registry>.json. Then run:
    {REGENERATE}""",
}


def tracked_files(root):
    """Return the tracked files as POSIX paths; without a repository (the Nix build), all files."""
    for command in (["git", "-C", str(root), "ls-files", "-z"],
                    ["jj", "-R", str(root), "--ignore-working-copy", "file", "list", "-T", 'path ++ "\\0"']):
        # A tree inside another repository is not that repository's checkout.
        if not (root / ("." + command[0])).exists():
            continue
        try:
            output = subprocess.run(command, check=True, capture_output=True).stdout.decode()
        except (OSError, subprocess.CalledProcessError):
            continue
        # A file deleted but not yet staged is gone for the check.
        return sorted(path for path in output.split("\0") if path and os.path.lexists(root / path))
    # os.walk lists a symbolic link to a directory as a directory; Git tracks it as a file.
    return sorted((Path(directory) / name).relative_to(root).as_posix()
                  for directory, folders, names in os.walk(root)
                  for name in [*names, *(name for name in folders if (Path(directory) / name).is_symlink())])


def suite_manifest():
    return json.loads((impact.HERE / "impact.json").read_text(encoding="utf-8"))


def selects_llm(rules, data):
    """Whether one of the rules runs an LLM's suites, at any tier."""
    return any(data["models"][owner]["category"] == "llm" if owner in data["models"] else owner == "llm"
               for rule in rules if not rule.get("gpu_tests_only") for owner in rule["owners"])


def unmapped(files, data, manifest):
    """Return (files without a Devlab rule, LLM files without a suite rule)."""
    models, suites = [], []
    for path in files:
        rules = devlab_plan.matching_rules(path, data["rules"])
        if not rules:
            models.append(path)
        elif selects_llm(rules, data) and not devlab_plan.matching_rules(path, manifest["rules"]):
            suites.append(path)
    return models, suites


def stale_patterns(files, data, manifest):
    """Return the patterns of both registries that match no file."""
    patterns = [(f'{name}.json rule "{rule["id"]}"', pattern)
                for name, rules in (("devlab", data["rules"]), ("impact", manifest["rules"]))
                for rule in rules for pattern in rule["paths"]]
    patterns += [(f'impact.json suite "{name}" escalate', pattern)
                 for name, suite in manifest["suites"].items() for pattern in suite.get("escalate", [])]
    return [f"{owner}: {pattern}" for owner, pattern in patterns
            if not any(fnmatch.fnmatchcase(path, pattern) for path in files)]


def check(files, data, manifest):
    """Map each failure title in HELP to its findings."""
    models, suites = unmapped(files, data, manifest)
    return dict(zip(HELP, (models, suites, stale_patterns(files, data, manifest))))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    files = tracked_files(ROOT)
    failed = False
    for title, findings in check(files, devlab_models.registry(), suite_manifest()).items():
        if not findings:
            print(f"[check-devlab-rules] PASS: no {title}")
            continue
        failed = True
        print(f"[check-devlab-rules] FAIL: {title}")
        for finding in findings:
            print(f"  {finding}")
        print(HELP[title])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

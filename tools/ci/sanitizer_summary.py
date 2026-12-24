#!/usr/bin/env python3
"""Write the failed tests and the first sanitizer report of a build log as Markdown."""

import re
import sys
from pathlib import Path

REPORT = re.compile(r"ERROR: (Address|Leak)Sanitizer|: runtime error: ")
# ctest's line for each finished test, so that a run cut short counts too.
FAILED = re.compile(r"^\s*\d+/\d+ Test\s+#\d+: (\S+) \.*\s*\*\*\*(?!Skipped|Not Run \(Disabled\))(.*?)\s+[\d.]+ sec")
WIDTH = 240
LINES = 60


def summary(text):
    # nix build prefixes every line with the derivation's name.
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in text.splitlines()]
    lines = [re.sub(r"^[\w.+-]+> ", "", line) for line in lines]
    failed = [f"{m[1]} ({m[2]})" for line in lines if (m := FAILED.match(line))]
    first = next((n for n, line in enumerate(lines) if REPORT.search(line)), None)
    out = ["## CPU suite with AddressSanitizer", ""]
    out += [f"{len(failed)} tests failed:", ""] + [f"- `{name}`" for name in failed] if failed else ["No test failed."]
    if first is not None:
        out += ["", "First report:", "", "```text", *(line[:WIDTH] for line in lines[first:first + LINES]), "```"]
    elif not failed:
        started = any(re.match(r"\s*Start\s+\d+: ", line) for line in lines)
        ended = any(re.match(r"\s*\d+% tests passed", line) for line in lines)
        why = ("The run stopped during the tests, probably at its time limit." if started and not ended
               else "If the job is red, the build failed or reached its time limit; see its log.")
        out += ["", f"No sanitizer report. {why}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(summary(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")), end="")

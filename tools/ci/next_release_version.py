#!/usr/bin/env python3
"""Predict the version of Gufo's next release from the commits since the last.

The Arch Linux package check compiles the source as gufo-VERSION/, and that
directory is part of every compiler cache key, so a cache warmed on main only
helps the release pull request if it was built as the release's version.
This applies release-please's rule for this repository
(release-please-config.json: bump-minor-pre-major, no
bump-patch-for-minor-pre-major): before 1.0, a breaking change or a feature
bumps the minor version, anything else the patch version. With no commits
yet, as right after a release, it predicts a minor bump, the usual next
release.

  next_release_version.py VERSION < MESSAGES

MESSAGES are the full commit messages since the release tag, each ended by a
NUL byte (git log -z --format=%B, or the compare API's messages joined so).
"""

from __future__ import annotations

import re
import sys

VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SUBJECT = re.compile(r"(?P<type>[a-z]+)(\([^)]*\))?(?P<breaking>!)?: ")
FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ", re.MULTILINE)


def bumps_minor(message: str) -> bool:
    subject = message.split("\n", 1)[0]
    match = SUBJECT.match(subject)
    if match and (match["type"] == "feat" or match["breaking"]):
        return True
    return bool(FOOTER.search(message))


def next_version(version: str, messages: list[str]) -> str:
    match = VERSION.fullmatch(version)
    if not match:
        raise ValueError(f"not a release version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    if major > 0:
        raise ValueError("release-please bumps majors after 1.0: update this rule")
    if not messages or any(bumps_minor(message) for message in messages):
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.exit(__doc__)
    messages = [message.strip() for message in sys.stdin.read().split("\0") if message.strip()]
    print(next_version(argv[1], messages))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

#!/usr/bin/env python3
"""Decide whether main saves a compiler cache again, and trim it first.

Every save is a full copy, and past the repository's 10 GB limit GitHub evicts
entries. Only main saves these caches, and only when its build changed them.

  cache_growth.py snapshot DIR STATE   record DIR's files after the restore
  cache_growth.py check DIR STATE      print save=true|false for GITHUB_OUTPUT

`check --cap-for PREFIX` also trims the directory to that cache's cap in
prune_caches.CAPS before a save, least recently used files first: ccache and
sccache mark every entry they hit with the current time. A directory above the
cap, such as after the cap was lowered, is trimmed and saved without growth.

A file counts as new when its path is absent from the snapshot or its size
changed. Modification times are ignored there. After a restore that found
nothing, every file is new. Any doubt, such as a missing snapshot, saves.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import prune_caches

DEFAULT_MIN_MIB = 32
# ccache's counters and settings, and linux-build.yml's marker, are not entries.
NOT_ENTRIES = {"stats", "ccache.conf", "CACHEDIR.TAG", "complete"}


def listing(root: Path) -> dict[str, int]:
    files: dict[str, int] = {}
    if not root.is_dir():
        return files
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            files[path.relative_to(root).as_posix()] = size
    return files


def growth(before: dict[str, int], after: dict[str, int]) -> tuple[int, int]:
    """Count and total size of files that are new or changed in size."""
    changed = [size for path, size in after.items() if before.get(path) != size]
    return len(changed), sum(changed)


def is_entry(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name not in NOT_ENTRIES and ".tmp." not in name and not name.endswith((".lock", ".alive"))


def trim(root: Path, cap: int, since: float = float("inf")) -> str:
    """Delete the least recently used entries until the files fit the cap. Warn
    when one was used after `since`: the next run compiles it again."""
    files = listing(root)
    total = sum(files.values())
    entries = sorted((p for p in files if is_entry(p)), key=lambda p: (root / p).stat().st_mtime)
    count = needed = 0
    for path in entries:
        if total <= cap:
            break
        needed += (root / path).stat().st_mtime > since
        (root / path).unlink()
        total -= files[path]
        count += 1
    if needed:
        print(f"::warning::{needed} files this run used do not fit the cache's cap of {cap / 1e6:.0f} MB; "
              "raise it in prune_caches.CAPS", file=sys.stderr)
    return f"trimmed {count} files; {total / 1e6:.0f} MB left, cap {cap / 1e6:.0f} MB"


def decide(root: Path, state: Path, min_bytes: int) -> tuple[bool, str]:
    try:
        before = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return True, f"no usable snapshot ({error}); saving"
    if not isinstance(before, dict):
        return True, "unusable snapshot; saving"
    # An empty snapshot (the restore found nothing) is held to the same
    # threshold: a run cancelled before it compiled anything would otherwise
    # save an empty cache, which every later restore then picks as newest.
    count, size = growth(before, listing(root))
    summary = f"{count} new or changed files, {size / 2**20:.1f} MiB"
    if size >= min_bytes:
        return True, f"{summary}; saving"
    return False, f"{summary}, below {min_bytes / 2**20:.1f} MiB; skipping the save"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("snapshot", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--min-mib", type=float, default=DEFAULT_MIN_MIB)
    parser.add_argument("--cap-for", choices=prune_caches.CAPS, metavar="PREFIX",
                        help="trim to this cache's cap before a save")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        files = listing(args.root)
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(json.dumps(files), encoding="utf-8")
        print(f"{len(files)} files, {sum(files.values()) / 2**20:.1f} MiB restored")
        return 0

    min_bytes = int(args.min_mib * 2**20)
    save, reason = decide(args.root, args.state, min_bytes)
    if not save and args.cap_for and sum(listing(args.root).values()) > prune_caches.CAPS[args.cap_for]:
        save, reason = True, "above its cap; saving a trimmed copy"
    print(reason, file=sys.stderr)
    if save and args.cap_for:
        # Leave some room for the archive's own overhead.
        since = args.state.stat().st_mtime if args.state.exists() else float("inf")
        print(trim(args.root, prune_caches.CAPS[args.cap_for] * 95 // 100, since), file=sys.stderr)
    print(f"save={'true' if save else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

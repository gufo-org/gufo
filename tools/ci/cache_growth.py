#!/usr/bin/env python3
"""Decide whether main saves a compiler cache again, and trim it first.

Every save is a full copy, and past the repository's 10 GB limit GitHub evicts
entries. Only main saves these caches, and only when its build changed them.

  cache_growth.py snapshot DIR STATE   record DIR's files after the restore
  cache_growth.py check DIR STATE      print save=true|false for GITHUB_OUTPUT

`check --trim-days N` also deletes entries that no build used for N days:
ccache marks every entry it hits with the current time, so main's copy keeps
what its builds need and drops objects of superseded sources. It trims only
when this run used at least MIN_USED restored files; a build served by Cachix
compiles nothing and proves nothing.

A file counts as new when its path is absent from the snapshot or its size
changed. Modification times are ignored there. After a restore that found
nothing, every file is new. Any doubt, such as a missing snapshot, saves.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_MIN_MIB = 32
DEFAULT_MIN_FRACTION = 0.1
MIN_USED = 500
# ccache's counters and settings are not cache entries.
NOT_ENTRIES = {"stats", "ccache.conf", "CACHEDIR.TAG"}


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


def load(state: Path) -> dict[str, int] | None:
    try:
        before = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return before if isinstance(before, dict) else None


def trim(root: Path, state: Path, days: float, min_used: int = MIN_USED,
         now: float | None = None) -> tuple[int, str]:
    """Delete entries unused for `days`; bytes deleted and a summary."""
    before = load(state)
    if before is None:
        return 0, "no usable snapshot; trimming nothing"
    started = state.stat().st_mtime
    oldest = min(started, (time.time() if now is None else now) - days * 86400)
    times = {path: (root / path).stat().st_mtime for path in listing(root) if is_entry(path)}
    used = sum(1 for path, mtime in times.items() if path in before and mtime >= started)
    if used < min_used:
        return 0, f"{used} restored files used, below {min_used}; trimming nothing"
    freed = 0
    stale = [path for path, mtime in times.items() if mtime < oldest]
    for path in stale:
        freed += (root / path).stat().st_size
        (root / path).unlink()
    return freed, (f"{used} restored files used; trimmed {len(stale)} files unused for "
                   f"{days:g} days, {freed / 2**20:.1f} MiB")


def decide(root: Path, state: Path, min_bytes: int,
           min_fraction: float = 0.0) -> tuple[bool, str]:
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
    restored = sum(v for v in before.values() if isinstance(v, int))
    threshold = max(min_bytes, int(min_fraction * restored))
    summary = f"{count} new or changed files, {size / 2**20:.1f} MiB"
    if size >= threshold:
        return True, f"{summary}; saving"
    return False, (f"{summary}, below {threshold / 2**20:.1f} MiB "
                   f"({min_fraction:.0%} of {restored / 2**20:.0f} MiB restored, "
                   f"at least {min_bytes / 2**20:.1f} MiB); skipping the save")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("snapshot", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--min-mib", type=float, default=DEFAULT_MIN_MIB)
    parser.add_argument("--trim-days", type=float, default=0,
                        help="also delete entries unused this long; 0 keeps all")
    parser.add_argument("--min-fraction", type=float, default=DEFAULT_MIN_FRACTION,
                        help="growth needed as a fraction of the restored size")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        files = listing(args.root)
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(json.dumps(files), encoding="utf-8")
        print(f"{len(files)} files, {sum(files.values()) / 2**20:.1f} MiB restored")
        return 0

    min_bytes = int(args.min_mib * 2**20)
    save, reason = decide(args.root, args.state, min_bytes, args.min_fraction)
    if args.trim_days > 0:
        freed, summary = trim(args.root, args.state, args.trim_days)
        print(summary, file=sys.stderr)
        if freed >= min_bytes and not save:
            save, reason = True, f"{reason}; saving the trimmed cache"
    print(reason, file=sys.stderr)
    print(f"save={'true' if save else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

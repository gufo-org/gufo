#!/usr/bin/env python3
"""Keep main's Actions caches from being evicted, refill them, report them.

Past the repository's 10 GB, GitHub evicts the least recently used entries,
whatever branch they belong to, and it offers no way to pin one. main's caches
therefore survive only while the total stays below the limit:

  main's newest entries + one refresh of each + other refs' cap < LIMIT

  room [MB]  run before each save: print whether it keeps that promise. A
             save adding an entry that main does not hold yet, or that is not
             refreshed per run, passes the space it needs
  seed       start main's workflows that save a cache main lost, for example
             one unused for 7 days, which GitHub removes at any total
  report     write main's entries and the total to the job summary

`room` reserves space for a second copy of every cache that main refreshes, so
all of main's jobs may pass the check at the same moment and still fit; each
workflow's concurrency group keeps two of its runs from saving at once. A
refused refresh loses little: the entry it would replace stays. If the caches
cannot be listed, nothing is saved.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

import prune_caches

MAIN = "refs/heads/main"
GB = 10**9
LIMIT = 10 * GB
# For what appears between the listing and the save, and for the few MB that
# the Nix cache actions write without asking.
MARGIN = GB // 2
# What refs other than main may hold together; prune_caches.py enforces it too.
OTHERS_CAP = GB // 2
# The largest entry they may save: many jobs can ask at once, before any of
# their saves shows, and MARGIN covers 20 of these.
OTHERS_ENTRY = 25 * 10**6
# TheRock's archive is 1.6 GB and saves no time, so it waits for the most room:
# its own, and IRON's in case both are saved at once.
THEROCK_MB = 2400


@dataclass(frozen=True)
class Seeder:
    workflow: str
    families: tuple[str, ...]
    inputs: tuple[tuple[str, str], ...] = ()


# Every cache main must hold, by key prefix, and the workflow that saves it.
SEEDERS = (
    Seeder("checks.yml", ("gufo-package-ccache-v1-", "gufo-checked-ccache-v1-", "gufo-npu-designs-v2-")),
    Seeder("warm-caches.yml", ("gufo-ccache-v1-", "gufo-rust-v1-")),
    # The input leaves out the model checks on the Devlab runner.
    Seeder("devlab-windows.yml",
           ("gufo-therock-v2-", "gufo-iron-windows-v1-", "gufo-windows-ccache-v2-bundle-",
            "gufo-windows-ccache-v2-checks-", "gufo-vcpkg-v4-", "gufo-loom-runtime-windows-v1-"),
           (("caches-only", "true"),)),
    Seeder("arch-package.yml", ("gufo-aur-ccache-v1-",)),
)
FAMILIES = tuple(f for s in SEEDERS for f in s.families)


def size(entries: list[dict]) -> int:
    return sum(e["size_in_bytes"] for e in entries)


def newest(entries: list[dict]) -> dict[str, dict]:
    """main's newest entry of each family it must hold."""
    held: dict[str, dict] = {}
    for entry in sorted(entries, key=lambda e: e["created_at"]):
        family = next((f for f in FAMILIES if entry["key"].startswith(f)), None)
        if entry["ref"] == MAIN and family:
            held[family] = entry
    return held


def refresh(entries: list[dict]) -> int:
    """Space for a second copy of each cache that main saves per run."""
    return size([e for e in newest(entries).values() if prune_caches.PER_RUN.search(e["key"])])


def room(entries: list[dict], ref: str, needed: int = 0) -> bool:
    if size(entries) + refresh(entries) + needed > LIMIT - MARGIN:
        return False
    others = size([e for e in entries if e["ref"] != MAIN])
    return ref == MAIN or needed <= OTHERS_ENTRY and others + needed <= OTHERS_CAP


def missing(seeder: Seeder, entries: list[dict]) -> list[str]:
    lost = [f for f in seeder.families if f not in newest(entries)]
    if not room(entries, MAIN, THEROCK_MB * 10**6):
        lost = [f for f in lost if f != "gufo-therock-v2-"]  # A run would not save it.
    return lost


def blocked(runs: list[dict], now: datetime, cooldown: float) -> str | None:
    """Why no new run should start, given the workflow's runs on main."""
    for run in runs:
        if run["status"] != "completed":
            return "a run on main is active"
        age = (now - parse_time(run["created_at"])).total_seconds()
        if run["event"] == "workflow_dispatch" and age < cooldown:
            return f"started {age / 60:.0f} min ago"
    return None


def parse_time(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def seed(api: prune_caches.Api, entries: list[dict], now: datetime, cooldown: float) -> int:
    errors = 0
    for seeder in SEEDERS:
        lost = missing(seeder, entries)
        if not lost:
            continue
        base = f"repos/{api.repo}/actions/workflows/{seeder.workflow}"
        response = api.call(["-X", "GET", f"{base}/runs?branch=main&per_page=30"])
        if response.status != 200:
            print(f"::error::listing {seeder.workflow} runs failed: HTTP {response.status} {response.error}")
            errors += 1
            continue
        reason = blocked(json.loads(response.body)["workflow_runs"], now, cooldown)
        names = ", ".join(f"{f}*" for f in lost)
        if reason:
            print(f"main lacks {names}; not starting {seeder.workflow}: {reason}")
            continue
        args = ["-X", "POST", f"{base}/dispatches", "-f", "ref=main"]
        for name, value in seeder.inputs:
            args += ["-f", f"inputs[{name}]={value}"]
        response = api.call(args)
        if response.status in (200, 204):
            print(f"::notice::main lacks {names}; started {seeder.workflow}")
        else:
            print(f"::error::starting {seeder.workflow} failed: HTTP {response.status} {response.error}")
            errors += 1
    return 1 if errors else 0


def report(entries: list[dict], now: datetime) -> tuple[str, list[str]]:
    """A Markdown summary, and what breaks or endangers the promise above."""
    held = newest(entries)
    total, main = size(entries), size([e for e in entries if e["ref"] == MAIN])
    lines = ["### main's Actions caches", "", "| Cache | MB | Saved | Last used |", "| --- | ---: | --- | --- |"]
    for family in FAMILIES:
        entry = held.get(family)
        if entry is None:
            lines.append(f"| `{family}*` | **missing** | | |")
            continue
        used = (now - parse_time(entry["last_accessed_at"])).total_seconds() / 3600
        lines.append(f"| `{family}*` | {entry['size_in_bytes'] / 1e6:.0f} | {entry['created_at'][:16]} | {used:.0f} h ago |")
    lines += ["", f"main {main / GB:.2f} GB, other refs {(total - main) / GB:.2f} GB, total {total / GB:.2f} GB "
              f"of {LIMIT / GB:.0f} GB; {refresh(entries) / GB:.2f} GB kept free for refreshing main's entries.", ""]
    problems = [f"main lacks its {family}* cache" for family in FAMILIES if family not in held]
    if total - main > OTHERS_CAP:
        problems.append(f"refs other than main hold {(total - main) / GB:.2f} GB, above their {OTHERS_CAP / GB:.1f} GB")
    if total > LIMIT - MARGIN:
        problems.append(f"the caches total {total / GB:.2f} GB; past {LIMIT / GB:.0f} GB GitHub evicts main's")
    return "\n".join(lines), problems


def main(argv: list[str], env: dict[str, str] = os.environ, api: prune_caches.Api | None = None,
         now: datetime | None = None) -> int:
    command = argv[0] if argv else ""
    api = api or prune_caches.Api(env.get("GH_REPO") or env["GITHUB_REPOSITORY"],
                                  retry_seconds=float(env.get("RETRY_SECONDS", "60")))
    now = now or datetime.now(timezone.utc)
    if command == "room":
        needed = int(argv[1]) if len(argv) > 1 else 0
        try:
            entries = api.caches()
            save = room(entries, env["GITHUB_REF"], needed * 10**6)
            print(f"caches total {size(entries) / GB:.2f} GB, {refresh(entries) / GB:.2f} GB kept free for "
                  f"main's refreshes, {needed} MB needed: {'save' if save else 'no room'}", file=sys.stderr)
        except (prune_caches.RateLimited, RuntimeError, ValueError) as error:
            print(f"::warning::cannot list the caches, so this job saves none: {error}", file=sys.stderr)
            save = False
        print(f"save={'true' if save else 'false'}")
        return 0
    try:
        entries = api.caches()
        if command == "seed":
            return seed(api, entries, now, float(env.get("COOLDOWN_SECONDS", "10800")))
        if command == "report":
            text, problems = report(entries, now)
            print(text)
            if env.get("GITHUB_STEP_SUMMARY"):
                with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                    summary.write(text + "\n")
            # The nightly run fails, so that a lasting loss is noticed; other
            # runs warn, since a refill may already be on its way.
            nightly = env.get("MODE") == "schedule"
            for problem in problems:
                print(f"::{'error' if nightly else 'warning'}::{problem}")
            return 1 if problems and nightly else 0
    except prune_caches.RateLimited as stop:
        print(f"::warning::{stop}; the next prune checks main's caches again")
        return 0
    print(f"usage: main_caches.py room|seed|report, not {command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

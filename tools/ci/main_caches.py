#!/usr/bin/env python3
"""Keep main's Actions caches from being evicted, refill them, report them.

Past the repository's 10 GB, GitHub evicts the least recently used entries,
whatever branch they belong to, and it offers no way to pin one. main's caches
therefore survive only while the total stays below the limit:

  2 x the caps of main's caches (IRON once) + other refs' cap + the Nix actions < LIMIT

prune_caches.CAPS holds the caps. The sum is constant, so main can always
refresh its caches: a refusal lasts only until the next prune.

  room [PREFIX...]  run before each save: print whether it keeps that promise.
                    main names the caches it is about to save
  seed              start main's workflows that save a cache main lost, for
                    example one unused for 7 days, which GitHub removes at any
                    total
  report            write main's entries and the total to the job summary

Totals are printed as upper bounds:
prune_caches.Listing reads no more pages than the answer needs.

main saves a cache only while it holds at most one copy, and never while the
copies still allowed would not fit, such as before a prune has removed what
other refs held. If the caches cannot be listed, nothing is saved.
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
# What refs other than main may hold together; prune_caches.py enforces it too.
OTHERS_CAP = GB // 2
# The largest entry they may save. Many jobs can ask at once, before any of
# their saves shows; the budget's slack covers 10 of these even while main
# holds two copies of IRON.
OTHERS_ENTRY = 25 * 10**6
COPIES = 2
# How closely `report` knows the total it prints; its warnings are exact.
PRECISION = 50 * 10**6
# IRON's key is its pins, so main saves it only when they change. Its second
# copy is not reserved: room() asks for that space when the time comes.
SINGLE = ("gufo-iron-windows-v1-",)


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
           ("gufo-iron-windows-v1-", "gufo-windows-ccache-v2-bundle-",
            "gufo-windows-ccache-v2-checks-", "gufo-windows-rust-v1-", "gufo-vcpkg-v4-",
            "gufo-npu-windows-v1-", "gufo-loom-upstream-windows-v1-"),
           (("caches-only", "true"),)),
    Seeder("arch-package.yml", ("gufo-aur-ccache-v1-",)),
)
FAMILIES = tuple(f for s in SEEDERS for f in s.families)


def size(entries: list[dict]) -> int:
    return sum(e["size_in_bytes"] for e in entries)


def others(entries: list[dict]) -> int:
    return size([e for e in entries if e["ref"] != MAIN])


def newest(entries: list[dict]) -> dict[str, dict]:
    """main's newest entry of each family it must hold."""
    held: dict[str, dict] = {}
    for entry in sorted(entries, key=lambda e: e["created_at"]):
        family = next((f for f in FAMILIES if entry["key"].startswith(f)), None)
        if entry["ref"] == MAIN and family:
            held[family] = entry
    return held


def copies(entries: list[dict]) -> dict[str, int]:
    """How many copies of each cache main holds."""
    held = [prune_caches.family_of(e["key"]) for e in entries if e["ref"] == MAIN]
    return {family: held.count(family) for family in FAMILIES}


def committed(entries: list[dict]) -> int:
    """The total once main has saved every copy it is still allowed."""
    return size(entries) + sum(max(0, (1 if family in SINGLE else COPIES) - n) * prune_caches.CAPS[family]
                               for family, n in copies(entries).items())


def room(entries: list[dict], ref: str, saving: tuple[str, ...] = ()) -> bool:
    held = copies(entries)
    unreserved = sum(prune_caches.CAPS[f] for f in saving if f in SINGLE and held[f]) if ref == MAIN else 0
    if committed(entries) + unreserved > LIMIT:
        return False
    if ref == MAIN:
        return all(held[family] < COPIES for family in saving)
    return others(entries) + OTHERS_ENTRY <= OTHERS_CAP


def missing(seeder: Seeder, entries: list[dict]) -> list[str]:
    return [f for f in seeder.families if f not in newest(entries)]


def blocked(runs: list[dict], now: datetime, cooldown: float, own: int = 0) -> str | None:
    """Why no new run should start, given the workflow's runs on main. A new
    run cancels an active one, so any but the finishing run `own` forbids it."""
    for run in runs:
        if run["id"] == own:
            continue
        if run["status"] != "completed":
            return "a run on main is active"
        age = (now - parse_time(run["created_at"])).total_seconds()
        if run["event"] == "workflow_dispatch" and age < cooldown:
            return f"started {age / 60:.0f} min ago"
    return None


def parse_time(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def seed(api: prune_caches.Api, entries: list[dict], now: datetime, cooldown: float, own: int = 0) -> int:
    errors = 0
    if not room(entries, MAIN):
        print("main has no room to save a cache; starting nothing")
        return 0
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
        reason = blocked(json.loads(response.body)["workflow_runs"], now, cooldown, own)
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
    lines += ["", f"main {main / GB:.2f} GB, other refs at most {(total - main) / GB:.2f} GB, total at most {total / GB:.2f} GB; "
              f"{committed(entries) / GB:.2f} GB of {LIMIT / GB:.0f} GB once main has refreshed every cache.", ""]
    problems = [f"main lacks its {family}* cache" for family in FAMILIES if family not in held]
    if total - main > OTHERS_CAP:
        problems.append(f"refs other than main hold up to {(total - main) / GB:.2f} GB, above their {OTHERS_CAP / GB:.1f} GB")
    if not room(entries, MAIN):
        problems.append(f"main has no room to save: its caches could take the total to {committed(entries) / GB:.2f} GB")
    for family, entry in held.items():
        if entry["size_in_bytes"] > prune_caches.CAPS[family]:
            problems.append(f"{entry['key']} is above its cap of {prune_caches.CAPS[family] / 1e6:.0f} MB")
    return "\n".join(lines), problems


def main(argv: list[str], env: dict[str, str] = os.environ, api: prune_caches.Api | None = None,
         now: datetime | None = None) -> int:
    api = api or prune_caches.Api(env.get("GH_REPO") or env["GITHUB_REPOSITORY"],
                                  retry_seconds=float(env.get("RETRY_SECONDS", "60")))
    now = now or datetime.now(timezone.utc)
    try:
        return run(argv[0] if argv else "", argv[1:], env, api, now)
    finally:
        print(api.usage(), file=sys.stderr)


def run(command: str, families: list[str], env: dict[str, str], api: prune_caches.Api, now: datetime) -> int:
    if command == "room":
        saving = tuple(families)
        if unknown := [f for f in saving if f not in FAMILIES]:
            print(f"::error::not caches of main: {unknown}", file=sys.stderr)
            return 2
        try:
            entries = prune_caches.Listing(api, MAIN).enough(lambda e: room(e, env["GITHUB_REF"], saving))
            save = room(entries, env["GITHUB_REF"], saving)
            print(f"caches total at most {size(entries) / GB:.2f} GB, {committed(entries) / GB:.2f} GB with main's refreshes; "
                  f"copies on main {copies(entries)}: {'save' if save else 'no room'}", file=sys.stderr)
        except (prune_caches.RateLimited, RuntimeError, ValueError) as error:
            print(f"::warning::cannot list the caches, so this job saves none: {error}", file=sys.stderr)
            save = False
        print(f"save={'true' if save else 'false'}")
        return 0
    try:
        if command == "seed":
            entries = prune_caches.Listing(api, MAIN).enough(lambda e: room(e, MAIN))
            # In a push run the prune is the last job, so the run may be
            # replaced; a dispatched one still tests on Devlab.
            own = int(env["GITHUB_RUN_ID"]) if env.get("GITHUB_EVENT_NAME") == "push" else 0
            return seed(api, entries, now, float(env.get("COOLDOWN_SECONDS", "10800")), own)
        if command == "report":
            entries = prune_caches.Listing(api, MAIN).enough(
                lambda e: (room(e, MAIN), others(e) > OTHERS_CAP), within=PRECISION)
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
    except RuntimeError as error:
        # An unreachable API must not fail a pull request's run.
        nightly = env.get("MODE") == "schedule"
        print(f"::{'error' if nightly else 'warning'}::{error}")
        return 1 if nightly else 0
    print(f"usage: main_caches.py room|seed|report, not {command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

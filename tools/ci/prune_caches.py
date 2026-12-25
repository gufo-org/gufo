#!/usr/bin/env python3
"""Prune the repository's Actions caches for .github/workflows/caches.yml.

Keeps main's warm caches inside the 10 GB Actions cache budget:

  closed      delete a closed pull request's entries, then evict as below
  caller      delete the caller ref's superseded per-run entries, then
              evict other refs' entries until they fit their cap and the
              total fits the budget
  sweep       both for every ref, plus closed PRs and entries of refs
              other than main that no run used for STALE_SECONDS

An entry created or restored in the last RECENT_SECONDS is never pruned: a
concurrent run may be downloading it. Budget eviction ranks entries by size
times idle time, so a few large idle entries go before thousands of tiny
Magic Nix Cache entries, and one run deletes at most MAX_DELETES entries;
the nightly sweep continues where a run stopped.

A full list takes one request per 100 entries, about 70 of the hourly quota
that all jobs share. `Listing` reads only the pages that a decision needs.

GitHub rate-limits cache deletes. A 429, or a 403 that reports a rate limit,
is retried after Retry-After, or X-RateLimit-Reset once the primary quota is
spent, else after 60 s doubling, for at most RETRY_SECONDS in total. Past that the prune stops with a
warning and succeeds. Any other failed delete, such as a 403 for a missing
actions: write permission, fails the job; a 404 means it is already gone.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

PR_REF = re.compile(r"refs/pull/([0-9]+)/")
PER_RUN = re.compile(r"-([0-9]{8,})-([0-9]+)$")
MB = 10**6
PAGE = 100
# Every cache main holds, by key prefix, and the most one copy may take. It is
# the budget of main_caches.py: main keeps two copies of each at worst
# (main_caches.SINGLE: one), so twice their sum, the other refs' cap and about
# 0.2 GB for the Nix actions must stay below 10 GB. cache_growth.py trims the
# compiler caches to it.
CAPS = {
    "gufo-package-ccache-v1-": 360 * MB,
    "gufo-checked-ccache-v1-": 770 * MB,
    "gufo-npu-designs-v2-": 25 * MB,
    "gufo-ccache-v1-": 550 * MB,
    "gufo-rust-v1-": 650 * MB,
    "gufo-iron-windows-v1-": 650 * MB,
    "gufo-windows-ccache-v2-bundle-": 180 * MB,
    "gufo-windows-ccache-v2-checks-": 220 * MB,
    "gufo-windows-rust-v1-": 300 * MB,
    "gufo-vcpkg-v4-": 200 * MB,
    "gufo-npu-windows-v1-": 30 * MB,
    "gufo-loom-upstream-windows-v1-": 40 * MB,
    "gufo-aur-ccache-v1-": 500 * MB,
}
# main may hold a cache without a cap only while it is this small, such as the
# NPU outputs. A larger one is a cache no job uses any more, or a new one that
# CAPS lacks: the budget has no place for it, and main could save nothing else.
UNCAPPED = 25 * MB


def family_of(key: str) -> str | None:
    return next((f for f in CAPS if key.startswith(f)), None)


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: str
    error: str = ""


class RateLimited(Exception):
    """The retry budget ran out while GitHub kept rate-limiting."""


def parse(stdout: str, stderr: str, returncode: int) -> Response:
    """Split `gh api --include` output into status, headers and body."""
    head, _, body = stdout.replace("\r\n", "\n").partition("\n\n")
    lines = head.split("\n")
    match = re.match(r"HTTP/\S+\s+([0-9]{3})", lines[0]) if lines else None
    status = int(match.group(1)) if match else (0 if returncode else 200)
    if not match:
        found = re.search(r"HTTP ([0-9]{3})", stderr)
        if found:
            status = int(found.group(1))
    headers = {}
    for line in lines[1:] if match else []:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    return Response(status, headers, body if match else stdout, stderr.strip())


def gh_runner(args: list[str]) -> Response:
    result = subprocess.run(["gh", "api", "--include", *args], capture_output=True, text=True)
    return parse(result.stdout, result.stderr, result.returncode)


def rate_limited(response: Response) -> bool:
    if response.status == 429:
        return True
    if response.status != 403:
        return False
    text = (response.body + " " + response.error).lower()
    return ("rate limit" in text or response.headers.get("x-ratelimit-remaining") == "0"
            or "retry-after" in response.headers)


@dataclass
class Api:
    repo: str
    run: Callable[[list[str]], Response] = gh_runner
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.time
    retry_seconds: float = 240.0
    pause_seconds: float = 1.0
    waited: float = 0.0
    requests: int = 0
    used: list[str] = field(default_factory=list)
    remaining: str = "?"

    def wait_for(self, response: Response, attempt: int) -> float:
        if response.headers.get("retry-after", "").isdigit():
            return float(response.headers["retry-after"])
        # The reset time belongs to the primary hourly quota; it only applies
        # once that quota is spent. A secondary limit with quota left waits at
        # least a minute, as GitHub asks, doubling up to the retry budget.
        reset = response.headers.get("x-ratelimit-reset", "")
        if response.headers.get("x-ratelimit-remaining") == "0" and reset.isdigit():
            return max(1.0, float(reset) - self.clock())
        return 60.0 * 2**attempt

    def call(self, args: list[str]) -> Response:
        attempt = 0
        while True:
            response = self.run(args)
            self.requests += 1
            if "x-ratelimit-used" in response.headers:
                self.used = [*self.used[:1], response.headers["x-ratelimit-used"]]
                self.remaining = response.headers.get("x-ratelimit-remaining", "?")
            if not rate_limited(response):
                return response
            delay = self.wait_for(response, attempt)
            if self.waited + delay > self.retry_seconds:
                raise RateLimited(f"rate limited for {self.waited:.0f} s ({response.status})")
            # Not to standard output, which `main_caches.py room` leaves to $GITHUB_OUTPUT.
            print(f"rate limited ({response.status}); retrying in {delay:.0f} s", file=sys.stderr, flush=True)
            self.sleep(delay)
            self.waited += delay
            attempt += 1

    def usage(self) -> str:
        """Every job of the repository draws on the same quota, so `used` also grows by their requests."""
        return (f"GitHub API: {self.requests} requests here; x-ratelimit-used {' to '.join(self.used) or '?'}, "
                f"x-ratelimit-remaining {self.remaining}")

    def page(self, page: int, extra: str = "") -> dict:
        query = f"repos/{self.repo}/actions/caches?per_page={PAGE}&page={page}{extra}"
        response = self.call(["-X", "GET", query])
        if response.status != 200:
            raise RuntimeError(f"listing caches failed: HTTP {response.status} {response.error}")
        return json.loads(response.body)

    def caches(self, ref: str | None = None) -> list[dict]:
        entries, page = [], 1
        while True:
            batch = self.page(page, f"&ref={ref}" if ref else "").get("actions_caches", [])
            entries += batch
            if len(batch) < PAGE:
                return entries
            page += 1

    def pr_state(self, pr: str) -> str:
        response = self.call(["-X", "GET", f"repos/{self.repo}/pulls/{pr}"])
        if response.status != 200:
            return "unknown"
        return json.loads(response.body).get("state", "unknown")

    def delete(self, entry_id: int) -> Response:
        response = self.call(["-X", "DELETE", f"repos/{self.repo}/actions/caches/{entry_id}"])
        # GitHub asks for a pause between mutating requests.
        self.sleep(self.pause_seconds)
        return response


class Listing:
    """The repository's caches, read only as far as a decision needs.

    Most entries are Nix files of a few hundred bytes, so nearly all bytes are
    on the first pages of the list by size. An unread entry is no larger than
    the last one read before it and no smaller than the next one read after it,
    which bounds the size of all unread ones together. main's entries are read
    in full.

    GitHub does not keep the order of entries of one size, so the pages by size
    repeat some and lack others. A repeated row still tells the size of the
    entry it displaced, which is enough for a bound. The full list, from which
    alone entries are chosen for deletion, is read in the default order."""

    # Past this many pages by size, the full list is the better choice.
    PAGES = 15

    def __init__(self, api: Api, protected: str = "refs/heads/main"):
        self.api, self.protected = api, protected
        self.main = api.caches(protected)
        self.pages: dict[int, list[dict]] = {}
        self.count = 0
        self.full: list[dict] = []
        self.read(1)

    def read(self, page: int) -> None:
        body = self.api.page(page, "&sort=size_in_bytes&direction=desc")
        if "total_count" not in body:
            raise RuntimeError("listing caches failed: the answer lacks total_count")
        self.pages[page] = body.get("actions_caches", [])
        self.count = max(self.count, body["total_count"])

    def gaps(self) -> list[tuple[int, int, int, int]]:
        """Unread ranges: the page before, how many entries, the least and the most bytes they hold."""
        found, read = [], sorted(self.pages)
        for page, after in zip(read, [*read[1:], None]):
            entries = min((after - 1) * PAGE, self.count) if after else self.count
            entries -= page * PAGE
            if entries <= 0 or not self.pages[page] or after == page + 1:
                continue
            smallest = self.pages[after][0]["size_in_bytes"] if after and self.pages[after] else 0
            found.append((page, entries, entries * smallest, entries * self.pages[page][-1]["size_in_bytes"]))
        return found

    def ordered(self) -> bool:
        sizes = [e["size_in_bytes"] for page in sorted(self.pages) for e in self.pages[page]]
        return all(a >= b for a, b in zip(sizes, sizes[1:]))

    def known(self) -> list[dict]:
        entries = {e["id"]: e for e in self.main}
        for page in sorted(self.pages):
            entries.update((e["id"], e) for e in self.pages[page])
        return list(entries.values())

    def bounds(self) -> tuple[list[dict], list[dict]]:
        """The entries read, plus one that stands for the unread: at its least and at its most."""
        gaps, unread_main = self.gaps(), len({e["id"] for e in self.main} - {
            e["id"] for page in self.pages.values() for e in page})
        # main's unread entries are in the gaps too, and already known.
        least = sum(low * max(0, entries - unread_main) // entries for _, entries, low, _ in gaps)
        rows = [e for page in self.pages.values() for e in page]
        repeated = sum(e["size_in_bytes"] for e in rows) - sum({e["id"]: e["size_in_bytes"] for e in rows}.values())
        return tuple([*self.known(), dict(id=0, ref="", key="", size_in_bytes=size, created_at="", last_accessed_at="")]
                     for size in (least, repeated + sum(high for *_, high in gaps)))

    def enough(self, question: Callable[[list[dict]], object], within: int | None = None) -> list[dict]:
        """Entries for which `question` gives the full list's answer. It may
        look at refs other than main only through their total size, and each
        yes or no in it must turn at most once as that grows. `within`: also
        read until the total is known to this many bytes."""
        while self.ordered():
            least, most = self.bounds()
            if question(least) == question(most) and (
                    within is None or most[-1]["size_in_bytes"] - least[-1]["size_in_bytes"] <= within):
                return most
            gaps = self.gaps()
            if not gaps or len(self.pages) >= self.PAGES:
                break
            page, entries, *_ = max(gaps, key=lambda gap: gap[3] - gap[2])
            # Sizes fall steeply, so split near the large end.
            self.read(page + 1 + (entries - 1) // PAGE // 5)
        return self.everything()

    def everything(self) -> list[dict]:
        self.full = self.full or self.api.caches()
        return self.full


@dataclass
class Pruner:
    api: Api
    protected: str = "refs/heads/main"
    budget: int = 7 * 2**30
    others: int = 7 * 2**30
    stale: float = 2 * 86400
    recent: float = 900
    max_deletes: int = 100
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    deleted: set = field(default_factory=set)
    errors: list = field(default_factory=list)

    def idle(self, entry: dict) -> float:
        """Seconds since the entry was created or last restored."""
        stamps = [entry.get("last_accessed_at"), entry.get("created_at")]
        newest = max(datetime.fromisoformat(s.replace("Z", "+00:00")) for s in stamps if s)
        return (self.now - newest).total_seconds()

    def remove(self, entries: list[dict], reason: str) -> bool:
        """Delete entries; False once the per-run cap stops the prune."""
        for entry in entries:
            if entry["id"] in self.deleted:
                continue
            if len(self.deleted) >= self.max_deletes:
                print(f"::warning::stopped after {self.max_deletes} deletes; the nightly sweep continues")
                return False
            response = self.api.delete(entry["id"])
            if response.status in (200, 204, 404):
                self.deleted.add(entry["id"])
                if response.status != 404:
                    print(f"deleted ({reason}) {entry['ref']} {entry['key']} "
                          f"{entry['size_in_bytes'] / 2**20:.0f} MiB")
            else:
                self.errors.append(f"{entry['ref']} {entry['key']}: HTTP {response.status} {response.error}")
        return True

    def superseded(self, entries: list[dict]) -> list[dict]:
        """Every entry but the newest of a per-run key, per ref. On main, every
        entry but the newest of a cache, whatever hashes its key holds: main's
        jobs restore no other."""
        best, rows = {}, []
        for entry in entries:
            cache = family_of(entry["key"]) if entry["ref"] == self.protected else None
            match = PER_RUN.search(entry["key"])
            if cache:
                rank = (entry["created_at"], entry["id"])
            elif match:
                cache, rank = entry["key"][: match.start()], (int(match.group(1)), int(match.group(2)))
            else:
                continue
            family = (entry["ref"], cache)
            rows.append((family, rank, entry))
            best[family] = max(best.get(family, rank), rank)
        chosen = [e for family, rank, e in rows if rank < best[family] and self.idle(e) > self.recent]
        return sorted(chosen, key=lambda e: -e["size_in_bytes"])

    def uncapped(self, entries: list[dict]) -> list[dict]:
        """main's large entries of a Gufo cache the budget does not know."""
        return [e for e in entries if e["ref"] == self.protected and e["key"].startswith("gufo-")
                and not family_of(e["key"]) and e["size_in_bytes"] > UNCAPPED and self.idle(e) > self.recent]

    def totals(self, entries: list[dict]) -> tuple[int, int]:
        """Bytes of all entries, and of those of refs other than main."""
        return (sum(e["size_in_bytes"] for e in entries),
                sum(e["size_in_bytes"] for e in entries if e["ref"] != self.protected))

    def fits(self, entries: list[dict]) -> bool:
        total, others = self.totals(entries)
        return total <= self.budget and others <= self.others

    def show(self, entries: list[dict], bound: str = "") -> None:
        total, others = self.totals(entries)
        print(f"cache total {bound}{total / 2**30:.2f} GiB, budget {self.budget / 2**30:.2f} GiB; "
              f"other refs {bound}{others / 2**30:.2f} GiB, cap {self.others / 2**30:.2f} GiB")

    def evict(self) -> None:
        """An entry deleted a moment ago may still be listed. That can only make
        the caches look too large, and then the full list decides."""
        listing = Listing(self.api, self.protected)
        entries = listing.enough(self.fits)
        if self.fits(entries):
            self.show(entries, "at most ")
        else:
            self.remove(self.over_budget(listing.everything()), "over budget")

    def over_budget(self, entries: list[dict]) -> list[dict]:
        """Other refs' entries, large and idle first, until they and the total fit."""
        live = [e for e in entries if e["id"] not in self.deleted]
        self.show(live)
        total, others = self.totals(live)
        victims = sorted((e for e in live if e["ref"] != self.protected and self.idle(e) > self.recent),
                         key=lambda e: -e["size_in_bytes"] * self.idle(e))
        chosen = []
        for entry in victims:
            if total <= self.budget and others <= self.others:
                break
            chosen.append(entry)
            total -= entry["size_in_bytes"]
            others -= entry["size_in_bytes"]
        return chosen

    def closed(self, pr: str) -> None:
        for ref in (f"refs/pull/{pr}/merge", f"refs/pull/{pr}/head"):
            entries = sorted(self.api.caches(ref), key=lambda e: -e["size_in_bytes"])
            if not self.remove(entries, "closed PR"):
                return
        self.evict()

    def caller(self, ref: str) -> None:
        entries = self.api.caches(ref)
        if (self.remove(self.superseded(entries), "superseded")
                and self.remove(self.uncapped(entries), "no cap")):
            self.evict()

    def sweep(self) -> None:
        entries = self.api.caches()
        prs = sorted({m.group(1) for e in entries if (m := PR_REF.match(e["ref"]))}, key=int)
        closed = {pr for pr in prs if self.api.pr_state(pr) == "closed"}
        by_size = lambda items: sorted(items, key=lambda e: -e["size_in_bytes"])
        steps = [
            (by_size(e for e in entries
                     if (m := PR_REF.match(e["ref"])) and m.group(1) in closed), "closed PR"),
            (self.superseded(entries), "superseded"),
            (self.uncapped(entries), "no cap"),
            (by_size(e for e in entries if e["ref"] != self.protected and self.idle(e) > self.stale), "unused"),
        ]
        for chosen, reason in steps:
            if not self.remove(chosen, reason):
                return
        self.remove(self.over_budget(entries), "over budget")


def main(env: dict[str, str] = os.environ, api: Api | None = None,
         now: datetime | None = None) -> int:
    api = api or Api(env["GH_REPO"], retry_seconds=float(env.get("RETRY_SECONDS", "240")))
    pruner = Pruner(
        api,
        protected=env.get("PROTECTED_REF", "refs/heads/main"),
        budget=int(env.get("BUDGET_BYTES", str(7 * 2**30))),
        others=int(env.get("OTHERS_BYTES", str(7 * 2**30))),
        stale=float(env.get("STALE_SECONDS", "172800")),
        recent=float(env.get("RECENT_SECONDS", "900")),
        max_deletes=int(env.get("MAX_DELETES", "100")),
        now=now or datetime.now(timezone.utc),
    )
    mode = env["MODE"]
    try:
        if mode == "pull_request_target":
            pruner.closed(env["CLOSED_PR"])
        elif mode in ("schedule", "workflow_dispatch"):
            pruner.sweep()
        elif mode == "caller":
            pruner.caller(env["CALLER_REF"])
        else:
            print(f"::error::unknown prune mode {mode}")
            return 1
    except RateLimited as stop:
        print(f"::warning::{stop}; stopped after {len(pruner.deleted)} deletes, the nightly sweep continues")
    print(api.usage())
    for line in pruner.errors:
        print(f"::error::deleting a cache failed: {line}")
    return 1 if pruner.errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""Replays cache saves against GitHub's eviction rule, for main_caches_test.py.

The scripts under test decide every save and delete; only the cache store is
simulated. It evicts the least recently used entries past the limit, whatever
branch they belong to, and entries unused for 7 days.
"""

import contextlib
from datetime import datetime, timedelta, timezone
import heapq
import io
import random

import main_caches
import prune_caches

# MB main's caches start with after a cold build and gain per push. Each push
# gains enough to save again, several times what most pushes really add.
GROWTH = 40
MAIN_SAVES = {
    "Repository checks": {"gufo-package-ccache-v1-": 268, "gufo-checked-ccache-v1-": 585},
    "Compiler cache warming": {"gufo-ccache-v1-": 415, "gufo-rust-v1-": 439},
    "Windows validation": {"gufo-windows-ccache-v2-bundle-": 120, "gufo-windows-ccache-v2-checks-": 160,
                           "gufo-windows-rust-v1-": 225, "gufo-vcpkg-v4-": 152, "gufo-npu-windows-v1-": 16},
    "Arch Linux package": {"gufo-aur-ccache-v1-": 349},
}
MAIN_ONCE = {
    "Repository checks": {"gufo-npu-designs-v2-": 20},
    "Windows validation": {"gufo-iron-windows-v1-": 602, "gufo-loom-upstream-windows-v1-": 30},
}
# The Nix installer and Magic Nix Cache actions' own entries.
NIX_ACTIONS = 138
RUST_RESET = 585  # warm-caches.yml starts the Rust cache over past this.
PR_SAVES = {
    "Windows validation": {"gufo-npu-output-windows-v1-": 3},
    "Linux validation": {"gufo-npu-designs-v2-": 20},
}
ORDER = random.Random(0)
# A run asks for room this long before its saves become visible at its end.
UPLOAD = timedelta(minutes=3)


def serve(entries, query):
    """What GitHub's cache list answers to `query`. Sorted by size, entries of
    one size come in another order each time, so pages repeat and lose some."""
    query = dict(part.split("=", 1) for part in query.split("&"))
    rows = [e for e in entries if e["ref"] == query.get("ref", e["ref"])]
    if query.get("sort") == "size_in_bytes" and query["direction"] == "desc":
        rows = sorted(ORDER.sample(rows, len(rows)), key=lambda e: -e["size_in_bytes"])
    start = (int(query["page"]) - 1) * int(query["per_page"])
    return {"total_count": len(rows), "actions_caches": rows[start:start + int(query["per_page"])]}


def text(when):
    return when.isoformat().replace("+00:00", "Z")


class Store:
    """The repository's caches, with the parts of prune_caches.Api it needs."""

    def __init__(self):
        self.entries, self.ids, self.now = [], 0, None
        self.last_save = {}
        self.aged, self.evicted, self.peak, self.refused, self.saved = [], [], 0, 0, 0

    def add(self, ref, key, mb):
        if any(e["ref"] == ref and e["key"] == key for e in self.entries):
            return
        self.ids += 1
        self.entries.append(dict(id=self.ids, ref=ref, key=key, size_in_bytes=mb * 10**6,
                                 created_at=text(self.now), last_accessed_at=text(self.now)))
        self.saved += 1
        if ref == main_caches.MAIN:
            self.last_save[prune_caches.family_of(key)] = self.now
        self.peak = max(self.peak, main_caches.size(self.entries))
        while main_caches.size(self.entries) > main_caches.LIMIT:
            self.evict(min(self.entries, key=lambda e: e["last_accessed_at"]))

    def evict(self, entry):
        self.entries.remove(entry)
        self.evicted.append(entry)

    def touch(self, ref):
        for entry in [*main_caches.newest(self.entries).values(), *(e for e in self.entries if "nix" in e["key"])]:
            entry["last_accessed_at"] = max(entry["last_accessed_at"], text(self.now))

    def caches(self, ref=None):
        return [e for e in self.entries if ref is None or e["ref"] == ref]

    def page(self, page, extra=""):
        return serve(self.entries, f"per_page={prune_caches.PAGE}&page={page}{extra}")

    def pr_state(self, _):
        return "open"

    def delete(self, id_):
        self.entries = [e for e in self.entries if e["id"] != id_]
        return prune_caches.Response(204, {}, "")


def simulate(runs, careless=0, store=None, merged=None):
    """runs: (workflow, ref, start, end, run id). careless: MB of a large save
    that every pull request run attempts as well. merged: when a pull request
    closes, which prunes other refs."""
    queue, order = [], 0
    if store is None:
        store = Store()
        store.now = min(r[2] for r in runs)
        store.add(main_caches.MAIN, "determinatesystem-nix", NIX_ACTIONS)

    def at(when, action, *args):
        nonlocal order
        order += 1
        # At the same instant, a finished run's saves are visible to the next.
        heapq.heappush(queue, (when, action != store.add, order, action, args))

    def grown(family, start):
        held = main_caches.newest(store.entries).get(family)
        mb = held["size_in_bytes"] // 10**6 if held else 0
        if not held or family == "gufo-rust-v1-" and mb > RUST_RESET:
            return start
        return min(mb + GROWTH, prune_caches.CAPS[family] * 95 // 10**8)

    def ask_main(visible, families, run):
        # Toolboxes' workflow saves the AUR cache without asking.
        if "gufo-aur-ccache-v1-" in families or main_caches.room(store.entries, main_caches.MAIN, tuple(families)):
            for family, start in families.items():
                at(visible, store.add, main_caches.MAIN, f"{family}h-{run}-1", grown(family, start))
        else:
            store.refused += 1

    def ask_once(visible, family, mb):
        if family not in main_caches.newest(store.entries) and main_caches.room(
                store.entries, main_caches.MAIN, (family,)):
            at(visible, store.add, main_caches.MAIN, family + "h", mb)

    def ask_other(visible, ref, key, mb):
        if main_caches.room(store.entries, ref) and mb * 10**6 <= main_caches.OTHERS_ENTRY:
            at(visible, store.add, ref, key, mb)

    def prune(act, *args):
        pruner = prune_caches.Pruner(store, others=main_caches.OTHERS_CAP, now=store.now)
        with contextlib.redirect_stdout(io.StringIO()):
            getattr(pruner, act)(*args)

    if merged:
        at(merged, prune, "closed", "1")
    finished = {}
    for workflow, ref, start, end, run in sorted(runs, key=lambda r: r[2]):
        # Each workflow's concurrency group starts a run only once the
        # previous one on its ref, cancelled or not, has ended.
        start = max(start, finished.get((workflow, ref), start))
        end = finished[workflow, ref] = max(end, start)
        at(start, store.touch, ref)
        asked = max(start, end - UPLOAD)
        if ref == main_caches.MAIN:
            for family, mb in MAIN_SAVES.get(workflow, {}).items():
                at(asked, ask_main, end, {family: mb}, run)
            for family, mb in MAIN_ONCE.get(workflow, {}).items():
                at(asked, ask_once, end, family, mb)
        else:
            for prefix, mb in PR_SAVES.get(workflow, {}).items():
                at(asked, ask_other, end, ref, f"{prefix}{run}", mb)
            if careless:
                at(asked, ask_other, end, ref, f"gufo-careless-{run}-1", careless)
        at(end + timedelta(minutes=1), prune, "caller", ref)
    while queue:
        store.now, _, _, action, args = heapq.heappop(queue)
        for entry in [e for e in store.entries
                      if store.now - main_caches.parse_time(e["last_accessed_at"]) > timedelta(days=7)]:
            store.evict(entry)
            store.aged.append(entry)
        action(*args)
    return store


def burst(start=datetime(2026, 12, 21, 8, tzinfo=timezone.utc), pull_requests=60, pushes=12):
    """An hour with every pull request active and main pushed every 5 minutes."""
    runs, run = [], 10**10
    for push in range(-6, pushes):
        for workflow in MAIN_SAVES:
            run += 1
            begin = start + timedelta(minutes=5 * push) - (timedelta(hours=3) if push < 0 else timedelta())
            runs.append((workflow, main_caches.MAIN, begin, begin + timedelta(minutes=9 if push < 0 else 5), run))
    for pr in range(pull_requests):
        for workflow in ("Repository checks", "Linux validation", "Windows validation"):
            run += 1
            begin = start + timedelta(minutes=pr % 40)
            runs.append((workflow, f"refs/pull/{pr}/merge", begin, begin + timedelta(minutes=15), run))
    return runs

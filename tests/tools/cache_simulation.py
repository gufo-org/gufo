"""Replays cache saves against GitHub's eviction rule, for main_caches_test.py.

The scripts under test decide every save and delete; only the cache store is
simulated. It evicts the least recently used entries past the limit, whatever
branch they belong to, and entries unused for 7 days.
"""

import contextlib
from datetime import datetime, timedelta, timezone
import heapq
import io

import main_caches
import prune_caches

# Sizes in MB: main's live copies as measured in December 2026, rounded up, and
# what a pull request saves when it changed the inputs.
MAIN_SAVES = {
    "Repository checks": {"gufo-package-ccache-v1-h": 300, "gufo-checked-ccache-v1-h": 1000},
    "Compiler cache warming": {"gufo-ccache-v1-h": 420, "gufo-rust-v1-h": 440},
    "Windows validation": {"gufo-windows-ccache-v2-bundle-h": 360, "gufo-windows-ccache-v2-checks-h": 630,
                           "gufo-vcpkg-v4-h": 160, "gufo-npu-windows-v1-h": 16},
    "Arch Linux package": {"gufo-aur-ccache-v1": 350},
}
MAIN_ONCE = {
    "Repository checks": {"gufo-npu-designs-v2-h": (20, 25)},
    "Windows validation": {"gufo-therock-v2-h": (1630, main_caches.THEROCK_MB), "gufo-iron-windows-v1-h": (610, 700),
                           "gufo-loom-runtime-windows-v1-h": (9, 10)},
}
PR_SAVES = {
    "Windows validation": {"gufo-npu-output-windows-v1-": (3, 10), "gufo-loom-runtime-windows-v1-": (9, 10)},
    "Linux validation": {"gufo-npu-designs-v2-": (20, 25)},
}
# A run asks for room this long before its saves become visible at its end.
UPLOAD = timedelta(minutes=3)


def text(when):
    return when.isoformat().replace("+00:00", "Z")


class Store:
    """The repository's caches, with the parts of prune_caches.Api it needs."""

    def __init__(self):
        self.entries, self.ids, self.now = [], 0, None
        self.aged, self.evicted, self.peak, self.refused, self.saved = [], [], 0, 0, 0

    def add(self, ref, key, mb):
        if any(e["ref"] == ref and e["key"] == key for e in self.entries):
            return
        self.ids += 1
        self.entries.append(dict(id=self.ids, ref=ref, key=key, size_in_bytes=mb * 10**6,
                                 created_at=text(self.now), last_accessed_at=text(self.now)))
        self.saved += 1
        self.peak = max(self.peak, main_caches.size(self.entries))
        while main_caches.size(self.entries) > main_caches.LIMIT:
            self.evict(min(self.entries, key=lambda e: e["last_accessed_at"]))

    def evict(self, entry):
        self.entries.remove(entry)
        self.evicted.append(entry)

    def touch(self, ref):
        for family, entry in main_caches.newest(self.entries).items():
            entry["last_accessed_at"] = max(entry["last_accessed_at"], text(self.now))

    def caches(self, ref=None):
        return [e for e in self.entries if ref is None or e["ref"] == ref]

    def pr_state(self, _):
        return "open"

    def delete(self, id_):
        self.entries = [e for e in self.entries if e["id"] != id_]
        return prune_caches.Response(204, {}, "")


def simulate(runs, others_mb=0):
    """runs: (workflow, ref, start, end, run id). others_mb: a careless save
    that every pull request run attempts as well."""
    store, queue, order = Store(), [], 0

    def at(when, action, *args):
        nonlocal order
        order += 1
        # At the same instant, a finished run's saves are visible to the next.
        heapq.heappush(queue, (when, action != store.add, order, action, args))

    def ask(visible, ref, key, mb, needed):
        # Toolboxes' workflow saves the AUR cache without asking.
        if key.startswith("gufo-aur-") or main_caches.room(store.entries, ref, needed * 10**6):
            at(visible, store.add, ref, key, mb)
        else:
            store.refused += 1

    def prune(ref):
        pruner = prune_caches.Pruner(store, others=main_caches.OTHERS_CAP, now=store.now)
        with contextlib.redirect_stdout(io.StringIO()):
            pruner.caller(ref)

    finished = {}
    for workflow, ref, start, end, run in sorted(runs, key=lambda r: r[2]):
        # Each workflow's concurrency group starts a run only once the
        # previous one on its ref, cancelled or not, has ended.
        start = max(start, finished.get((workflow, ref), start))
        end = finished[workflow, ref] = max(end, start)
        at(start, store.touch, ref)
        asked = max(start, end - UPLOAD)
        if ref == main_caches.MAIN:
            for prefix, mb in MAIN_SAVES.get(workflow, {}).items():
                at(asked, ask, end, ref, f"{prefix}-{run}-1", mb, 0)
            for key, (mb, needed) in MAIN_ONCE.get(workflow, {}).items():
                at(asked, ask, end, ref, key, mb, needed)
        else:
            for prefix, (mb, needed) in PR_SAVES.get(workflow, {}).items():
                at(asked, ask, end, ref, f"{prefix}{run}", mb, needed)
            if others_mb:
                at(asked, ask, end, ref, f"gufo-careless-{run}-1", others_mb, others_mb)
        at(end + timedelta(minutes=1), prune, ref)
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

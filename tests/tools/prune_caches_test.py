#!/usr/bin/env python3
"""CPU-only regressions for the Actions cache prune, with a stubbed gh."""

import contextlib
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
import random
from pathlib import Path
import sys
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("prune_caches", ROOT / "tools/ci/prune_caches.py")
PRUNE = importlib.util.module_from_spec(SPEC)
sys.modules["prune_caches"] = PRUNE
SPEC.loader.exec_module(PRUNE)
sys.path[:0] = [str(ROOT / "tools/ci"), str(ROOT / "tests/tools")]
import cache_simulation  # noqa: E402

NOW = datetime(2026, 11, 24, 12, tzinfo=timezone.utc)
MIB = 2**20


def stamp(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).isoformat().replace("+00:00", "Z")


def entry(id_, ref, key, mib, hours_ago=5):
    return dict(id=id_, ref=ref, key=key, size_in_bytes=int(mib * MIB),
                created_at=stamp(hours_ago), last_accessed_at=stamp(hours_ago))


class StubGh:
    """Serves a cache list and answers deletes from a scripted queue."""

    def __init__(self, entries, deletes=()):
        self.entries = entries
        self.deletes = list(deletes)
        self.deleted = []
        self.calls = 0

    def __call__(self, args):
        self.calls += 1
        method, path = args[1], args[2]
        if method == "GET":
            body = json.dumps(cache_simulation.serve(self.entries, path.partition("?")[2]))
            return PRUNE.Response(200, {}, body)
        response = self.deletes.pop(0) if self.deletes else PRUNE.Response(204, {}, "")
        if response.status == 204:
            self.deleted.append(int(path.rsplit("/", 1)[1]))
        return response


def api(stub, retry_seconds=60):
    slept = []
    clock = lambda: NOW.timestamp()
    return PRUNE.Api("o/r", run=stub, sleep=slept.append, clock=clock,
                     retry_seconds=retry_seconds), slept


def pruner(api_, **kwargs):
    return PRUNE.Pruner(api_, now=NOW, **kwargs)


def run_main(api_, **env):
    env = {"MODE": "caller", "CALLER_REF": "refs/pull/7/merge", "GH_REPO": "o/r",
           "BUDGET_BYTES": str(10 * MIB), **env}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = PRUNE.main(env, api_, now=NOW)
    return code, out.getvalue()


TOO_MANY = PRUNE.Response(429, {"retry-after": "7"}, "", "gh: HTTP 429")
SECONDARY = PRUNE.Response(
    403, {}, '{"message":"You have exceeded a secondary rate limit."}', "gh: HTTP 403")
FORBIDDEN = PRUNE.Response(
    403, {}, '{"message":"Resource not accessible by integration"}', "gh: HTTP 403")


class ParseTest(unittest.TestCase):
    def test_include_output(self):
        r = PRUNE.parse("HTTP/2.0 429 Too Many Requests\r\nRetry-After: 30\r\n\r\n{}", "gh: HTTP 429", 1)
        self.assertEqual((r.status, r.headers["retry-after"], r.body), (429, "30", "{}"))
        self.assertTrue(PRUNE.rate_limited(r))

    def test_secondary_limit_is_a_rate_limit_and_permissions_are_not(self):
        self.assertTrue(PRUNE.rate_limited(SECONDARY))
        self.assertTrue(PRUNE.rate_limited(PRUNE.Response(403, {"x-ratelimit-remaining": "0"}, "")))
        self.assertFalse(PRUNE.rate_limited(FORBIDDEN))


class RetryTest(unittest.TestCase):
    def test_429_is_retried_after_retry_after(self):
        stub = StubGh([], [TOO_MANY, SECONDARY])
        a, slept = api(stub, retry_seconds=240)
        self.assertEqual(a.delete(1).status, 204)
        self.assertEqual(slept[:2], [7.0, 120.0])  # Retry-After, then backoff.

    def test_reset_header_applies_once_the_quota_is_spent(self):
        reset = str(int(NOW.timestamp()) + 42)
        spent = PRUNE.Response(429, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset}, "")
        a, slept = api(StubGh([], [spent]))
        a.delete(1)
        self.assertEqual(slept[0], 42.0)

    def test_secondary_limit_with_quota_left_backs_off_a_minute(self):
        # Every response carries the primary reset, up to an hour away.
        reset = str(int(NOW.timestamp()) + 2400)
        left = PRUNE.Response(429, {"x-ratelimit-remaining": "4800", "x-ratelimit-reset": reset}, "")
        stub = StubGh([], [left, left])
        a, slept = api(stub, retry_seconds=240)
        self.assertEqual(a.delete(1).status, 204)
        self.assertEqual(slept[:2], [60.0, 120.0])
        a, slept = api(StubGh([], [left] * 5), retry_seconds=240)
        with self.assertRaises(PRUNE.RateLimited):
            a.delete(1)
        self.assertEqual(slept, [60.0, 120.0])  # 240 more would pass the budget.

    def test_retry_budget_stops_the_prune_without_failing(self):
        entries = [entry(i, "refs/pull/7/merge", f"k{i}", 5) for i in range(1, 4)]
        stub = StubGh(entries, [TOO_MANY] * 50)
        a, slept = api(stub, retry_seconds=20)
        code, out = run_main(a)
        self.assertEqual(code, 0, out)
        self.assertIn("::warning::rate limited", out)
        self.assertLessEqual(sum(s for s in slept if s > 1), 20)
        self.assertEqual(stub.deleted, [])

    def test_permission_error_fails_the_job(self):
        entries = [entry(1, "refs/pull/7/merge", "k1", 20)]
        a, _ = api(StubGh(entries, [FORBIDDEN]))
        code, out = run_main(a)
        self.assertEqual(code, 1)
        self.assertIn("::error::deleting a cache failed", out)

    def test_missing_entry_is_not_an_error(self):
        entries = [entry(1, "refs/pull/7/merge", "k1", 20)]
        a, _ = api(StubGh(entries, [PRUNE.Response(404, {}, "")]))
        self.assertEqual(run_main(a)[0], 0)


class SelectionTest(unittest.TestCase):
    def test_budget_evicts_large_idle_entries_before_tiny_ones(self):
        nix = [entry(100 + i, "refs/pull/8/merge", f"{i:032d}.narinfo-x", 0.01, 30) for i in range(500)]
        big = entry(1, "refs/pull/8/merge", "gufo-ccache-v1-a-12345678-1", 300, 10)
        main = entry(2, "refs/heads/main", "gufo-therock-v2-x", 900, 40)
        p = pruner(api(StubGh([]))[0], budget=1000 * MIB)
        chosen = p.over_budget(nix + [big, main])
        self.assertEqual([e["id"] for e in chosen], [1])

    def test_recent_and_main_entries_are_spared(self):
        recent = entry(1, "refs/pull/8/merge", "a", 500, hours_ago=0.1)
        main = entry(2, "refs/heads/main", "b", 500)
        self.assertEqual(pruner(api(StubGh([]))[0], budget=0).over_budget([recent, main]), [])

    def test_superseded_keeps_the_newest_run(self):
        rows = [entry(1, "refs/pull/8/merge", "gufo-rust-v1-x-45000000001-1", 10),
                entry(2, "refs/pull/8/merge", "gufo-rust-v1-x-45000000002-1", 10),
                entry(3, "refs/heads/main", "gufo-rust-v1-x-45000000000-1", 10)]
        self.assertEqual([e["id"] for e in pruner(api(StubGh([]))[0]).superseded(rows)], [1])

    def test_main_loses_large_caches_without_a_cap(self):
        main = "refs/heads/main"
        rows = [entry(1, main, "gufo-therock-v2-sdk.tar.gz", 1550), entry(2, main, "gufo-rust-v1-a-12345678-1", 400),
                entry(3, main, "gufo-npu-output-windows-v1-a", 1), entry(4, main, "determinatesystem-nix", 80),
                entry(5, main, "gufo-new-v1-a", 100, hours_ago=0.1),
                entry(6, "refs/heads/topic", "gufo-new-v1-a", 100)]
        for env in ({"MODE": "caller", "CALLER_REF": main}, {"MODE": "schedule"}):
            stub = StubGh(rows)
            code, _ = run_main(api(stub)[0], BUDGET_BYTES=str(10**10), **env)
            self.assertEqual((code, stub.deleted), (0, [1]))

    def test_delete_cap_stops_with_a_warning(self):
        entries = [entry(i, "refs/pull/9/merge", f"k{i}", 1) for i in range(1, 30)]
        stub = StubGh(entries)
        a, _ = api(stub)
        code, out = run_main(a, MODE="pull_request_target", CLOSED_PR="9", MAX_DELETES="10")
        self.assertEqual((code, len(stub.deleted)), (0, 10))
        self.assertIn("stopped after 10 deletes", out)


class ListingTest(unittest.TestCase):
    MAIN = "refs/heads/main"

    def repository(self, nix=5000, seed=0):
        """Sizes as in the repository: a few large caches and thousands of Nix files, half below 300 bytes."""
        random_ = random.Random(seed)
        rows = [entry(i, self.MAIN, f"gufo-main-{i}", 300, random_.uniform(1, 40)) for i in range(1, 12)]
        rows += [entry(100 + i, f"refs/pull/{i % 40}/merge", f"gufo-npu-{i}", 2.5, random_.uniform(0, 40))
                 for i in range(80)]
        for i in range(nix):
            size = 280 if i % 2 else int(random_.paretovariate(0.6) * 300) % 700_000
            rows.append({**entry(1000 + i, f"refs/pull/{i % 40}/merge", f"{i:032d}.nar", 0, random_.uniform(0, 40)),
                         "size_in_bytes": size})
        random_.shuffle(rows)
        return rows

    def others(self, rows):
        return sum(e["size_in_bytes"] for e in rows if e["ref"] != self.MAIN)

    def test_ordinary_prune_reads_a_few_pages(self):
        rows = self.repository()
        stub = StubGh(rows)
        code, out = run_main(api(stub)[0], MODE="pull_request_target", CLOSED_PR="99", BUDGET_BYTES=str(7 * 2**30),
                             OTHERS_BYTES=str(self.others(rows) * 3 // 2))
        self.assertEqual((code, stub.deleted), (0, []))
        self.assertLessEqual(stub.calls, 12)  # The full list alone takes 51.
        self.assertIn(f"GitHub API: {stub.calls} requests here", out)

    def test_decides_like_the_full_list_at_every_cap(self):
        for seed in range(3):
            rows = self.repository(nix=1500, seed=seed)
            total, others = sum(e["size_in_bytes"] for e in rows), self.others(rows)
            for off in (-10**8, -10**6, -300, -1, 0, 1, 300, 10**6, 10**8):
                for budget, cap in ((10**11, others + off), (total + off, 10**11)):
                    with self.subTest(seed=seed, off=off, budget=budget):
                        a, _ = api(StubGh([]))
                        expected = pruner(a, budget=budget, others=cap).over_budget(rows)[:100]
                        stub = StubGh(rows)
                        pruner(api(stub)[0], budget=budget, others=cap).evict()
                        self.assertEqual(stub.deleted, [e["id"] for e in expected])

    def test_full_list_is_complete(self):
        """Pages by size repeat and lack entries of equal size."""
        rows = self.repository(nix=1500)
        listing = PRUNE.Listing(api(StubGh(rows))[0])
        for page in range(2, 17):
            listing.read(page)
        self.assertLess(len(listing.known()), len(rows))
        self.assertEqual({e["id"] for e in listing.everything()}, {e["id"] for e in rows})
        least, most = ([e["size_in_bytes"] for e in entries] for entries in listing.bounds())
        self.assertLessEqual(sum(least), sum(e["size_in_bytes"] for e in rows))
        self.assertGreaterEqual(sum(most), sum(e["size_in_bytes"] for e in rows))

    def test_a_missing_count_is_an_error(self):
        with unittest.mock.patch.object(cache_simulation, "serve", lambda *_: {"actions_caches": []}):
            with self.assertRaisesRegex(RuntimeError, "total_count"):
                PRUNE.Listing(api(StubGh([]))[0])

    def test_an_unsorted_answer_is_not_trusted(self):
        rows = self.repository(nix=1500)
        stub = StubGh(rows)
        serve = cache_simulation.serve
        with unittest.mock.patch.object(cache_simulation, "serve",
                                        lambda e, query: serve(e, query.replace("size_in_bytes", "created_at"))):
            entries = PRUNE.Listing(api(stub)[0]).enough(lambda e: self.others(e) > 10**12)
        self.assertEqual(sorted(e["id"] for e in entries), sorted(e["id"] for e in rows))


if __name__ == "__main__":
    sys.exit(unittest.main())

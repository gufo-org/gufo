#!/usr/bin/env python3
"""CPU-only regressions for keeping main's Actions caches, with a stubbed gh."""

import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ci"))
sys.path.insert(0, str(ROOT / "tests/tools"))
import cache_simulation  # noqa: E402
import main_caches  # noqa: E402
import prune_caches  # noqa: E402

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
MB = 10**6
PR = "refs/pull/7/merge"
ONCE = ("gufo-iron-windows-v1-", "gufo-npu-designs-v2-", "gufo-loom-upstream-windows-v1-")


def stamp(hours):
    return (NOW - timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


def entry(ref, key, mb, hours=5):
    return dict(id=f"{ref} {key}", ref=ref, key=key, size_in_bytes=mb * MB, created_at=stamp(hours), last_accessed_at=stamp(hours))


def main_set(mb=10, without=""):
    return [entry(main_caches.MAIN, f + ("hash" if f in ONCE else "hash-51212191947-1"), mb)
            for f in main_caches.FAMILIES if not (without and f.startswith(without))]


def run(event="push", status="completed", minutes=600):
    return {"event": event, "id": 5, "status": status, "created_at": stamp(minutes / 60)}


class StubGh:
    def __init__(self, entries, runs=(), post=204, listing=200):
        self.entries, self.runs, self.post, self.listing = entries, list(runs), post, listing
        self.started, self.listed = [], 0

    def __call__(self, args):
        if args[1] == "POST":
            self.started.append((args[2].split("/")[-2], args[3:]))
            return prune_caches.Response(self.post, {}, "")
        if "/runs?" in args[2]:
            return prune_caches.Response(200, {}, json.dumps({"workflow_runs": self.runs}))
        self.listed += 1
        return prune_caches.Response(self.listing, {}, json.dumps(
            cache_simulation.serve(self.entries, args[2].partition("?")[2])))


def call(command, stub, **env):
    out = io.StringIO()
    api = prune_caches.Api("o/r", run=stub, sleep=lambda _: None)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = main_caches.main(command.split(), env, api, NOW)
    return code, out.getvalue()


class RoomTest(unittest.TestCase):
    def test_the_budget_holds_two_copies_of_everything(self):
        """Also of IRON, whose second copy committed() leaves out."""
        nix_actions = 200 * MB
        self.assertEqual(set(main_caches.FAMILIES), set(prune_caches.CAPS))
        self.assertLessEqual(2 * sum(prune_caches.CAPS.values()) + main_caches.OTHERS_CAP + nix_actions
                             + 10 * main_caches.OTHERS_ENTRY, main_caches.LIMIT)

    def test_full_caches_never_stop_main_from_refreshing_them(self):
        full = [dict(e, size_in_bytes=prune_caches.CAPS[f]) for e, f in zip(main_set(), main_caches.FAMILIES)]
        full.append(entry(PR, "gufo-x", main_caches.OTHERS_CAP // MB))
        for family in main_caches.FAMILIES:
            self.assertTrue(main_caches.room(full, main_caches.MAIN, (family,)))
            second = dict(next(e for e in full if e["key"].startswith(family)))
            self.assertFalse(main_caches.room(full + [second], main_caches.MAIN, (family,)))
            self.assertTrue(main_caches.room(full + [second], main_caches.MAIN))

    def test_new_iron_pins_find_room_beside_the_old_copy(self):
        iron = "gufo-iron-windows-v1-"
        # Two copies of everything else, each at its cap.
        entries = [dict(e, size_in_bytes=prune_caches.CAPS[f]) for e, f in zip(main_set(), main_caches.FAMILIES)
                   for _ in range(1 if f == iron else 2)]
        entries += [entry(PR, "gufo-x", main_caches.OTHERS_CAP // MB), entry(main_caches.MAIN, "nix", 200)]
        self.assertTrue(main_caches.room(entries, main_caches.MAIN, (iron,)))
        entries.append(entry(main_caches.MAIN, "gufo-unknown", 450))
        self.assertTrue(main_caches.room(entries, main_caches.MAIN))
        self.assertFalse(main_caches.room(entries, main_caches.MAIN, (iron,)))

    def test_other_refs_share_one_cap(self):
        cap, largest = main_caches.OTHERS_CAP // MB, main_caches.OTHERS_ENTRY // MB
        entries = main_set() + [entry("refs/pull/8/merge", "gufo-x", cap - largest)]
        self.assertTrue(main_caches.room(entries, PR))
        entries.append(entry("refs/pull/9/merge", "gufo-x", 1))
        self.assertFalse(main_caches.room(entries, PR))
        self.assertTrue(main_caches.room(entries, main_caches.MAIN))

    def test_command_answers_for_the_running_ref(self):
        full = StubGh(main_set() + [entry(PR, "gufo-x", 500)])
        self.assertEqual(call("room", full, GITHUB_REF=PR), (0, "save=false\n"))
        self.assertEqual(call("room gufo-rust-v1-", full, GITHUB_REF=main_caches.MAIN), (0, "save=true\n"))

    def test_an_unreadable_list_saves_nothing(self):
        self.assertEqual(call("room", StubGh([], listing=500), GITHUB_REF=main_caches.MAIN), (0, "save=false\n"))


class SeedTest(unittest.TestCase):
    def test_nothing_starts_while_main_holds_every_cache(self):
        stub = StubGh(main_set())
        self.assertEqual(call("seed", stub), (0, ""))
        self.assertEqual(stub.started, [])

    def test_a_lost_cache_starts_its_workflow_on_main(self):
        stub = StubGh(main_set(without="gufo-iron"), [run()])
        self.assertEqual(call("seed", stub)[0], 0)
        self.assertEqual(stub.started, [
            ("devlab-windows.yml", ["-f", "ref=main", "-f", "inputs[caches-only]=true"])])

    def test_nothing_starts_that_could_not_save(self):
        stub = StubGh(main_set(without="gufo-iron") + [entry(PR, "gufo-x", 9000)], [run()])
        call("seed", stub)
        self.assertEqual(stub.started, [])

    def test_only_a_push_run_may_replace_itself(self):
        own = {"GITHUB_RUN_ID": "5", "GITHUB_EVENT_NAME": "push"}
        lost = main_set(without="gufo-iron")
        for env, started in ((own, 1), ({**own, "GITHUB_RUN_ID": "6"}, 0),
                             ({**own, "GITHUB_EVENT_NAME": "workflow_dispatch"}, 0)):
            stub = StubGh(lost, [run(status="in_progress")])
            call("seed", stub, **env)
            self.assertEqual(len(stub.started), started, env)

    def test_an_entry_of_another_ref_does_not_count(self):
        stub = StubGh(main_set(without="gufo-rust") + [entry(PR, "gufo-rust-v1-hash-51212191947-1", 1)], [run()])
        call("seed", stub)
        self.assertEqual([w for w, _ in stub.started], ["warm-caches.yml"])

    def test_active_and_recent_runs_hold_it_back(self):
        for r in (run(status="queued"), run(status="in_progress"), run("workflow_dispatch", minutes=30)):
            stub = StubGh([], [r])
            self.assertEqual(call("seed", stub)[0], 0)
            self.assertEqual(stub.started, [], r)
        stub = StubGh([], [run("workflow_dispatch", minutes=300)])
        call("seed", stub)
        self.assertEqual(len(stub.started), len(main_caches.SEEDERS))

    def test_a_refused_start_fails_the_job(self):
        code, out = call("seed", StubGh([], post=403))
        self.assertEqual(code, 1)
        self.assertIn("::error::starting checks.yml failed", out)

    def test_an_unreadable_list_fails_only_the_nightly_run(self):
        for command in ("seed", "report"):
            self.assertEqual(call(command, StubGh([], listing=500), MODE="caller")[0], 0)
            self.assertEqual(call(command, StubGh([], listing=500), MODE="schedule")[0], 1)


class ReportTest(unittest.TestCase):
    def test_a_complete_set_passes(self):
        code, out = call("report", StubGh(main_set()), MODE="schedule")
        self.assertEqual(code, 0)
        self.assertNotIn("::", out)
        self.assertIn("| `gufo-rust-v1-*` | 10 |", out)

    def test_only_the_nightly_run_fails(self):
        stub = StubGh(main_set(without="gufo-rust") + [entry(PR, "gufo-x", 600)])
        code, out = call("report", stub, MODE="caller")
        self.assertEqual((code, out.count("::warning::")), (0, 2))
        code, out = call("report", stub, MODE="schedule")
        self.assertEqual((code, out.count("::error::")), (1, 2))


    def test_no_room_and_oversized_entries_are_reported(self):
        big = [e if not e["key"].startswith("gufo-rust") else dict(e, size_in_bytes=700 * MB) for e in main_set()]
        code, out = call("report", StubGh(big + [entry(main_caches.MAIN, "gufo-unknown", 6000)]), MODE="schedule")
        self.assertEqual(code, 1)
        self.assertIn("main has no room to save", out)
        self.assertIn("above its cap of 650 MB", out)


class BurstTest(unittest.TestCase):
    """main keeps and refreshes every cache while 60 pull requests and 12
    pushes save at once, with caches that grow on every push."""

    def check(self, store):
        self.assertEqual([e["key"] for e in store.evicted], [])
        self.assertLessEqual(store.peak, main_caches.LIMIT)
        self.assertEqual(set(main_caches.newest(store.entries)), set(main_caches.FAMILIES))

    def test_nothing_is_evicted_and_saves_go_on(self):
        for careless in (0, 400):
            store = cache_simulation.simulate(cache_simulation.burst(), careless)
            self.check(store)
            for family, _ in ((f, s) for w in cache_simulation.MAIN_SAVES.values() for f, s in w.items()):
                self.assertLess(store.now - store.last_save[family], timedelta(minutes=35), family)

    def test_caches_at_their_caps_keep_being_refreshed(self):
        start = datetime(2026, 12, 21, 8, tzinfo=timezone.utc)
        runs = [(workflow, main_caches.MAIN, start + timedelta(minutes=30 * n), start + timedelta(minutes=30 * n + 10),
                 10**10 + n) for n in range(200) for workflow in cache_simulation.MAIN_SAVES]
        store = cache_simulation.simulate(runs)
        self.check(store)
        # At worst every other run waits for the prune of a superseded copy.
        self.assertLessEqual(store.refused, store.saved)
        checked = main_caches.newest(store.entries)["gufo-checked-ccache-v1-"]
        self.assertEqual(checked["size_in_bytes"], prune_caches.CAPS["gufo-checked-ccache-v1-"] * 95 // 10**8 * MB)
        self.assertLess(store.now - min(store.last_save[f] for w in cache_simulation.MAIN_SAVES.values() for f in w),
                        timedelta(minutes=35))

    def test_one_round_of_runs_restores_an_evicted_set(self):
        """The state of 2026-12-23: 12 GB, pull requests hold most of it, and
        main lacks its two package caches."""
        merge = datetime(2026, 12, 23, 20, tzinfo=timezone.utc)
        store = cache_simulation.Store()
        store.now = merge - timedelta(hours=1)
        store.entries = [dict(e, id=n) for n, e in enumerate(
            [entry(main_caches.MAIN, key, mb, 9) for key, mb in (
                ("gufo-windows-ccache-v2-checks-h-51212191947-1", 628), ("gufo-iron-windows-v1-h", 602),
                ("gufo-rust-v1-h-51291247290-1", 434), ("gufo-ccache-v1-h-51291247290-1", 408),
                ("gufo-windows-ccache-v2-bundle-h-51212191947-1", 353), ("gufo-vcpkg-v4-h-51212191947-1", 152),
                ("gufo-npu-designs-v2-h", 20), ("gufo-loom-upstream-windows-v1-h", 9),
                ("determinatesystem-nix", cache_simulation.NIX_ACTIONS))]
            + [entry(f"refs/pull/{n}/merge", "gufo-therock-v2-x", 1626, 2) for n in range(4)]
            + [entry(f"refs/pull/{n}/merge", "gufo-windows-ccache-v2-checks-h-51293878755-1", 705, 2)
               for n in range(4, 8)], start=1)]
        store.ids = 100
        self.assertGreater(main_caches.size(store.entries), 11.5 * main_caches.GB)
        self.assertFalse(main_caches.room(store.entries, main_caches.MAIN))
        runs = [(workflow, main_caches.MAIN, merge, merge + timedelta(minutes=20), 52000000000 + n)
                for n, workflow in enumerate(cache_simulation.MAIN_SAVES)]
        store = cache_simulation.simulate(runs, store=store, merged=merge + timedelta(minutes=1))
        self.check(store)


class RequestTest(unittest.TestCase):
    def test_no_command_reads_the_full_list(self):
        rows = main_set(without="gufo-aur") + [{**entry(PR, f"{i}.nar", 0), "size_in_bytes": 300} for i in range(3000)]
        for command, env in (("seed", {}), ("report", {}), ("room", {"GITHUB_REF": PR})):
            stub = StubGh(rows)
            self.assertEqual(call(command, stub, **env)[0], 0)
            self.assertLessEqual(stub.listed, 4, command)  # The full list takes 31.
            self.assertEqual([name for name, _ in stub.started], ["arch-package.yml"] if command == "seed" else [])

    def test_a_retry_leaves_only_the_answer_on_standard_output(self):
        """The room steps append standard output to $GITHUB_OUTPUT."""
        stub, limits = StubGh(main_set()), [prune_caches.Response(429, {"retry-after": "1"}, "")]
        out = io.StringIO()
        api = prune_caches.Api("o/r", run=lambda args: limits.pop() if limits else stub(args), sleep=lambda _: None)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            main_caches.main(["room"], {"GITHUB_REF": PR}, api, NOW)
        self.assertEqual((limits, out.getvalue()), ([], "save=true\n"))


if __name__ == "__main__":
    sys.exit(unittest.main())

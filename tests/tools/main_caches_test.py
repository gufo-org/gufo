#!/usr/bin/env python3
"""CPU-only regressions for keeping main's Actions caches, with a stubbed gh."""

import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import re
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
ONCE = ("gufo-therock-v2-", "gufo-iron-windows-v1-", "gufo-npu-designs-v2-", "gufo-loom-runtime-windows-v1-")


def stamp(hours):
    return (NOW - timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


def entry(ref, key, mb, hours=5):
    return dict(ref=ref, key=key, size_in_bytes=mb * MB, created_at=stamp(hours), last_accessed_at=stamp(hours))


def main_set(mb=100, without=""):
    return [entry(main_caches.MAIN, f + ("hash" if f in ONCE else "hash-51212191947-1"), mb)
            for f in main_caches.FAMILIES if not (without and f.startswith(without))]


def run(event="push", status="completed", minutes=600):
    return {"event": event, "status": status, "created_at": stamp(minutes / 60)}


class StubGh:
    def __init__(self, entries, runs=(), post=204, listing=200):
        self.entries, self.runs, self.post, self.listing = entries, list(runs), post, listing
        self.started = []

    def __call__(self, args):
        if args[1] == "POST":
            self.started.append((args[2].split("/")[-2], args[3:]))
            return prune_caches.Response(self.post, {}, "")
        if "/runs?" in args[2]:
            return prune_caches.Response(200, {}, json.dumps({"workflow_runs": self.runs}))
        return prune_caches.Response(self.listing, {}, json.dumps({"actions_caches": self.entries}))


def call(command, stub, **env):
    out = io.StringIO()
    api = prune_caches.Api("o/r", run=stub, sleep=lambda _: None)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = main_caches.main(command.split(), env, api, NOW)
    return code, out.getvalue()


class RoomTest(unittest.TestCase):
    def test_reserves_a_second_copy_of_each_refreshed_cache(self):
        entries = main_set(100)
        refreshed = len(main_caches.FAMILIES) - len(ONCE)
        self.assertEqual(main_caches.refresh(entries), refreshed * 100 * MB)
        used = main_caches.size(entries) + main_caches.refresh(entries)
        spare = main_caches.LIMIT - main_caches.MARGIN - used
        self.assertTrue(main_caches.room(entries, main_caches.MAIN, spare))
        self.assertFalse(main_caches.room(entries, main_caches.MAIN, spare + 1))

    def test_other_refs_share_one_cap(self):
        cap, largest = main_caches.OTHERS_CAP, main_caches.OTHERS_ENTRY
        self.assertFalse(main_caches.room(main_set(), PR, largest + 1))
        entries = main_set() + [entry("refs/pull/8/merge", "gufo-x", (cap - largest) // MB)]
        self.assertTrue(main_caches.room(entries, PR, largest))
        entries.append(entry("refs/pull/9/merge", "gufo-x", 1))
        self.assertFalse(main_caches.room(entries, PR, largest))
        self.assertTrue(main_caches.room(entries, main_caches.MAIN, cap))

    def test_command_answers_for_the_running_ref(self):
        full = StubGh(main_set() + [entry(PR, "gufo-x", 500)])
        self.assertEqual(call("room 25", full, GITHUB_REF=PR), (0, "save=false\n"))
        self.assertEqual(call("room 25", full, GITHUB_REF=main_caches.MAIN), (0, "save=true\n"))

    def test_an_unreadable_list_saves_nothing(self):
        self.assertEqual(call("room", StubGh([], listing=500), GITHUB_REF=main_caches.MAIN), (0, "save=false\n"))


class SeedTest(unittest.TestCase):
    def test_nothing_starts_while_main_holds_every_cache(self):
        stub = StubGh(main_set())
        self.assertEqual(call("seed", stub), (0, ""))
        self.assertEqual(stub.started, [])

    def test_a_lost_cache_starts_its_workflow_on_main(self):
        stub = StubGh(main_set(without="gufo-therock"), [run()])
        self.assertEqual(call("seed", stub)[0], 0)
        self.assertEqual(stub.started, [
            ("devlab-windows.yml", ["-f", "ref=main", "-f", "inputs[caches-only]=true"])])

    def test_therock_is_not_built_for_without_room_to_save_it(self):
        stub = StubGh(main_set(500, without="gufo-therock"), [run()])
        call("seed", stub)
        self.assertEqual(stub.started, [])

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


class ReportTest(unittest.TestCase):
    def test_a_complete_set_passes(self):
        code, out = call("report", StubGh(main_set()), MODE="schedule")
        self.assertEqual(code, 0)
        self.assertNotIn("::", out)
        self.assertIn("| `gufo-rust-v1-*` | 100 |", out)

    def test_only_the_nightly_run_fails(self):
        stub = StubGh(main_set(without="gufo-rust") + [entry(PR, "gufo-x", 600)])
        code, out = call("report", stub, MODE="caller")
        self.assertEqual((code, out.count("::warning::")), (0, 2))
        code, out = call("report", stub, MODE="schedule")
        self.assertEqual((code, out.count("::error::")), (1, 2))


class BurstTest(unittest.TestCase):
    """main keeps every cache while 60 pull requests and 12 pushes save at once."""

    def check(self, store):
        self.assertEqual([e["key"] for e in store.evicted], [])
        self.assertLessEqual(store.peak, main_caches.LIMIT)
        self.assertEqual(set(main_caches.newest(store.entries)), set(main_caches.FAMILIES))

    def test_nothing_is_evicted_in_a_burst(self):
        self.check(cache_simulation.simulate(cache_simulation.burst()))

    def test_nor_when_every_pull_request_run_saves_a_large_copy(self):
        self.check(cache_simulation.simulate(cache_simulation.burst(), others_mb=400))


class WorkflowTest(unittest.TestCase):
    """The caches, workflows and inputs must match the workflow files."""

    def setUp(self):
        self.text = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / ".github/workflows").glob("*.yml")}

    def test_every_seeder_can_be_started_with_its_inputs(self):
        for seeder in main_caches.SEEDERS:
            text = self.text[seeder.workflow]
            self.assertIn("workflow_dispatch:", text)
            for name, _ in seeder.inputs:
                self.assertIn(f"      {name}:\n", text)
                self.assertIn(f"!inputs.{name}", text)

    def test_runs_that_save_on_main_never_overlap(self):
        """The reserve covers one extra copy per cache, so one save at a time."""
        for seeder in main_caches.SEEDERS:
            self.assertRegex(self.text[seeder.workflow], r"(?m)^concurrency:\n(  #.*\n)*  group: ", seeder.workflow)

    def test_every_save_asks_for_room(self):
        saves = 0
        for name, text in self.text.items():
            self.assertIsNone(re.search(r"uses: actions/cache@", text), f"{name}: restore and save separately")
            for step in re.split(r"\n      - (?=name:|uses:)", text):
                if "uses: actions/cache/save@" in step:
                    saves += 1
                    self.assertRegex(step, r"steps\.[a-z-]*room\.outputs\.save == 'true'", name)
        self.assertGreater(saves, 8)

    def test_caps_agree(self):
        self.assertIn(f"OTHERS_BYTES: '{main_caches.OTHERS_CAP}'", self.text["caches.yml"])
        self.assertIn(f"main_caches.py room {main_caches.THEROCK_MB} ", self.text["windows-build.yml"])


if __name__ == "__main__":
    sys.exit(unittest.main())

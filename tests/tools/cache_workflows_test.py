#!/usr/bin/env python3
"""Checks the workflow files against the cache budget and the packaging tools.

Not a CTest test: the source of the `check-tests` flake check has no .github, so
that a workflow edit does not rebuild every test. checks.yml runs this file with
the source-tree gates, and `nix flake check` as `cache-workflows`.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ci"))
import main_caches  # noqa: E402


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

    def test_closed_pull_requests_stop_the_groups_of_their_checks(self):
        """closed-pr.yml repeats the groups; a changed one would silently stop nothing."""
        def group_of(text):
            found = re.search(r"\nconcurrency:\n(?:  #.*\n)*  group: (>-\n(?:    .*\n)+|.*\n)", re.sub(r"\n +#.*", "", text))
            group = " ".join(found[1].removeprefix(">-").split())
            name = re.match(r"name: (.*)", text)[1]
            # What the devlab-functional group adds for events that workflow skips.
            group = re.sub(r"\$\{\{ \(\(github.event.action == 'synchronize'.*", "", group)
            return (group.replace("${{ github.workflow }}", name).replace("${{ github.ref }}", "refs/pull/N/merge")
                    .replace("${{ inputs.pr_number || github.event.pull_request.number }}", "N"))

        closed = self.text["closed-pr.yml"].replace("${{ github.event.pull_request.number }}", "N")
        self.assertEqual(re.findall(r"\n          - (.*)", closed),
                         [group_of(self.text[name]) for name in
                          ("checks.yml", "devlab-windows.yml", "devlab-linux.yml")])

    def test_no_required_check_is_skipped_by_closing(self):
        """A skipped job passes as a required check, also after the pull request is reopened."""
        for name in ("checks.yml", "devlab-windows.yml", "devlab-linux.yml", "pr-title.yml", "windows-build.yml"):
            triggers = self.text[name].split("\njobs:")[0]
            self.assertNotRegex(re.sub(r"#.*", "", triggers), r"\bclosed\b", name)

    def test_ignored_events_do_not_join_the_queue_of_the_comment(self):
        """Only one run can wait in a group; an ignored one would push out the end of a validation."""
        head, job = self.text["devlab-comment.yml"].split("\njobs:")
        self.assertNotIn("\nconcurrency:", head)
        self.assertRegex(job, r"\n    concurrency:\n      group: devlab-comment-\S*.*\n      cancel-in-progress: false\n")

    def test_every_save_asks_for_room(self):
        saves = 0
        for name, text in self.text.items():
            self.assertIsNone(re.search(r"uses: actions/cache@", text), f"{name}: restore and save separately")
            for step in re.split(r"\n      - (?=name:|uses:)", text):
                if "uses: actions/cache/save@" in step:
                    saves += 1
                    self.assertRegex(step, r"steps\.[a-z-]*room\.outputs\.save == 'true'", name)
        self.assertGreater(saves, 8)

    def test_prunes_of_main_use_its_current_caps(self):
        """An older run of main would delete a cache its own CAPS lacks."""
        checkout = self.text["caches.yml"].split("- name: Check out the prune script")[1].split("- name:")[0]
        self.assertIn("ref: ${{ github.event_name != 'pull_request' && 'refs/heads/main' || '' }}", checkout)

    def test_loom_is_saved_right_after_its_build_and_only_by_main(self):
        text = self.text["windows-build.yml"]
        steps = re.split(r"\n      - (?=name:|uses:)", text)
        names = [step.split("\n")[0].removeprefix("name: ") for step in steps]
        build = names.index("Build Loom libraries")
        self.assertEqual(names[build + 1:build + 3],
                         ["Check for room to save the Loom libraries", "Save Loom libraries"])
        self.assertLess(build, names.index("Build application and test binaries"))
        self.assertIn("env.SAVE_SHARED == 'true'", steps[build + 2])
        # A library that the shim cannot link or load must not be saved.
        self.assertLess(steps[build].index("--target gufo_loom_runtime"), steps[build].index("Copy-Item"))
        self.assertLess(steps[build].index("ctypes.CDLL"), steps[build].index("Copy-Item"))
        key = re.search(r"key: gufo-loom-upstream-windows-v1-(.*)", text)[1]
        for part in ("SDK_SHA256", "VCToolsVersion", "'src/models/loom/runtime.cmake'", "'src/models/loom/upstream/**'",
                     "'src/models/loom/embed/loom_msvc_stl.cmake'"):
            self.assertIn(part, key)
        self.assertNotIn("embed/**", key)

    def test_caps_agree(self):
        self.assertIn(f"OTHERS_BYTES: '{main_caches.OTHERS_CAP}'", self.text["caches.yml"])


class SanitizerReportTest(unittest.TestCase):
    """A failed night opens one issue; only that job may write, and only issues."""

    def setUp(self):
        text = (ROOT / ".github/workflows/sanitizer.yml").read_text(encoding="utf-8")
        self.head, jobs = text.split("\njobs:\n")
        self.suite, self.report = jobs.split("\n  report:\n")

    def test_only_the_report_may_write_and_only_issues(self):
        self.assertIn("\npermissions: {}\n", self.head)
        for job, allowed in ((self.suite, "contents: read"), (self.report, "issues: write")):
            self.assertEqual(re.findall(r"(?m)^    permissions:\n((?:      .*\n)+)", job), [f"      {allowed}\n"])
        self.assertNotIn("uses:", self.report)

    def test_it_reports_failed_scheduled_runs_only(self):
        self.assertIn("\n    if: failure() && needs.cpu-suite.result == 'failure' && github.event_name == 'schedule'\n",
                      self.report)
        # A step's time limit fails the job; the job's own would cancel it.
        job, step = (int(re.search(rf"(?m)^{indent}timeout-minutes: (\d+)", self.suite)[1]) for indent in ("    ", "        "))
        self.assertLess(step, job)

    def test_the_script_uses_no_expressions_and_one_issue(self):
        script = self.report.split("        run: |\n")[1]
        self.assertNotIn("${{", script)
        for open_issue, expected in (("", "repos/o/r/issues -f title="), ("7", "repos/o/r/issues/7/comments -f body=")):
            with tempfile.TemporaryDirectory() as tmp:
                gh = Path(tmp) / "gh"
                gh.write_text(f'#!/bin/sh\ncase "$*" in *"--method GET"*) echo "{open_issue}";; *) echo "$*" >> "{tmp}/calls";; esac\n')
                gh.chmod(0o755)
                subprocess.run(["bash", "-e", "-c", textwrap.dedent(script)], check=True, env={
                    **os.environ, "PATH": f"{tmp}:{os.environ['PATH']}", "REPOSITORY": "o/r", "RUN_URL": "https://run"})
                calls = (Path(tmp) / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn(expected, calls[0])
            self.assertIn("https://run", calls[0])


class FunctionalReportingTest(unittest.TestCase):
    """The publishing step of devlab-comment.yml, run as written against a stand-in for gh."""

    FAKE_GH = """\
        import json, os, subprocess, sys
        from pathlib import Path
        file = Path(os.environ["STATE"])
        state = json.loads(file.read_text())
        args = sys.argv[2:]
        path = next(a for a in args if a.startswith(("repos/", "rate_limit")))
        fields = dict(a.split("=", 1) for a in args if "=" in a and a != path)
        if path == "rate_limit":
            sys.exit()
        state["calls"].append(path)
        file.write_text(json.dumps(state))
        if state["fail"] and state["fail"] in path:
            sys.exit("gh: API rate limit exceeded (HTTP 403)")
        runs = state["runs"]
        if path.endswith("/pulls"):
            answer = state["pulls"]
        elif "/jobs" in path:
            answer = {"jobs": [{"status": s} for s in runs[path.split("/")[-2]]["jobs"]]}
        elif "/actions/runs/" in path:
            answer = {"status": runs[path.split("/")[-1]]["status"]}
        elif "/statuses/" in path:
            state["status"] = [fields["state"], fields["target_url"].split("/")[-1]]
            answer = None
        elif "body" in fields:
            state["comment"] = Path(fields["body"][1:]).read_text()
            answer = None
        else:
            answer = [{"id": 5, "user": {"login": "github-actions[bot]"}, "body": state["comment"]}] if state["comment"] else []
        file.write_text(json.dumps(state))
        if answer is not None:
            query = args[args.index("--jq") + 1] if "--jq" in args else "."
            subprocess.run(["jq", "-r", query], input=json.dumps(answer), text=True, check=True)
        """

    # The run of `devlab` and that of another label added with it, as on a pull request with both.
    REAL, SKIPPED = 100, 101

    def setUp(self):
        text = (ROOT / ".github/workflows/devlab-comment.yml").read_text(encoding="utf-8")
        self.script = textwrap.dedent(text.split("      - name: Publish PR comment and status\n")[1].split("        run: |\n")[1])
        self.assertNotIn("${{", self.script)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "gh").write_text(f"#!{sys.executable}\n" + textwrap.dedent(self.FAKE_GH))
        (self.tmp / "gh").chmod(0o755)
        self.state = {
            "pulls": [{"number": 7, "draft": False, "state": "open", "head": {"sha": "a" * 40}}],
            "runs": {}, "comment": "", "status": None, "calls": [], "fail": ""}
        self.run_is(self.REAL, "in_progress", "completed", "in_progress")
        self.run_is(self.SKIPPED, "in_progress", "completed", "completed")

    def run_is(self, run, status, *jobs):
        self.state["runs"][str(run)] = {"status": status, "jobs": jobs}

    def event(self, action, run, report=None, fork=True, ok=True):
        """Runs the step for one event; returns the paths it asked for."""
        work = Path(tempfile.mkdtemp(dir=self.tmp))
        if report:
            (work / "report").mkdir()
            (work / "report/comment.md").write_text(f"<!-- devlab-functional -->\nreport ([run](https://x/actions/runs/{run}))\n")
            (work / "report/status.env").write_text(f"state={report}\ndescription=done\n")
        self.state["calls"] = []
        (self.tmp / "state").write_text(json.dumps(self.state))
        done = subprocess.run(["bash", "-e", "-c", self.script], cwd=work, capture_output=True, text=True, env={
            **os.environ, "PATH": f"{self.tmp}:{os.environ['PATH']}", "STATE": str(self.tmp / "state"),
            "GITHUB_REPOSITORY": "o/r", "ACTION": action, "RUN_ID": str(run), "RUN_URL": f"https://x/actions/runs/{run}",
            "HEAD_SHA": "a" * 40, "HEAD_REPO": "f/r" if fork else "o/r", "HEAD_OWNER": "f", "HEAD_BRANCH": "b"})
        self.assertEqual(done.returncode == 0, ok, done.stdout + done.stderr)
        self.state = json.loads((self.tmp / "state").read_text())
        return self.state["calls"]

    def assert_comment(self, kind, run):
        text = {"running": "checks running", "report": "\nreport", "ended": "ended without a report"}[kind]
        self.assertIn(text, self.state["comment"])
        self.assertIn(f"/actions/runs/{run})", self.state["comment"])

    def test_a_skipped_run_never_replaces_anything(self):
        for before, after in ((), (self.SKIPPED,)), ((self.SKIPPED,), ()):
            with self.subTest(before=before, after=after):
                self.state.update(comment="", status=None)
                for run in (*before, self.REAL, *after):
                    self.event("in_progress", run)
                self.assert_comment("running", self.REAL)
                self.assertEqual(self.state["status"], ["pending", str(self.REAL)])
                self.event("completed", self.REAL, report="success")
                self.assert_comment("report", self.REAL)
                # Another label after the result: a pending status would never end.
                self.event("in_progress", self.SKIPPED)
                self.assert_comment("report", self.REAL)
                self.assertEqual(self.state["status"], ["success", str(self.REAL)])

    def left_behind(self, run):
        self.state["comment"] = ("<!-- devlab-functional -->\n<!-- devlab-functional:running -->\n"
                                 f"checks running [run](https://x/actions/runs/{run})\n")
        self.state["status"] = ["pending", str(run)]

    def test_a_placeholder_left_behind_does_not_hold_back_a_result(self):
        self.left_behind(self.SKIPPED)
        self.run_is(self.SKIPPED, "completed", "completed")
        self.event("completed", self.REAL, report="success")
        self.assert_comment("report", self.REAL)
        self.assertEqual(self.state["status"], ["success", str(self.REAL)])
        for fork in (True, False):  # cancelled before its report
            self.left_behind(self.SKIPPED)
            self.event("completed", self.REAL, fork=fork)
            self.assert_comment("ended", self.REAL)

    def test_a_newer_run_under_way_reports_instead(self):
        newer = 102
        self.run_is(newer, "in_progress", "in_progress")
        self.event("in_progress", newer)
        # GitHub can call a run queued while some of its jobs are under way.
        self.run_is(newer, "queued", "in_progress", "queued")
        for action, report in (("completed", "failure"), ("completed", None), ("in_progress", None)):
            self.event(action, self.REAL, report=report)
            self.assert_comment("running", newer)
            self.assertEqual(self.state["status"], ["pending", str(newer)])
        # Unknown: the job fails and can be run again, rather than drop the result silently.
        self.state["fail"] = f"/actions/runs/{newer}"
        self.event("completed", self.REAL, report="success", ok=False)
        self.assert_comment("running", newer)
        self.state["fail"] = ""
        self.event("completed", newer, report="success")
        self.assert_comment("report", newer)

    def test_a_placeholder_comes_from_the_first_event_with_a_job_under_way(self):
        self.run_is(self.REAL, "in_progress", "completed", "queued")
        self.event("in_progress", self.REAL)
        self.assertEqual((self.state["comment"], self.state["status"]), ("", None))
        self.run_is(self.REAL, "in_progress", "completed", "in_progress")
        self.assertEqual(len(self.event("in_progress", self.REAL)), 5)
        self.assert_comment("running", self.REAL)
        self.assertEqual(len(self.event("in_progress", self.REAL)), 2)
        self.event("completed", self.REAL, report="failure")
        self.event("in_progress", self.REAL)  # late event of the report job
        self.assert_comment("report", self.REAL)
        self.assertEqual(self.state["status"], ["failure", str(self.REAL)])

    def test_an_unknown_state_of_the_jobs_writes_nothing(self):
        self.state["fail"] = "/jobs"
        self.event("in_progress", self.REAL, ok=False)
        self.assertEqual((self.state["comment"], self.state["status"]), ("", None))

    def test_a_superseded_or_closed_run_only_clears_its_own_placeholder(self):
        for change in ({"state": "closed"}, {"head": {"sha": "b" * 40}}):
            with self.subTest(change=change):
                self.left_behind(self.REAL)
                current = self.state["pulls"]
                self.state["pulls"] = [{**current[0], **change}]
                self.event("in_progress", self.REAL)
                self.assert_comment("running", self.REAL)
                self.event("completed", self.REAL, report="success")
                self.assert_comment("ended", self.REAL)
                self.assertEqual(self.state["status"][0], "pending")
                self.left_behind(self.SKIPPED)
                self.run_is(self.SKIPPED, "completed", "completed")
                self.event("completed", self.REAL, report="success")
                self.assert_comment("running", self.SKIPPED)
                self.state["pulls"] = current

    def test_own_branches_get_no_status_from_here(self):
        self.event("in_progress", self.SKIPPED, fork=False)
        self.assertEqual(self.state["comment"], "")
        self.event("in_progress", self.REAL, fork=False)
        self.assert_comment("running", self.REAL)
        self.assertIsNone(self.state["status"])


class ReleasePackagingTest(unittest.TestCase):
    """A Windows release runs its packaging tools from a partial checkout, which no pull request run uses."""

    def test_the_partial_checkout_holds_what_the_packaging_tools_need(self):
        text = (ROOT / ".github/workflows/windows-build.yml").read_text(encoding="utf-8")
        listed = re.search(r"(?m)^          path: build/gufo-packaging\n(?:          #.*\n)*"
                           r"          sparse-checkout: \|\n((?:            \S+\n)+)", text)
        self.assertIsNotNone(listed)
        paths = listed.group(1).split()
        tools = set(re.findall(r"\$env:GUFO_PACKAGING_ROOT/([\w./-]+)", text))
        tests = re.findall(r'\$env:GUFO_PACKAGING_ROOT/tests/tools" -p (\w+\.py)', text)
        self.assertIn("tools/windows/stage_bundle.py", tools)
        self.assertIn("windows_bundle_test.py", tests)
        for used in tools:
            self.assertTrue(any(f"{used}/".startswith(f"{path}/") for path in paths), used)
        with tempfile.TemporaryDirectory() as tmp:
            for path in paths:
                shutil.copytree(ROOT / path, Path(tmp) / path)
            for test in tests:
                run = subprocess.run([sys.executable, Path(tmp) / "tests/tools" / test],
                                     cwd=tmp, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    sys.exit(unittest.main())

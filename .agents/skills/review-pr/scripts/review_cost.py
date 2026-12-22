#!/usr/bin/env python3
"""Phase log and cost report for the review-pr skill.

The reviewer appends events while it works; `report` renders the
machine-readable block that goes into the review; `collect` gathers the
blocks from GitHub so the skill can be tuned across PRs.

    review_cost.py start --pr 123 --head <sha>      # phase clock starts at reading
    review_cost.py triage --pr 123 --categories cache,serving --depth standard
    review_cost.py phase --pr 123 setup
    review_cost.py wait --pr 123 lock    # time until the next phase is waiting
    review_cost.py check --pr 123 cpu-ci --delegated CI --why "hosted flake check"
    review_cost.py finding --pr 123 P1 --severity blocking --found-by mutant --fixed
    review_cost.py count --pr 123 --subagents 3 --tool-calls 140
    review_cost.py report --pr 123 --outcome approve > cost.md
    review_cost.py collect --repo gufo-org/gufo --since 2026-12-22

Every command takes --pr (agent shells do not keep environment variables).
The log lives outside the repository: $REVIEW_COST_LOG, or
${XDG_CACHE_HOME:-~/.cache}/gufo-review-cost/<pr>.jsonl. Only the standard
library is used.
"""

import argparse
import datetime
import getpass
import json
import os
import re
import socket
import subprocess
import sys
import time

SCHEMA = "gufo-review-cost/1"
MARKER = "<!-- gufo-review-cost -->"
PHASES = ("setup", "reading", "build", "test", "gpu", "mutant", "subagent", "writing", "other")
WAITS = ("lock", "host-busy", "ci", "user", "other")
FOUND_BY = ("code-reading", "test", "new-test", "gpu", "mutant", "subagent", "ci", "rebase", "gate", "other")
SEVERITIES = ("blocking", "should-fix", "nit", "decision")
OUTCOMES = ("approve", "comment", "request-changes", "stopped")
DEPTHS = ("light", "standard", "deep")
BUDGET_MIN = {"light": 20, "standard": 60, "deep": 180}


def log_path(pr):
    path = os.environ.get("REVIEW_COST_LOG")
    if path:
        return path
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    directory = os.path.join(cache, "gufo-review-cost")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{pr}.jsonl")


def append(path, event):
    event["t"] = time.time()
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def read(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(events, end=None):
    start = events[0]
    end = end if end is not None else time.time()
    phases = {name: 0.0 for name in PHASES}
    waits = {name: 0.0 for name in WAITS}
    entries = {name: 0 for name in PHASES}
    current, since = ("phase", "reading"), start["t"]
    checks, findings, counts = {}, {}, {}
    triage = {"categories": start.get("categories", []), "depth": start.get("depth"),
              "budget_min": start.get("budget_min")}
    for event in events[1:] + [{"ev": "end", "t": end}]:
        kind = event["ev"]
        if kind in ("phase", "wait", "end"):
            bucket = phases if current[0] == "phase" else waits
            bucket[current[1]] += event["t"] - since
            if kind == "phase":
                entries[event["name"]] += 1
            if kind != "end":
                current, since = (kind, event["name"]), event["t"]
        elif kind == "check":
            checks[event["name"]] = {k: event[k] for k in ("name", "status", "by", "why")}
        elif kind == "finding":
            findings[event["id"]] = {k: event[k] for k in ("id", "severity", "found_by", "fixed")}
        elif kind == "triage":
            triage = {k: event[k] for k in ("categories", "depth", "budget_min")}
        elif kind == "count":
            counts.update({k: v for k, v in event.items() if k not in ("ev", "t")})
    minutes = lambda seconds: round(seconds / 60, 1)
    wall = end - start["t"]
    wait_total = sum(waits.values())
    return {
        "schema": SCHEMA,
        "pr": start["pr"],
        "head": start.get("head"),
        "skill": start.get("skill"),
        "categories": triage["categories"],
        "depth": triage["depth"],
        "hardware": start.get("hardware"),
        "budget_min": triage["budget_min"],
        "wall_min": minutes(wall),
        "active_min": minutes(wall - wait_total),
        "phases_min": {k: minutes(v) for k, v in phases.items()},
        "waits_min": {k: minutes(v) for k, v in waits.items() if v},
        "entries": {k: v for k, v in entries.items() if v},
        "counts": {
            "tool_calls": counts.get("tool_calls"),
            "subagents": counts.get("subagents", 0),
            "input_tokens": counts.get("input_tokens"),
            "output_tokens": counts.get("output_tokens"),
        },
        "checks": list(checks.values()),
        "findings": list(findings.values()),
    }


# Redaction: the block is public. Refuse anything that looks local or personal.
LOCAL_PATTERNS = [
    (r"(^|[\s\"'=(])(/home/|/Users/|/tmp/|/var/|/nix/store/|/root/|~/|[A-Za-z]:\\)", "absolute or home path"),
    (r"\b\d{1,3}(\.\d{1,3}){3}\b", "IP address"),
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "e-mail address"),
    (r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "session or UUID"),
    (r"\.(gguf|safetensors|npz|log|jsonl)\b", "local file name"),
    (r"\bts\.net\b|\btailscale\b|\bheadscale\b", "private network name"),
]


def redaction_problems(value, path="$"):
    problems = []
    if isinstance(value, dict):
        for key, item in value.items():
            problems += redaction_problems(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            problems += redaction_problems(item, f"{path}[{index}]")
    elif isinstance(value, str):
        local = {getpass.getuser(), socket.gethostname().split(".")[0]}
        for name in sorted(n for n in local if len(n) >= 3):
            if re.search(rf"\b{re.escape(name)}\b", value, re.I):
                problems.append(f"{path}: contains a local user or host name")
        for pattern, label in LOCAL_PATTERNS:
            if re.search(pattern, value):
                problems.append(f"{path}: looks like this: {label}")
    return problems


def render(summary):
    # One key per line keeps the block short and still valid JSON.
    body = "{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in summary.items()) + "\n}"
    return (f"{MARKER}\n<details>\n<summary>Review cost (schema {SCHEMA})</summary>\n\n"
            f"```json\n{body}\n```\n\n</details>\n")


def parse_blocks(text):
    if MARKER not in text:
        return []
    found = []
    for match in re.finditer(r"```json\n(.*?)\n```", text.split(MARKER, 1)[1], re.S):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and str(data.get("schema", "")).startswith("gufo-review-cost/"):
            found.append(data)
    return found


def gh_json(args):
    out = subprocess.run(["gh", "api", "--paginate", "--slurp", *args], check=True,
                         capture_output=True, text=True).stdout
    pages = json.loads(out)
    return [item for page in pages for item in (page if isinstance(page, list) else [page])]


def collect(repo, since, prs):
    bodies = [c.get("body") or "" for c in gh_json([f"repos/{repo}/issues/comments?since={since}T00:00:00Z&per_page=100"])]
    if not prs:
        query = f"repo:{repo} is:pr updated:>={since}"
        items = gh_json(["-X", "GET", "search/issues", "-f", f"q={query}", "-f", "per_page=100"])
        prs = sorted({i["number"] for page in items for i in page.get("items", [])})
    for number in prs:
        bodies += [r.get("body") or "" for r in gh_json([f"repos/{repo}/pulls/{number}/reviews?per_page=100"])]
    return [block for body in bodies for block in parse_blocks(body)]


def aggregate(blocks):
    if not blocks:
        return {"reviews": 0}
    median = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    phases = {p: round(sum(b["phases_min"].get(p, 0) for b in blocks), 1) for p in PHASES}
    waits = {}
    found = {}
    delegated = {}
    over = 0
    for block in blocks:
        for key, value in block.get("waits_min", {}).items():
            waits[key] = round(waits.get(key, 0) + value, 1)
        for finding in block.get("findings", []):
            if finding["severity"] in ("blocking", "should-fix"):
                found[finding["found_by"]] = found.get(finding["found_by"], 0) + 1
        for check in block.get("checks", []):
            if check["status"] == "delegated":
                delegated[check["name"]] = delegated.get(check["name"], 0) + 1
        over += bool(block.get("budget_min")) and block["active_min"] > block["budget_min"]
    return {
        "reviews": len(blocks),
        "active_min_total": round(sum(b["active_min"] for b in blocks), 1),
        "active_min_median": median([b["active_min"] for b in blocks]),
        "over_budget": over,
        "phases_min": phases,
        "waits_min": waits,
        "blocking_or_should_fix_by_method": dict(sorted(found.items(), key=lambda kv: -kv[1])),
        "delegated_checks": dict(sorted(delegated.items(), key=lambda kv: -kv[1])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    with_pr = argparse.ArgumentParser(add_help=False)
    with_pr.add_argument("--pr", type=int, required=True)
    p = sub.add_parser("start", parents=[with_pr])
    p.add_argument("--head", help="reviewed head SHA")
    p.add_argument("--hardware", default="gfx1151", help="generic label, never a host name")
    p = sub.add_parser("triage", parents=[with_pr])
    p.add_argument("--categories", required=True, help="comma-separated triage categories")
    p.add_argument("--depth", choices=DEPTHS, required=True)
    p.add_argument("--budget-min", type=int, help="defaults to the depth's budget")
    p = sub.add_parser("phase", parents=[with_pr])
    p.add_argument("name", choices=PHASES)
    p = sub.add_parser("wait", parents=[with_pr])
    p.add_argument("name", choices=WAITS)
    p = sub.add_parser("check", parents=[with_pr])
    p.add_argument("name")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ran", action="store_true")
    group.add_argument("--delegated", choices=("CI", "Devlab"))
    group.add_argument("--skipped", action="store_true")
    p.add_argument("--why", default="")
    p = sub.add_parser("finding", parents=[with_pr])
    p.add_argument("id")
    p.add_argument("--severity", choices=SEVERITIES, required=True)
    p.add_argument("--found-by", choices=FOUND_BY, required=True)
    p.add_argument("--fixed", action="store_true", help="fixed on the branch by the reviewer")
    p = sub.add_parser("count", parents=[with_pr])
    for name in ("tool-calls", "subagents", "input-tokens", "output-tokens"):
        p.add_argument(f"--{name}", type=int)
    p = sub.add_parser("report", parents=[with_pr])
    p.add_argument("--outcome", choices=OUTCOMES, required=True)
    p.add_argument("--json", action="store_true", help="print the summary only")
    p = sub.add_parser("collect")
    p.add_argument("--repo", default="gufo-org/gufo")
    p.add_argument("--since", required=True, help="YYYY-MM-DD")
    p.add_argument("--pr", type=int, action="append", default=[], help="limit to these PRs")
    p.add_argument("--raw", action="store_true", help="print every block as JSON lines")
    p = sub.add_parser("parse", help="aggregate blocks from local files (tests, offline)")
    p.add_argument("files", nargs="+")
    args = parser.parse_args()

    if args.cmd == "start":
        path = log_path(args.pr)
        if os.path.exists(path):  # an earlier review round of the same PR
            os.replace(path, f"{path[:-len('.jsonl')]}.{int(time.time())}.jsonl")
        skill = None
        try:
            skill = subprocess.run(["git", "log", "-1", "--format=%h", "--", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))],
                                   capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
        except OSError:
            pass
        append(path, {"ev": "start", "pr": args.pr,
                      "head": args.head, "hardware": args.hardware, "skill": skill,
                      "date": datetime.date.today().isoformat()})
        print(f"logging to {path}")
        return
    if args.cmd in ("collect", "parse"):
        if args.cmd == "collect":
            blocks = collect(args.repo, args.since, args.pr)
        else:
            blocks = [b for f in args.files for b in parse_blocks(open(f, encoding="utf-8").read())]
        if getattr(args, "raw", False):
            for block in blocks:
                print(json.dumps(block))
        else:
            print(json.dumps(aggregate(blocks), indent=1))
        return

    path = log_path(args.pr)
    if not os.path.exists(path):
        sys.exit(f"no log for PR {args.pr}; run `start` first")
    if args.cmd == "triage":
        append(path, {"ev": "triage", "categories": [c for c in args.categories.split(",") if c],
                      "depth": args.depth, "budget_min": args.budget_min or BUDGET_MIN[args.depth]})
    elif args.cmd == "phase":
        append(path, {"ev": "phase", "name": args.name})
    elif args.cmd == "wait":
        append(path, {"ev": "wait", "name": args.name})
    elif args.cmd == "check":
        status = "ran" if args.ran else "delegated" if args.delegated else "skipped"
        append(path, {"ev": "check", "name": args.name, "status": status, "by": args.delegated, "why": args.why})
    elif args.cmd == "finding":
        append(path, {"ev": "finding", "id": args.id, "severity": args.severity,
                      "found_by": args.found_by, "fixed": args.fixed})
    elif args.cmd == "count":
        values = {k: v for k, v in vars(args).items() if k != "cmd" and v is not None}
        append(path, {"ev": "count", **values})
    elif args.cmd == "report":
        summary = summarize(read(path))
        summary["outcome"] = args.outcome
        problems = redaction_problems(summary)
        if problems:
            sys.exit("refusing to render a public block:\n  " + "\n  ".join(problems))
        print(json.dumps(summary, indent=1) if args.json else render(summary), end="" if not args.json else "\n")


if __name__ == "__main__":
    main()

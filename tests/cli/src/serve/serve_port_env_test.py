"""Environment PORT contract: every whole decimal integer PORT applies.

`src/serving/program/model/cpp/serve_request.hpp` documents that without `--host` and
`--port`, a nonempty `HOST` and a whole-integer `PORT` apply, and the
launch layer (`src/serving/launch/serve_launch.cpp`) turns any configured
port outside [0, 65535] into the visible
`Error: --port must be between 0 and 65535` before the first model load.
A whole-integer PORT outside the port domain must therefore be applied and
rejected exactly like `PORT=70000` already is; only values that are not a
whole decimal integer (`8080abc`, empty) or are absent keep the default.

The oracle is independent of the implementation: it classifies each `PORT`
with a lexical rule (`^-?[0-9]+$`) and arbitrary-precision integer
arithmetic, never with a machine-int parse. No model is ever loaded: the
missing `--model` path fails only after the port decision, so the exit
code, the stderr classification and the DEBUG `event=options` line (which
prints the port the server will actually bind) show what the environment
requested versus what the server applied.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "functional"))
import own_runtime  # noqa: E402,F401

MODEL = "/nonexistent/gufo-serve-port-env-model.gguf"
PORT_ERROR = "Error: --port must be between 0 and 65535"
DEFAULT_PORT = 8080
WHOLE_INTEGER = re.compile(r"-?[0-9]+\Z")

# (case id, PORT value or None for unset). `--control-only` runs only the
# cases whose documented expectation already holds at the baseline; the
# default mode asserts the full contract.
CASES = [
    ("no-port", None),
    ("port-8080-in-domain", "8080"),
    ("port-40000-in-domain", "40000"),
    ("port-65535-domain-max", "65535"),
    ("port-65536-out-of-domain", "65536"),
    ("port-70000-out-of-domain", "70000"),
    ("port-neg-5-in-int", "-5"),
    ("port-int-max-2147483647", "2147483647"),
    ("port-int-max-plus-one-2147483648", "2147483648"),
    ("port-3000000000", "3000000000"),
    ("port-99999999999", "99999999999"),
    ("port-neg-3000000000", "-3000000000"),
    ("port-noninteger-8080abc", "8080abc"),
    ("port-empty", ""),
]
BASELINE_CONFORMING = {
    "no-port", "port-8080-in-domain", "port-40000-in-domain",
    "port-65535-domain-max", "port-65536-out-of-domain",
    "port-70000-out-of-domain", "port-neg-5-in-int",
    "port-int-max-2147483647", "port-noninteger-8080abc", "port-empty",
}


def parsed_value(port):
    """The documented whole-integer value, or None when not a whole one."""
    if port is not None and WHOLE_INTEGER.match(port):
        return int(port)  # arbitrary precision: the domain is not machine-int
    return None


def expected_class(port):
    """Independent oracle for the documented behavior of PORT."""
    value = parsed_value(port)
    if value is None:
        return "ignored"  # absent or not a whole decimal integer: default
    if 0 <= value <= 65535:
        return "applied"  # applied and inside the domain: proceeds to bind
    return "rejected"  # applied and out of domain: visible port error first


def run(binary, port):
    env = {key: value for key, value in os.environ.items()
           if key not in {"HOST", "PORT"}}
    if port is not None:
        env["PORT"] = port
    result = subprocess.run(
        [binary, "serve", "llm", "--model", MODEL, "--log-level=debug"],
        env=env, text=True, capture_output=True, timeout=10)
    applied = None
    for line in result.stderr.splitlines():
        if "event=options" in line:
            match = re.search(r"\bport=(\d+)", line)
            if match:
                applied = int(match.group(1))
    return result, applied


def observe(result, applied, port):
    value = parsed_value(port)
    if result.returncode == 2 and PORT_ERROR in result.stderr:
        return "rejected"
    if result.returncode == 1 and "Error loading model" in result.stderr:
        if applied is None:
            return "unknown"
        if value is not None and applied == value:
            return "applied"
        if applied == DEFAULT_PORT:
            return "ignored"
        return "bound-other-port-%d" % applied
    return "unknown"


def main():
    if len(sys.argv) < 2:
        print("usage: serve_port_env_test.py <gufo-binary> [--control-only]")
        return 2
    binary = sys.argv[1]
    control_only = "--control-only" in sys.argv[2:]
    failures = []
    checked = 0
    for case_id, port in CASES:
        if control_only and case_id not in BASELINE_CONFORMING:
            continue
        result, applied = run(binary, port)
        observed = observe(result, applied, port)
        want = expected_class(port)
        checked += 1
        if observed == want:
            print("case=%s PORT=%r expected=%s observed=%s exit=%d OK"
                  % (case_id, port, want, observed, result.returncode))
        else:
            failures.append(case_id)
            print("FAIL case=%s PORT=%r expected=%s observed=%s exit=%d "
                  "applied_port=%s"
                  % (case_id, port, want, observed, result.returncode,
                     applied))

    # CLI parity control: an explicit out-of-int --port is a visible usage
    # error before any model load; the env path carries the same documented
    # apply-then-validate chain. This check passes on the baseline.
    env = {key: value for key, value in os.environ.items()
           if key not in {"HOST", "PORT"}}
    result = subprocess.run(
        [binary, "serve", "llm", "--port", "3000000000", "--model", MODEL],
        env=env, text=True, capture_output=True, timeout=10)
    checked += 1
    if (result.returncode == 2
            and "Error loading model" not in result.stderr):
        print("case=cli-port-3000000000 expected=rejected-before-load "
              "observed=rejected-before-load exit=2 OK")
    else:
        failures.append("cli-port-3000000000")
        print("FAIL case=cli-port-3000000000 expected=rejected-before-load "
              "observed=exit=%d stderr=%r"
              % (result.returncode, result.stderr[:200]))

    # Diagnostic only (never asserted): which port a rejected whole-integer
    # env PORT silently left applied, when it was silently ignored at all.
    result, applied = run(binary, "3000000000")
    if observe(result, applied, "3000000000") != "rejected":
        print("diagnostic: PORT=3000000000 silently kept applied port=%s"
              % applied)

    contract = {
        "api": "gufo serve: without --host/--port, nonempty HOST and a "
               "whole-integer PORT apply (src/serving/program/model/cpp/serve_request.hpp); "
               "any applied port outside [0,65535] yields the visible "
               "'Error: --port must be between 0 and 65535' before model "
               "loading (src/serving/launch/serve_launch.cpp)",
        "whole_integer_rule": "^-?[0-9]+$",
        "port_domain": [0, 65535],
        "expected": {case_id: expected_class(port)
                     for case_id, port in CASES},
        "cli_parity_control": "explicit --port 3000000000 must exit 2 "
                              "before model load",
    }
    contract_sha = hashlib.sha256(json.dumps(
        contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    status = "pass" if not failures else "fail"
    print("GUFO_CHECK " + json.dumps(
        {"case_id": "GF0001", "status": status,
         "contract_sha256": contract_sha, "executed": True}))
    sys.stdout.flush()
    if failures:
        print("port-domain contract failures: %d of %d checks"
              % (len(failures), checked))
        return 1
    print("PORT environment contract checks passed (%d checks)." % checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Startup-banner Unicode gating across glibc-accepted UTF-8 locale spellings.

Contract under test (src/cli/banner.cpp, documented at banner.cpp:15-16 and
banner.hpp:9-12): SupportsUnicode is "True when the environment advertises a
UTF-8 locale", and PrintStartupBanner writes a two-line banner to a terminal
stderr once per interactive invocation, using the rounded eyes "(◉,◉)" and the
middle dot " · " exactly when that predicate holds, and the ASCII fallback
"(o,o)" / " - " otherwise.

The oracle for "the environment advertises a UTF-8 locale" is glibc's own
locale machinery, independent of the implementation's substring matcher: a
codeset spelling advertises UTF-8 iff a fresh process with exactly the row's
locale environment can adopt it through setlocale(LC_ALL, "") and libc's
nl_langinfo(CODESET) then reads "UTF-8". The `locale charmap` CLI (also glibc)
is cross-checked for agreement.

For every row of a fixed environment matrix the test derives the expected
glyph pair from the oracle, then runs `gufo diagnose` hermetically with stdout
and stderr on a pty (so StderrIsTerminal passes) and compares the banner's
glyph line byte for byte. The exact expected line is

    "  (◉,◉)   Fast LLM & DiT inference · <device>"   (oracle: advertises UTF-8)
    "  (o,o)   Fast LLM & DiT inference - <device>"   (oracle: does not)

<device> is whatever the banner reports for the host GPU; the test compares the
glyph prefix only, so the line stays machine-independent.

with NO_COLOR=1 set so no escape sequences interleave.

Usage: banner_locale_test.py [--control] <path-to-gufo>

`--control` runs only the two rows that must pass even on an unfixed binary
(C.UTF-8 expects Unicode, C expects ASCII) and is used to demonstrate the
reporting path of a passing run.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASE_ID = "GF0020"
ROW_TIMEOUT_SECONDS = 60

UNICODE_EYES = "(◉,◉)"
ASCII_EYES = "(o,o)"
UNICODE_SEPARATOR = " · "
ASCII_SEPARATOR = " - "
BANNER_MARK = "Fast LLM & DiT inference"

# The environment matrix: one variable per row, exactly as the SupportsUnicode
# loop reads it (first non-empty of LC_ALL, LC_CTYPE, LANG). The expected
# banner is NOT hardcoded here; it is derived per row from the glibc oracle.
MATRIX = [
    {"row": "canonical-hyphen", "var": "LC_ALL", "value": "C.UTF-8"},
    {"row": "lower-nodash", "var": "LC_ALL", "value": "C.utf8"},
    {"row": "upper-nodash", "var": "LC_ALL", "value": "C.UTF8"},
    {"row": "lower-hyphen", "var": "LC_ALL", "value": "C.utf-8"},
    {"row": "plain-C", "var": "LC_ALL", "value": "C"},
    {"row": "bogus-control", "var": "LC_ALL", "value": "C.UTF8-QQ"},
]
CONTROL_ROWS = {"canonical-hyphen", "plain-C"}

# The oracle child: adopt the environment through libc and report the codeset.
# Exit 0 => advertises UTF-8, exit 3 => advertises something else (including
# glibc rejecting the spelling: setlocale from the environment fails, per the
# C.UTF8-QQ control), any other exit => the oracle itself failed.
ORACLE_CHILD = """\
import sys
try:
    import locale
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error as exc:
        print("SETLOCALE_REJECT %r" % (exc,))
        sys.exit(3)
    codeset = locale.nl_langinfo(locale.CODESET)
except Exception as exc:
    print("ORACLE_ERROR %r" % (exc,))
    sys.exit(4)
print("CODESET=%r" % (codeset,))
sys.exit(0 if codeset == "UTF-8" else 3)
"""


# Fixed contract identity: hash of the matrix, the oracle definition (including
# the oracle child source), and the expected byte pairs. Unchanged across runs
# and independent of the machine.
CONTRACT_SPEC = {
    "case_id": CASE_ID,
    "subject": "src/cli/banner.cpp SupportsUnicode + PrintStartupBanner "
               "documented glyph gating",
    "oracle": "glibc: a row advertises UTF-8 iff setlocale(LC_ALL, \"\") "
              "succeeds in a fresh process with the row environment and "
              "nl_langinfo(CODESET) == \"UTF-8\" (glibc rejecting the "
              "spelling makes setlocale fail, which is a definite "
              "not-advertising outcome, not an oracle error); cross-checked "
              "against `locale charmap` == \"UTF-8\" (exit 0)",
    "oracle_child_source": ORACLE_CHILD,
    "observation": "banner glyph line captured from a pty stderr of "
                   "`gufo diagnose` (NO_COLOR=1), whole-line byte equality",
    "unicode_pair": [UNICODE_EYES.encode("utf-8").hex(),
                     UNICODE_SEPARATOR.encode("utf-8").hex()],
    "ascii_pair": [ASCII_EYES.encode("utf-8").hex(),
                   ASCII_SEPARATOR.encode("utf-8").hex()],
    "matrix": [{"row": r["row"], "var": r["var"], "value": r["value"]}
               for r in MATRIX],
}
CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(CONTRACT_SPEC, sort_keys=True).encode("utf-8")).hexdigest()

def emit_check(status):
    record = {"case_id": CASE_ID, "status": status,
              "contract_sha256": CONTRACT_SHA256, "executed": True}
    print("GUFO_CHECK " + json.dumps(record, sort_keys=True), flush=True)


def base_env(root):
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH")
           if key in os.environ}
    env.update({
        "NO_COLOR": "1",
        "GUFO_MODELS_DIR": str(root / "models"),
        "GUFO_EXTENSIONS_DIR": str(root / "extensions"),
        "HOME": str(root / "home"),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_STATE_HOME": str(root / "state"),
        "TMPDIR": str(root / "tmp"),
    })
    return env


def query_oracle(env, root):
    """Advertise == glibc accepts the row environment with codeset UTF-8."""
    proc = subprocess.run([sys.executable, "-c", ORACLE_CHILD], env=env,
                          cwd=root, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=ROW_TIMEOUT_SECONDS,
                          check=False)
    if proc.returncode == 0:
        advertised = True
    elif proc.returncode == 3:
        advertised = False
    else:
        raise RuntimeError(
            "oracle failed rc=%d out=%r err=%r"
            % (proc.returncode, proc.stdout, proc.stderr))
    # Secondary glibc cross-check: `locale charmap` must agree.
    cli = subprocess.run(["locale", "charmap"], env=env, cwd=root,
                         stdin=subprocess.DEVNULL, capture_output=True,
                         timeout=ROW_TIMEOUT_SECONDS, check=False)
    charmap_utf8 = cli.returncode == 0 and \
        cli.stdout.decode().strip() == "UTF-8"
    if charmap_utf8 != advertised:
        raise RuntimeError(
            "oracle disagreement: setlocale path says advertised=%s but "
            "`locale charmap` rc=%d out=%r"
            % (advertised, cli.returncode, cli.stdout))
    return advertised


def run_gufo_on_pty(binary, env, root):
    """Run `gufo diagnose` with stdout+stderr on a pty; return all bytes."""
    import select
    master, slave = os.openpty()
    argv = [b"gufo", b"diagnose"]
    try:
        proc = subprocess.Popen(argv, executable=os.fsencode(str(binary)),
                                cwd=root, env=env, stdin=subprocess.DEVNULL,
                                stdout=slave, stderr=slave, close_fds=True)
    finally:
        os.close(slave)
    data = b""
    deadline = time.monotonic() + ROW_TIMEOUT_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            proc.kill()
            raise RuntimeError("gufo diagnose timed out; partial=%r" % data)
        ready, _, _ = select.select([master], [], [], remaining)
        if not ready:
            proc.kill()
            raise RuntimeError("gufo diagnose idle timeout; partial=%r" % data)
        try:
            chunk = os.read(master, 65536)
        except OSError:
            break  # EIO once the last slave reference closes at exit
        if not chunk:
            break
        data += chunk
    proc.wait(timeout=ROW_TIMEOUT_SECONDS)
    os.close(master)
    return data


def check_row(binary, row, root):
    """Run oracle + banner for one row; return (ok, description)."""
    env = base_env(root)
    env[row["var"]] = row["value"]
    advertised = query_oracle(env, root)
    output = run_gufo_on_pty(binary, env, root)
    text = output.replace(b"\r\n", b"\n").replace(b"\r", b"")
    lines = text.decode("utf-8", "replace").split("\n")
    glyph_lines = [line for line in lines if BANNER_MARK in line]
    if len(glyph_lines) != 1:
        return False, ("banner glyph line count is %d (want exactly once) "
                       "for %s=%s (oracle advertises UTF-8: %s)"
                       % (len(glyph_lines), row["var"], row["value"],
                          advertised))
    glyph_line = glyph_lines[0]
    if advertised:
        expected = "  %s   %s%s" % (UNICODE_EYES, BANNER_MARK,
                                    UNICODE_SEPARATOR)
        wrong_pair = ASCII_EYES in glyph_line or ASCII_SEPARATOR in glyph_line
    else:
        expected = "  %s   %s%s" % (ASCII_EYES, BANNER_MARK, ASCII_SEPARATOR)
        wrong_pair = (UNICODE_EYES in glyph_line
                      or UNICODE_SEPARATOR in glyph_line)
    ok = glyph_line.startswith(expected) and not wrong_pair
    return ok, ("row=%s %s=%s oracle_advertises_utf8=%s banner_line=%r "
                "expected=%r" % (row["row"], row["var"], row["value"],
                                 advertised, glyph_line, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--control", action="store_true",
                        help="run only rows expected to pass on the "
                             "unfixed baseline (reporting-path control)")
    parser.add_argument("gufo")
    args = parser.parse_args()

    binary = Path(args.gufo)
    if not binary.is_absolute():
        binary = ROOT / binary
    if not binary.is_file():
        print("gufo binary not found: %s (build it first)" % binary,
              file=sys.stderr)
        return 2

    rows = [r for r in MATRIX
            if not args.control or r["row"] in CONTROL_ROWS]
    failures = []
    with tempfile.TemporaryDirectory(prefix="gufo-banner-locale-") as tmp:
        root = Path(tmp)
        for name in ("models", "extensions", "home", "data", "cache",
                     "config", "state", "tmp"):
            (root / name).mkdir()
        for row in rows:
            try:
                ok, description = check_row(binary, row, root)
            except (RuntimeError, subprocess.SubprocessError) as exc:
                ok, description = False, "row=%s error: %s" % (row["row"], exc)
            print(("PASS " if ok else "FAIL ") + description, flush=True)
            if not ok:
                failures.append(row["row"])

    print("%d/%d banner locale rows match the glibc oracle."
          % (len(rows) - len(failures), len(rows)))
    emit_check("pass" if not failures else "fail")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

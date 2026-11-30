"""Record or check help, parse-error and exit-code parity for the CLI.

Usage: cli_parity.py --record|--check <gufo> <fixture-dir>

Every probe runs the binary hermetically: an empty working directory, empty
model, extension, home and XDG directories, no HOST or PORT, stdin from
/dev/null and a timeout. Every probe other than a bare help request ends with
two unknown options, so parsing fails before any model loads, stdin is read or
a file is written. `--record` derives the probes from each parser's `--help`
and stores them with their replies; `--check` replays the stored probes.
"""

import argparse
import base64
import concurrent.futures
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parents[2]
WORKERS = 4
TIMEOUT_SECONDS = 10
MAX_PROBES = 1000
SENTINELS = ["--zz-parity-a", "--zz-parity-b"]
RERECORD = ("If the change is intended, re-run cli_parity.py --record and "
            "review the fixture diff.")

# Each clap command line of src/cli/dispatch. `serve` is the leading-option
# pre-scan in src/cli/dispatch/src/serve/mod.rs; the others are the parsers
# themselves.
COMMANDS = ["prompt", "chat", "bench", "eval", "video", "transcribe", "speak",
            "decide", "probe", "diagnose"]
MODALITIES = ["llm", "video", "tts", "asr", "image", "embedding", "decision",
              "rerank", "audio-generation", "frame-postprocess",
              "object-generation"]
PARSERS = {name: [name] for name in COMMANDS}
PARSERS["serve"] = ["serve"]
PARSERS.update({f"serve-{m}": ["serve", m] for m in MODALITIES})

# Options a parser registers from the extension selection and the providers
# available at run time; the same goldens must pass on every build.
PROVIDER_BLOCK = re.compile(r"(?m)^Provider options:\n(?:.+\n)*\n")
# clap prints the block last, so it can also end the text.
PROVIDER_TAIL = re.compile(r"\n\nProvider options:\n(?:.+\n)*\Z")
OPTION_ROW = re.compile(
    r"^  (?:(-[A-Za-z0-9])(?:, (--[A-Za-z0-9][\w-]*))?|    (--[A-Za-z0-9][\w-]*))"
    r"(?: <([^>]*)>)?(?:\s+(.*))?$")

INTEGER_CORPUS = ["", "+1", " 1", "0x10", "18446744073709551616"]
FLOAT_CORPUS = ["", " 1", "+1", "0x1p3", "1e-40", "1e309", "1.5x"]
LIST_CORPUS = ["", "1,", ",1", "1,,2"]
WIDTH_PROBES = {"integer": ["-1", "4294967296"], "float": ["1e39"]}
CORPUS = {"integer": INTEGER_CORPUS, "float": FLOAT_CORPUS,
          "integer-list": LIST_CORPUS}


def strip_provider_options(text):
    return PROVIDER_TAIL.sub("\n", PROVIDER_BLOCK.sub("", text))


def option_rows(help_text):
    """Return (spellings, hint, description) for every option row."""
    rows = []
    lines = help_text.splitlines()
    for index, line in enumerate(lines):
        match = OPTION_ROW.match(line)
        if match is None:
            continue
        short, long_after_short, long_only, hint, description = match.groups()
        long_name = long_after_short or long_only
        if not description and index + 1 < len(lines):
            description = lines[index + 1].strip()
        spellings = tuple(name for name in (long_name, short) if name)
        if "--help" in spellings:
            continue
        rows.append((spellings, hint or "", (description or "").strip()))
    return rows


def encode_bytes(data):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(data).decode("ascii")}


def decode_bytes(value):
    if isinstance(value, dict):
        return base64.b64decode(value["base64"])
    return value.encode("utf-8")


class Runner:
    def __init__(self, binary, root):
        self.binary = str(Path(binary).resolve())
        self.root = Path(root)
        self.cwd = self.root / "cwd"
        names = ["cwd", "models", "extensions", "home", "data", "cache",
                 "config", "state", "tmp"]
        for name in names:
            (self.root / name).mkdir()
        self.env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH")
                    if key in os.environ}
        self.env.update({
            "LC_ALL": "C",
            "GUFO_MODELS_DIR": str(self.root / "models"),
            "GUFO_EXTENSIONS_DIR": str(self.root / "extensions"),
            "HOME": str(self.root / "home"),
            "XDG_DATA_HOME": str(self.root / "data"),
            "XDG_CACHE_HOME": str(self.root / "cache"),
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "XDG_STATE_HOME": str(self.root / "state"),
            "TMPDIR": str(self.root / "tmp"),
        })

    def run(self, argv):
        """Run `gufo <argv>`; argv[0] is `gufo` so no path reaches the help."""
        args = [os.fsencode(a) if isinstance(a, str) else a for a in argv]
        try:
            result = subprocess.run(
                [b"gufo", *args], executable=self.binary, cwd=self.cwd,
                env=self.env, stdin=subprocess.DEVNULL, capture_output=True,
                timeout=TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return {"exit": "timeout", "stdout": b"", "stderr": b""}
        return {"exit": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr}

    def run_all(self, probes):
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(self.run, probes))

    def leftovers(self):
        return sorted(str(path.relative_to(self.root))
                      for path in self.root.rglob("*")
                      if path.parent != self.root)


def normalize(result, helps):
    """Reduce a raw reply to its stored form."""
    stored = {"exit": result["exit"]}
    for stream in ("stdout", "stderr"):
        data = result[stream]
        try:
            text = strip_provider_options(data.decode("utf-8"))
        except UnicodeDecodeError:
            stored[stream] = encode_bytes(data)
            continue
        name = next((n for n, h in helps.items() if text == h), None)
        stored[stream] = f"@help:{name}" if stream == "stdout" and name \
            else text
    return stored


def fetch_helps(runner):
    probes = [prefix + ["--help"] for prefix in PARSERS.values()]
    helps = {}
    for name, result in zip(PARSERS, runner.run_all(probes)):
        if result["exit"] != 0 or result["stderr"]:
            raise SystemExit(f"{name} --help failed: {result}")
        helps[name] = strip_provider_options(result["stdout"].decode("utf-8"))
    return helps


INTEGER_REASONS = ("not an unsigned integer", "not an unsigned 32-bit integer",
                   "not a 32-bit integer", "not an integer", "not a non-negative integer")


def classify(stderr):
    if "Invalid integer in list for" in stderr or "Invalid token counts for" in stderr:
        return "integer-list"
    if any(f"': {reason}" in stderr for reason in INTEGER_REASONS):
        return "integer"
    if "': not a number" in stderr:
        return "float"
    return "other"


def general_probes(prefix, rows):
    # Help wins over later arguments but not over an earlier error, and a
    # value option consumes a following `-h` as its value.
    probes = [prefix + ["--help"], prefix + ["-h"] + SENTINELS]
    probes += [prefix + [arg] + SENTINELS for arg in (
        "--help=x", "-h=x", "--", "-", "", "--zz-unknown")]
    probes += [prefix + ["--zz-unknown", "-h"] + SENTINELS,
               prefix + ["zz-stray"] + SENTINELS,
               prefix + [b"--zz-\xff"] + SENTINELS]
    flag = next((r[0][0] for r in rows if not r[1]), None)
    if flag is not None:
        probes.append(prefix + [flag, "-h"] + SENTINELS)
    value = next((r[0][0] for r in rows if r[1]), None)
    if value is not None:
        probes += [prefix + [value],
                   prefix + [value, "-h"] + SENTINELS,
                   prefix + [value + "=x"] + SENTINELS]
    return probes


def help_routing_probes():
    probes = [["help", name] for name in COMMANDS + ["serve"]]
    probes += [["help", "serve", m] for m in MODALITIES]
    probes += [["help", "zz"], ["serve", "help", "zz"]]
    return probes


def build_probes(runner, helps):
    """Derive the probe list; classify options from their spelling probes."""
    probes = help_routing_probes()
    spelling = []
    for name, prefix in PARSERS.items():
        rows = option_rows(helps[name])
        probes += general_probes(prefix, rows)
        for row in rows:
            for name_spelling in row[0]:
                args = [name_spelling + "=1"] if not row[1] \
                    else [name_spelling, "x"]
                spelling.append((name, row, prefix + args + SENTINELS))
    replies = runner.run_all([p for _, _, p in spelling])
    probes += [p for _, _, p in spelling]

    classes = {}
    for (name, row, _), reply in zip(spelling, replies):
        if row[1]:
            kind = classify(reply["stderr"].decode("utf-8", "replace"))
            classes.setdefault((name, row), kind)
    # Shared tables (server options in 8 parsers, sampling options in 4) list
    # the same row several times, so a row gets its width probes once, under
    # the first parser that lists it.
    widths = {}
    for (name, row), kind in classes.items():
        key = (row[0][0], row[1], row[2])
        if kind in WIDTH_PROBES and key not in widths:
            widths[key] = (kind, [PARSERS[name] + [row[0][0], value] + SENTINELS
                                  for value in WIDTH_PROBES[kind]])
    width_probes = [p for _, group in widths.values() for p in group]
    width_replies = iter(runner.run_all(width_probes))
    probes += width_probes

    # The width replies tell the value types apart (signed or unsigned, 32 or
    # 64 bits, float or double). The conversion corpus depends only on that
    # type, so it goes once to the first option of each type.
    typed = set()
    for key, (kind, group) in widths.items():
        accepted = tuple(classify(next(width_replies)["stderr"].decode(
            "utf-8", "replace")) == "other" for _ in group)
        if (kind, accepted) not in typed:
            typed.add((kind, accepted))
            prefix = group[0][:-len(SENTINELS) - 2]
            probes += [prefix + [key[0], value] + SENTINELS
                       for value in CORPUS[kind]]
    listed = {}
    for (name, row), kind in classes.items():
        if kind == "integer-list":
            listed.setdefault(row[0][0], PARSERS[name])
    for option, prefix in listed.items():
        probes += [prefix + [option, value] + SENTINELS
                   for value in LIST_CORPUS]
    for name in ("prompt", "chat", "bench", "serve-llm"):
        probes.append(PARSERS[name] + ["--lora-init-without-apply", "-h"] + SENTINELS)
    return probes


def case_line(argv, stored):
    case = {"argv": [encode_bytes(a) if isinstance(a, bytes) else a
                     for a in argv], **stored}
    return json.dumps(case, sort_keys=True, ensure_ascii=False)


def help_path(fixtures, name):
    return fixtures / f"{name}.help.txt"


def record(runner, fixtures):
    helps = fetch_helps(runner)
    probes = build_probes(runner, helps)
    if len(probes) > MAX_PROBES:
        raise SystemExit(f"{len(probes)} probes exceed the {MAX_PROBES} budget")
    results = runner.run_all(probes)
    forbidden = [str(SOURCE_DIR), str(Path(runner.binary).parent),
                 str(runner.root)]
    lines = []
    for argv, result in zip(probes, results):
        if result["exit"] == "timeout":
            raise SystemExit(f"probe timed out: {argv}")
        for stream in ("stdout", "stderr"):
            text = result[stream].decode("utf-8", "replace")
            for path in forbidden:
                if path in text:
                    raise SystemExit(f"{stream} of {argv} contains {path}")
        lines.append(case_line(argv, normalize(result, helps)))
    leftovers = runner.leftovers()
    if leftovers:
        raise SystemExit(f"probes wrote files: {leftovers}")

    fixtures.mkdir(parents=True, exist_ok=True)
    for stale in fixtures.glob("*.help.txt"):
        stale.unlink()
    for name, text in helps.items():
        help_path(fixtures, name).write_text(text, encoding="utf-8")
    (fixtures / "cases.jsonl").write_text(
        "".join(line + "\n" for line in lines), encoding="utf-8")
    print(f"Recorded {len(lines)} CLI parity cases.")


def check(runner, fixtures):
    cases = [json.loads(line) for line in
             (fixtures / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    stored_helps = {name: help_path(fixtures, name).read_text(encoding="utf-8")
                    for name in PARSERS}
    probes = [[decode_bytes(a) if isinstance(a, dict) else a
               for a in case["argv"]] for case in cases]
    results = runner.run_all(probes)
    failures = []
    # The recorded `<parser> --help` cases double as the help comparison.
    by_argv = {tuple(argv): result for argv, result in zip(probes, results)}
    for name, prefix in PARSERS.items():
        result = by_argv[tuple(prefix + ["--help"])]
        current = strip_provider_options(
            result["stdout"].decode("utf-8", "replace"))
        if current != stored_helps[name]:
            diff = difflib.unified_diff(
                stored_helps[name].splitlines(), current.splitlines(),
                f"{name}.help.txt", f"gufo {' '.join(prefix)} --help",
                lineterm="")
            failures.append("\n".join(diff))
    for case, result in zip(cases, results):
        expected = {key: case[key] for key in ("exit", "stdout", "stderr")}
        actual = normalize(result, stored_helps)
        if actual != expected:
            failures.append(json.dumps(
                {"argv": case["argv"], "expected": expected,
                 "actual": actual}, indent=1, ensure_ascii=False))
    leftovers = runner.leftovers()
    if leftovers:
        failures.append(f"probes wrote files: {leftovers}")
    if not failures:
        print(f"{len(cases)} CLI parity cases match.")
        return 0
    for failure in failures[:20]:
        print(failure, file=sys.stderr)
    print(f"{len(failures)} CLI parity mismatches. {RERECORD}",
          file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("gufo")
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gufo-cli-parity-") as root:
        runner = Runner(args.gufo, root)
        if args.record:
            record(runner, args.fixtures)
            return 0
        return check(runner, args.fixtures)


if __name__ == "__main__":
    sys.exit(main())

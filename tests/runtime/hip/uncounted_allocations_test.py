#!/usr/bin/env python3
"""Fails for a device or pinned host allocation the memory need does not count.

An engine announces the GPU memory a load will hold. Its load-time buffers go
through one walk that counts and allocates (hip::BufferSink). Any other
allocation in its sources is listed by function in the engine's
uncounted_allocations.json, with the number of calls and why the need is right
without it. A new buffer belongs in the walk when it exists from the load on.

Usage: uncounted_allocations_test.py LIST.json...
"""

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
LISTS = [Path(argument) for argument in sys.argv[1:]]

CALL = re.compile(
    r"\b(?:hipMalloc\w*|hipHostMalloc|hipHostAlloc|hipHostRegister|"
    r"hipExtMallocWithFlags|hipMemCreate|hipMemAlloc\w*|AllocateDevice\w*|AllocDevice|Allocate\w*Managed)\s*\(|"
    r"\b(?:\w*allocations_|\w*storage_|\w*host_?)\s*\.\s*Allocate\s*\(|"
    r"(?<![.\w])Alloc<[^;()]*>\s*\(")
NAME = (r"(?![\s/#}]|(?:return|using|if|for|while|switch|else|static_assert)\b)"
        r"[^;=(]*?([A-Za-z_~]\w*)\s*\(")
# Definitions start a line; the methods of a class in a header are indented.
FUNCTION = re.compile("^" + NAME)
METHOD = re.compile("^(?: {2})?" + NAME)


def allocations(text: str, header: bool = False, counting: tuple = ()) -> Counter:
    """Allocation calls by the function that makes them.

    `counting`: functions that count or allocate themselves, so their callers
    are part of the walk.
    """
    own = re.compile(r"(?<![.\w])(?:" + "|".join(counting or ["(?!)"]) + r")\s*[<(]")
    found: Counter = Counter()
    function = ""
    for line in text.splitlines():
        if match := (METHOD if header else FUNCTION).match(line):
            function = match[1]
        calls = CALL.finditer(line.split("//", 1)[0])
        found[function] += sum(not own.match(line, call.start()) for call in calls)
    return +found


def scan(root: Path, counting: tuple = ()) -> dict:
    found: dict = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root)
        if (path.suffix not in {".cpp", ".hpp", ".hip", ".h"}
                or "tests" in name.parts or "tools" in name.parts):
            continue
        calls = allocations(path.read_text(), path.suffix in {".hpp", ".h"},
                            counting)
        if calls:
            found[name.as_posix()] = dict(calls)
    return found


class UncountedAllocations(unittest.TestCase):
    maxDiff = None

    def test_every_allocation_is_counted_or_listed(self):
        self.assertTrue(LISTS, "name the engines' lists")
        for path in LISTS:
            engine = json.loads(path.read_text())
            with self.subTest(engine["root"]):
                listed = {
                    source: {name: calls for name, (calls, _) in functions.items()}
                    for source, functions in engine["allowed"].items()}
                self.assertEqual(
                    scan(REPOSITORY / engine["root"],
                         tuple(engine.get("counting", ()))), listed,
                    "take a buffer that exists from the load on in "
                    f"{engine['counted_by']}, or list the allocation in "
                    f"{path.name} with a reason")

    def test_a_new_buffer_is_found(self):
        text = (
            "bool Executor::Create(const Options& options) {\n"
            "  if (!Check(hipMalloc(&p, 1), \"p\", error))\n"
            "    return false;\n"
            "  q_ = Alloc<float>(allocations_, 3, error);\n"
            "}\n"
            "void Executor::Pass() {\n"
            "  (void)host_allocations_.Allocate(&p, 2);  // hipMalloc(\n"
            "  (void)hip::AllocateUncountedManaged(&q, 4);\n"
            "}\n")
        self.assertEqual(allocations(text), {"Create": 2, "Pass": 2})
        self.assertEqual(allocations(text, counting=("Alloc",)),
                         {"Create": 1, "Pass": 2})


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])

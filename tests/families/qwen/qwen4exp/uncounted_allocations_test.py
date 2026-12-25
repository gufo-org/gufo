#!/usr/bin/env python3
"""Fails for a device or pinned host allocation the memory need does not count.

The qwen4exp engine announces the GPU memory a load will hold. Its load-time
buffers go through Executor::TakeBuffers and DeviceModel::Keep, which count and
allocate in one walk. Any other allocation is listed here by function, with the
number of calls and why the need may leave it out. A new one belongs in
TakeBuffers when it exists from the load on.
"""

import re
import unittest
from collections import Counter
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[4] / "src/families/qwen/qwen4exp_engine"

COUNTED = "is the counted path itself"
TRANSIENT = "freed before the function returns"
LAZY = "made by the first pass that needs it, not by the load"
SESSION = "session state, counted from its declaration"
SMALL = "a fixed table of the load, far below the runtime's share"
DRAFTER = "the DFlash2 drafter, counted by its file; its setups are not proven"

ALLOWED = {
    ("rocm/buffer_sink.hpp", "Device"): (1, COUNTED),
    ("rocm/buffer_sink.hpp", "PinnedBytes"): (1, COUNTED),
    ("rocm/buffer_sink.hpp", "LooseBytes"): (2, COUNTED),
    ("rocm/executor_internal.hpp", "Alloc"): (1, COUNTED),
    ("rocm/device_model.cpp", "Keep"): (1, COUNTED),
    ("rocm/device_model.cpp", "FillDraftExtension"): (1, TRANSIENT),
    ("rocm/executor.cpp", "Create"): (
        3, SMALL + "; the stage scratch is an extension's, never proven"),
    ("rocm/executor.cpp", "CreateSession"): (1, SESSION),
    ("rocm/executor.cpp", "EnsureRollback"): (1, SESSION),
    ("rocm/executor.cpp", "AllocateGdnRing"): (1, LAZY),
    ("rocm/executor.cpp", "UploadRollbackTable"): (1, LAZY),
    ("rocm/executor.cpp", "EnsureWideSegments"): (2, LAZY),
    ("rocm/executor_internal.hpp", "Commit"): (1, "a checkpoint of the RAM cache"),
    ("rocm/executor_layers.cpp", "AllocateBatchAttention"): (5, LAZY),
    ("rocm/executor_passes.cpp", "RunLayerHook"): (1, LAZY),
    ("rocm/executor_passes.cpp", "GreedyMtpPredictions"): (1, LAZY),
    ("rocm/executor_screen.cpp", "PrepareScreen"): (1, LAZY),
    ("rocm/batch.cpp", "AllocateBatch"): (1, LAZY),
    ("rocm/batch.cpp", "MtpForwardBatch"): (1, LAZY),
    ("rocm/batch.cpp", "MtpHeads"): (1, LAZY),
    ("rocm/batch.cpp", "ForwardBatchImpl"): (2, LAZY),
    ("continuation_adapter.cpp", "CopyNativeKeys"): (1, TRANSIENT),
    # Impl::Alloc: a member in a .cpp file goes by the function before it.
    ("dflash2.cpp", "AttnWs"): (1, DRAFTER),
    ("dflash2.cpp", "Open"): (2, DRAFTER),
    ("dflash2.cpp", "NewState"): (2, DRAFTER),
}

CALL = re.compile(
    r"\b(?:hipMalloc\w*|hipHostMalloc|hipHostAlloc|hipHostRegister|"
    r"hipExtMallocWithFlags|AllocateDevice\w*|AllocateManaged)\s*\(|"
    r"\b(?:\w*allocations_|\w*storage_|host_)\s*\.\s*Allocate\s*\(|"
    r"(?<![.\w])Alloc<[^;()]*>\s*\(")
NAME = (r"(?![\s/#}]|(?:return|using|if|for|while|switch|else|static_assert)\b)"
        r"[^;=(]*?([A-Za-z_~]\w*)\s*\(")
# Definitions start a line; the methods of a class in a header are indented.
FUNCTION = re.compile("^" + NAME)
METHOD = re.compile("^(?: {2})?" + NAME)


def allocations(text: str, header: bool = False) -> Counter:
    """Allocation calls by the function that makes them."""
    found: Counter = Counter()
    function = ""
    for line in text.splitlines():
        if match := (METHOD if header else FUNCTION).match(line):
            function = match[1]
        found[function] += len(CALL.findall(line.split("//", 1)[0]))
    return +found


class UncountedAllocations(unittest.TestCase):
    maxDiff = None

    def test_every_allocation_is_counted_or_listed(self):
        found = {}
        for path in sorted(ENGINE.rglob("*")):
            if path.suffix not in {".cpp", ".hpp", ".hip"}:
                continue
            for function, calls in allocations(
                    path.read_text(), path.suffix == ".hpp").items():
                found[path.relative_to(ENGINE).as_posix(), function] = calls
        listed = {where: calls for where, (calls, _) in ALLOWED.items()}
        self.assertEqual(
            found, listed,
            "take a buffer that exists from the load on in "
            "Executor::TakeBuffers, or list the allocation here with a reason")

    def test_a_new_buffer_is_found(self):
        text = (
            "bool Executor::Create(const Options& options) {\n"
            "  if (!Check(hipMalloc(&p, 1), \"p\", error))\n"
            "    return false;\n"
            "  q_ = Alloc<float>(allocations_, 3, error);\n"
            "}\n"
            "void Executor::Pass() {\n"
            "  (void)host_allocations_.Allocate(&p, 2);  // hipMalloc(\n"
            "}\n")
        self.assertEqual(allocations(text), {"Create": 2, "Pass": 1})


if __name__ == "__main__":
    unittest.main()

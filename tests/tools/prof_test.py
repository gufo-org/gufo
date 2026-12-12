#!/usr/bin/env python3

import importlib.util
import argparse
import contextlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "prof" / "prof.py"
SPEC = importlib.util.spec_from_file_location("gufo_prof", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("failed to load profiler module")
prof = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prof
SPEC.loader.exec_module(prof)

for quant in (12, 13, 23):
    symbol = (
        f"SmallBatchKQuantExactFp32GEMMKernel<16u, 8ul, 3ul, "
        f"(gufo::core::GgmlType){quant}, 1ul, 12u, 1ul>"
    )
    assert prof.short(f"void gufo::hip::{symbol}(void const*, float*)") == (
        symbol.replace("gufo::", "")
    )
    anonymous = prof.short(
        f"void gufo::hip::(anonymous namespace)::{symbol}(void const*, float*)"
    )
    assert anonymous == symbol.replace("gufo::", "")

assert prof.stage_of(
    prof.short(
        "void gufo::hip::(anonymous namespace)::HalfPrefillGemmKernel"
        "<256, 256, (gufo::core::GgmlType)13, true>(void const*, float*)"
    ),
    prof.STAGE_MAPS["qwen"],
) == "gemm: quant x fp16 prefill"

for symbol, expected in (
    ("qwen4exp_mmq::mul_mat_vec_q_moe<(qwen4exp_mmq::ggml_type)12, 2>",
     "moe: quantized vectors"),
    ("qwen4exp_mmq::mul_mat_vec_q8<7, true>", "dense: quantized vectors"),
    ("SelectMarkKernel", "attention: exact selection"),
):
    assert prof.stage_of(symbol, prof.STAGE_MAPS["qwen-flash"]) == expected

with tempfile.TemporaryDirectory() as directory:
    database = Path(directory) / "profile.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE rocpd_info_kernel_symbol (
            id INTEGER PRIMARY KEY,
            display_name TEXT
        );
        CREATE TABLE rocpd_kernel_dispatch (
            id INTEGER PRIMARY KEY,
            kernel_id INTEGER,
            start INTEGER,
            end INTEGER,
            grid_size_x INTEGER,
            grid_size_y INTEGER,
            grid_size_z INTEGER,
            workgroup_size_x INTEGER,
            workgroup_size_y INTEGER,
            workgroup_size_z INTEGER
        );
        INSERT INTO rocpd_info_kernel_symbol VALUES (1, 'valid_kernel');
        INSERT INTO rocpd_info_kernel_symbol VALUES (2, 'invalid_kernel');
        INSERT INTO rocpd_kernel_dispatch
        VALUES (1, 1, 100, 300, 64, 1, 1, 32, 1, 1);
        INSERT INTO rocpd_kernel_dispatch
        VALUES (2, 2, 500, 400, 64, 1, 1, 32, 1, 1);
        """
    )
    connection.commit()
    connection.close()

    result = prof.load(str(database))
    connection = sqlite3.connect(database)
    connection.execute(
        "INSERT INTO rocpd_kernel_dispatch VALUES "
        "(3, 1, 150, 200, 64, 1, 1, 32, 1, 1)"
    )
    connection.commit()
    connection.close()
    overlapping = prof.load(str(database))

assert result.dispatches == 1
assert result.invalid_dispatches == 1
assert result.total_ns == 200.0
assert result.busy_ns == 200.0
assert result.wall_ns == 200.0
assert "valid_kernel" in result.kernels
assert "invalid_kernel" not in result.kernels

assert overlapping.total_ns == 250.0
assert overlapping.busy_ns == 200.0
assert overlapping.wall_ns == 200.0

# Per-stage union and exclusive time. `beta` sits entirely inside one `alpha`
# dispatch, so it owns no wall time that `alpha` is not also using, and the
# two `alpha` dispatches after it overlap each other. A stage that overlaps
# itself still owns that wall time once.
with tempfile.TemporaryDirectory() as directory:
    database = Path(directory) / "stages.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE rocpd_info_kernel_symbol (
            id INTEGER PRIMARY KEY,
            display_name TEXT
        );
        CREATE TABLE rocpd_kernel_dispatch (
            id INTEGER PRIMARY KEY,
            kernel_id INTEGER,
            start INTEGER,
            end INTEGER,
            grid_size_x INTEGER,
            grid_size_y INTEGER,
            grid_size_z INTEGER,
            workgroup_size_x INTEGER,
            workgroup_size_y INTEGER,
            workgroup_size_z INTEGER
        );
        INSERT INTO rocpd_info_kernel_symbol VALUES (1, 'alpha_kernel');
        INSERT INTO rocpd_info_kernel_symbol VALUES (2, 'beta_kernel');
        INSERT INTO rocpd_kernel_dispatch
        VALUES (1, 1, 100, 300, 64, 1, 1, 32, 1, 1);
        INSERT INTO rocpd_kernel_dispatch
        VALUES (2, 2, 150, 200, 64, 1, 1, 32, 1, 1);
        INSERT INTO rocpd_kernel_dispatch
        VALUES (3, 1, 400, 500, 64, 1, 1, 32, 1, 1);
        INSERT INTO rocpd_kernel_dispatch
        VALUES (4, 1, 450, 550, 64, 1, 1, 32, 1, 1);
        """
    )
    connection.commit()
    connection.close()

    staged = prof.load(str(database))
    split = [("alpha_", "alpha"), ("beta_", "beta")]
    times = prof.stage_times(staged, split)

    assert times["alpha"] == (3, 400.0, 350.0, 300.0)
    assert times["beta"] == (1, 50.0, 50.0, 0.0)
    # A union counts each stage once, so the stage unions cover the busy time
    # plus the overlap between different stages, not a stage's own overlap.
    assert staged.busy_ns == 350.0
    assert sum(t[2] for t in times.values()) == 400.0

    args = argparse.Namespace(
        db=str(database),
        passes=None,
        pass_index=None,
        json=True,
        stages="qwen",
        top=5,
        gaps=0,
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        prof.cmd_show(args)
    payload = json.loads(buffer.getvalue())

assert payload["stages"]["other"]["union_ms"] == 350.0 / 1e6
# The qwen map puts every kernel here, so nothing else can pre-empt the stage.
assert payload["stages"]["other"]["exclusive_ms"] == 350.0 / 1e6

with tempfile.TemporaryDirectory() as directory:
    args = argparse.Namespace(command=["false"], out=directory, tag="failed")
    with patch.object(prof.shutil, "which", return_value="/fake/rocprofv3"), \
         patch.object(prof.subprocess, "run",
                      return_value=subprocess.CompletedProcess([], 23, "")):
        try:
            prof.cmd_run(args)
        except SystemExit as error:
            assert error.code == 23
        else:
            raise AssertionError("profiler hid the child command failure")

print("Profiler tests passed.")

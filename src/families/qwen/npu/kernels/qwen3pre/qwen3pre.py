"""Qwen3 dense prefill (28 layers x 2048) as one IRON design: a 32-core
(8 columns x 4 rows) bf16 x bfp16ebs8 matrix product (mlir-aie's
asymmetric-tile-buffered config1) whose cores also run the other phases of
plan.py (residual + RMSNorm, q/k norm + RoPE, causal attention), so a whole
prompt chunk runs in one dispatch.

The phases share the product's FIFOs: A (per core row, broadcast across the 8
columns) carries its activations; B (per column, broadcast down the 4 rows)
carries weights, or token rows; C (each core, joined per column) carries
results.

Usage: qwen3pre.py <out dir> [M]: writes qwen3pre_<M>.xclbin, qwen3pre_<M>.bin
(its instruction stream) and qwen3pre_<M>_plan.txt (the host's layout), for
M or every variant.
"""

import gzip
import hashlib
import os
import sys
from pathlib import Path

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

_KERNEL_SRC = Path(__file__).resolve().parent / "qwen3pre.cc"
_AIE_KERNELS_INC = Path(__file__).resolve().parent / "vendor"  # mlir-aie aie_kernels headers
COLS, ROWS = 8, 4


@iron.jit(aiecc_flags=["--dynamic-objFifos"], source_files=[_KERNEL_SRC])
def prefill(A: InOut, B: In, C: InOut, *, M: CompileTime[int] = 512):
    plan = P.Plan(M)
    m, k, n = P.M_TILE, P.K_TILE, P.N_TILE
    r, s, t = 8, 8, 8

    A_l2_ty = np.ndarray[(m, k // 8), np.dtype[v8bfp16ebs8]]
    B_l2_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(ROWS * m, n), np.dtype[bfloat16]]
    A_l1_ty = np.ndarray[(m // 4, k // 8), np.dtype[v8bfp16ebs8]]
    B_l1_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]

    codes, n_layer = plan.codes(), plan.per_layer
    assert all(code == codes[1 + i % n_layer] for i, code in enumerate(codes[1:]))
    flags = [f"-I{_AIE_KERNELS_INC}", f"-DPREFILL_PLAN={','.join(map(str, codes[:1 + n_layer]))}",
             f"-DPREFILL_PHASES={len(codes)}", f"-DPREFILL_ROWS={M}"]
    obj = "mm_prefill.o"
    def ext(name, args):
        return ExternalFunction(name, source_file=str(_KERNEL_SRC), arg_types=args, compile_flags=flags,
                                object_file_name=obj)
    zero_k = kernels.zero((m, n), bfloat16)
    matmul_k = ext("matmul_vectorized_different_datatypes", [A_l1_ty, B_l1_ty, C_l1_ty])
    cnt_ty = np.ndarray[(16,), np.dtype[np.int32]]
    next_k = ext("prefill_next", [cnt_ty, np.int32])
    epi_k = ext("prefill_epilogue", [cnt_ty, C_l1_ty])
    norm_k = ext("prefill_norm_row", [B_l1_ty, C_l1_ty, np.int32])
    qkn_k = ext("prefill_qk_norm", [B_l1_ty])
    qkv_k = ext("prefill_qkv_row", [B_l1_ty, C_l1_ty, np.int32])
    rnd_k = ext("prefill_attn_round", [cnt_ty, C_l1_ty])
    aq_k = ext("prefill_attn_q", [B_l1_ty, C_l1_ty])
    akv_k = ext("prefill_attn_kv", [B_l1_ty, C_l1_ty])
    aout_k = ext("prefill_attn_out", [C_l1_ty])

    A_l3l2, A_l2l1, B_l3l2, B_l2l1, C_l2l3 = [], [], [], [], []
    C_l1l2 = [[] for _ in range(ROWS)]
    # Two core rows that work on the same row tile share a FIFO. Four cannot:
    # with their four column tiles they would wait for each other.
    a_fifos = 4 if M > 256 else 2
    for row in range(a_fifos):
        f = ObjectFifo(A_l2_ty, name=f"A_L3L2_{row}", depth=8)
        A_l3l2.append(f)
        A_l2l1.append(f.cons().forward(obj_type=A_l1_ty, name=f"A_L2L1_{row}", depth=2))
    for col in range(COLS):
        f = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=8)
        B_l3l2.append(f)
        B_l2l1.append(f.cons().forward(obj_type=B_l1_ty, name=f"B_L2L1_{col}", depth=2))
    c_dims = TensorAccessPattern.full((m, n)).tile((r, t)).inverse()
    for col in range(COLS):
        f = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=2, to_stream=c_dims)
        C_l2l3.append(f)
        parts = f.prod().join([m * n * i for i in range(ROWS)], obj_types=[C_l1_ty] * ROWS,
                              names=[f"C_L1L2_{col}_{row}" for row in range(ROWS)], depths=[1] * ROWS)
        for j in range(ROWS):
            C_l1l2[j].append(parts[j])

    rows_per_col = M // COLS
    groups = rows_per_col // 16

    rounds = M // 64

    def make_core(q, col):
        def core_fn(in_a, in_b, out_c, cnt, zero, matmul, nxt, epi, norm, qkn, qkv, rnd, aq, akv, aout):
            def skip_b(nobj):
                for _ in range_(nobj):
                    in_b.acquire(1)
                    in_b.release(1)

            def each_b(nobj, fn):
                for _ in range_(nobj):
                    x = in_b.acquire(1)
                    fn(x)
                    in_b.release(1)

            def rows(nobj, fn):
                # 16 rows per C object; the kernels count them themselves
                for _ in range_(nobj):
                    o = out_c.acquire(1)
                    each_b(16, lambda row: fn(row, o, q))
                    out_c.release(1)

            for _ in range_(len(plan.phases)):
                nxt(cnt, q)
                # Products: cnt[0] C tiles of cnt[1] k steps, then the epilogue.
                for _ in range_(cnt[0]):
                    acc = out_c.acquire(1)
                    zero(acc)
                    for _ in range_(cnt[1]):
                        skip_b(cnt[6])
                        for _ in range_(cnt[7]):
                            wb = in_b.acquire(1)
                            for _ in range_(4):
                                xa = in_a.acquire(1)
                                matmul(xa, wb, acc)
                                in_a.release(1)
                            in_b.release(1)
                        skip_b(cnt[8])
                    epi(cnt, acc)
                    out_c.release(1)
                rows(cnt[2], norm)
                each_b(cnt[3], qkn)
                rows(cnt[4], qkv)
                for _ in range_(cnt[5]):
                    o = out_c.acquire(1)
                    rnd(cnt, o)
                    each_b(2, lambda x: aq(x, o))
                    each_b(cnt[9], lambda x: akv(x, o))
                    aout(o)
                    out_c.release(1)
        return core_fn

    workers = [Worker(make_core(row, col), [A_l2l1[row * a_fifos // ROWS].cons(), B_l2l1[col].cons(), C_l1l2[row][col].prod(),
                                            Buffer(cnt_ty, name=f"cnt_{row}_{col}"), zero_k, matmul_k, next_k, epi_k,
                                            norm_k, qkn_k, qkv_k, rnd_k, aq_k, akv_k, aout_k], stack_size=0x1140)
               for row in range(ROWS) for col in range(COLS)]

    a_size, b_size, c_size = M * P.REC, plan.b_size, plan.c_size
    A_ty = np.ndarray[(a_size,), np.dtype[bfloat16]]
    B_ty = np.ndarray[(b_size,), np.dtype[v8bfp16ebs8]]
    C_ty = np.ndarray[(c_size,), np.dtype[bfloat16]]
    TAP = TensorAccessPattern

    def sequence(a, b, c, A_prods, B_prods, C_conses):
        size = {"a": a_size, "c": c_size}
        buf = {"a": a, "c": c}

        def rows_phase(rows, first, out, then):
            """Every row of a column's share of the prompt to its four cores;
            `first`: an object before them; `out`: the drain of a column."""
            src, off, stride = rows
            tg = TaskGroup()
            for col in range(COLS):
                if first is not None:
                    B_prods[col].fill(c, tap=TAP((c_size,), first, [1, 1, 9, 512], [0, 0, 512, 1]), group=tg, wait=False)
                B_prods[col].fill(buf[src], tap=TAP((size[src],), off + col * rows_per_col * stride,
                                                    [1, rows_per_col, 9, 512], [0, stride, 512, 1]), group=tg, wait=False)
            for col in range(COLS):
                dst, tap = out(col)
                C_conses[col].drain(buf[dst], tap=TAP((size[dst],), *tap), group=tg, wait=True)
            early = then()
            tg.finish()
            return early

        def tiles(ph):
            """Column tiles per column and K step, and sweeps of a product."""
            T = P.narrow_tiles(M, ph["N"]) or 1
            return T, ph["N"] // n // COLS // T

        def weights(ph, g, tg):
            K, N, (T, _) = ph["K"], ph["N"], tiles(ph)
            for col in range(COLS):  # per k step an object of each column tile
                B_prods[col].fill(b, tap=TAP((b_size,), ph["b"] + (g * COLS + col) * T * (n * K // 8),
                                             [K // k, T, 8, n * k // 64], [n * k // 8, n * K // 8, n * k // 64, 1]),
                                  group=tg, wait=False)

        def product(ph, early, then):
            """`early`: the group of its first weights, which are on the way."""
            N, wide, pair = ph["N"], M > 256, M == 256
            T, n_ct = tiles(ph)
            n_rt = -(-M // m // ROWS) if wide else 1

            def a_tap(rt):
                src, row = ph["a"], rt * m
                # per k step of 64 columns its chunks of 16 rows
                if src == "xn":
                    return a, a_size, row * P.REC, [2, 16, m // 16, P.CHUNK], [1024, P.REC, 16 * P.REC, 1]
                if src == "heads":
                    return c, c_size, plan.ao + row * 128, [16, 2, m // 16, P.CHUNK], [M * 128, 1024, 16 * 128, 1]
                # a whole k step of 128 rows from each tile of the SwiGLU
                return c, c_size, plan.sw + rt * P.SW_TILES * P.PIECE, [1, P.SW_TILES, 9, 512], [0, P.PIECE, 512, 1]

            def c_tap(rt, rts, ct, cts):
                """Of `rts` row tiles or `cts` column tiles."""
                if ph["c"] == "sw":
                    return (c, c_size, plan.sw + (rt * P.SW_TILES + ct) * P.PIECE, [1, rts * cts, 16, 1024],
                            [0, P.PIECE if rts == 1 else P.SW_TILES * P.PIECE, 1024, 1])
                x, n_x, at, stride = (a, a_size, 2 * P.H, P.REC) if ph["c"] == "o" else (c, c_size, plan.qs, P.QKV_ROW)
                return x, n_x, at + rt * m * stride + ct * n, [1, cts, rts * m, n], [0, n, stride, 1]

            def start(rt, g):
                tg = early if early and rt == g == 0 else TaskGroup()
                if tg is not early:
                    weights(ph, g, tg)
                if wide:
                    row_tiles = list(range(rt * ROWS, min((rt + 1) * ROWS, M // m)))
                elif pair:
                    row_tiles = [0, 1]
                else:
                    row_tiles = [0] * (2 if T > 2 else 1)
                idle = ROWS - (len(row_tiles) if wide else 4 if pair else T)
                for row, tile in enumerate(row_tiles):
                    x, n_x, *tap = a_tap(tile)
                    A_prods[row].fill(x, tap=TAP((n_x,), *tap), group=tg, wait=False)
                for col in range(COLS):
                    ct = (g * COLS + col) * T
                    parts = [(rt * ROWS, len(row_tiles), ct, 1)] if wide else [(tile, 1, ct, T) for tile in range(1 + pair)]
                    for part in parts:
                        x, n_x, *tap = c_tap(*part)
                        C_conses[col].drain(x, tap=TAP((n_x,), *tap), group=tg, wait=not idle)
                    if idle:  # what the idle core rows send
                        C_conses[col].drain(c, tap=TAP((c_size,), plan.junk, [1, 1, idle * m, n], [0, 0, n, 1]),
                                            group=tg, wait=True)
                return tg

            return in_flight([lambda rt=rt, g=g: start(rt, g) for rt in range(n_rt) for g in range(n_ct)], 2, then)

        def in_flight(starts, count, then):
            """Runs task groups, `count` at a time: a shim tile holds 16 buffer
            descriptors, a channel's queue four tasks."""
            groups = []
            for i, start in enumerate(starts):
                if i >= count:
                    groups[i - count].finish()
                groups.append(start())
            for tg in groups[-count:-1]:
                tg.finish()
            early = then()
            groups[-1].finish()
            return early

        def run_phase(ph, early, then):
            """`then` starts what the next phase does not wait for."""
            if ph["kind"] == "norm":
                # [x | o | 512 more] of each record
                return rows_phase(("a", P.H, P.REC), None, lambda col: ("a", (
                    col * rows_per_col * P.REC, [groups, 4, 16, 1024], [16 * P.REC, 1024, P.REC, 1])), then)
            if ph["kind"] == "qkv":
                per_col = groups * 4 * P.PIECE
                return rows_phase(("c", plan.qs, P.QKV_ROW), ph["norm"], lambda col: ("c", (
                    ph["piece"] + col * per_col, [1, 1, per_col // 1024, 1024], [0, 0, 1024, 1])), then)
            if ph["kind"] == "attn":
                row16 = 4 * P.PIECE  # the pieces of 16 rows

                def start(r_):
                    tg = TaskGroup()
                    for col in range(COLS):
                        # the column's K/V head: both of its query heads, then the
                        # keys and values up to the round's last row, 32 rows an object
                        q0 = ph["piece"] + (col >> 1) * P.PIECE + (col & 1) * 4 * P.CHUNK
                        for at, count in ((4 * r_ * row16, 4), (8 * P.CHUNK, 4 * r_ + 4)):
                            B_prods[col].fill(c, tap=TAP((c_size,), q0 + at, [1, count, 4, P.CHUNK],
                                                         [0, row16, P.CHUNK, 1]), group=tg, wait=False)
                        # per core three junk quarters, then 32 rows of query head 2 col + q % 2
                        for half in range(2):
                            C_conses[col].drain(c, tap=TAP(
                                (c_size,), plan.ao - 3 * plan.oh + 2 * col * M * 128 + (2 * r_ + half) * 4096,
                                [2, 4, 4, 1024], [M * 128, plan.oh, 1024, 1]), group=tg, wait=True)
                    return tg

                return in_flight([lambda r_=r_: start(r_) for r_ in range(rounds)], 2, then)
            return product(ph, early, then)

        for run in plan.schedule(range_):
            early = None
            for ph, following in zip(run, run[1:] + [None]):
                def then():
                    if following and following["kind"] == "gemm":
                        tg = TaskGroup()
                        weights(following, 0, tg)
                        return tg
                early = run_phase(ph, early, then)

    rt = Runtime(sequence, [A_ty, B_ty, C_ty, [f.prod() for f in A_l3l2], [f.prod() for f in B_l3l2], [f.cons() for f in C_l2l3]])
    return Program(from_name("npu2", n_cols=None), rt, workers=workers).resolve_program()


def build(out, M):
    iron.set_current_device(from_name("npu2", n_cols=None))
    stem = os.path.join(out, f"qwen3pre_{M}")
    prefill.specialize(M=M).compile(xclbin_path=stem + ".xclbin", inst_path=stem + ".bin")
    P.Plan(M).write(stem + "_plan.txt")
    store_compressed(stem + ".bin")


def store_compressed(path):
    """Replaces the instruction stream with <path>.gz, which Gufo inflates at
    load (the unrolled 28-layer schedule compresses about 17x), and records the
    stream's SHA-256 in <path>.sha256 for npu_prefill_stream_test."""
    with open(path, "rb") as f:
        stream = f.read()
    # mtime=0 and no file name keep the output reproducible.
    packed = gzip.compress(stream, compresslevel=9, mtime=0)
    assert gzip.decompress(packed) == stream
    for suffix, data in ((".gz", packed), (".sha256", f"{hashlib.sha256(stream).hexdigest()}\n".encode())):
        with open(path + suffix + ".part", "wb") as f:
            f.write(data)
        os.replace(path + suffix + ".part", path + suffix)
    os.remove(path)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if len(sys.argv) > 2:
        build(out, int(sys.argv[2]))
    else:  # every variant, in parallel processes
        import subprocess
        procs = [subprocess.Popen([sys.executable, __file__, out, str(M)]) for M in P.VARIANTS]
        if any(p.wait() for p in procs):
            sys.exit(1)

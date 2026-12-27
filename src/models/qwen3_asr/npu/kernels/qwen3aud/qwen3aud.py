"""Qwen3-ASR audio encoder (24 layers x 1024) as one IRON design, like the
prefill (qwen3pre.py): 32 cores (8 columns x 4 rows) that run the matrix
products and every phase between them (plan.py), so the whole encoder runs in
one dispatch.

A variant of M rows is an instruction stream and a plan, which the cores read
from the first object of the dispatch. Two programs run them all, one for up to
plan.NARROW rows and one for more (plan.program).

Usage: qwen3aud.py <out dir> [M]: writes qwen3aud_<M>.bin.gz (its instruction
stream), qwen3aud_<M>_plan.txt (the host's layout) and, if other variants run on
its program or only it does, qwen3aud_<M>.xclbin.
"""

import gzip
import hashlib
import os
import sys
from functools import partial
from pathlib import Path

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern as TAP
from aie.iron import Buffer, CompileTime, ExternalFunction, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

_KERNEL_SRC = Path(__file__).resolve().parent / "qwen3aud.cc"
COLS, ROWS = 8, 4


@iron.jit(aiecc_flags=["--dynamic-objFifos"], source_files=[_KERNEL_SRC])
def encoder(A: InOut, B: In, C: InOut, *, M: CompileTime[int] = 512):
    plan = P.Plan(M)
    m, k, n = P.M_TILE, P.K_TILE, P.N_TILE

    A_l2_ty = np.ndarray[(m, k // 8), np.dtype[v8bfp16ebs8]]
    B_l2_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(ROWS * m, n), np.dtype[bfloat16]]
    A_l1_ty = np.ndarray[(m // 4, k // 8), np.dtype[v8bfp16ebs8]]
    B_l1_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]
    cnt_ty = np.ndarray[(16,), np.dtype[np.int32]]

    def ext(name, args):
        return ExternalFunction(name, source_file=str(_KERNEL_SRC), arg_types=args, object_file_name="qwen3aud.o")
    fns = [kernels.zero((m, n), bfloat16),
           ext("matmul_vectorized_different_datatypes", [A_l1_ty, B_l1_ty, C_l1_ty]),
           ext("aud_plan", [B_l1_ty, np.int32]),
           ext("aud_next", [cnt_ty]),
           ext("aud_vectors", [B_l1_ty]),
           ext("aud_pick", [cnt_ty, B_l1_ty]),
           ext("aud_epilogue", [C_l1_ty]),
           ext("aud_norm", [B_l1_ty, C_l1_ty]),
           ext("aud_qkv", [B_l1_ty, C_l1_ty]),
           ext("aud_attn_round", []),
           ext("aud_attn_q", [B_l1_ty, C_l1_ty]),
           ext("aud_attn_kv", [B_l1_ty, C_l1_ty]),
           ext("aud_attn_out", [C_l1_ty])]

    A_l3l2, A_l2l1, B_l3l2, B_l2l1, C_l2l3 = [], [], [], [], []
    C_l1l2 = [[] for _ in range(ROWS)]
    # Two core rows that work on the same row tile share a FIFO. Four cannot:
    # with their four column tiles they would wait for each other.
    a_fifos = 2 if P.program(M) == P.NARROW else 4
    for row in range(a_fifos):
        f = ObjectFifo(A_l2_ty, name=f"A_L3L2_{row}", depth=8)
        A_l3l2.append(f)
        A_l2l1.append(f.cons().forward(obj_type=A_l1_ty, name=f"A_L2L1_{row}", depth=2))
    for col in range(COLS):
        f = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=8)
        B_l3l2.append(f)
        B_l2l1.append(f.cons().forward(obj_type=B_l1_ty, name=f"B_L2L1_{col}", depth=2))
    c_dims = TAP.full((m, n)).tile((8, 8)).inverse()
    for col in range(COLS):
        f = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=2, to_stream=c_dims)
        C_l2l3.append(f)
        parts = f.prod().join([m * n * i for i in range(ROWS)], obj_types=[C_l1_ty] * ROWS,
                              names=[f"C_L1L2_{col}_{row}" for row in range(ROWS)], depths=[1] * ROWS)
        for j in range(ROWS):
            C_l1l2[j].append(parts[j])

    def make_core(q):
        def core_fn(in_a, in_b, out_c, cnt, zero, matmul, read_plan, nxt, vectors, pick, epilogue, norm, qkv,
                    attn_round, attn_q, attn_kv, attn_out):
            def each(fifo, count, fn):
                for _ in range_(count):
                    x = fifo.acquire(1)
                    fn(x)
                    fifo.release(1)

            def each_a(count, fn):
                each(in_a, count, fn)

            def each_b(count, fn):
                each(in_b, count, fn)

            def rows(count, per_object, fn):
                for _ in range_(count):
                    o = out_c.acquire(1)
                    each_b(per_object, lambda x: fn(x, o))
                    out_c.release(1)

            def product(wb, acc):
                pick(cnt, wb)
                each_a(cnt[8], lambda xa: None)
                each_a(cnt[7], lambda xa: matmul(xa, wb, acc))
                each_a(cnt[9], lambda xa: None)

            each_b(1, lambda x: read_plan(x, q))
            for _ in range_(len(plan.phases)):
                nxt(cnt)
                each_b(cnt[3], vectors)
                for _ in range_(cnt[0]):
                    acc = out_c.acquire(1)
                    zero(acc)
                    each_b(cnt[1], lambda wb: product(wb, acc))
                    epilogue(acc)
                    out_c.release(1)
                rows(cnt[2], 16, norm)
                rows(cnt[4], 11, qkv)
                for _ in range_(cnt[5]):
                    o = out_c.acquire(1)
                    attn_round()
                    each_b(2, lambda x: attn_q(x, o))
                    each_b(cnt[6], lambda x: attn_kv(x, o))
                    attn_out(o)
                    out_c.release(1)
        return core_fn

    workers = [Worker(make_core(row), [A_l2l1[row * a_fifos // ROWS].cons(), B_l2l1[col].cons(),
                                       C_l1l2[row][col].prod(), Buffer(cnt_ty, name=f"cnt_{row}_{col}"), *fns],
                      stack_size=0xE00)
               for row in range(ROWS) for col in range(COLS)]

    size = {"a": 2 * P.MAX_ROWS * P.ROW, "b": plan.b_size, "c": plan.c_size}
    types = [np.ndarray[(size["a"],), np.dtype[bfloat16]], np.ndarray[(size["b"],), np.dtype[v8bfp16ebs8]],
             np.ndarray[(size["c"],), np.dtype[bfloat16]]]

    def sequence(a, b, c, A_prods, B_prods, C_conses):
        buf = {"a": a, "b": b, "c": c}

        def fill(fifo, src, at, sizes, strides, tg):
            fifo.fill(buf[src], tap=TAP((size[src],), at, sizes, strides), group=tg, wait=False)

        def drain(col, dst, at, sizes, strides, tg):
            C_conses[col].drain(buf[dst], tap=TAP((size[dst],), at, sizes, strides), group=tg, wait=True)

        def object_first(at, tg):
            for col in range(COLS):
                fill(B_prods[col], "c", at, [1, 1, 9, 512], [0, 0, 512, 1], tg)

        # Each phase: its task groups, as functions that start what depends on
        # nothing before the phase (the weights), and the rest.

        def norm(ph):
            groups = M // 32

            def early(r, tg):
                if r == 0:
                    object_first(ph["first"], tg)

            def rest(r, tg):
                for col in range(COLS):
                    g = r * COLS + col
                    used, g = g < groups, g % groups  # columns without rows left repeat others'
                    fill(B_prods[col], "a", g * 32 * P.ROW, [1, 16, 9, 512], [0, 2 * P.ROW, 512, 1], tg)
                    if used:  # two cores' chunks of 16 rows each, two cores' rows
                        drain(col, "c", plan.xn + 2 * g * P.PIECE, [1, 1, 32, 1024], [0, 0, 1024, 1], tg)
                        drain(col, "a", g * 32 * P.ROW, [1, 1, 32, 1024], [0, 0, P.ROW, 1], tg)
                    else:
                        drain(col, "c", plan.junk, [1, 1, 64, 1024], [0, 0, 1024, 1], tg)

            return [(partial(early, r), partial(rest, r)) for r in range(-(-groups // COLS))]

        def qkv(ph):
            groups = M // 128  # of 16 rows, per column

            def rest(tg):
                for col in range(COLS):
                    fill(B_prods[col], "c", plan.qs + col * groups * 16 * P.QKV, [1, groups, 99, 512],
                         [0, 16 * P.QKV, 512, 1], tg)
                    per_col = groups * 4 * P.PIECE
                    drain(col, "c", plan.pieces + col * per_col, [1, 1, per_col // 1024, 1024], [0, 0, 1024, 1], tg)

            return [(partial(object_first, ph["first"]), rest)]

        def attention(ph):
            def rest(r, tg):
                for col in range(COLS):
                    # chunks of the pieces of 16 rows each
                    piece = plan.pieces + (col >> 1) * P.PIECE
                    fill(B_prods[col], "c", piece + r * 8 * 4 * P.PIECE + (col & 1) * 2048, [1, 8, 2, P.CHUNK],
                         [0, 4 * P.PIECE, 1024, 1], tg)
                    fill(B_prods[col], "c", piece + 4096 + (col & 1) * 2048, [M // 16, 2, 2, P.CHUNK],
                         [4 * P.PIECE, 4096, 1024, 1], tg)
                    # per core three junk quarters, then 64 rows of head 2 col + q % 2
                    for half in range(2):
                        drain(col, "c", plan.ao - 3 * plan.oh + 2 * col * M * P.D + (2 * r + half) * 4096,
                              [2, 4, 4, 1024], [M * P.D, plan.oh, 1024, 1], tg)

            return [(lambda tg: None, partial(rest, r)) for r in range(M // 128)]

        def product(ph):
            K, N = ph["K"], ph["N"]
            wide = P.share(M, N) is None
            row_tiles, T, cores = P.share(M, N) or (ROWS, 1, 1)
            n_ct = N // n // COLS // T
            n_rt = -(-M // m // ROWS) if wide else 1
            k_steps = K // k + ph["bias"]
            ff_tile = P.PIECE * (P.FF_TILES * n // (N if ph["c"] == "ff" else K))  # from one to the next

            def a_tap(rt):
                if ph["a"] == "xn":  # [K steps][row groups]
                    return plan.xn + rt * 8 * P.PIECE, [1, K // k, 8, P.CHUNK], [0, 1024, P.PIECE, 1]
                if ph["a"] == "heads":
                    return plan.ao + rt * 8 * 1024, [1, K // k, 8, P.CHUNK], [0, M * P.D, 1024, 1]
                return (plan.ff + rt * P.FF_TILES * P.PIECE, [K // n, 2, 8, P.CHUNK], [ff_tile, P.CHUNK, 2 * P.CHUNK, 1])

            def c_taps(rt, rows, ct):
                """The drains of the C objects of a column's four core rows,
                `rows` of them with a row tile. Those that share a tile write its
                rows in turns, each over what the one before had left."""
                if ph["c"] == "ff":
                    at, tile = plan.ff + rt * P.FF_TILES * P.PIECE + ct * ff_tile, P.FF_TILES * P.PIECE
                    sizes, strides = [16, 1024], [1024, 1]
                    column, split = ff_tile, 16 * P.CHUNK // cores
                else:
                    dst, at, stride = {"o": ("a", P.H, P.ROW), "out": ("a", plan.out, P.OUT),
                                       "qs": ("c", plan.qs, P.QKV)}[ph["c"]]
                    at += rt * m * stride + ct * n
                    sizes, strides = [m, n], [stride, 1]
                    tile, column, split = m * stride, n, m * stride // cores
                dst = "c" if ph["c"] == "ff" else dst
                if wide:
                    taps = [(dst, at, [1, rows] + sizes, [0, tile] + strides)]
                elif T == 1:
                    taps = [(dst, at, [row_tiles, cores] + sizes, [tile, split] + strides)]
                elif cores > 1:
                    taps = [(dst, at, [cores, T] + sizes, [split, column] + strides)]
                else:
                    taps = [(dst, at + row * tile, [1, T] + sizes, [0, column] + strides) for row in range(row_tiles)]
                idle = ROWS - (rows if wide else row_tiles * T * cores)
                if idle:
                    taps.append(("c", plan.junk, [1, 1, idle * m, n], [0, 0, n, 1]))
                return taps

            def early(rt, g, tg):
                for col in range(COLS):
                    # per k step an object of each column tile
                    tile = n * k_steps * k // 8
                    fill(B_prods[col], "b", ph["b"] + (g * COLS + col) * T * tile, [k_steps, T, 8, n * k // 64],
                         [n * k // 8, tile, n * k // 64, 1], tg)

            def rest(rt, g, tg):
                first = rt * ROWS
                tiles = list(range(first, min(first + ROWS, M // m))) if wide else [0, row_tiles - 1]
                for fifo, tile in enumerate(tiles):
                    if wide or fifo == 0 or T * cores * row_tiles > 2:
                        fill(A_prods[fifo], "c", *a_tap(tile), tg)
                for col in range(COLS):
                    for tap in c_taps(first, len(tiles), (g * COLS + col) * T):
                        drain(col, *tap, tg)

            return [(partial(early, rt, g), partial(rest, rt, g)) for rt in range(n_rt) for g in range(n_ct)]

        def run(phases):
            """A shim tile holds 16 buffer descriptors and a channel's queue four
            tasks: at most two groups of a phase are under way. The next phase
            waits for all of them, except for what comes early."""
            pending = []
            for ph in phases:
                for i, (early, rest) in enumerate({"norm": norm, "qkv": qkv, "attn": attention, "gemm": product}[ph["kind"]](ph)):
                    while len(pending) > 1:
                        pending.pop(0).finish()
                    tg = TaskGroup()
                    early(tg)
                    if i == 0:
                        while pending:
                            pending.pop(0).finish()
                    rest(tg)
                    pending.append(tg)
            while pending:
                pending.pop(0).finish()

        tg = TaskGroup()
        object_first(plan.plan, tg)
        tg.finish()
        run(plan.phases[:1])
        # The layer schedule is identical; only weight and bias offsets
        # advance. Keep it rolled while IRON builds and verifies the module.
        for layer in range_(P.LAYERS):
            run(plan.layer_phases(layer))
        run(plan.tail)

    rt = Runtime(sequence, types + [[f.prod() for f in A_l3l2], [f.prod() for f in B_l3l2], [f.cons() for f in C_l2l3]])
    return Program(from_name("npu2", n_cols=None), rt, workers=workers).resolve_program()


def build(out, M):
    iron.set_current_device(from_name("npu2", n_cols=None))
    stem = os.path.join(out, f"qwen3aud_{M}")
    encoder.specialize(M=M).compile(xclbin_path=stem + ".xclbin", inst_path=stem + ".bin")
    P.Plan(M).write(stem + "_plan.txt")
    store_compressed(stem + ".bin")
    if P.program(M) != M:
        os.remove(stem + ".xclbin")


def store_compressed(path):
    """Replaces the instruction stream with <path>.gz, which Gufo inflates at
    load, and records the stream's SHA-256 in <path>.sha256."""
    with open(path, "rb") as f:
        stream = f.read()
    # mtime=0 and no file name keep the output reproducible.
    packed = gzip.compress(stream, compresslevel=9, mtime=0)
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

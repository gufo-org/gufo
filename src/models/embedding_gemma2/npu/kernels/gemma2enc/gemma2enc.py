"""EmbeddingGemma 2's 24 layers as one IRON design: 32 cores (8 columns x 4
rows) that run the matrix products and every phase between them (plan.py), so
that they all take one dispatch.

A variant of M rows is an instruction stream and a plan, which the cores read
from the first object of the dispatch; one program runs them all. The rows hold
several texts side by side, each from a multiple of 32 rows.

Usage: gemma2enc.py <out dir> [M]: writes gemma2enc_<M>.bin.gz (its instruction
stream), gemma2enc_<M>_plan.txt (the host's layout) and, with the last variant,
gemma2enc_<M>.xclbin.
"""

import gzip
import hashlib
import os
import sys
from functools import partial
from math import prod
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import npu_push_queue, v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern as TAP
from aie.iron import (Acquire, Bd, BdIteration, Buffer, CompileTime, DmaChannel, DmaEndpoint, ExternalFunction, Flow, In, InOut,
                      Lock, ObjectFifo, ObjectFifoPool, Program, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as P  # noqa: E402

_KERNEL_SRC = Path(__file__).resolve().parent / "gemma2enc.cc"
COLS, ROWS = P.COLS, P.ROWS

# What a memory tile sends of a core's C object, elements and strides: all of it,
# the chunks of a grid, or those of a gated product. The rest of the objects would
# take much of what the memory can be written at.
WHOLE, GRID, GATED = range(3)
SENT = [([P.PIECE], [1]), ([16, P.CHUNK], [P.SLOT, 1]), ([8 * P.CHUNK], [1])]

# A column's B objects, of so many bfloat16, pass a ring of its memory tile. Those
# that several sweeps over the rows use stay there in one of two blocks: they go on
# to the cores while they come in, then again, and a last time.
B_OBJECT, RING, BLOCK = P.K_TILE * P.N_TILE * 9 // 16, 4, 8
PASS, FIRST, AGAIN, LAST = range(4)
# The descriptors of the memory tile's channels 1: in and out of the ring, and for
# each block in, and out the first time, again and the last time.
RING_BDS, BLOCK_BDS = (28, 29), ((30, 31, 32, 33), (34, 35, 36, 37))


@iron.jit(aiecc_flags=["--dynamic-objFifos"], source_files=[_KERNEL_SRC])
def encoder(A: InOut, B: In, C: InOut, D: InOut, *, M: CompileTime[int] = 512, layers: CompileTime[int] = P.ALL_LAYERS):
    plan = P.Plan(M)
    m, k, n = P.M_TILE, P.K_TILE, P.N_TILE
    room, tile_rows = plan.room, plan.tile

    A_l2_ty = np.ndarray[(m, k // 8), np.dtype[v8bfp16ebs8]]
    A_l1_ty = np.ndarray[(m // 4, k // 8), np.dtype[v8bfp16ebs8]]
    B_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(2 * m, n), np.dtype[bfloat16]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]
    ring_ty = np.ndarray[(RING * B_OBJECT,), np.dtype[bfloat16]]
    blocks_ty = np.ndarray[(2 * BLOCK * B_OBJECT,), np.dtype[bfloat16]]
    cnt_ty = np.ndarray[(8,), np.dtype[np.int32]]

    def ext(name, args):
        return ExternalFunction(name, source_file=str(_KERNEL_SRC), arg_types=args, object_file_name="gemma2enc.o")
    fns = [ext("enc_plan", [B_ty, np.int32, np.int32, cnt_ty]),
           ext("enc_next", [cnt_ty]),
           ext("enc_vectors", [B_ty]),
           ext("enc_start", [C_l1_ty]),
           ext("enc_product", [A_l1_ty, B_ty, C_l1_ty]),
           ext("enc_rows", [B_ty, C_l1_ty]),
           ext("enc_epilogue", [C_l1_ty])]

    A_l3l2, A_l2l1 = [], []
    for row in range(ROWS):
        f = ObjectFifo(A_l2_ty, name=f"A_L3L2_{row}", depth=4)
        A_l3l2.append(f)
        A_l2l1.append(f.cons().forward(tile=Tile(2 * row, 1), obj_type=A_l1_ty, name=f"A_L2L1_{row}", depth=2))

    # Two cores' C objects meet in a buffer of their memory tile, which the
    # sequence sends on in the shape of the phase (`send`).
    pools, b_pools, flows, dmas, outs, b_ins, b_mem = {}, {}, [], [], {}, [], []
    for col in range(COLS):
        mem, inputs = Tile(col, 1), []
        b_ins.append(Flow(Tile(col, 0), mem, src_channel=1, dst_channel=1, name=f"B_{col}_in"))
        flows.append(b_ins[-1])
        b_mem.append((mem, Buffer(ring_ty, name=f"B_{col}_ring", tile=mem), Buffer(blocks_ty, name=f"B_{col}_blocks", tile=mem),
                      Lock(mem, init=RING), Lock(mem), Lock(mem, init=2 * BLOCK), Lock(mem), Lock(mem)))
        for half in range(2):
            both, locks = Buffer(C_l2_ty, name=f"C_{col}_{half}", tile=mem), []
            for i in range(2):
                row = 2 * half + i
                core = Tile(col, 2 + row)
                tile, free, full = Buffer(C_l1_ty, name=f"C_{row}_{col}_tile", tile=core), Lock(core, init=1), Lock(core)
                pools[row, col] = ObjectFifoPool(C_l1_ty, tile=core, buffers=[tile], produce_lock=free, consume_lock=full,
                                                 manual_drain=True)
                b_tile = [Buffer(B_ty, name=f"B_{row}_{col}_tile{i}", tile=core) for i in range(2)]
                b_free, b_full = Lock(core, init=2), Lock(core)
                b_pools[row, col] = ObjectFifoPool(B_ty, tile=core, depth=2, buffers=b_tile, produce_lock=b_free, consume_lock=b_full,
                                                   manual_fill=True)
                flows.append(Flow(mem, core, src_channel=1, dst_channel=1, name=f"B_{row}_{col}_out"))
                dmas.append(TileDma(core, [
                    DmaChannel(DMAChannelDir.MM2S, 0, [Bd(tile, None, [Acquire(full)], [Release(free)])]),
                    DmaChannel(DMAChannelDir.S2MM, 1, [Bd(b, None, [Acquire(b_free)], [Release(b_full)]) for b in b_tile])]))
                flows.append(Flow(core, mem, src_channel=0, dst_channel=2 + row, name=f"C_{row}_{col}_out"))
                part, free, full = TAP((2 * P.PIECE,), i * P.PIECE, [P.PIECE], [1]), Lock(mem, init=1), Lock(mem)
                inputs.append(DmaChannel(DMAChannelDir.S2MM, 2 + row, [Bd(both, part, [Acquire(free)], [Release(full)])]))
                locks.append((free, full))
            flows.append(Flow(mem, Tile(col, 0), src_channel=4 + half, dst_channel=half, name=f"C_{col}_{half}_out"))
            outs[col, half] = flows[-1], DmaEndpoint(mem, DMAChannelDir.MM2S, 4 + half), both, locks
        dmas.append(TileDma(mem, inputs))

    def make_core(row, col):
        def core_fn(in_a, in_b, out_c, cnt, read_plan, nxt, vectors, start, product, rows, epilogue):
            def each(fifo, count, fn):
                for _ in range_(count):
                    x = fifo.acquire(1)
                    fn(x)
                    fifo.release(1)

            each(in_b, 1, lambda x: read_plan(x, row, col, cnt))
            for _ in range_(cnt[0]):
                nxt(cnt)
                each(in_b, cnt[0], vectors)
                each(in_a, cnt[1], lambda xa: None)
                for _ in range_(cnt[2]):
                    acc = out_c.acquire(1)
                    start(acc)
                    for _ in range_(cnt[3]):
                        each(in_b, cnt[6], lambda wb: None)
                        each(in_b, 1, lambda wb: each(in_a, cnt[4], lambda xa: product(xa, wb, acc)))
                        each(in_b, cnt[7], lambda wb: None)
                    each(in_b, cnt[5], lambda x: rows(x, acc))
                    epilogue(acc)
                    out_c.release(1)
        return core_fn

    workers = [Worker(make_core(row, col), [A_l2l1[row].cons(), b_pools[row, col].cons(), pools[row, col].prod(),
                                            Buffer(cnt_ty, name=f"cnt_{row}_{col}"), *fns], tile=Tile(col, 2 + row), stack_size=0xE00)
               for row in range(ROWS) for col in range(COLS)]

    size = {"a": room * P.ROW + P.OBJECT, "b": plan.b_size, "c": plan.c_size, "d": plan.d_size}
    types = [np.ndarray[(size["a"],), np.dtype[bfloat16]], np.ndarray[(size["b"],), np.dtype[v8bfp16ebs8]],
             *(np.ndarray[(size[name],), np.dtype[bfloat16]] for name in "cd")]

    def sequence(a, b, c, d, A_prods):
        buf = {"a": a, "b": b, "c": c, "d": d}

        # The descriptors of every shape of what the memory tiles send, once: a
        # phase then only queues them, as often as it has objects.
        def descriptor(half, sent):
            return 24 * half + 16 + 2 * sent  # an odd channel's are from 24 on

        for (col, half), (_, end, both, locks) in outs.items():
            for sent, (sizes, strides) in enumerate(SENT):
                end.task(*(Bd(both, TAP((2 * P.PIECE,), i * P.PIECE, sizes, strides), [Acquire(full)], [Release(free)],
                              bd_id=descriptor(half, sent) + i) for i, (free, full) in enumerate(locks)))

        def send(cols, shapes, objects):
            for col in range(cols):
                for half, sent in enumerate(shapes):
                    npu_push_queue(col, 1, DMAChannelDir.MM2S, 4 + half, False, objects - 1, descriptor(half, sent))

        INTO, OUT = DMAChannelDir.S2MM, DMAChannelDir.MM2S

        def b_descriptor(mem, way, bd_id, buffer, at, objects, acquire, release, count=None):
            """Of `objects` B objects from `at` on; the next ones each time if
            there is a `count` of them."""
            step = BdIteration(count, objects * B_OBJECT) if count else None
            tap = TAP((prod(buffer.shape),), at * B_OBJECT, [objects * B_OBJECT], [1])
            DmaEndpoint(mem, way, 1).task(Bd(buffer, tap, [Acquire(*acquire)] if acquire else [], [Release(*release)] if release else [],
                                             bd_id=bd_id, iteration=step))

        for mem, ring, blocks, free, full, room_left, there, sent in b_mem:
            b_descriptor(mem, INTO, RING_BDS[0], ring, 0, 1, (free,), (full,), RING)
            b_descriptor(mem, OUT, RING_BDS[1], ring, 0, 1, (full,), (free,), RING)
            for i, (load, first, again, last) in enumerate(BLOCK_BDS):
                b_descriptor(mem, INTO, load, blocks, i * BLOCK, 1, (room_left,), (there,), BLOCK)
                b_descriptor(mem, OUT, first, blocks, i * BLOCK, 1, (there,), (sent,), BLOCK)
                b_descriptor(mem, OUT, again, blocks, i * BLOCK, BLOCK, None, None)
                b_descriptor(mem, OUT, last, blocks, i * BLOCK, BLOCK, (sent, BLOCK), (room_left, BLOCK))

        def feeds(groups):
            """For each group what it queues for the B objects: column, way,
            descriptor and count. Those that only pass count on over groups."""
            queued, passing, blocks = [[] for _ in groups], {}, 0
            for queue, (*_, (cols, how, objects)) in zip(queued, groups):
                assert objects <= 256  # the runs of a queued descriptor
                if how == FIRST:
                    blocks += 1  # by turns: the one before may still be in use
                bds = BLOCK_BDS[blocks % 2]
                for col in range(cols):
                    if how == PASS:
                        if col in passing and passing[col][0][3] + objects <= 256:
                            for entry in passing[col]:
                                entry[3] += objects
                        else:
                            passing[col] = [[col, way, bd, objects] for way, bd in zip((INTO, OUT), RING_BDS)]
                            queue += passing[col]
                        continue
                    passing.pop(col, None)
                    if how == FIRST:
                        queue.append([col, INTO, bds[0], BLOCK])
                    queue.append([col, OUT, bds[how], BLOCK if how == FIRST else 1])
            return queued

        def feed(queue):
            for col, way, bd, count in queue:
                npu_push_queue(col, 1, way, 1, False, count - 1, bd)

        held = None  # the transfers described but not started, if they wait

        def transfer(move, name, at, sizes, strides, tg, wait):
            task = move(buf[name], tap=TAP((size[name],), at, sizes, strides), group=tg, wait=wait)
            if held is not None:
                start, = (use.owner for use in task.handle.uses)
                start.erase()
                held[wait].append(task)

        def fill(fifo, src, at, sizes, strides, tg):
            transfer(fifo.fill, src, at, sizes, strides, tg, False)

        def drain(col, half, dst, at, sizes, strides, tg):
            transfer(outs[col, half][0].drain, dst, at, sizes, strides, tg, True)

        def junk(col, half, objects, sent, tg):
            drain(col, half, "d", plan.junk, [1, 1, objects, prod(SENT[sent][0])], [0, 0, P.PIECE, 1], tg)

        def object_first(at, tg):
            for col in range(COLS):
                fill(b_ins[col], "c", at, [1, 1, 9, 512], [0, 0, 512, 1], tg)

        # Each phase: its task groups, as functions that move what the last group
        # of the phase before does not write, and the rest if there is any; and the
        # columns that take B objects, how, and how many each.

        def group(early, rest, waits):
            if waits:
                return early, rest

            def both(tg):
                early(tg)
                rest(tg)
            return both, None

        def norm(ph):
            groups = room // 64

            def early(r, tg):
                if r == 0:
                    send(COLS, (GRID, WHOLE), -(-groups // COLS))
                    object_first(ph["first"], tg)

            def rest(r, tg):
                for col in range(COLS):
                    g = r * COLS + col
                    used, g = g < groups, g % groups  # columns without rows left repeat others'
                    fill(b_ins[col], "a", g * 64 * P.ROW, [1, 16, 9, 512], [0, 4 * P.ROW, 512, 1], tg)
                    if used:
                        drain(col, 0, "d", plan.xn + g * 2 * P.PIECE, [1, 1, 32, P.CHUNK], [0, 0, P.SLOT, 1], tg)
                        drain(col, 1, "a", g * 64 * P.ROW, [1, 1, 64, P.H], [0, 0, P.ROW, 1], tg)
                    else:
                        junk(col, 0, 2, GRID, tg)
                        junk(col, 1, 2, WHOLE, tg)

            return [(*group(partial(early, r), partial(rest, r), r == 0), (COLS, PASS, 16 + (r == 0)))
                    for r in range(-(-groups // COLS))]

        def heads_rows(ph):
            g = plan.geometry[ph["full"]]
            first, columns, rows, objects = g.passes[ph["step"]]
            assert columns * rows == objects * P.OBJECT
            unit = 256 if columns % 512 else 512
            shapes = GRID, WHOLE  # half chunks fill less of a slot

            def early(r, tg):
                if r == 0:
                    send(COLS, shapes, plan.groups() * -(-room // (ROWS * m)))
                    object_first(ph["first"], tg)

            def rest(r, tg):
                groups, per_tile = plan.groups(), tile_rows // 32
                for col in range(COLS):
                    # The groups of 32 rows of a tile go to two columns.
                    tile, within = r * ROWS + col // 2, col % 2 * groups
                    at = plan.qs[ph["full"]] + (tile * m + within * 32) * g.row + first
                    fill(b_ins[col], "c", at, [groups, rows, columns // unit, unit], [32 * g.row, g.row, unit, 1], tg)
                    for i in range(groups):  # [2 cores][2 x 16 rows][512 columns]
                        for half in range(2):
                            if within + i >= per_tile:
                                junk(col, half, 2, shapes[half], tg)
                                continue
                            at = plan.heads_rows + ((tile * per_tile + within + i) * 2 * g.slots + (4 * ph["step"] + 2 * half) * 8) * P.SLOT
                            drain(col, half, "d", at, [2, 2, 8, P.SLOT if half else P.CHUNK], [8 * P.SLOT, g.slots * P.SLOT, P.SLOT, 1], tg)

            # The product's last group wrote the rows after the first 512, if there
            # are any. A second pass reads what the first did, not what it wrote.
            taken = plan.groups() * rows * columns // B_OBJECT
            return [(*group(partial(early, r), partial(rest, r), r == 0 and room <= ROWS * m and ph["step"] == 0),
                     (COLS, PASS, taken + (r == 0)))
                    for r in range(-(-room // (ROWS * m)))]

        def product(ph):
            K, ends = ph["K"], ph["ends"]
            g = plan.geometry[ph.get("full", False)]
            width, sets, objects, row_sweeps, _, pair = plan.shape(ph)
            sent = GATED if ends == P.GATED else WHOLE if ph["c"] in ("qs", "o") else GRID
            tiles, k_steps, row_tiles = ph["N"] // n, K // k, room // m
            stay = plan.stay(ph)  # a column's B objects, for its sweeps over the rows
            assert not stay or k_steps == BLOCK and width == COLS and row_sweeps > 1
            own_rows = ends != P.CONTEXT  # the C objects' rows are the encoder's
            if ends in (P.SCORES, P.CONTEXT):
                step = sets if ends == P.SCORES else sets * (1 + pair)
                first_head, heads = ph["head"], ph["heads"]
                sweeps = [(h, rt * ROWS, ct) for h in range(first_head, first_head + heads, step) for ct in range(0, tiles, COLS)
                          for rt in range(row_sweeps)]
            else:
                sweeps = [(0, rt * ROWS * sets, ct) for rt in range(row_sweeps) for ct in range(0, tiles, COLS)]
                if stay:
                    sweeps.sort(key=lambda sweep: sweep[2])

            # What there is before the last group of the phase before: with more
            # than 512 rows, the first of them for a product of several sweeps over
            # the rows; the weights of the first heads; some quarters of the K steps.
            free = row_sweeps > 1 and ends != P.SCORES or ends == P.CONTEXT and len(sweeps) > 1
            ready = 0
            if ph["a"] == "ff" and K == P.FFN:
                ready = 3
            elif ph["a"] == "heads":  # after 1, 2 or 4 sweeps over the heads
                _, side_by_side, *_, two = plan.shape(dict(N=room, ends=P.CONTEXT, full=ph["full"], heads=P.HEADS))
                ready = 4 - side_by_side * (1 + two)

            def grid(at, slots, rows=m, first=0, steps=k_steps, apart=None):
                """Of a matrix in chunks, `slots` a row: `rows` by K steps, or
                those and the same `apart` slots further by turns."""
                at += first * P.SLOT
                if apart is None:
                    return at, [1, steps, rows // 16, P.CHUNK], [0, P.SLOT, slots * P.SLOT, 1]
                return at, [steps, 2, rows // 16, P.CHUNK], [P.SLOT, apart * P.SLOT, slots * P.SLOT, 1]

            def start(tile):
                """The first key for the queries of a tile."""
                return 0 if g.full else plan.starts[tile // COLS]

            def a_tap(h, rt, ct, row, part=None):
                """Of the K steps, all, or the first `ready` quarters, or the rest."""
                first, steps = {None: (0, k_steps), 0: (0, k_steps * ready // 4),
                                1: (k_steps * ready // 4, k_steps * (4 - ready) // 4)}[part]
                if ends == P.SCORES:
                    # Without rows left, others' again: what comes out is not kept.
                    at = plan.heads_rows + min(rt + row, row_tiles - 1) * tile_rows // 16 * g.slots * P.SLOT
                    return grid(at, g.slots, tile_rows, h * g.dim // k,
                                apart=g.dim // k if sets == 2 else None)
                if ends == P.CONTEXT:  # [K steps][16 columns][32 rows]
                    head, tile = h + row // g.head_tiles * sets, row % g.head_tiles
                    column = head * g.kv // P.HEADS * g.dim + tile * m  # of the values
                    at = plan.heads_rows + (column // 256 * g.slots + g.values) * P.SLOT + column % 256 // 16 * P.HALF_SLOT
                    return (at + start(ct) // 32 * 2 * g.slots * P.SLOT, [k_steps, 8, 2, P.CHUNK // 2],
                            [4 * g.slots * P.SLOT, P.HALF_SLOT, 2 * g.slots * P.SLOT, 1])
                here = min(rt + row, row_tiles - 1)
                apart = max(1, min(rt + row + ROWS, row_tiles - 1) - here) if sets == 2 else None
                if ph["a"] == "ff" and K == P.FFN:  # a K step per object, its rows' chunks together
                    at = plan.ff + (here * k_steps + first) * P.PIECE
                    if apart is None:
                        return at, [1, steps, 9, 4 * tile_rows], [0, P.PIECE, 4 * tile_rows, 1]
                    return at, [steps, 2, 9, 4 * tile_rows], [P.PIECE, apart * k_steps * P.PIECE, 4 * tile_rows, 1]
                at, slots = {"xn": (plan.xn, 8), "ff": (plan.ff, 8), "heads": (plan.heads, k_steps)}[ph["a"]]
                return grid(at + here * 8 * slots * P.SLOT, slots, tile_rows, first, steps, None if apart is None else apart * 8 * slots)

            def c_tap(h, rt, half, rows, ct):
                """`rows` row tiles from a half of the core rows' first on, or the
                context of heads and columns of 128 rows."""
                row = 2 * half
                if ends == P.CONTEXT:
                    at = plan.heads + (ct * 8 * P.HEADS * g.dim // k
                                       + ((h + row // g.head_tiles * sets) * g.head_tiles + row % g.head_tiles) * 2) * P.SLOT
                    return "d", at, [2, 8, 2, P.CHUNK], [2 * P.SLOT, P.HEADS * g.dim // k * P.SLOT, P.SLOT, 1]
                rt += row
                if ph["c"] == "o":
                    return "a", rt * m * P.ROW + P.H + ct * n, [1, 1, rows * m, n], [0, 0, P.ROW, 1]
                if ph["c"] == "qs":
                    at = ct * n + (g.kv_at - g.q if ct * n >= g.q else 0)
                    return "c", plan.qs[ph["full"]] + rt * m * g.row + at, [1, 1, rows * m, n], [0, 0, g.row, 1]
                if ends == P.GATED:
                    return ("d", plan.ff + (rt * tiles + ct) * P.PIECE, [1, 1, rows, 8 * P.CHUNK],
                            [0, 0, tiles * P.PIECE, 1])
                at, slots = (plan.ff, 8) if ph["c"] == "ff" else (plan.weights + (h - first_head) * tiles * 2 * P.SLOT, heads * tiles * 2)
                return ("d", at + (rt * 8 * slots + ct * 2) * P.SLOT, [1, rows * 8, 2, P.CHUNK],
                        [0, slots * P.SLOT, P.SLOT, 1])

            # The columns of a sweep: each set has its head, or its rows.
            def columns(h, rt, ct):
                for col in range(sets * width):
                    s = col // width
                    yield (col, h + s, rt, ct + col % width) if ends in (P.SCORES, P.CONTEXT) else (
                        col, h, rt + s * ROWS, ct + col % width)

            def how(rt):
                if not stay:
                    return PASS
                return FIRST if rt == 0 else AGAIN if rt < (row_sweeps - 1) * ROWS else LAST

            def early(h, rt, ct, tg):
                if (h, rt, ct) == sweeps[0]:
                    send(sets * width, (sent, sent), objects)
                if ready:
                    for row in range(ROWS):
                        fill(A_prods[row], "d", *a_tap(h, rt, ct, row, 0), tg)
                for col, _, rows, tile in columns(h, rt, ct):
                    if "b" in ph and how(rt) in (PASS, FIRST):  # the K steps of a column tile follow each other
                        fill(b_ins[col], "b", ph["b"] + tile * n * K // 8, [1, k_steps, 8, n * k // 64],
                             [0, n * k // 8, n * k // 64, 1], tg)
                    if "own" in ph:
                        fill(b_ins[col], "c", ph["own"] + (rows * tiles + tile) * P.PIECE, [ROWS, 4, 9, 512],
                             [tiles * P.PIECE, 4096, 512, 1], tg)

            def rest(h, rt, ct, tg):
                for row in range(ROWS):
                    at, sizes, strides = a_tap(h, rt, ct, row, 1 if ready else None)
                    for first in range(0, sizes[0], 64):  # a descriptor repeats up to 64 times
                        fill(A_prods[row], "d", at + first * strides[0], [min(64, sizes[0] - first), *sizes[1:]], strides, tg)
                for col, head, rows, tile in columns(h, rt, ct):
                    if ends == P.SCORES and how(rt) in (PASS, FIRST):  # the keys of 128 rows
                        at = plan.heads_rows + (start(rows) // n + tile % tiles) * 8 * g.slots * P.SLOT
                        fill(b_ins[col], "d", *grid(at, g.slots, first=g.keys + head * g.kv // P.HEADS * g.dim // k), tg)
                    elif ends == P.CONTEXT:  # the weights of 128 queries
                        at = plan.weights + (tile % tiles * 8 * heads + head - first_head) * k_steps * P.SLOT
                        fill(b_ins[col], "d", *grid(at, heads * k_steps, apart=sets * k_steps if pair else None), tg)
                    for half in range(2):
                        here = max(0, min(2, row_tiles - rows - 2 * half)) if own_rows else 2
                        if tile >= tiles:  # the last sweep has columns to spare
                            here = 0
                        if here:
                            drain(col, half, *c_tap(head, rows, half, here, tile), tg)
                        if here < 2:
                            junk(col, half, 2 - here, sent, tg)

            taken = k_steps * (1 + pair) + (4 * ROWS if "own" in ph else 0)
            return [(*group(partial(early, *s), partial(rest, *s), i == 0 and not free), (sets * width, how(s[1]), taken))
                    for i, s in enumerate(sweeps)]

        def run(phases):
            """A shim tile holds 16 buffer descriptors and a channel's queue four
            tasks: at most two groups are under way. What waits for the last group
            of the phase before is described ahead of its end, as that takes the
            command processor longer than the wait for the data."""
            nonlocal held
            pending = []
            groups = [group for ph in phases if ph["kind"] != P.NOTHING
                      for group in [product, norm, heads_rows][ph["kind"]](ph)]
            for (early, rest, _), queue in zip(groups, feeds(groups)):
                while len(pending) > 1:
                    pending.pop(0).finish()
                tg = TaskGroup()
                feed(queue)
                early(tg)
                if rest:
                    held = [], []
                    rest(tg)
                    while pending:
                        pending.pop(0).finish()
                    for task in held[False] + held[True]:
                        task.start()
                    held = None
                pending.append(tg)
            while pending:
                pending.pop(0).finish()

        tg = TaskGroup()
        feed([[col, way, bd, 1] for col in range(COLS) for way, bd in zip((INTO, OUT), RING_BDS)])
        object_first(plan.rest_plan if layers == P.REST else plan.plan, tg)
        tg.finish()
        if layers != P.REST:
            run(plan.phases[:1])
        # The schedule repeats with the kinds of layers, only what the host
        # writes advances: it stays rolled while IRON builds and verifies it.
        for phases in plan.schedule(range_, layers):
            run(phases)

    rt = Runtime(sequence, types + [[f.prod(tile=Tile(2 * row, 0)) for row, f in enumerate(A_l3l2)]])
    for flow in flows:
        rt.add_flow(flow)
    for dma in dmas:
        rt.add_tile_dma(dma)
    return Program(from_name("npu2", n_cols=None), rt, workers=workers).resolve_program()


def build(out, M):
    iron.set_current_device(from_name("npu2", n_cols=None))
    P.Plan(M).write(os.path.join(out, f"gemma2enc_{M}_plan.txt"))
    parts = {P.ALL_LAYERS: ""}
    if M <= P.MAX_PARTS_ROWS:
        parts |= {P.FIRST_PART: "_first", P.REST: "_rest"}
    for part, suffix in parts.items():
        stem = os.path.join(out, f"gemma2enc_{M}{suffix}")
        encoder.specialize(M=M, layers=part).compile(xclbin_path=stem + ".xclbin", inst_path=stem + ".bin")
        store_compressed(stem + ".bin")
        if M != P.MAX_ROWS:  # the variants differ in their instructions only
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

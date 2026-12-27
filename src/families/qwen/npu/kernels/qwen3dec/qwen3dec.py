import os, shutil, sys
import aie.iron as iron
import numpy as np
from aie.dialects.aie import BdIteration
from aie.dialects._aie_enum_gen import DMAChannelDir
from aie.dialects.aiex import dma_await_task, dma_free_task, dma_start_task, shim_dma_single_bd_task
from aie.iron import (Acquire, Bd, Buffer, DispatchTime, DmaChannel, ExternalFunction, Flow, In, InOut, Kernel, Lock, Program,
                      Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.helpers.taplib import TensorAccessPattern

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
from layout import COLS, ROWS, SETS, RECORD, OBJECT, UNIT, PIECE, ENTRY  # noqa: E402

# Slots of the memory tiles' rings: a record for each core, a unit, a piece from each core.
W_SLOTS, A_SLOTS, Y_SLOTS = 55, 12, 8

i8 = np.dtype[np.int8]


# A bound of the buffers' sizes.
BYTES = 2**31 - 4096

# What the host sets for each pass, in bytes but for the counts. A column's weights are `length` bytes from
# column * `column`, those of the layers in W and those of the head in H, whose product takes its input `rounds` times.
# The rows are `sets` times eight. Its K/V entries are at kv_at + layer * kv_layer +
# column * kv_column, those of the sequences kv_sequence apart: the pass reads `kv_objects` objects of each of
# `sequences` from there on, and writes its rows' own entries, side by side, kv_own after it.
SCALARS = ["layers_column", "layers_length", "head_column", "head_length", "layers",
           "kv_at", "kv_layer", "kv_column", "kv_sequence", "sequences", "kv_objects", "kv_own", "sets", "rounds"]


def design(S, W, H, v):
    lay = L.Layout()
    rec_ty = np.ndarray[(RECORD,), i8]
    obj_ty = np.ndarray[(OBJECT,), i8]
    out_ty = np.ndarray[(PIECE,), i8]
    run = ExternalFunction("dec_run", source_file=os.path.join(HERE, "qwen3dec.cc"),
                           arg_types=[obj_ty] * 2 + [rec_ty] * 2 + [out_ty] * 2 + [np.int32, np.int32],
                           compile_flags=["-fno-strict-aliasing", "-mllvm", "--aie-force-hl-gen"])

    # The kernel moves its rings' buffers itself, by their locks' numbers.
    def body(a, w, y, c, j, run):
        run(*a, *w, *y, c, j)

    S2MM, MM2S = DMAChannelDir.S2MM, DMAChannelDir.MM2S

    def ring(name, tile, ty, n):
        """Two buffers of a core and their (empty, full) locks 2n and 2n + 1."""
        return ([Buffer(ty, name=f"{name}_{i}", tile=tile) for i in range(2)],
                (Lock(tile, 2 * n, init=2, name=f"{name}_empty"), Lock(tile, 2 * n + 1, init=0, name=f"{name}_full")))

    def ring_channel(direction, channel, bufs, locks):
        take, give = locks if direction == S2MM else locks[::-1]
        return DmaChannel(direction, channel, [Bd(b, acquires=[Acquire(take)], releases=[Release(give)]) for b in bufs])

    def slots(buf, tile, offset, size, stride, depth, take, give):
        """One descriptor over `depth` slots of a memory tile's ring."""
        return Bd(buf, tap=TensorAccessPattern((int(np.prod(buf.shape)),), offset, [1, 1, 1, size], [0, 0, 0, 1]),
                  acquires=[Acquire(take)], releases=[Release(give)], iteration=BdIteration(depth, stride))

    w_f, a_f, y_f, workers, dmas, flows = [], [], [], [], [], []
    for c in range(COLS):
        shim, mt = Tile(c, 0), Tile(c, 1)
        cores = [Tile(c, 2 + j) for j in range(ROWS)]
        w_f.append(Flow(shim, mt, src_channel=0, dst_channel=0, name=f"w{c}"))
        a_f.append(Flow(shim, mt, src_channel=1, dst_channel=1, name=f"a{c}"))
        y_f.append(Flow(mt, shim, src_channel=5, dst_channel=0, name=f"y{c}"))
        flows += [w_f[-1], a_f[-1], y_f[-1]]
        # The same activations to every core of the column.
        flows += [Flow(mt, core, src_channel=4, dst_channel=1, name=f"ac{c}_{j}") for j, core in enumerate(cores)]
        wb = Buffer(np.ndarray[(W_SLOTS * ROWS * RECORD,), i8], name=f"wb{c}", tile=mt)
        ab = Buffer(np.ndarray[(A_SLOTS * UNIT,), i8], name=f"ab{c}", tile=mt)
        yb = Buffer(np.ndarray[(Y_SLOTS * ROWS * PIECE,), i8], name=f"yb{c}", tile=mt)

        def pair_of_locks(name, depth):
            return Lock(mt, init=depth, name=f"{name}_empty"), Lock(mt, init=0, name=f"{name}_full")

        al = pair_of_locks(f"abl{c}", A_SLOTS)
        wl = [pair_of_locks(f"wbl{c}_{j}", W_SLOTS) for j in range(ROWS)]
        yl = [pair_of_locks(f"ybl{c}_{j}", Y_SLOTS) for j in range(ROWS)]
        chans = [
            DmaChannel(S2MM, 0, [slots(wb, mt, j * RECORD, RECORD, ROWS * RECORD, W_SLOTS, *wl[j]) for j in range(ROWS)]),
            DmaChannel(S2MM, 1, [slots(ab, mt, 0, UNIT, UNIT, A_SLOTS, *al)]),
            DmaChannel(MM2S, 4, [slots(ab, mt, 0, UNIT, UNIT, A_SLOTS, *al[::-1])]),
            DmaChannel(MM2S, 5, [slots(yb, mt, j * PIECE, PIECE, ROWS * PIECE, Y_SLOTS, *yl[j][::-1]) for j in range(ROWS)]),
        ]
        for j, core in enumerate(cores):
            flows.append(Flow(mt, core, src_channel=j, dst_channel=0, name=f"wc{c}_{j}"))
            flows.append(Flow(core, mt, src_channel=0, dst_channel=2 + j, name=f"yc{c}_{j}"))
            chans.append(DmaChannel(MM2S, j, [slots(wb, mt, j * RECORD, RECORD, ROWS * RECORD, W_SLOTS, *wl[j][::-1])]))
            chans.append(DmaChannel(S2MM, 2 + j, [slots(yb, mt, j * PIECE, PIECE, ROWS * PIECE, Y_SLOTS, *yl[j])]))
            a, a_locks = ring(f"a{c}_{j}", core, obj_ty, 0)
            w, w_locks = ring(f"w{c}_{j}", core, rec_ty, 1)
            y, y_locks = ring(f"y{c}_{j}", core, out_ty, 2)
            dmas.append(TileDma(core, [ring_channel(S2MM, 0, w, w_locks), ring_channel(S2MM, 1, a, a_locks),
                                       ring_channel(MM2S, 0, y, y_locks)]))
            workers.append(Worker(body, [a, w, y, c, j, run], tile=core, stack_size=0x800, data_size=40640))
        dmas.append(TileDma(mt, chans))

    s_ty = w_ty = h_ty = np.ndarray[(BYTES,), i8]

    def sequence(S, W, H, *args):
        *values, wh, ah, yh = args
        d = dict(zip(v, values))

        def s_tap(offset, sizes, strides):
            return TensorAccessPattern((BYTES,), offset, sizes, strides)

        def linear(offset, n):
            """n times 512 bytes."""
            return s_tap(offset, [1, 1, n, 512], [0, 0, 512, 1])

        sets = d["sets"]
        whole = TaskGroup()
        for c in range(COLS):
            for part, weights in (("layers", W), ("head", H)):
                wh[c].fill(weights, tap=TensorAccessPattern((BYTES,), c * d[f"{part}_column"],
                                                      [1, 1, 1, d[f"{part}_length"]], [0, 0, 0, 1]),
                           wait=True, group=whole)

        def task(tap, wait=False):
            """Descriptors of one transfer per column, from the walk of each."""
            name = "y{}_dst" if wait else "a{}_src"
            return [shim_dma_single_bd_task(name.format(c), S.op, tap=tap(c), issue_token=wait) for c in range(COLS)]

        def start(*tasks):
            for t in tasks:
                dma_start_task(*t)

        # A phase's input is ready when the last column has written its part. The
        # controller takes about a microsecond to write a descriptor, so those
        # are ready before that: a phase begins with its queue pushes.
        def activations(at):
            return task(lambda c: linear(at, sets * (COLS * UNIT // 512)))

        def part(at):
            return task(lambda c: linear(at + c * UNIT * sets, sets * (UNIT // 512)), wait=True)

        attn, out, ffn = activations(lay.x_attn), activations(lay.x_out), activations(lay.x_ffn)
        rope = task(lambda c: linear(lay.rope, OBJECT // 512))
        to_attn, to_out, to_ffn = part(lay.x_attn), part(lay.x_out), part(lay.x_ffn)
        # The channels' three pieces follow each other: the down projection's
        # first inputs wait in the memory tiles while the cores compute the rest.
        # One descriptor each, whose iterations are started one at a time.
        channels = COLS * UNIT * sets
        act = task(lambda c: s_tap(lay.act, [3, 1, sets * (COLS * UNIT // 512), 512], [channels, 0, 512, 1]))
        to_act = task(lambda c: s_tap(lay.act + c * UNIT * sets, [3, 1, sets * (UNIT // 512), 512],
                                      [channels, 0, 512, 1]), wait=True)
        start(to_attn)
        first = [ah[c].fill(S, tap=linear(lay.input + c * SETS * OBJECT, sets * (OBJECT // 512)), managed=False)
                 for c in range(COLS)]
        dma_await_task(*to_attn)
        for t in first:
            t.free()
        for l in range_(d["layers"]):
            qkv = lay.qkv + l * lay.qkv_stride
            kv = d["kv_at"] + l * d["kv_layer"]
            start(attn, rope)
            heads_at = [qkv + c * SETS * lay.qkv_set for c in range(COLS)]
            to_qkv = task(lambda c: s_tap(heads_at[c], [1, sets, 32 * ROWS * PIECE // 512, 512],
                                          [0, lay.qkv_set, 512, 1]), wait=True)
            start(to_qkv)
            heads = task(lambda c: linear(heads_at[c], sets * (lay.qkv_set // 512)))
            cache = task(lambda c: s_tap(kv + c * d["kv_column"],
                                         [d["sequences"], d["kv_objects"], OBJECT // 512, 512],
                                         [d["kv_sequence"], OBJECT, 512, 1]))
            to_cache = task(lambda c: s_tap(kv + c * d["kv_column"] + d["kv_own"], [2 * sets, 4, ROWS, PIECE],
                                            [ROWS * ENTRY, PIECE, ENTRY, 1]), wait=True)
            for c in range(COLS):
                dma_await_task(to_qkv[c])
                dma_start_task(heads[c], cache[c])
            start(to_out, to_cache)
            dma_await_task(*to_out)
            start(out, to_ffn)
            dma_await_task(*to_cache)
            dma_free_task(*to_qkv, *heads, *cache, *to_cache)
            dma_await_task(*to_ffn)
            start(ffn)
            for _ in range(3):
                dma_start_task(*to_act, repeat_count=0)
            for _ in range(3):
                dma_await_task(*to_act)
                dma_start_task(*act, repeat_count=0)
            start(to_attn)
            dma_await_task(*to_attn)
        head = task(lambda c: s_tap(lay.x_attn, [d["rounds"], 1, sets * (COLS * UNIT // 512), 512], [0, 0, 512, 1]))
        start(head)
        for t in (attn, out, ffn, act, rope, to_attn, to_out, to_ffn, to_act):
            dma_free_task(*t)
        for c in range(COLS):
            yh[c].drain(S, tap=linear(lay.closing + c * lay.closing_stride, sets * 17), wait=True, group=whole)
        whole.finish()
        dma_free_task(*head)

    rt = Runtime(sequence, [s_ty, w_ty, h_ty, *v.values(), w_f, a_f, y_f])
    for f in flows:
        rt.add_flow(f)
    for d in dmas:
        rt.add_tile_dma(d)
    return Program(from_name("npu2", n_cols=None), rt, workers=workers).resolve_program()


def make():
    ns = dict(design=design, S=None, DispatchTime=DispatchTime, np=np, InOut=InOut, In=In)
    args = ", ".join(f"{n}: DispatchTime[np.int32]" for n in SCALARS)
    exec(f"def qwen3dec(S: InOut, W: In, H: In, *, {args}):\n"
         f"    return design(S, W, H, dict({', '.join(f'{n}={n}' for n in SCALARS)}))", ns)
    return iron.jit(ns["qwen3dec"])


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    iron.set_current_device(from_name("npu2", n_cols=None))
    p = make().specialize()
    p.compile(xclbin_path=os.path.join(out, "qwen3dec.xclbin"))
    lib = p.get_dispatch_lib_path()
    shutil.copyfile(lib, os.path.join(out, "qwen3dec_dispatch" + os.path.splitext(lib)[1]))
    with open(os.path.join(out, "qwen3dec_layout.txt"), "w") as f:
        for k, x in L.Layout().items().items():
            f.write(f"{k} {x}\n")

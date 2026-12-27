"""Phase plan of EmbeddingGemma 2's encoder (gemma2enc.py), shared with the host.

Buffers (bf16 elements unless noted):
  a: the rows M x [x 512 | o 512] (the residual stream, a block's output)
  b: matrix weights, bfp16ebs8 blocks (9 bytes per 8 values), in phase order
  c: what the host writes: the plan and the norm weights, every layer's own
     inputs, the rotary tables, and between those the heads' rows
  d: scratch, in chunks. Apart from c, whose rows without texts then never have
     what is not a number in bf16: a product with no weight for them would pass
     it on.

The products read their activations in bfp16 as chunks of 16 rows x 64 columns
(CHUNK elements), in the order of the matmul: [8][2 halves of the rows] 8 x 8
blocks. A matrix in chunks is a grid of them, SLOT elements each: [rows / 16]
[columns / 64]. The same chunks, of 16 columns, are the weights of a product by
the matrix's transpose.

A layer: queries, keys and values (one product), their norms and rotations into
pieces, the scores of each head as weights e^score (not normalized), these times
the values, over the weights' sums, the output product, the residual and norm;
gate and up (one product), down, the residual; the layer's own inputs times a
gate, their projection, the residual and norm. A norm phase has the weights of the
norm of a block's output and of the one before the next block: folded into the
product they would leave its input's channels so uneven that the largest of eight
takes the others' bits. A layer's output scale folds into the weights of the later
ones.

The scores of queries (rows) with keys (the weights) become the weights of the
context's product, whose rows are the values' columns: so all the heads that share
values take them from the same rows of cores, side by side. The values are half
chunks [32 rows][16 columns], blocks transposed, HALF_SLOT elements each: two
rows of the grid hold the 512 columns of 32 rows.

The rows come in tiles of 128, one per core row. A variant for fewer of them does
not leave cores without work: only the first 64 or 96 of each tile are texts'
rows, the rest of it a gap that no product reads. Only where the rows are inputs
that the scores and the context sum over, as keys and values, do they have none:
their sums, and so a text's result, are the same in every variant.
"""

H, FFN, HEADS = 512, 2048, 4
M_TILE, N_TILE, K_TILE = 128, 128, 64
ROW = 2 * H                        # [x | o]
PIECE = 16384                      # one core's C object
OBJECT = 4608                      # a B object
CHUNK = 576                        # 16 rows x 64 columns in bfp16
SLOT, HALF_SLOT = 1024, 512        # the room for one, and for half of one
LAYERS, PERIOD = 24, 6             # the last layer of a period sees every row
WINDOW = 512                       # the others: the rows so far to either side
# Rows: those of a tile.
VARIANTS = {256: 64, 384: 96, 512: 128, 768: 96, 1024: 128, 1536: 128, 2048: 128, 2560: 128,
            3072: 128, 3584: 128, 4096: 128, 5120: 128, 6144: 128, 7168: 128, 8192: 128}
MAX_ROWS = max(VARIANTS)
# Where the host writes the rows' own inputs and rotations: as for the next of
# these numbers of rows.
LAYOUTS = 2048, 4096, MAX_ROWS
MAX_STARTS = MAX_ROWS // 1024
MAX_GROUPS = MAX_ROWS // 32        # of rows, that the plan has room for
# The most rows with the weights of all wide heads in memory at once: with more, a
# head's context follows its scores.
ALL_HEADS_ROWS = 4096
COLS, ROWS = 8, 4
# Up to so many rows the layers may also come in two dispatches, the first with so
# many of them, so that the host can write the inputs of the rest meanwhile.
MAX_PARTS_ROWS, FIRST_LAYERS = 1024, 3
ALL_LAYERS, FIRST_PART, REST = range(3)

PRODUCT, NORM, HEADS_ROWS, NOTHING = range(4)            # kinds of phases
PLAIN, GATED, SCORES, CONTEXT, OWN_INPUTS = range(5)     # what ends a product


class Geometry:
    """Of a layer's heads, and the rows that its first product writes."""

    def __init__(self, full):
        self.full = full
        self.dim = 512 if full else 256
        self.kv = 1 if full else 2
        self.q = HEADS * self.dim
        self.qkv = self.q + 2 * self.kv * self.dim
        # Rows of [queries | keys | values | rotation], or with the wide heads
        # [queries | rotation | keys | values | rotation], in two passes.
        self.rotation = self.dim          # [cos | sin] of each 128 pairs
        self.row = 4096 if full else 2304
        self.kv_at = self.q + (self.rotation if full else 0)
        # A pass: (first column, columns of a row, rows of a round of 32, its B objects)
        self.passes = [(0, 2560, 36, 20), (2560, 1536, 33, 11)] if full else [(0, 2304, 32, 16)]
        # The grid of the rotated queries and keys, and the values: its columns.
        self.slots = 64 if full else 32
        self.keys, self.values = (48, 56) if full else (16, 24)
        self.head_tiles = self.dim // N_TILE


class Plan:
    def __init__(self, M):
        self.M = M                     # rows of texts
        self.tile = VARIANTS[M]        # of a tile of rows
        self.room = M // self.tile * M_TILE   # rows with the gaps
        # The keys within a narrow head's window of any of the queries that share
        # a sweep of the context, a tile per column of the array: as many for each
        # sweep, from `starts` on.
        queries = COLS * self.tile
        sweeps = -(-M // queries)
        self.band = min(M, queries + WINDOW * min(2, sweeps - 1))
        self.starts = [max(0, min(s * queries - WINDOW, M - self.band)) for s in range(sweeps)]
        assert all(at % N_TILE == 0 for at in self.starts)
        self.b_off = self.c_off = self.d_off = 0
        # The weights come first: every variant shares them.
        self.plan = self._c(OBJECT)
        # Per layer the weights [2][512] of its queries' and keys' norms, and for
        # its three blocks of the norm of the output and of the next one's input.
        self.first_norm = self._c(OBJECT)
        self.vectors = [[self._c(OBJECT) for _ in range(4)] for _ in range(LAYERS)]
        self.geometry = [Geometry(False), Geometry(True)]
        # A layer's own inputs: [row tiles][4 column tiles] in the order of a C object.
        rows = min(r for r in LAYOUTS if self.room <= r)
        self.own = [self._c(rows * H + OBJECT) for _ in range(LAYERS)]
        self.qs = [self._c((rows + 8) * g.row) for g in self.geometry]
        self.rest_plan = self._c(OBJECT)
        room = self.room
        # Two sets of cores take the last sweep over an odd number of them: the
        # second has no rows left and reads a tile past them, which it does not keep.
        more = room + M_TILE
        self.xn = self._d(more * H)
        self.heads_rows = self._d(M // 16 * 64 * SLOT)
        self.together = HEADS if M <= ALL_HEADS_ROWS else 1  # wide heads
        self.weights = self._d(max(HEADS * self.band, self.together * M) // 64 * (room // 16) * SLOT)
        self.heads = self._d(more // 16 * 32 * SLOT)
        self.ff = self._d(more // M_TILE * (2 * FFN // N_TILE) * PIECE)
        self.junk = self._d(4 * PIECE)
        first = dict(kind=NORM, first=self.first_norm, normed=True)
        self.layers = [self._layer(l) for l in range(LAYERS)]
        self.phases = [first] + [ph for layer in self.layers for ph in layer]
        first = 1 + sum(map(len, self.layers[:FIRST_LAYERS]))
        self.part_phases = len(self.phases), first, len(self.phases) - first
        self.b_size, self.c_size, self.d_size = self.b_off, self.c_off, self.d_off

    def _layer(self, l):
        g = self.geometry[l % PERIOD == PERIOD - 1]
        keys = self.M if g.full else self.band
        heads_norm, attn, ffn, own = self.vectors[l]
        step = self.together if g.full else HEADS
        attention = [ph for head in range(0, HEADS, step) for ph in (
            dict(kind=PRODUCT, ends=SCORES, K=g.dim, N=keys, a="queries", c="weights", full=g.full, head=head, heads=step),
            dict(kind=PRODUCT, ends=CONTEXT, K=keys, N=self.room, a="values", c="heads", full=g.full, head=head, heads=step))]
        if g.full:  # as many phases in every variant
            attention += [dict(kind=NOTHING) for _ in range(2 * HEADS - len(attention))]
        return [
            self._gemm(l, "qkv", H, g.qkv, "xn", "qs", full=g.full),
            *(dict(kind=HEADS_ROWS, full=g.full, step=i, first=heads_norm) for i in range(len(g.passes))),
            *attention,
            self._gemm(l, "out", g.q, H, "heads", "o", full=g.full),
            dict(kind=NORM, first=attn, normed=True),
            self._gemm(l, "gate_up", H, 2 * FFN, "xn", "ff", ends=GATED),
            self._gemm(l, "down", FFN, H, "ff", "o"),
            dict(kind=NORM, first=ffn, normed=False),
            self._gemm(l, "own_gate", H, H, "xn", "ff", ends=OWN_INPUTS, own=self.own[l]),
            self._gemm(l, "own_out", H, H, "ff", "o"),
            dict(kind=NORM, first=own, normed=True),
        ]

    def shape(self, ph):
        """Of a product: the columns of the array that share its rows, how many
        such sets are side by side (each a head, or 4 row tiles), the C objects of
        a core, how many of them follow each other in rows and then in columns;
        and whether a column has the weights of two heads by turns."""
        width, tiles = min(ph["N"] // N_TILE, COLS), self.room // M_TILE
        sweeps, column_sweeps = -(-tiles // ROWS), -(-ph["N"] // (N_TILE * COLS))
        if ph["ends"] == CONTEXT:
            sets = min(2, COLS // width)
            pair = not ph["full"]
            return width, sets, ph["heads"] // (sets * (1 + pair)) * column_sweeps, 1, column_sweeps, pair
        if ph["ends"] == SCORES:
            sets = min(2, COLS // width)
            return width, sets, ph["heads"] // sets * sweeps * column_sweeps, sweeps, column_sweeps, False
        sets = min(sweeps, 2) if width <= COLS // 2 else 1
        sweeps = -(-sweeps // sets)
        return width, sets, sweeps * column_sweeps, sweeps, column_sweeps, False

    def stay(self, ph):
        """Whether a product's weights or keys stay in the memory tiles for all its
        sweeps over the rows. It pays where the memory is the limit: for the
        products that write bfloat16 or read most, over at least 2,048 rows."""
        return self.M >= 2048 and (ph.get("what") == "qkv" or ph["ends"] == SCORES and ph["full"])

    def groups(self):
        """The groups of 32 rows, of 512 and their gaps, that a column takes for
        the heads' rows."""
        return -(-ROWS * self.tile // (32 * COLS))

    def schedule(self, loop, part=ALL_LAYERS):
        """The phases of every layer, or of those of a part, in runs of one, or of a period: nothing is
        under way between two runs. `loop(n)` yields its integer or staged
        indices. Only what the host writes advances between layers."""
        def run(layers, count):
            # layers: (first, the next one's index) for each loop around it
            for base, *nexts in zip(*(self.layers[l] for l in layers)):
                ph = dict(base)
                for key in ("b", "first", "own"):
                    if key in base:
                        for index, following in zip(count, nexts):
                            ph[key] = ph[key] + index * (following[key] - base[key])
                yield ph

        if part == FIRST_PART:
            yield [ph for layer in self.layers[:FIRST_LAYERS] for ph in layer]
            return
        at = 0  # the first layer of the periods in the loop
        if part == REST:
            at = PERIOD
            yield [ph for layer in self.layers[FIRST_LAYERS:PERIOD] for ph in layer]
        for period in loop((LAYERS - at) // PERIOD):
            full = run((at + PERIOD - 1, at + 2 * PERIOD - 1), (period,))
            if self.M < 2048:  # where the end of a run costs more than 1%
                yield [ph for layer in range(PERIOD - 1) for ph in run((at, at + PERIOD, at + 1), (period, layer))] + list(full)
                continue
            for layer in loop(PERIOD - 1):
                yield run((at, at + PERIOD, at + 1), (period, layer))
            yield full

    def codes(self):
        """What enc_plan reads: the phases to run and the layer to begin with,
        then a code per phase, first the initial one, then those of the two kinds
        of layers (see enc_next)."""
        out = [len(self.phases), 0]
        for ph in self.phases[:1] + self.layers[0] + self.layers[PERIOD - 1]:
            code = ph["kind"]
            if code == NOTHING:
                out.append(code)
                continue
            if code == PRODUCT:
                width, sets, objects, sweeps, column_sweeps, pair = self.shape(ph)
                assert pair == (ph["ends"] == CONTEXT and not ph["full"]) and ph["K"] % (2 * K_TILE) == 0
                code |= (ph["ends"] << 2 | ph["K"] // (2 * K_TILE) - 1 << 5 | width - 1 << 18 | sets - 1 << 21
                         | sweeps - 1 << 22 | column_sweeps - 1 << 26)
                assert ph["K"] // K_TILE <= 128 and sweeps <= 16 and column_sweeps <= 8
            elif code == NORM:
                code |= ph["normed"] << 2
                objects = -(-self.room // 512)
            else:
                code |= ph["step"] << 2
                objects = -(-self.room // 512) * self.groups()
            assert objects <= 128
            quarters = M_TILE if ph.get("ends") == CONTEXT else self.tile
            code |= objects - 1 << 11 | ph.get("full", False) << 29 | quarters // 32 - 1 << 30
            out.append(code - (code >> 31 << 32))
        return out

    def write(self, path):
        with open(path, "w") as f:
            f.write(f"M {self.M}\ntile {self.tile}\ngroups {MAX_GROUPS}\na_size {self.room * ROW + OBJECT}\nb_size {self.b_size}\nc_size {self.c_size}\nd_size {self.d_size}\n")
            f.write(f"plan {self.plan} {' '.join(map(str, self.codes() + self.starts + [0] * (MAX_STARTS - len(self.starts))))}\n")
            if self.M <= MAX_PARTS_ROWS:
                f.write(f"parts {self.rest_plan} {FIRST_LAYERS} {' '.join(map(str, self.part_phases[1:]))}\n")
            for g, at in zip(self.geometry, self.qs):
                f.write(f"rotation {at} {g.row} {g.rotation} {g.kv_at + 2 * g.kv * g.dim} {g.q if g.full else -1}\n")
            f.write(f"first_norm {self.first_norm}\n")
            for l, layer in enumerate(self.layers):
                f.write(f"layer {l} {' '.join(map(str, self.vectors[l]))} {self.own[l]}\n")
                for ph in layer:
                    if "b" in ph:
                        f.write(f"gemm {l} {ph['what']} {ph['K']} {ph['N']} {ph['b']}\n")

    def _c(self, n):
        at = self.c_off
        self.c_off += (n + 63) // 64 * 64
        return at

    def _d(self, n):
        at = self.d_off
        self.d_off += (n + 63) // 64 * 64
        return at

    def _gemm(self, layer, what, K, N, a, c, ends=PLAIN, **more):
        at = self.b_off
        self.b_off += K * N // 8
        return dict(kind=PRODUCT, ends=ends, K=K, N=N, a=a, c=c, b=at, what=what, **more)

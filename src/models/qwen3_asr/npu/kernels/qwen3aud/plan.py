"""Phase plan of the audio encoder (qwen3aud.py), shared with the host.

Buffers (bf16 elements unless noted):
  a: the rows M x [x 1024 | o 1024] (the residual stream, a block's output),
     then the encoder's output, M x 2048
  b: matrix weights, bfp16ebs8 blocks (9 bytes per 8 values), in phase order;
     a product may have its biases (bf16) as a last K step
  c: what the host writes first (the plan, norm weights and the biases of the
     queries, keys and values), then scratch

The products read their activations in bfp16 as chunks of 16 rows x 64 columns
(CHUNK elements), in the order of the matmul: [8][2 halves of the rows] 8 x 8
blocks:
  xn: [M / 16][16 K steps], one every 1024 elements
  attention: [16 heads][M / 16], one every 1024 elements
  GELU: a C object of 128 rows starts with [8 x 16 rows][its 2 K steps]

A layer runs qkv (one product), its biases into pieces, the attention, its
projection, the residual and layer norm, fc1 (GELU), fc2, and the residual and
norm. Norm biases fold into the biases of the product that follows. After the
layers come the two output projections.

A piece is one core's C object of 16 rows; core q of a column has heads 4 q + j:
their queries, keys and values [3][4 heads], chunks one every 1024 elements, with
the blocks of the values transposed.
"""

H, FFN, HEADS, D, OUT = 1024, 4096, 16, 64, 2048
M_TILE, N_TILE, K_TILE = 128, 128, 64
ROW = 2 * H                        # [x | o]
QKV = 3 * H
PIECE = 16384                      # one core's C object
OBJECT = 4608                      # a B object
CHUNK = 576                        # 16 rows x 64 columns in bfp16
FF_TILES = FFN // N_TILE
LAYERS = 24
VARIANTS = (128, 256, 384, 512, 768, 1024)  # rows, multiples of 128
NARROW = 256                       # up to these rows core rows share activations
MAX_ROWS = VARIANTS[-1]


def program(M):
    """The variant whose program runs the instructions of M rows: the cores read
    what depends on M from the plan, but for how their FIFOs connect."""
    return NARROW if M <= NARROW else MAX_ROWS


def share(M, N):
    """How the four core rows of a column share the product of up to 256 rows:
    (row tiles, column tiles of a K step, cores per tile). The cores of a tile
    split its rows. None: a whole K sweep is one column tile's, and a core row
    has a row tile (the last ones may idle)."""
    if M > NARROW:
        return None
    row_tiles, per_col = M // M_TILE, N // N_TILE // 8
    tiles = next(t for t in (4 // row_tiles, 3 // row_tiles, 2 // row_tiles, 1) if t and per_col % t == 0)
    return row_tiles, tiles, 4 // (row_tiles * tiles)


class Plan:
    def __init__(self, M):
        self.M = M
        self.c_off = 0
        self.b_off = 0
        self.out = MAX_ROWS * ROW
        # What the host writes comes first: every variant shares it.
        self.plan = self._c(OBJECT)
        self.first_norm = self._c(OBJECT)
        # Per layer the biases of its queries, keys and values, the weights of
        # its second norm, and those of the norm after it.
        self.vectors = [[self._c(OBJECT) for _ in range(3)] for _ in range(LAYERS)]
        self.xn = self._c(M // 16 * PIECE)
        self.qs = self._c((M + M_TILE) * QKV)  # cores that share a tile write past it
        self.ff = self._c(-(-M // M_TILE) * FF_TILES * PIECE)
        # The attention output [16 heads][M / 16][1024]; a round drains three
        # junk quarters of its C objects below it, each `oh` before the next.
        self.oh = 16 * M * D
        self.ao = self._c(4 * self.oh) + 3 * self.oh
        self.pieces = self._c(M // 16 * 4 * PIECE)
        self.junk = self._c(4 * PIECE)
        self.phases = [dict(kind="norm", first=self.first_norm)]
        for l in range(LAYERS):
            qkv, norm, next_norm = self.vectors[l]
            self.phases += [
                self._gemm(H, QKV, "xn", "qs", (l, "qkv")),
                dict(kind="qkv", first=qkv),
                dict(kind="attn"),
                self._gemm(H, H, "heads", "o", (l, "out"), bias=True),
                dict(kind="norm", first=norm),
                self._gemm(H, FFN, "xn", "ff", (l, "fc1"), bias=True, activate=True),
                self._gemm(FFN, H, "ff", "o", (l, "fc2"), bias=True),
                dict(kind="norm", first=next_norm),
            ]
        self.tail = [self._gemm(H, H, "xn", "ff", (LAYERS, "proj1"), bias=True, activate=True),
                     self._gemm(H, OUT, "ff", "out", (LAYERS, "proj2"), bias=True)]
        self.phases += self.tail
        self.b_size = self.b_off
        self.c_size = self.c_off
        self.per_layer = 8

    def layer_phases(self, layer):
        """A layer's schedule, with an integer or staged index: only weights
        and biases advance between layers."""
        n = self.per_layer
        for base, following in zip(self.phases[1:1 + n], self.phases[1 + n:1 + 2 * n]):
            ph = dict(base)
            for key in ("b", "first"):
                if key in base:
                    ph[key] = base[key] + layer * (following[key] - base[key])
            yield ph

    def codes(self):
        """What aud_plan reads: a code per phase, first the initial one, then a
        layer's, then the last ones."""
        out = []
        for ph in self.phases[:1 + self.per_layer] + self.tail:
            if ph["kind"] == "gemm":
                per_col = ph["N"] // N_TILE // 8
                rows, tiles, cores = share(self.M, ph["N"]) or (4, 0, 1)
                # Core row q takes column tile q & mask, and of its rows the part
                # (q >> shift) % cores.
                mask, shift = {(1, 4): (3, 0), (1, 3): (3, 0), (1, 2): (1, 1), (1, 1): (0, 0),
                               (2, 2): (1, 0), (2, 1): (0, 0)}.get((rows, tiles), (0, 0))
                out.append(ph["activate"] << 3 | ph["bias"] << 4 | (per_col // tiles if tiles else per_col) << 5
                           | (ph["K"] // K_TILE) << 12 | tiles << 20 | mask << 23 | shift << 25 | (cores >> 1) << 27)
            else:
                out.append({"norm": 1, "qkv": 2, "attn": 3}[ph["kind"]] | ("first" in ph) << 4)
        return out

    def write(self, path):
        with open(path, "w") as f:
            f.write(f"M {self.M}\nprogram {program(self.M)}\na_size {2 * MAX_ROWS * ROW}\nb_size {self.b_size}\nc_size {self.c_size}\nout {self.out}\n")
            f.write(f"plan {self.plan} {' '.join(map(str, self.codes()))}\n")
            for ph in self.phases:
                if ph["kind"] == "gemm":
                    f.write(f"gemm {ph['what'][0]} {ph['what'][1]} {ph['K']} {ph['N']} {ph['bias']:d} {ph['b']}\n")
            f.write(f"first_norm {self.first_norm}\n")
            for l in range(LAYERS):
                f.write(f"vectors {l} {' '.join(map(str, self.vectors[l]))}\n")

    def _c(self, n):
        at = self.c_off
        self.c_off += (n + 63) // 64 * 64
        return at

    def _gemm(self, K, N, a, c, what, bias=False, activate=False):
        at = self.b_off
        self.b_off += (K + bias * K_TILE) * N // 8
        return dict(kind="gemm", K=K, N=N, bias=bias, activate=activate, a=a, c=c, b=at, what=what)

"""Phase plan of the Qwen3 prefill (qwen3pre.py), shared with the host.

Buffers (bf16 elements unless noted):
  a: token records, M x REC: [xn | x | o | pad]
  b: matrix weights, bfp16ebs8 blocks (9 bytes per 8 values), in phase order
  c: scratch: SwiGLU outputs, qkv rows with their RoPE tables, attention
     outputs, and per layer the q/k norm weights and the queries, keys and
     values ("pieces")

The products read their activations in bfp16 as chunks of 16 rows x 64 columns
(CHUNK elements), in the order of the matmul: [8][2 halves of the rows] 8 x 8
blocks. A chunk starts every 1024 elements of a C object as DDR gets it:
  xn: core q < 2 of 16 rows' norms writes 16 chunks, columns 1024 q + 64 i,
      where row i of the records has its xn
  attention: [2 x 16 rows][2 x 64 columns] of a head
  SwiGLU: a C object starts with the eight chunks of its 64 columns

A layer runs qkv (one product), the q/k norms and rotations into pieces, the
attention, o_proj, the residual and norm, gate and up (one product, SwiGLU),
down, and the residual and norm. RMSNorm weights fold into the product that
follows. After the last layer the host reads the K/V cache from the pieces, and
the hidden states x + o from the records.

A piece is one core's C object of 16 rows, 16 chunks of 64 columns; core q of a
column has query heads 4 q + j and K/V heads 2 q + j:
  [4 query heads][2], then [2 K/V heads][keys, values][2]
with the 8 x 8 blocks of the values transposed.
"""

H, I, REC = 2048, 6144, 8192
M_TILE, N_TILE, K_TILE = 128, 128, 64
QKV_ROW = 4608                     # [q 2048 | k 1024 | v 1024 | cos 64 | sin 64 | pad]
PIECE = 16384                      # one core's C object
OBJECT = 4608                      # a B object
CHUNK = 576                        # 16 rows x 64 columns in bfp16
SW_TILES = 96                      # column tiles of the SwiGLU
LAYERS = 28
SWEEP_ROWS = 512                   # of a wide product: 4 core rows' row tiles
VARIANTS = (128, 256, 384, 512, 640, 768, 1024)  # rows, multiples of 128
MAX_ROWS = VARIANTS[-1]


def narrow_tiles(M, N):
    """Column tiles per column and K step of a product of fewer than 512 rows:
    the largest T <= 4 dividing the column's tiles, or 2 when pairs of core
    rows share their column tile (256 rows). None: a whole K sweep is one
    column tile's, and a core row has a row tile (the last ones may idle)."""
    if M > 256:
        return None
    if M == 256:
        return 2
    per_col = N // N_TILE // 8
    return next(t for t in (4, 3, 2, 1) if per_col % t == 0)


class Plan:
    """Qwen3 dense prefill (28 x 2048, 16 q / 8 kv heads of 128, SwiGLU 6144)."""

    def __init__(self, M=512):
        self.M = M
        self.c_off = 0
        self.b_off = 0
        # What the host writes comes first: every variant shares it.
        self.norms = [self._c(OBJECT) for _ in range(LAYERS)]
        self.qs = self._c(MAX_ROWS * QKV_ROW)
        self.sw = self._c(M // M_TILE * SW_TILES * PIECE)
        # The attention output [16 heads][M][128]; a round drains three junk
        # quarters of its C objects below it, each `oh` before the next.
        self.oh = 16 * M * 128
        self.ao = self._c(4 * self.oh) + 3 * self.oh
        self.pieces = []           # per layer
        self.phases = [dict(kind="norm")]
        for l in range(LAYERS):
            self.pieces.append(self._c(M // 16 * 4 * PIECE))
            self.phases += [
                self._gemm(H, 4096, False, "xn", "qs", (l, "qkv")),
                dict(kind="qkv", norm=self.norms[l], piece=self.pieces[l]),
                dict(kind="attn", piece=self.pieces[l]),
                self._gemm(H, H, False, "heads", "o", (l, "attn_out")),
                dict(kind="norm"),
                self._gemm(H, 2 * I, True, "xn", "sw", (l, "gate_up")),
                self._gemm(I, H, False, "sw", "o", (l, "down")),
                dict(kind="norm"),
            ]
        self.phases.pop()  # the host adds the last output
        # K/V objects of the last pieces read past them; idle core rows of
        # narrow products drain here.
        self.junk = self._c(3 * M_TILE * N_TILE)
        self.b_size = self.b_off
        self.c_size = self.c_off
        self.per_layer = 8

    def schedule(self, loop):
        """The phases in runs whose products follow a phase of the same run, so
        that their weights can be on the way before it ends. The run between
        the first and the last repeats, from a layer's q/k norms to the next
        one's product: `loop(n)` yields its integer or staged indices. Only
        weights, norms and pieces advance between layers."""
        n = self.per_layer
        yield self.phases[:2]
        for layer in loop(LAYERS - 1):
            run = []
            for base, following in zip(self.phases[2:2 + n], self.phases[2 + n:2 + 2 * n]):
                run.append(dict(base))
                for key in ("b", "norm", "piece"):
                    if key in base:
                        run[-1][key] = base[key] + layer * (following[key] - base[key])
            yield run
        yield self.phases[2 + n * (LAYERS - 1):]

    def write(self, path):
        """The layout gufo::npu::Qwen3Prefill reads (qwen3pre_<M>_plan.txt):
        key-value lines, then one line per product (layer, name, K, N, B offset
        in bfp16 blocks) and per layer (C offsets of its norm weights and
        pieces). Offsets are bf16 elements unless noted."""
        with open(path, "w") as f:
            f.write(f"M {self.M}\nrec {REC}\nqkv_row {QKV_ROW}\npiece_size {PIECE}\n")
            f.write(f"b_size {self.b_size}\nc_size {self.c_size}\nqs {self.qs}\n")
            for ph in self.phases:
                if ph["kind"] == "gemm":
                    f.write(f"gemm {ph['what'][0]} {ph['what'][1]} {ph['K']} {ph['N']} {ph['b']}\n")
            for l in range(LAYERS):
                f.write(f"layer {l} {self.norms[l]} {self.pieces[l]}\n")

    def codes(self):
        """One code per phase for the core interpreter (see prefill_next)."""
        out = []
        for ph in self.phases:
            if ph["kind"] == "gemm":
                t = narrow_tiles(self.M, ph["N"])
                per_col = ph["N"] // N_TILE // 8
                tiles = per_col // t if t else -(-self.M // SWEEP_ROWS) * per_col
                assert tiles < 128
                out.append(ph["activate"] << 3 | tiles << 5 | (ph["K"] // K_TILE) << 12 | (t or 0) << 20
                           | (self.M == 256) << 23)
            else:
                out.append({"norm": 1, "qkv": 2, "attn": 3}[ph["kind"]])
        return out

    def _c(self, n):
        at = self.c_off
        self.c_off += (n + 63) // 64 * 64
        return at

    def _gemm(self, K, N, activate, a, c, what):
        at = self.b_off
        self.b_off += K * N // 8
        return dict(kind="gemm", K=K, N=N, activate=activate, a=a, c=c, b=at, what=what)

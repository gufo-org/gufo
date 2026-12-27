"""Buffer layouts and transfers of qwen3dec.py: one pass of one or two sets of
up to eight rows through a Qwen3 dense stack (28 layers, hidden 2048, 16 query
and 8 KV heads of 128, SwiGLU 6144) on the whole NPU.

Core n = 4 c + j (column c, slot j) owns hidden columns [64 n, 64 n + 64), the
same columns of the attention output, and FFN channels [64 (32 t + n), ...) for
t < 3. Column c computes query heads 2c and 2c + 1 (slots 0 and 1), key head c
(slot 2) and value head c (slot 3), and attends with them.

Activations are units of 256 columns (a column of cores) for a set, [unit][set]:
nine 128-byte pieces per core, [piece][core][128]. Pieces 0..7 hold codes, int16
[2 groups of 4 columns][8 rows][4 columns]; piece 8 the scales of the core's two
blocks of 32 columns, bf16 [2][8 rows], and at byte 64 its rows' sums of
squares, f32 [8]. That is the order in which a column's outputs arrive, so every
activation transfer is linear. Cores take them in objects of two units: 512
columns of one set, or 256 of both.

A weight chunk is eight output rows of 256 columns: int8 codes [64 groups of 4
columns][4 columns][8 rows], or 3 bits of each, then bf16 scales [8 blocks of 32
columns][8 rows]. A core's chunks for a product are [256 columns][eight rows], a
column's stream interleaves its cores' by RECORD bytes.
"""

COLS, ROWS = 8, 4
H, I, LAYERS, D = 2048, 6144, 28, 128
RECORD = 2048                    # a core's share of a transfer of its weights
UNIT = 4608
OBJECT = 2 * UNIT
SETS = 2                         # of eight rows, at most
PIECE = 128
ENTRY = 2 * D * 2                # one position's k and v, bf16
ENTRIES = OBJECT // ENTRY        # 18 per object

class Layout:
    def __init__(self):
        o = 0

        def take(n):
            nonlocal o
            at = o
            o += (n + 4095) // 4096 * 4096
            return at
        # A column's: [column][set] objects of its cores' residuals, the first
        # closed by the pass's parameters.
        self.input = take(COLS * SETS * OBJECT)
        self.params = self.input + ROWS * 2048
        self.rope = take(OBJECT)
        self.x_attn = take(COLS * SETS * UNIT)
        self.x_out = take(COLS * SETS * UNIT)
        self.x_ffn = take(COLS * SETS * UNIT)
        self.act = take(3 * COLS * SETS * UNIT)
        # Per column its pieces: the best head rows, and the hidden states.
        self.closing_stride = SETS * 17 * ROWS * PIECE
        self.closing = take(COLS * self.closing_stride)
        # Per layer, column and set its q/k/v rows and the norms' weights.
        self.qkv_set = 2 * OBJECT
        self.qkv_stride = COLS * SETS * self.qkv_set
        self.qkv = take(LAYERS * self.qkv_stride)
        self.kv = o              # the host's K/V cache: see qwen3dec.py's SCALARS

    def items(self):
        out = {k: v for k, v in vars(self).items()}
        return out

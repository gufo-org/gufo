#!/usr/bin/env python3
"""Hardware roofline and per-bucket target calculator for Gufo on RDNA 3.5 GPUs.

Pure Python standard-library implementation (no numpy or external packages).
Reads tensor sizes and model geometry directly from GGUF (including split GGUFs)
or safetensors + config.json, computes hardware ceilings from measured RDNA 3.5
peaks (gfx1151 Strix Halo / Gorgon Halo, gfx1150 Strix Point), and optionally
scores current Gufo measurements and per-bucket profile floors.

Usage:
  python3 .agents/skills/roofline/scripts/roofline.py MODEL.gguf \\
      [--device strix-halo|gorgon-halo|strix-point] [--power 120w|85w|141w|boost] \\
      [--from-peak peak.txt] [--bw 240e9] [--flops 48.4e12] \\
      [--ctx 4096,32768,131072] [--concurrency 4,8] \\
      [--draft-depth 3 --acceptance 0.65] \\
      [--current current.json] [--buckets buckets.json] \\
      [--goal decode_4k=70] [--out roofline.json]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import mmap
import os
import re
import struct
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# GGML tensor formats: type_id -> (name, block_elements, block_bytes)
# Matches src/formats/gguf/cpp/gguf_reader.{hpp,cpp} and mmq common headers.
# ---------------------------------------------------------------------------
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

SAFETENSORS_DTYPE_BYTES: dict[str, float] = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
}

# ---------------------------------------------------------------------------
# Measured RDNA 3.5 device presets (calibrated with tools/bench/gfx1151_peak.hip
# and sustained TDP runs). INT8 WMMA peaks at roughly the same rate as FP16 WMMA
# on gfx1151/gfx1150 (~55-59 TOPS vs ~55-58 TFLOPS burst).
# ---------------------------------------------------------------------------
DEVICES: dict[str, dict] = {
    "strix-halo": {
        "name": "RDNA 3.5 Strix Halo (gfx1151, 40 CU / 20 WGP)",
        "arch": "gfx1151",
        "cus": 40,
        "wgps": 20,
        "vgprs_per_simd": 1536,
        "mall_bytes": 32 << 20,
        "bw": 240e9,
        "power_default": "120w",
        "power_modes": {
            "85w": {"label": "85 W sustained", "flops": 43.8e12},
            "120w": {"label": "120 W sustained", "flops": 48.4e12},
            "141w": {"label": "141 W sustained", "flops": 53.0e12},
            "boost": {"label": "boost peak", "flops": 55.1e12},
        },
    },
    "gorgon-halo": {
        "name": "RDNA 3.5 Gorgon Halo (gfx1151, 40 CU / 20 WGP)",
        "arch": "gfx1151",
        "cus": 40,
        "wgps": 20,
        "vgprs_per_simd": 1536,
        "mall_bytes": 32 << 20,
        "bw": 247e9,
        "power_default": "120w",
        "power_modes": {
            "95w": {"label": "95 W sustained", "flops": 39.3e12},
            "120w": {"label": "120 W sustained", "flops": 48.4e12},
            "141w": {"label": "141 W sustained", "flops": 54.0e12},
            "boost": {"label": "boost peak", "flops": 57.6e12},
        },
    },
    "strix-point": {
        "name": "RDNA 3.5 Strix Point (gfx1150, 16 CU / 8 WGP)",
        "arch": "gfx1150",
        "cus": 16,
        "wgps": 8,
        "vgprs_per_simd": 1024,
        "mall_bytes": 16 << 20,
        "bw": 96e9,
        "power_default": "45w",
        "power_modes": {
            "45w": {"label": "45 W sustained", "flops": 18.0e12},
            "boost": {"label": "boost peak", "flops": 23.8e12},
        },
    },
}

# Prior achievable efficiencies on RDNA 3.5 before per-bucket profiling replaces
# them. Prefill fractions are calibrated against the selected sustained power-mode
# WMMA ceiling (e.g. ~48 TFLOPS @ 120 W, where tuned Gufo Q8/Q4 GEMMs reach 60-80%
# in isolation and 45-65% end-to-end).
PRIOR_EFF = {
    "decode_dense": 0.88,
    "decode_moe": 0.78,
    "decode_drafted_dense": 0.68,
    "decode_drafted_moe": 0.55,
    "prefill_dense": 0.58,
    "prefill_moe": 0.45,
    "multi_dense": 0.72,
    "multi_moe": 0.78,
    "multi_drafted_dense": 0.48,
    "multi_drafted_moe": 0.45,
}

PRIOR_STRETCH = {
    "decode_dense": 0.95,
    "decode_moe": 0.88,
    "decode_drafted_dense": 0.80,
    "decode_drafted_moe": 0.70,
    "prefill_dense": 0.75,
    "prefill_moe": 0.62,
    "multi_dense": 0.85,
    "multi_moe": 0.90,
    "multi_drafted_dense": 0.62,
    "multi_drafted_moe": 0.60,
}

# Fixed per-layer dispatch/small-op floor (us) used only for pre-profile decode
# targets on tiny models (never treated as a hardware ceiling).
LAYER_PRIOR_US = 30.0
KV_STREAM_EFF = 0.92
RECOUNT_EFF_THRESHOLD = 0.95

GATHERED_RE = re.compile(
    r"(^|\.)(token_embd|per_layer_token_embd|engram_embd|ngram_embd|ple_embd)\.(weight|scale)$"
)
EXPERT_RE = re.compile(r"_exps\.(weight|scale)$")
SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Pure-stdlib GGUF header reader (with split-GGUF discovery)
# ---------------------------------------------------------------------------
_SCALAR_FMT = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _discover_gguf_shards(path: Path) -> list[Path]:
    match = SPLIT_RE.match(path.name)
    if not match:
        return [path]
    prefix, _, total_s = match.groups()
    total = int(total_s)
    shards = []
    for idx in range(1, total + 1):
        cand = path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if cand.exists():
            shards.append(cand)
    return shards or [path]


def _parse_single_gguf(path: Path) -> tuple[dict, dict[str, tuple[int, list[int], str]]]:
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        if buf[:4] != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        pos = 4
        _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, pos)
        pos += 20

        def read_str() -> str:
            nonlocal pos
            (ln,) = struct.unpack_from("<Q", buf, pos)
            pos += 8
            out = buf[pos : pos + ln].decode("utf-8", "replace")
            pos += ln
            return out

        def skip_val(tag: int) -> None:
            nonlocal pos
            if tag == 8:
                (ln,) = struct.unpack_from("<Q", buf, pos)
                pos += 8 + ln
                return
            if tag == 9:
                atype, nelem = struct.unpack_from("<IQ", buf, pos)
                pos += 12
                if atype in _SCALAR_FMT:
                    pos += _SCALAR_FMT[atype][1] * nelem
                else:
                    for _ in range(nelem):
                        skip_val(atype)
                return
            pos += _SCALAR_FMT[tag][1]

        def read_val(tag: int):
            nonlocal pos
            if tag == 8:
                return read_str()
            if tag == 9:
                atype, nelem = struct.unpack_from("<IQ", buf, pos)
                pos += 12
                if nelem > 2048:
                    # Skip huge vocabulary/token maps without allocating lists.
                    if atype in _SCALAR_FMT:
                        pos += _SCALAR_FMT[atype][1] * nelem
                    else:
                        for _ in range(nelem):
                            skip_val(atype)
                    return f"<array[{nelem}]>"
                return [read_val(atype) for _ in range(nelem)]
            fmt, sz = _SCALAR_FMT[tag]
            (val,) = struct.unpack_from(fmt, buf, pos)
            pos += sz
            return bool(val) if tag == 7 else val

        meta: dict = {}
        for _ in range(n_kv):
            key = read_str()
            (tag,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            if key.startswith("tokenizer."):
                skip_val(tag)
            else:
                meta[key] = read_val(tag)

        tensors: dict[str, tuple[int, list[int], str]] = {}
        for _ in range(n_tensors):
            name = read_str()
            (ndims,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            ne = list(struct.unpack_from(f"<{ndims}Q", buf, pos))
            pos += 8 * ndims
            ttype, _offset = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if ttype not in GGML_TYPES:
                raise ValueError(f"{path}: unsupported GGML tensor type {ttype} on {name}")
            tname, b_elems, b_bytes = GGML_TYPES[ttype]
            numel = math.prod(ne) if ne else 0
            n_bytes = (numel // b_elems) * b_bytes if b_elems > 1 else numel * b_bytes
            tensors[name] = (int(n_bytes), ne, tname)

    return meta, tensors


def load_gguf(path: Path) -> tuple[dict, dict[str, tuple[int, list[int], str]]]:
    shards = _discover_gguf_shards(path)
    meta: dict = {}
    tensors: dict[str, tuple[int, list[int], str]] = {}
    for shard in shards:
        s_meta, s_tensors = _parse_single_gguf(shard)
        if not meta:
            meta = s_meta
        tensors.update(s_tensors)
    return meta, tensors


# ---------------------------------------------------------------------------
# Pure-stdlib safetensors + config.json reader
# ---------------------------------------------------------------------------
def load_safetensors(path: Path) -> tuple[dict, dict[str, tuple[int, list[int], str]]]:
    if path.is_dir():
        st_files = sorted(path.glob("*.safetensors"))
        cfg_path = path / "config.json"
    else:
        st_files = [path]
        cfg_path = path.parent / "config.json"
    if not st_files:
        raise ValueError(f"{path}: no .safetensors files found")

    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tensors: dict[str, tuple[int, list[int], str]] = {}
    for st in st_files:
        with st.open("rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen).decode("utf-8"))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = [int(x) for x in info["shape"]]
            offsets = info.get("data_offsets")
            if offsets:
                n_bytes = int(offsets[1] - offsets[0])
            else:
                bpe = SAFETENSORS_DTYPE_BYTES.get(dtype, 2.0)
                n_bytes = int(math.prod(shape) * bpe)
            tensors[name] = (n_bytes, shape, dtype)

    arch = (cfg.get("model_type") or (cfg.get("architectures") or ["safetensors"])[0]).lower()
    meta: dict = {"general.architecture": arch}
    mapping = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv",
        "head_dim": "attention.key_length",
        "sliding_window": "attention.sliding_window",
        "num_local_experts": "expert_count",
        "num_experts": "expert_count",
        "num_experts_per_tok": "expert_used_count",
        "max_position_embeddings": "context_length",
        "kv_lora_rank": "attention.kv_lora_rank",
    }
    for src_k, dst_k in mapping.items():
        if src_k in cfg and cfg[src_k] is not None:
            meta[f"{arch}.{dst_k}"] = cfg[src_k]
    return meta, tensors


# ---------------------------------------------------------------------------
# Model geometry and byte/FLOP accounting
# ---------------------------------------------------------------------------
def _first_nonzero(val, default: int = 0) -> int:
    if isinstance(val, list):
        for item in val:
            if item:
                return int(item)
        return default
    return int(val) if val is not None else default


def _blk_index(name: str) -> int | None:
    m = re.match(r"^(?:blk|model\.layers|layers)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def extract_model_shape(
    meta: dict,
    tensors: dict[str, tuple[int, list[int], str]],
    chunk_override: int | None = None,
) -> dict:
    arch = str(meta.get("general.architecture", "unknown"))

    def g(key: str, default=None):
        return meta.get(f"{arch}.{key}", default)

    raw_L = int(g("block_count", 0) or 0)
    nextn = int(g("nextn_predict_layers", 0) or 0)
    has_nextn_tensors = any("nextn." in n for n in tensors)
    if nextn > 0:
        L = raw_L - nextn
    elif has_nextn_tensors and raw_L > 1 and any(n.startswith(f"blk.{raw_L - 1}.nextn.") for n in tensors):
        L = raw_L - 1
    else:
        L = raw_L
    if L <= 0:
        blk_ids = [idx for n in tensors if (idx := _blk_index(n)) is not None]
        L = (max(blk_ids) + 1) if blk_ids else 1

    hidden = int(g("embedding_length", 0) or 0)
    heads_raw = g("attention.head_count", 0)
    heads = _first_nonzero(heads_raw, 1)
    kvh_raw = g("attention.head_count_kv", heads)
    if isinstance(kvh_raw, list) and len(kvh_raw) >= L:
        kvh_per_layer = [int(kvh_raw[i]) for i in range(L)]
    else:
        kvh_scalar = _first_nonzero(kvh_raw, heads)
        kvh_per_layer = [kvh_scalar for _ in range(L)]

    hd = int(g("attention.key_length", hidden // max(heads, 1)) or (hidden // max(heads, 1)) or 128)
    vd = int(g("attention.value_length", hd) or hd)
    hd_swa = int(g("attention.key_length_swa", hd) or hd)
    window = int(g("attention.sliding_window", 0) or 0)
    sw_pat = g("attention.sliding_window_pattern")
    if isinstance(sw_pat, list) and len(sw_pat) >= L:
        sliding = {i for i in range(L) if sw_pat[i]}
    elif window > 0 and not g("attention.compress_ratios"):
        # If sliding_window is declared without an explicit pattern, only treat as
        # sliding when no per-layer compress_ratios (sparse indexer) override it.
        sliding = set()
    else:
        sliding = set()

    n_exp = int(g("expert_count", 0) or 0)
    n_used = int(g("expert_used_count", 0) or 0)

    # Identify recurrent (SSM / GDN / shortconv) vs attention layers.
    recurrent_layers: set[int] = set()
    attn_layers: set[int] = set()
    for i in range(L):
        is_ssm = any(
            f"blk.{i}.{s}" in tensors
            for s in ("ssm_a", "ssm_conv1d.weight", "shortconv.conv.weight")
        )
        if is_ssm:
            recurrent_layers.add(i)
            continue
        has_q = any(
            f"blk.{i}.{s}" in tensors or f"model.layers.{i}.{s}" in tensors
            for s in (
                "attn_q.weight",
                "attn_qkv.weight",
                "attn_q_a.weight",
                "self_attn.q_proj.weight",
            )
        )
        if has_q and kvh_per_layer[i] > 0:
            attn_layers.add(i)
    if not attn_layers and not recurrent_layers:
        attn_layers = {i for i in range(L) if kvh_per_layer[i] > 0}

    # Sparse indexer (qwen4exp / deepseek41) and MLA (deepseek)
    compress_ratios = g("attention.compress_ratios") or []
    if not isinstance(compress_ratios, list) or len(compress_ratios) < L:
        compress_ratios = []
    else:
        compress_ratios = [int(compress_ratios[i]) for i in range(L)]

    top_k = int(g("attention.indexer.top_k", 0) or 0)
    idx_heads = int(g("attention.indexer.head_count", 0) or 0)
    idx_dim = int(g("attention.indexer.key_length", 0) or 0)

    mla_kv_lora = int(g("attention.kv_lora_rank", 0) or 0)
    # DeepSeek V4.1 uses single-head compressed KV (head_count_kv=1, key_length=512).
    mla_shared_kv = bool(mla_kv_lora) or (
        arch.startswith("deepseek") and _first_nonzero(kvh_raw, 0) == 1 and hd >= 256
    )

    # Looped transformer blocks (e.g. inkling2_loop: layers [start, end) run loop.count times)
    loop_start = int(g("loop.start", 0) or 0)
    loop_end = int(g("loop.end", 0) or 0)
    loop_count = int(g("loop.count", 1) or 1)
    if loop_count < 1 or loop_end <= loop_start:
        loop_count = 1
        loop_start = loop_end = 0

    def layer_mult(idx: int | None) -> int:
        if idx is not None and loop_count > 1 and loop_start <= idx < loop_end:
            return loop_count
        return 1

    # Recurrent state bytes per step (F32 state read + written once per recurrent layer)
    ssm_inner = int(g("ssm.inner_size", 0) or 0)
    ssm_state = int(g("ssm.state_size", 0) or 0)
    shortconv_l = int(g("shortconv.l_cache", 0) or 0)
    state_bytes_per_layer = 0
    if ssm_inner and ssm_state:
        state_bytes_per_layer = 2 * 4 * ssm_inner * ssm_state
    elif shortconv_l and hidden:
        state_bytes_per_layer = 2 * 2 * shortconv_l * hidden
    state_bytes = sum(state_bytes_per_layer * layer_mult(i) for i in recurrent_layers)

    # PLE / Engram gathered rows per token
    ple_head_sizes = g("ple.head_vocab_sizes")
    gather_rows = len(ple_head_sizes) if isinstance(ple_head_sizes, list) else 0

    # Active weights and matmul params (excluding built-in drafter blocks >= L)
    tied = (
        "output.weight" not in tensors
        and "lm_head.weight" not in tensors
        and "token_embd.weight" in tensors
    )
    weight_read = 0.0
    params = 0.0
    head_bytes = 0.0
    head_params = 0.0
    total_file_bytes = 0
    detail: dict[str, float] = {}
    quant_hist: dict[str, int] = {}

    for name, (nb, shape, tname) in tensors.items():
        total_file_bytes += nb
        blk = _blk_index(name)
        if blk is not None and blk >= L:
            continue  # Exclude built-in MTP / NextN / draft blocks from trunk pass
        if name.startswith("nextn.") or ".nextn." in name:
            continue
        quant_hist[tname] = quant_hist.get(tname, 0) + nb
        numel = math.prod(shape) if shape else 0
        is_scale = name.endswith(".scale")
        mult = layer_mult(blk)

        if GATHERED_RE.search(name):
            # GGUF stores innermost dim first: shape = [dim, vocab]
            vocab_rows = max(shape) if len(shape) > 1 else 1
            if "per_layer" in name or "engram" in name or "ngram" in name or "ple_" in name:
                b = nb / max(vocab_rows, 1) * max(gather_rows, 1) * mult
                kind = "gathered (ple/engram)"
            elif tied and name == "token_embd.weight":
                b = float(nb)
                head_bytes += nb
                head_params += numel
                params += numel
                kind = "embed/head"
            else:
                b = nb / max(vocab_rows, 1)
                kind = "embed/head"
        elif EXPERT_RE.search(name) and n_exp > 0:
            frac = n_used / n_exp
            b = nb * frac * mult
            if not is_scale:
                params += numel * frac * mult
            kind = "experts (active)"
        else:
            b = float(nb) * mult
            if len(shape) > 1 and not is_scale:
                params += numel * mult
            if name in ("output.weight", "lm_head.weight"):
                head_bytes += nb
                head_params += numel
                kind = "embed/head"
            elif ".attn_" in name or ".self_attn." in name or ".indexer." in name:
                kind = "attention"
            elif ".ssm_" in name or ".shortconv." in name:
                kind = "recurrent"
            elif ".hc_" in name or "_hc_" in name:
                kind = "hyperconnections"
            elif ".ffn_" in name or ".mlp." in name:
                kind = "ffn/shared"
            else:
                kind = "other"

        weight_read += b
        detail[kind] = detail.get(kind, 0.0) + b

    chunk = chunk_override or (4096 if n_exp > 0 else 2048)

    eff_layers = sum(layer_mult(i) for i in range(L))
    geo = {
        "arch": arch,
        "layers": L,
        "effective_layers": eff_layers,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "loop_count": loop_count,
        "attn_layers": sorted(attn_layers),
        "recurrent_layers": sorted(recurrent_layers),
        "hidden": hidden,
        "heads": heads,
        "kv_heads_per_layer": kvh_per_layer,
        "head_dim": hd,
        "value_dim": vd,
        "head_dim_swa": hd_swa,
        "sliding_window": window,
        "sliding_layers": sorted(sliding),
        "n_exp": n_exp,
        "n_used": n_used,
        "top_k": top_k,
        "idx_heads": idx_heads,
        "idx_dim": idx_dim,
        "compress_ratios": compress_ratios,
        "mla_shared_kv": mla_shared_kv,
        "mla_kv_lora": mla_kv_lora,
        "state_bytes": state_bytes,
        "chunk": chunk,
        "context_length": int(g("context_length", 0) or 0),
    }
    return {
        "geo": geo,
        "weight_bytes_per_token": weight_read,
        "total_file_bytes": total_file_bytes,
        "head_bytes": head_bytes,
        "head_params": head_params,
        "matmul_params": params,
        "detail": detail,
        "quant_bytes": quant_hist,
    }


def _sparse_ratio(geo: dict, layer: int) -> int:
    ratios = geo["compress_ratios"]
    return ratios[layer] if (geo["top_k"] and ratios and layer < len(ratios)) else 0


def _geo_layer_mult(geo: dict, layer: int) -> int:
    lc = geo.get("loop_count", 1)
    if lc > 1 and geo.get("loop_start", 0) <= layer < geo.get("loop_end", 0):
        return lc
    return 1


def kv_read_bytes(geo: dict, ctx: int) -> float:
    """FP16 K+V (or single compressed latent for MLA) bytes read per decode token."""
    if ctx <= 0:
        return 0.0
    tot = 0.0
    sliding = set(geo["sliding_layers"])
    for i in geo["attn_layers"]:
        mult = _geo_layer_mult(geo, i)
        sl = i in sliding
        hd = geo["head_dim_swa"] if sl else geo["head_dim"]
        vd = hd if sl else geo["value_dim"]
        n = min(ctx, geo["sliding_window"]) if (sl and geo["sliding_window"]) else ctx
        ratio = _sparse_ratio(geo, i)
        if ratio > 0:
            # Indexer compressed keys read across full context (BF16/FP16)
            tot += mult * (ctx / ratio) * geo["idx_dim"] * 2.0
            n = min(n, geo["top_k"])
        kvh = geo["kv_heads_per_layer"][i]
        if geo["mla_shared_kv"]:
            # Single stored latent+rope row per token read once
            kv_width = geo["mla_kv_lora"] + 64 if geo["mla_kv_lora"] else hd
            tot += mult * kvh * kv_width * 2.0 * n
        else:
            tot += mult * kvh * (hd + vd) * 2.0 * n
    return tot


def attn_flops_per_token(geo: dict, prompt_len: int) -> float:
    """Causal prefill attention (+ sparse indexer) FLOPs per prompt token."""
    tot = 0.0
    sliding = set(geo["sliding_layers"])
    for i in geo["attn_layers"]:
        mult = _geo_layer_mult(geo, i)
        sl = i in sliding
        hd = geo["head_dim_swa"] if sl else geo["head_dim"]
        vd = hd if sl else geo["value_dim"]
        avg = min(prompt_len / 2.0, geo["sliding_window"]) if (sl and geo["sliding_window"]) else prompt_len / 2.0
        ratio = _sparse_ratio(geo, i)
        if ratio > 0:
            tot += mult * 2.0 * geo["idx_heads"] * geo["idx_dim"] * (prompt_len / 2.0) / ratio
            avg = min(avg, geo["top_k"])
        tot += mult * 2.0 * geo["heads"] * (hd + vd) * avg
    return tot


def pass_bytes(m: dict, tokens: int = 1, ctx: int = 0, streams: int = 1, shared_experts: bool = False) -> float:
    """DRAM bytes one forward pass reads for `tokens` total positions across `streams`."""
    w = m["weight_bytes_per_token"]
    exp = m["detail"].get("experts (active)", 0.0)
    if exp > 0 and tokens > 1 and not shared_experts:
        n, k = m["geo"]["n_exp"], m["geo"]["n_used"]
        # Expected distinct experts touched across `tokens` independent rows
        expected_distinct = n * (1.0 - (1.0 - k / n) ** tokens)
        w = w - exp + exp * (expected_distinct / k)
    return w + streams * (kv_read_bytes(m["geo"], ctx) + m["geo"]["state_bytes"])


def prefill_flops_per_token(m: dict, prompt_len: int) -> float:
    return 2.0 * max(0.0, m["matmul_params"] - m["head_params"]) + attn_flops_per_token(m["geo"], prompt_len)


def prefill_chunk_weight_bytes_per_token(m: dict, prompt_len: int) -> float:
    c = max(1, min(prompt_len, m["geo"]["chunk"]))
    return (pass_bytes(m, tokens=c) - m["geo"]["state_bytes"]) / c


# ---------------------------------------------------------------------------
# Hardware ceilings, priors, and per-bucket budgets
# ---------------------------------------------------------------------------
def parse_peak_file(path: Path) -> dict[str, float]:
    text = path.read_text()
    out: dict[str, float] = {}
    m_bw = re.search(r"DRAM read\s+([0-9.]+)\s+GB/s", text)
    if m_bw:
        out["bw"] = float(m_bw.group(1)) * 1e9
    m_fp16 = re.search(r"WMMA fp16\s+([0-9.]+)\s+TFLOPS", text)
    if m_fp16:
        out["flops"] = float(m_fp16.group(1)) * 1e12
    return out


def _format_depth(ctx: int) -> str:
    if ctx == 0:
        return "d0"
    if ctx == 1_000_000 or ctx == 1_048_576:
        return "1m"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}k"
    if ctx % 1000 == 0:
        return f"{ctx // 1000}k"
    return str(ctx)


def compute_ceilings(
    m: dict,
    bw: float,
    flops: float,
    ctxs: list[int],
    concurrencies: list[int],
    c_ctx: int,
    draft_depth: int = 0,
    acceptance: float | None = None,
) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    drafted = draft_depth > 0 and acceptance is not None
    t_per_stream = (1.0 + acceptance * draft_depth) if drafted else 1.0
    verify_rows_per_stream = (draft_depth + 1) if drafted else 1

    # Single-user decode across depths
    for ctx in ctxs:
        key = f"decode_{_format_depth(ctx)}"
        pb = pass_bytes(m, tokens=verify_rows_per_stream, ctx=ctx, streams=1)
        ceil = t_per_stream * bw / pb
        rows[key] = {
            "kind": "decode",
            "ctx": ctx,
            "streams": 1,
            "drafted": drafted,
            "tokens_per_step": round(t_per_stream, 3),
            "bytes_per_step": round(pb),
            "ceiling": round(ceil, 2),
        }

    # Prefill across prompt lengths (plus canonical pp2048 if not already listed)
    pp_lengths = sorted(set([2048] + [c for c in ctxs if c > 0]))
    for plen in pp_lengths:
        key = f"prefill_{plen}"
        fl = prefill_flops_per_token(m, plen)
        wb = prefill_chunk_weight_bytes_per_token(m, plen)
        t_compute = fl / flops
        t_bw = wb / bw
        ceil = 1.0 / max(t_compute, t_bw)
        rows[key] = {
            "kind": "prefill",
            "ctx": plen,
            "streams": 1,
            "drafted": False,
            "tokens_per_step": 1.0,
            "flops_per_token": round(fl),
            "weight_bytes_per_token": round(wb),
            "bound": "compute" if t_compute >= t_bw else "bandwidth",
            "ceiling": round(ceil, 2),
        }

    # Multi-user aggregate decode throughput
    for c in concurrencies:
        key = f"c{c}_decode"
        pb = pass_bytes(m, tokens=c * verify_rows_per_stream, ctx=c_ctx, streams=c, shared_experts=False)
        ceil = c * t_per_stream * bw / pb
        entry: dict = {
            "kind": "multi",
            "ctx": c_ctx,
            "streams": c,
            "drafted": drafted,
            "tokens_per_step": round(c * t_per_stream, 3),
            "bytes_per_step": round(pb),
            "ceiling": round(ceil, 2),
        }
        if m["geo"]["n_exp"] > 0:
            pb_shared = pass_bytes(m, tokens=c * verify_rows_per_stream, ctx=c_ctx, streams=c, shared_experts=True)
            entry["shared_expert_bound"] = round(c * t_per_stream * bw / pb_shared, 2)
        rows[key] = entry

    return rows


def prior_efficiency(m: dict, row: dict, table: dict[str, float]) -> float:
    moe = m["geo"]["n_exp"] > 0
    kind = row["kind"]
    drafted = row["drafted"]
    if kind == "prefill":
        return table["prefill_moe" if moe else "prefill_dense"]
    if kind == "multi":
        key = (
            ("multi_drafted_moe" if moe else "multi_drafted_dense")
            if drafted
            else ("multi_moe" if moe else "multi_dense")
        )
        return table[key]
    # Decode: weight portion capped by fixed per-layer prior on tiny models; KV streams at KV_STREAM_EFF
    key = (
        ("decode_drafted_moe" if moe else "decode_drafted_dense")
        if drafted
        else ("decode_moe" if moe else "decode_dense")
    )
    eff = table[key]
    t_ms = row["tokens_per_step"] * 1000.0
    floor_ms = m["geo"].get("effective_layers", m["geo"]["layers"]) * LAYER_PRIOR_US / 1000.0
    eff = min(eff, (t_ms / (t_ms / row["ceiling"] + floor_ms)) / row["ceiling"])
    if row["ctx"] > 0:
        kv = kv_read_bytes(m["geo"], row["ctx"])
        share = kv / row["bytes_per_step"]
        eff = 1.0 / ((1.0 - share) / eff + share / max(KV_STREAM_EFF, eff))
    return eff


def derived_buckets(m: dict, row: dict, bw: float, flops: float) -> dict[str, dict]:
    if row["kind"] == "prefill":
        plen = row["ctx"]
        mm_fl = 2.0 * max(0.0, m["matmul_params"] - m["head_params"])
        at_fl = attn_flops_per_token(m["geo"], plen)
        out = {
            "matmul": {"flops": round(mm_fl), "floor_ms": round(1e3 * mm_fl / flops, 5), "bound": "compute"},
            "attention": {"flops": round(at_fl), "floor_ms": round(1e3 * at_fl / flops, 5), "bound": "compute"},
        }
        extra = 1e3 * (prefill_chunk_weight_bytes_per_token(m, plen) / bw - prefill_flops_per_token(m, plen) / flops)
        if extra > 0:
            out["chunk_weights_beyond_math"] = {
                "floor_ms": round(extra, 5),
                "bound": "bandwidth",
            }
        return out

    detail = dict(m["detail"])
    if detail.get("experts (active)", 0.0) > 0:
        # Infer active expert byte multiplier from row["bytes_per_step"]
        non_exp = m["weight_bytes_per_token"] - detail["experts (active)"]
        kv_state = row["streams"] * (kv_read_bytes(m["geo"], row["ctx"]) + m["geo"]["state_bytes"])
        detail["experts (active)"] = max(0.0, row["bytes_per_step"] - non_exp - kv_state)
    out = {
        k: {"bytes": round(b), "floor_ms": round(1e3 * b / bw, 5), "bound": "bandwidth"}
        for k, b in detail.items()
        if b > 0
    }
    if m["geo"]["state_bytes"] > 0:
        sb = row["streams"] * m["geo"]["state_bytes"]
        out["recurrent_state"] = {"bytes": round(sb), "floor_ms": round(1e3 * sb / bw, 5), "bound": "bandwidth"}
    kv = row["streams"] * kv_read_bytes(m["geo"], row["ctx"])
    if kv > 0:
        out["kv_cache"] = {"bytes": round(kv), "floor_ms": round(1e3 * kv / bw, 5), "bound": "bandwidth"}
    return out


def eval_measured_buckets(spec: dict, bw: float, flops: float) -> tuple[dict[str, dict], float, float, float]:
    """Evaluate user-supplied measured buckets for one metric row.

    Returns (buckets_out, bucket_roof_tps, whole_row_overlap_tps, tokens_per_step).
    """
    tps = float(spec.get("tokens_per_step", 1.0))
    if tps <= 0:
        raise ValueError("tokens_per_step must be positive")
    out: dict[str, dict] = {}
    sum_floor = 0.0
    sum_bw_ms = 0.0
    sum_fl_ms = 0.0
    sum_serial_irr = 0.0

    for name, b in spec.items():
        if name == "tokens_per_step":
            continue
        b_bw = float(b.get("bw", bw))
        b_fl = float(b.get("flops_rate", flops))
        if b_bw <= 0 or b_fl <= 0:
            raise ValueError(f"bucket {name}: bw and flops_rate must be positive")
        t_bw = 1e3 * float(b.get("bytes", 0.0)) / b_bw
        t_fl = 1e3 * float(b.get("flops", 0.0)) / b_fl
        irr = float(b.get("irreducible_ms", 0.0))
        floor_ms = max(t_bw, t_fl) + irr
        budget_ms = floor_ms / 0.9
        bound = "irreducible" if irr > max(t_bw, t_fl) else ("bandwidth" if t_bw >= t_fl else "compute")
        entry = dict(b)
        entry["floor_ms"] = round(floor_ms, 5)
        entry["budget_ms"] = round(budget_ms, 5)
        entry["bound"] = bound
        if "measured_ms" in b and b["measured_ms"] is not None:
            m_ms = float(b["measured_ms"])
            entry["over_budget_ms"] = round(m_ms - budget_ms, 5)
            entry["floor_eff"] = round(floor_ms / m_ms, 3) if m_ms > 0 else None
        out[name] = entry
        sum_floor += floor_ms
        sum_bw_ms += t_bw
        sum_fl_ms += t_fl
        if b.get("serial", True):
            sum_serial_irr += irr

    if sum_floor <= 0:
        raise ValueError("bucket floor sum must be positive")
    bucket_roof_tps = 1e3 * tps / sum_floor
    overlap_floor = max(sum_bw_ms, sum_fl_ms) + sum_serial_irr
    whole_row_tps = 1e3 * tps / overlap_floor if overlap_floor > 0 else bucket_roof_tps
    return out, bucket_roof_tps, whole_row_tps, tps


def match_bucket_spec(metric: str, table: dict) -> dict | None:
    if metric in table:
        return table[metric]
    hits = sorted(
        (
            k
            for k in table
            if fnmatch.fnmatch(metric, k) and (k.startswith("c") or not metric.startswith("c"))
        ),
        key=lambda k: (-len(k), k),
    )
    return table[hits[0]] if hits else None


def load_json_arg(arg: str | None) -> dict:
    if not arg:
        return {}
    p = Path(arg)
    if p.exists():
        return json.loads(p.read_text())
    return json.loads(arg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="Path to GGUF (single or any shard), safetensors file, or model directory")
    ap.add_argument("--device", default="strix-halo", choices=sorted(DEVICES), help="RDNA 3.5 hardware preset")
    ap.add_argument("--power", default=None, help="Power mode key (e.g. 85w, 120w, 141w, boost)")
    ap.add_argument("--from-peak", default=None, help="Read measured DRAM read + WMMA fp16 from gfx1151_peak stdout file")
    ap.add_argument("--bw", type=float, default=None, help="Override DRAM streaming bandwidth (bytes/s)")
    ap.add_argument("--flops", type=float, default=None, help="Override sustained dense FP16 WMMA rate (FLOP/s)")
    ap.add_argument("--ctx", default="4096,32768,131072", help="Comma-separated context depths")
    ap.add_argument("--concurrency", default="4,8", help="Comma-separated multi-user concurrencies")
    ap.add_argument("--c-ctx", type=int, default=2112, help="Mean KV context per stream for multi-user rows (default 2112 = pp2048 + tg128/2)")
    ap.add_argument("--chunk", type=int, default=None, help="Prefill chunk size override")
    ap.add_argument("--draft-depth", type=int, default=0, help="Speculative draft depth (0 = AR)")
    ap.add_argument("--acceptance", type=float, default=None, help="Measured acceptance fraction (accepted / proposed)")
    ap.add_argument("--current", default=None, help="JSON string or file with current Gufo speeds {metric: tok_s}")
    ap.add_argument("--buckets", default=None, help="JSON string or file with measured per-step buckets per metric/glob")
    ap.add_argument("--goal", action="append", default=[], help="Explicit user target METRIC=TOK_S")
    ap.add_argument("--out", default=None, help="Write full JSON report to FILE")
    ap.add_argument("--json", action="store_true", help="Print JSON only to stdout")
    args = ap.parse_args()

    dev = DEVICES[args.device]
    power_key = args.power or dev["power_default"]
    if power_key not in dev["power_modes"]:
        ap.error(f"device {args.device} has no power mode {power_key!r} (valid: {', '.join(dev['power_modes'])})")

    bw = dev["bw"]
    flops = dev["power_modes"][power_key]["flops"]
    power_label = dev["power_modes"][power_key]["label"]

    if args.from_peak:
        parsed = parse_peak_file(Path(args.from_peak))
        bw = parsed.get("bw", bw)
        flops = parsed.get("flops", flops)
        power_label = "measured gfx1151_peak"
    if args.bw is not None:
        bw = args.bw
    if args.flops is not None:
        flops = args.flops
        power_label = "override"

    model_path = Path(args.model)
    if model_path.is_dir() or model_path.suffix == ".safetensors":
        meta, tensors = load_safetensors(model_path)
    else:
        meta, tensors = load_gguf(model_path)

    m = extract_model_shape(meta, tensors, chunk_override=args.chunk)
    ctxs = [int(x.strip()) for x in args.ctx.split(",") if x.strip()]
    concs = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    current = load_json_arg(args.current)
    bucket_table = load_json_arg(args.buckets)
    goals = {}
    for g_spec in args.goal:
        k, v = g_spec.split("=", 1)
        goals[k.strip()] = float(v.strip())

    rows = compute_ceilings(
        m,
        bw=bw,
        flops=flops,
        ctxs=ctxs,
        concurrencies=concs,
        c_ctx=args.c_ctx,
        draft_depth=args.draft_depth,
        acceptance=args.acceptance,
    )

    for metric, row in rows.items():
        spec = match_bucket_spec(metric, bucket_table)
        if spec:
            bk, b_roof, w_roof, tps = eval_measured_buckets(spec, bw, flops)
            row["bucket_source"] = "measured"
            row["tokens_per_step"] = round(tps, 3)
            row["bucket_roof"] = round(b_roof, 2)
            row["whole_row_ceiling"] = round(w_roof, 2)
            row["target"] = round(0.9 * b_roof, 2)
            row["stretch"] = round(b_roof, 2)
            row["buckets"] = bk
        else:
            eff = prior_efficiency(m, row, PRIOR_EFF)
            st = prior_efficiency(m, row, PRIOR_STRETCH)
            row["bucket_source"] = "derived"
            row["prior_eff"] = round(eff, 3)
            row["target"] = round(row["ceiling"] * eff, 2)
            row["stretch"] = round(row["ceiling"] * st, 2)
            row["buckets"] = derived_buckets(m, row, bw, flops)

        if metric in goals:
            row["user_goal"] = goals[metric]
            row["target"] = goals[metric]

        if metric in current and current[metric] is not None:
            cur = float(current[metric])
            ref_roof = row.get("bucket_roof", row["ceiling"])
            row["current"] = round(cur, 2)
            row["current_eff"] = round(cur / ref_roof, 3) if ref_roof > 0 else None
            row["gap_to_target_ms"] = round(1000.0 / cur - 1000.0 / row["target"], 4) if cur > 0 and row["target"] > 0 else None
            row["recount_warning"] = bool(cur / row["ceiling"] > RECOUNT_EFF_THRESHOLD)

    report = {
        "model": str(model_path),
        "device": dev["name"],
        "device_key": args.device,
        "arch": dev["arch"],
        "bw_gb_s": round(bw / 1e9, 2),
        "flops_tflops": round(flops / 1e12, 2),
        "power_mode": power_label,
        "ridge_flops_per_byte": round(flops / bw, 1),
        "geometry": m["geo"],
        "total_file_gib": round(m["total_file_bytes"] / (1 << 30), 3),
        "weight_bytes_per_token": round(m["weight_bytes_per_token"]),
        "head_bytes": round(m["head_bytes"]),
        "bytes_by_kind": {k: round(v) for k, v in sorted(m["detail"].items(), key=lambda kv: -kv[1])},
        "matmul_params_b": round(m["matmul_params"] / 1e9, 3),
        "draft": {"depth": args.draft_depth, "acceptance": args.acceptance},
        "metrics": rows,
    }

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    geo = m["geo"]
    loop_s = f", eff_L={geo['effective_layers']} (loop {geo['loop_start']}..{geo['loop_end']}x{geo['loop_count']})" if geo.get("loop_count", 1) > 1 else ""
    print(f"Model : {model_path.name}  (arch={geo['arch']}, L={geo['layers']}{loop_s}, attn={len(geo['attn_layers'])}, rec={len(geo['recurrent_layers'])}, hidden={geo['hidden']})")
    if geo["n_exp"]:
        print(f"MoE   : {geo['n_used']}/{geo['n_exp']} active experts   prefill chunk={geo['chunk']}")
    print(
        f"Device: {dev['name']}  BW={bw/1e9:.1f} GB/s  WMMA={flops/1e12:.1f} TFLOPS ({power_label})  "
        f"ridge={flops/bw:.0f} FLOPs/B"
    )
    print(
        f"Active: {m['weight_bytes_per_token']/1e9:.3f} GB/tok  "
        f"(params={m['matmul_params']/1e9:.2f} B, total file={m['total_file_bytes']/(1<<30):.2f} GiB)"
    )
    print("  Breakdown: " + "  ".join(f"{k}={v/1e9:.3f} GB" for k, v in sorted(m["detail"].items(), key=lambda kv: -kv[1])))
    if geo["state_bytes"]:
        print(f"  Recurrent state R+W: {geo['state_bytes']/1e6:.1f} MB/step")
    if args.draft_depth and args.acceptance is not None:
        print(f"  Speculative: depth={args.draft_depth}, acceptance={args.acceptance:.3f} ({1 + args.draft_depth * args.acceptance:.2f} tok/step)")
    print()

    hdr = f"{'metric':<16} {'ceiling':>9} {'target':>9} {'stretch':>9} {'current':>9} {'eff':>6} {'gap_ms':>9}  notes"
    print(hdr)
    print("-" * len(hdr))
    for metric, r in rows.items():
        cur_s = f"{r['current']:9.1f}" if "current" in r else f"{'-':>9}"
        eff_s = f"{r['current_eff']:6.2f}" if r.get("current_eff") is not None else f"{'-':>6}"
        gap_s = f"{r['gap_to_target_ms']:+9.3f}" if r.get("gap_to_target_ms") is not None else f"{'-':>9}"
        notes = []
        if r["kind"] == "prefill":
            notes.append(f"{r['bound']} @ {power_label}")
        if r.get("shared_expert_bound"):
            notes.append(f"shared-exp≤{r['shared_expert_bound']:.1f}")
        if r.get("bucket_source") == "measured":
            notes.append(f"bucket_roof={r['bucket_roof']:.1f}, overlap={r['whole_row_ceiling']:.1f}")
        if r.get("recount_warning"):
            notes.append("RECOUNT (>95% naive ceiling!)")
        print(f"{metric:<16} {r['ceiling']:9.1f} {r['target']:9.1f} {r['stretch']:9.1f} {cur_s} {eff_s} {gap_s}  {'; '.join(notes)}")

    # Print ranked over-budget buckets whenever measured buckets were supplied
    ranked_gaps = []
    for metric, r in rows.items():
        if r.get("bucket_source") != "measured":
            continue
        for bname, binfo in r["buckets"].items():
            if binfo.get("over_budget_ms") is not None:
                ranked_gaps.append((binfo["over_budget_ms"], metric, bname, binfo))
    if ranked_gaps:
        print("\n-- measured buckets ranked by ms over budget (floor / 0.9) --")
        print(f"{'metric':<16} {'bucket':<22} {'meas ms':>9} {'floor ms':>9} {'budget':>9} {'over ms':>9} {'eff':>6}  bound")
        for over, metric, bname, binfo in sorted(ranked_gaps, reverse=True):
            eff_s = f"{binfo['floor_eff']:6.2f}" if binfo.get("floor_eff") is not None else f"{'-':>6}"
            print(
                f"{metric:<16} {bname:<22} {binfo['measured_ms']:9.3f} {binfo['floor_ms']:9.3f} "
                f"{binfo['budget_ms']:9.3f} {over:+9.3f} {eff_s}  {binfo['bound']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

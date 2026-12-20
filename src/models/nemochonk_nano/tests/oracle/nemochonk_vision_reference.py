#!/usr/bin/env python3
"""CPU reference for NemoChonk Nano's vision path, from the official checkpoint.

  python3 -I nemochonk_vision_reference.py --weights VISION.safetensors \\
      --image IMAGE --out DIR [--dtype f32|bf16]...

Needs torch, numpy, Pillow and mistral_common[image]==2.0.0rc1 (the version
Mistral's vLLM fork requires; it resizes with cv2.INTER_AREA).

VISION.safetensors holds the checkpoint's vision tensors (vision_encoder.*,
pre_mm_projector_norm, patch_merger, vision_language_adapter) under their
names in consolidated-*.safetensors; --weights may also be the whole
consolidated shard that holds them.

The image is loaded as vLLM's media connector does (Pillow, exif_transpose,
transparency over white), then tokenized and transformed by mistral-common's
ImageEncoder (patch 14, max 1540, spatial merge 2; [IMG]=10, [IMG_BREAK]=12,
[IMG_END]=13). The encoder is a transcription of the fork's pixtral.py
(VisionTransformer, pre_mm_projector_norm, PatchMerger, VisionLanguageAdapter
with tanh GELU, as MistralLarge5ForConditionalGeneration configures it).

Writes to DIR: grid.json (cols, rows, tokens), tokens.i32, pixels.f32 (the
encoder's [3][h][w] input) and embeds-<dtype>.f32 ([cols * rows][3072]) for
each --dtype (bf16 runs the graph in BF16 like vLLM; f32 in FP32).
"""

import argparse
import json
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import (
    ImageConfig,
    ImageEncoder,
    SpecialImageIDs,
)
from PIL import Image, ImageOps

HIDDEN, HEADS, LAYERS, PATCH, MERGE, THETA, EPS = 2048, 16, 30, 14, 2, 10000.0, 1e-5


def load_weights(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    base = 8 + n
    raw = np.memmap(path, np.uint8, "r")
    out = {}
    for name, v in header.items():
        if name == "__metadata__" or not name.startswith(
            (
                "vision_encoder.",
                "pre_mm_projector_norm.",
                "patch_merger.",
                "vision_language_adapter.",
            )
        ):
            continue
        assert v["dtype"] == "BF16", name
        a, b = v["data_offsets"]
        bits = (
            np.frombuffer(raw, np.uint16, (b - a) // 2, base + a).astype(np.uint32)
            << 16
        )
        out[name] = torch.from_numpy(bits.view(np.float32).reshape(v["shape"]).copy())
    return out


def load_image(path):
    """vLLM's ImageMediaIO: Pillow, exif_transpose, convert_image_mode RGB."""
    image = Image.open(path)
    image.load()
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        rgb = Image.new("RGB", image.size, (255, 255, 255))
        rgb.paste(image, mask=image.split()[3])
        return rgb
    return image if image.mode == "RGB" else image.convert("RGB")


def freqs_cis_2d(dim, height, width, theta):
    """precompute_freqs_cis_2d, as the real view [h, w, dim // 2, 2]."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height)
    w = torch.arange(width)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return torch.view_as_real(torch.polar(torch.ones_like(freqs_2d), freqs_2d))


def rms_norm(x, w):
    """vLLM's RMSNorm: FP32 statistics, normed x in the input dtype, times w."""
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)
    return normed * w


def rotate(x, freqs):
    """_apply_rotary_emb_vit_complex on (1, n, heads, dim)."""
    fc = torch.view_as_complex(freqs.contiguous())[None, :, None, :]
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * fc).flatten(3).type_as(x)


def encode(W, image, dtype):
    w = {k: v.to(dtype) for k, v in W.items()}
    _, height, width = image.shape
    rows, cols = height // PATCH, width // PATCH
    # pack_image_patches + forward_packed
    patches = (
        image.reshape(3, rows, PATCH, cols, PATCH)
        .permute(1, 3, 0, 2, 4)
        .reshape(rows * cols, -1)
        .to(dtype)
    )
    conv = w["vision_encoder.patch_conv.weight"]
    x = F.linear(patches, conv.reshape(conv.shape[0], -1))
    x = rms_norm(x.unsqueeze(0), w["vision_encoder.ln_pre.weight"])
    pos = torch.from_numpy(np.indices((rows, cols)).reshape(2, -1).T.copy())
    freqs = freqs_cis_2d(HIDDEN // HEADS, 1540 // PATCH, 1540 // PATCH, THETA)[
        pos[:, 0], pos[:, 1]
    ]
    n = rows * cols
    hd = HIDDEN // HEADS
    for i in range(LAYERS):
        p = f"vision_encoder.transformer.layers.{i}."
        a = rms_norm(x, w[p + "attention_norm.weight"])
        q = F.linear(a, w[p + "attention.wq.weight"]).reshape(1, n, HEADS, hd)
        k = F.linear(a, w[p + "attention.wk.weight"]).reshape(1, n, HEADS, hd)
        v = F.linear(a, w[p + "attention.wv.weight"]).reshape(1, n, HEADS, hd)
        q, k = rotate(q, freqs), rotate(k, freqs)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        o = o.transpose(1, 2).reshape(1, n, HIDDEN)
        h = x + F.linear(o, w[p + "attention.wo.weight"])
        f = rms_norm(h, w[p + "ffn_norm.weight"])
        g = F.linear(f, w[p + "feed_forward.w1.weight"])
        u = F.linear(f, w[p + "feed_forward.w3.weight"])
        act = (F.silu(g.float()) * u.float()).to(dtype)  # SiluAndMul in FP32
        x = h + F.linear(act, w[p + "feed_forward.w2.weight"])
    feats = rms_norm(x.squeeze(0), w["pre_mm_projector_norm.weight"])
    # PatchMerger.forward_packed with _make_merge_indices
    grid = np.arange(n).reshape(rows // MERGE, MERGE, cols // MERGE, MERGE)
    idx = torch.from_numpy(grid.transpose(0, 2, 1, 3).reshape(-1, MERGE * MERGE).copy())
    merged = feats[idx].transpose(1, 2).reshape(idx.shape[0], -1)
    merged = F.linear(merged, w["patch_merger.merging_layer.weight"])
    y = F.gelu(
        F.linear(merged, w["vision_language_adapter.w_in.weight"]), approximate="tanh"
    )
    return F.linear(y, w["vision_language_adapter.w_out.weight"]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", action="append", choices=["f32", "bf16"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    encoder = ImageEncoder(
        ImageConfig(PATCH, 1540, MERGE),
        SpecialImageIDs(img=10, img_break=12, img_end=13),
    )
    enc = encoder(ImageChunk(image=load_image(args.image)))
    tokens = np.asarray(enc.tokens, np.int32)
    pixels = np.ascontiguousarray(enc.image, np.float32)
    rows = int((tokens == 12).sum() + 1)  # one [IMG_BREAK] per row, then [IMG_END]
    cols = int((tokens == 10).sum() // rows)
    grid = {
        "cols": cols,
        "rows": rows,
        "tokens": len(tokens),
        "height": pixels.shape[1],
        "width": pixels.shape[2],
    }
    with open(os.path.join(args.out, "grid.json"), "w") as f:
        json.dump(grid, f)
    tokens.tofile(os.path.join(args.out, "tokens.i32"))
    pixels.tofile(os.path.join(args.out, "pixels.f32"))
    W = load_weights(args.weights)
    torch.set_num_threads(os.cpu_count() or 1)
    for d in args.dtype or ["bf16"]:
        with torch.no_grad():
            e = encode(
                W,
                torch.from_numpy(pixels),
                torch.bfloat16 if d == "bf16" else torch.float32,
            )
        assert e.shape == (cols * rows, 3072), e.shape
        e.numpy().astype(np.float32).tofile(os.path.join(args.out, f"embeds-{d}.f32"))
        print(d, "rows", e.shape[0], "rms", float(e.pow(2).mean().sqrt()))
    print("grid", cols, "x", rows, "tokens", len(tokens))


if __name__ == "__main__":
    main()

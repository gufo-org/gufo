#!/usr/bin/env python3
"""Converts incoai/Inkling-2-Mini-DFlash2 (safetensors) to a BF16 DFlash2 GGUF.

The tensor names and metadata keys are those of llama.cpp's DFlashModel
converter (conversion/qwen.py) and of incoai's published DFlash2 GGUFs; the
tokenizer is copied from the target GGUF. Two keys are Inkling's own:
`dflash.target_layers` keeps the checkpoint's visit indices (5, 23, 41 and 48,
the final norm) as Unsloth's DSpark GGUF does instead of llama.cpp's +1 rule,
and `dflash.selector_softcap_mode` records that the selector soft-caps after
adding the transition score.

Matrices stay BF16, norms and convolution bases F32. Quantize the result with
llama.cpp's `llama-quantize OUT.gguf Inkling-2-Mini-DFlash2-Q4_K_M.gguf
Q4_K_M`, the recipe of incoai's published DFlash2 GGUFs.

Needs numpy and llama.cpp's gguf-py (PYTHONPATH=<llama.cpp>/gguf-py).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

import gguf

ARCH = "dflash"


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise SystemExit(f"{name}: unexpected dtype {info['dtype']}")
        a, b = info["data_offsets"]
        out[name] = (data[a:b].view(np.uint16).reshape(info["shape"]))
    return out


def bf16_to_f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("draft_dir", type=Path)
    ap.add_argument("target_gguf", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    cfg = json.loads((args.draft_dir / "config.json").read_text())
    dc = cfg["dflash_config"]
    t = read_safetensors(args.draft_dir / "model.safetensors")
    target = gguf.GGUFReader(args.target_gguf)

    w = gguf.GGUFWriter(args.output, ARCH)
    w.add_name("Inkling-2-Mini-DFlash2")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_key_length(cfg["head_dim"])
    w.add_value_length(cfg["head_dim"])
    w.add_rope_dimension_count(cfg["head_dim"])
    w.add_rope_freq_base(cfg["rope_parameters"]["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_causal_attention(bool(cfg.get("is_causal", False)))
    w.add_block_size(dc["block_size"])
    w.add_conv_kernel_size(dc["conv_kernel_size"])
    w.add_conv_group_size(dc["conv_group_size"])
    w.add_selector_rank(dc["selector_rank"])
    w.add_selector_top_k(dc["selector_top_k"])
    w.add_final_logit_softcapping(float(dc["final_logit_softcapping"]))
    w.add_string(f"{ARCH}.selector_softcap_mode", dc["selector_softcap_mode"])
    w.add_target_layers(list(dc["target_layer_ids"]))
    w.add_sliding_window(cfg["sliding_window"])
    w.add_sliding_window_pattern(
        [lt == "sliding_attention" for lt in cfg["layer_types"]])

    # The target's tokenizer, as llama.cpp's --target-model-dir copies it.
    for field in target.fields.values():
        name = field.name
        if not name.startswith("tokenizer."):
            continue
        vt = field.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            et = field.types[1]
            if et == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[i]).decode("utf-8", "surrogateescape")
                        for i in field.data]
            else:
                vals = [field.parts[i].tolist()[0] for i in field.data]
            w.add_array(name, vals)
        elif vt == gguf.GGUFValueType.STRING:
            w.add_string(name, bytes(field.parts[field.data[0]]).decode())
        else:
            w.add_key_value(name, field.parts[field.data[0]].tolist()[0], vt)
    if "tokenizer.ggml.mask_token_id" not in target.fields:
        w.add_mask_token_id(dc["mask_token_id"])

    def matrix(name, x):
        w.add_tensor(name, x, raw_dtype=gguf.GGMLQuantizationType.BF16)

    def f32(name, x):
        w.add_tensor(name, np.ascontiguousarray(bf16_to_f32(np.asarray(x))))

    matrix("fc.weight", t["fc.weight"])
    f32("enc.output_norm.weight", t["hidden_norm.weight"])
    f32("output_norm.weight", t["norm.weight"])
    matrix("selector_hidden.weight",
           t["candidate_selector.hidden_projection.weight"])
    matrix("selector_predecessor.weight",
           t["candidate_selector.predecessor_codebook"])
    matrix("selector_successor.weight",
           t["candidate_selector.successor_codebook"])
    for i in range(cfg["num_hidden_layers"]):
        p, b = f"layers.{i}.", f"blk.{i}."
        f32(b + "attn_norm.weight", t[p + "input_layernorm.weight"])
        f32(b + "ffn_norm.weight", t[p + "post_attention_layernorm.weight"])
        f32(b + "attn_q_norm.weight", t[p + "self_attn.q_norm.weight"])
        f32(b + "attn_k_norm.weight", t[p + "self_attn.k_norm.weight"])
        for hf, gg in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                       ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            matrix(b + gg + ".weight", t[p + "self_attn." + hf + ".weight"])
        for hf, gg in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"),
                       ("down_proj", "ffn_down")):
            matrix(b + gg + ".weight", t[p + "mlp." + hf + ".weight"])
        for hf, gg in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
            # base [side][tap][hidden]; projection rows [side][tap][group]
            f32(b + gg + "_base", t[p + hf + ".base_kernel"])
            matrix(b + gg + "_proj.weight", t[p + hf + ".kernel_projection.weight"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

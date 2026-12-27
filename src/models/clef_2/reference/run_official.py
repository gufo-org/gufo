#!/usr/bin/env python3
"""Cloudflare's implementation of Clef-2 on the CPU, for comparisons with Gufo.

  run_official.py CHECKPOINT REQUESTS.json OUT_DIRECTORY
      [--dtype f32|bf16] [--gguf FILE] [--layers]

CHECKPOINT is a snapshot of Cloudflare/clef-2. The weights stay memory-mapped;
a layer's F32 copy lives only while the layer runs. REQUESTS.json is a list of
{"id": ..., "request": {the body of /v1/systemone}}.

--gguf computes with the values of ggml-org's Q8_0 or Q4_K_M GGUF. Gufo's
difference from that run is its arithmetic; that run's difference from one
without --gguf is the quantization.

For each request, ID.json receives the token ids and the answers, and
ID.safetensors the final hidden states (`hidden`) and, with --layers, the
residual after every layer (`layer_NN`).

Needs torch, transformers, safetensors, pillow and gguf.
"""
import argparse
import base64
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LAYER = re.compile(r"(model\.language_model\.layers\.\d+)\.")
EXPERTS = re.compile(r"layers\.(\d+)\.mlp\.experts\.(down|gate_up)_proj$")
Q8_0 = re.compile(
    r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj"
    r"|shared_expert\.\w+_proj|ple\.(key|value)_proj"
    r"|attn_hyper_connection\.(input_mix_weight_(down|up)|block_inject_weight)"
    r"|embed_tokens|lm_head)\.weight$")


def q8_0(tensor):
    """ggml's Q8_0 of every row, back in F32."""
    blocks = tensor.float().reshape(-1, 32)
    scale = blocks.abs().amax(1, keepdim=True) / 127
    scaled = blocks * torch.where(scale > 0, 1 / scale, torch.zeros_like(scale))
    rounded = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    return (rounded * scale.half().float()).reshape(tensor.shape)


class Gguf:
    """Tensors of a GGUF, back in F32."""

    def __init__(self, path):
        import gguf
        self.quants = gguf.quants
        self.tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def tensor(self, name):
        found = self.tensors[name]
        return torch.from_numpy(
            self.quants.dequantize(found.data, found.tensor_type))

    def table_rows(self, name, rows):
        """Rows of the IQ4_NL n-gram table."""
        book = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10,
                             1, 13, 25, 38, 53, 69, 89, 113]).float()
        blocks = np.stack([self.tensors[name].data[r] for r in rows])
        blocks = blocks.reshape(-1, 18)
        scale = torch.from_numpy(
            blocks[:, :2].copy().view(np.float16).astype(np.float32))
        codes = torch.from_numpy(blocks[:, 2:].astype(np.int64))
        values = torch.cat([book[codes & 15], book[codes >> 4]], 1)
        return (scale * values).reshape(len(rows), -1)


class NgramTable(torch.nn.Module):
    """The sharded n-gram table, read row by row."""

    def __init__(self, shards, gguf, dtype):
        super().__init__()
        self.shards, self.gguf, self.dtype = shards, gguf, dtype
        self.starts = torch.tensor([0] + [len(s) for s in shards]).cumsum(0)
        self.weight = torch.empty(0)

    def forward(self, index):
        flat = index.flatten()
        if self.gguf:
            rows = self.gguf.table_rows("per_layer_token_embd.weight",
                                        flat.tolist())
        else:
            shard = torch.searchsorted(self.starts, flat, right=True) - 1
            rows = torch.stack([self.shards[s][i - self.starts[s]]
                                for s, i in zip(shard.tolist(), flat)])
        return rows.view(*index.shape, -1).to(self.dtype)


def load(root, official, dtype, gguf):
    from transformers import Qwen4MoeForConditionalGeneration as Backbone
    config = Backbone.config_class.from_pretrained(root)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Backbone(config)
    index = json.loads(
        (root / "model.safetensors.index.json").read_text())["weight_map"]
    files = {f: safe_open(root / f, "pt") for f in set(index.values())}

    def weight(name):
        experts = EXPERTS.search(name)
        if gguf and experts:
            part = lambda p: gguf.tensor(f"blk.{experts[1]}.ffn_{p}_exps.weight")
            return (part("down") if experts[2] == "down" else
                    torch.cat([part("gate"), part("up")], 1))
        tensor = files[index[name]].get_tensor(name)
        return q8_0(tensor) if gguf and Q8_0.search(name) else tensor

    def put(name, tensor):
        owner, leaf = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        if leaf in module._parameters:
            tensor = torch.nn.Parameter(tensor, requires_grad=False)
            module._parameters[leaf] = tensor
        else:
            module._buffers[leaf] = tensor

    names = [n for n in index if not n.startswith("mtp.")]
    shards = {}
    for name in names:
        if ".shard_" in name:
            shards.setdefault(name.split(".shard_")[0], []).append(name)
    for table, parts in shards.items():
        parts.sort(key=lambda n: int(re.search(r"shard_(\d+)", n)[1]))
        owner, leaf = table.rsplit(".", 1)
        tensors = [files[index[n]].get_tensor(n) for n in parts]
        setattr(model.get_submodule(owner), leaf,
                NgramTable(tensors, gguf, dtype))
    absent = {n for n, t in [*model.named_parameters(), *model.named_buffers()]
              if t.is_meta}
    late = {}
    for name in names:
        if ".shard_" in name:
            continue
        absent.discard(name)
        layer = LAYER.match(name)
        if layer:
            late.setdefault(layer[1], []).append(name)
        else:
            tensor = weight(name)
            put(name, tensor.to(dtype) if tensor.is_floating_point() else tensor)
    for name in absent:  # rotary tables, which are computed
        owner = model.get_submodule(name.rsplit(".", 1)[0])
        vision = config.vision_config
        fresh = (type(owner)(owner.config) if hasattr(owner, "config") else
                 type(owner)(vision.hidden_size // vision.num_heads // 2))
        put(name, dict(fresh.named_buffers())[name.rsplit(".", 1)[1]])
    for layer, parts in late.items():
        def fill(*_, parts=parts):
            for part in parts:
                tensor = weight(part)
                put(part, tensor.to(dtype) if tensor.is_floating_point() else
                    tensor)

        def drop(*_, parts=parts):
            for part in parts:
                put(part, torch.empty(0))
        model.get_submodule(layer).register_forward_pre_hook(fill)
        model.get_submodule(layer).register_forward_hook(drop)

    head = official.JointSchemaHead(
        **json.loads((root / "joint_head_config.json").read_text()))
    head.load_state_dict(load_file(root / "joint_head.safetensors"), strict=True)
    if gguf:
        for name, value in head.named_parameters():
            if value.dim() == 2 and name not in ("type_embedding.weight",
                                                 "residual_scorer.3.weight"):
                value.data = q8_0(value.data)
    return official.ClefModel(model, head.to(dtype)).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("f32", "bf16"), default="f32")
    parser.add_argument("--gguf")
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkpoint))
    import joint_schema_model as official
    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        args.checkpoint, trust_remote_code=True)
    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    clef = load(args.checkpoint, official, dtype,
                Gguf(args.gguf) if args.gguf else None)
    trunk = clef.language_model.model.language_model
    keep = {}
    trunk.register_forward_hook(lambda _, __, out: keep.update(
        hidden=out.last_hidden_state[0].float().contiguous()))
    if args.layers:
        for i, layer in enumerate(trunk.layers):
            layer.register_forward_hook(lambda _, __, out, i=i: keep.update(
                {f"layer_{i:02d}": out[0].float().clone().contiguous()}))
    args.out.mkdir(parents=True, exist_ok=True)
    for entry in json.loads(args.requests.read_text()):
        request = dict(entry["request"])
        if "images" in request:
            request["images"] = [
                Image.open(io.BytesIO(base64.b64decode(
                    url.split(",", 1)[1]))).convert("RGB")
                for url in request["images"]]
        encoded = official.encode_record(processor.tokenizer, request,
                                         processor=processor)
        keep.clear()
        pad = processor.tokenizer.pad_token_id or 0
        logits = clef(official.collate_records([encoded], pad,
                                               torch.device("cpu")))[0]
        answers = {}
        for question, row in zip(encoded.questions, logits):
            p = dict(zip(question.option_ids, row.float().softmax(-1).tolist()))
            answers[question.question_id] = official.systemone_answer(
                request["questions"][question.question_id], p)
        result = {"input_ids": list(encoded.input_ids), "answers": answers}
        (args.out / f"{entry['id']}.json").write_text(json.dumps(result))
        save_file(dict(keep), args.out / f"{entry['id']}.safetensors")
        print(entry["id"], len(encoded.input_ids), "tokens", flush=True)


main()

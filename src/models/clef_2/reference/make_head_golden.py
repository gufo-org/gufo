#!/usr/bin/env python3
"""Logits of the official joint schema head for tests/head_test.cpp's input.

The input is made by a formula in both places, so only the logits are stored.
The head's matrices and the output embeddings take the Q8_0 values of the GGUF.

  make_head_golden.py CHECKPOINT_DIRECTORY > tests/goldens/head.json

CHECKPOINT_DIRECTORY holds joint_schema_model.py, joint_head_config.json,
joint_head.safetensors and the backbone's safetensors of Cloudflare/clef-2.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
import joint_schema_model as official  # noqa: E402

TOKENS = 5000
VOCABULARY = 248320
# Options per question; the first question alone fills the head's scratch.
OPTIONS = [300, 2, 5, 11, 2, 3, 64, 2]


def mix(index):
    value = (index * 2654435761) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 2246822519) & 0xFFFFFFFF
    return value ^ (value >> 13)


def q8_0(tensor):
    """ggml's Q8_0 of every row, back in F32."""
    blocks = tensor.float().reshape(-1, 32)
    scale = blocks.abs().amax(1, keepdim=True) / 127
    inverse = torch.where(scale > 0, 1 / scale, torch.zeros_like(scale))
    scaled = blocks * inverse
    rounded = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    return (rounded * scale.half().float()).reshape(tensor.shape)


def record():
    """Spans of varied length, in order, that also cross the head's slices."""
    ids = tuple(mix(i + 7) % VOCABULARY for i in range(TOKENS))
    position, spans = 100, []
    for i in range(len(OPTIONS) + sum(OPTIONS)):
        length = 1 + mix(i) % 19
        spans.append((position, position + length))
        position += length + mix(i + 1000) % 5
    assert position < TOKENS
    questions = []
    for q, count in enumerate(OPTIONS):
        question, *options = spans[:count + 1]
        del spans[:count + 1]
        questions.append(official.EncodedQuestion(str(q), q % 3, question, tuple(options),
                                                  tuple(map(str, range(count)))))
    return official.EncodedRecord(ids, tuple(questions), "head")


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    head = official.JointSchemaHead(**json.loads((ROOT / "joint_head_config.json").read_text()))
    head.load_state_dict(load_file(ROOT / "joint_head.safetensors"), strict=True)
    head = head.float().eval()
    for name, parameter in head.named_parameters():
        if parameter.dim() == 2 and name not in ("type_embedding.weight", "residual_scorer.3.weight"):
            parameter.data = q8_0(parameter.data)
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]
    embeddings = q8_0(safe_open(ROOT / index, "pt").get_tensor("lm_head.weight"))
    item = torch.arange(TOKENS * 2048, dtype=torch.int64)
    hidden = (mix(item).double() / 2**32 * 8 - 4).float().reshape(1, TOKENS, 2048)
    # Rows differ in size, as those of the backbone do.
    hidden *= 1 + torch.arange(TOKENS).reshape(1, -1, 1) % 7
    encoded = record()
    logits = head(hidden, torch.tensor([encoded.input_ids]), torch.ones(1, TOKENS), [encoded], embeddings)[0]
    json.dump({"logits": [[round(x, 5) for x in row.tolist()] for row in logits]}, sys.stdout)
    print()


main()

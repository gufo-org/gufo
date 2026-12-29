#!/usr/bin/env python3
"""Teacher tensors for MiniMax H3 Ref2VA, from the Diffusers implementation.

Runs the parts of Diffusers' MiniMax-H3 modular pipeline on the released
weights, one stage after another, and writes what each one hands on:

* ``media``: the prepared pictures and sound of every reference,
* ``prompt``: the presentation, its rotary positions, the vision tower's
  outputs and the text encoder's hidden state 50,
* ``visual`` and ``sound``: the VAE posteriors and the normalized latents,
* ``forward``: the packed rows and the transformer's first velocity, which is
  ``velocity_*_release`` in BF16 and ``velocity_*`` with ``--float32``.

``minimax_h3_references_hip_test`` compares the engine with them. Weights are
streamed, so 32 GB of free memory is enough. Needs a ROCm PyTorch, Transformers
and an unpacked Diffusers checkout:

  python tools/h3/h3_reference_golden.py --diffusers ~/src/diffusers \\
      --model-root ~/models/MiniMax-H3 --output golden --frames 22 \\
      --size 512x512 --prompt "..." --reference a.png --reference b.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCHEMA = "gufo.minimax-h3-reference-golden.v1"
DEVICE = "cuda"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--diffusers", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--size", default="512x512")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stages", default="vision,text,visual,sound,refine,forward")
    parser.add_argument(
        "--float32",
        action="store_true",
        help="run the prompt and the transformer in FP32 rather than the "
        "released BF16, to measure how much of a difference is rounding",
    )
    return parser.parse_args()


def import_diffusers(checkout: Path):
    sys.path.insert(0, str(checkout / "src"))
    import httpx
    import huggingface_hub.utils

    # Newer than the pinned hub client; only its error types are named.
    if not hasattr(huggingface_hub.utils, "httpx"):
        huggingface_hub.utils.httpx = httpx
    import diffusers  # noqa: F401

    spec = importlib.util.spec_from_file_location(
        "h3_convert", checkout / "scripts/convert_minimax_h3_to_diffusers.py"
    )
    convert = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert)
    return convert


class Shards:
    """Tensors of a sharded safetensors component by their original names."""

    def __init__(self, directory: Path):
        from safetensors import safe_open

        self.files = {}
        self.where = {}
        for path in sorted(directory.glob("*.safetensors")):
            self.files[path] = safe_open(path, framework="pt", device="cpu")
            for name in self.files[path].keys():
                self.where[name] = path

    def __call__(self, name: str) -> torch.Tensor:
        return self.files[self.where[name]].get_tensor(name)

    def prefixed(self, prefix: str) -> dict[str, torch.Tensor]:
        return {
            name.removeprefix(prefix): self(name)
            for name in self.where
            if name.startswith(prefix)
        }


def chunked_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_
):
    """FP32 scores, softmax and sums, a few hundred queries at a time."""
    assert dropout_p == 0.0
    if key.shape[1] != query.shape[1]:  # grouped keys and values
        groups = query.shape[1] // key.shape[1]
        key, value = (x.repeat_interleave(groups, dim=1) for x in (key, value))
    scale = scale or 1.0 / math.sqrt(query.shape[-1])
    keys, values = key.float().transpose(-1, -2), value.float()
    output = torch.empty_like(query)
    rows = key.shape[-2]
    for start in range(0, query.shape[-2], 1024):
        part = query[..., start : start + 1024, :].float()
        scores = (part @ keys) * scale
        if attn_mask is not None:
            mask = attn_mask[..., start : start + 1024, :rows]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask
        elif is_causal:
            count = part.shape[-2]
            later = torch.arange(rows, device=query.device) > torch.arange(
                start, start + count, device=query.device
            ).unsqueeze(1)
            scores = scores.masked_fill(later, -torch.inf)
        output[..., start : start + 1024, :] = (scores.softmax(-1) @ values).to(
            query.dtype
        )
    return output


class Writer:
    def __init__(self, output: Path):
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.path = output / "metadata.json"
        self.metadata = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"schema": SCHEMA, "files": {}}
        )

    def note(self, name: str, value) -> None:
        self.metadata[name] = value

    def tensor(self, name: str, value) -> None:
        value = torch.as_tensor(np.asarray(value) if isinstance(value, list) else value)
        value = value.detach().cpu().contiguous()
        suffix = {
            torch.float32: "f32",
            torch.float64: "f64",
            torch.bfloat16: "bf16",
            torch.int64: "i32",
            torch.int32: "i32",
            torch.uint8: "u8",
        }[value.dtype]
        if value.dtype == torch.int64:
            value = value.to(torch.int32)
        raw = value.view(torch.uint8) if value.dim() else value
        data = raw.numpy().tobytes()
        (self.output / f"{name}.{suffix}").write_bytes(data)
        self.metadata["files"][f"{name}.{suffix}"] = {
            "shape": list(value.shape),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def save(self) -> None:
        self.path.write_text(json.dumps(self.metadata, indent=1) + "\n")


def run(command: list[str]) -> bytes:
    return subprocess.run(command, check=True, capture_output=True).stdout


def resample(waveform: torch.Tensor, source: int, target: int) -> torch.Tensor:
    """torchaudio.transforms.Resample(source, target), its functional.py."""
    divisor = math.gcd(source, target)
    source, target = source // divisor, target // divisor
    base = min(source, target) * 0.99
    width = math.ceil(6 * source / base)
    index = torch.arange(-width, width + source, dtype=torch.float64)[None, None]
    t = torch.arange(0, -target, -1)[:, None, None] / target + index / source
    t = (t * base).clamp(-6, 6)
    window = torch.cos(t * math.pi / 6 / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernel = (kernel * window * (base / source)).to(torch.float32)
    padded = torch.nn.functional.pad(waveform, (width, width + source))
    output = torch.nn.functional.conv1d(padded[:, None], kernel, stride=source)
    output = output.transpose(1, 2).reshape(waveform.shape[0], -1)
    length = torch.ceil(torch.as_tensor(target * waveform.shape[1] / source)).long()
    return output[..., :length]


def probe(path: Path) -> dict:
    return json.loads(
        run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    )


def decode_sound(path: Path, rate: int, convert: bool, seconds: float) -> torch.Tensor:
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn"]
    command += ["-ac", "2"] + (["-ar", str(rate)] if convert else [])
    data = run(command + ["-t", f"{seconds:.9g}", "-f", "f32le", "pipe:1"])
    pcm = np.frombuffer(data, dtype=np.float32).reshape(-1, 2).T.copy()
    waveform = torch.from_numpy(pcm)
    return waveform if rate == 32000 else resample(waveform, rate, 32000)


def prepare_media(args, writer) -> list:
    """The release's decoding, then Diffusers' own normalization."""
    from diffusers.modular_pipelines.minimax_h3 import references as kinds
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        resolve_canvas_size,
    )

    seconds = args.frames / 24
    prepared, notes = [], []
    for index, path in enumerate(args.reference):
        waveform = None
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            image = Image.open(path).convert("RGB")
            width, height = image.size
            scale = 2048 / min(width, height)
            size = tuple(
                max(32, round(side * scale / 32) * 32) for side in (width, height)
            )
            if image.size != size:
                image = image.resize(size, Image.Resampling.LANCZOS)
            entry = kinds.MiniMaxH3ImageReference(image=image)
            pixels = np.asarray(image)[None]
        else:
            streams = probe(path)["streams"]
            video = next((s for s in streams if s["codec_type"] == "video"), None)
            sound = next((s for s in streams if s["codec_type"] == "audio"), None)
            pixels = None
            if video is not None:
                # MiniMax's release sizes a clip by its display shape.
                across, down = video["width"], video["height"]
                sample = video.get("sample_aspect_ratio", "1:1").split(":")
                if "0" not in sample:
                    across *= int(sample[0]) / int(sample[1])
                height, width = resolve_canvas_size(across, down, 32, 768, 768 * 1344)
                data = run(
                    ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0"]
                    + ["-an", "-vf"]
                    + [f"fps=24,scale={width}:{height}:flags=lanczos,setsar=1"]
                    + ["-frames:v", str(args.frames), "-f", "rawvideo"]
                    + ["-pix_fmt", "rgb24", "pipe:1"]
                )
                pixels = np.frombuffer(data, np.uint8).reshape(-1, height, width, 3)
            if sound is not None:
                rate = 44100 if video is not None else int(sound["sample_rate"])
                waveform = decode_sound(path, rate, video is not None, seconds)
            if video is not None:
                entry = kinds.MiniMaxH3VideoReference(
                    frames=pixels,
                    fps=24.0,
                    audio=waveform,
                    sample_rate=None if waveform is None else 32000,
                )
            else:
                entry = kinds.MiniMaxH3AudioReference(audio=waveform, sample_rate=32000)
        copy = f"reference_{index}{path.suffix}"
        shutil.copyfile(path, args.output / copy)
        note = {"kind": entry.kind, "file": copy}
        if pixels is not None:
            note["frames"], note["height"], note["width"] = pixels.shape[:3]
            writer.tensor(f"pixels_{index}", torch.from_numpy(pixels.copy()))
        if waveform is not None:
            note["samples"] = waveform.shape[1]
            writer.tensor(f"sound_{index}", waveform)
        notes.append(note)
        prepared.append(entry)
    writer.note("references", notes)
    writer.note("prompt", args.prompt)
    writer.note("frames", args.frames)
    writer.note("size", args.size)
    writer.note("seed", args.seed)
    return prepared


@torch.no_grad()
def encode_vision(writer, qwen, config, weights, inputs, ids, dtype) -> None:
    """The tower's rows in prompt order. It attends within one picture."""
    visual = qwen.Qwen3VLVisionModel(config.vision_config).to(dtype)
    visual.load_state_dict(weights.prefixed("model.visual."), strict=True)
    visual.to(DEVICE)
    width = config.text_config.hidden_size
    output = torch.zeros(4, len(ids), width, dtype=dtype, device=DEVICE)
    for kind, name, token in (
        ("image", "pixel_values", config.image_token_id),
        ("video", "pixel_values_videos", config.video_token_id),
    ):
        if name not in inputs:
            continue
        rows, offset = [], 0
        for frames, height, columns in inputs[f"{kind}_grid_thw"].tolist():
            for _ in range(frames):
                begin = time.time()
                patches = inputs[name][offset : offset + height * columns]
                result = visual(
                    patches.to(DEVICE, dtype),
                    grid_thw=torch.tensor([[1, height, columns]], device=DEVICE),
                )
                offset += height * columns
                rows.append(
                    torch.stack([result.pooler_output, *result.deepstack_features])
                )
                torch.cuda.synchronize()
                print(f"{kind} {height}x{columns}: {time.time() - begin:.1f} s")
        output[:, (ids == token).to(DEVICE)] = torch.cat(rows, dim=1)
    pictures = (ids == config.image_token_id) | (ids == config.video_token_id)
    output = output[:, pictures.to(DEVICE)]
    writer.tensor("vision", output[0])
    writer.tensor("deepstack", output[1:])


@torch.no_grad()
def encode_prompt(args, writer, prepared) -> None:
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        MiniMaxH3Ref2VATextEncoderStep as Step,
    )
    from transformers import (
        AutoTokenizer,
        Qwen2VLImageProcessorFast,
        Qwen3VLConfig,
        Qwen3VLModel,
        Qwen3VLVideoProcessor,
    )
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen

    root = args.model_root / "FL2VA"
    processor = types.SimpleNamespace(
        image_processor=Qwen2VLImageProcessorFast(
            **json.loads((root / "processor/preprocessor_config.json").read_text())
        ),
        video_processor=Qwen3VLVideoProcessor(
            **json.loads(
                (root / "processor/video_preprocessor_config.json").read_text()
            )
        ),
    )
    step = Step()
    vision_inputs, images, videos, times = step._gather_vision_features(
        processor, prepared, 24.0
    )
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    ids, tags = Step._build_presentation(
        tokenizer, args.prompt, prepared, images, videos, times
    )
    writer.tensor("ids", torch.tensor(ids))
    writer.tensor("tags", torch.tensor(tags, dtype=torch.uint8))

    config = Qwen3VLConfig.from_pretrained(root / "text_encoder")
    config._attn_implementation = "sdpa"
    config.text_config._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3VLModel(config)
    weights = Shards(root / "text_encoder")
    ids = torch.tensor([ids])
    kinds = torch.zeros_like(ids)
    kinds[ids == config.image_token_id] = 1
    kinds[ids == config.video_token_id] = 2
    positions, _ = model.get_rope_index(
        ids,
        kinds,
        image_grid_thw=vision_inputs.get("image_grid_thw"),
        video_grid_thw=vision_inputs.get("video_grid_thw"),
        attention_mask=torch.ones_like(ids),
    )
    writer.tensor("positions", positions[:, 0].T)

    dtype = torch.float32 if args.float32 else torch.bfloat16
    mask = kinds[0] != 0
    if mask.any() and "vision" in args.stages.split(","):
        encode_vision(writer, qwen, config, weights, vision_inputs, ids[0], dtype)
        writer.save()
    if "text" not in args.stages.split(","):
        return
    table = weights("model.language_model.embed_tokens.weight")
    hidden = table[ids[0]].to(DEVICE, dtype)[None]
    del table
    deepstack = torch.zeros(3, *hidden.shape[1:], dtype=hidden.dtype, device=DEVICE)
    if mask.any():
        rows = mask.to(DEVICE)
        hidden[0, rows] = read(writer, "vision").to(DEVICE)
        deepstack[:, rows] = read(writer, "deepstack").to(DEVICE)

    rotary = qwen.Qwen3VLTextRotaryEmbedding(config.text_config).to(DEVICE)
    embeddings = rotary(hidden, positions.to(DEVICE))
    with torch.device(DEVICE):
        layer = qwen.Qwen3VLTextDecoderLayer(config.text_config, 0).to(dtype)
    begin = time.time()
    for index in range(50):
        layer.load_state_dict(
            weights.prefixed(f"model.language_model.layers.{index}."), strict=True
        )
        hidden = layer(hidden, position_embeddings=embeddings, attention_mask=None)
        if index < 3:
            hidden = hidden + deepstack[index][None]
    print(f"text {time.time() - begin:.1f} s, {ids.shape[1]} tokens")
    writer.tensor("embedding", hidden[0])


def layered_conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """A 3-D convolution as the sum of a 2-D one per temporal tap.

    ROCm has no fast 3-D kernel for some GPUs: one clip then takes hours.
    """
    stride = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
    assert x.shape[0] == 1 and groups == 1
    assert padding in (0, (0, 0, 0)) and dilation in (1, (1, 1, 1))
    taps = weight.shape[2]
    frames = (x.shape[2] - taps) // stride[0] + 1
    total = None
    for tap in range(taps):
        seen = x[0, :, tap : tap + (frames - 1) * stride[0] + 1 : stride[0]]
        part = torch.nn.functional.conv2d(
            seen.transpose(0, 1), weight[:, :, tap], stride=stride[1:]
        )
        total = part if total is None else total.add_(part)
    if bias is not None:
        total += bias[:, None, None]
    return total.transpose(0, 1)[None]


@torch.no_grad()
def encode_visual(args, writer, prepared, convert) -> None:
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    root = args.model_root / "FL2VA/video_vae"
    released = json.loads((root / "config.json").read_text())
    config = dict(convert.MINIMAX_H3_VIDEO_VAE_CONFIG)
    config["decoder_num_layers"] = 1
    vae = AutoencoderKLMiniMaxH3(
        **config,
        latents_mean=released["latents_mean"],
        latents_std=released["latents_std"],
    )
    weights = Shards(root / "source")
    state = {}
    for name in weights.where:
        if name.startswith(("encoder.", "quant_conv.")):
            for target, tensor in convert.convert_video_vae_key(name, weights(name), config):
                state[target] = tensor
    missing, unexpected = vae.load_state_dict(state, strict=False)
    assert not unexpected and all(
        name.startswith(("decoder.", "post_quant_conv.")) for name in missing
    )
    torch.nn.functional.conv3d = layered_conv3d
    vae.enable_tiling()
    vae.encoder.to(DEVICE)
    vae.quant_conv.to(DEVICE)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    encode, posteriors = vae.encode, []

    def keep_posterior(*inputs, **options):
        output = encode(*inputs, **options)
        posteriors.append(output[0].parameters)
        return output

    vae.encode = keep_posterior
    for index, reference in enumerate(prepared):
        if reference.kind == "audio":
            continue
        if reference.kind == "image":
            pixels = torch.from_numpy(np.array(reference.image))[None]
        else:
            count = max(1, (reference.frames.shape[0] - 5) // 17) * 17 + 5
            pixels = torch.from_numpy(reference.frames[:count].copy())
        begin = time.time()
        pixels = pixels.to(DEVICE).permute(3, 0, 1, 2)[None]
        latents = encode_vae_condition(vae, pixels, mean, std, 42)
        print(f"visual {index}: {list(latents.shape)} {time.time() - begin:.1f} s")
        # The latent is a sample; the engine draws other noise for the same seed.
        writer.tensor(f"moments_{index}", posteriors.pop()[0].float())
        writer.tensor(f"latent_{index}", latents[0])


@torch.no_grad()
def encode_sound(args, writer, prepared, convert) -> None:
    from diffusers import AutoencoderKLMiniMaxH3Audio

    config = convert.get_audio_vae_config(str(args.model_root / "FL2VA"))
    vae = AutoencoderKLMiniMaxH3Audio(**config)
    vae.load_state_dict(Shards(args.model_root / "FL2VA/audio_vae").prefixed(""))
    mean = torch.tensor(config["latents_mean"]).view(1, 1, -1)
    std = torch.tensor(config["latents_std"]).view(1, 1, -1)
    for index, reference in enumerate(prepared):
        if not reference.has_audio:
            continue
        # On the CPU: the reference pins deterministic FP32 kernels.
        posterior = vae.encode(reference.audio[:, None], return_dict=False)[0]
        latents = (posterior.mode().float().transpose(1, 2) - mean) / std
        print(f"sound {index}: {list(latents.shape)}")
        writer.tensor(f"rows_{index}", latents.reshape(-1, latents.shape[-1]))


def read(writer: Writer, name: str) -> torch.Tensor:
    kinds = {"f32": torch.float32, "bf16": torch.bfloat16, "u8": torch.uint8, "i32": torch.int32}
    file = next(f for f in writer.metadata["files"] if f.rsplit(".", 1)[0] == name)
    data = bytearray((writer.output / file).read_bytes())
    shape = writer.metadata["files"][file]["shape"]
    return torch.frombuffer(data, dtype=kinds[file.rsplit(".", 1)[1]]).reshape(shape)


def load_transformer(args, convert):
    """The Ref2VA transformer, whose blocks are read one at a time as they run."""
    from diffusers import MiniMaxH3Transformer3DModel

    transformer_root = args.model_root / "Ref2VA/transformer"
    config = dict(convert.MINIMAX_H3_TRANSFORMER_CONFIG)
    with torch.device("meta"):
        model = MiniMaxH3Transformer3DModel(**config)
    weights = Shards(transformer_root)

    def place(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(DEVICE, torch.float32 if args.float32 else tensor.dtype)

    def load(module, prefix: str, source: str):
        state = {}
        for name in weights.where:
            if name.startswith(source):
                tensor = weights(name)
                if name.endswith("qkv_proj.weight"):
                    heads = config["num_attention_heads"]
                    tensor = convert.reorder_interleaved_qkv(tensor, heads, tensor.shape[0] // 3 // heads)
                for target, value in convert.convert_transformer_key(name, tensor, config):
                    if target.startswith(prefix):
                        state[target.removeprefix(prefix)] = place(value)
        module.load_state_dict(state, strict=True, assign=True)
        return module

    stack = model.transformer_blocks

    class Streamed:
        def __iter__(self):
            for index in range(len(stack)):
                begin = time.time()
                yield load(stack[index], f"transformer_blocks.{index}.", f"blocks.{index}.")
                stack[index].to("meta")
                if index % 10 == 0:
                    print(f"block {index}: {time.time() - begin:.1f} s", flush=True)

    del model.transformer_blocks
    object.__setattr__(model, "transformer_blocks", Streamed())
    state = {}
    for name in weights.where:
        if not name.startswith("blocks."):
            tensor = weights(name)
            if name.endswith("qkv_proj.weight"):
                heads = model.config.num_attention_heads
                tensor = convert.reorder_interleaved_qkv(tensor, heads, tensor.shape[0] // 3 // heads)
            for target, value in convert.convert_transformer_key(name, tensor, config):
                state[target] = place(value)
    model.load_state_dict(state, strict=True, assign=True)
    model.rope = type(model.rope)(config["rope_freq_dim"]).to(DEVICE)
    return model, place


@torch.no_grad()
def refine(args, writer, convert) -> None:
    model, place = load_transformer(args, convert)
    refined = model.token_refiner(model.context_embedder(place(read(writer, "embedding")[None])))
    writer.tensor("refined" if args.float32 else "refined_release", refined[0].float())


@torch.no_grad()
def forward(args, writer, convert) -> None:
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as steps

    width, height = map(int, args.size.split("x"))
    references = writer.metadata["references"]
    latents = [
        read(writer, f"latent_{i}")
        for i, entry in enumerate(references)
        if entry["kind"] != "audio"
    ]
    sounds = [
        read(writer, f"rows_{i}") for i, entry in enumerate(references) if "samples" in entry
    ]
    generator = torch.Generator().manual_seed(args.seed)
    t = torch.tensor(0.999)
    rows = []
    for index, latent in enumerate(latents):
        noise = torch.randn(latent[None].shape, generator=generator)
        writer.tensor(f"noise_condition_{index}", noise)
        mixed = t * latent[None] + (1 - t) * noise
        rows.append(steps.patchify_video_latents(mixed, (1, 2, 2)))
    latent_frames = (args.frames - 5) // 17 * 5 + 2
    audio_frames = round(args.frames / 24 * 40)
    video = torch.randn(1, 24, latent_frames, height // 16, width // 16, generator=generator)
    audio = torch.randn(2, 32, audio_frames, generator=generator)
    writer.tensor("noise_video", video)
    writer.tensor("noise_audio", audio)
    video_rows = torch.cat([r.reshape(-1, 96) for r in rows + [steps.patchify_video_latents(video, (1, 2, 2))]])
    audio_rows = torch.cat(sounds + [audio.transpose(1, 2).reshape(-1, 32)])
    writer.tensor("video_rows", video_rows)
    writer.tensor("audio_rows", audio_rows)

    # The packed layout, from the block that builds it.
    entries = [
        types.SimpleNamespace(kind=entry["kind"], has_audio="samples" in entry)
        for entry in references
    ]
    build = steps.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence
    names = ("position_ids", "token_tags", "video_indices", "audio_indices")
    *packed, condition_video, condition_audio = build(
        read(writer, "tags"),
        entries,
        [latent[None] for latent in latents],
        sounds,
        latent_frames,
        height // 16,
        width // 16,
        audio_frames,
        (1, 2, 2),
        2,
        2,
        0,
    )
    layout = dict(zip((*names, "text_indices"), packed))
    for name, value in layout.items():
        writer.tensor(f"layout_{name}", value)

    model, place = load_transformer(args, convert)
    # First step: both target clocks start from pure noise.
    times = torch.tensor([0.0, 0.999, 1.0])
    video_index, audio_index = layout["video_indices"], layout["audio_indices"]
    indices = torch.zeros(layout["position_ids"].shape[0], dtype=torch.long)
    indices[video_index[:condition_video]] = 1
    indices[audio_index[:condition_audio]] = 2
    device_layout = {
        name: value.to(DEVICE) if name == "position_ids" else value.to(DEVICE).long()
        for name, value in layout.items()
    }
    begin = time.time()
    output = model(
        hidden_states=video_rows[None].to(DEVICE),
        audio_hidden_states=audio_rows[None].to(DEVICE),
        encoder_hidden_states=place(read(writer, "embedding")[None]),
        timestep=times.to(DEVICE),
        timestep_indices=indices.to(DEVICE),
        return_dict=False,
        **device_layout,
    )
    print(f"forward {time.time() - begin:.1f} s, {len(indices)} rows")
    suffix = "" if args.float32 else "_release"
    writer.tensor(f"velocity_video{suffix}", output[0][0].float())
    writer.tensor(f"velocity_audio{suffix}", output[1][0].float())


def main() -> None:
    args = parse_args()
    convert = import_diffusers(args.diffusers)
    torch.nn.functional.scaled_dot_product_attention = chunked_attention
    sys.stdout.reconfigure(line_buffering=True)
    writer = Writer(args.output)
    stages = args.stages.split(",")
    prepared = prepare_media(args, writer)
    if "vision" in stages or "text" in stages:
        encode_prompt(args, writer, prepared)
        writer.save()
    if "visual" in stages:
        encode_visual(args, writer, prepared, convert)
    if "sound" in stages:
        encode_sound(args, writer, prepared, convert)
    writer.save()
    if "refine" in stages:
        refine(args, writer, convert)
    if "forward" in stages:
        forward(args, writer, convert)
    writer.save()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Capture official VoiceDesign and Base-clone prompts and greedy codes.

Writes the codes of the first five greedy frames, the logits they were chosen
from and SAMPLES values of the prompt rows: value i is element i * STEP % size.
The Base variant also writes the codes and the speaker embedding of the
reference recording, and the values from which its codes were chosen.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

FRAMES = 5
SAMPLES = 8192
STEP = 7919

DESIGN_TEXT = (
    "When the first light reaches the harbor, speak gently, with quiet "
    "confidence and a warm, resonant tone."
)
DESIGN_INSTRUCTION = (
    "A warm adult voice with clear diction, calm confidence, restrained "
    "emotion, and a slightly low pitch."
)
CLONE_TEXT = (
    "Good one. Okay, fine, I am just going to leave this sock monkey here. "
    "Goodbye."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--dependency-root")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", choices=("voice_design", "base"), required=True)
    parser.add_argument("--audio", help="24 kHz reference recording (Base)")
    parser.add_argument("--transcript", type=Path, help="its text (Base)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.variant == "base" and not (args.audio and args.transcript):
        parser.error("--variant base needs --audio and --transcript")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "compat"))
    next_path = 1
    if args.dependency_root:
        sys.path.insert(next_path, args.dependency_root)
        next_path += 1
    sys.path.insert(next_path, args.reference_root)
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    torch.manual_seed(0)
    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=args.device,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.model.eval()

    captured = {"main": [], "groups": []}

    def capture_logits(name: str):
        def hook(_module, _inputs, output):
            captured[name].append(output[0, -1].detach().cpu())

        return hook

    talker = model.model.talker
    talker.codec_head.register_forward_hook(capture_logits("main"))
    for head in talker.code_predictor.lm_head:
        head.register_forward_hook(capture_logits("groups"))
    talker_generate = model.model.talker.generate
    generate = model.model.generate

    def capture_prompt(*positional, **keyword):
        captured["prompt"] = keyword["inputs_embeds"].detach()
        return talker_generate(*positional, **keyword)

    def capture_codes(*positional, **keyword):
        output = generate(*positional, **keyword)
        captured["codes"] = output[0][0]
        return output

    model.model.talker.generate = capture_prompt
    model.model.generate = capture_codes
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name: str, values: np.ndarray, dtype: str) -> None:
        np.save(args.out / f"{name}.npy", np.ascontiguousarray(values.astype(dtype)))
        print(f"{name}: shape={values.shape}")

    def save_bf16(name: str, values: torch.Tensor) -> None:
        # The bits of bfloat16 take half the space and lose nothing.
        if values.dtype != torch.bfloat16:
            raise TypeError(f"{name}: expected bfloat16, got {values.dtype}")
        save(name, values.cpu().contiguous().view(torch.uint16).numpy(), "<u2")

    options = {"max_new_tokens": FRAMES + 1, "do_sample": False, "subtalker_dosample": False}
    if args.variant == "voice_design":
        model.generate_voice_design(
            text=DESIGN_TEXT,
            instruct=DESIGN_INSTRUCTION,
            language="english",
            non_streaming_mode=True,
            **options,
        )
    else:
        quantizer = model.model.speech_tokenizer.model.encoder.quantizer

        def capture_projection(name: str):
            def hook(_module, _inputs, output):
                captured[name] = output[0].detach().transpose(0, 1)

            return hook

        for name in ("semantic", "acoustic"):
            getattr(
                quantizer, f"{name}_residual_vector_quantizer"
            ).input_proj.register_forward_hook(capture_projection(name))
        prompt = model.create_voice_clone_prompt(
            ref_audio=args.audio,
            ref_text=args.transcript.read_text(encoding="utf-8").strip(),
            x_vector_only_mode=False,
        )
        save("reference_codes", prompt[0].ref_code.cpu().numpy(), "<i4")
        for name in ("semantic", "acoustic"):
            save_bf16(f"speech_{name}_projection_bf16", captured[name])
        embedding = prompt[0].ref_spk_embedding.float().cpu().numpy()
        save("reference_speaker_embedding", embedding.reshape(-1), "<f4")
        model.generate_voice_clone(
            text=CLONE_TEXT,
            language="auto",
            voice_clone_prompt=prompt,
            non_streaming_mode=False,
            **options,
        )
    rows = captured["prompt"][0].reshape(-1)
    if rows.numel() % STEP == 0:
        raise ValueError(f"{STEP} divides {rows.numel()}")
    save_bf16("greedy_prompt_bf16", rows[torch.arange(SAMPLES) * STEP % rows.numel()])
    groups = len(talker.code_predictor.lm_head)
    save_bf16("greedy_main_logits_bf16", torch.stack(captured["main"][:FRAMES]))
    save_bf16(
        "greedy_group_logits_bf16",
        torch.stack(captured["groups"][: FRAMES * groups]).unflatten(0, (FRAMES, groups)),
    )
    save("greedy_codes", captured["codes"].cpu().numpy()[:FRAMES], "<i4")


if __name__ == "__main__":
    main()

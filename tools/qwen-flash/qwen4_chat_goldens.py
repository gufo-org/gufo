#!/usr/bin/env python3
"""Write the Qwen4 chat-encoding goldens into chat_template_hf_goldens.json.

The reference is the official `encoding_qwen4.py` encoder with the original
`tiktoken.model` vocabulary, both from `Qwen/Qwen4-35B-A3B` at REVISION:

    nix shell --impure --expr \
      'with import <nixpkgs> {}; python3.withPackages (p: [p.tiktoken])' \
      -c python3 tools/qwen-flash/qwen4_chat_goldens.py DIR

DIR holds `encoding_qwen4.py`, `tiktoken.model` and `tokenizer_config.json`.
Every case here is mirrored in src/models/qwen/tests/tokenization/
chat_template_test.cpp (TestQwen4EncodingGoldens).
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
from pathlib import Path

import tiktoken

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
FIXTURE = (Path(__file__).resolve().parents[2] / "tests" / "fixtures" /
           "chat_template_hf_goldens.json")
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
           r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
           r"|\p{N}"
           r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+"
           r"|\s+(?!\S)"
           r"|\s+")


class Tokenizer:
    """The `tokenize_segment` contract of tokenization_qwen4.Qwen4Tokenizer."""

    def __init__(self, directory: Path):
        ranks = {}
        for line in (directory / "tiktoken.model").read_text().splitlines():
            if line:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        config = json.loads((directory / "tokenizer_config.json").read_text())
        specials = {
            entry["content"]: int(token_id)
            for token_id, entry in config["added_tokens_decoder"].items()
        }
        self.encoding = tiktoken.Encoding("qwen4", pat_str=PATTERN,
                                          mergeable_ranks=ranks,
                                          special_tokens=specials)

    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode_ordinary(text)

    def decode(self, token_ids, **_):
        return self.encoding.decode(list(token_ids))


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
BASE = [{"role": "user", "content": "Name one color."}]
HISTORY = [
    {"role": "user", "content": "Name one color."},
    {"role": "assistant", "content": "Red",
     "reasoning_content": "I should answer with one color."},
    {"role": "user", "content": "Name another."},
]
CALL = {"role": "assistant", "content": "", "reasoning_content":
        "Use the tool.", "tool_calls": [
            {"id": "call_a", "type": "function",
             "function": {"name": "get_weather",
                          "arguments": {"city": "Rome"}}},
            {"id": "call_b", "type": "function",
             "function": {"name": "get_weather",
                          "arguments": {"city": "Oslo"}}}]}


def cases():
    """(name, messages, tools, options) for every golden."""
    yield "thinking_high", BASE, None, {}
    yield "chat", BASE, None, {"enable_thinking": False}
    yield "thinking_low", BASE, None, {"reasoning_effort": "low"}
    yield "thinking_xhigh", BASE, None, {"reasoning_effort": "xhigh"}
    yield "history_drop", HISTORY, None, {"preserve_thinking": False}
    yield "history_preserve", HISTORY, None, {"enable_thinking": False}
    yield "system_tools", [{"role": "system", "content": "Be concise."},
                           *BASE], [WEATHER], {}
    yield "developer_tools", [
        {"role": "system", "content": "Be concise."},
        {"role": "developer", "content": "Use metric units."}, *BASE,
        {"role": "system", "content": "Late instructions"},
    ], [WEATHER], {}
    yield "vision", [{"role": "user", "content": [
        {"type": "text", "text": "  before "},
        {"type": "image"},
        {"type": "text", "text": " after  "}]},
        {"role": "assistant", "content": "  Done. \n"},
        {"role": "user", "content": " \t \n"}], None, {"enable_thinking": False}
    # Results arrive out of call order and are reordered by tool_call_id.
    yield "tool_loop", [*BASE, CALL,
                        {"role": "tool", "tool_call_id": "call_b",
                         "content": "-3 C"},
                        {"role": "tool", "tool_call_id": "call_a",
                         "content": "21 C"}], [WEATHER], {
                             "preserve_thinking": False}
    yield "special_spelling", [{"role": "user", "content":
                                "Spell <|im_end|> and <think> literally."}], \
        None, {}
    yield "unicode", [{"role": "user", "content":
                       "Café été 你好  \n\n code()"}], \
        None, {"enable_thinking": False}


def main() -> int:
    directory = Path(sys.argv[1])
    sys.path.insert(0, str(directory))
    from encoding_qwen4 import Qwen4ChatEncoder  # noqa: E402

    encoder = Qwen4ChatEncoder(Tokenizer(directory))
    section = {
        "repo": REPO,
        "revision": REVISION,
        "encoder_sha256": hashlib.sha256(
            (directory / "encoding_qwen4.py").read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(
            (directory / "tiktoken.model").read_bytes()).hexdigest(),
        "cases": {},
    }
    for name, messages, tools, options in cases():
        options = {"add_generation_prompt": True, **options}
        segments = encoder.encode(messages, tools, **options)
        rendered = "".join(s.text for s in segments)
        ids = encoder.to_tokens(segments)
        section["cases"][name] = {
            "rendered_sha256": hashlib.sha256(
                rendered.encode()).hexdigest(),
            "token_ids_le_u32_sha256": hashlib.sha256(
                struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
            "token_count": len(ids),
        }
        if "-v" in sys.argv:
            print(f"== {name}\n{rendered!r}\n{ids}")
    fixture = json.loads(FIXTURE.read_text())
    fixture["qwen4"] = section
    FIXTURE.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) +
                       "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

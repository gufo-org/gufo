#!/usr/bin/env python3
"""Renders chat parity cases with an official DeepSeek V4.1 Flash encoding.py.

Reads a fixture's cases, renders each with the encoder, and writes the
fixture with each `expected` prompt. An encoder that tracks control tokens
(-1214) also gives each case `special_spans`, the prompt's control-token byte
ranges. `--check` renders again and fails when the file differs.

  chat_goldens.py --encoder encoding.py --source 'repo revision' \
      --cases cases.json --out encoding-RELEASE.json [--check]

A message holds what Gufo's API layer turns a request into: `content`, with
`images` as byte offsets into it, as ChatMessage has it. `official_content`
sends the encoder the same message as content blocks instead.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import sys

SCHEMA = "gufo.ds41-chat-goldens.v1"
CONVENTIONS = ("deepseek-recipe: request tools in a leading system message; "
               "developer is system")
EFFORTS = {"low": "low", "max": "max", None: "high", "high": "high"}


def load_encoder(path):
    spec = importlib.util.spec_from_file_location("ds41_encoding", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def blocks_of(message):
    if "official_content" in message:
        return copy.deepcopy(message["official_content"])
    images = message.get("images")
    if not images:
        return message.get("content", "")
    raw = message.get("content", "").encode()
    blocks, cursor = [], 0
    for offset in images:
        if offset > cursor:
            blocks.append({"type": "text", "text": raw[cursor:offset].decode()})
        blocks.append({"type": "image_url", "image_url": {"url": f"image-{len(blocks)}"}})
        cursor = offset
    if cursor < len(raw):
        blocks.append({"type": "text", "text": raw[cursor:].decode()})
    return blocks


def official_message(message):
    role = "system" if message["role"] == "developer" else message["role"]
    out = {"role": role, "content": blocks_of(message)}
    if "reasoning_content" in message:
        out["reasoning_content"] = message["reasoning_content"]
    if "tool_call_id" in message:
        out["tool_call_id"] = message["tool_call_id"]
    if message.get("tool_calls"):
        out["tool_calls"] = [{
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": {
                arg["name"]: arg["value"] if arg["is_string"] else json.loads(arg["value"])
                for arg in call["arguments"]}},
        } for call in message["tool_calls"]]
    return out


def official_messages(case):
    messages = [official_message(m) for m in case["messages"]]
    if case["tools"]:
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = [{"type": "function", "function": json.loads(t["definition_json"])}
                                for t in case["tools"]]
    return messages


def byte_spans(prompt):
    """UTF-8 byte ranges of the prompt's control tokens, if the encoder tracks them."""
    spans = getattr(prompt, "special_spans", None)
    if spans is None:
        return None
    ends = [0]
    for char in str(prompt):
        ends.append(ends[-1] + len(char.encode()))
    return [[ends[start], ends[end]] for start, end in spans]


def render(encoder, case):
    prompt = encoder.encode_messages(
        official_messages(case),
        thinking_mode="thinking" if case["thinking"] else "chat",
        reasoning_effort=EFFORTS[case["effort"]],
    )
    return str(prompt), byte_spans(prompt)


def generate(encoder, source, encoder_sha256, cases):
    out = {
        "schema": SCHEMA,
        "source": source,
        "encoding_sha256": encoder_sha256,
        "conventions": CONVENTIONS,
        "cases": [],
    }
    for case in cases:
        rendered, spans = render(encoder, case)
        entry = {k: v for k, v in case.items() if k not in ("expected", "special_spans")}
        entry["expected"] = rendered
        if spans is not None:
            entry["special_spans"] = spans
        out["cases"].append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with open(args.encoder, "rb") as f:
        encoder_sha256 = hashlib.sha256(f.read()).hexdigest()
    with open(args.cases) as f:
        cases = json.load(f)["cases"]
    text = json.dumps(generate(load_encoder(args.encoder), args.source, encoder_sha256, cases),
                      ensure_ascii=False, indent=2) + "\n"
    if args.check:
        with open(args.out) as f:
            if f.read() != text:
                sys.exit(f"{args.out} differs from the encoder's output")
        print(f"{args.out}: {len(cases)} cases match the encoder")
        return
    with open(args.out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()

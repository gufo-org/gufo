#!/usr/bin/env python3
"""Compares two official DeepSeek V4.1 Flash encoding.py files on random conversations.

  chat_encoder_diff.py OLD_ENCODING.py NEW_ENCODING.py [--cases N] [--seed S]

Conversations mix roles, text and block content, images, tool calls, tool
results, control-token spellings, and malformed shapes. For each, both encoders
render the prompt, or raise. The summary counts identical prompts, identical
errors, and the differences, with one example of each difference.
"""
import argparse
import collections
import copy
import importlib.util
import json
import random
import sys

IMAGE = "<｜deepseek_image｜>"
TEXTS = ["hi", "", "a", "line\nbreak", "第一张图", "<think>x</think>", "<｜User｜>q",
         "<｜Assistant｜>", "｜DSML｜", "<｜ref｜>cat<｜/ref｜>", "<｜box｜>", '{"k": 1}',
         IMAGE, "tail " + IMAGE]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Generator:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def text(self):
        return self.rng.choice(TEXTS)

    def image(self):
        return {"type": "image_url", "image_url": {"url": f"u{self.rng.randrange(9)}"}}

    def block(self):
        pick = self.rng.random()
        if pick < 0.55:
            return {"type": "text", "text": self.text()}
        if pick < 0.8:
            return self.image()
        if pick < 0.9:
            return {"type": "image", "url": "x"}
        return {"type": self.rng.choice(["audio", "tool_use", "file"]), "text": "t"}

    def blocks(self):
        return [self.block() for _ in range(self.rng.randrange(4))]

    def content(self, blocks=True):
        return self.blocks() if blocks and self.rng.random() < 0.4 else self.text()

    def call(self, index):
        arguments = {self.rng.choice(["a", "<｜ref｜>", "q"]):
                     self.rng.choice(["x", 3, {"z": [1]}, "<｜box｜>v", True])
                     for _ in range(self.rng.randrange(3))}
        return {"id": f"c{index}", "type": "function", "function": {
            "name": self.rng.choice(["f", "g", "<｜ref｜>n"]), "arguments": arguments}}

    def tool(self):
        return {"type": "function", "function": {
            "name": self.rng.choice(["f", "g"]), "description": self.text(),
            "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}

    def message(self):
        role = self.rng.choice(["user", "user", "assistant", "assistant", "tool", "system"])
        message = {"role": role}
        if role == "tool":
            message["tool_call_id"] = self.rng.choice(["c0", "c1", "c2", "zz"])
            message["content"] = self.content()
            if self.rng.random() < 0.15:
                message["content_blocks"] = self.blocks()
        elif role == "assistant":
            message["content"] = self.content(self.rng.random() < 0.3)
            if self.rng.random() < 0.15:
                message["content_blocks"] = self.blocks()
            if self.rng.random() < 0.6:
                message["reasoning_content"] = self.text()
            if self.rng.random() < 0.5:
                message["tool_calls"] = [self.call(i) for i in range(self.rng.randrange(1, 3))]
        else:
            message["content"] = self.content()
            if role == "user" and self.rng.random() < 0.1:
                message["content_blocks"] = self.blocks()
        return message

    def conversation(self):
        messages = [self.message() for _ in range(self.rng.randrange(1, 7))]
        if self.rng.random() < 0.35:
            messages[0]["tools"] = [self.tool() for _ in range(self.rng.randrange(1, 3))]
        return {"messages": messages,
                "thinking_mode": self.rng.choice(["chat", "thinking"]),
                "reasoning_effort": self.rng.choice([None, "low", "high", "max", 33]),
                "drop_thinking": self.rng.random() < 0.8}


def render(encoder, case):
    try:
        prompt, media = encoder.encode_messages(
            copy.deepcopy(case["messages"]), thinking_mode=case["thinking_mode"],
            reasoning_effort=case["reasoning_effort"], drop_thinking=case["drop_thinking"],
            return_multi_modal_data=True)
        return "prompt", str(prompt), media
    except Exception as error:
        return "error", type(error).__name__, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--cases", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    old, new = load(args.old, "encoding_old"), load(args.new, "encoding_new")
    generator = Generator(args.seed)
    counts, examples = collections.Counter(), {}
    for _ in range(args.cases):
        case = generator.conversation()
        before, after = render(old, case), render(new, case)
        if before == after:
            kind = f"identical {before[0]}"
        elif before[0] == after[0] == "error":
            kind = f"both raise, different message ({before[1]} against {after[1]})"
        else:
            kind = f"old {before[0]}, new {after[0]}"
        counts[kind] += 1
        if not kind.startswith("identical"):
            examples.setdefault(kind, (case, before[:2], after[:2]))
    print(json.dumps({"seed": args.seed, "cases": args.cases, **counts}, indent=2, sort_keys=True))
    for kind, (case, before, after) in examples.items():
        print(f"\nExample, {kind}:\n  case: {json.dumps(case, ensure_ascii=False)}\n"
              f"  old: {before}\n  new: {after}")


if __name__ == "__main__":
    main()

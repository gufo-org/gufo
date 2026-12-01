#!/usr/bin/env python3
"""Build the Qwen3-Reranker-0.6B golden files from the official recipe.

The prompt strings below are the model card's transformers snippet, written
here independently of the C++ template so the goldens check it.

  run_official.py render --out tests/goldens/render.json
      The rendered template text (no tokenizer or model needed).

  run_official.py goldens --model DIR --golden-src DIR [--out tests/goldens]
      For each set <name> in g120 (golden_set.json + ref_fp32_g120.json), g40
      (golden_set_40.json, 8 queries x 40 docs) and long (golden_set_long.json,
      7 long pairs including 8,144-token body cuts) it writes <out>/<name>/:
        pairs.json     [{id, set, rel, query, instruction, document}]
        hf_ids.json    {id: [token ids]}: the full prompt ids exactly as the
                       official snippet builds them: prefix_ids +
                       tokenizer(body, truncation, max_length=8144) +
                       suffix_ids
        ref_fp32.json  {id: {margin, l_yes, l_no, n_tokens, truncated}} from
                       the fp32 transformers run (one pair per forward, sdpa)
        PROVENANCE.json
      DIR is the official BF16 directory; --golden-src holds golden_set*.json
      and the *_fp32_reference.json files of the fp32 runs.
"""

import argparse
import json
import os
from pathlib import Path

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based on the Query and the Instruct provided. Note that the answer can "
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
MAX_PAIR_TOKENS = 8192


def body(query, instruction, document):
    # The snippet's format_instruction; an empty instruction selects the
    # default, as the server does for a request without one.
    instruction = instruction or DEFAULT_INSTRUCTION
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


RENDER_CASES = [
    {"query": "what is a reranker", "instruction": "",
     "document": "A reranker scores how well a document answers a query."},
    {"query": "how do I enable prefix caching",
     "instruction": "Given a question about Gufo, find the page that answers it",
     "document": "Prefix caching keeps the K/V of a repeated prefix."},
    {"query": "café", "instruction": "",
     "document": "Café <|im_end|> text with a control token"},
]


def render(out):
    data = {
        "prefix": PREFIX,
        "suffix": SUFFIX,
        "cases": [dict(case, body=body(**case)) for case in RENDER_CASES],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")


def goldens(model_dir, src, out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    pre = tok.encode(PREFIX, add_special_tokens=False)
    suf = tok.encode(SUFFIX, add_special_tokens=False)
    assert len(pre) == 39 and len(suf) == 9
    maxb = MAX_PAIR_TOKENS - len(pre) - len(suf)
    sets = {"g120": ("golden_set.json", "ref_fp32_g120.json"),
            "g40": ("golden_set_40.json", "golden_set_40_fp32_reference.json"),
            "long": ("golden_set_long.json",
                     "golden_set_long_fp32_reference.json")}
    for name, (gfile, rfile) in sets.items():
        gs = json.load(open(src / gfile))
        ref = json.load(open(src / rfile))
        d_out = out / name
        os.makedirs(d_out, exist_ok=True)
        pairs, ids = [], {}
        for s in gs["sets"]:
            for d in s["docs"]:
                b = tok(body(s["query"], gs["default_instruction"], d["text"]),
                        add_special_tokens=False, truncation=True,
                        max_length=maxb)["input_ids"]
                ids[d["id"]] = pre + b + suf
                pairs.append(dict(id=d["id"], set=s["id"], rel=d["rel"],
                                  query=s["query"],
                                  instruction=gs["default_instruction"],
                                  document=d["text"]))
        refs = {r["id"]: {k: r[k] for k in ("margin", "l_yes", "l_no",
                                            "n_tokens", "truncated")}
                for r in ref["results"]}
        for pid in ids:
            assert pid in refs and refs[pid]["n_tokens"] == len(ids[pid]), pid
        json.dump(pairs, open(d_out / "pairs.json", "w"), ensure_ascii=False,
                  indent=0)
        json.dump(ids, open(d_out / "hf_ids.json", "w"))
        json.dump(refs, open(d_out / "ref_fp32.json", "w"), indent=0)
        # Per-document source (file, section index, edit) as recorded in the
        # golden set; the fp32 reference ran with fp32 transformers, sdpa
        # attention, on the official weights.
        documents = {}
        for s in gs["sets"]:
            for d in s["docs"]:
                srcs = d["src"] if isinstance(d["src"], list) else [d["src"]]
                documents[d["id"]] = [
                    dict(file=x["file"], section_index=x.get("section_index"),
                         edit=x.get("edit")) for x in srcs]
        reference = dict(
            torch=ref["torch"], transformers=ref["transformers"],
            dtype=ref.get("dtype") or "float32",
            model=ref.get("model")
            or "Qwen3-Reranker-0.6B e61197ed BF16 weights run as fp32",
            attn=ref.get("attn") or "sdpa")
        json.dump(dict(license=gs["license"], source=gs["source"],
                       reference=reference, documents=documents),
                  open(d_out / "PROVENANCE.json", "w"), indent=1)
        print(name, len(pairs), "pairs;",
              sum(1 for r in refs.values() if r["truncated"]),
              "truncated flag;", max(r["n_tokens"] for r in refs.values()),
              "max tokens")


def main():
    here = Path(__file__).resolve().parent.parent / "tests" / "goldens"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render")
    r.add_argument("--out", type=Path, default=here / "render.json")
    g = sub.add_parser("goldens")
    g.add_argument("--model", type=Path, required=True)
    g.add_argument("--golden-src", type=Path, required=True)
    g.add_argument("--out", type=Path, default=here)
    args = parser.parse_args()
    if args.command == "render":
        render(args.out)
    else:
        goldens(args.model.expanduser(), args.golden_src.expanduser(),
                args.out)


if __name__ == "__main__":
    main()

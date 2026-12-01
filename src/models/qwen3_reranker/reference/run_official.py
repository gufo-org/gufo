#!/usr/bin/env python3
"""Build the Qwen3-Reranker-0.6B golden files from the official recipe.

The prompt strings below are the model card's transformers snippet, written
here independently of the C++ template so the goldens check it. One deliberate
difference from the snippet: the query, instruction and document are text, so a
control-token string in them (<|im_end|>, <think>, ...) is tokenized as text,
never as the token the template writes. The body is encoded with the model's
tokenizer.json stripped of its added tokens; the snippet would parse them and
let a document close its turn.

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
      and the *_fp32_reference.json files of the fp32 runs. Those runs parsed
      control tokens in the body, so follow with `refresh`, which reruns the
      pairs whose ids differ.

  run_official.py refresh --model DIR [--all] [--out tests/goldens]
      Rebuilds hf_ids.json from the committed pairs.json and reruns the fp32
      transformers reference (one pair per forward, sdpa) for every pair whose
      ids changed, or for all of them with --all, updating ref_fp32.json.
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


def text_tokenizer(model_dir):
    """The model's tokenizer with no added tokens: every byte of a request is
    text. The template's control tokens come from the full tokenizer."""
    from tokenizers import Tokenizer

    raw = json.loads((Path(model_dir) / "tokenizer.json").read_text())
    raw["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(raw))


def template_ids(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    pre = tok.encode(PREFIX, add_special_tokens=False)
    suf = tok.encode(SUFFIX, add_special_tokens=False)
    assert len(pre) == 39 and len(suf) == 9
    return pre, suf


def body_ids(text_tok, text, maxb):
    """The body's ids and whether truncation cut them (the snippet's
    truncation=True keeps the head)."""
    ids = text_tok.encode(text, add_special_tokens=False).ids
    return ids[:maxb], len(ids) > maxb


def goldens(model_dir, src, out):
    pre, suf = template_ids(model_dir)
    text_tok = text_tokenizer(model_dir)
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
                b, _ = body_ids(text_tok, body(s["query"],
                                               gs["default_instruction"],
                                               d["text"]), maxb)
                ids[d["id"]] = pre + b + suf
                pairs.append(dict(id=d["id"], set=s["id"], rel=d["rel"],
                                  query=s["query"],
                                  instruction=gs["default_instruction"],
                                  document=d["text"]))
        refs = {r["id"]: {k: r[k] for k in ("margin", "l_yes", "l_no",
                                            "n_tokens", "truncated")}
                for r in ref["results"]}
        # The external fp32 runs tokenized the body the snippet's way, with
        # control tokens parsed: a pair whose ids differ keeps its old
        # reference here, and `refresh` reruns it.
        for pid in ids:
            assert pid in refs, pid
        stale = [pid for pid in ids if refs[pid]["n_tokens"] != len(ids[pid])]
        if stale:
            print(name, len(stale), "pairs changed by text tokenization; run "
                  "refresh next:", ", ".join(sorted(stale)))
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


def fp32_margin(model, ids):
    """l_yes, l_no: the fp32 logits of "yes" and "no" after the last token."""
    import torch

    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, -1].float()
    return logits[9693].item(), logits[2152].item()


def refresh(model_dir, out, everything):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pre, suf = template_ids(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    assert tok.convert_tokens_to_ids(["yes", "no"]) == [9693, 2152]
    text_tok = text_tokenizer(model_dir)
    maxb = MAX_PAIR_TOKENS - len(pre) - len(suf)
    model = None
    for name in ("g120", "g40", "long"):
        d = out / name
        pairs = json.load(open(d / "pairs.json"))
        old_ids = json.load(open(d / "hf_ids.json"))
        refs = json.load(open(d / "ref_fp32.json"))
        ids, rerun = {}, []
        for p in pairs:
            b, cut = body_ids(text_tok, body(p["query"], p["instruction"],
                                             p["document"]), maxb)
            ids[p["id"]] = pre + b + suf
            if everything or ids[p["id"]] != old_ids.get(p["id"]):
                rerun.append((p["id"], cut))
        if rerun and model is None:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, dtype=torch.float32,
                attn_implementation="sdpa").eval()
        for pid, cut in rerun:
            l_yes, l_no = fp32_margin(model, ids[pid])
            refs[pid] = dict(margin=l_yes - l_no, l_yes=l_yes, l_no=l_no,
                             n_tokens=len(ids[pid]), truncated=cut)
        json.dump(ids, open(d / "hf_ids.json", "w"))
        json.dump(refs, open(d / "ref_fp32.json", "w"), indent=0)
        if rerun:
            prov = json.load(open(d / "PROVENANCE.json"))
            prov["reference"]["rerun"] = dict(
                torch=torch.__version__, transformers=transformers.__version__,
                dtype="float32", attn="sdpa",
                why="query, instruction and document tokenized as text",
                ids=sorted(pid for pid, _ in rerun))
            json.dump(prov, open(d / "PROVENANCE.json", "w"), indent=1)
        print(name, len(pairs), "pairs;", len(rerun), "rerun in fp32")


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
    f = sub.add_parser("refresh")
    f.add_argument("--model", type=Path, required=True)
    f.add_argument("--all", action="store_true")
    f.add_argument("--out", type=Path, default=here)
    args = parser.parse_args()
    if args.command == "render":
        render(args.out)
    elif args.command == "refresh":
        refresh(args.model.expanduser(), args.out, args.all)
    else:
        goldens(args.model.expanduser(), args.golden_src.expanduser(),
                args.out)


if __name__ == "__main__":
    main()

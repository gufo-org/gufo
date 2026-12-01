#!/usr/bin/env python3
"""Builds the committed golden files from the golden sets, the fp32 reference runs and the HF tokenizer.

Env: MODEL_DIR (official Qwen3-Reranker-0.6B BF16 directory with tokenizer files),
     GOLDEN_SRC (directory with golden_set*.json and the *_fp32_reference.json files), OUT_DIR (default: goldens/).
For each set <name> in g120 (golden_set.json + ref_fp32_g120.json), g40 (golden_set_40.json, 8 queries x 40 docs) and
long (golden_set_long.json, 7 long pairs incl. 8,144-token body cuts) it writes OUT_DIR/<name>/:
  pairs.json     [{id, set, rel, query, instruction, document}]   (public text only)
  hf_ids.json    {id: [token ids]}  full prompt ids exactly as the official transformers snippet builds them:
                 prefix_ids + tokenizer(body, truncation, max_length=8144) + suffix_ids
  ref_fp32.json  {id: {margin, l_yes, l_no, n_tokens, truncated}}  from the fp32 transformers run
  PROVENANCE.json
"""
import json, os
from transformers import AutoTokenizer

model_dir = os.path.expanduser(os.environ["MODEL_DIR"])
src = os.path.expanduser(os.environ["GOLDEN_SRC"])
out = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goldens"))
tok = AutoTokenizer.from_pretrained(model_dir)
prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pre = tok.encode(prefix, add_special_tokens=False)
suf = tok.encode(suffix, add_special_tokens=False)
assert len(pre) == 39 and len(suf) == 9
maxb = 8192 - len(pre) - len(suf)
SETS = {"g120": ("golden_set.json", "ref_fp32_g120.json"),
        "g40": ("golden_set_40.json", "golden_set_40_fp32_reference.json"),
        "long": ("golden_set_long.json", "golden_set_long_fp32_reference.json")}
for name, (gfile, rfile) in SETS.items():
    gs = json.load(open(os.path.join(src, gfile)))
    ref = json.load(open(os.path.join(src, rfile)))
    d_out = os.path.join(out, name)
    os.makedirs(d_out, exist_ok=True)
    pairs, ids = [], {}
    for s in gs["sets"]:
        for d in s["docs"]:
            body = f"<Instruct>: {gs['default_instruction']}\n<Query>: {s['query']}\n<Document>: {d['text']}"
            b = tok(body, add_special_tokens=False, truncation=True, max_length=maxb)["input_ids"]
            ids[d["id"]] = pre + b + suf
            pairs.append(dict(id=d["id"], set=s["id"], rel=d["rel"], query=s["query"],
                              instruction=gs["default_instruction"], document=d["text"]))
    refs = {r["id"]: {k: r[k] for k in ("margin", "l_yes", "l_no", "n_tokens", "truncated")} for r in ref["results"]}
    for pid in ids:
        assert pid in refs and refs[pid]["n_tokens"] == len(ids[pid]), pid
    json.dump(pairs, open(os.path.join(d_out, "pairs.json"), "w"), ensure_ascii=False, indent=0)
    json.dump(ids, open(os.path.join(d_out, "hf_ids.json"), "w"))
    json.dump(refs, open(os.path.join(d_out, "ref_fp32.json"), "w"), indent=0)
    # Per-document source (file, section index, edit) as recorded in the golden set; the fp32 reference ran with fp32
    # transformers, sdpa attention, on the official weights, which the older reference files do not record.
    documents = {}
    for s in gs["sets"]:
        for d in s["docs"]:
            src = d["src"] if isinstance(d["src"], list) else [d["src"]]
            documents[d["id"]] = [dict(file=x["file"], section_index=x.get("section_index"), edit=x.get("edit")) for x in src]
    json.dump(dict(license=gs["license"], source=gs["source"],
                   reference=dict(torch=ref["torch"], transformers=ref["transformers"], dtype=ref.get("dtype") or "float32",
                                  model=ref.get("model") or "Qwen3-Reranker-0.6B e61197ed BF16 weights run as fp32",
                                  attn=ref.get("attn") or "sdpa"),
                   documents=documents),
              open(os.path.join(d_out, "PROVENANCE.json"), "w"), indent=1)
    print(name, len(pairs), "pairs;", sum(1 for r in refs.values() if r["truncated"]), "truncated flag;",
          max(r["n_tokens"] for r in refs.values()), "max tokens")

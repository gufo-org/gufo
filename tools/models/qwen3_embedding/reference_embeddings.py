#!/usr/bin/env python3
"""Generate the Qwen3-Embedding-0.6B reference embeddings used by the quality tests.

Runs Qwen/Qwen3-Embedding-0.6B through sentence-transformers on the CPU and
writes, for each probe text, the token ids and the 1,024-dimensional embedding.

  python3 tools/models/qwen3_embedding/reference_embeddings.py \
      --model models/qwen3-embedding-0.6b \
      --output tests/fixtures/qwen3_embedding/embedding_golden.json

Requires: torch, transformers, sentence-transformers>=6.3.0.
The float32 run is the reference. Stored embeddings keep SIGNIFICANT_DIGITS
digits per value to keep the fixture small.
"""
import argparse
import json
import math

import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

QUERIES_RAW = [
    "What is the capital of China?",
    "Explain gravity",
]
DOCUMENTS_RAW = [
    "The capital of China is Beijing.",
    (
        "Gravity is a force that attracts two bodies towards each other. "
        "It gives weight to physical objects and is responsible for the "
        "movement of planets around the sun."
    ),
]

TASK = "Given a web search query, retrieve relevant passages that answer the query"

# 5 digits change a value by at most 5e-5 relative. That moves a cosine by about
# 7e-7 (relative error times the sine of the angle, 1.4e-2 at the tests' 0.9999
# bound), over 100 times below the tightest margin of 7.6e-5.
SIGNIFICANT_DIGITS = 5


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = SentenceTransformer(
        args.model if args.model != MODEL_ID else MODEL_ID,
        revision=REVISION,
        device="cpu",
        model_kwargs={"dtype": torch.float32},
        tokenizer_kwargs={"padding_side": "left"},
    )
    assert model.prompts.get("query") == (
        "Instruct: Given a web search query, retrieve relevant passages "
        "that answer the query\nQuery:"
    ), model.prompts
    assert model.prompts.get("document") == "", model.prompts
    assert model.similarity_fn_name == "cosine"

    q_emb = model.encode(
        QUERIES_RAW, prompt_name="query", convert_to_numpy=True,
        normalize_embeddings=True,
    )
    d_emb = model.encode(
        DOCUMENTS_RAW, convert_to_numpy=True, normalize_embeddings=True,
    )
    tok = model.tokenizer
    full_queries = [model.prompts["query"] + q for q in QUERIES_RAW]
    full_docs = list(DOCUMENTS_RAW)
    q_ids = tok(full_queries, padding=False, truncation=False,
                add_special_tokens=False)["input_ids"]
    d_ids = tok(full_docs, padding=False, truncation=False,
                add_special_tokens=False)["input_ids"]

    cases = []
    for i, (text, full, ids, vec) in enumerate(
            zip(QUERIES_RAW, full_queries, q_ids, q_emb.tolist())):
        cases.append({
            "name": f"query-{i}",
            "input": text,
            "full_text": full,
            "prompt_name": "query",
            "token_ids": ids,
            "n_tokens": len(ids),
            "embedding": [float(f"{v:.{SIGNIFICANT_DIGITS}g}") for v in vec],
        })
    for i, (text, full, ids, vec) in enumerate(
            zip(DOCUMENTS_RAW, full_docs, d_ids, d_emb.tolist())):
        cases.append({
            "name": f"doc-{i}",
            "input": text,
            "full_text": full,
            "prompt_name": None,
            "token_ids": ids,
            "n_tokens": len(ids),
            "embedding": [float(f"{v:.{SIGNIFICANT_DIGITS}g}") for v in vec],
        })

    print(f"cos(q0,d0)={cosine(cases[0]['embedding'], cases[2]['embedding']):.4f} "
          f"cos(q0,d1)={cosine(cases[0]['embedding'], cases[3]['embedding']):.4f} "
          f"cos(q1,d0)={cosine(cases[1]['embedding'], cases[2]['embedding']):.4f} "
          f"cos(q1,d1)={cosine(cases[1]['embedding'], cases[3]['embedding']):.4f}")
    for c in cases:
        norm = math.sqrt(sum(x * x for x in c["embedding"]))
        print(f"{c['name']}: {len(c['token_ids'])} tokens, norm {norm:.6f}")

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({
            "model": MODEL_ID,
            "revision": REVISION,
            "implementation": "sentence-transformers",
            "versions": {
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "sentence_transformers": __import__("sentence_transformers").__version__,
                "python": __import__("sys").version.split()[0],
                "platform": __import__("platform").platform(),
            },
            "dtype": "float32",
            "device": "cpu",
            "encode": {
                "queries": {"prompt_name": "query"},
                "documents": {"prompt_name": None},
                "normalize_embeddings": True,
            },
            "prompts": model.prompts,
            "similarity_fn_name": model.similarity_fn_name,
            "task": TASK,
            "inputs": {"queries": QUERIES_RAW, "documents": DOCUMENTS_RAW},
            "cases": cases,
        }, handle, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare an engine margin dump with the fp32 reference: |dmargin| stats, rank agreement.
usage: compare_ref.py DUMP tests/goldens/<set>/ref_fp32.json tests/goldens/<set>/pairs.json [--tol MAX_ABS]
DUMP is the --out of qwen3_reranker_bench."""
import json, sys, itertools, statistics as st
dump = json.load(open(sys.argv[1])); ref = json.load(open(sys.argv[2])); pairs = json.load(open(sys.argv[3]))
tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else None
ids = [i for i in ref if i in dump]
d = {i: abs(dump[i]["margin"] - ref[i]["margin"]) for i in ids}
worst = max(ids, key=lambda i: d[i])
print(f"pairs {len(ids)}  |dmargin| mean {st.mean(d.values()):.4f}  median {st.median(d.values()):.4f}  max {d[worst]:.4f} ({worst}, {ref[worst]['n_tokens']} tok)")
bysets = {}
for p in pairs:
    if p["id"] in dump: bysets.setdefault(p["set"], []).append(p)
top1 = top5 = tot = 0; taus = []
for s, ps in bysets.items():
    a = sorted(ps, key=lambda p: -ref[p["id"]]["margin"]); b = sorted(ps, key=lambda p: -dump[p["id"]]["margin"])
    top1 += a[0]["id"] == b[0]["id"]; tot += 1
    k = min(5, len(ps)); top5 += len({p["id"] for p in a[:k]} & {p["id"] for p in b[:k]}) / k
    c = dsc = 0
    for x, y in itertools.combinations(ps, 2):
        r = ref[x["id"]]["margin"] - ref[y["id"]]["margin"]; e = dump[x["id"]]["margin"] - dump[y["id"]]["margin"]
        if r * e > 0: c += 1
        elif r * e < 0: dsc += 1
    taus.append((c - dsc) / max(1, c + dsc))
print(f"queries {tot}  top-1 agree {top1}/{tot}  top-5 overlap {top5/tot:.3f}  Kendall tau mean {st.mean(taus):.4f} min {min(taus):.4f}")
if tol is not None:
    bad = [i for i in ids if d[i] > tol]
    print("TOL", tol, "violations", len(bad), bad[:5]); sys.exit(1 if bad else 0)

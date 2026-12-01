import json, sys, os
a, b = sys.argv[1], sys.argv[2]; out = sys.argv[3] if len(sys.argv) > 3 else "."
bad = 0
for s in ("g120", "g40", "long"):
    x = json.load(open(f"{out}/gate_{a}_{s}.json")); y = json.load(open(f"{out}/gate_{b}_{s}.json"))
    diff = [k for k in x if x[k]["bits"] != y.get(k, {}).get("bits")]
    print(f"{s}: {len(x)} pairs, {len(diff)} differ" + ("" if not diff else f" (first {diff[:3]})")); bad += len(diff) + (len(x) != len(y))
sys.exit(1 if bad else 0)

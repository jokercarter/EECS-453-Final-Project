"""Choose the two-dataset stage-2 retriever per dataset on DEV only (highest R@3, ties by R@1), as for the original
stage 2, and save results/best_retriever_w3.json before the one test run.  Baseline rows ('base', 's1') are not candidates."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import RESULTS, save_json, load_json

rep = load_json(f"{RESULTS}/recall_w3_dev.json")
best = {}
for ds, rows in rep.items():
    cand = {n: r for n, r in rows.items() if n not in ("base", "s1")}
    name = max(cand, key=lambda n: (round(cand[n]["R@3"], 6), round(cand[n]["R@1"], 6)))
    best[ds] = f"w3-{name}"
    print(f"{ds}: {name}  dev R@3 {cand[name]['R@3'] * 100:.1f}  R@1 {cand[name]['R@1'] * 100:.1f}")
save_json(best, f"{RESULTS}/best_retriever_w3.json")
print(json.dumps(best))

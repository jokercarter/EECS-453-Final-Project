"""E1: full-evidence oracle. Runs src/evaluate.py with one extra context spec, without editing the repository:
  goldall:<ret>@<k>  ALL annotated gold passages (no cap on their number), filled to at least k with <ret> results;
and, with --nocut, QASPER passages are not cut to 150 words.
Usage (from the repository root, GPU):
  python <this file> --nocut --tag qlora_raft_2ds --adapter "$GQA_ROOT/adapters/qlora_raft_2ds" --ctx goldall:best@3 --split test --bs 4 --datasets qasper
Outputs go to RUNS/<tag>/qasper_test_goldall:rerank@3[_nocut].jsonl, next to the existing runs."""
import os, sys
REPO_SRC = os.path.join(os.getcwd(), "src")
sys.path.insert(0, REPO_SRC)
nocut = "--nocut" in sys.argv
if nocut:
    sys.argv.remove("--nocut")
import llm
if nocut:
    llm.MAX_WORDS["qasper"] = 10 ** 6
import evaluate as E
_orig = E.pick_passages
def pick_passages(ex, corpus, ret, ctx):
    if ctx.startswith("goldall:"):
        spec, k = ctx.rsplit("@", 1); k = int(k); rname = spec.split(":", 1)[1]
        gold = list(ex.get("target_gold_pids") or ex["gold_pids"])
        fill = [p for p, _ in ret[rname][ex["id"]] if p not in gold]
        pids = gold + fill[: max(0, k - len(gold))]
        return [corpus[p] for p in pids]
    return _orig(ex, corpus, ret, ctx)
E.pick_passages = pick_passages
if nocut:   # keep the cut and uncut runs apart
    _tag_i = sys.argv.index("--tag") + 1
    sys.argv[_tag_i] = sys.argv[_tag_i] + "_nocut"
E.main()

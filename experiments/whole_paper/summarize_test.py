"""Summarize the one-time test runs (results/test/s{seed}_c{cand}.json) over seeds.

Writes results/test/summary.json with per-candidate test F1 per seed, mean and sample std, the dev CV that selection
used, and a seed-mean file results/test/c{cand}_seedmean.json whose test_per_item averages each item's F1 over seeds
(readers renamed to seed-free keys) so bootstrap.py can test the seed-averaged system.

    python summarize_test.py [--selected 4]
"""
import argparse
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "results", "test")
SEEDS = (0, 1)
CANDS = {1: "un/B2/cur", 2: "un/B4/cur", 3: "un/B2/B4/cur", 4: "un/B2/B4 (cur as features)"}


def seedfree(k):
    return k.replace("_s1_tau", "_tau")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", type=int, default=4)
    a = ap.parse_args()
    out = {"selected": a.selected, "candidates": {}}
    for c, desc in CANDS.items():
        runs = {s: json.load(open(os.path.join(T, f"s{s}_c{c}.json"))) for s in SEEDS}
        row = {"desc": desc, "dev_cv_fused": {s: runs[s]["dev_cv"]["fused"] for s in SEEDS},
               "best_lambda": {s: runs[s]["best_lambda"] for s in SEEDS}, "test": {}}
        keys = [k for k in runs[0]["test"] if k not in ("new_test", "n", "action_share")]
        for k in keys:
            vals = [runs[s]["test"][k if s == 0 else next(x for x in runs[s]["test"] if seedfree(x) == k)]
                    for s in SEEDS]
            row["test"][k] = {"per_seed": vals, "mean": st.mean(vals), "std": st.stdev(vals)}
        row["dev_cv_mean"] = st.mean(row["dev_cv_fused"].values())
        row["action_share"] = {s: runs[s]["test"]["action_share"] for s in SEEDS}
        out["candidates"][c] = row
        # seed-mean per-item file
        per = {s: runs[s]["test_per_item"] for s in SEEDS}
        idx1 = {i: n for n, i in enumerate(per[1]["ids"])}
        assert set(idx1) == set(per[0]["ids"])
        mean_items = {"ids": per[0]["ids"], "papers": per[0]["papers"]}
        for k in per[0]:
            if k in ("ids", "papers"):
                continue
            k1 = k if k in per[1] else next(x for x in per[1] if seedfree(x) == k)
            mean_items[k] = [(per[0][k][n] + per[1][k1][idx1[i]]) / 2 for n, i in enumerate(per[0]["ids"])]
        json.dump({"test_per_item": mean_items}, open(os.path.join(T, f"c{c}_seedmean.json"), "w"))
    # both seeds of the current system (seed 1 is the reader of the negative control), and their per-item mean
    ctl = json.load(open(os.path.join(HERE, "results", "control_cur2seeds", "fuse_v2.json")))["test_per_item"]
    s0, s1 = ctl["cur_tau"], ctl["control_cur2seeds_tau"]
    cur = {"ids": ctl["ids"], "papers": ctl["papers"], "cur_s0_tau": s0, "cur_s1_tau": s1,
           "cur_mean_tau": [(x + y) / 2 for x, y in zip(s0, s1)]}
    json.dump({"test_per_item": cur}, open(os.path.join(T, "cur_seeds.json"), "w"))
    out["current_system"] = {k: 100 * st.mean(cur[k]) for k in ("cur_s0_tau", "cur_s1_tau", "cur_mean_tau")}
    json.dump(out, open(os.path.join(T, "summary.json"), "w"), indent=1)
    for c, row in out["candidates"].items():
        tag = "SELECTED" if c == a.selected else "not selected"
        f = row["test"]["fused"]
        print(f"({c}) {row['desc']:28s} dev {row['dev_cv_mean']:.2f}  test fused {f['per_seed'][0]:.1f} / "
              f"{f['per_seed'][1]:.1f}  mean {f['mean']:.2f} ± {f['std']:.2f}  [{tag}]")
    sel = out["candidates"][a.selected]["test"]
    print("selected, other columns: " + "  ".join(f"{k} {v['mean']:.2f}±{v['std']:.2f}" for k, v in sel.items()))


if __name__ == "__main__":
    main()

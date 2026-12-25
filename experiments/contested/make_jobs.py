"""Write the job lists for run_jobs.py (PLAN.md, "Runs").   python make_jobs.py
Paths follow make_kernel.py: outputs of attached earlier kernels are copied to /kaggle/working/out."""
import json, os

HERE, OUT = os.path.dirname(os.path.abspath(__file__)), "/kaggle/working/out"
DATA = "/kaggle/input/gqa-contested"       # a private dataset holding the unified files; adjust if named differently
# hub ids and GB per job (4-bit weights + 12k-token cache; the 8B figures are estimates, check them in the debugging run)
PANEL = {"qwen3_1p7b": ("Qwen/Qwen3-1.7B", 4.0), "qwen3_4b": (None, 5.45), "qwen3_8b": ("Qwen/Qwen3-8B", 9.5),
         "phi4_mini": ("microsoft/Phi-4-mini-instruct", 6.5), "smollm3_3b": ("HuggingFaceTB/SmolLM3-3B", 5.45),
         "granite33_8b": ("ibm-granite/granite-3.3-8b-instruct", 9.5)}
B2 = {"b2_s0": f"{OUT}/tr_w_ea", "b2_s1": f"{OUT}/tr_w_ea_s1"}
B4 = {"b4_s0": f"{OUT}/tr_wh_tea", "b4_s1": f"{OUT}/tr_wh_tea_s1"}


def doc(name, data, mem=5.45, model=None, adapter=None, shards=2, extra=()):
    js = []
    for i in range(shards):
        a = ["--data", data, "--shard", f"{i}/{shards}", "--out", f"{OUT}/{name}"]
        a += ["--model", model] if model else []
        a += ["--adapter", adapter] if adapter else []
        js.append({"name": f"{name}_{i}of{shards}", "module": "infer_doc", "mem": mem, "args": [*a, *extra]})
    return js


def train_a(s):
    n = f"w_a_s{s}"
    return [{"name": f"tr_{n}", "module": "train", "mem": 9.0, "gpu": s,
             "args": ["--ctx", "W", "--fmt", "A", "--n", "1200", "--seed", str(s), "--cap", "12000", "--out", f"{OUT}/tr_{n}"]},
            {"name": f"ev_{n}", "module": "infer", "mem": 5.45, "gpu": s, "after": [f"tr_{n}"],
             "args": ["--split", "dev", "--ctx", "W", "--fmt", "A", "--adapter", f"{OUT}/tr_{n}", "--out", f"{OUT}/ev_{n}"]}]


def b4(name, adapter, shards=2):
    # infer.py has no holdout switch: the full test set is asked for and the 500 old questions are dropped when scoring
    return [{"name": f"full_{name}_{i}of{shards}", "module": "infer", "mem": 5.45,
             "args": ["--split", "test", "--n", "1451", "--ctx", "WH", "--fmt", "TEA", "--adapter", adapter,
                      "--shard", f"{i}/{shards}", "--out", f"{OUT}/full_{name}"]} for i in range(shards)]


def panel(tag, data, extra=()):
    return [j for k, (m, mem) in PANEL.items() for j in doc(f"{tag}_{k}", data, mem, m, extra=extra)]


base = {"b2_s0": f"{OUT}/ev_w_ea/preds_dev_*.jsonl", "b2_s1": f"{OUT}/ev_w_ea_s1/preds_dev_*.jsonl"}
noun = ("--noun", "document")
JOBS = {
    "smoke": doc("smoke_doc", "qasper:dev", adapter=B2["b2_s0"], shards=1, extra=("--limit", "5")) +
             doc("smoke_del", "qasper:dev", adapter=B2["b2_s0"], shards=1, extra=("--limit", "10", "--base", base["b2_s0"])),
    "no_citation": train_a(0) + train_a(1),
    "deletion_dev": [j for k, ad in B2.items() for j in doc(f"del_{k}", "qasper:dev", adapter=ad, extra=("--base", base[k]))] +
                    doc("del_zs", "qasper:dev", extra=("--base", f"{OUT}/zs_w_ea/preds_dev_*.jsonl")),
    "debug_panel": panel("dbg_nq", f"{DATA}/nq_debug.jsonl", noun),
    "holdout_tuned": [j for k, ad in B2.items() for j in doc(f"hold_{k}", "qasper:test_holdout", adapter=ad)] +
                     [j for k, ad in B4.items() for j in b4(k, ad)],
    "holdout_panel": panel("hold", "qasper:test_holdout"),
}
for ds in ("nq", "privacyqa"):
    f = f"{DATA}/{ds}_eval.jsonl"
    JOBS[f"other_{ds}"] = panel(ds, f, noun) + [j for k, ad in B2.items() for j in doc(f"{ds}_{k}", f, adapter=ad, extra=noun)]

os.makedirs(f"{HERE}/jobs", exist_ok=True)
for name, js in JOBS.items():
    assert len({j["name"] for j in js}) == len(js)
    json.dump(js, open(f"{HERE}/jobs/{name}.json", "w"), indent=1)
    print(name, len(js))

"""Write jobs/s2.json from session 1's status: resume whatever s1 left unfinished, train seed 1 of both readers,
run test inference of seeds 0 and 1 (test predictions are only scored at the final, once-only evaluation), and, last
in priority, dev inference of seed 1 so its decision layer can be fitted on its own dev predictions.

  python jobs/make_s2.py S1_OUT/status.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
O = "/kaggle/working/out"
TR, IN = 8.9, 5.45
READERS = {"w_ea": ("W", "EA", 0), "wh_tea": ("WH", "TEA", 1)}      # name -> ctx, fmt, GPU for its training

status = json.load(open(sys.argv[1]))["jobs"]
s1 = {j["name"]: j for j in json.load(open(f"{HERE}/s1.json"))}
jobs = []


def unfinished(name):
    return status.get(name, {}).get("state") != "done"


def names():
    return {j["name"] for j in jobs}


# 1. resume s1 training that did not finish (checkpoints come with the s1 output), then its unfinished inference
for name, j in s1.items():
    if j["module"] == "train" and unfinished(name):
        jobs.append(j)
tail = []          # unfinished zero-shot runs go last: lowest priority under the GPU-hour budget
for name, j in s1.items():
    if j["module"] == "infer" and unfinished(name):
        if name.startswith("zs_"):
            tail.append(j)
            continue
        j = dict(j)
        j["after"] = [d for d in j.get("after", []) if d in names()]
        if not j["after"]:
            j.pop("after")
        jobs.append(j)

# 2. seed 1 of both readers (start when their GPU has room for a training job)
for r, (ctx, fmt, gpu) in READERS.items():
    jobs.append({"name": f"tr_{r}_s1", "module": "train", "mem": TR, "gpu": gpu,
                 "args": ["--ctx", ctx, "--fmt", fmt, "--n", "1200", "--seed", "1", "--cap", "12000",
                          "--out", f"{O}/tr_{r}_s1"]})


def eval_job(split, name, ctx, fmt, adapter, shard, after):
    j = {"name": f"{name}_{shard.replace('/', 'of')}", "module": "infer", "mem": IN,
         "args": ["--split", split, "--ctx", ctx, "--fmt", fmt, "--cap", "12000", "--adapter", f"{O}/{adapter}",
                  "--shard", shard, "--out", f"{O}/{name}"]}
    after = [d for d in after if d in names()]
    if after:
        j["after"] = after
    return j


# 3. test inference (500 questions): seed 0 (adapters from s1) while seed 1 trains, then seed 1; two shards each
for r, (ctx, fmt, _) in READERS.items():
    for sh in ("0/2", "1/2"):
        jobs.append(eval_job("test", f"te_{r}_s0", ctx, fmt, f"tr_{r}", sh, [f"tr_{r}"]))
for r, (ctx, fmt, _) in READERS.items():
    for sh in ("0/2", "1/2"):
        jobs.append(eval_job("test", f"te_{r}_s1", ctx, fmt, f"tr_{r}_s1", sh, [f"tr_{r}_s1"]))
# 4. dev inference of seed 1 (1005 questions), four shards each so both GPUs can share the work at the end
for r, (ctx, fmt, _) in READERS.items():
    for k in range(4):
        jobs.append(eval_job("dev", f"ev_{r}_s1", ctx, fmt, f"tr_{r}_s1", f"{k}/4", [f"tr_{r}_s1"]))

jobs += tail
json.dump(jobs, open(f"{HERE}/s2.json", "w"), indent=1)
print(len(jobs), "jobs:", ", ".join(j["name"] for j in jobs))

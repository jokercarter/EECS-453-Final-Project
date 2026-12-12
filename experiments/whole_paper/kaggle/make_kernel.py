"""Build the Kaggle dataset folder and kernel folders (run locally).

  python make_kernel.py dataset OUT_DIR                 # data + retriever lists + current adapters (static)
  python make_kernel.py kernel  OUT_DIR PHASE JOBS.json [--hours 11.6] [--sources user/kernel ...]
The kernel script embeds the code (gqa/ + run_jobs.py) as a base64 tarball, installs pinned packages, finds the
dataset and the model under /kaggle/input, and runs the jobs with run_jobs.py. Everything is private.
"""
import base64, io, json, os, shutil, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("GQA_ROOT", os.path.join(HERE, "..", "..", "..", "work"))   # local data folder (see README)
USER = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
DATASET = f"{USER}/gqa-wholepaper"
MODEL_SRC = "qwen-lm/qwen-3/Transformers/4b/1"
PINS = ["transformers==5.24.1", "peft==0.22.0", "bitsandbytes==0.50.2", "accelerate==1.16.0"]


def dataset(out):
    os.makedirs(out, exist_ok=True)
    for sub, files in {
        "data": [f"{R}/data/qasper_{s}.jsonl" for s in ("train", "dev", "test", "corpus")] + [f"{R}/data/qasper_titles.json"],
        "index": [f"{R}/index/ret_qasper_{s}_rerank.json" for s in ("train", "dev", "test")] +
                 [f"{R}/index/ret_qasper_{s}_w3-llm+ce2.json" for s in ("dev", "test")],
    }.items():
        os.makedirs(f"{out}/{sub}", exist_ok=True)
        for f in files:
            shutil.copy2(f, f"{out}/{sub}/")
    for a in ("qlora_raft_2ds", "qlora_raft_2ds_s1"):
        d = f"{out}/adapters/{a}"
        os.makedirs(d, exist_ok=True)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(f"{R}/adapters/{a}/{f}", d)
    json.dump({"title": "gqa-wholepaper", "id": DATASET, "licenses": [{"name": "CC-BY-4.0"}]},
              open(f"{out}/dataset-metadata.json", "w"), indent=1)
    print("dataset folder", out)


def code_b64():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in sorted(os.listdir(f"{HERE}/gqa")):
            if f.endswith(".py"):
                t.add(f"{HERE}/gqa/{f}", arcname=f"gqa/{f}")
        t.add(f"{HERE}/run_jobs.py", arcname="run_jobs.py")
    return base64.b64encode(buf.getvalue()).decode()


MAIN = r'''
import base64, glob, io, json, os, subprocess, sys, tarfile, time
T0 = time.time()
PHASE = __PHASE__
JOBS = json.loads(__JOBS__)
PINS = __PINS__
CODE = "/kaggle/working/code"
os.makedirs(CODE, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(__CODE__)), mode="r:gz").extractall(CODE)


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


sh(["nvidia-smi"])
if sh([sys.executable, "-m", "pip", "install", "-q", *PINS]):
    sh([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "bitsandbytes", "accelerate"])


def find(pattern, pred=lambda p: True):
    hits = [p for p in glob.glob(pattern, recursive=True) if pred(p)]
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


data = os.path.dirname(find("/kaggle/input/**/qasper_train.jsonl"))
index = os.path.dirname(find("/kaggle/input/**/ret_qasper_dev_rerank.json"))
adapters = os.path.dirname(os.path.dirname(find("/kaggle/input/**/qlora_raft_2ds/adapter_config.json")))
model = os.path.dirname(find("/kaggle/input/**/config.json",
                             lambda p: "qwen" in p.lower() and "/4b/" in p.lower() and "base" not in p.lower()))
env = dict(os.environ, GQA_DATA=data, GQA_INDEX=index, GQA_ADAPTERS=adapters, GQA_MODEL=model, GQA_DTYPE="fp16",
           GQA_PREV="/kaggle/input", TOKENIZERS_PARALLELISM="false")
print(json.dumps({"phase": PHASE, "data": data, "index": index, "adapters": adapters, "model": model}), flush=True)
import shutil
for prev in sorted(glob.glob("/kaggle/input/**/out/status.json", recursive=True)):
    # outputs of an earlier session (attached as a kernel source): copy them so training resumes from its checkpoint,
    # inference skips finished questions and finished jobs are skipped
    src = os.path.dirname(prev)
    print("resuming from", src, flush=True)
    shutil.copytree(src, "/kaggle/working/out", dirs_exist_ok=True, ignore=shutil.ignore_patterns("logs", "status.json"))
json.dump(JOBS, open("/kaggle/working/jobs.json", "w"), indent=1)
left = __HOURS__ - (time.time() - T0) / 3600
rc = subprocess.run([sys.executable, f"{CODE}/run_jobs.py", "--jobs", "/kaggle/working/jobs.json",
                     "--out", "/kaggle/working/out", "--deadline_h", f"{left - 1.2:.2f}", "--kill_h", f"{left - 0.2:.2f}"],
                    env=env).returncode
print("run_jobs exit", rc, flush=True)
'''


def kernel(out, phase, jobs_path, sources=(), hours=11.6):
    """hours: session length budget (Kaggle stops at 12 h); no job starts after hours - 1.2, all stop at hours - 0.2."""
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(jobs_path))
    src = (MAIN.replace("__PHASE__", json.dumps(phase)).replace("__JOBS__", repr(json.dumps(jobs)))
           .replace("__HOURS__", f"{hours:.2f}")
           .replace("__PINS__", json.dumps(PINS)).replace("__CODE__", repr(code_b64())))
    open(f"{out}/main.py", "w", encoding="utf-8").write(src)
    meta = {"id": f"{USER}/gqa-{phase}", "title": f"gqa-{phase}", "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [DATASET], "kernel_sources": list(sources),
            "competition_sources": [], "model_sources": [MODEL_SRC], "machine_shape": "NvidiaTeslaT4"}
    json.dump(meta, open(f"{out}/kernel-metadata.json", "w"), indent=1)
    print("kernel folder", out, "->", meta["id"], f"({len(jobs)} jobs)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dataset":
        dataset(sys.argv[2])
    else:
        hours = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 11.6
        srcs = []
        if "--sources" in sys.argv:
            for x in sys.argv[sys.argv.index("--sources") + 1:]:
                if x.startswith("--"):
                    break
                srcs.append(x)
        kernel(sys.argv[2], sys.argv[3], sys.argv[4], srcs, hours)

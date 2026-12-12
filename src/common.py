"""Shared paths and small helpers."""
import json, os, random

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Large files (raw and prepared data, retrieval rankings, per-run predictions, models, adapters) live under GQA_ROOT.
# Default: work/ inside this repository, which ships the saved test rankings and predictions (see README).
ROOT = os.environ.get("GQA_ROOT", os.path.join(PROJ, "work")).replace("\\", "/")
DATA = f"{ROOT}/data"
INDEX = f"{ROOT}/index"
RUNS = f"{ROOT}/runs"
ADAPTERS = f"{ROOT}/adapters"
RESULTS = f"{PROJ}/results"
FIGS = f"{PROJ}/figures"
for d in [INDEX, RUNS, ADAPTERS, RESULTS, FIGS]:
    os.makedirs(d, exist_ok=True)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DATASETS = ["obqa", "qasper", "md2d"]
LABELS = ["A", "B", "C", "D"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_split(ds, split):
    return load_jsonl(f"{DATA}/{ds}_{split}.jsonl")


def load_corpus(ds):
    return {p["pid"]: p for p in load_jsonl(f"{DATA}/{ds}_corpus.jsonl")}


def passage_str(p):
    return f"{p['title']}: {p['text']}" if p.get("title") else p["text"]


def sample(rows, n, seed=0):
    if n is None or n >= len(rows):
        return list(rows)
    r = list(rows)
    random.Random(seed).shuffle(r)
    return r[:n]


def md2d_query(ex, n_hist=2):
    """Current user turn followed by the previous n_hist turns, most recent first."""
    parts = [ex["question"]]
    for t in ex["history"][::-1][:n_hist]:
        parts.append(f"{t['role']}: {t['text']}")
    return " || ".join(parts)

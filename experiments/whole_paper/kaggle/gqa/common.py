"""Paths (from environment variables, so the same code runs locally and on Kaggle) and small helpers.
QASPER only. `sample` is identical to src/common.py so the dev / test / train samples match the earlier runs."""
import collections, functools, glob, hashlib, json, os, random, re

_ROOT = os.environ.get("GQA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "work"))
DATA = os.environ.get("GQA_DATA", os.path.join(_ROOT, "data"))
INDEX = os.environ.get("GQA_INDEX", os.path.join(_ROOT, "index"))
ADAPTERS = os.environ.get("GQA_ADAPTERS", os.path.join(_ROOT, "adapters"))
MODEL = os.environ.get("GQA_MODEL", "Qwen/Qwen3-4B")
N_EVAL = {"dev": 1005, "test": 500}
MY_RET = "w3-llm+ce2"      # my retriever for QASPER (results/best_retriever_w3.json)
STD_RET = "rerank"         # standard retriever: hybrid BM25 + bge-small, off-the-shelf MiniLM reranker


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sample(rows, n, seed=0):
    if n is None or n >= len(rows):
        return list(rows)
    r = list(rows)
    random.Random(seed).shuffle(r)
    return r[:n]


def load_split(split):
    return load_jsonl(f"{DATA}/qasper_{split}.jsonl")


def eval_rows(split, n=None):
    """The evaluation sample used by every earlier run: sample(split, N, seed=0)."""
    return sample(load_split(split), n or N_EVAL[split], seed=0)


@functools.lru_cache(None)
def corpus():
    return {p["pid"]: p for p in load_jsonl(f"{DATA}/qasper_corpus.jsonl")}


@functools.lru_cache(None)
def papers():
    """paper id -> its passages in document order (paragraphs, then figure/table captions, as numbered in the data)."""
    by = collections.defaultdict(list)
    for pid, p in corpus().items():
        by[pid.split("::")[0]].append(p)
    for v in by.values():
        v.sort(key=lambda p: int(p["pid"].rsplit("::p", 1)[1]))
    return dict(by)


@functools.lru_cache(None)
def titles():
    return load_json(f"{DATA}/qasper_titles.json")


def paper_of(ex):
    return ex["corpus"].split(":", 1)[1]


@functools.lru_cache(None)
def ret_lists(split, name):
    path = f"{INDEX}/ret_qasper_{split}_{name}.json"
    return load_json(path) if os.path.exists(path) else {}


def code_hash():
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(f"{here}/*.py")):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def env_info():
    import importlib, platform
    info = {"python": platform.python_version(), "code_hash": code_hash(), "model": MODEL}
    for m in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            info[m] = importlib.import_module(m).__version__
        except Exception as e:          # record, do not fail
            info[m] = f"missing ({type(e).__name__})"
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
            info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info

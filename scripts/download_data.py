"""Download the raw datasets and the model checkpoints used in this project (all public, from the Hugging Face Hub).

  python scripts/download_data.py            # raw parquet files -> $GQA_ROOT/raw (default: work/raw), about 43 MB
  python scripts/download_data.py --models   # also the five models into the Hugging Face cache (Qwen3-4B is ~8 GB)
  python scripts/download_data.py --check    # only check that the remote files exist with the expected sizes

The dataset files are pinned to the commits that were downloaded for the runs; each one is checked against the
size of the original file. src/prepare_data.py then turns them into the common JSONL format under $GQA_ROOT/data.
"""
import argparse, os, shutil, sys

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url, snapshot_download

ROOT = os.environ.get("GQA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
RAW = os.path.join(ROOT, "raw")

OBQA = ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454")
QASPER = ("allenai/qasper", "06806e4608976fc2fac0a090ac425d5b2b29caf4")          # refs/convert/parquet
MD2D = ("IBM/multidoc2dial", "d79fa05a7bc89f2fae00b8ac6d82593771b74c96")         # refs/convert/parquet
# (repo, commit, path in the repo, file name under raw/, size in bytes)
FILES = [
    (*OBQA, "additional/train-00000-of-00001.parquet", "openbookqa/additional__train-00000-of-00001.parquet", 635446),
    (*OBQA, "additional/validation-00000-of-00001.parquet", "openbookqa/additional__validation-00000-of-00001.parquet", 75882),
    (*OBQA, "additional/test-00000-of-00001.parquet", "openbookqa/additional__test-00000-of-00001.parquet", 72461),
    (*QASPER, "qasper/train/0000.parquet", "qasper/qasper__train__0000.parquet", 14374550),
    (*QASPER, "qasper/validation/0000.parquet", "qasper/qasper__validation__0000.parquet", 4749127),
    (*QASPER, "qasper/test/0000.parquet", "qasper/qasper__test__0000.parquet", 7074873),
    # MultiDoc2Dial was the third dataset of the early experiments; prepare_data.py and the hard-negative mining in
    # retrieval_ft.py still read it, but the final systems are trained and tested on OpenBookQA and QASPER only.
    (*MD2D, "document_domain/train/0000.parquet", "multidoc2dial/document_domain__train__0000.parquet", 6566533),
    (*MD2D, "multidoc2dial/train/0000.parquet", "multidoc2dial/multidoc2dial__train__0000.parquet", 7890922),
    (*MD2D, "multidoc2dial/validation/0000.parquet", "multidoc2dial/multidoc2dial__validation__0000.parquet", 1763268),
]
# models and the commits used in the runs
MODELS = [
    ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also download the models into the Hugging Face cache")
    ap.add_argument("--check", action="store_true", help="only check the remote files, download nothing")
    a = ap.parse_args()
    ok = True
    for repo, rev, path, name, size in FILES:
        if a.check:
            meta = get_hf_file_metadata(hf_hub_url(repo, path, repo_type="dataset", revision=rev))
            good = meta.size == size
            print(f"{'ok  ' if good else 'DIFF'} {repo}@{rev[:8]} {path}: {meta.size} bytes (expected {size})")
            ok &= good
            continue
        dst = os.path.join(RAW, name)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            print("exists", dst)
            continue
        src = hf_hub_download(repo, path, repo_type="dataset", revision=rev)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        good = os.path.getsize(dst) == size
        print(f"{'ok  ' if good else 'SIZE DIFFERS'} {dst}")
        ok &= good
    if a.models or a.check:
        api = HfApi()
        for repo, rev in MODELS:
            head = api.model_info(repo).sha
            note = "" if head == rev else f"  (main is now {head[:8]}; the runs used {rev[:8]})"
            if a.check:
                print(f"model {repo}@{rev[:8]}{note}")
                continue
            # download the branch head so the models load by name offline (HF_HUB_OFFLINE=1 in the scripts)
            snapshot_download(repo)
            print(f"model {repo} cached{note}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

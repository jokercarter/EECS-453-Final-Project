"""Paired bootstrap significance tests for grounded QA runs."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import *


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Estimate a paired mean difference with a nonparametric bootstrap."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("a and b must be one-dimensional")
    if len(a) != len(b):
        raise ValueError("a and b must have equal length")
    if len(a) == 0:
        raise ValueError("a and b must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(a), size=(n_boot, len(a)))
    boot_diff = b[indices].mean(axis=1) - a[indices].mean(axis=1)

    diff = float(b.mean() - a.mean())
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    frac_le_zero = float(np.mean(boot_diff <= 0))
    frac_ge_zero = float(np.mean(boot_diff >= 0))
    p = min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero))
    return {
        "diff": diff,
        "lo": float(lo),
        "hi": float(hi),
        "p": float(p),
    }


def _prediction_path(tag, ds, ctx):
    ctxfile = ctx.replace(":", "-").replace("@", "_")
    return os.path.join(RUNS, tag, f"{ds}_test_{ctxfile}.jsonl")


def load_scores(tag, ds, ctx):
    """Load per-example scores keyed by prediction ID."""
    score_key = "correct" if ds == "obqa" else "f1"
    rows = load_jsonl(_prediction_path(tag, ds, ctx))
    return {row["id"]: float(row[score_key]) for row in rows}


def compare(ds, run_a, run_b):
    """Compare two runs on the sorted intersection of their prediction IDs."""
    tag_a, ctx_a = run_a
    tag_b, ctx_b = run_b
    scores_a = load_scores(tag_a, ds, ctx_a)
    scores_b = load_scores(tag_b, ds, ctx_b)
    ids = sorted(set(scores_a).intersection(scores_b))
    if not ids:
        raise ValueError(f"no shared prediction IDs for {ds}")

    a = np.asarray([scores_a[item_id] for item_id in ids], dtype=float)
    b = np.asarray([scores_b[item_id] for item_id in ids], dtype=float)
    result = paired_bootstrap(a, b)
    result["n"] = len(ids)
    result["a_mean"] = float(a.mean() * 100.0)
    result["b_mean"] = float(b.mean() * 100.0)
    for key in ("diff", "lo", "hi"):
        result[key] = float(result[key] * 100.0)
    return result


COMPARISONS = [
    ("B vs A (retrieval, base model)", ("base", "none"), ("base", "best@3")),
    ("C vs A (fine-tuning, no retrieval)", ("base", "none"), ("qlora_ret", "none")),
    ("D vs B (fine-tuning, with retrieval)", ("base", "best@3"), ("qlora_ret", "best@3")),
    ("D vs C (retrieval, fine-tuned model)", ("qlora_ret", "none"), ("qlora_ret", "best@3")),
    (
        "RAFT vs retrieved-context training, k=3",
        ("qlora_ret", "best@3"),
        ("qlora_raft", "best@3"),
    ),
    (
        "RAFT vs retrieved-context training, no retrieval",
        ("qlora_ret", "none"),
        ("qlora_raft", "none"),
    ),
    (
        "RAFT vs retrieved-context training, gold passages",
        ("qlora_ret", "oracle:best@3"),
        ("qlora_raft", "oracle:best@3"),
    ),
    ("RAFT D vs B", ("base", "best@3"), ("qlora_raft", "best@3")),
    ("best retriever vs BM25 (base)", ("base", "bm25@3"), ("base", "best@3")),
    ("best retriever vs BM25 (RAFT)", ("qlora_raft", "bm25@3"), ("qlora_raft", "best@3")),
    (
        "gold vs retrieved passages (RAFT)",
        ("qlora_raft", "best@3"),
        ("qlora_raft", "oracle:best@3"),
    ),
]


def _format_p(value):
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def main():
    all_results = {}
    for ds in ["obqa", "qasper", "md2d"]:
        ds_results = {}
        for name, run_a, run_b in COMPARISONS:
            paths = [_prediction_path(tag, ds, ctx) for tag, ctx in (run_a, run_b)]
            missing = [path for path in paths if not os.path.isfile(path)]
            if missing:
                print(f"Skipping {ds} / {name}: missing file(s): {', '.join(missing)}")
                continue
            ds_results[name] = compare(ds, run_a, run_b)
        all_results[ds] = ds_results

        print(f"\n### {ds}")
        print("| comparison | A mean | B mean | diff | 95% CI | p |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, result in ds_results.items():
            ci = f"[{result['lo']:.1f}, {result['hi']:.1f}]"
            print(
                f"| {name} | {result['a_mean']:.1f} | {result['b_mean']:.1f} | "
                f"{result['diff']:.1f} | {ci} | {_format_p(result['p'])} |"
            )

    save_json(all_results, os.path.join(RESULTS, "significance.json"))


if __name__ == "__main__":
    main()

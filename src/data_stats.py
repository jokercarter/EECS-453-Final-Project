"""Dataset statistics for the report (sizes, lengths, corpus sizes, answer types)."""
import os, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np


def wlen(s):
    return len(s.split())


stats = {}
for ds in DATASETS:
    corpus = load_corpus(ds)
    d = {"passages": len(corpus), "passage_words_median": float(np.median([wlen(p["text"]) for p in corpus.values()]))}
    if ds == "qasper":
        per = collections.Counter(p["corpus"] for p in corpus.values())
        d["papers"] = len(per); d["passages_per_paper_median"] = float(np.median(list(per.values())))
    for split in ["train", "dev", "test"]:
        rows = load_split(ds, split)
        s = {"n": len(rows), "q_words": float(np.mean([wlen(r["question"]) for r in rows])),
             "ans_words": float(np.mean([wlen(r["target"]) for r in rows])),
             "with_gold": float(np.mean([bool(r["gold_pids"]) for r in rows]))}
        if ds == "qasper":
            s["types"] = dict(collections.Counter(r["answer_type"] for r in rows))
            s["papers"] = len({r["corpus"] for r in rows})
        if ds == "md2d":
            s["dialogues"] = len({r["dialogue"] for r in rows})
            s["hist_turns"] = float(np.mean([len(r["history"]) for r in rows]))
            s["domains"] = dict(collections.Counter(r["domain"] for r in rows))
        d[split] = s
    stats[ds] = d
save_json(stats, f"{RESULTS}/data_stats.json")
for ds, d in stats.items():
    print(ds, {k: v for k, v in d.items() if k not in ("train", "dev", "test")})
    for sp in ["train", "dev", "test"]:
        print("   ", sp, d[sp])

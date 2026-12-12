"""Build the training files for the comparison, from the sampled solutions of sample_hard.py.

  star    (C, main method) difficulty-aware self-training, as in STaR / AdaSTaR / HS-STaR: every question the model
          sometimes gets wrong (0 < solve rate < 1), never-solved questions it solved once given the gold answer as a
          hint (STaR rationalization; at most --hint_ratio times as many as the sometimes-solved ones), and
          always-solved questions up to --easy_frac of the total (mixed difficulty, Bauer et al.).
          Target: one of the model's own correct, complete solutions per question, picked at random.
  rft     (B) rejection-sampling fine-tuning (Yuan et al. 2023): all distinct correct, complete solutions of the
          questions the model solved by itself (several per question), drawn uniformly down to star's row count.
  human   (D) star's questions and prompts, but where the dataset has a human-written solution (MATH, Omni-MATH,
          MuSiQue's question decomposition) that solution is the target; SuperGPQA has none and keeps star's target.
  answer  (A, optional control) star's questions with the direct prompt and only the final answer as target.

All files have the same number of rows per set, so every version trains for the same number of steps.
Output: DATA/hard_sft/{star,rft,human,answer}_train.jsonl (fields id, source, user, target, kind) + build_stats.json.
Usage: python src/build_sft.py --sets supergpqa,omnimath,math,musique
"""
import argparse, os, re, sys, random
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_hard import HARD, MATH_SETS, mc_prompt, math_prompt, last_boxed

OUT = f"{DATA}/hard_sft"
MUSIQUE_COT = "Think step by step, then finish with a line \"Answer: <short answer>\"."
MUSIQUE_DIRECT = "Answer with a short phrase only (a name, date, number, or place)."


def human_solution(ex, src):
    e = (ex.get("explanation") or "").strip()
    if not e:
        return None
    if src == "gsm8k":
        e = re.sub(r"<<[^>]*>>", "", e)
        return f"{e}\n\nThe final answer is $\\boxed{{{ex['answer']}}}$."
    if src in MATH_SETS:                        # math, omnimath: keep the solution, make sure it ends in \boxed{}
        return e if last_boxed(e) is not None else f"{e}\n\nThe final answer is $\\boxed{{{ex['answer']}}}$."
    return f"{e}\nAnswer: {ex['answer']}"


_DECOMP = {}


def musique_decomp(qid):
    """Question decomposition [(sub-question, answer), ...] from the raw MuSiQue training file."""
    if not _DECOMP:
        import pandas as pd
        d = pd.read_parquet(f"{ROOT}/raw/hard/dgslibisey_MuSiQue/default__train__0000.parquet",
                            columns=["id", "question_decomposition"])
        for i, dec in zip(d["id"], d["question_decomposition"]):
            _DECOMP["musique-" + i] = [(x["question"], x["answer"]) for x in dec]
    return _DECOMP.get(qid)


def musique_steps(ex):
    """Worked solution from the decomposition: "#1" in a later sub-question is replaced by the first answer."""
    dec = musique_decomp(ex["id"])
    if not dec:
        return None
    answers, lines = [], []
    for i, (q, ans) in enumerate(dec, 1):
        q = re.sub(r"#(\d+)", lambda m: answers[int(m.group(1)) - 1] if int(m.group(1)) <= len(answers) else m.group(0),
                   q.strip())
        q = q.replace(" >> ", ": ")
        answers.append(ans.strip())
        lines.append(f"Step {i}: {q} -> {ans.strip()}")
    return "\n".join(lines) + f"\nAnswer: {ex['answer']}"


def own_target(r, rng):
    """One of the model's own correct, complete solutions (or the hinted one for never-solved questions)."""
    if r["solve_rate"] > 0:
        good = [s for s in r["samples"] if s["correct"] and not s["cut"]]
        return rng.choice(good)["text"] if good else None
    h = r.get("hinted") or {}
    return h["text"] if h.get("correct") and not h.get("cut") else None


def direct(ex, r, src):
    if src == "musique":
        assert r["user"].endswith(MUSIQUE_COT)
        return r["user"][: -len(MUSIQUE_COT)] + MUSIQUE_DIRECT, ex["answer"]
    if src in MATH_SETS:
        return math_prompt(ex, "direct"), f"$\\boxed{{{ex['answer']}}}$"
    return mc_prompt(ex, "direct"), ex["answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--easy_frac", type=float, default=0.25)
    ap.add_argument("--hint_ratio", type=float, default=1.0)
    a = ap.parse_args()
    files = {k: [] for k in ["star", "rft", "human", "answer"]}
    stats = {}
    for name in a.sets.split(","):
        rng = random.Random(0)
        recs = load_jsonl(f"{OUT}/samples_{name}.jsonl")
        full = {ex["id"]: ex for ex in load_jsonl(f"{HARD}/{name}_train.jsonl")}
        for r in recs:
            r["_own"] = own_target(r, rng)
        usable = [r for r in recs if r["_own"] is not None]
        mid = [r for r in usable if 0 < r["solve_rate"] < 1]
        hinted_all = [r for r in usable if r["solve_rate"] == 0]
        # hint-rescued solutions can be after-the-fact justifications of a given letter, so they are capped at the
        # number of sometimes-solved questions (they still lift the share of hard questions well above RFT's)
        hinted = rng.sample(hinted_all, min(len(hinted_all), int(a.hint_ratio * len(mid))))
        easy = [r for r in usable if r["solve_rate"] == 1]
        n_easy = min(len(easy), int(round(a.easy_frac / (1 - a.easy_frac) * (len(mid) + len(hinted)))))
        star = mid + hinted + rng.sample(easy, n_easy)
        # RFT: every distinct correct, complete solution of every self-solved question (Yuan et al. 2023), drawn
        # uniformly down to star's size. Questions the model always solves give up to 4 rows each, so RFT leans to
        # easy questions, which is the natural behaviour the difficulty-aware selection is meant to correct.
        pool_rft = []
        for r in usable:
            if r["solve_rate"] > 0:
                seen = set()
                for s in r["samples"]:
                    if s["correct"] and not s["cut"] and s["text"] not in seen:
                        seen.add(s["text"])
                        pool_rft.append((r, s["text"]))
        rft = rng.sample(pool_rft, min(len(star), len(pool_rft)))
        n_human = 0
        for r in star:
            ex = full[r["id"]]
            files["star"].append({"id": r["id"], "source": name, "user": r["user"], "target": r["_own"],
                                  "kind": "own" if r["solve_rate"] > 0 else "own_hinted"})
            hum = musique_steps(ex) if name == "musique" else human_solution(ex, name)
            n_human += hum is not None
            files["human"].append({"id": r["id"], "source": name, "user": r["user"], "target": hum or r["_own"],
                                   "kind": "human" if hum else "own"})
            du, dt = direct(ex, r, name)
            files["answer"].append({"id": r["id"], "source": name, "user": du, "target": dt, "kind": "answer"})
        for r, text in rft:
            files["rft"].append({"id": r["id"], "source": name, "user": r["user"], "target": text, "kind": "own"})
        tok = lambda rows: round(sum(len(x["target"]) for x in rows) / max(1, len(rows)))
        stats[name] = {"pool": len(recs), "mean_solve_rate": round(sum(r["solve_rate"] for r in recs) / len(recs), 3),
                       "never": sum(r["solve_rate"] == 0 for r in recs), "sometimes": len(mid),
                       "always": sum(r["solve_rate"] == 1 for r in recs), "hint_solved": len(hinted_all),
                       "star_hinted": len(hinted), "star": len(star), "star_easy": n_easy,
                       "rft": len(rft), "rft_pool": len(pool_rft), "rft_questions": len({r["id"] for r, _ in rft}),
                       "rft_mean_solve_rate": round(sum(r["solve_rate"] for r, _ in rft) / max(1, len(rft)), 3),
                       "star_mean_solve_rate": round(sum(r["solve_rate"] for r in star) / max(1, len(star)), 3),
                       "human_targets": n_human, "mean_target_chars_star": tok(files["star"][-len(star):] if star else []),
                       "mean_target_chars_human": tok(files["human"][-len(star):] if star else [])}
        print(name, stats[name], flush=True)
    for k, rows in files.items():
        random.Random(1).shuffle(rows)
        with open(f"{OUT}/{k}_train.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(k, len(rows))
    save_json(stats, f"{OUT}/build_stats.json")


if __name__ == "__main__":
    main()

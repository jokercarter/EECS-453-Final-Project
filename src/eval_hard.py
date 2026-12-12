"""Tests on the harder question sets in data/hard (built by prepare_hard.py), with or without an adapter.

Modes
  direct  multiple choice: probability of each option letter after the question (one forward pass, no text);
          math (gsm8k, math): the model writes only the final answer.
  cot     the model writes its working first (Qwen3 non-thinking mode), then the answer
          ("Answer: X" for multiple choice, \\boxed{...} for math). The answer is read from the end of the text.
  think   as cot, but with Qwen3's built-in thinking mode on (long reasoning inside <think>...</think>).
  musique multi-hop questions over 20 paragraphs: --ctx none | gold (the supporting paragraphs only)
          | rerank (top --k of the 20 by the cross-encoder) | all (all 20 paragraphs). Exact match / token F1.
  research open research questions (ResearchQA): the model writes a ~200-word answer; the untrained model then
          answers Yes/No for each of the question's rubric items; score = share of rubric items satisfied.

Per-question outputs go to RUNS/hard/<tag>/<mode>[_<ctx>]_<set>.jsonl and a summary to results/hard_<tag>.json.
Usage: python src/eval_hard.py --mode direct --sets aqua,tal,mmlu_pro [--n 500] [--adapter PATH] [--tag base]
"""
import argparse, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from metrics import exact_match, token_f1

HARD = f"{DATA}/hard"
MC_SETS = ["aqua", "tal", "scienceqa", "ecqa", "sciq", "qasc", "arc_challenge", "mmlu_pro", "gaokao", "supergpqa"]
MATH_SETS = ["gsm8k", "math", "omnimath"]
NUM_SETS = ["theoremqa", "scibench"]          # numeric / true-false / list answers checked with a relative tolerance
LETTERS = "ABCDEFGHIJ"


def load_set(name, split="test", n=None, seed=0):
    return sample(load_jsonl(f"{HARD}/{name}_{split}.jsonl"), n, seed)


def n_options(ex):
    return len(ex["options"]) if ex.get("options") else 4      # gaokao keeps its A-D options inside the question


# ---------------------------------------------------------------- prompts
def mc_body(ex):
    zh = ex["lang"] == "zh"
    s = ("题目：" if zh else "Question: ") + ex["question"].strip()
    if ex.get("options"):
        s += "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(ex["options"]))
    return s


def mc_prompt(ex, mode):
    zh, k = ex["lang"] == "zh", n_options(ex)
    letters = ", ".join(LETTERS[:k])
    if mode == "direct":
        tail = f"只回答正确选项的字母（{letters}）。" if zh else f"Answer with only the letter ({letters}) of the correct option."
    else:
        tail = (f"请逐步推理，最后单独一行写“Answer: X”，X 是正确选项的字母（{letters}）。" if zh else
                f"Think step by step, then finish with a line \"Answer: X\" where X is the letter ({letters}) of the correct option.")
    return mc_body(ex) + "\n" + tail


ANSWER_HINT = {"float": "The answer is a number.", "integer": "The answer is an integer.",
               "bool": "The answer is True or False.", "list of integer": "The answer is a list of integers, like [1, 2].",
               "list of float": "The answer is a list of numbers, like [0.5, 2.1].",
               "option": "The answer is one of the options, written like (a)."}


def math_prompt(ex, mode):
    q = ex["question"].strip()
    if ex["source"] == "theoremqa":
        q += "\n" + ANSWER_HINT.get(ex["meta"]["answer_type"], "")
    elif ex["source"] == "scibench":
        q += "\nPut only the number (no unit) in the box."
    if mode == "direct":
        return q + "\nGive only the final answer inside \\boxed{}, with no working."
    return q + "\nPlease reason step by step, and put your final answer within \\boxed{}."


def research_prompt(ex):
    return ("Answer the research question below as an expert in the field would, in about 200 words. Cover the main "
            "factors, mechanisms and evidence, and say where findings disagree.\n\nQuestion: " + ex["question"].strip())


def judge_prompt(question, response, item):
    return (f"Question: {question}\n\nResponse:\n{response}\n\nRubric item: {item}\n\n"
            "Does the response satisfy this rubric item? Answer Yes or No.")


def musique_prompt(ex, paras, cot=False):
    s = ""
    if paras:
        s = "Paragraphs:\n" + "\n".join(f"[{i}] ({p['title']}) {p['text']}" for i, p in enumerate(paras, 1)) + "\n\n"
    s += f"Question: {ex['question']}\n"
    if cot:
        s += "Think step by step, then finish with a line \"Answer: <short answer>\"."
    else:
        s += "Answer with a short phrase only (a name, date, number, or place)."
    return s


# ---------------------------------------------------------------- answer reading
_ANS = re.compile(r"(?:answer|答案)\s*(?:is|为|是)?\s*[:：]?\s*[\*\(\[]*\s*([A-J])(?![A-Za-z])", re.I)


def strip_think(text):
    """Text after the thinking block (if any)."""
    return text.split("</think>")[-1] if "</think>" in text else text.replace("<think>", "")


def read_letter(text, k):
    t = strip_think(text)
    hits = [m.group(1).upper() for m in _ANS.finditer(t)]
    hits = [h for h in hits if h in LETTERS[:k]]
    if hits:
        return hits[-1]
    m = re.findall(r"\\boxed\{\s*([A-J])\s*\}", t)
    if m and m[-1] in LETTERS[:k]:
        return m[-1]
    m = re.match(r"\s*\(?([A-J])[\.\)\s]", t + " ")              # reply that is just a letter
    return m.group(1) if m and m.group(1) in LETTERS[:k] else None


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for e in range(j, len(text)):
        if text[e] == "{":
            depth += 1
        elif text[e] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:e]
    return None


def _fix_fracs(s):
    r"""\frac12 -> \frac{1}{2}, \frac1{72} -> \frac{1}{72} (from the MATH benchmark's answer normalizer)."""
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub[:1] == "{":
            out += sub
        elif len(sub) < 2:
            return s
        elif sub[1] != "{":
            out += "{" + sub[0] + "}{" + sub[1] + "}" + sub[2:]
        else:
            out += "{" + sub[0] + "}" + sub[1:]
    return out


def norm_math(s):
    """Hendrycks-style normalization of a MATH answer string."""
    if s is None:
        return None
    s = str(s).strip().replace("−", "-")           # Unicode minus sign
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\s*(units?|cm|meters?|inches|feet|degrees|dollars|cents)\s*$", "", s)
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:                       # "x = 5" -> "5"
        s = s.split("=")[-1]
    s = _fix_fracs(s.replace(" ", ""))
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"^\\frac\{(-?\d+)\}\{(\d+)\}$", r"\1/\2", s)         # \frac{a}{b} and a/b compare equal
    s = s.rstrip(".")
    return s


def _num(s):
    try:
        s = s.replace(",", "")
        if re.fullmatch(r"-?\d+/\d+", s):
            a, b = s.split("/")
            return float(a) / float(b)
        return float(s)
    except Exception:
        return None


def math_equal(pred, gold):
    if pred is None:
        return False
    a, b = norm_math(pred), norm_math(gold)
    if a == b:
        return True
    x, y = _num(a), _num(b)
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(y))


def read_math(text, dataset):
    t = strip_think(text)
    b = last_boxed(t)
    if b is None:
        m = re.findall(r"(?:answer|答案)\s*(?:is)?\s*[:：]?\s*\$?([^\n$]+)", t, re.I)
        b = m[-1].strip() if m else None
    if dataset == "gsm8k":
        src = b if b is not None else t
        nums = re.findall(r"-?\d[\d,]*\.?\d*", src)
        return nums[-1].replace(",", "").rstrip(".") if nums else None
    return b


def parse_number(s):
    """A float from an answer string: 1,234.5 / -3/4 / \\frac{3}{4} / 2.5\\times10^{-3} / 2.5e-3 / 45%; None if none."""
    if s is None:
        return None
    t = str(s).replace("−", "-").replace("\\!", "").replace(",", "").replace("$", "").replace("\\left", "").replace("\\right", "")
    t = re.sub(r"\\(text|mathrm|mbox)\{[^}]*\}", "", t).replace("\\%", "").replace("%", "").strip()
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    m = re.fullmatch(r"\s*(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}\s*", t)
    if m:
        try:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        except (ValueError, ZeroDivisionError):
            return None
    m = re.search(r"(-?\d*\.?\d+)\s*(?:\\times|\\cdot|x|\*)\s*10\s*\^\s*\{?\s*(-?\d+)\s*\}?", t)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    m = re.fullmatch(r"\s*(-?\d+)\s*/\s*(\d+)\s*", t)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    nums = re.findall(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?", t)
    return float(nums[0]) if nums else None


def within(pred, gold, rel):
    return pred is not None and abs(pred - gold) <= rel * abs(gold) + (1e-9 if gold == 0 else 0)


def num_correct(pred, ex):
    """TheoremQA: numbers within 4% (as in its release), lists element by element, True/False, (a)-(d) options.
    SciBench: within 5% relative error (as in its release)."""
    if pred is None:
        return False
    if ex["source"] == "scibench":
        gold = parse_number(ex["answer"])           # a few gold answers have a Unicode minus or 1,000s commas
        return gold is not None and within(parse_number(pred), gold, 0.05)
    typ, gold = ex["meta"]["answer_type"], ex["answer"].strip()
    p = re.sub(r"\\text\{([^}]*)\}", r"\1", str(pred)).strip()
    if typ == "bool":
        v = p.lower().strip(" .")
        v = {"yes": "true", "no": "false"}.get(v, v)
        return v == gold.lower()
    if typ == "option":
        m = re.search(r"\(?([a-dA-D])\)?", p)
        return bool(m) and m.group(1).lower() == gold.strip("()").lower()
    if typ.startswith("list"):
        g = [float(x) for x in re.findall(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?", gold)]
        q = [float(x) for x in re.findall(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?", p.replace(",", " , ").replace("{,}", ""))]
        return len(g) == len(q) and all(within(a, b, 0.04) for a, b in zip(q, g))
    try:
        return within(parse_number(p), float(gold), 0.04)
    except ValueError:
        return False


def read_short(text):
    t = strip_think(text)
    m = re.findall(r"answer\s*[:：]\s*(.+)", t, re.I)
    a = m[-1] if m else t.strip().split("\n")[0]
    return a.strip().strip("*").strip().rstrip(".")


# ---------------------------------------------------------------- runs
def ci95(xs):
    n = len(xs)
    if n == 0:
        return [None, None]
    p = sum(xs) / n
    h = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
    return [round(100 * (p - h), 1), round(100 * (p + h), 1)]


def summarize(rows, key="correct"):
    xs = [float(r[key]) for r in rows]
    return {"n": len(xs), "acc": round(100 * sum(xs) / max(1, len(xs)), 1), "ci95": ci95(xs)}


def run_mc_direct(llm, rows, bs):
    import torch
    ids = [llm.tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    prompts = [llm.chat(mc_prompt(ex, "direct")) for ex in rows]
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))
    from llm import trim_cache
    with torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = llm.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(0)
            logits = llm.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            trim_cache()
            for j, i in enumerate(idx):
                k = n_options(rows[i])
                p = torch.softmax(logits[j, ids[:k]], -1).cpu().tolist()
                out[i] = p
    res = []
    for ex, p in zip(rows, out):
        pred = LETTERS[max(range(len(p)), key=p.__getitem__)]
        res.append({"id": ex["id"], "gold": ex["answer"], "pred": pred, "p": [round(x, 4) for x in p],
                    "correct": pred == ex["answer"], **({"meta": ex["meta"]} if ex.get("meta") else {})})
    return res


FAST = False          # --fast: continuous batching (LLM.generate_fast) instead of padded batches


def run_generate(llm, rows, prompts, max_new, bs, think, cache=None):
    """cache: JSON file keeping the raw generations, so a crash while scoring does not cost the generation again."""
    ids = [ex["id"] for ex in rows]
    if cache and os.path.exists(cache):
        c = load_json(cache)
        if c["ids"] == ids and c["max_new"] == max_new and c["think"] == think:
            print(f"  reusing generations from {cache}", flush=True)
            return c["texts"], c["lens"], c["seconds"]
    chats = [llm.chat(p, think=think) for p in prompts]
    t0 = time.time()
    if FAST:
        texts, lens = llm.generate_fast(chats, max_new)
    else:
        texts = llm.generate(chats, max_new, bs=bs, first_para=False)
        lens = [llm.n_tokens(t) for t in texts]
    dt = time.time() - t0
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        save_json({"ids": ids, "max_new": max_new, "think": think, "texts": texts, "lens": lens, "seconds": dt}, cache)
    return texts, lens, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["direct", "cot", "think", "musique", "research"])
    ap.add_argument("--sets", default=",".join(MC_SETS + MATH_SETS + NUM_SETS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=None, help="random subset per set (seed 0); default all")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=None)
    ap.add_argument("--ctx", default="none", help="musique: none | gold | rerank | all (comma list allowed)")
    ap.add_argument("--k", type=int, default=5, help="musique rerank: paragraphs kept")
    ap.add_argument("--cot", action="store_true", help="musique: write reasoning before the answer")
    ap.add_argument("--fast", action="store_true", help="continuous batching (finished answers free their slot)")
    ap.add_argument("--vllm", action="store_true", help="generate with the vLLM server in WSL (scripts/vllm_server.sh)")
    ap.add_argument("--redo", action="store_true", help="re-run sets that already have a full result file for this tag")
    a = ap.parse_args()
    global FAST
    FAST = a.fast or a.vllm

    if a.vllm:
        if a.mode == "direct":
            raise SystemExit("--vllm does not support --mode direct (letter scoring); use the in-process model")
        from vllm_client import VLLMClient
        llm = VLLMClient(a.adapter)
    else:
        from llm import LLM
        llm = LLM(a.adapter)
    outdir = f"{RUNS}/hard/{a.tag}"
    os.makedirs(outdir, exist_ok=True)
    summ_path = f"{RESULTS}/hard_{a.tag}.json"
    summary = load_json(summ_path) if os.path.exists(summ_path) else {}

    def save(key, name, res, extra=None):
        with open(f"{outdir}/{key}_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = summarize(res) if "correct" in res[0] else {}
        if extra:
            s.update(extra)
        summary.setdefault(key, {})[name] = s
        save_json(summary, summ_path)
        print(f"{key:>14} {name:<14} {json.dumps(s, ensure_ascii=False)}", flush=True)

    def done(key, name, n):
        """True if this tag already has a full result for (key, name): a restarted pipeline skips it."""
        p = f"{outdir}/{key}_{name}.jsonl"
        if a.redo or not os.path.exists(p) or name not in summary.get(key, {}):
            return False
        with open(p, encoding="utf-8") as f:
            ok = sum(1 for _ in f) == n
        if ok:
            print(f"{key:>14} {name:<14} already done, skipped (use --redo to run again)", flush=True)
        return ok

    gen_cache = lambda key, name: f"{outdir}/gen_cache/{key}_{name}.json"

    if a.mode == "musique":
        rows = load_set("musique", a.split, a.n)
        for ctx in a.ctx.split(","):
            key, name = f"musique{'_cot' if a.cot else ''}", (ctx if ctx != "rerank" else f"rerank{a.k}")
            if done(key, name, len(rows)):
                continue
            if ctx == "rerank":
                # the reranker scores depend only on the question, so they are cached and shared by every system;
                # with --vllm the GPU belongs to the server, so the small reranker runs on the CPU
                cache_p = f"{RUNS}/hard/rerank_scores_musique_{a.split}.json"
                cache = load_json(cache_p) if os.path.exists(cache_p) else {}
                ce = None
                paras, rec = [], []
                for ex in rows:
                    if ex["id"] not in cache:
                        if ce is None:
                            from sentence_transformers import CrossEncoder
                            ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",
                                              device="cpu" if a.vllm else "cuda", max_length=384)
                        cache[ex["id"]] = [float(x) for x in ce.predict(
                            [(ex["question"], f"{p['title']}: {p['text']}") for p in ex["paragraphs"]], batch_size=32)]
                    sc = cache[ex["id"]]
                    top = sorted(range(len(sc)), key=lambda i: -sc[i])[:a.k]
                    top.sort()                                          # keep the original order
                    paras.append([ex["paragraphs"][i] for i in top])
                    sup = [i for i, p in enumerate(ex["paragraphs"]) if p["is_supporting"]]
                    rec.append(sum(i in top for i in sup) / max(1, len(sup)))
                save_json(cache, cache_p)
                del ce
            elif ctx == "gold":
                paras, rec = [[p for p in ex["paragraphs"] if p["is_supporting"]] for ex in rows], None
            elif ctx == "all":
                paras, rec = [ex["paragraphs"] for ex in rows], None
            else:
                paras, rec = [[] for _ in rows], None
            prompts = [musique_prompt(ex, ps, a.cot) for ex, ps in zip(rows, paras)]
            mx = a.max_new or (384 if a.cot else 24)
            bs = a.bs if ctx != "all" else max(1, a.bs // 4)
            texts, lens, dt = run_generate(llm, rows, prompts, mx, bs, think=False, cache=gen_cache(key, name))
            res = []
            for ex, t, L in zip(rows, texts, lens):
                pred = read_short(t)
                refs = [ex["answer"]] + ex["meta"].get("aliases", [])
                res.append({"id": ex["id"], "gold": ex["answer"], "pred": pred, "out": t if a.cot else None,
                            "em": max(exact_match(pred, r) for r in refs), "f1": max(token_f1(pred, r) for r in refs),
                            "hops": ex["meta"]["hops"], "gen_tokens": L})
            em = [r["em"] for r in res]
            extra = {"n": len(res), "em": round(100 * sum(em) / len(em), 1), "em_ci95": ci95(em),
                     "f1": round(100 * sum(r["f1"] for r in res) / len(res), 1),
                     "by_hops_em": {h: round(100 * sum(r["em"] for r in res if r["hops"] == h) /
                                             max(1, sum(r["hops"] == h for r in res)), 1) for h in (2, 3, 4)},
                     "mean_gen_tokens": round(sum(lens) / len(lens), 1), "seconds": round(dt)}
            if rec is not None:
                extra[f"support_recall@{a.k}"] = round(100 * sum(rec) / len(rec), 1)
            save(key, name, res, extra)
        return

    if a.mode == "research":
        rows = load_set("researchqa", a.split, a.n)
        if done("research", "researchqa", len(rows)):
            return
        mx = a.max_new or 400
        texts, lens, dt = run_generate(llm, rows, [research_prompt(ex) for ex in rows], mx, a.bs, think=False,
                                       cache=gen_cache("research", "researchqa"))
        texts = [strip_think(t).strip() for t in texts]
        # rubric grading: the UNTRAINED model answers Yes/No for each rubric item (adapter switched off, so every
        # system is graded by the same judge); score = share of items judged satisfied (P(Yes) > P(No))
        import torch
        jobs = [(i, it) for i, ex in enumerate(rows) for it in ex["meta"]["rubric"]]
        jp = [llm.chat(judge_prompt(rows[i]["question"], texts[i], it)) for i, it in jobs]
        yes, no = (llm.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
        from contextlib import nullcontext
        pyes = [None] * len(jp)
        order = sorted(range(len(jp)), key=lambda i: -len(jp[i])) if not a.vllm else []
        if a.vllm:
            pyes = llm.yes_no(jp)                   # always the untrained model on the server
        else:
            from llm import trim_cache
            ctx = llm.model.disable_adapter() if a.adapter else nullcontext()
        with (ctx if not a.vllm else nullcontext()), torch.no_grad():
            for b in range(0, len(order), a.bs):
                idx = order[b:b + a.bs]
                enc = llm.tok([jp[i] for i in idx], return_tensors="pt", padding=True).to(0)
                lg = llm.model(**enc, logits_to_keep=1).logits[:, -1, [yes, no]].float()
                pr = torch.softmax(lg, -1)[:, 0].cpu().tolist()
                trim_cache()
                for j, i in enumerate(idx):
                    pyes[i] = pr[j]
        res = []
        for i, ex in enumerate(rows):
            ps = [p for (k, _), p in zip(jobs, pyes) if k == i]
            res.append({"id": ex["id"], "domain": ex["meta"]["domain"], "answer": texts[i], "p_yes": [round(p, 3) for p in ps],
                        "coverage": sum(p > 0.5 for p in ps) / len(ps), "gen_tokens": lens[i]})
        cov = [r["coverage"] for r in res]
        save("research", "researchqa", res, {"n": len(res), "coverage": round(100 * sum(cov) / len(cov), 1),
                                             "coverage_ci95": ci95(cov),
                                             "mean_gen_tokens": round(sum(lens) / len(lens), 1), "seconds": round(dt)})
        return

    for name in a.sets.split(","):
        rows = load_set(name, a.split, a.n)
        if done(a.mode, name, len(rows)):
            continue
        if name in MATH_SETS or name in NUM_SETS:
            mx = a.max_new or {"direct": 32, "cot": 1024, "think": 4096}[a.mode]
            prompts = [math_prompt(ex, "direct" if a.mode == "direct" else "cot") for ex in rows]
            texts, lens, dt = run_generate(llm, rows, prompts, mx, a.bs, think=a.mode == "think",
                                           cache=gen_cache(a.mode, name))
            res = []
            for ex, t, L in zip(rows, texts, lens):
                pred = read_math(t, name)
                if name in NUM_SETS:
                    ok = num_correct(pred, ex)
                elif name == "gsm8k":
                    ok = pred is not None and _num(pred) is not None and abs(_num(pred) - float(ex["answer"].replace(",", ""))) < 1e-6
                else:
                    ok = math_equal(pred, ex["answer"])
                res.append({"id": ex["id"], "gold": ex["answer"], "pred": pred, "correct": bool(ok),
                            "gen_tokens": L, "hit_limit": L >= mx, "out": t if a.mode != "direct" else None,
                            **({"meta": ex["meta"]} if ex.get("meta") else {})})
            save(a.mode, name, res, {"mean_gen_tokens": round(sum(lens) / len(lens), 1),
                                     "hit_limit": sum(r["hit_limit"] for r in res), "seconds": round(dt)})
        elif a.mode == "direct":
            t0 = time.time()
            res = run_mc_direct(llm, rows, a.bs)
            save("direct", name, res, {"seconds": round(time.time() - t0)})
        else:
            mx = a.max_new or {"cot": 768, "think": 4096}[a.mode]
            prompts = [mc_prompt(ex, "cot") for ex in rows]
            texts, lens, dt = run_generate(llm, rows, prompts, mx, a.bs, think=a.mode == "think",
                                           cache=gen_cache(a.mode, name))
            res = []
            for ex, t, L in zip(rows, texts, lens):
                pred = read_letter(t, n_options(ex))
                res.append({"id": ex["id"], "gold": ex["answer"], "pred": pred, "correct": pred == ex["answer"],
                            "gen_tokens": L, "hit_limit": L >= mx, "out": t,
                            **({"meta": ex["meta"]} if ex.get("meta") else {})})
            save(a.mode, name, res, {"no_answer": sum(r["pred"] is None for r in res),
                                     "mean_gen_tokens": round(sum(lens) / len(lens), 1),
                                     "hit_limit": sum(r["hit_limit"] for r in res), "seconds": round(dt)})


if __name__ == "__main__":
    main()

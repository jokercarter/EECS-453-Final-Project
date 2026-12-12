"""Prompts and targets.

Contexts:  R  = top-3 passages from a retriever (the current system; prompt identical to src/llm.py)
           W  = whole paper, one numbered paragraph per line
           WH = whole paper + a hint line naming a retriever's top paragraphs
Targets:   A   = answer
           EA  = "Evidence: P3, P17" then "Answer: ..."
           TEA = "Type: ..." then evidence then answer
"""
import re

SYSTEM = "You are a careful assistant that answers questions accurately and concisely."
ANSWER_RULE = ("Answer briefly (a short phrase, a list, or one sentence). Answer \"Yes\" or \"No\" for yes/no "
               "questions. If the paper does not answer the question, reply \"Unanswerable\".")
FMT_RULE = {
    "A": ANSWER_RULE,
    "EA": ANSWER_RULE + "\nFirst give the numbers of the paragraphs that support your answer, then the answer, in "
                        "exactly this format:\nEvidence: P<number>, P<number> (or: Evidence: none)\nAnswer: <answer>",
    "TEA": ANSWER_RULE + "\nFirst say what kind of answer the question needs (yes/no, extractive, abstractive, or none "
                         "if the paper does not answer it), then the supporting paragraphs, then the answer, in "
                         "exactly this format:\nType: <yes/no | extractive | abstractive | none>\nEvidence: P<number>, "
                         "P<number> (or: Evidence: none)\nAnswer: <answer>",
}
TYPE_NAME = {"boolean": "yes/no", "extractive": "extractive", "abstractive": "abstractive", "none": "none"}
TYPES = ["yes/no", "extractive", "abstractive", "none"]
ABSTAIN = {"A": "Unanswerable", "EA": "Evidence: none\nAnswer: Unanswerable",
           "TEA": "Type: none\nEvidence: none\nAnswer: Unanswerable"}
# constrained ("forced") decoding: the assistant text starts with this prefix and the next token may not begin "none"
FORCE_PREFIX = {"A": "", "EA": "Evidence:", "TEA": "Type:"}
RAG_WORDS = 150          # per-passage word cap of the current system (src/llm.py MAX_WORDS["qasper"])


def cut(text, n):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def chat(tok, user):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def rag_prompt(ex, passages, title):
    """Exactly the QASPER branch of src/llm.py user_prompt."""
    s = f"Paper: {title}\n"
    if passages:
        lines = []
        for i, p in enumerate(passages, 1):
            head = f"({p['title']}) " if p.get("title") else ""
            lines.append(f"[{i}] {head}{cut(p['text'], RAG_WORDS)}")
        s += "Passages from the paper:\n" + "\n".join(lines) + "\n"
    s += f"\nQuestion: {ex['question']}\n" + ANSWER_RULE
    return s


def para_line(i, p):
    head = f"({p['title']}) " if p.get("title") else ""
    return f"[P{i}] {head}{p['text']}"


def whole_prompt(title, lines, question, fmt, hint=None):
    s = f"Paper: {title}\nFull text, one numbered paragraph per line:\n" + "\n".join(lines) + "\n"
    if hint:
        s += f"\nA search tool suggests these paragraphs may be relevant (it can be wrong): {hint}\n"
    s += f"\nQuestion: {question}\n" + FMT_RULE[fmt]
    return s


class PaperView:
    """Numbered lines of one paper, truncated (same rule for training and evaluation) so that the chat prompt stays
    within `cap` tokens. In the data every paper's figure/table captions form one block after the body; they are short
    and are evidence for about 18% of questions, so truncation keeps all captions and drops body paragraphs from the
    end of the body. Kept paragraphs keep their full-paper numbers (P<i>)."""

    def __init__(self, tok, title, passages, cap, reserve=0):
        self.title, self.passages = title, passages
        self.lines = [para_line(i, p) for i, p in enumerate(passages, 1)]
        self.lens = [len(tok(l + "\n", add_special_tokens=False)["input_ids"]) for l in self.lines]
        self.cap, self.reserve, self.tok = cap, reserve, tok
        self.caps = [i for i, p in enumerate(passages) if p.get("title") == "Figure/Table"]
        self.body = [i for i, p in enumerate(passages) if p.get("title") != "Figure/Table"]

    def build(self, question, fmt, hint_pids=None):
        """Returns (chat prompt string, pid -> 'P<i>' for the kept paragraphs, number kept)."""
        over = len(self.tok(chat(self.tok, whole_prompt(self.title, [], question, fmt,
                                                        "P1, P2, P3" if hint_pids else None)),
                            add_special_tokens=False)["input_ids"])
        budget = self.cap - self.reserve - over
        caps = list(self.caps)
        cap_tok = sum(self.lens[i] for i in caps)
        if cap_tok > budget // 2:                 # rare: very many captions; keep only what fits in half the budget
            kept, t = [], 0
            for i in caps:
                if t + self.lens[i] > budget // 2:
                    break
                kept.append(i); t += self.lens[i]
            caps, cap_tok = kept, t
        m, tot = 0, cap_tok
        while m < len(self.body) and tot + self.lens[self.body[m]] <= budget:
            tot += self.lens[self.body[m]]; m += 1
        while True:
            keep = sorted(self.body[:m] + caps)
            pmap = {self.passages[i]["pid"]: f"P{i + 1}" for i in keep}
            hint = None
            if hint_pids:
                hp = [pmap[p] for p in hint_pids if p in pmap][:3]
                hint = ", ".join(hp) if hp else None
            prompt = chat(self.tok, whole_prompt(self.title, [self.lines[i] for i in keep], question, fmt, hint))
            n = len(self.tok(prompt, add_special_tokens=False)["input_ids"])
            if n + self.reserve <= self.cap or m == 0:
                return prompt, pmap, len(keep)
            m -= 1


def target(ex, fmt, pmap=None):
    ans = ex["target"]
    if fmt == "A":
        return ans
    ev = []
    if ans.strip().lower() != "unanswerable":
        ev = sorted({pmap[p] for p in (ex.get("target_gold_pids") or []) if p in pmap}, key=lambda s: int(s[1:]))
    s = f"Evidence: {', '.join(ev) if ev else 'none'}\nAnswer: {ans}"
    if fmt == "TEA":
        s = f"Type: {TYPE_NAME.get(ex['answer_type'], 'none')}\n" + s
    return s


def parse(text, fmt):
    t = text.replace("<think>", "").replace("</think>", "").strip()
    if fmt == "A":
        return {"answer": t.split("\n\n")[0].strip(), "evidence": None, "type": None}
    ans, ev, typ, lines = None, None, None, t.split("\n")
    for i, line in enumerate(lines):
        l = line.strip()
        low = l.lower()
        if low.startswith("type:") and typ is None:
            typ = l[5:].strip().lower()
        elif low.startswith("evidence:") and ev is None:
            ev = [f"P{n}" for n in re.findall(r"P\s*(\d+)", l[9:])]
        elif low.startswith("answer:") and ans is None:
            rest = [l[7:].strip()]
            for nxt in lines[i + 1:]:
                if not nxt.strip():
                    break
                rest.append(nxt.strip())
            ans = " ".join(x for x in rest if x)
    if ans is None:                       # format not followed: last non-empty paragraph is the answer
        paras = [p.strip() for p in t.split("\n\n") if p.strip()]
        ans = paras[-1] if paras else ""
    return {"answer": ans, "evidence": ev or [], "type": typ}

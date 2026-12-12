"""Qwen3-4B in 4-bit NF4: prompt building, multiple-choice scoring, batched generation."""
import os, sys, time, functools
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch

MODEL = "Qwen/Qwen3-4B"
SYSTEM = "You are a careful assistant that answers questions accurately and concisely."
MAX_WORDS = {"obqa": 40, "qasper": 150, "md2d": 110}   # per-passage cap (words)
MAX_NEW = {"qasper": 48, "md2d": 64}
N_HIST = 4                                              # dialogue turns shown to the model


@functools.lru_cache(None)
def qasper_titles():
    path = f"{DATA}/qasper_titles.json"
    if not os.path.exists(path):
        import pandas as pd
        t = {}
        for s in ["train", "validation", "test"]:
            d = pd.read_parquet(f"{ROOT}/raw/qasper/qasper__{s}__0000.parquet")
            t.update(dict(zip(d.id, d.title)))
        save_json(t, path)
    return load_json(path)


def cut(text, n):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def user_prompt(ex, passages):
    """passages: list of corpus dicts (already ranked), possibly empty."""
    ds = ex["dataset"]
    ev = ""
    if passages:
        lines = []
        for i, p in enumerate(passages, 1):
            head = f"({p['title']}) " if p.get("title") else ""
            lines.append(f"[{i}] {head}{cut(p['text'], MAX_WORDS[ds])}")
        ev = "\n".join(lines)
    if ds == "obqa":
        s = ""
        if ev:
            s += f"Science facts (they may help, but may be incomplete):\n{ev}\n\n"
        s += f"Question: {ex['question']}\n"
        s += "\n".join(f"{LABELS[i]}. {o}" for i, o in enumerate(ex["options"]))
        s += "\nAnswer with only the letter (A, B, C, or D) of the correct option."
        return s
    if ds == "qasper":
        title = qasper_titles().get(ex["corpus"].split(":", 1)[1], "")
        s = f"Paper: {title}\n"
        if ev:
            s += f"Passages from the paper:\n{ev}\n"
        s += (f"\nQuestion: {ex['question']}\n"
              "Answer briefly (a short phrase, a list, or one sentence). Answer \"Yes\" or \"No\" for yes/no "
              "questions. If the paper does not answer the question, reply \"Unanswerable\".")
        return s
    # md2d
    s = ("You are an agent helping a user with a U.S. government service "
         "(DMV, Social Security, Veterans Affairs, or Federal Student Aid).\n")
    if ev:
        s += f"Relevant documents:\n{ev}\n"
    s += "\nDialogue:\n"
    for t in ex["history"][-N_HIST:]:
        s += f"{'User' if t['role'] == 'user' else 'Agent'}: {t['text']}\n"
    s += f"User: {ex['question']}\n\nWrite the agent's next reply in one or two sentences."
    if ev:
        s += " Base it on the documents."
    return s


def trim_cache(limit_gb=6.0):
    """Release PyTorch's cached GPU blocks once they pass limit_gb: on Windows an 8 GB card otherwise spills
    the cache into system RAM, which slows every later batch. Small (latency) runs never reach the limit."""
    if torch.cuda.memory_reserved() > limit_gb * 2**30:
        torch.cuda.empty_cache()


def build_chat(tok, user, demos=None, think=False):
    """Chat-template string: system prompt, optional worked examples as earlier (user, assistant) turns, then the query.
    think=True leaves Qwen3's thinking mode on (the model reasons inside <think>...</think> before answering)."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in demos or []:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)


class LLM:
    def __init__(self, adapter=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, dtype=torch.bfloat16,
                                                          device_map={"": 0})
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.letter_ids = [self.tok.encode(l, add_special_tokens=False)[0] for l in LABELS]

    def chat(self, user, demos=None, think=False):
        return build_chat(self.tok, user, demos, think)

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    @torch.no_grad()
    def score_mc(self, prompts, bs=8):
        """Return per-prompt probabilities over A-D from the next-token distribution."""
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(0)
            logits = self.model(**enc).logits[:, -1, :]
            p = torch.softmax(logits[:, self.letter_ids].float(), dim=-1).cpu().tolist()
            trim_cache()
            for j, i in enumerate(idx):
                out[i] = p[j]
        return out

    @torch.no_grad()
    def seq_logprob(self, prompts, cont_ids, bs=8):
        """log P(cont_ids | prompt) for a fixed continuation (teacher forcing, one forward pass per batch)."""
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        c = torch.tensor(cont_ids, device=0)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(0)
            ids = torch.cat([enc["input_ids"], c.expand(len(idx), -1)], 1)
            mask = torch.cat([enc["attention_mask"], torch.ones(len(idx), len(cont_ids), dtype=enc["attention_mask"].dtype, device=0)], 1)
            logits = self.model(input_ids=ids, attention_mask=mask).logits[:, -len(cont_ids) - 1:-1, :].float()
            lp = torch.log_softmax(logits, -1).gather(-1, c.expand(len(idx), -1).unsqueeze(-1)).squeeze(-1).sum(-1)
            trim_cache()
            for j, i in enumerate(idx):
                out[i] = float(lp[j])
        return out

    @torch.no_grad()
    def generate(self, prompts, max_new, bs=8, ban_first=None, first_para=True):
        """Greedy decoding. ban_first: token ids that may not be the first generated token.
        first_para=True keeps only the first paragraph (short answers); False returns the whole text (solutions)."""
        from transformers import LogitsProcessor, LogitsProcessorList

        class BanFirst(LogitsProcessor):
            def __init__(self, start, ids):
                self.start, self.ids = start, ids

            def __call__(self, input_ids, scores):
                if input_ids.shape[1] == self.start:
                    scores[:, self.ids] = -float("inf")
                return scores

        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(0)
            extra = {}
            if ban_first:
                extra["logits_processor"] = LogitsProcessorList([BanFirst(enc["input_ids"].shape[1], list(ban_first))])
            gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id, **extra)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            trim_cache()
            for j, i in enumerate(idx):
                if first_para:
                    t = texts[j].replace("<think>", "").replace("</think>", "").strip()
                    out[i] = t.split("\n\n")[0].strip()
                else:
                    out[i] = texts[j].strip()
        return out

    @torch.no_grad()
    def generate_fast(self, prompts, max_new, k=1, sample=False, temperature=0.7, top_p=0.8, top_k=20,
                      mem=0.8, fork=False, cb=None, seed=None):
        """Continuous batching (transformers generate_batch): a finished sequence frees its slot at once, so a batch
        no longer waits for its longest answer. Returns (texts, n_generated_tokens); with k > 1 each entry is a list
        of k samples. Whole text is returned (like generate(first_para=False)).
        k > 1: fork=False sends each prompt k times as separate requests; fork=True uses num_return_sequences.
        cb: extra ContinuousBatchingConfig fields."""
        from transformers import GenerationConfig
        from transformers.generation.configuration_utils import ContinuousBatchingConfig
        gc = self.model.generation_config
        nrs = k if fork else 1
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=sample, num_return_sequences=nrs,
                               temperature=temperature if sample else None, top_p=top_p if sample else None,
                               top_k=top_k if sample else None, eos_token_id=gc.eos_token_id,
                               pad_token_id=self.tok.pad_token_id)
        ids = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        if not fork:
            ids = [x for x in ids for _ in range(k)]
        res = self.model.generate_batch(ids, generation_config=cfg, max_new_tokens=max_new,
                                        continuous_batching_config=ContinuousBatchingConfig(max_memory_percent=mem,
                                                                                            **(cb or {})))
        groups = {}                                  # request number -> list of outputs (forked children included)
        for rid, r in res.items():
            parent = int(rid.split("__")[0].split("_")[1])
            groups.setdefault(parent, []).append(r)
        order = sorted(groups)
        if len(order) != len(ids):
            raise RuntimeError(f"generate_batch returned {len(order)} of {len(ids)} requests")
        flat = [groups[p] for p in order]
        if not fork:                                 # regroup the k copies of each prompt
            flat = [sum(flat[i:i + k], []) for i in range(0, len(flat), k)]
        texts, lens = [], []
        for g in flat:
            outs = [self.tok.decode(r.generated_tokens, skip_special_tokens=True).strip() for r in g]
            ns = [len(r.generated_tokens) for r in g]
            texts.append(outs[0] if k == 1 else outs)
            lens.append(ns[0] if k == 1 else ns)
        torch.cuda.empty_cache()
        return texts, lens

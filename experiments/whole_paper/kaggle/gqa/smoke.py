"""Smoke test: package versions, fp16 stability, and peak memory / speed of inference and of one training step at
several prompt lengths, on the longest QASPER test paper. Writes OUT/smoke.json.

  python -m gqa.smoke --out OUT [--infer 4000 8000 12000 16000] [--train 2000 4000 8000 12000]
"""
import argparse, json, time
import torch
import torch.nn.functional as F
from .common import env_info, eval_rows, paper_of, papers, save_json, titles
from .model import Session, compute_dtype, load
from .prompts import PaperView


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--infer", type=int, nargs="*", default=[4000, 8000, 12000, 16000])
    ap.add_argument("--train", type=int, nargs="*", default=[2000, 4000, 8000, 12000])
    a = ap.parse_args()
    res = {"env": env_info(), "infer": [], "train": []}
    print(json.dumps(res["env"]), flush=True)
    t = time.time()
    tok, model = load()
    res["load_sec"] = time.time() - t
    res["weights_gb"] = torch.cuda.memory_allocated() / 2**30
    rows = eval_rows("test")
    ex = max(rows, key=lambda e: sum(len(p["text"]) for p in papers()[paper_of(e)]))
    pid = paper_of(ex)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    S = Session(tok, model)
    for cap in a.infer:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        prompt, _, m = PaperView(tok, titles().get(pid, ""), papers()[pid], cap).build(ex["question"], "EA")
        ids = enc(prompt)
        S.__init__(tok, model)
        t = time.time()
        try:
            S.prefill(ids)
            t_pre = time.time() - t
            out = S.decode(48)
            r = {"cap": cap, "tokens": len(ids), "kept": m, "prefill_s": t_pre, "decode_s": time.time() - t - t_pre,
                 "new_tokens": len(out), "finite": bool(torch.isfinite(S.logits).all()),
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "text": S.text(out)[:200]}
        except torch.OutOfMemoryError as e:
            r = {"cap": cap, "tokens": len(ids), "error": "OOM"}
        res["infer"].append(r); print(r, flush=True)
    del S
    torch.cuda.empty_cache()
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.train()
    dt = compute_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    for cap in a.train:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        prompt, _, m = PaperView(tok, titles().get(pid, ""), papers()[pid], cap, reserve=64).build(ex["question"], "EA")
        ids = enc(prompt) + enc("Evidence: P3\nAnswer: " + ex["target"] + "<|im_end|>")[:64]
        lt = len(ids) - len(enc(prompt))
        x = torch.tensor([ids], device=model.device)
        t = time.time()
        try:
            with torch.autocast("cuda", dtype=dt):
                lg = model(input_ids=x, use_cache=False, logits_to_keep=lt + 1).logits[0, :lt].float()
            loss = F.cross_entropy(lg, x[0, -lt:])
            loss.backward()               # unscaled: checks that fp16 gradients stay finite
            g = sum(float(p.grad.float().norm() ** 2) for p in model.parameters() if p.grad is not None) ** 0.5
            model.zero_grad(set_to_none=True)
            r = {"cap": cap, "tokens": len(ids), "loss": float(loss), "grad_norm": g,
                 "finite": bool(torch.isfinite(loss)) and g == g and g != float("inf"),
                 "sec": time.time() - t, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            r = {"cap": cap, "tokens": len(ids), "error": "OOM"}
        res["train"].append(r); print(r, flush=True)
    save_json(res, f"{a.out}/smoke.json")


if __name__ == "__main__":
    main()

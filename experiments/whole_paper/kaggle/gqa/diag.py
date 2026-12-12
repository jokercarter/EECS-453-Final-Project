"""Diagnostics for training on T4: which SDPA kernels accept grouped-query attention, and for each attention path
(native GQA in SDPA vs expanded key/value heads) and prompt length: how often one training step (forward + unscaled
backward) is non-finite, peak memory and time. Writes OUT/diag_<dtype>.json.

  python -m gqa.diag --out OUT --dtype fp16 --lengths 1500 4000 8000 12000 --reps 12 [--kernels]
"""
import argparse, json, os, time


def kernel_probe(torch):
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = []
    for L in (1552, 4096):
        q = torch.randn(1, 32, L, 128, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 8, L, 128, device="cuda", dtype=torch.float16)
        v = torch.randn(1, 8, L, 128, device="cuda", dtype=torch.float16)
        ke, ve = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
        for name, be in (("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH),
                         ("default", None)):
            for gqa in (True, False):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                r = {"L": L, "kernel": name, "gqa": gqa}
                try:
                    ctx = sdpa_kernel([be]) if be is not None else torch.autocast("cuda", enabled=False)
                    with ctx:
                        o = (F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True) if gqa else
                             F.scaled_dot_product_attention(q, ke, ve, is_causal=True))
                    r.update(ok=True, finite=bool(torch.isfinite(o).all()),
                             extra_mib=(torch.cuda.max_memory_allocated() - base) / 2**20)
                except RuntimeError as e:
                    r.update(ok=False, error=str(e).splitlines()[0][:120])
                out.append(r); print(r, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1500, 4000])
    ap.add_argument("--paths", nargs="+", default=["gqa", "expanded"])
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--kernels", action="store_true")
    a = ap.parse_args()
    os.environ["GQA_DTYPE"] = a.dtype
    os.environ["GQA_SDPA_GQA"] = "1"                       # load() leaves transformers alone; toggled below
    import torch
    import torch.nn.functional as F
    import transformers.integrations.sdpa_attention as sa
    from peft import LoraConfig, get_peft_model
    from .common import env_info, eval_rows, paper_of, papers, save_json, titles
    from .model import compute_dtype, load
    from .prompts import PaperView
    res = {"env": env_info(), "dtype": a.dtype, "runs": []}
    if a.kernels:
        res["kernels"] = kernel_probe(torch)
    orig = sa.use_gqa_in_sdpa
    tok, model = load()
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
    rows = eval_rows("test")
    ex = max(rows, key=lambda e: sum(len(p["text"]) for p in papers()[paper_of(e)]))
    pid = paper_of(ex)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    for L in a.lengths:
        prompt, _, _ = PaperView(tok, titles()[pid], papers()[pid], L, reserve=64).build(ex["question"], "EA")
        ids = enc(prompt) + enc("Evidence: P3\nAnswer: " + ex["target"] + "<|im_end|>")[:64]
        lt = len(ids) - len(enc(prompt))
        x = torch.tensor([ids], device="cuda")
        for path in a.paths:
            sa.use_gqa_in_sdpa = orig if path == "gqa" else (lambda *args, **kw: False)
            r = {"len": len(ids), "path": path, "bad_loss": 0, "bad_grad": 0, "reps": 0, "secs": []}
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                for _ in range(a.reps):
                    t = time.time()
                    with torch.autocast("cuda", dtype=dt):
                        lg = model(input_ids=x, use_cache=False, logits_to_keep=lt + 1).logits[0, :lt].float()
                    loss = F.cross_entropy(lg, x[0, -lt:])
                    loss.backward()
                    g = sum(float(p.grad.float().norm() ** 2) for p in model.parameters() if p.grad is not None)
                    model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    r["secs"].append(round(time.time() - t, 2))
                    r["bad_loss"] += int(not torch.isfinite(loss).item())
                    r["bad_grad"] += int(not (g == g and g != float("inf")))
                    r["reps"] += 1
                r["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            except torch.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                r["error"] = "OOM"
            res["runs"].append(r); print(r, flush=True)
            save_json(res, f"{a.out}/diag_{a.dtype}.json")
    save_json(res, f"{a.out}/diag_{a.dtype}.json")


if __name__ == "__main__":
    main()

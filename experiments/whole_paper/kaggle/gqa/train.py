"""QLoRA training for one reader configuration (QASPER), resumable.

Recipe copied from src/train_qlora.py (r 16, alpha 32, dropout 0.05, all attention + MLP projections, NF4 base,
AdamW 2e-4, 5% warm-up + cosine, effective batch 16 via accumulation, 1 epoch, loss = mean token cross-entropy on
the target tokens). Differences forced by T4 / long inputs: fp16 autocast with a gradient scaler (bf16 elsewhere),
gradient checkpointing, and output logits computed only for the target positions.

  python -m gqa.train --ctx W --fmt EA --out OUT [--n 1200] [--seed 0] [--hints rerank] [--cap 12000]
  --ctx R reproduces the current RAFT recipe on QASPER only (standard-retriever distractors, p_ctx 0.5, p_drop 0.2).
"""
import argparse, json, math, os, random, shutil, sys, time
import torch
import torch.nn.functional as F
from .common import STD_RET, env_info, load_split, paper_of, papers, ret_lists, sample, save_json, titles, corpus
from .model import compute_dtype, load
from .prompts import PaperView, chat, rag_prompt, target

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_items(tok, rows, a, rng):
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    rets = ret_lists("train", a.hints)
    items, views, skipped = [], {}, 0
    for ex in rows:
        if a.ctx == "R":                      # RAFT-style mix, as src/train_qlora.py build_items(mode="raft")
            passages = []
            if rng.random() < a.p_ctx and ex["id"] in rets:
                ranked = [p for p, _ in rets[ex["id"]]]
                gold = list(ex.get("target_gold_pids") or ex["gold_pids"])[:2]
                distract = [p for p in ranked if p not in set(ex["gold_pids"])]
                if not gold or rng.random() < a.p_drop:
                    pids = distract[:3]
                else:
                    pids = gold + distract[:3 - len(gold)]
                    rng.shuffle(pids)
                passages = [corpus()[p] for p in pids]
            tids = enc(target(ex, "A") + "<|im_end|>")[: a.max_target]
            while True:
                pids_ = enc(chat(tok, rag_prompt(ex, passages, titles().get(paper_of(ex), ""))))
                if len(pids_) + len(tids) <= 768 or not passages:
                    break
                passages = passages[:-1]
        else:
            pid = paper_of(ex)
            if pid not in views:
                views = {pid: PaperView(tok, titles().get(pid, ""), papers()[pid], a.cap, reserve=a.max_target)}
            hp = [p for p, _ in rets.get(ex["id"], [])[:3]] if a.ctx == "WH" else None
            prompt, pmap, _ = views[pid].build(ex["question"], a.fmt, hp)
            pids_ = enc(prompt)
            tids = enc(target(ex, a.fmt, pmap) + "<|im_end|>")[: a.max_target]
        if len(pids_) + len(tids) > a.cap + a.max_target:
            skipped += 1
            continue
        items.append({"id": ex["id"], "ids": pids_ + tids, "n_prompt": len(pids_)})
    return items, skipped


def item_loss(model, it, dt):
    ids = torch.tensor([it["ids"]], device=model.device)
    lt = len(it["ids"]) - it["n_prompt"]
    with torch.autocast("cuda", dtype=dt):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=lt + 1).logits[0, :lt].float()
    return F.cross_entropy(logits, ids[0, it["n_prompt"]:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", choices=["R", "W", "WH"], required=True)
    ap.add_argument("--fmt", choices=["A", "EA", "TEA"], default="A")
    ap.add_argument("--hints", default=STD_RET)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=12000)
    ap.add_argument("--max_target", type=int, default=None)
    ap.add_argument("--p_ctx", type=float, default=0.5)
    ap.add_argument("--p_drop", type=float, default=0.2)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=None, help="smoke tests only")
    ap.add_argument("--resume", default=None, help="checkpoint dir from an earlier session")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.max_target = a.max_target or (96 if a.fmt == "A" else 128)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/train_log.json") and json.load(open(f"{a.out}/train_log.json")).get("finished"):
        print(f"[train] {a.out} already finished; nothing to do", flush=True)
        return

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    tok, model = load(trainable=True)
    dt = compute_dtype()
    rows = sample(load_split("train"), a.n, seed=a.seed)
    items, skipped = build_items(tok, rows, a, rng)
    rng.shuffle(items)
    lens = sorted(len(it["ids"]) for it in items)
    print(f"[train] {a.ctx}/{a.fmt} seed {a.seed}: {len(items)} items ({skipped} skipped), tokens median "
          f"{lens[len(lens)//2]}, max {lens[-1]}", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(items) * a.epochs / a.accum)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    step, n_seen, log = 0, 0, {"train": []}
    ck = a.resume or next((d for d in (f"{a.out}/ckpt", f"{a.out}/ckpt_new") if os.path.exists(f"{d}/state.pt")), None)
    if ck:
        set_peft_model_state_dict(model, load_file(f"{ck}/adapter_model.safetensors"))
        st = torch.load(f"{ck}/state.pt", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        step, n_seen, log = st["step"], st["n_seen"], st["log"]
        print(f"  resumed from {ck} at step {step} ({n_seen} items)", flush=True)
    save_json({"args": vars(a), "env": env_info(), "n_items": len(items), "skipped": skipped, "trainable": n_train,
               "tokens_median": lens[len(lens)//2], "tokens_max": lens[-1]}, f"{a.out}/config.json")

    def checkpoint(final=False):
        if final:
            model.save_pretrained(a.out)
            return
        # write the new checkpoint completely before replacing the old one (a session may end at any time)
        d = f"{a.out}/ckpt_new"
        model.save_pretrained(d)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "n_seen": n_seen, "log": log}, f"{d}/state.pt")
        shutil.rmtree(f"{a.out}/ckpt", ignore_errors=True)
        os.replace(d, f"{a.out}/ckpt")

    # GQA_STOP_AT (unix time, set by run_jobs before the session ends): checkpoint and exit with code 75 when the next
    # accumulation window might not finish in time; the next session resumes from the checkpoint
    stop_at = float(os.environ.get("GQA_STOP_AT", "inf"))
    t_win = time.time()

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0, run = time.time(), 0.0
    seq = [it for _ in range(a.epochs) for it in items]
    log.setdefault("skipped_oom", []); log.setdefault("skipped_nonfinite", [])
    for it in seq[n_seen:]:
        n_seen += 1
        try:
            loss = item_loss(model, it, dt)
            if not torch.isfinite(loss):
                log["skipped_nonfinite"].append(it["id"]); loss = None
            else:
                scaler.scale(loss / a.accum).backward()
        except torch.OutOfMemoryError:
            # a failed backward may leave partial gradients: drop this accumulation window's gradients, skip the item
            loss = None
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log["skipped_oom"].append(it["id"])
            print(f"  skipped item {it['id']} ({len(it['ids'])} tokens): out of memory", flush=True)
        if loss is not None:
            run += loss.item() / a.accum
        if n_seen % a.accum == 0 or n_seen == len(seq):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            torch.cuda.empty_cache()
            el = time.time() - t0
            log["train"].append({"step": step, "loss": run, "lr": sched.get_last_lr()[0], "scale": scaler.get_scale()})
            if step % 5 == 0 or step == 1:
                print(f"  step {step}/{total} loss {run:.4f} lr {sched.get_last_lr()[0]:.2e} scale {scaler.get_scale():.0f} "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB {el:.0f}s", flush=True)
            run = 0.0
            win, t_win = time.time() - t_win, time.time()
            if step % a.ckpt_every == 0:
                checkpoint()
            if n_seen < len(seq) and time.time() + 1.5 * win + 120 > stop_at:
                checkpoint()
                save_json({**log, "steps": step, "n_seen": n_seen, "secs": time.time() - t0, "finished": False,
                           "paused": True}, f"{a.out}/train_log.json")
                print(f"[train] paused at step {step}/{total} ({n_seen} items) before the session ends", flush=True)
                sys.exit(75)
            if a.max_steps and step >= a.max_steps:
                break
    checkpoint(final=True)
    save_json({**log, "steps": step, "n_seen": n_seen, "secs": time.time() - t0,
               "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "finished": n_seen >= len(seq)},
              f"{a.out}/train_log.json")
    print(f"[train] saved adapter to {a.out} after {step} steps; peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB",
          flush=True)


if __name__ == "__main__":
    main()

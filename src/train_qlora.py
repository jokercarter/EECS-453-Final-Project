"""QLoRA fine-tuning of Qwen3-4B on a mix of the three datasets (one shared adapter).

Context modes for the training inputs:
  retrieved  with prob p_ctx: top-k passages from the real retriever; otherwise question only   (proposal)
  raft       with prob p_ctx: gold passage(s) + retrieved distractors in random order, and with
             prob p_drop the gold is left out (distractors only); otherwise question only     (RAFT-style)
Loss = mean over examples of the mean token cross-entropy on the answer tokens (prompt tokens masked).
"""
import argparse, math, os, random, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_items(tok_chat, tok, rows_by_ds, ret, corpus, a, rng, split_name):
    from llm import user_prompt
    items, skipped = [], 0
    for ds, rows in rows_by_ds.items():
        for ex in rows:
            passages = []
            if rng.random() < a.p_ctx:
                ranked = [p for p, _ in ret[ds][ex["id"]]]
                if a.mode == "retrieved":
                    pids = ranked[: a.k]
                else:
                    gold = list(ex.get("target_gold_pids") or ex["gold_pids"])[:2]
                    distract = [p for p in ranked if p not in set(ex["gold_pids"])]
                    if not gold or rng.random() < a.p_drop:
                        pids = distract[: a.k]
                    else:
                        pids = gold + distract[: a.k - len(gold)]
                        rng.shuffle(pids)
                passages = [corpus[ds][p] for p in pids]
            target = ex["target"]
            tids = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"][: a.max_target]
            while True:
                pids_ = tok(tok_chat(user_prompt(ex, passages)), add_special_tokens=False)["input_ids"]
                if len(pids_) + len(tids) <= a.max_len or not passages:
                    break
                passages = passages[:-1]
            if len(pids_) + len(tids) > a.max_len:
                skipped += 1
                continue
            items.append({"ids": pids_ + tids, "n_prompt": len(pids_), "ds": ds, "ctx": len(passages)})
    print(f"  {split_name}: {len(items)} items ({skipped} skipped as too long); "
          f"with context: {sum(1 for i in items if i['ctx'])}")
    return items


def item_loss(model, it):
    ids = torch.tensor([it["ids"]], device=0)
    labels = ids.clone()
    labels[:, : it["n_prompt"]] = -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, labels=labels)
    return out.loss


@torch.no_grad()
def dev_loss(model, items):
    model.eval()
    by = {}
    for it in items:
        by.setdefault((it["ds"], it["ctx"] > 0), []).append(item_loss(model, it).item())
    model.train()
    torch.cuda.empty_cache()
    res = {f"{d}_{'ctx' if c else 'noctx'}": float(sum(v) / len(v)) for (d, c), v in by.items()}
    res["all"] = float(sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["retrieved", "raft"], default="retrieved")
    ap.add_argument("--ret", nargs=3, default=["rerank+opt", "rerank", "rerank"], help="retriever for obqa qasper md2d")
    ap.add_argument("--n_per_ds", type=int, default=1200)
    ap.add_argument("--n_dev", type=int, default=40)
    ap.add_argument("--p_ctx", type=float, default=0.5)
    ap.add_argument("--p_drop", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_target", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=40, help="optimizer steps")
    ap.add_argument("--max_items", type=int, default=None, help="debug: stop after this many items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), help="train on a subset (leave-one-out)")
    ap.add_argument("--save_at_per_ds", type=int, nargs="*", default=[],
                    help="also save the adapter after this many training examples per dataset (learning curve)")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    from llm import MODEL, SYSTEM
    # cap PyTorch's share of the 8 GB card (training needs ~4.5 GB): past the cap the allocator frees its cache
    # instead of growing, so the process stays clear of the point where Windows spills GPU memory to system RAM
    torch.cuda.set_per_process_memory_fraction(0.75)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    chat = lambda u: tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rets = dict(zip(DATASETS, a.ret))
    corpus = {ds: load_corpus(ds) for ds in a.datasets}
    ret_tr = {ds: load_json(f"{INDEX}/ret_{ds}_train_{rets[ds]}.json") for ds in a.datasets}
    ret_dev = {ds: load_json(f"{INDEX}/ret_{ds}_dev_{rets[ds]}.json") for ds in a.datasets}
    train_rows = {}
    for ds in a.datasets:
        rows = sample(load_split(ds, "train"), a.n_per_ds, seed=a.seed)
        if any(ex["id"] not in ret_tr[ds] for ex in rows):
            # retrieval was precomputed for a random 2,500 of each training split (the seed-0 sample's first
            # 2,500); other seeds draw their examples from that pool, which is itself a random sample
            pool = [ex for ex in load_split(ds, "train") if ex["id"] in ret_tr[ds]]
            rows = sample(pool, a.n_per_ds, seed=a.seed)
            print(f"  {ds}: seed {a.seed} sample drawn from the {len(pool)} training examples with retrieval")
        train_rows[ds] = rows
    dev_rows = {ds: sample(load_split(ds, "dev"), a.n_dev, seed=123) for ds in a.datasets}
    items = build_items(chat, tok, train_rows, ret_tr, corpus, a, rng, "train")
    # dev items: every dev example both with and without retrieved context (fixed across runs)
    a_dev = argparse.Namespace(**{**vars(a), "mode": "retrieved"})
    dev_items = (build_items(chat, tok, dev_rows, ret_dev, corpus, argparse.Namespace(**{**vars(a_dev), "p_ctx": 1.0}), random.Random(1), "dev+ctx")
                 + build_items(chat, tok, dev_rows, ret_dev, corpus, argparse.Namespace(**{**vars(a_dev), "p_ctx": 0.0}), random.Random(1), "dev-noctx"))
    rng.shuffle(items)
    if a.max_items:
        items = items[: a.max_items]

    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {n_train/1e6:.1f}M")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_steps = math.ceil(len(items) * a.epochs / a.accum)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    log = {"args": vars(a), "trainable_M": n_train / 1e6, "train": [], "dev": [], "saves": []}
    pending_saves = sorted(a.save_at_per_ds)
    d0 = dev_loss(model, dev_items)
    log["dev"].append({"step": 0, **d0})
    print(f"  step 0 dev loss {d0}", flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0, step, run_loss, n_seen = time.time(), 0, 0.0, 0
    for ep in range(a.epochs):
        for i, it in enumerate(items):
            loss = item_loss(model, it) / a.accum
            loss.backward()
            run_loss += loss.item(); n_seen += 1
            if n_seen % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                # examples differ in length, so PyTorch's cache fragments and grows past 8 GB; on Windows the
                # overflow spills into system RAM and slows every step. Releasing it here keeps the GPU at ~4.5 GB.
                torch.cuda.empty_cache()
                el = time.time() - t0
                log["train"].append({"step": step, "loss": run_loss, "lr": sched.get_last_lr()[0], "sec": el})
                if step % 10 == 0:
                    print(f"  step {step}/{total_steps} loss {run_loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
                          f"{el/n_seen:.2f}s/item peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                          f"eta {el/n_seen*(len(items)*a.epochs-n_seen)/60:.0f}min", flush=True)
                run_loss = 0.0
                if step % a.eval_every == 0 or step == total_steps:
                    d = dev_loss(model, dev_items)
                    log["dev"].append({"step": step, **d})
                    print(f"  step {step} dev loss {d}", flush=True)
                # intermediate checkpoint at the first optimizer step after v examples per dataset
                while pending_saves and n_seen >= pending_saves[0] * len(a.datasets):
                    v = pending_saves.pop(0)
                    path = f"{ADAPTERS}/{a.tag}_n{v}"
                    model.save_pretrained(path)
                    log["saves"].append({"per_ds": v, "step": step, "n_seen": n_seen, "path": path})
                    print(f"  saved checkpoint {path} (n_seen={n_seen}, step={step})", flush=True)
    out = f"{ADAPTERS}/{a.tag}"
    model.save_pretrained(out)
    log.update(total_sec=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30,
               n_items=len(items), sec_per_item=(time.time() - t0) / max(1, n_seen))
    save_json(log, f"{RESULTS}/train_{a.tag}.json")
    print(f"  saved adapter to {out}; {log['total_sec']/60:.1f} min, peak {log['peak_gb']:.2f} GB")


if __name__ == "__main__":
    main()

"""Qwen3-4B in 4-bit NF4 (+ optional LoRA adapter) and a single-sequence decoding session that reuses the KV cache.

T4 has no bf16, so compute runs in fp16 there (GQA_DTYPE=fp16 forces it elsewhere). GQA_MEM_FRAC caps this
process's share of the GPU so several jobs can share one card."""
import os
import torch
from .common import MODEL


def compute_dtype():
    if os.environ.get("GQA_DTYPE") == "fp16" or not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def limit_memory():
    """Cap PyTorch's allocator at GQA_MEM_GB (absolute; run_jobs sets it per job) or GQA_MEM_FRAC."""
    gb, frac = os.environ.get("GQA_MEM_GB"), os.environ.get("GQA_MEM_FRAC")
    if gb:
        frac = float(gb) * 2**30 / torch.cuda.get_device_properties(0).total_memory
    if frac:
        torch.cuda.set_per_process_memory_fraction(min(0.98, float(frac)), 0)


def attention_setup():
    """T4 (sm75) has no FlashAttention. transformers then calls SDPA with enable_gqa=True whenever there is no mask
    (training), which PyTorch serves with the math kernel: memory grows with the square of the length (10.7 GB at 4k
    tokens in the smoke test). Expanding the key/value heads in transformers instead lets SDPA use its memory-efficient
    kernel. GQA_SDPA_GQA=1 keeps the old behaviour; GQA_NO_FLASH=1 disables FlashAttention (to imitate a T4 locally)."""
    if os.environ.get("GQA_NO_FLASH") == "1":
        torch.backends.cuda.enable_flash_sdp(False)
    if os.environ.get("GQA_SDPA_GQA", "0") != "1":
        import transformers.integrations.sdpa_attention as sa
        sa.use_gqa_in_sdpa = lambda *args, **kwargs: False


def load(adapter=None, trainable=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    limit_memory()
    attention_setup()
    dt = compute_dtype()
    tok = AutoTokenizer.from_pretrained(MODEL)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt,
                           bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, dtype=dt, device_map={"": 0},
                                                 attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
    return tok, model


def eos_ids(tok, model):
    e = model.generation_config.eos_token_id
    ids = set(e if isinstance(e, (list, tuple)) else [e])
    ids.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return {i for i in ids if i is not None}


class Session:
    """Prefill a prompt once; then score fixed continuations, decode greedily or sample, each starting from the
    prompt again (the cache is cropped back). Consecutive prompts that share a prefix (questions about the same paper)
    reuse the cached prefix."""

    def __init__(self, tok, model, chunk=2048):
        from transformers import DynamicCache
        self.tok, self.model, self.chunk = tok, model, chunk
        self.cache = DynamicCache()
        self.ids, self.L, self.logits = [], 0, None
        self.eos = eos_ids(tok, model)
        self.reused = 0

    def crop(self, length):
        """Keep the first `length` cached tokens. A negative argument (tokens to remove) works with both the old and
        the new (transformers >= 5) DynamicCache.crop."""
        n = self.cache.get_seq_length()
        if length < n:
            self.cache.crop(length - n)

    def _forward(self, ids, keep=1):
        x = torch.tensor([ids], device=self.model.device)
        return self.model(input_ids=x, past_key_values=self.cache, use_cache=True, logits_to_keep=keep).logits

    @torch.no_grad()
    def prefill(self, ids):
        lcp, m = 0, min(len(ids) - 1, len(self.ids), self.cache.get_seq_length())
        while lcp < m and ids[lcp] == self.ids[lcp]:
            lcp += 1
        self.crop(lcp)
        self.reused = lcp
        logits = None
        for s in range(lcp, len(ids), self.chunk):
            logits = self._forward(ids[s:s + self.chunk])
        self.ids, self.L = list(ids), len(ids)
        self.logits = logits[0, -1].float()

    @torch.no_grad()
    def cont_logprob(self, cont):
        """log P(cont | prompt), teacher-forced."""
        self.crop(self.L)
        lg = self._forward(cont, keep=len(cont))[0].float()
        lg = torch.cat([self.logits[None], lg[:-1]], 0)
        return float(torch.log_softmax(lg, -1).gather(1, torch.tensor(cont, device=lg.device)[:, None]).sum())

    @torch.no_grad()
    def decode(self, max_new, prefix=(), ban=None, sample=False, temperature=0.7, top_p=0.8, top_k=20, gen=None):
        """Greedy (or sampled) continuation of the prompt, optionally after forcing `prefix` tokens; `ban` token ids
        may not be the first token after the prefix. Returns the generated ids (prefix included)."""
        self.crop(self.L)
        logits = self.logits
        if prefix:
            logits = self._forward(list(prefix))[0, -1].float()
        out = list(prefix)
        for step in range(max_new):
            l = logits.clone()
            if step == 0 and ban:
                l[list(ban)] = -float("inf")
            if sample:
                l = l / temperature
                if top_k:
                    kth = torch.topk(l, top_k).values[-1]
                    l[l < kth] = -float("inf")
                p = torch.softmax(l, -1)
                sp, si = torch.sort(p, descending=True)
                keep = torch.cumsum(sp, 0) - sp < top_p
                p2 = torch.zeros_like(p).scatter(0, si[keep], sp[keep])
                nxt = int(torch.multinomial(p2 / p2.sum(), 1, generator=gen))
            else:
                nxt = int(torch.argmax(l))
            if nxt in self.eos:
                break
            out.append(nxt)
            logits = self._forward([nxt])[0, -1].float()
        return out

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

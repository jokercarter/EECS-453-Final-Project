"""Client for a vLLM server running Qwen3-4B in WSL (scripts/vllm_server.sh), used instead of the in-process model
for long generations: vLLM's paged attention and CUDA graphs make sampling and step-by-step evaluation several times
faster on the 8 GB card. The server loads the same bf16 checkpoint and quantizes it to 4-bit NF4 with bitsandbytes,
as in training, and LoRA adapters are loaded into it at run time.

The prompts are built on the Windows side with the same chat template as before (build_chat), and sent as plain text
to the completions endpoint, so the model sees exactly the same tokens as with the in-process path.
Standard library only (urllib + threads)."""
import json, os, sys, time, math, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))

URL = os.environ.get("VLLM_URL", "http://localhost:8000")
SERVED = "qwen3-4b"
MAX_LEN = 4096                     # --max-model-len in scripts/vllm_server.sh
ADAPTER_DIR_WSL = os.environ.get("VLLM_ADAPTER_DIR", "/mnt/d/project/eecs453_rag/adapters")   # WSL path of $GQA_ROOT/adapters


def _post(path, body, timeout=3600, retries=3):
    data = json.dumps(body).encode()
    for t in range(retries):
        try:
            req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode()
                return json.loads(txt) if txt.strip().startswith(("{", "[")) else txt
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:500]
            if t == retries - 1 or e.code < 500:
                raise RuntimeError(f"vLLM {path} HTTP {e.code}: {msg}")
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if t == retries - 1:
                raise
        time.sleep(5 * (t + 1))


def healthy():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if healthy():
            return True
        time.sleep(5)
    raise RuntimeError(f"vLLM server at {URL} not ready after {timeout}s")


def load_adapter(name):
    """Load ADAPTERS/<name> into the server under the same name (no-op if already loaded)."""
    try:
        with urllib.request.urlopen(URL + "/v1/models", timeout=10) as r:
            if name in [m["id"] for m in json.loads(r.read())["data"]]:
                return
    except Exception:
        pass
    _post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": f"{ADAPTER_DIR_WSL}/{name}"})


class VLLMClient:
    """Same surface as llm.LLM for the parts the hard-set scripts use: tok, chat(), n_tokens(), generate_fast(),
    plus yes_no() for the rubric judge. adapter: a path or name under ADAPTERS; None = untrained model."""

    def __init__(self, adapter=None, workers=96):
        from transformers import AutoTokenizer
        from llm import MODEL, build_chat
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self._build = build_chat
        self.workers = workers
        wait_ready()
        self.lora = None
        if adapter:
            self.lora = os.path.basename(adapter.rstrip("/\\"))
            load_adapter(self.lora)

    def chat(self, user, demos=None, think=False):
        return self._build(self.tok, user, demos, think)

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _complete(self, prompt, max_new, n, sample, temperature, top_p, top_k, model, seed):
        room = MAX_LEN - self.n_tokens(prompt) - 8          # the server rejects prompt + max_tokens > max-model-len
        if room <= 0:
            return [("", "length")] * n
        body = {"model": model, "prompt": prompt, "max_tokens": min(max_new, room), "n": n, "skip_special_tokens": True}
        if sample:
            body.update(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed)
        else:
            body.update(temperature=0.0)
        out = _post("/v1/completions", body)
        ch = sorted(out["choices"], key=lambda c: c["index"])
        return [(c["text"].strip(), c.get("finish_reason")) for c in ch]

    def generate_fast(self, prompts, max_new, k=1, sample=False, temperature=0.7, top_p=0.8, top_k=20, seed=0, **_):
        """(texts, n_generated_tokens) like LLM.generate_fast; a text cut at max_new counts max_new tokens."""
        model = self.lora or SERVED
        jobs = [(p, i) for i, p in enumerate(prompts)]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(lambda j: self._complete(j[0], max_new, k, sample, temperature, top_p, top_k, model,
                                                       seed * 1000003 + j[1]), jobs))
        texts, lens = [], []
        for outs in res:
            ts = [t for t, _ in outs]
            ns = [max_new if fr == "length" else min(max_new - 1, self.n_tokens(t)) for t, fr in outs]
            texts.append(ts[0] if k == 1 else ts)
            lens.append(ns[0] if k == 1 else ns)
        return texts, lens

    def yes_no(self, prompts):
        """P(Yes) / (P(Yes) + P(No)) for the next token, from the UNTRAINED model (the judge never uses an adapter)."""
        def one(p):
            out = _post("/v1/completions", {"model": SERVED, "prompt": p, "max_tokens": 1, "temperature": 0.0,
                                            "logprobs": 20})
            top = out["choices"][0]["logprobs"]["top_logprobs"][0]
            ly = max([v for k, v in top.items() if k.strip() == "Yes"], default=-50.0)
            ln = max([v for k, v in top.items() if k.strip() == "No"], default=-50.0)
            return 1.0 / (1.0 + math.exp(ln - ly))
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, prompts))

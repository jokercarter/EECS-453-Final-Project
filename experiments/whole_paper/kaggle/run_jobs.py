"""Run a list of jobs on the GPUs of one machine, packing several jobs per GPU by their memory needs.

jobs.json: [{"name": "...", "module": "infer" | "train" | "smoke", "args": [...], "mem": GB,
             "gpu": 0 (optional), "after": ["other job", ...] (optional)}, ...]
Each job runs `python -m gqa.<module> <args>` with CUDA_VISIBLE_DEVICES set to its GPU and GQA_MEM_FRAC capping its
share of that GPU. A job starts once its GPU has room and the jobs it waits for finished successfully. No job
starts after --deadline_h; jobs still running at --kill_h are stopped (training resumes from its checkpoint later).
"""
import argparse, json, os, subprocess, sys, time

OVERHEAD = 0.4       # GB per process outside PyTorch's allocator (CUDA context, cuBLAS workspace); smoke test: < 0.3


def gpu_totals():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [int(x) / 1024 for x in out.split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline_h", type=float, default=10.5)
    ap.add_argument("--kill_h", type=float, default=11.5)
    ap.add_argument("--reserve", type=float, default=0.6,
                    help="GB of nvidia-smi's total not given to jobs (T4: 15.0 reported, 14.56 usable by PyTorch)")
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    totals = gpu_totals()
    free = {g: t - a.reserve for g, t in enumerate(totals)}
    code = os.path.dirname(os.path.abspath(__file__))
    t0, pending, running, status = time.time(), list(jobs), {}, {}
    print(f"[run_jobs] GPUs {[round(t, 1) for t in totals]} GB; {len(jobs)} jobs", flush=True)
    while pending or running:
        el = (time.time() - t0) / 3600
        for job in list(pending):
            deps = job.get("after", [])
            bad = [status.get(d, {}).get("state") for d in deps]
            if any(b in ("failed", "skipped", "killed", "paused", "not started") for b in bad):
                why = ("deferred: a job it waits for continues next session" if any(b in ("paused", "killed")
                       for b in bad) else "a job it waits for did not succeed")
                status[job["name"]] = {"state": "not started" if why.startswith("deferred") else "skipped", "why": why}
                pending.remove(job)
                continue
            if el > a.deadline_h or not all(status.get(d, {}).get("state") == "done" for d in deps):
                continue
            gpus = [job["gpu"]] if "gpu" in job else sorted(free, key=lambda g: -free[g])
            for g in gpus:
                if free[g] >= job["mem"]:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1",
                               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                               GQA_STOP_AT=f"{t0 + (a.kill_h - 0.1) * 3600:.0f}",
                               GQA_MEM_GB=f"{max(0.5, job['mem'] - OVERHEAD):.2f}",
                               PYTHONPATH=code + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    log = open(f"{a.out}/logs/{job['name']}.log", "w")
                    cmd = [sys.executable, "-m", f"gqa.{job['module']}", *job["args"]]
                    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=code)
                    running[job["name"]] = (p, g, job, log, time.time())
                    free[g] -= job["mem"]
                    status[job["name"]] = {"state": "running", "gpu": g, "start_h": round(el, 3)}
                    pending.remove(job)
                    print(f"[run_jobs] {el:.2f}h start {job['name']} on GPU {g} ({job['mem']} GB); free "
                          f"{ {k: round(v, 1) for k, v in free.items()} }", flush=True)
                    break
        if pending and not running:
            # nothing runs and nothing could start: deadline passed, unknown dependency, or a job larger than a GPU
            why = "deadline" if el > a.deadline_h else "blocked (unknown dependency or too large for a GPU)"
            for job in pending:
                status[job["name"]] = {"state": "not started", "why": why}
            pending = []
        for name, (p, g, job, log, ts) in list(running.items()):
            rc = p.poll()
            if rc is None and el > a.kill_h:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
                rc = "killed"
            if rc is not None:
                log.close()
                free[g] += job["mem"]
                state = {0: "done", 75: "paused", "killed": "killed"}.get(rc, "failed")
                status[name] = {"state": state, "rc": rc, "gpu": g, "hours": round((time.time() - ts) / 3600, 3)}
                del running[name]
                print(f"[run_jobs] {el:.2f}h {state} {name} (rc {rc}) after {status[name]['hours']} h", flush=True)
        with open(f"{a.out}/status.json", "w") as f:
            json.dump({"elapsed_h": round(el, 3), "jobs": status}, f, indent=1)
        time.sleep(10)
    print("[run_jobs] all jobs finished", flush=True)


if __name__ == "__main__":
    main()

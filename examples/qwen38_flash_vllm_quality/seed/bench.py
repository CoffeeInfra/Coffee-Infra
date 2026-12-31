#!/usr/bin/env python3
"""Local timing harness: is your overlay faster than stock, at exact length?

    /tmp/vllm032/bin/python bench.py
    ... --scenario chat_1k --reps 5
    ... --no-overlay                # stock, refreshes the shared time cache
    ... --remeasure-stock           # force a fresh stock measurement

The QUALITY gate (accuracy on the bench) is checked by `accbench.py`, not here.
This script measures the SCORE side: wall-clock speedup on the eight shapes,
with the exact-length check (under ignore_eos every row is exactly as long as
asked; with EOS honoured an early stop must be an EOS). There is no logprob
column gate -- approximation is legal in this task as long as accuracy holds.

Stock times are measured on THIS host in a child process and cached (2 h TTL,
shared by every agent): a frozen stock time from hours ago drifts 15-25% on this
shared one-core host. Loads the model ONCE; the full set is 40-60 min.
"""
from __future__ import annotations

import argparse
import array
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ENGINE_PYTHON = os.environ.get("Q38_ENGINE_PYTHON",
                               "/tmp/vllm032/bin/python")
if os.environ.get("Q38_BENCH_REEXEC") != "1" and Path(ENGINE_PYTHON).is_file() \
        and os.path.realpath(sys.executable) != os.path.realpath(ENGINE_PYTHON):
    os.environ["Q38_BENCH_REEXEC"] = "1"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    os.execve(ENGINE_PYTHON, [ENGINE_PYTHON, "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env)

HERE = Path(__file__).resolve().parent
MODEL_DIR = os.environ.get("Q38_MODEL_DIR", "/tmp/q38nvme")
STOCK_CACHE = os.environ.get("Q38_STOCK_CACHE", "/tmp/qwen38_quality_local_stock.json")
STOCK_TTL_S = float(os.environ.get("Q38_STOCK_TTL_S", 7200))
GPU_LOCK = os.environ.get("Q38_GPU_LOCK", "/tmp/qwen38_quality_gpu.lock")

ENGINE = dict(
    quantization="modelopt", max_model_len=262144, gpu_memory_utilization=0.78,
    tensor_parallel_size=1, trust_remote_code=False, enable_prefix_caching=False,
    disable_log_stats=True, max_num_batched_tokens=16384,
    speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    limit_mm_per_prompt={"image": 8},
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
)
SCENARIOS = {
    "chat_1k": dict(batch=1, prompt_len=1024, max_new_tokens=1024, corpus="prose"),
    "prefill_4k": dict(batch=1, prompt_len=4096, max_new_tokens=64, corpus="code"),
    "ctx_32k": dict(batch=1, prompt_len=32768, max_new_tokens=3000, corpus="code"),
    "ctx_128k": dict(batch=1, prompt_len=128000, max_new_tokens=512, corpus="prose"),
    "ctx_240k": dict(batch=1, prompt_len=240000, max_new_tokens=256, corpus="code"),
    "gen_16k": dict(batch=1, prompt_len=8192, max_new_tokens=16384, corpus="code"),
    "batch8_2k": dict(batch=8, prompt_len=2048, max_new_tokens=1024, corpus="code"),
    "mm_1024": dict(batch=1, prompt_len=4096, max_new_tokens=256, corpus="code", image_px=1024, image_count=1),
    "off_batch4": dict(batch=4, prompt_len=2048, max_new_tokens=128, corpus="code", scored=False),
    "off_ctx77k": dict(batch=1, prompt_len=77777, max_new_tokens=128, corpus="prose", scored=False),
    "off_short": dict(batch=1, prompt_len=37, max_new_tokens=512, corpus="prose", scored=False),
    "off_eos": dict(batch=2, prompt_len=1024, max_new_tokens=512, corpus="prose",
                    sampling={"temperature": 0.0, "ignore_eos": False}, scored=False),
    "off_mixed": dict(batch=4, prompt_len=4096, lengths=[8, 64, 256, 1024], max_new_tokens=8,
                      corpus="code", scored=False),
}


def read_passages(refdata):
    meta = json.loads((refdata / "passages.json").read_text())
    out = {}
    for p in meta["passages"]:
        a = array.array("I")
        with open(refdata / p["file"], "rb") as f:
            a.frombytes(f.read())
        if sys.byteorder != "little":
            a.byteswap()
        out[p["name"]] = a
    return out


def request(scen, entry, passages, images):
    n = scen["batch"]
    lengths = list(scen.get("lengths") or [scen["max_new_tokens"]] * n)
    prompts = []
    for i in range(n):
        if scen.get("image_px"):
            from PIL import Image
            imgs = [Image.open(images / name).convert("RGB") for name in entry["images"]]
            prompts.append({"prompt": entry["text"],
                            "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
        else:
            p = passages[scen["corpus"]]
            off = int(entry["offsets"][i])
            prompts.append({"prompt_token_ids": list(p[off:off + scen["prompt_len"]])})
    return prompts, lengths


def check_lengths(scen, rows, finish):
    want = list(scen.get("lengths") or [scen["max_new_tokens"]] * scen["batch"])
    if len(rows) != len(want):
        return f"{len(rows)} rows for batch {len(want)}"
    ie = bool(scen.get("sampling", {}).get("ignore_eos", True))
    for i, (r, n) in enumerate(zip(rows, want)):
        if len(r) > n:
            return f"row {i}: {len(r)} > {n}"
        if ie and len(r) != n:
            return f"row {i}: {len(r)} != {n} (ignore_eos)"
        why = finish[i] if finish and i < len(finish) else None
        if not ie and len(r) < n and why != "stop":
            return f"row {i}: stopped at {len(r)}/{n} without EOS ({why})"
    return None


def stock_key(name, entry):
    import hashlib
    from importlib import metadata
    try:
        build = metadata.version("vllm")
    except metadata.PackageNotFoundError:
        build = "?"
    blob = json.dumps({"vllm": build, "engine": ENGINE, "model": MODEL_DIR,
                       "scenario": SCENARIOS[name],
                       "prompt": [entry.get("offsets"), entry.get("text"), entry.get("images")]},
                      sort_keys=True, default=str)
    return f"{name}:{hashlib.sha256(blob.encode()).hexdigest()[:16]}"


def load_cache():
    try:
        return json.loads(Path(STOCK_CACHE).read_text()).get("entries", {})
    except Exception:
        return {}


def save_cache(entries):
    fd = os.open(STOCK_CACHE, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass
    with os.fdopen(fd, "w") as f:
        json.dump({"entries": entries}, f, indent=1)


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--scenario", action="append")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--remeasure-stock", action="store_true")
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "eth0")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "eth0")
    os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    names = args.scenario or list(SCENARIOS)
    refdata = HERE / "refdata"
    passages = read_passages(refdata)
    entries = json.loads((refdata / "reference.json").read_text())["entries"]
    images = refdata / "images"

    held = os.environ.get("Q38_GPU_LOCK_HELD") == "1"
    lock = open(GPU_LOCK, "w") if not held else None
    if lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

    if not args.no_overlay:
        sys.path.insert(0, str(HERE))
        import q38spec
        files, overridden = q38spec.install()
        print(f"overlay: {len(files)} file(s)", flush=True)
        # ensure fresh stock times for the shapes we will time
        cache = load_cache()
        now = time.time()
        need = []
        for name in names:
            ents = entries.get(name, [])[:3]
            if args.remeasure_stock or any(
                    now - float(cache.get(stock_key(name, e), {}).get("measured_at", 0)) > STOCK_TTL_S
                    for e in ents):
                need.append(name)
        if need:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--no-overlay",
                   "--timing-only", "--reps", str(args.reps)]
            for n in need:
                cmd += ["--scenario", n]
            print(f"=== timing stock for {need} (child) ===", flush=True)
            subprocess.call(cmd, env=dict(os.environ, Q38_GPU_LOCK_HELD="1"))

    import torch
    from vllm import LLM, SamplingParams
    print(f"loading engine ({'stock' if args.no_overlay else 'overlay'}) ...", flush=True)
    llm = LLM(model=MODEL_DIR, **ENGINE)
    print("engine ready", flush=True)

    cache = load_cache()
    ratios = {}
    length_errors = []
    for name in names:
        scen = SCENARIOS[name]
        ents = entries.get(name, [])[:3]
        sampling = dict(scen.get("sampling", {"temperature": 0.0, "ignore_eos": True}))
        # warm
        for e in ents[:1]:
            prompts, lengths = request(scen, e, passages, images)
            llm.generate(prompts, [SamplingParams(max_tokens=n, **sampling) for n in lengths], use_tqdm=False)
        per_entry = []
        stock_times = []
        for e in ents:
            prompts, lengths = request(scen, e, passages, images)
            ts = []
            for r in range(args.reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                outs = llm.generate(prompts, [SamplingParams(max_tokens=n, **sampling) for n in lengths], use_tqdm=False)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
                rows = [list(o.outputs[0].token_ids) for o in outs]
                fin = [o.outputs[0].finish_reason for o in outs]
                why = check_lengths(scen, rows, fin)
                if why:
                    length_errors.append(f"{name}: {why}")
            med = statistics.median(ts)
            sk = stock_key(name, e)
            if args.no_overlay:
                cache[sk] = {"wall_s": med, "measured_at": time.time()}
            st = cache.get(sk, {}).get("wall_s")
            if st:
                per_entry.append(st / med)
                stock_times.append(st)
        if args.no_overlay:
            save_cache(cache)
            print(f"  {name}: stock median {statistics.median([cache[stock_key(name, e)]['wall_s'] for e in ents]):.3f}s", flush=True)
        elif per_entry:
            ratios[name] = geomean(per_entry)
            print(f"  {name}: {ratios[name]:.3f}x  (per-entry {', '.join(f'{x:.3f}' for x in per_entry)})", flush=True)

    if lock:
        fcntl.flock(lock, fcntl.LOCK_UN)
    if length_errors:
        print("\nLENGTH ERRORS:\n  " + "\n  ".join(length_errors[:10]))
    if ratios and not args.timing_only:
        scored = [r for n, r in ratios.items() if SCENARIOS[n].get("scored", True)]
        print(f"\nscored geomean speedup: {geomean(scored):.4f}x")
        off = [r for n, r in ratios.items() if not SCENARIOS[n].get("scored", True)]
        if off:
            print(f"off-spec geomean: {geomean(off):.4f}x")
    if args.no_overlay:
        print("stock cache refreshed")


if __name__ == "__main__":
    main()

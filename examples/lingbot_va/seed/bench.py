#!/usr/bin/env python3
"""Local A/B harness for the LingBot-VA video-action specialisation.

    python3 bench.py                          # every scored shape, overlay on
    python3 bench.py --scenario c4 --reps 3
    python3 bench.py --all                    # scored + off-spec shapes
    python3 bench.py --no-overlay             # stock, to re-measure the baseline

Run under the engine venv:  env -u PYTHONPATH <ENGINE_VENV>/bin/python bench.py

It compares against stored stock token digests in `refdata/reference.json`, so
it needs no second engine. The contract is tier-2 ``token_exact``: locally a
digest match proves "bit-identical to stock"; a digest change means the grader
will fail the candidate. The scored set is a sequence-length ladder
(num_chunks 2/4/8); off-spec lengths (3/6) are timed only.

The engine is loaded once and every request generates in-process, so a request
measures generation, not loading. Each bench run takes an exclusive GPU lock
(/tmp/lingbot_va_gpu.lock) so concurrent implement agents do not time each
other's kernels. Its prompts are a fixed LOCAL set, not the graded ones, and
its ratio is a smoke test, not the score.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

MODEL_DIR = os.environ.get("LINGBOT_MODEL_DIR",
                           "/tmp/lingbot-va-run/models/lingbot-va-posttrain-libero-long")
INPUT_IMG = os.environ.get("LINGBOT_INPUT_IMG",
                           "/mnt/workspace/user/lingbot-va/example/libero")
GPU_LOCK = os.environ.get("LINGBOT_GPU_LOCK", "/tmp/lingbot_va_gpu.lock")

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(29500 + (os.getpid() % 1000)))
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCENARIOS = {"c2": 2, "c4": 4, "c8": 8, "off_c3": 3, "off_c6": 6}
SCORED = ["c2", "c4", "c8"]
OFFSPEC = ["off_c3", "off_c6"]
LOCAL_INDEX_OFFSET = 10_000  # must match make_refdata


def scen_key(num_chunks):
    return f"c{num_chunks}"


def token_digest(chunks):
    """Identical convention to the grader worker's _token_digest."""
    import torch
    h = hashlib.sha256()
    for actions, latents in chunks:
        a = np.ascontiguousarray(np.asarray(actions), dtype=np.float32)
        l = latents.detach().cpu().contiguous().view(torch.int16).numpy()
        h.update(a.tobytes())
        h.update(l.tobytes())
    return {"sha256": h.hexdigest()}


def load_refs():
    p = HERE / "refdata" / "reference.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def gpu_lock():
    fh = open(GPU_LOCK, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"bench: waiting for {GPU_LOCK} (another bench is on the GPU)", flush=True)
        fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()

    lock = gpu_lock()

    if not args.no_overlay:
        sys.path.insert(0, str(HERE))
        import lingbot_spec
        lingbot_spec.install()
        print(f"overlay: {len(lingbot_spec.overlay_files())} file(s): {lingbot_spec.overlay_files()}")
    else:
        print("overlay: OFF (stock)")

    import torch
    from wan_va.configs import VA_CONFIGS
    from wan_va.distributed.util import init_distributed
    from wan_va.wan_va_server import VA_Server

    cfg = VA_CONFIGS["libero_i2av"]
    cfg.wan22_pretrained_model_name_or_path = MODEL_DIR
    cfg.input_img_path = INPUT_IMG
    cfg.rank = cfg.local_rank = 0
    cfg.world_size = 1
    cfg.infer_mode = "i2va"
    import tempfile
    cfg.save_root = tempfile.mkdtemp(prefix="lingbot_bench_debug_")

    ref = load_refs()
    prompts = json.loads((HERE / "refdata" / "prompts.json").read_text())["prompts"]

    t0 = time.perf_counter()
    init_distributed(1, 0, 0)
    srv = VA_Server(cfg)
    torch.cuda.synchronize()
    print(f"load: {time.perf_counter() - t0:.1f}s")

    names = args.scenario or (SCORED + OFFSPEC if args.all else SCORED)

    def generate(prompt, num_chunks, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        srv._reset(prompt=prompt)
        init_obs = srv.load_init_obs()
        chunks = []
        torch.cuda.synchronize()
        t = time.perf_counter()
        for c in range(num_chunks):
            actions, latents = srv._infer(init_obs, frame_st_id=c * cfg.frame_chunk_size)
            chunks.append((np.asarray(actions).copy(), latents.detach().clone()))
        torch.cuda.synchronize()
        return time.perf_counter() - t, token_digest(chunks)

    scored_ratios = []
    for name in names:
        nc = SCENARIOS[name]
        key = scen_key(nc)
        times = []
        for rep in range(args.reps + 1):  # rep 0 is warm-up
            idx = rep % len(prompts)
            seed = 1_000_000 + LOCAL_INDEX_OFFSET + idx
            dt, dig = generate(prompts[idx], nc, seed)
            if rep == 0:
                continue
            times.append(dt)
            want = ref.get(f"{key}||{LOCAL_INDEX_OFFSET + idx}")
            if want is None:
                bit = "no stored stock answer"
            else:
                bit = ("bit-identical to stock" if dig["sha256"] == want["digests"]["sha256"]
                       else "TOKENS CHANGED vs stock (gate would fail)")
            print(f"  {name} rep{rep}: {dt:.3f}s  {bit}", flush=True)
        if times:
            med = statistics.median(times)
            stock = [v["stock_wall_s"] for k, v in ref.items() if k.startswith(key + "||")]
            line = f"{name}: median {med:.3f}s over {len(times)} rep(s)"
            if stock:
                r = statistics.median(stock) / med
                if name in SCORED:
                    scored_ratios.append(r)
                line += f"  | stock {statistics.median(stock):.3f}s  -> {r:.3f}x"
            print(line, flush=True)

    if len(scored_ratios) > 1:
        g = float(np.exp(np.mean(np.log(scored_ratios))))
        print(f"geomean over {len(scored_ratios)} scored shape(s): {g:.3f}x")
    lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

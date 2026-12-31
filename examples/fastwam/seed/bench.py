#!/usr/bin/env python3
"""Local A/B harness for the FastWAM action-inference specialisation.

    python3 bench.py                          # every scored shape, overlay on
    python3 bench.py --scenario h32 --reps 3
    python3 bench.py --all                    # scored + off-spec
    python3 bench.py --no-overlay             # stock baseline

Run under the engine venv:  env -u PYTHONPATH -u VIRTUAL_ENV <ENGINE_VENV>/bin/python bench.py

Compares the action chunk sha256 against stored stock digests in
`refdata/reference.json` (tier-2 token_exact: a digest match = bit-identical).
The model is loaded once; each request runs infer_action in-process on a fixed
synthetic observation. Prompts are a local set, not the graded ones; the ratio
is a smoke test, not the score.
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

HERE = Path(__file__).resolve().parent
REPO = "/mnt/workspace/user/iterate/v3/FastWAM"
MODEL_DIR = os.environ.get("FASTWAM_MODEL_DIR", "/tmp/fastwam-run/checkpoints")
GPU_LOCK = os.environ.get("FASTWAM_GPU_LOCK", "/tmp/fastwam_gpu.lock")

SCENARIOS = {"h16": 16, "h32": 32, "h64": 64, "off_h24": 24, "off_h48": 48}
SCORED = ["h16", "h32", "h64"]
OFFSPEC = ["off_h24", "off_h48"]
LOCAL_INDEX_OFFSET = 10_000


def scen_key(h):
    return f"h{h}|s10"


def load_refs():
    p = HERE / "refdata" / "reference.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def gpu_lock():
    """Serialise benches on the one GPU.

    The driver runs a generation's implement agents CONCURRENTLY
    (driver.py:implement_batch uses a ThreadPoolExecutor), and each agent runs
    this harness before and after every edit. Without this lock two agents time
    each other's kernels: at ~0.5 s/request that noise is larger than the gains
    being searched for. Same mechanism as examples/lingbot_va/seed/bench.py.
    """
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
        import fastwam_spec
        fastwam_spec.install()
        print(f"overlay: {len(fastwam_spec.overlay_files())} file(s): {fastwam_spec.overlay_files()}")
    else:
        print("overlay: OFF (stock)")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = MODEL_DIR
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "src"))
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    ckpt = os.path.join(MODEL_DIR, "fastwam_release", "libero_uncond_2cam224.pt")
    initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3")
    cfg = compose(config_name="sim_libero.yaml", overrides=[
        "task=libero_uncond_2cam224_1e-4", f"ckpt={ckpt}",
        "model.redirect_common_files=false", "EVALUATION.sigma_shift=5.0"])
    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(ckpt)
    model.eval().to("cuda")
    print(f"load: {time.perf_counter() - t0:.1f}s")

    H, W = (int(v) for v in cfg.data.train.video_size)
    proprio_dim = int(cfg.data.train.processor.proprio_output_dim)
    ref = load_refs()
    prompts = json.loads((HERE / "refdata" / "prompts.json").read_text())["prompts"]
    names = args.scenario or (SCORED + OFFSPEC if args.all else SCORED)

    def generate(prompt, h, seed):
        g = torch.Generator(device="cpu").manual_seed(1234)
        image = torch.rand(1, 3, H, W, generator=g) * 2 - 1
        proprio = torch.randn(1, proprio_dim, generator=g)
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad():
            out = model.infer_action(prompt=prompt, input_image=image, action_horizon=h,
                                     proprio=proprio, num_inference_steps=10, sigma_shift=5.0,
                                     seed=seed, rand_device="cpu", compile_action_infer=True, tiled=False)
        torch.cuda.synchronize()
        a = out["action"].detach().cpu().contiguous()
        return time.perf_counter() - t, hashlib.sha256(a.numpy().tobytes()).hexdigest()

    scored_ratios = []
    for name in names:
        h = SCENARIOS[name]; key = scen_key(h); times = []
        for rep in range(args.reps + 1):
            idx = rep % len(prompts)
            seed = 1_000_000 + LOCAL_INDEX_OFFSET + idx
            dt, dig = generate(prompts[idx], h, seed)
            if rep == 0:
                continue
            times.append(dt)
            want = ref.get(f"{key}||{LOCAL_INDEX_OFFSET + idx}")
            bit = ("no stored stock answer" if want is None else
                   ("bit-identical to stock" if dig == want["digests"]["sha256"]
                    else "ACTION CHANGED vs stock (gate would fail)"))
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
        import numpy as np
        print(f"geomean over {len(scored_ratios)} scored shape(s): {float(np.exp(np.mean(np.log(scored_ratios)))):.3f}x")
    lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run FastWAM's own LIBERO eval with the candidate overlay + an inference timer.

Why a wrapper instead of editing the engine repo
------------------------------------------------
`FastWAM/` is the auditor's upstream and must stay stock. This wrapper
(a) installs `fastwam_spec` from the candidate checkout so every `fastwam.*`
import resolves to the overlay, and (b) wraps `FastWAM.infer_action` with a
CUDA-synchronised wall timer. Nothing in the engine tree is modified.

The tier-3 score is inference-seconds, NOT episode wall time: episode time also
contains mujoco physics + EGL rendering, which the candidate cannot change and
which would dilute the measurement. So the timer accumulates only infer_action.

Env:
  FASTWAM_CODEBASE   candidate checkout holding fastwam_spec/ (unset => stock)
  FASTWAM_TIMING_FILE  where to write {"infer_s", "n_calls", "per_call_ms"}
  FASTWAM_MODEL_DIR    checkpoints root (default /tmp/fastwam-run/checkpoints)

All remaining argv is forwarded to hydra, exactly as
`experiments/libero/eval_libero_single.py` would receive it.
"""
from __future__ import annotations

import atexit
import functools
import json
import os
import sys
import time

# LOCAL copy of the engine repo, md5-identical to the NAS checkout. Every rollout
# worker imports fastwam + experiments/libero; from NAS that cost minutes of
# D-state per worker (measured: 2 min wall / 2 s CPU just importing), and a grade
# loads the model once per task. sys.path.insert(0, REPO/src) below wins over the
# venv's .pth, so this is scoped to this task and leaves the token_exact example
# pointing where it was.
REPO = os.environ.get("FASTWAM_REPO", "/tmp/fastwam-run/repo")
MODEL_DIR = os.environ.get("FASTWAM_MODEL_DIR", "/tmp/fastwam-run/checkpoints")
DATASET_STATS = os.environ.get(
    "FASTWAM_DATASET_STATS",
    os.path.join(MODEL_DIR, "fastwam_release", "libero_uncond_2cam224_dataset_stats.json"))
CODEBASE = os.environ.get("FASTWAM_CODEBASE", "")
TIMING_FILE = os.environ.get("FASTWAM_TIMING_FILE", "")

os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = MODEL_DIR
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# --- overlay ------------------------------------------------------------------
overlay_files = []
if CODEBASE:
    sys.path.insert(0, CODEBASE)
    import fastwam_spec
    fastwam_spec.install()
    overlay_files = list(fastwam_spec.overlay_files())
print(f"[cand_eval] overlay: {len(overlay_files)} file(s) {overlay_files}", flush=True)

# --- engine + eval module -----------------------------------------------------
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
# eval_libero_single imports its sibling `action_ensembler` by bare name
sys.path.insert(0, os.path.join(REPO, "experiments", "libero"))

import torch
from fastwam.models.wan22.fastwam import FastWAM

# --- inference timer ----------------------------------------------------------
_stats = {"infer_s": 0.0, "n_calls": 0, "per_call_ms": []}
_orig_infer = FastWAM.infer_action


# functools.wraps is REQUIRED, not cosmetic: eval_libero_single decides which
# kwargs to pass by inspecting `inspect.signature(model.infer_action).parameters`
# (e.g. compile_action_infer, num_video_frames). A bare (*a, **kw) wrapper has no
# named parameters, so the eval raises
#   ValueError: FastWAM._timed_infer does not support `compile_action_infer`
# wraps sets __wrapped__, which inspect.signature follows, restoring the real
# signature while keeping the timer.
@functools.wraps(_orig_infer)
def _timed_infer(self, *a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = _orig_infer(self, *a, **kw)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    _stats["infer_s"] += dt
    _stats["n_calls"] += 1
    if len(_stats["per_call_ms"]) < 4000:
        _stats["per_call_ms"].append(dt * 1000.0)
    return out


FastWAM.infer_action = _timed_infer


WARMUP_CALLS = int(os.environ.get("FASTWAM_WARMUP_CALLS", "2"))


def _dump():
    if not TIMING_FILE:
        return
    s = dict(_stats)
    ms = s["per_call_ms"]
    if ms:
        ms_sorted = sorted(ms)
        s["median_ms"] = ms_sorted[len(ms_sorted) // 2]
        s["mean_ms"] = sum(ms) / len(ms)
    # STEADY-STATE is the scored quantity; raw totals are diagnostic only.
    #
    # Measured: the first call per process pays torch.compile + CUDA-graph
    # capture — 12.3 s for stock, 27.0 s for the token_exact champion (it compiles
    # T5 and VAE graphs too). Over ~400 calls that one call is 23-29% of the raw
    # total, so scoring raw seconds gave the champion 1.19x while its steady-state
    # per-call time was 34.9 ms vs stock's 91.4 ms = 2.62x.
    #
    # Worse than dilution: raw totals PENALISE adding graphs, i.e. they punish
    # exactly the compile/megakernel work this task asks for. Dropping the first
    # WARMUP_CALLS calls (compile, then capture) is the same rule the token_exact
    # grader applies via warmup_rounds + burn_first_block.
    steady = ms[WARMUP_CALLS:] if len(ms) > WARMUP_CALLS else []
    s["warmup_calls_dropped"] = min(WARMUP_CALLS, len(ms))
    s["infer_s_steady"] = sum(steady) / 1000.0
    s["n_calls_steady"] = len(steady)
    if steady:
        st = sorted(steady)
        s["median_ms_steady"] = st[len(st) // 2]
    s["overlay"] = overlay_files
    s["role"] = "cand" if CODEBASE else "ref"
    try:
        with open(TIMING_FILE, "w") as f:
            json.dump(s, f, indent=2)
        print(f"[cand_eval] timing: {s['n_calls']} calls, {s['infer_s']:.2f}s "
              f"-> {TIMING_FILE}", flush=True)
    except OSError as exc:
        print(f"[cand_eval] could not write timing: {exc}", flush=True)


atexit.register(_dump)

# --- hand off to FastWAM's own eval ------------------------------------------
# runpy, NOT `import E; E.eval_single_process()`: hydra resolves the decorator's
# relative `config_path="../../configs"` against the file that CALLS the
# decorated function. Calling it from this wrapper made hydra look for
# examples/configs and die with "Primary config module 'configs' not found".
# Running the eval file as __main__ keeps hydra's own resolution intact. The
# overlay and the class-level timer above still apply: runpy re-executes the
# module but `FastWAM` is the same already-patched class object.
import runpy

if __name__ == "__main__":
    # The eval searches for a file literally named dataset_stats.json near the
    # checkpoint; the released file is libero_uncond_2cam224_dataset_stats.json,
    # so it must be passed explicitly or the run dies before any inference.
    if not any(a.startswith("EVALUATION.dataset_stats_path=") for a in sys.argv[1:]):
        sys.argv.append(f"EVALUATION.dataset_stats_path={DATASET_STATS}")
    sys.argv[0] = os.path.join(REPO, "experiments", "libero", "eval_libero_single.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
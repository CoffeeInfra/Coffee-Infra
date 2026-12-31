"""Candidate LingBot-VA model server wrapper for the tier-3 SR grader.

Applies the candidate's lingbot_spec overlay (from LINGBOT_CODEBASE) before
importing wan_va, then runs the stock server. Accumulates per-chunk inference
wall time (torch.cuda.synchronize around VA_Server._infer) and dumps it to
LINGBOT_TIMING_FILE so the grader can compute the inference speedup from the same
LIBERO rollouts used for the success-rate gate.

Launched exactly like wan_va_server.py (torch.distributed.run cand_server.py
--config-name libero --port ... --save_root ...). For the stock reference, the
grader uses wan_va/wan_va_server.py directly (no overlay) with the same timing
shim via LINGBOT_TIMING_FILE — see ref_server.py.
"""
import os
import sys
import time
import json

_CODEBASE = os.environ.get("LINGBOT_CODEBASE")
if _CODEBASE:
    sys.path.insert(0, _CODEBASE)
    import lingbot_spec  # noqa: F401
    lingbot_spec.install()

_REPO = os.environ.get("REPO", "/mnt/workspace/user/lingbot-va")
sys.path.insert(0, _REPO)

import torch  # noqa: E402
import wan_va.wan_va_server as srv  # noqa: E402

# --- force deterministic kernels -------------------------------------------
# Seeding alone is not enough: cuBLAS / cuDNN pick nondeterministic algorithms,
# and tiny bit differences compound over the 70-step x multi-chunk rollout into
# different actions and a jittery success rate. Force deterministic algorithms
# (warn_only so ops without a deterministic impl still run) + a fixed cuBLAS
# workspace so the whole rollout is bit-reproducible run-to-run.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# --- deterministic per-episode seeding -------------------------------------
# The stock server draws torch.randn noise without a fixed seed, so the success
# rate jitters run-to-run (a frozen SR baseline + tight tolerance would fail even
# for stock). Seed the global RNG at each episode reset (base + episode index) so
# the whole rollout is reproducible: stock candidate == stock reference gives an
# identical SR, and the gate measures real candidate differences, not noise.
_SEED_BASE = int(os.environ.get("LINGBOT_SEED_BASE", "42"))
_ep_counter = [0]
_orig_reset = srv.VA_Server._reset


def _seeded_reset(self, prompt=None):
    s = _SEED_BASE + _ep_counter[0]
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    _ep_counter[0] += 1
    return _orig_reset(self, prompt)


srv.VA_Server._reset = _seeded_reset

# --- optional denoise-step override (approximation knob for RMSE<->SR study) --
_VSTEPS = os.environ.get("LINGBOT_VIDEO_STEPS")
_ASTEPS = os.environ.get("LINGBOT_ACTION_STEPS")
if _VSTEPS or _ASTEPS:
    _orig_init = srv.VA_Server.__init__

    def _steps_init(self, job_config):
        if _VSTEPS:
            job_config.num_inference_steps = int(_VSTEPS)
        if _ASTEPS:
            job_config.action_num_inference_steps = int(_ASTEPS)
        return _orig_init(self, job_config)

    srv.VA_Server.__init__ = _steps_init

_TIMING_FILE = os.environ.get("LINGBOT_TIMING_FILE")
print(f"[cand_server] LINGBOT_TIMING_FILE={_TIMING_FILE!r} CODEBASE={_CODEBASE!r}", flush=True)
_STATS = {"infer_s": 0.0, "chunks": 0}
_orig_infer = srv.VA_Server._infer


def _timed_infer(self, obs, frame_st_id=0):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_infer(self, obs, frame_st_id)
    torch.cuda.synchronize()
    _STATS["infer_s"] += time.perf_counter() - t0
    _STATS["chunks"] += 1
    if _TIMING_FILE:
        try:
            with open(_TIMING_FILE, "w") as f:
                json.dump(_STATS, f)
        except OSError:
            pass
    return out


srv.VA_Server._infer = _timed_infer

if __name__ == "__main__":
    srv.init_logger()
    srv.main()

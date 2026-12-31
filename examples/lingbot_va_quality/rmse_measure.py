"""Measure action RMSE vs full-step stock at several denoise-step levels (i2va,
fixed seed/image). Pairs with rmse_sr_sweep.sh (SR per level) to calibrate the
RMSE proxy budget against the true success-rate metric."""
import os, sys, json, time
import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29777")
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
REPO = "/mnt/workspace/user/lingbot-va"
sys.path.insert(0, REPO)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

from wan_va.configs import VA_CONFIGS
from wan_va.distributed.util import init_distributed
import wan_va.wan_va_server as srv

cfg = VA_CONFIGS["libero_i2av"]
cfg.wan22_pretrained_model_name_or_path = "/tmp/lingbot-va-run/models/lingbot-va-posttrain-libero-long"
cfg.input_img_path = os.path.join(REPO, "example/libero")
cfg.rank = cfg.local_rank = 0; cfg.world_size = 1
import tempfile; cfg.save_root = tempfile.mkdtemp(prefix="rmse_")
init_distributed(1, 0, 0)
model = srv.VA_Server(cfg)

NCHUNKS = 4
LEVELS = [(20, 50), (15, 40), (10, 30), (8, 20), (5, 15), (3, 10)]


def gen_actions(vsteps, asteps, seed=1234):
    cfg.num_inference_steps = vsteps
    cfg.action_num_inference_steps = asteps
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model._reset(prompt=cfg.prompt)
    init_obs = model.load_init_obs()
    acts = []
    for c in range(NCHUNKS):
        a, l = model._infer(init_obs, frame_st_id=c * cfg.frame_chunk_size)
        acts.append(np.asarray(a, dtype=np.float32).copy())
    return np.concatenate([a.ravel() for a in acts])


print("generating full-step reference (20/50)...", flush=True)
ref = gen_actions(20, 50)
rows = []
for v, a in LEVELS:
    t0 = time.time()
    cur = gen_actions(v, a)
    rmse = float(np.sqrt(np.mean((cur - ref) ** 2)))
    maxd = float(np.max(np.abs(cur - ref)))
    rows.append({"video_steps": v, "action_steps": a, "action_rmse": rmse,
                 "action_maxdiff": maxd, "gen_s": round(time.time() - t0, 1)})
    print(f"level {v}/{a}: action_RMSE={rmse:.4f} maxdiff={maxd:.4f}", flush=True)

out = "/tmp/rmse_sr_study"
os.makedirs(out, exist_ok=True)
json.dump(rows, open(os.path.join(out, "rmse_summary.json"), "w"), indent=2)
print("RMSE_MEASURE_DONE", flush=True)

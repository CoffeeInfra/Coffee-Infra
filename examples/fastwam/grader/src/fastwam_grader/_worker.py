"""Engine process for the FastWAM action-inference specialisation.

The MoT world-action model is loaded ONCE (hydra instantiate + release ckpt) and
every request runs ``FastWAM.infer_action`` in-process on a fixed synthetic
observation (seeded image + proprio), mirroring scripts/dryrun_fastwam.py but
passing sigma_shift=5.0 to match the released uncond checkpoint's eval. The
artifact is the normalized action chunk ``pred["action"]`` — a CPU float32
tensor [action_horizon, 7] — whose sha256 the token_exact gate holds bit-identical
to stock.

The candidate role installs the fastwam_spec overlay before the first
``import fastwam``; the reference role is stock. The coordinator times from its
side of the pipe; tensors never cross the pipe (hashed in-process).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

os.environ.pop("PYTHONPATH", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_PROTOCOL_FD = os.dup(1)
_PROTOCOL = os.fdopen(_PROTOCOL_FD, "w")
os.dup2(2, 1)

REPO = "/mnt/workspace/user/iterate/v3/FastWAM"


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload) + "\n")
    _PROTOCOL.flush()


def main() -> int:
    role = sys.argv[1]
    codebase_path = sys.argv[2]
    model_dir = sys.argv[3]            # checkpoints root (DIFFSYNTH_MODEL_BASE_PATH)
    device = sys.argv[4] if len(sys.argv) > 4 else "cuda"

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = model_dir
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "src"))

    overlay = []
    overridden = []
    if role == "cand":
        import fastwam_spec  # noqa: F401  (on sys.path via PYTHONPATH set by caller)
        fastwam_spec.install()
        overlay = fastwam_spec.overlay_files()

    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    ckpt = os.path.join(model_dir, "fastwam_release", "libero_uncond_2cam224.pt")
    initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3")
    cfg = compose(config_name="sim_libero.yaml", overrides=[
        "task=libero_uncond_2cam224_1e-4",
        f"ckpt={ckpt}",
        "model.redirect_common_files=false",
        "EVALUATION.sigma_shift=5.0",
    ])

    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
    model.load_checkpoint(ckpt)
    model.eval().to(device)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    H, W = (int(v) for v in cfg.data.train.video_size)
    proprio_dim = int(cfg.data.train.processor.proprio_output_dim)

    if role == "cand":
        import fastwam_spec
        overridden = fastwam_spec.overridden_modules()

    emit(event="ready", role=role, load_s=load_s, overlay=overlay,
         overridden=overridden, device=device,
         precision_flags={"float32_matmul_precision": torch.get_float32_matmul_precision()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if cmd.get("cmd") == "exit":
            break
        if cmd.get("cmd") != "gen":
            emit(event="error", detail=f"unknown cmd {cmd.get('cmd')!r}")
            continue
        s = cmd["spec"]
        try:
            seed = int(s["seed"])
            image_seed = int(s.get("image_seed", 1234))
            action_horizon = int(s["action_horizon"])
            steps = int(s.get("num_inference_steps", 10))
            g = torch.Generator(device="cpu").manual_seed(image_seed)
            input_image = torch.rand(1, 3, H, W, generator=g) * 2 - 1
            proprio = torch.randn(1, proprio_dim, generator=g)
            kwargs = dict(prompt=s["prompt"], input_image=input_image,
                          action_horizon=action_horizon, proprio=proprio,
                          num_inference_steps=steps, sigma_shift=5.0, seed=seed,
                          rand_device="cpu", compile_action_infer=True, tiled=False)
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                out = model.infer_action(**kwargs)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            action = out["action"].detach().cpu().contiguous()
        except Exception as exc:
            import traceback
            emit(event="gen_error", detail=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc())
            continue

        digest = {"sha256": hashlib.sha256(action.numpy().tobytes()).hexdigest(),
                  "shape": list(action.shape), "dtype": str(action.dtype)}
        dumped = None
        dump_to = cmd.get("dump_to")
        if dump_to:
            try:
                os.makedirs(dump_to, exist_ok=True)
                import numpy as np
                np.save(os.path.join(dump_to, "action.npy"), action.numpy())
                dumped = dump_to
            except OSError as exc:
                emit(event="gen_error", detail=f"could not dump: {exc}")
                continue
        emit(event="done", gen_s=wall, digest=digest, dumped=dumped)

    return 0


if __name__ == "__main__":
    sys.exit(main())

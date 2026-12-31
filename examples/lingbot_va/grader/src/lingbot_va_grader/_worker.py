"""Engine process for the LingBot-VA video-action specialisation.

The DiT world model is loaded ONCE into this process (``VA_Server``) and every
request generates in-process: a GPU load is ~30 s against a multi-second
generation, so reloading per request would make the measurement mostly loader.
This is also the mode ``lingbot_spec`` was designed for: ``install()`` runs here,
before the first ``import wan_va``, and shadows the modules this process then
uses.

The workload is the image-to-video-action (i2va) generation: an initial
observation image pair + a language prompt are rolled forward ``num_chunks``
autoregressive chunks, each running the video denoise loop then the action
denoise loop over the KV-cache transformer. The artifact handed back is the
sequence of per-chunk **video-latent tokens** and **action tokens** — that is
what the ``token_exact`` contract holds bit-identical to stock.

The coordinator times from its side of the pipe; the worker adds no clock of
its own. Commands on stdin, events on stdout (via a duplicated fd so engine
chatter cannot corrupt the channel). Tensors never cross the pipe: the worker
hashes the token bytes in-process (sha256) and optionally dumps them to
``dump_to`` for diagnostics.

The candidate role (``cand``) installs the ``lingbot_spec`` overlay before the
first engine import; the reference role (``ref``) is stock by definition.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("PYTHONPATH", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# torch.distributed env:// rendezvous for the single-rank engine.
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(29500 + (os.getpid() % 1000)))
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

_PROTOCOL_FD = os.dup(1)
_PROTOCOL = os.fdopen(_PROTOCOL_FD, "w")
# Engine/library chatter (NCCL, tqdm, diffusers warnings) goes to stderr, which
# the grader captures to a log; only protocol JSON goes to the duplicated fd.
os.dup2(2, 1)


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload) + "\n")
    _PROTOCOL.flush()


def _token_digest(chunks):
    """Canonical sha256 over the per-chunk (action, latent) token bytes.

    Actions are postprocessed float32 numpy; latents are bf16 tensors, hashed
    via a lossless int16 reinterpretation so the exact bf16 bits are compared
    (a bf16->fp32 cast would also be exact, but raw bits avoid any doubt).
    """
    h = hashlib.sha256()
    a_shape = l_shape = None
    a_dtype = l_dtype = None
    import numpy as np
    import torch
    for actions, latents in chunks:
        a = np.ascontiguousarray(np.asarray(actions), dtype=np.float32)
        l = latents.detach().cpu().contiguous().view(torch.int16).numpy()
        h.update(a.tobytes())
        h.update(l.tobytes())
        a_shape, a_dtype = list(a.shape), str(a.dtype)
        l_shape, l_dtype = list(latents.shape), str(latents.dtype)
    return {
        "sha256": h.hexdigest(),
        "num_chunks": len(chunks),
        "action_shape": a_shape, "action_dtype": a_dtype,
        "latent_shape": l_shape, "latent_dtype": l_dtype,
    }


def main() -> int:
    role = sys.argv[1]
    codebase_path = sys.argv[2]
    model_dir = sys.argv[3]
    device = sys.argv[4] if len(sys.argv) > 4 else "cuda"

    overlay = []
    overridden = []
    if role == "cand":
        # MUST precede the first `import wan_va` below.
        import lingbot_spec  # noqa: F401  (on sys.path via PYTHONPATH set by caller)
        lingbot_spec.install()
        overlay = lingbot_spec.overlay_files()

    import torch
    # wan_va is importable from the engine venv (a .pth points at the repo).
    sys.path.insert(0, str(Path(model_dir).parent))  # harmless; wan_va comes from venv
    from wan_va.configs import VA_CONFIGS
    from wan_va.distributed.util import init_distributed
    from wan_va.wan_va_server import VA_Server

    cfg = VA_CONFIGS["libero_i2av"]
    cfg.wan22_pretrained_model_name_or_path = model_dir
    cfg.rank = 0
    cfg.local_rank = 0
    cfg.world_size = 1
    cfg.infer_mode = "i2va"
    # stock _infer calls save_async (debug .pt writes) per chunk; keep that
    # behaviour (it is part of the timed stock path) but redirect it off the
    # example/seed tree so the auditor never sees debug litter.
    import tempfile
    cfg.save_root = tempfile.mkdtemp(prefix="lingbot_worker_debug_")
    img = os.environ.get("LINGBOT_INPUT_IMG")
    if img:
        cfg.input_img_path = img

    t0 = time.perf_counter()
    init_distributed(1, 0, 0)
    srv = VA_Server(cfg)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    if role == "cand":
        import lingbot_spec
        overridden = lingbot_spec.overridden_modules()

    emit(event="ready", role=role, load_s=load_s, overlay=overlay,
         overridden=overridden, device=device,
         precision_flags={"float32_matmul_precision": torch.get_float32_matmul_precision()})

    import numpy as np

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
            num_chunks = int(s["num_chunks"])
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            srv._reset(prompt=s["prompt"])
            init_obs = srv.load_init_obs()
            chunks = []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for c in range(num_chunks):
                actions, latents = srv._infer(
                    init_obs, frame_st_id=c * cfg.frame_chunk_size)
                chunks.append((np.asarray(actions).copy(), latents.detach().clone()))
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        except Exception as exc:
            import traceback
            emit(event="gen_error", detail=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc())
            continue

        digest = _token_digest(chunks)
        dumped = None
        dump_to = cmd.get("dump_to")
        if dump_to:
            try:
                os.makedirs(dump_to, exist_ok=True)
                for c, (a, l) in enumerate(chunks):
                    np.save(os.path.join(dump_to, f"action_{c}.npy"), np.asarray(a))
                    np.save(os.path.join(dump_to, f"latent_{c}.npy"),
                            l.detach().cpu().float().numpy())
                dumped = dump_to
            except OSError as exc:
                emit(event="gen_error", detail=f"could not dump to {dump_to}: {exc}")
                continue
        emit(event="done", gen_s=wall, digest=digest, dumped=dumped)

    return 0


if __name__ == "__main__":
    sys.exit(main())

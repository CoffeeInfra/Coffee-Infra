# Building the LingBot-VA quality-budget (tier-3) environment

This example shares the **engine + simulator environment** with the
[`lingbot_va`](../lingbot_va/ENV.md) token_exact example — follow that guide to
build:

- the engine venv (torch 2.9.x cu128+, diffusers 0.36, transformers 4.55.2,
  `wan_va` exposed via `.pth`),
- the LIBERO simulator client venv (Python 3.10, **mujoco 2.3.7** for fidelity,
  robosuite 1.4.0),
- the NVIDIA EGL userspace (arch/driver-matched `libnvidia-gl` extraction),
- the staged checkpoint on local NVMe.

Everything there applies here. This document covers only what is **additional**
for the tier-3 success-rate grader.

## What is different from token_exact

The token_exact grader runs simulator-free i2va generation and gates on
bit-identical tokens. **This grader runs real LIBERO-Long episodes** and gates on
the task **success rate** (the true metric), allowing output-changing
approximations within a tolerance. It therefore needs the full simulator stack
(engine venv + client venv + EGL) working, not just the engine.

## Additional pieces (in this directory)

- `cand_server.py` — model-server wrapper: applies the candidate `lingbot_spec`
  overlay (from `LINGBOT_CODEBASE`) before importing `wan_va`, and accumulates
  per-chunk inference wall time to `LINGBOT_TIMING_FILE` (for the speedup score).
  With `LINGBOT_CODEBASE` unset it is stock + timing (used for the reference).
- `quality_run.sh` — orchestrates one evaluation role: launches one model server
  + one mujoco sim client per task, waits for the episodes, aggregates per-task
  SR + inference timing into `OUT_DIR/result.json`, then cleans up. Reuses
  `subset_run_server.sh` / `run_client.sh` from the shared harness.
- `grader/` — the tier-3 `Grader`: runs `quality_run.sh` for candidate and stock,
  gates per-task SR >= baseline − tolerance, scores the inference speedup.
- `make_refdata.py` — runs the stock subset once and freezes
  `taskdata/baseline_sr.json`.

## Harness paths

`quality_run.sh` calls the shared harness in `/mnt/workspace/user/lingbot-va-env/`
(`env.sh`, `subset_run_server.sh`, `run_client.sh`). `env.sh` fixes:
`VENV` (engine), `REPO` (wan_va), `CLIENT_VENV` (py3.10 sim, in `run_client.sh`),
`LIBERO_CONFIG_PATH`, EGL vars, MPS. **Adjust these to your machine** (or rebuild
per `../lingbot_va/ENV.md`); the grader inherits them.

> Portability: the harness paths are machine-specific defaults. For a fresh
> machine, build the envs per `../lingbot_va/ENV.md` and point `env.sh` /
> `run_client.sh` at your venv/repo/checkpoint paths. The CUDA kernel surface
> (`lingbot_spec/kernels/build.py`) auto-detects the GPU arch (sm_100a on GB200,
> sm_120a on RTX 5090).

## Freeze the baseline + verify

```bash
cd /path/to/iterate/v3
# freeze stock per-task SR on the precision subset (runs real episodes):
env -u PYTHONPATH uv run python examples/lingbot_va_quality/make_refdata.py
# acceptance gate: grade the stock seed (cand==ref) — speedup ~1.00x, SR gate passes:
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/lingbot_va_quality/task.yaml --run-dir /tmp/lingbot_quality_check --check
```

## Cost note

Each grade runs real episodes for BOTH candidate and stock on the subset
(default tasks {2,5,6,8} × 20 episodes). Expect tens of minutes per role. Raise
`grader.args.episodes_per_task` for statistical power at the cost of grade time;
`tolerance_points` sets the allowed per-task SR drop (default 3 points).

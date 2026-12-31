# LingBot-VA quality-budget specialisation (tier-3, success-rate gate)

The **lossy** sibling of [`lingbot_va`](../lingbot_va/) (token_exact). Evolve
inference accelerations that **may change the delivered actions** — fewer denoise
steps, step/layer caching, FP8/NVFP4, sparser attention — as long as the robot
still succeeds on the precision-sensitive LIBERO-Long tasks within a success-rate
tolerance. The gate is the **true metric** (real rollouts), not a tensor proxy.

## Contract

- **tier-3 `quality_budget`**, probe `libero_success_rate`, distance
  `success_rate_drop` budget 3 points.
- Grader runs real LIBERO-Long episodes on the precision subset **{2, 5, 6, 8}**
  (stove/moka-pot, book-into-caddy, mug+pudding, dual-moka-pot — the tasks INT4
  probing showed are most approximation-sensitive).
- Gate: per-task candidate SR >= frozen stock baseline SR − `tolerance_points`.
- Score: inference speedup (stock / candidate inference-seconds-per-episode),
  measured from the same rollouts via a server timing shim.

## Layout

```
lingbot_va_quality/
  task.yaml              tier-3 contract + subset + grader args + sentinels
  ENV.md                 env (shares ../lingbot_va/ENV.md) + tier-3 additions
  cand_server.py         model-server wrapper: overlay + inference timing shim
  quality_run.sh         orchestrates one role: servers+clients -> SR+timing
  make_refdata.py        freeze stock baseline SR (taskdata/baseline_sr.json)
  grader/src/lingbot_quality_grader/grader.py   tier-3 SR Grader
  seed/                  workspace.repo: lingbot_spec overlay + kernels (as lingbot_va)
  taskdata/              PRIVATE: baseline_sr.json
```

## Run

```bash
cd /path/to/iterate/v3
env -u PYTHONPATH uv run python examples/lingbot_va_quality/make_refdata.py   # freeze baseline
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/lingbot_va_quality/task.yaml --run-dir <run> --check        # acceptance
# evolution:
#   ... --generations 50 --n-children 5 --top-k 2 agents.model=<id> agents.settings=<json> \
#       spec.plateau_generations=0
```

## Versus token_exact

| | lingbot_va (token_exact) | lingbot_va_quality (tier-3) |
|---|---|---|
| output change | forbidden (bit-identical) | allowed within SR budget |
| gate | sha256 of i2va tokens | real LIBERO success rate |
| speedup ceiling | ~8.8x (lossless) | higher (approximation unlocked) |
| grade cost | ~30 min (sim-free) | tens of min/role (real rollouts) |
| accuracy | preserved exactly | bounded drop on precision tasks |

The lossless example found ~8.8x (CUDA graphs + host-path elimination). This
example explores beyond that by trading bounded task success for speed.

# LingBot-VA video-action specialisation

Evolve lossless inference accelerations of the **LingBot-VA** autoregressive
video-action diffusion world model (LIBERO-Long checkpoint) on one GB200, under
a **tier-2 `token_exact`** contract: the generated video-latent + action tokens
must stay **bit-identical** to stock. Only lossless changes (fusion, layout,
dispatch, CUDA-graph capture, hoisting loop invariants, removing host sync) are
in scope — no precision reduction, quantisation, or output-changing approximation.

## Layout

```
lingbot_va/
  task.yaml                 contract + shapes + grader args + spec + sentinels
  ENV.md                    engine env spec card (versions, staging, --check)
  make_refdata.py           freeze stock token digests (drives the grader's worker)
  engine-requirements.lock.txt
  grader/
    pyproject.toml          hatchling, stdlib-only
    src/lingbot_va_grader/
      grader.py             Grader + _Worker (pipe protocol, tier-2 exactness gate)
      _worker.py            engine process: VA_Server i2va generation, token sha256
      workload.py           Scenario (num_chunks) + PromptPool
  seed/                     <- workspace.repo: the run's git repo
    bench.py                local A/B harness (bit-exactness + timing vs refdata)
    lingbot_spec/__init__.py  overlay finder, TARGETS=("wan_va",) + kernels
    lingbot_spec/overlay/   EMPTY at seed = stock behaviour (Python/Triton surface)
    lingbot_spec/kernels/   CUDA/C++ surface: build.py + src/*.cu (nvcc sm_100a, ctypes)
    refdata/prompts.json    PUBLIC local prompt pool
    refdata/reference.json  PUBLIC stock digests (added by make_refdata)
  taskdata/                 PRIVATE (grader.private) — agents cannot read
    prompts.json            graded prompt pool
    reference.json          graded stock digests (added by make_refdata)
```

## Rebuild + verify (see ENV.md for detail)

```bash
cd /mnt/workspace/user/iterate/v3
# 1. framework venv
env -u VIRTUAL_ENV -u PYTHONPATH uv sync --group dev
# 2. engine venv + wan_va .pth + stage weights (ENV.md)
# 3. freeze stock reference
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python examples/lingbot_va/make_refdata.py
# 4. acceptance gate: stock seed grades ~1.00x
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
    --task examples/lingbot_va/task.yaml --run-dir /tmp/lingbot_check --check
```

## Iterate locally

```bash
cd examples/lingbot_va/seed
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py            # overlay on
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py --no-overlay  # stock
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py --scenario c4 --reps 5
```

A digest match = bit-identical to stock (passes the gate); a digest change = the
grader will fail the candidate. The bench ratio is a smoke test against local
stock times, not the score (the grader draws its own prompts and re-times stock).

## The workload

i2va generation: an initial observation image pair + a language prompt rolled
forward `num_chunks` autoregressive chunks (each a 20-step video + 50-step action
denoise loop over the KV-cache DiT). Scored ladder `num_chunks` ∈ {2,4,8};
off-spec {3,6}. Resolution 128×128, two cameras, fixed step counts. Score =
geomean latency speedup over the scored ladder.

## Where the time goes (measured, stock GB200)

The DiT forward is CPU-dispatch-bound (~800 small kernels/forward, ~45 ms clean;
GPU high-util but ~300 W of 1200 W). Single-rank FSDP wrapping (~1.9x/chunk),
per-step `scheduler.step` `.cpu()` sync, per-step mesh-id/embedding re-derivation,
unfused fp32 modulation chains, and per-chunk `save_async` host writes are the
fixed-shape costs the sentinels target. All are lossless under `token_exact`.

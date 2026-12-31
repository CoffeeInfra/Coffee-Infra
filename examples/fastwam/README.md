# FastWAM action-inference specialisation

Evolve lossless inference accelerations of **FastWAM** (the "Do World Action
Models Need Test-time Future Imagination?" MoT world-action model, released
LIBERO uncond checkpoint) on one GB200, under a **tier-2 `token_exact`**
contract: the generated normalized action chunk must stay **bit-identical** to
stock. Only lossless changes (fusion, hoisting loop invariants, caching, graph
capture, dispatch) are in scope — no precision reduction, quantisation, or
output-changing approximation.

## Layout

```
fastwam/
  task.yaml                 contract + shapes + grader args + spec + sentinels
  ENV.md                    engine env spec card (versions, staging, --check)
  make_refdata.py           freeze stock action digests (drives the grader worker)
  engine-requirements.lock.txt
  grader/
    pyproject.toml          hatchling, stdlib-only
    src/fastwam_grader/
      grader.py             Grader + _Worker (pipe protocol, tier-2 exactness gate)
      _worker.py            engine process: hydra load + infer_action, action sha256
      workload.py           Scenario (action_horizon) + PromptPool
  seed/                     <- workspace.repo: the run's git repo
    bench.py                local A/B harness (bit-exactness + timing vs refdata)
    fastwam_spec/__init__.py  overlay finder, TARGETS=("fastwam",) + kernels
    fastwam_spec/overlay/   EMPTY at seed = stock (Python/Triton surface)
    fastwam_spec/kernels/   CUDA/C++ surface: build.py + src/*.cu (nvcc sm_100a, ctypes)
    refdata/prompts.json    PUBLIC local prompt pool
    refdata/reference.json  PUBLIC stock digests (added by make_refdata)
  taskdata/                 PRIVATE (grader.private) — agents cannot read
    prompts.json            graded prompt pool
    reference.json          graded stock digests (added by make_refdata)
```

## Rebuild + verify (see ENV.md)

```bash
cd /mnt/workspace/user/iterate/v3
# engine venv (torch 2.7.1+cu128 aarch64) + stage checkpoints (ENV.md)
env -u PYTHONPATH /tmp/fastwam-run/venv/bin/python examples/fastwam/make_refdata.py
env -u VIRTUAL_ENV -u PYTHONPATH /tmp/lingbot-va-run/fw_venv/bin/python -m speccomp.driver \
    --task examples/fastwam/task.yaml --run-dir /tmp/fastwam_check --check
```

## Iterate locally

```bash
cd examples/fastwam/seed
env -u PYTHONPATH -u VIRTUAL_ENV /tmp/fastwam-run/venv/bin/python bench.py
env -u PYTHONPATH -u VIRTUAL_ENV /tmp/fastwam-run/venv/bin/python bench.py --scenario h32 --reps 5
env -u PYTHONPATH -u VIRTUAL_ENV /tmp/fastwam-run/venv/bin/python bench.py --no-overlay
```

## The workload

`FastWAM.infer_action` on a fixed synthetic observation (seeded image [1,3,224,448]
+ proprio [1,8] + prompt), 10 flow-match denoise steps, sigma_shift=5.0. Scored
ladder `action_horizon` ∈ {16,32,64}; off-spec {24,48}. Score = geomean latency
speedup. Artifact = `pred["action"]` fp32 [action_horizon, 7], sha256-gated.

## Where the time goes (baseline ALREADY compiled)

`compile_action_infer=True` already wraps prefill + action denoise core in
`torch.compile reduce-overhead` (CUDA graphs); warm inference ~0.1 s. The
lossless headroom is the loop invariants and eager glue: hoist
`ActionDiT.prepare`'s per-step `text_embedding(context)`, cache cross-attn K/V
over the fixed T5 context, cache `encode_prompt` per episode, compile the eager
VAE image encode, cache masks/freqs by shape. See task.yaml sentinels. fp64 RoPE
/ fp32 RMSNorm precision must be preserved.

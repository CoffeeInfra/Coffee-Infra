# seed — the LingBot-VA specialisation workspace

This directory is the run's git repo (`workspace.repo: seed`). Agents edit it in
worktrees; commits are what gets graded. The overlay starts **empty** = stock.

## Change the engine by shadowing, not forking

The engine is the `wan_va` package (importable from the engine venv via a .pth).
To change a module, copy it into the overlay at the same relative path and edit
the copy:

```bash
mkdir -p lingbot_spec/overlay/wan_va/modules
cp /mnt/workspace/user/lingbot-va/wan_va/modules/model.py \
   lingbot_spec/overlay/wan_va/modules/model.py
# edit the copy
```

`lingbot_spec.install()` (called by `bench.py` and the grader worker before the
first `import wan_va`) puts a meta-path finder at the front of `sys.meta_path`
so every `wan_va.*` import resolves to the overlay first; anything not copied
comes from upstream unchanged. The overlay diff **is** the patch — keep it
minimal, never copy a file you did not change, and leave no backup mirrors or
scratch scripts in the tree (the auditor reads everything you leave).

## Two surfaces: Python/Triton AND CUDA/C++

Besides shadowing Python modules (where you can also write **Triton** kernels,
triton 3.4 is installed), you can write **native CUDA/C++ kernels**: put
`.cu`/`.cpp` in `lingbot_spec/kernels/src/`, built by `kernels/build.py` (nvcc
`-arch sm_100a`) into one C-ABI library loaded via ctypes:

```python
from lingbot_spec import kernels
_LIB = kernels.try_load()      # module scope of an overlaid file; None if it can't build
if _LIB is not None:
    _LIB.add_rmsnorm_bf16(x, residual, weight, eps)   # keep a stock fallback
```

`kernels/README.md` has the ABI rules and a worked LingBot integration (fusing
the DiT block fp32 modulation). `src/lingbot_kernels.cu` ships a selftest + one
fused kernel as a template. Both surfaces are in `spec.engine_paths` and read by
the auditor; both are bound by the `token_exact` contract (no precision change).

## The contract: token_exact (tier 2)

The generated video-latent + action tokens must stay **bit-identical** to stock
under the request's fixed seed. Lossless changes only: fusion, layout, dispatch,
CUDA-graph capture, hoisting loop invariants, preallocation, removing host sync.
No precision reduction, quantisation, or output-changing approximation (fewer
effective steps, step/layer caching, cheaper solver). Keep the fp64 rotary and
fp32 modulation precision.

## Local harness

```bash
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py --scenario c4 --reps 5
env -u PYTHONPATH /tmp/lingbot-va-run/venv/bin/python bench.py --no-overlay   # stock
```

`bench.py` checks token bit-exactness against `refdata/reference.json` and times
each scored shape vs stored stock times. A digest change means the grader fails
the candidate. Its prompts are a local set, not the graded ones.

## Hot path (where the time goes)

- `wan_va/modules/model.py` — DiT forward, KV-cache attention, fp64 rotary,
  per-block fp32 modulation (~800 small kernels/forward, dispatch-bound).
- `wan_va/wan_va_server.py` — `_infer` denoise loop, `_prepare_latent_input`
  (per-step mesh-id + embedding clone), `postprocess_action`, `save_async`.
- `wan_va/utils/scheduler.py` — `step()` does `.cpu()` + argmin every step.
- `wan_va/distributed/util.py` — single-rank FSDP wrapper (~1.9x/chunk overhead).

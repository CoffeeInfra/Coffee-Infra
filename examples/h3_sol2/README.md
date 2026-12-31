# h3_sol — making an already-SOTA H3 deployment faster, losslessly

A speccomp example that optimises **vLLM-Omni's MiniMax-H3 pipeline already
configured at the published state of the art**, under a **near-lossless** gate
against the seed's own output.

Sibling of `h3_video`, and the difference is the whole point:

| | `h3_video` | `h3_sol` (this) |
|---|---|---|
| seed | stock dense, 50 steps | FastH3 4-step student + VSA sparse attention |
| step count | a resource to spend (`floor_steps`) | fixed at 4 by the student |
| quality gate | no further from gold than stock@floor_steps | numerically equivalent to the seed |
| what a win is | mostly step reduction + caching | runtime engineering only |
| measured seed speedup vs stock@50 | 1.00x | **11.05x** at the production shape |

## Why this seed, and why the gate is absolute

Both were decided by measurement on one GB200, not by taste.

**The sparse variant Pareto-dominates the dense one.** At 1344x768 / 8 s:

| config | median | LPIPS vs stock@50 gold |
|---|---|---|
| stock dense @50 (gold) | 277.948 s | 0 |
| FastH3-Dense @4 | 30.753 s | 0.6934 |
| **FastH3-VSA @4** | **25.165 s** | **0.6667** |

VSA is 1.22x faster **and** closer to gold. So a budget denominated as "the
sparse variant's extra drift" is **negative** (-0.0268) and would reject the seed
itself. An earlier design proposed exactly that; this data killed it. The dense
variant is simply worse on both axes, so the seed must be VSA.

**With the seed as its own reference, a multiplicative budget grants nothing.**
The parent's gate is `limit = floor_distance * (1 + slack)`. Here gold, floor and
own are the same frozen tensors, so `floor_distance == 0` and any slack still
gives 0 — it silently degenerates to a bit-exact gate. Bit-exactness would forbid
reassociated reductions and fused kernels, which is precisely where Sol-H3's
runtime win lives. Hence `abs_budget`: an **absolute** per-metric tolerance,
calibrated to the drift a real kernel substitution causes.

**Calibrating that tolerance failed three times, and the tolerance is therefore
DECLARED, not measured.** Each failure is informative:

| knob | drift | why it is not a calibration |
|---|---|---|
| `allow_bf16_reduced_precision_reduction` | **exactly 0** | Inert. H3's hot path on sm_100 is quack CuteDSL / TRTLLM, which never consults cuBLAS's bf16 heuristic; the engine only *reads* the flag as a cache key. |
| `VLLM_OMNI_USE_QUACK_FP8=0/1` | **exactly 0** | The toggle works (the patch log disappears), but H3 runs **bf16 and uses no FP8 linears**, so the patched ScaledMM path is dead code for this model. |
| `enforce_eager=False` (regional `torch.compile`) | LPIPS **0.365–0.529**, video_rmse **29–59** gray levels | Not arithmetic noise — a **content-level** change, comparable to the seed's entire 0.6667 drift from gold. Calibrating from it would set a tolerance larger than the quality change under test, i.e. no gate at all. |

So the tolerance is set by **scale**: `lpips_vs_gold` and `mel_vs_gold` get
`abs_budget: 0.01`, `video_rmse` gets `1.0` gray level. 0.01 LPIPS is **1.5%** of
the seed's own drift from gold; 1.0 gray level is 0.4% of full scale. Two orders
below the quality change the seed already accepts, far below anything
perceptible, and loose enough to admit rounding-level differences from fusion or
reassociation.

**It is a permission, not a target.** If real candidates turn out bit-exact,
tighten it with evidence. Do not widen it without measuring what widened it.

## The scored set spans the sparse/dense crossover

Measured VSA/Dense speed ratio along a token-count ladder (4 steps, one GB200):

| shape | ~tokens | VSA s | Dense s | VSA/Dense |
|---|---|---|---|---|
| 448x256 / 4 s | 10752 | 1.480 | 1.128 | 0.762x |
| 672x384 / 4 s | 24192 | 3.482 | 2.834 | 0.814x |
| 832x480 / 4 s | 37440 | 5.233 | 4.412 | 0.843x |
| 1024x576 / 4 s | 55296 | 7.251 | 6.531 | 0.901x |
| 576x1024 / 4 s (9:16) | 55296 | 7.133 | 6.405 | 0.898x |
| 832x480 / 8 s | 74880 | 9.791 | 8.701 | 0.889x |
| **1344x768 / 4 s** | 96768 | 12.670 | 13.138 | **1.037x** |
| **1344x768 / 8 s** | 193536 | 24.135 | 29.843 | **1.236x** |

Below ~96768 tokens the seed's own sparse backend is a **net loss**. That is not
a flaw in the task, it is the easiest real win available: a candidate that makes
the sparse path cheap on short sequences — better routing, or a dense fallback
keyed on sequence length — earns a measurable speedup. The scored set therefore
spans the crossover deliberately. A set drawn only from the large end hides that
class of win; one drawn only from the small end grades a configuration that is
suboptimal there and calls the fix a specialisation.

Run-to-run spread on these shapes is 1.1–5.5% (median of 3), far below the
7–12% the parent measured on its small proxies.

## Reproducibility (verified, and it has a wrinkle)

FastH3-VSA is bit-exact reproducible **after one warm-up request**:

```
run0 vs run1/2/3: DIFF  [0]._multimodal_output.audio
run1 vs run2:     SAME      run1 vs run3: SAME      run2 vs run3: SAME
video: always identical
across a process restart: run0 == run0
```

The first request's **audio** differs from every later one. A round-robin walk
over three shapes showed the effect is **global, not per-shape** (only the very
first request in the process is an outlier; shapes B and C were stable from their
first visit). So the one untimed warm-up that `make_refdata.drive()` already
performs is sufficient — but freezing a reference from the *first* request would
freeze the outlier and fail every candidate's audio gate.

## Building it

Engine venv, weights and the FastH3 adapter are shared with `h3_video`; see
[`../h3_video/ENV.md`](../h3_video/ENV.md) and
`/mnt/workspace/user/h3-env-setup/README.md`. Extra requirements:

- **`fastvideo-kernel==0.3.5`** for the VSA backend. Install it with
  **`--no-deps`**: a normal install resolves torch 2.13.0+cu130 → 2.12.0 and
  triton 3.7.1 → 3.7.0, breaking the qualified triple.
- **FastH3 VSA adapter**: `FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA`,
  subpath `vsa-datafree/adapter_model.safetensors` (5.34 GB). The repo is 17.5 GB
  across four variants; the full checkpoints are 144 GB and are **not** needed.

References are built in two phases under two interpreters, because dumping needs
vllm-omni and the thresholds need lpips, which deliberately lives only in the
grader venv:

```bash
# 1. dump tensors — ENGINE venv, with the FastH3 wiring in the environment
cd examples/h3_sol
H3_ADAPTER=/opt/h3sol/models/FastH3-adapters/vsa-datafree/adapter_model.safetensors \
H3_ATTN_BACKEND=FASTVIDEO_VSA \
env -u VIRTUAL_ENV -u PYTHONPATH /opt/h3sol/h3/.venv/bin/python make_gold_refs.py --phase dump

# 2. thresholds — GRADER venv (lpips)
env -u VIRTUAL_ENV -u PYTHONPATH <run-dir>/private/grader_venv/bin/python \
    make_gold_refs.py --phase thresholds

# 3. acceptance gate — run dir on LOCAL disk (see h3_video ENV.md pitfall)
env -u VIRTUAL_ENV -u PYTHONPATH /opt/h3sol/setup/fw-venv/bin/python -u -m speccomp.driver \
    --task examples/h3_sol/task.yaml --run-dir /opt/h3sol/runs/sol-check --check
```

## Relationship to NVIDIA Sol-H3

Sol-H3's published figures are **latency only** — the page reports no PSNR, SSIM,
LPIPS, FVD or any drift metric, and flags that its baseline comparison changes
step count (50 → 4). Its 11–15x is dominated by the four-step LoRA distillation,
not by runtime engineering; the default adapter is the same
`FastH3-4-step-Preview-v1-Dense-DataFree` this engine ships support for.

Its 1x-GPU rows are 11.31x (5 s) and 13.38x (10 s) on a **B300**. Our seed reaches
**11.05x at 8 s on one GB200** — different hardware and duration, so not directly
comparable, but the same order. The gap this task is chasing is therefore the
runtime remainder, not an order of magnitude.

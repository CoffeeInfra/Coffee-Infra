# Building the FastWAM tier-3 (quality_budget) environment

The **lossy** sibling of [`../fastwam`](../fastwam/) (token_exact). Shares that
example's engine venv and checkpoints — read its `ENV.md` §1–2 first. This card
covers only what tier 3 adds: **a working LIBERO simulator**, because the gate is
real rollouts, not a tensor digest.

> Why this task exists: the token_exact run reached **2.5718x** (101.2 ms →
> 39.3 ms per action chunk) and stalled. An nsys graph-node profile showed
> GEMM + attention + conv = **24.18 ms of 35.51 ms device time (68%)**, and under
> bit-exactness none of it can be replaced. The workload is **weight-streaming
> bound** (17.49 GB of weights per call → **2.19 ms** floor at 8 TB/s, while
> cuBLAS achieves only 13.5% of that bandwidth at M=32). Tier 3 unlocks the
> megakernel / fp8 / fewer-steps levers that can attack that 68%.

---

## 0. What is reused vs built

| piece | source |
|---|---|
| engine venv `/tmp/fastwam-run/venv` | `../fastwam/ENV.md` §1 (py3.10, torch 2.7.1+cu128) |
| checkpoints `/tmp/fastwam-run/checkpoints` | `../fastwam/ENV.md` §2 (26 GB, local NVMe) |
| **mujoco 3.3.2 / robosuite 1.4.1 / bddl / gym 0.25.2** | **already in the lock file** — no extra install |
| LIBERO repo | reuse `/mnt/workspace/user/lingbot-va-env/LIBERO` |
| eval harness | reuse FastWAM's own `experiments/libero/` (manager, worker_pool, eval_single, summarize) |
| **NVIDIA EGL userspace** | **build (below)** — containers ship compute libs only |
| **LIBERO config** | **build (below)** — else first import prompts interactively |
| **local engine repo copy** | **build (below)** — NAS imports cost minutes per worker |

FastWAM's released eval uses **mujoco 3.3.2**, unlike LingBot-VA which needs
2.3.x for fidelity. Do not "fix" this by downgrading.

---

## 1. LIBERO on path + config

```bash
SP=/tmp/fastwam-run/venv/lib/python3.10/site-packages
L=/mnt/workspace/user/lingbot-va-env/LIBERO
echo "$L" > "$SP/libero_repo.pth"
[ -f "$L/libero/__init__.py" ] || touch "$L/libero/__init__.py"
```

Write `$FWQ_ENV/libero_config/config.yaml` with keys `benchmark_root`,
`bddl_files`, `init_states`, `datasets`, `assets` pointing at
`$L/libero/libero/{,bddl_files,init_files,assets}` and `$L/datasets`, then export
`LIBERO_CONFIG_PATH` to its directory. Without it, `import libero.libero` calls
`input()` and dies with `EOFError` under a non-interactive shell.

`datasets` may legitimately not exist — rollouts need `init_files`, not the
demonstration datasets. The warning is harmless.

Verify:
```bash
python -c "from libero.libero import benchmark; \
print(benchmark.get_benchmark_dict()['libero_10']().n_tasks)"   # 10
```

## 2. Headless NVIDIA EGL (the part that is actually missing)

The system has only `libEGL_mesa` (software). Extract the userspace matching
**your driver major and arch** — a mismatch fails EGL init:

```bash
# driver from: nvidia-smi --query-gpu=driver_version --format=csv,noheader
mkdir -p /tmp/fastwam-quality-env/egl && cd /tmp/fastwam-quality-env/egl
curl -fsSL -o gl.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/libnvidia-gl-580_580.105.08-0ubuntu1_arm64.deb
dpkg-deb -x gl.deb extracted
# -> extracted/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.580.105.08
```

Write `10_nvidia.json` with `ICD.library_path` = that absolute `.so`, then:

```bash
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/fastwam-quality-env/egl/10_nvidia.json
export LD_LIBRARY_PATH=/tmp/fastwam-quality-env/egl/extracted/usr/lib/aarch64-linux-gnu
```

`env.sh` in `$FWQ_ENV` sets all of this; `quality_run.sh` sources it.

**Verify rendering, not just import** — create an `OffScreenRenderEnv`, `reset()`,
and check the frame is not black:
```
EGL render OK shape=(224,224,3) mean=69.4 std=43.9   # std>1 => real image
```
(`reset()` returns obs; there is no `get_observation()` method.)

## 3. Local engine repo copy

`fastwam` resolves through the venv `.pth` to the NAS checkout, and
`experiments/libero` is on NAS too. Measured: a rollout worker spent **2 min wall
with 2 s CPU** in `D` state just importing. A grade loads the model once per task,
so this is paid 4× per grade.

```bash
mkdir -p /tmp/fastwam-run/repo
cd <NAS FastWAM> && tar -cf - --exclude='./checkpoints' \
  --exclude='./evaluate_results' --exclude='__pycache__' . \
  | (cd /tmp/fastwam-run/repo && tar -xf -)
```
~8 MB. Verify md5 of `src/fastwam/models/wan22/fastwam.py`,
`experiments/libero/eval_libero_single.py`, `configs/sim_libero.yaml` against NAS.
`cand_eval.py` does `sys.path.insert(0, REPO/src)`, which wins over the `.pth`, so
this is scoped to this task; `spec.audit.upstream` points at the same local copy.

## 4. The four integration bugs paid for

1. **hydra config resolution.** `eval_libero_single.py` declares
   `@hydra.main(config_path="../../configs")`, and hydra resolves that against the
   file that **calls** the decorated function. `import E; E.eval_single_process()`
   from this example dir made it look for `examples/configs` →
   `Primary config module 'configs' not found`. Fix: `runpy.run_path(<eval file>,
   run_name="__main__")`. The overlay and the class-level timer still apply.
2. **`dataset_stats.json` name.** The eval searches for a file literally named
   `dataset_stats.json` near the checkpoint; the release ships
   `libero_uncond_2cam224_dataset_stats.json`. Pass
   `EVALUATION.dataset_stats_path=<that file>` explicitly or the run dies before
   any inference. `cand_eval.py` appends it if absent.
3. **`PYTHONPATH` pollution.** The grader pops it, but `quality_run.sh` is also the
   `bench_command` an agent runs from its own shell, which exports
   `PYTHONPATH=/opt/venv/lib/python3.12/site-packages`. Then `import torch` binds
   the host 3.12 build and dies with `Failed to load PyTorch C extensions`.
   **`quality_run.sh` unsets `PYTHONPATH`/`VIRTUAL_ENV` itself.**
4. **The timer must preserve the signature.** `eval_libero_single` chooses which
   kwargs to pass by inspecting
   `inspect.signature(model.infer_action).parameters` (`compile_action_infer`,
   `num_video_frames`, ...). A bare `def _timed_infer(self, *a, **kw)` has no named
   parameters, so the eval raises
   `ValueError: FastWAM._timed_infer does not support 'compile_action_infer'`.
   Fix: `@functools.wraps(_orig_infer)` — it sets `__wrapped__`, which
   `inspect.signature` follows.

   Debugging note: the failure surfaces as a loud
   `EGLError(EGL_NOT_INITIALIZED, eglMakeCurrent)` from `MjRenderContext.__del__`
   during cleanup, which looks like a rendering/env problem and is not. Read the
   FIRST traceback in the log, not the last or loudest one — EGL was fine.

## 5. What is measured, and why

`cand_eval.py` wraps `FastWAM.infer_action` with a CUDA-synchronised timer and
writes `{"infer_s", "n_calls", "median_ms", ...}` to `FASTWAM_TIMING_FILE`.

**The score is inference-seconds, not episode wall time.** An episode also
contains mujoco physics + EGL rendering, which no candidate can change; including
them dilutes the ratio toward 1.0 and hides the kernel work. Measured: inference
is only ~15% of episode wall (2.7 s of 59 s), so a 2.6x inference win would show
as ~1.08x on wall time.

### 5.1 And it must be STEADY-STATE inference seconds — the bug that mattered most

The first call in each process pays `torch.compile` + CUDA-graph capture. Measured
on the graded subset (20 eps/task, ~400 calls/task):

| | median/call | first call | raw total |
|---|---|---|---|
| stock task 3 | 91.4 ms | **12.3 s** | 54.03 s |
| champion task 3 | **34.9 ms** | **27.0 s** | 43.59 s |
| stock task 5 | 93.7 ms | 13.0 s | 44.96 s |
| champion task 5 | **34.9 ms** | 27.1 s | 39.53 s |

Scoring **raw totals** gave the champion **1.191x**. Scoring **steady state**
(first 2 calls per process dropped) gives **2.631x** — which matches the
token_exact benchmark's 2.5718x and the per-call medians (91.4/34.9 = 2.62x).

The champion compiles MORE graphs (T5, VAE), so its one-time cost is 27 s vs
stock's 12 s. Over ~400 calls that single call is 23–29% of the raw total.

**This is worse than dilution: raw totals PENALISE adding graphs.** A metric that
charges 15 extra seconds for compiling T5/VAE would teach the search to *avoid*
compilation and megakernels — exactly the opposite of this task's goal. Always
score steady state; `FASTWAM_WARMUP_CALLS` (default 2) sets how many leading calls
are dropped, mirroring the token_exact grader's `warmup_rounds` +
`burn_first_block`.

`baseline_timing.json` carries `timing_basis` and keeps `raw_total_infer_s` for
audit; the pre-fix version is backed up as `baseline_timing.rawtotal.bak`. If you
change the warmup rule you MUST recompute the baseline on the same rule — the
recorded `per_call_ms` series makes that possible without re-running rollouts.

Rollouts must run on **local disk**: the timer writes frequently and small NAS
writes silently fail, which would read `infer_s=0` and score 0.

Tasks run **sequentially** — one GPU, and inference timing is only valid on an
exclusive device.

### 5.2 Two framework behaviours to know about when the seed is NOT stock

This task's `seed/` carries the token_exact champion, so the run's "baseline"
(the seed measured against true stock) is **2.63x, not 1.00x**. Two consequences:

1. **`[noise]` line is misleading, but harmless.** `driver.py` sets
   `ctx.noise_floor = base_plan.true_score` and `context.py:render_noise` reports
   `abs(noise_floor - 1)` as the harness's "no change" error — here 163.2%. That
   framing assumes the seed IS stock. It is **prompt text only**: `noise_floor`
   has no other consumer (no gate reads it), and the bar it publishes
   ("treat anything under 2.632x as unproven") coincides with "beat the incumbent",
   which is the correct behaviour anyway. Do not "fix" it by editing the framework
   — other tasks rely on the seed-is-stock assumption.

2. **On resume, `task.yaml` AND CLI overrides are BOTH ignored.**
   `driver.py:resolve_run` does:
   ```python
   config, task_dir = load_config(task, overrides)
   if run_dir is not None and (run_dir / "config.yaml").exists():
       config = _build(Config, yaml.safe_load((run_dir/"config.yaml").read_text()), ...)
       return paths, config, paths.task_dir()      # overrides discarded here
   ```
   So editing `task.yaml` (description, sentinels, `control_slots`, ...) and
   relaunching into the SAME run dir changes **nothing**. Measured here: the run
   config still held `control_slots: 0`, `replay_history: false` and a 6766-char
   description while `task.yaml` had `1`, `true` and 9360 chars — a whole
   "write CUDA, these directions are measured dead ends" mandate that no agent
   ever read.

   To change an existing run: **edit `<run_dir>/config.yaml` directly** (back it
   up first), or use a fresh `--run-dir`. Verify after relaunch, e.g. the
   `[control] N of K slot(s)` line only prints when `control_slots > 0`.

3. **A stale baseline is REUSED, not re-measured.** The driver picks
   `next(p for p in store.all() if p.generation == -1 and p.result_ref)` and only
   measures a baseline when none exists. So if you change the metric or re-freeze
   `baseline_timing.json` and then relaunch into the **same** run dir, the old
   baseline score survives — measured here as a stale 3.5923x computed with the
   pre-fix denominator 2.4748 s/ep. **Use a fresh `--run-dir` after any metric or
   baseline change.** Verify by reading `ref_infer_s_per_ep` in the run's
   `eval_logs/*/quality.json`: it must equal the current `baseline_timing.json`.

## 6. Freeze the baseline, then verify

```bash
cd /path/to/iterate/v3
env -u VIRTUAL_ENV -u PYTHONPATH uv run python examples/fastwam_quality/make_refdata.py
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/fastwam_quality/task.yaml --run-dir /tmp/fastwam_quality_check --check
```

`make_refdata.py` runs role `ref` (**no overlay = true stock**) and writes
`taskdata/baseline_sr.json` + `baseline_timing.json`, backing up any existing
ones. The baseline is true stock even though `seed/` starts from the token_exact
champion — so the reported score is total speedup vs the original engine.

Unlike token_exact, `--check` here is **not** expected to read ~1.00x: the seed
already carries the champion's lossless 2.57x. What `--check` must show is
**SR within budget on every graded task** and a sane inference-time ratio.

## 7. Cost

Baseline eval measured ~8–13 s per episode. 4 tasks × 10 episodes ≈ 9 min of
rollouts, plus one model load per task (~1 min local). Only the candidate rolls
out per grade; stock inference time is frozen, so a grade is ~10–15 min rather
than double.
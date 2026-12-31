# Building the FastWAM engine environment

This guide builds the **engine environment** for the FastWAM action-inference
specialisation example. It is **portable across NVIDIA GPUs** — the reference
machine is one GB200 (sm_100, aarch64), but the same steps work on RTX 5090
(sm_120, x86_64), H100/H200 (sm_90), RTX 4090 (sm_89), A100 (sm_80), etc.
Architecture-specific choices are called out explicitly.

> Scope: the **engine** layer only. The evolution *framework* venv (`uv sync` at
> the repo root) and the *grader* venv (`uv pip install -e ./grader`, stdlib-only)
> are separate — see `../ENGINE_ENV.md`. The engine is the pure-Python `fastwam`
> package (a Wan2.2-TI2V-5B Mixture-of-Transformers world-action model); the
> overlay shadows `fastwam.*` and the `kernels/` surface compiles candidate CUDA
> via nvcc.

---

## 0. Prerequisites

- **OS**: Linux (Ubuntu 22.04/24.04 tested), x86_64 or aarch64.
- **GPU driver**: recent NVIDIA driver; CUDA 12.8+ runtime for Blackwell
  (sm_100/sm_120), CUDA 12.x for Hopper/Ada/Ampere. Check `nvidia-smi`.
- **CUDA toolkit (nvcc)**: only for the candidate CUDA kernel surface. CUDA 12.8+
  for Blackwell (`sm_100a`/`sm_120a`); `kernels/build.py` auto-detects the arch.
- **Python**: **3.10** (FastWAM pins torch 2.7.1 and the deps below are qualified
  on 3.10). [`uv`](https://docs.astral.sh/uv/) manages venvs / standalone Python.
- **Disk**: ~30 GB for checkpoints on local NVMe (NAS reads are slow), plus venv.
- **Strip host env pollution**: prefix engine commands with
  `env -u PYTHONPATH -u VIRTUAL_ENV` (images often export a system stack).

### Detect your GPU architecture

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

| GPU | compute_cap | nvcc target | torch CUDA wheel |
|---|---|---|---|
| GB200 / B200 | 10.0 | `sm_100a` | cu128 |
| RTX 5090 | 12.0 | `sm_120a` | cu128 |
| H100 / H200 | 9.0 | `sm_90a` | cu12x |
| RTX 4090 | 8.9 | `sm_89` | cu12x |
| A100 | 8.0 | `sm_80` | cu11x / cu12x |

**Blackwell (10.0 / 12.0) needs a cu128-or-newer torch wheel** — the default cu126
wheel lacks sm_100/sm_120 kernels. `kernels/build.py` picks `sm_<cap>a`
automatically; override with `FASTWAM_CUDA_ARCH`.

---

## 1. Engine venv

```bash
export FASTWAM_VENV=$HOME/venvs/fastwam          # choose your own path
export REPO=/path/to/FastWAM                   # the FastWAM repo checkout
env -u VIRTUAL_ENV -u PYTHONPATH uv venv "$FASTWAM_VENV" --python 3.10
```

### torch (architecture-aware)

```bash
# Blackwell (GB200 aarch64 OR RTX 5090 x86_64) — cu128:
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$FASTWAM_VENV/bin/python" \
  torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128

# Hopper / Ada / Ampere — cu126 also works:
#   ... torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

- The cu128 index ships both aarch64 and x86_64 wheels; uv picks your platform.
- Install torch from the pytorch index **alone** (do not mix with PyPI in one uv
  command — the dependency-confusion guard rejects it).
- Verify: `env -u PYTHONPATH "$FASTWAM_VENV/bin/python" -c "import torch;
  print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"`.

### Engine dependencies (from PyPI)

```bash
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$FASTWAM_VENV/bin/python" \
  --index-url https://pypi.org/simple \
  torchvision==0.22.1 transformers==4.49.0 einops==0.8.1 accelerate==1.12.0 \
  safetensors==0.5.3 hydra-core==1.3.2 omegaconf==2.3.0 huggingface-hub==0.29.2 \
  numpy==2.2.6 imageio==2.37.0 imageio-ffmpeg==0.6.0 av==15.1.0 datasets==4.8.5 \
  pandas==2.2.3 pyarrow==24.0.0 pillow==12.0.0 rich termcolor tqdm \
  typing-extensions jsonlines gitpython regex packaging modelscope wandb boto3 ftfy
```

Notes:
- **torchvision is required** — Hydra recursively instantiates
  `torchvision.transforms.Resize` in the data processor. On aarch64 the wheel is
  CPU-only (fine; only CPU transforms are used). On x86_64 you may use the cu128
  torchvision instead.
- `torchcodec` (no aarch64 wheel) and `deepspeed`/`wandb` (training-only) are
  **skipped** for inference; `video_utils.py` falls back to pyav.
- No diffusers / flash_attn needed — FastWAM uses torch SDPA.

### Expose `fastwam` (src-layout)

```bash
echo "$REPO/src" > "$FASTWAM_VENV/lib/python3.10/site-packages/fastwam_src.pth"
env -u PYTHONPATH "$FASTWAM_VENV/bin/python" -c "import fastwam; print(fastwam.__file__)"
```

---

## 2. Checkpoints (stage to local NVMe)

```bash
export FASTWAM_CKPT=$HOME/fastwam_assets/checkpoints
mkdir -p "$FASTWAM_CKPT"
# Download (HuggingFace yuanty/fastwam + Wan-AI originals), then copy locally:
#   fastwam_release/libero_uncond_2cam224.pt              (~12 GB, keys mot + proprio_encoder)
#   fastwam_release/libero_uncond_2cam224_dataset_stats.json
#   Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth (~11.4 GB)
#   Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth                  (~2.8 GB)
#   Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/               (tokenizer)
```

Runtime settings (the grader/bench set these):
- `DIFFSYNTH_MODEL_BASE_PATH=$FASTWAM_CKPT` (the loader resolves T5/VAE/tokenizer
  here via a key/shape-hash registry).
- `model.redirect_common_files=false` — use the HF-original T5/VAE files above
  (the DiffSynth converted-safetensors repo is ModelScope-only; registry hashes
  are format-independent).
- `EVALUATION.sigma_shift=5.0` for the released uncond checkpoint.
- The grader's `pipeline_dir` arg = `$FASTWAM_CKPT`; the worker loads
  `fastwam_release/libero_uncond_2cam224.pt` from it.

---

## 3. LIBERO simulator (only for full-episode accuracy rollouts)

The **speedup grader needs no simulator** — it grades `infer_action` on fixed
synthetic observations (dryrun-style). LIBERO is only for the full success-rate
benchmark.

```bash
export LIBERO_ROOT=$HOME/fastwam_assets/LIBERO
git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
touch "$LIBERO_ROOT/libero/__init__.py"   # upstream relies on legacy namespace imports
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$FASTWAM_VENV/bin/python" \
  --index-url https://pypi.org/simple \
  mujoco==3.3.2 bddl==1.0.1 "gym==0.25.2" cloudpickle opencv-python-headless \
  matplotlib numba scipy pynput toml pyyaml networkx future easydict h5py
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$FASTWAM_VENV/bin/python" \
  --no-deps --index-url https://pypi.org/simple robosuite==1.4.1
echo "$LIBERO_ROOT" > "$FASTWAM_VENV/lib/python3.10/site-packages/libero_repo.pth"
```

> FastWAM's released eval uses **mujoco 3.3.2** (unlike LingBot-VA, which needs
> 2.3.x for fidelity). Create a LIBERO config yaml pointing
> `benchmark_root/bddl_files/init_states/assets` at `$LIBERO_ROOT/libero/libero/...`
> and export `LIBERO_CONFIG_PATH`.

### Headless GPU rendering (EGL)

Containers often ship NVIDIA compute libs only (no GL/EGL userspace). Extract the
matching EGL userspace from `libnvidia-gl-<driver-major>` for **your driver and
arch**:

```bash
# driver major from: nvidia-smi --query-gpu=driver_version --format=csv,noheader
# e.g. 580.105.08 -> libnvidia-gl-580, download the .deb for your arch:
#   aarch64 (GB200): .../ubuntu2404/sbsa/libnvidia-gl-580_580.105.08-0ubuntu1_arm64.deb
#   x86_64 (5090):   .../ubuntu2404/x86_64/libnvidia-gl-580_580.105.08-0ubuntu1_amd64.deb
# (NVIDIA CUDA repo: https://developer.download.nvidia.com/compute/cuda/repos/)
mkdir -p "$HOME/fastwam_assets/nvidia-libs"
dpkg-deb -x libnvidia-gl-580_*.deb "$HOME/fastwam_assets/nvidia-libs"
# write 10_nvidia.json pointing at the extracted libEGL_nvidia.so.<version>
```

Run the simulator with:

```bash
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export LD_LIBRARY_PATH="<dir containing the extracted .so files>"
export __EGL_VENDOR_LIBRARY_FILENAMES="$HOME/fastwam_assets/nvidia-libs/10_nvidia.json"
```

The .so dir differs by arch (`aarch64-linux-gnu` vs `x86_64-linux-gnu`); locate
`libEGL_nvidia.so.*` after extraction. Verify with a mujoco offscreen render test.

---

## 4. Reproducibility (the token_exact prerequisite)

Stock FastWAM `infer_action` is **bit-exact reproducible under a fixed seed**
(verified intra- and cross-process). Noise is
`torch.Generator(device="cpu").manual_seed(seed)`; VAE encode returns mu (no
sampling); `self.eval()` everywhere. The artifact is `pred["action"]`, a CPU
float32 tensor `[action_horizon, 7]`; the gate is sha256 equality. On new
hardware, re-verify (same seeded request, two processes, identical sha256), then
freeze references with `make_refdata.py`.

Baseline note: `compile_action_infer=True` already wraps prefill + action denoise
in `torch.compile(mode="reduce-overhead", fullgraph=True)` (CUDA graphs). Warm
inference ~0.1 s; cold compile ~60 s (engine construction, untimed).

---

## 5. Verify (acceptance gate)

```bash
cd /path/to/iterate/v3
env -u PYTHONPATH "$FASTWAM_VENV/bin/python" examples/fastwam/make_refdata.py
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/fastwam/task.yaml --run-dir /tmp/fastwam_check --check
```

Update `grader.args.worker_python` → `$FASTWAM_VENV/bin/python` and `pipeline_dir`
→ `$FASTWAM_CKPT` in `task.yaml`. `--check` ≈ 1.00x means the env is
self-consistent on your box.

---

## 6. Hardware notes & troubleshooting

- **Blackwell torch wheel**: cu126 lacks sm_100/sm_120 kernels → use cu128+.
  Wrong-wheel symptom: `no kernel image is available for execution on the device`.
- **torchvision missing**: Hydra processor instantiation fails with
  `ModuleNotFoundError: torchvision` — install it (CPU aarch64 wheel is fine).
- **aarch64 gaps**: torchcodec (no wheel; pyav fallback), flash-attn (not used).
- **NAS weights**: stage to local NVMe; NAS single-stream ~77 MB/s, load ~45 s
  warm / ~215 s cold. Local NVMe is much faster.
- **EGL version mismatch**: extracted `libnvidia-gl` major must match the host
  kernel driver major, else EGL init fails.
- **Memory**: one engine ~26 GB VRAM; the container memory cgroup may be far
  below host RAM — stagger multiple workers (`--stagger-seconds`) to avoid
  OOM during simultaneous model loads.
- **Measurement noise**: FastWAM inference is fast (~0.1–0.5 s), so relative
  timing noise is high; raise `measure_pairs`/`repetitions` if small gains are
  hard to resolve. The ~1.00x `--check` gate transfers across machines; absolute
  timings do not. Re-run `--check` after any hardware/version change.
  **See §7.4 — on this box the dominant error was NOT random jitter and more
  reps alone did not fix it.**

---

## 7. Rebuild + measurement calibration on a second GB200 (2026-11-24)

### 7.1 Installing the lock file: split torch out

`engine-requirements.lock.txt` is a full 128-line freeze that includes
`torch==2.7.1+cu128`. That local version tag exists **only** on the pytorch
index, so installing the whole lock from PyPI fails. Install torch+torchvision
from cu128 first, then the rest:

```bash
uv venv /tmp/fastwam-run/venv --python 3.10
uv pip install --python .../bin/python torch==2.7.1+cu128 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
grep -v -E '^(torch|torchvision)==' engine-requirements.lock.txt > lock_pypi.txt
uv pip install --python .../bin/python --index-url https://pypi.org/simple -r lock_pypi.txt
```

Verified result: torch 2.7.1+cu128 / cuda 12.8 / cap (10,0), torchvision 0.22.1,
numpy 2.2.6, transformers 4.49.0, triton 3.3.1 — every lock pin honoured.

### 7.2 CUTLASS is absent in a fresh venv (same gap as lingbot_va)

`kernels/build.py::cutlass_includes()` looks for
`<site-packages>/flashinfer/data/cutlass`; a dedicated venv has no flashinfer, so
`report()["cutlass"]` is `false` and the CuTe/tcgen05 surface task.yaml advertises
is silently unavailable. Copy that one directory (~38 MB) from the host's
flashinfer to the same relative path. Kernel then builds in ~17 s at `sm_100a`.

### 7.3 Check which checkout is stock — here it IS clean

Unlike `lingbot_va` (whose `iterate/v3/lingbot-va` copy had the FSDP-skip already
baked in), `iterate/v3/FastWAM` is pristine: HEAD
`7faa711 "Optimize IDM action-only inference"` is by the **upstream author**
(Tianyuan Yuan, matching HF `yuanty/fastwam`), dated 2026-08-20, and
`git status --porcelain` is empty. The already-compiled action-only path is the
released baseline task.yaml declares, not a local optimisation. Verify this
before trusting any checkout: `git log -1 --format='%an %ae %ad'` + `git status`.

**The frozen digests matched exactly — no rebase was needed.** Two separate
processes and the stored reference all gave
`7792c41ddad064021c6ef46913b953d84267972f2eb81e26362088c15e2edeaa` for
`h32|s10||10000`. Contrast `lingbot_va` §7.6, where a different torch *build*
forced a rebase. Always run this probe before deciding to rebase.

### 7.4 The measurement pathology: round-robin × per-shape CUDA graphs

`--check` grades the stock seed against itself, so the true ratio is **1.000**.
Four calibration gates on this box:

| gate | plan order | reps | h16 spread | h32 spread | h64 spread | score |
|---|---|---|---|---|---|---|
| 1 | round-robin | 3 | 1.9% | **29.4%** | 10.3% | 1.035x |
| 2 | round-robin | 5 | 9.0% | 19.6% | 11.4% | 1.019x |
| 3 | grouped | 5 | 6.2% | **27.3%** | 11.0% | 1.049x |
| 4 | grouped | **9** | 9.4% | **7.0%** | 9.7% | **1.023x** |

Two distinct causes, found by dumping the per-rep profile with the *grouped*
local harness (`bench.py --no-overlay --reps 5`):

```
h16 rep1 0.352  rep2 0.111  rep3 0.101  rep4 0.099  rep5 0.102   (all bit-identical)
h32 rep1 0.509  rep2 0.113  rep3 0.102  rep4 0.104  rep5 0.101
h64 rep1 0.492  rep2 0.102  rep3 0.099  rep4 0.099  rep5 0.102
```

1. **Per-shape capture cost.** Every `action_horizon` is its own
   `torch.compile(fullgraph=True)` + `reduce-overhead` CUDA graph, and capture
   needs **~2 calls** (rep1 is still 0.352 s even after a warmup). The grader
   warms only `plan[0]`, so every other shape's first 1–2 *measured* reps are
   pre-capture. With `reps=3` the median IS a pre-capture sample — that is why
   gate 1 reported ~0.46–0.49 s for shapes whose warm time is 0.10 s.
2. **Round-robin re-capture.** The plan cycled `h16,h32,h64,off24,off48,h16,…`.
   Switching shape every request re-captures repeatedly, so the cost recurs
   rather than being paid once — **more reps cannot fix that**.

Fixes applied (both roles always run the identical order, so the original
"drift hits both roles alike" intent is preserved):
- `grader.py`: plan **grouped by scenario** instead of round-robin. This removed
  the systematic inflation (h16 median 0.380 s → 0.101 s).
- `task.yaml`: `repetitions: 9`, `offspec_repetitions: 5`, `measure_pairs: 4`.
  With grouping the capture cost is once per shape, so reps now *do* help: the
  median lands at the 5th sample, inside the captured regime.
- Residual ~8% spread is the engine's own jitter at 0.1 s granularity (single
  warm requests span 0.099–0.113 s). Pushing further needs many more pairs
  (~+4 min per grade), so instead the **noise is fenced off at promotion**:
  `promotion_margin: 0.01 → 0.05`, `min_gain: 0.03 → 0.05`,
  `audit.min_speedup: 1.01 → 1.05`. A 1% margin would promote the measured ~2%
  stock-vs-stock bias as a gain and then measure every later candidate from that
  false base (`bayes/infra_engine.py:promotable_plans`).

**Do not read a `--check` score of 1.02–1.05 as a real speedup here** — it is the
noise floor. Judge the config by the *pair spread* and by whether every shape's
median sits at the warm value (~0.10 s), not by the score alone.

### 7.5 `bench.py` had no GPU lock, but implement agents run concurrently

`driver.py:implement_batch` uses a `ThreadPoolExecutor`, so a generation's
implement agents run **at the same time**, and each runs `bench.py` before and
after every edit. `examples/lingbot_va/seed/bench.py` takes an exclusive
`flock`; FastWAM's did not, so two agents would time each other's kernels —
fatal at 0.1 s/request. Added the same mechanism
(`FASTWAM_GPU_LOCK`, default `/tmp/fastwam_gpu.lock`). `bench.py` is in the
auditor's `exclude` list and is not part of the `fastwam` engine package, so this
is harness infrastructure, not an engine change.

### 7.6 `recipes/library_fastwam.json` was missing

`task.yaml` declares it but the file was absent. `RecipeLibrary` tolerates that
(starts empty, fills as it learns), so it is not fatal; created as
`{"recipes": []}` to match the sibling examples.

### 7.7 The framework venv must be on local disk too

Same as `lingbot_va` §7.4: on this NAS `uv sync` ran 19 m 45 s with 1 s of CPU and
left scikit-learn truncated. Build it on local NVMe and symlink `.venv` to it
(2.84 s), and pass `--run-dir /tmp/...` so the run's repo/worktrees/grader venv
are local as well.

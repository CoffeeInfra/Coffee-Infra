# Building the LingBot-VA engine environment

This guide builds the **engine environment** for the LingBot-VA inference
specialisation example. It is written to be **portable across NVIDIA GPUs** —
the reference machine is one GB200 (sm_100, aarch64), but the same steps work on
RTX 5090 (sm_120, x86_64), H100/H200 (sm_90), RTX 4090 (sm_89), A100 (sm_80), etc.
Architecture-specific choices are called out explicitly.

> Scope: the **engine** layer only. The evolution *framework* venv (`uv sync` at
> the repo root) and the *grader* venv (`uv pip install -e ./grader`, stdlib-only)
> are separate — see `../ENGINE_ENV.md`. The engine is the pure-Python `wan_va`
> package; the overlay shadows `wan_va.*` and the `kernels/` surface compiles
> candidate CUDA via nvcc.

---

## 0. Prerequisites

- **OS**: Linux (Ubuntu 22.04/24.04 tested), x86_64 or aarch64.
- **GPU driver**: a recent NVIDIA driver with CUDA 12.8+ runtime support for
  Blackwell (sm_100/sm_120); CUDA 12.x for Hopper/Ada/Ampere. Check with
  `nvidia-smi` (note the *Driver Version* and *CUDA Version*).
- **CUDA toolkit (nvcc)**: needed only for the candidate CUDA kernel surface.
  CUDA 12.8+ for Blackwell (`sm_100a`/`sm_120a`); 12.x for older archs. The
  `kernels/build.py` auto-detects the target arch from `nvidia-smi`.
- **Python**: 3.10–3.12. The engine runs on 3.12; the LIBERO *simulator* client
  is happiest on 3.10 (mujoco 2.3.7 wheels). [`uv`](https://docs.astral.sh/uv/)
  manages venvs and can fetch a standalone Python.
- **Disk**: ~30 GB for the checkpoint on local NVMe (NAS reads are slow and can
  hang on mmap), plus the venv.
- **Strip host env pollution**: many images export `PYTHONPATH`/`VIRTUAL_ENV`
  pointing at a system stack. Prefix every engine command with
  `env -u PYTHONPATH -u VIRTUAL_ENV` (or unset them in your shell).

### Detect your GPU architecture

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

| GPU | compute_cap | nvcc target | torch CUDA wheel |
|---|---|---|---|
| GB200 / B200 | 10.0 | `sm_100a` | cu128 / cu130 |
| RTX 5090 | 12.0 | `sm_120a` | cu128 / cu130 |
| H100 / H200 | 9.0 | `sm_90a` | cu12x |
| RTX 4090 | 8.9 | `sm_89` | cu12x |
| A100 | 8.0 | `sm_80` | cu11x / cu12x |

**Blackwell (10.0 / 12.0) requires a cu128-or-newer torch wheel** — the default
PyPI cu126 wheel does *not* contain sm_100/sm_120 kernels and will fail at
runtime. The `kernels/build.py` picks `sm_<cap>a` automatically; override with
`LINGBOT_CUDA_ARCH` if needed.

---

## 1. Engine venv

Pick a local-disk path (export it for the rest of the guide):

```bash
export LINGBOT_VENV=$HOME/venvs/lingbot_va        # choose your own path
export REPO=/path/to/lingbot-va                 # the LingBot-VA repo checkout
env -u VIRTUAL_ENV -u PYTHONPATH uv venv "$LINGBOT_VENV" --python 3.12
```

### torch (architecture-aware)

Install a torch wheel whose CUDA build supports your arch. Examples:

```bash
# Blackwell (GB200 aarch64 OR RTX 5090 x86_64) — cu128:
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$LINGBOT_VENV/bin/python" \
  torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128

# Hopper / Ada / Ampere (x86_64) — cu126 is fine:
#   ... torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
```

Notes:
- The cu128 index ships **both** aarch64 and x86_64 wheels; uv picks the right
  one for your platform automatically.
- Do **not** mix the pytorch index with PyPI in one uv command (uv's
  dependency-confusion guard rejects it). Install torch from the pytorch index
  first, then the rest from PyPI in a separate command.
- Verify: `env -u PYTHONPATH "$LINGBOT_VENV/bin/python" -c "import torch;
  print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"`.
  `cuda.is_available()` must be True and the capability must match your GPU.

### Engine dependencies

```bash
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$LINGBOT_VENV/bin/python" \
  --index-url https://pypi.org/simple \
  diffusers==0.36.0 transformers==4.55.2 accelerate einops easydict ftfy \
  websockets msgpack opencv-python "imageio[ffmpeg]" safetensors Pillow numpy
```

`flash_attn` is **optional** — inference uses `attn_mode="torch"` (torch SDPA), so
you do not need to build flash-attn (which is painful on aarch64). If you want
the flashattn backend on x86_64, `pip install flash-attn --no-build-isolation`.

### Expose `wan_va`

The repo's `pyproject.toml` names a different package, so `pip install -e .` does
**not** expose `wan_va`. Add a `.pth` instead:

```bash
echo "$REPO" > "$LINGBOT_VENV/lib/python3.12/site-packages/lingbot_va_repo.pth"
# (use python3.10/3.11 in the path if your venv uses that version)
env -u PYTHONPATH "$LINGBOT_VENV/bin/python" -c "import wan_va; print(wan_va.__file__)"
```

Set the inference attention mode in the checkpoint's `transformer/config.json`:
`"attn_mode": "torch"` (the released `"flex"` is training-only and errors at eval).

---

## 2. Checkpoints (stage to local NVMe)

Download `Robbyant/lingbot-va-posttrain-libero-long` (~24 GB) from HuggingFace or
ModelScope, then **copy to local disk** (NAS single-stream reads can hang during
model load):

```bash
export LINGBOT_CKPT=$HOME/lingbot_assets/lingbot-va-posttrain-libero-long
mkdir -p "$LINGBOT_CKPT"
# huggingface-cli download Robbyant/lingbot-va-posttrain-libero-long --local-dir "$LINGBOT_CKPT"
# or: modelscope download --model Robbyant/lingbot-va-posttrain-libero-long --local_dir "$LINGBOT_CKPT"
```

Point the config at it: edit `wan_va/configs/va_libero_cfg.py`
`wan22_pretrained_model_name_or_path = "$LINGBOT_CKPT"` (the grader/bench also
accept it via args). The grader's `pipeline_dir` arg should be this path.

---

## 3. LIBERO simulator (only for full-episode accuracy rollouts)

The **speedup grader does not need the simulator** — it grades i2va generation on
fixed inputs. You only need LIBERO for the full success-rate benchmark.

```bash
export LIBERO_ROOT=$HOME/lingbot_assets/LIBERO
git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
# client venv (Python 3.10 recommended for mujoco 2.3.7 fidelity):
env -u VIRTUAL_ENV -u PYTHONPATH uv venv "$HOME/venvs/lingbot_client" --python 3.10
env -u VIRTUAL_ENV -u PYTHONPATH uv pip install --python "$HOME/venvs/lingbot_client/bin/python" \
  --index-url https://pypi.org/simple \
  mujoco==2.3.7 robosuite==1.4.0 bddl==1.0.1 "gym==0.25.2" cloudpickle easydict \
  h5py numba scipy opencv-python "imageio[ffmpeg]" matplotlib tqdm websockets \
  msgpack typing_extensions Pillow termcolor pynput future pyyaml
echo "$LIBERO_ROOT" > "$HOME/venvs/lingbot_client/lib/python3.10/site-packages/libero_repo.pth"
```

> **Fidelity note**: use **mujoco 2.3.x**, not 3.x. mujoco 3.x rendering/physics
> deviates from the policy's training distribution and systematically lowers
> success rate (verified: borderline episodes flip to failure on 3.2.7). 2.3.7
> has cp310 wheels for both aarch64 and x86_64.

Create a LIBERO config (avoids the interactive first-import prompt); point
`benchmark_root/bddl_files/init_states/assets` at `$LIBERO_ROOT/libero/libero/...`
and export `LIBERO_CONFIG_PATH` to its directory.

### Headless GPU rendering (EGL)

Containers often ship NVIDIA *compute* libs only (no GL/EGL userspace), so mujoco
falls back to slow CPU rendering. Extract the matching EGL userspace from the
`libnvidia-gl-<driver-major>` package for **your driver version and arch**:

```bash
# Find your driver major: nvidia-smi --query-gpu=driver_version --format=csv,noheader
# e.g. 580.105.08 -> libnvidia-gl-580. Download the .deb for your arch:
#   aarch64 (GB200): .../ubuntu2404/sbsa/libnvidia-gl-580_580.105.08-0ubuntu1_arm64.deb
#   x86_64 (5090):   .../ubuntu2404/x86_64/libnvidia-gl-580_580.105.08-0ubuntu1_amd64.deb
# (from the NVIDIA CUDA repo: https://developer.download.nvidia.com/compute/cuda/repos/)
mkdir -p "$HOME/lingbot_assets/nvidia-libs"
dpkg-deb -x libnvidia-gl-580_*.deb "$HOME/lingbot_assets/nvidia-libs"
# write an EGL vendor json pointing at the extracted libEGL_nvidia.so.<version>:
cat > "$HOME/lingbot_assets/nvidia-libs/10_nvidia.json" <<EOF
{ "file_format_version":"1.0.0",
  "ICD": { "library_path": "$HOME/lingbot_assets/nvidia-libs/usr/lib/.../libEGL_nvidia.so.580.105.08" } }
EOF
```

Then run the simulator client with:

```bash
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export LD_LIBRARY_PATH="$HOME/lingbot_assets/nvidia-libs/usr/lib/..."   # dir with the .so files
export __EGL_VENDOR_LIBRARY_FILENAMES="$HOME/lingbot_assets/nvidia-libs/10_nvidia.json"
```

The library path inside the .deb differs by arch (`aarch64-linux-gnu` vs
`x86_64-linux-gnu`); locate `libEGL_nvidia.so.*` after extraction. Verify with a
mujoco offscreen render test before running rollouts.

---

## 4. Reproducibility (the token_exact prerequisite)

Stock LingBot-VA is **bit-exact reproducible under a fixed RNG seed** (verified
intra- and cross-process). The denoise noise is `torch.randn` from the global
RNG; the grader/bench seed `torch.manual_seed` per request. VAE encode returns mu
(no sampling). If you rebuild on new hardware, re-verify: run the same seeded
request twice in separate processes and confirm the action+latent sha256 match,
then freeze references with `make_refdata.py`.

---

## 5. Verify (acceptance gate)

```bash
cd /path/to/iterate/v3
# freeze stock references (uses the engine venv via grader.args.worker_python):
env -u PYTHONPATH "$LINGBOT_VENV/bin/python" examples/lingbot_va/make_refdata.py
# grade the stock seed against itself — must read ~1.00x on an idle GPU:
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
  --task examples/lingbot_va/task.yaml --run-dir /tmp/lingbot_check --check
```

Update `grader.args.worker_python` and `pipeline_dir` in `task.yaml` to your
`$LINGBOT_VENV/bin/python` and `$LINGBOT_CKPT`. `--check` ≈ 1.00x means the env is
self-consistent on your box; only then are evolution numbers meaningful.

---

## 6. Hardware notes & troubleshooting

- **Blackwell torch wheel**: cu126 wheels lack sm_100/sm_120 kernels → use cu128+.
  Symptom of a wrong wheel: `no kernel image is available for execution on the device`.
- **aarch64 flash-attn / torchvision**: flash-attn has no aarch64 wheel (skip it;
  SDPA is used). torchvision aarch64 wheels are CPU-only — fine, only CPU
  transforms are used.
- **NAS weights**: model load from NAS can hang on mmap; always stage to local
  NVMe. Symptom: worker stuck in `D` state on `folio_wait_bit_common`.
- **CPU quota**: containers may grant few cores (`cat /sys/fs/cgroup/cpu.max`).
  The DiT forward is dispatch-bound; grading needs an idle, exclusive GPU.
- **EGL version mismatch**: the extracted `libnvidia-gl` major must match the
  host kernel driver major, else EGL init fails. Match `nvidia-smi` driver version.
- **Measurement noise**: wall-clock speedups are hardware-specific; the ~1.00x
  `--check` gate transfers across machines, absolute timings do not. Re-run
  `--check` after any hardware/version change.

---

## 7. Rebuild gotchas paid for on a second GB200 (2026-11-24)

Each of these cost real time on a fresh rebuild. They are doc gaps, not machine
quirks, so they are recorded here rather than left to the next agent.

### 7.1 Which checkout is "stock" — there are two, and one is already optimised

| path | state |
|---|---|
| `/mnt/workspace/user/lingbot-va` | **pristine stock** — use this. Matches `spec.audit.upstream` and `va_libero_cfg`'s `/tmp/lingbot-va-run/...` path. |
| `iterate/v3/lingbot-va` | **NOT stock**: `wan_va_server.py` already contains the single-rank FSDP skip (`shard_fn = ... if world_size > 1 else lambda m: m`), i.e. the first sentinel (~1.9x) is baked in. Its cfg also points at `/tmp/lingbot-va-run/...`. |

Pointing the `.pth` at the second one silently inflates the baseline and makes
the FSDP sentinel unscorable. Always diff `wan_va_server.py` against upstream
before trusting a checkout as stock.

### 7.2 `flash_attn` is REQUIRED, not optional (§1 is misleading)

Inference does use `attn_mode="torch"`, but the **pristine**
`wan_va/modules/model.py` imports flash-attn at *module scope*:

```python
try:    from flash_attn_interface import flash_attn_func
except: from flash_attn import flash_attn_func     # raises if absent
```

With neither installed, `import wan_va` fails outright. Two ways out:

1. **Reuse the host's build** (no compile). If the host venv has flash-attn built
   for the *same* torch/python/arch, copy `flash_attn/`, its `.dist-info`, and
   `flash_attn_2_cuda.cpython-312-aarch64-linux-gnu.so` into the engine venv.
   Verified with flash-attn 2.7.4.post1 + torch 2.9.1+cu130 + cp312 aarch64.
2. Apply the import guard (`except ImportError` chain ending in
   `flash_attn_func = None`) — but that edits upstream, which the auditor diffs
   against, so prefer (1).

### 7.3 CUTLASS/CuTe headers are absent in a fresh venv

`kernels/build.py::cutlass_includes()` looks for
`<site-packages>/flashinfer/data/cutlass`. A dedicated engine venv has no
flashinfer, so `report()["cutlass"]` is `false` and the tcgen05/CuTe surface
task.yaml advertises is silently unavailable. Copy that one directory (~38 MB)
from the host's flashinfer into the engine venv at the same relative path. This
changes the build fingerprint, so the shipped `.so` rebuilds once (~9 s).

### 7.4 The framework venv must also be on LOCAL disk

`../ENGINE_ENV.md` says local disk for the engine venv; it applies to the
**framework** venv too. On this NAS, `uv sync --group dev --reinstall` ran
**19 m 45 s with 1 s of CPU** (`futex_wait_queue`, scanning site-packages over
NFS) and left scikit-learn truncated (17 entries, no `__init__.py`, so
`import sklearn.ensemble` failed while `import sklearn` succeeded).

Fix: build on local NVMe and symlink, so plain `uv run` keeps working:

```bash
mv .venv .venv.nas-broken                                  # keep, don't delete
uv venv /tmp/lingbot-framework-venv --python 3.12
ln -s /tmp/lingbot-framework-venv .venv
env -u VIRTUAL_ENV -u PYTHONPATH uv sync --group dev        # 2.84 s
```

Also pass `run.run_dir=/tmp/<run>` to `simple-evolve start` so the run's git
repo, worktrees and grader venv are on local disk too.

### 7.5 Root `README.md` is missing from the distribution

`pyproject.toml` declares `readme = "README.md"`, but the file is absent from
both `v3/` and the `v3_dist` archive. `uv sync` dies in hatchling with
`OSError: Readme file does not exist: README.md`. Restore a root `README.md`
(any accurate content) before syncing.

### 7.6 Frozen digests are tied to the torch BUILD, not just its version

The lock file offers two torch sources — host `/opt/venv` via `.pth`, or
`pip install torch==2.9.1 --index-url .../cu130`. **They are not
interchangeable for `token_exact`.** The host carries an NVIDIA-built
`2.9.1` (version string with no `+cu130` suffix); PyPI ships `2.9.1+cu130`.
Same version number, different kernels, **different token bits**.

Observed on this box with the PyPI wheel, all lock pins honoured:

| | frozen ref (host torch) | fresh PyPI cu130 venv |
|---|---|---|
| `c2\|\|10000` sha256 | `86fe2d628f0bee32…` | `fe4f47b65f75f3c5…` |
| stock c2 wall | 21.0 s | 18.5 s |

This is the `../ENGINE_ENV.md` "fresh rebuild fails the quality gate" case, and
the remedy is the documented one — **do not guess transitive versions to chase
the old digest**:

1. Prove reproducibility: same seeded request in two *separate* processes →
   identical sha256 (verified here).
2. Back up `taskdata/reference.json` and `seed/refdata/reference.json`.
3. Rebase with `make_refdata.py` (needs only pyyaml, so the **engine** venv can
   drive it: ~25 min for 30 requests).
4. Re-run `--check`.

**Scores after a rebase are comparable only within that box/build** — the stock
baseline moves too, so a rebased run's speedup is not comparable to a
pre-rebase run's.

### 7.7 An exclusive GPU means checking for *other* servers

`nvidia-smi` showed 173 GB of 189 GB held by an unrelated
`sglang::scheduler` (`--mem-fraction-static 0.85`) serving another session's
model backend. `--check` and every graded timing need the whole device. Check
`nvidia-smi --query-compute-apps=pid,process_name,used_memory` **before** building,
and capture the victim's `/proc/<pid>/cmdline` verbatim into a restore script
before stopping it — it may be another live session's backend.

### 7.8 The test suite references examples that were stripped

7 test files (`test_tier1_gate`, `test_quality_suite`, `test_noop_detection`,
`test_cpu_tier1_grader`, `test_length_coverage`, `test_measurement_precision`,
`test_workload_jitter`) import `examples/vllm_spec`, which is not in this
snapshot; collection aborts. Run with those `--ignore`d to get a real signal.
This is a distribution gap, not an env fault.

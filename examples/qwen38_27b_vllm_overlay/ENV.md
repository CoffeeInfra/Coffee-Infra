# ENV — qwen38_27b_vllm_overlay (Qwen3.8-27B BF16 on vLLM 0.32)

> Spec card for rebuilding this example's engine environment. Follow the
> generic process in [`../ENGINE_ENV.md`](../ENGINE_ENV.md); this file supplies
> the concrete values. Versions captured from the **verified-working** env
> this example's reference data was frozen against (2026-11-16, all sixteen
> scenarios, zero self-drift, full witness coverage). Full pinned set:
> [`engine-requirements.lock.txt`](engine-requirements.lock.txt) (198 packages).
>
> This example shares its engine venv with `qwen38_flash_vllm`; the lock files
> are byte-identical. The **checkpoint, the reference data and every measured
> number are this model's own** and do not transfer from the Flash case.

## 0. Hardware / OS gates

| requirement | value | why |
|---|---|---|
| GPU | NVIDIA **GB200** (sm_100), ≥180 GiB HBM | 52 GiB BF16 weights; one engine at `gpu_memory_utilization` 0.78 claims ~140 GiB |
| GPU driver | 580.x (CUDA 13 capable) | torch 2.13 cu13 build |
| CUDA | 13.0 (nvcc V13.0.88) | `sm_100a` for the candidate's CuTe/CUDA kernels |
| Python | 3.12.3 | engine venv |
| Local NVMe | ≥60 GiB free | 52 GiB checkpoint staged off NAS |
| Network | PyPI/mirror + `edge.urm.nvidia.com` | flashinfer runtime cubins |
| GPU exclusivity | one engine at a time | reference and candidate cannot be co-resident; `--workers 1` |

## 1. Key versions (qualified set)

Engine venv (`grader.args.worker_python` / `spec.bench_command`):
`/mnt/workspace/user/venvs/vllm032`

| package | version |
|---|---|
| vllm | **0.32.0** |
| torch | **2.13.0+cu130** |
| flashinfer-python | **0.7.0.post1** |
| triton | 3.7.1 |
| transformers | 5.19.0 |
| numpy | 2.3.5 |
| nvidia-cudnn-cu13 | 9.20.0.48 |
| nvidia-cutlass-dsl | 4.8.0 |
| xgrammar | 0.2.8 |
| tokenspeed-triton | 3.9.10.post20261008 |

vLLM 0.32.0 supports `Qwen3_5ForConditionalGeneration` natively
(`vllm/model_executor/models/qwen3_5.py`, `qwen3_5_mtp.py`) — no custom model
code, no `trust_remote_code`.

Install from the lock file to avoid transitive drift; the vllm/torch/flashinfer
set is what the tier-3 quality budgets and frozen references were qualified
against.

## 2. Model weights

`Qwen/Qwen3.8-27B`, ~52 GiB of unquantised BF16 in 18 safetensors shards, on NAS
at `/mnt/workspace/user/models/Qwen3.8-27B`, **staged to local NVMe at
`/tmp/q38_27b_nvme`** (`grader.args.model_dir`). NAS single-stream reads are
~40 MB/s, so loading 52 GiB straight from NAS turns every engine load into half
an hour. Stage with a parallel copy:

```bash
SRC=/mnt/workspace/user/models/Qwen3.8-27B  DST=/tmp/q38_27b_nvme
mkdir -p "$DST" && cd "$SRC"
find . -type d | while read -r d; do mkdir -p "$DST/$d"; done
find . -type f -print0 | xargs -0 -P 16 -I{} cp -f "{}" "$DST/{}"
```

Verify every file landed at its source size (a truncated shard loads as a
cryptic safetensors error, not as a missing file):

```bash
python3 - <<'EOF'
import os
s='/mnt/workspace/user/models/Qwen3.8-27B'; d='/tmp/q38_27b_nvme'
bad=[f for f in sorted(os.listdir(s)) if os.path.isfile(os.path.join(s,f))
     and (not os.path.exists(os.path.join(d,f))
          or os.path.getsize(os.path.join(d,f))!=os.path.getsize(os.path.join(s,f)))]
print('missing/size-mismatch:', bad or 'NONE')
EOF
```

`/tmp` is instance-local: a host restart wipes the staging **and** the vLLM JIT
caches. Re-stage and re-warm before resuming a run.

`spec.model_dir` still points at the NAS copy — the framework reads it only for
`ModelFacts` (layer/head/vocab from `config.json`). The engine reads the staged
copy.

## 3. Build the engine venv

```bash
uv venv /path/to/vllm032 --python 3.12 --seed --clear
uv pip install --python /path/to/vllm032/bin/python \
    -r examples/qwen38_27b_vllm_overlay/engine-requirements.lock.txt --torch-backend=auto
```

Verify — **strip the host PYTHONPATH first**, this is not optional on this image:

```bash
env -u VIRTUAL_ENV -u PYTHONPATH /path/to/vllm032/bin/python -c "
import torch, vllm; from importlib.metadata import version
print(torch.__version__, version('vllm'), torch.cuda.is_available())"
# expect: 2.13.0+cu130 0.32.0 True
```

> **The PYTHONPATH trap, measured on this host.** Without `env -u PYTHONPATH`
> the same interpreter reports **torch 2.9.1** — the image's `/opt/venv`
> (vLLM 0.30) shadows the venv. It is subtler than a wrong version string:
> `nvidia_cutlass_dsl` installs an *executable* `.pth` that resolves at
> interpreter startup, so a process started with the image's PYTHONPATH binds
> `/opt/venv`'s cutlass 4.7.1, and the vision tower's flash-attn cute path then
> finds no usable `cutlass` after `bench.py` scrubs `/opt/venv` off `sys.path`.
> Anything that imports `bench` in-process must be started with PYTHONPATH
> unset. Also set `GLOO_SOCKET_IFNAME=eth0` (the image default `bond1` does not
> exist here); the seed code handles both.

## 4. Wire task.yaml

- `grader.args.worker_python` → `<vllm032>/bin/python`
- `grader.args.model_dir` → `/tmp/q38_27b_nvme` (staged checkpoint)
- `spec.model_dir` → `/mnt/workspace/user/models/Qwen3.8-27B` (facts only)
- `spec.bench_command` → `<vllm032>/bin/python bench.py`
- `spec.audit.upstream` → `{"q38spec/overlay/": "<vllm032>/lib/python3.12/site-packages/"}`
  (overlay diff baseline — the auditor reads each overlay file as its diff
  against the upstream file it shadows)
- `agents.settings` / `spec.audit.settings` → `/mnt/workspace/user/settings_dsflash.json`
- `agents.model` / `spec.audit.model` → `gateway/deepseek-v4.1-flash-1017`
  (the **full ID**, never an `opus`/`sonnet` alias — see `../../SETUP.md` §4)

Verified live against the gateway: `claude -p 'reply with the single word: ok'
--model gateway/deepseek-v4.1-flash-1017` with the settings `env` injected
returns `ok`, exit 0, ~2 s.

> **Context window.** `../../SETUP.md` §4 pitfall 2 warns that an unrecognized
> model ID is treated as a 200k window and that `CLAUDE_CODE_MAX_CONTEXT_TOKENS`
> must be set explicitly. The CLI on this host no longer behaves that way: it
> warns `doesn't recognize the model … so it assumes a context window of 1m
> tokens`. `settings_dsflash.json` therefore needs no extra env var, and it is
> left exactly as the operator supplied it. Re-check this warning after a CLI
> upgrade — if it ever reverts to 200k, a large implement prompt dies at startup.

## 5. Warm flashinfer JIT cache — and snapshot it

flashinfer pulls TRTLLM cubins from `edge.urm.nvidia.com` at runtime. Cache lives
in `/root/.cache/flashinfer` (**instance-local, wiped on a container restart**).

**This is a load-bearing dependency, not a warm-up nicety.** Measured 2026-12-09
on this port: with a cold cubin cache the 27B engine died during CUDA-graph
capture —

```
cubin_loader: Downloading …/fmha/trtllm-gen/checksums.txt: attempt 1 failed: 502 Bad Gateway
… attempts 2-4: Read timed out … Max retries reached. Download failed.
AssertionError: Failed to get checksums.txt from …/fmha/trtllm-gen//checksums.txt
```

— and the grader scored the unmodified seed **0.0** (`cand worker exited with
code 1 before 'ready'`). The endpoint returned 200 in ~1 s when probed an hour
later, and the retry loaded. A 502 window is transient; a cold cache after a
restart is not.

Check and snapshot:

```bash
./cache_snapshot.sh status     # "cubins: 0" means the next load will download
./cache_snapshot.sh save       # after a successful --check: /root/.cache -> workspace
./cache_snapshot.sh restore    # after a container restart, BEFORE launching
```

The snapshot lands on `/mnt/workspace` (durable). It affects **load time only,
never a score**: predictions are frozen in `taskdata/reference.json` and stock
timings are re-measured every evaluation (`ref_timing: per_eval`).

If a load fails on a cubin download, probe the endpoint before assuming a port
defect:

```bash
curl -sS -o /dev/null -w '%{http_code} %{time_total}s\n' --max-time 20 \
  https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/2d6a5a029eefcc388ec0ceb87efb55d8bcce5c3c/fmha/trtllm-gen/checksums.txt
```

`supervise_50g.sh` restarts the driver on such a crash, which is the right
response to a transient 502 mid-run.

## 6. Verify (acceptance gates, cheapest first)

**(a) Wiring lane — minutes, Qwen2.5-0.5B, no 27B load.** Same grader, seed,
worker protocol, overlay and gate; only the model and shapes are stand-ins.

```bash
cd examples/qwen38_27b_vllm_overlay
env -u VIRTUAL_ENV -u PYTHONPATH /mnt/workspace/user/venvs/vllm032/bin/python \
    make_refdata.py --task task_smoke.yaml --rebuild-passages --no-public
cd /mnt/workspace/user/iterate/v4
python3 -m speccomp.driver --task examples/qwen38_27b_vllm_overlay/task_smoke.yaml \
    --run-dir /tmp/q38_27b_overlay_smoke --check
```

**(b) The real gate — ~65-80 min, two 27B engine loads.**

```bash
python3 -m speccomp.driver --task examples/qwen38_27b_vllm_overlay/task.yaml \
    --run-dir /tmp/q38_27b_overlay_check --check
```

Pass: the stock seed grades **~1.00x**, off-spec requests checked, overlay
accounting reported, no `_EngineWedge`. Only then are evolution numbers
meaningful. If it wedges, warm the flashinfer cache and confirm the GPU is
exclusive.

> **What the smoke lane does and does not prove.** Its pass condition is the
> *chain*, not the number: exit 0, equivalence gate clean, overlay accounting
> reported, a score produced. Measured on this port (2026-12-09): exit 0,
> 0.0000 nats drift, 0 parted streams, `overlay: 0 module(s)` — and a score of
> **0.945x**, not ~1.00x. That is the lane's own documented defect, not a port
> bug: its calls run 0.02-0.40 s, where `task_smoke.yaml` records that "5 ms of
> scheduling jitter read as a 14% speedup or slowdown", and both roles logged
> `Triton kernel JIT compilation during inference … causes a latency spike`.
> The candidate and stock engine configs were verified identical and their
> outputs bit-identical. **Gate (b) is the numeric acceptance gate** — the real
> shapes run 0.55-95 s, where the same absolute jitter is a fraction of a
> percent. Do not chase the smoke number; do not skip gate (b).

> **After a reference rebuild, use a fresh `--run-dir`.** The driver copies
> taskdata into `<run-dir>/private/` once and never refreshes it.

## 7. Evolution-ready checklist

- [ ] smoke `--check` passes (wiring)
- [ ] real `--check` grades the stock seed ~1.00x
- [ ] checkpoint staged on local NVMe, every shard size-matched
- [ ] flashinfer cache warm
- [ ] GPU exclusive during grading
- [ ] `taskdata/reference.json` frozen and non-empty
- [ ] any version change → re-freeze lock file, re-run `make_refdata.py`, re-run both gates

## 8. Run shape (50 generations, no early stopping)

`run_50g.sh` is the launch script. The counts are **CLI flags**, not task.yaml
fields — under `speccomp.driver`, `run.generations` and `agents.count` are inert
(only the legacy `simple-evolve` orchestrator reads them):

| intent | flag / field |
|---|---|
| 50 generations | `--generations 50` |
| 5 plans per generation | `--n-children 5` (sentinels pad to exactly 5) |
| 2 implementations per generation | `--top-k 2` |
| serial implementation (one GPU) | `--workers 1` |
| plateau stop off | `spec.plateau_generations=0` |
| roofline stop off | `spec.stop_at_roofline_fraction=1000.0` (**never 0**) |
| no pre-gen-0 warmstart evals | `spec.warmstart_n=0` |
| barren abort off | `MAX_BARREN_GENERATIONS = 10**9` (source constant) |

> **Hardware note:** the ~1.00x stock self-check is *relative* and transfers to
> any box where the engine runs; absolute times and evolution speedups are
> **GB200-specific**. The `+cu130` wheels and TRTLLM cubins are sm_100/CUDA-13
> only — a different GPU arch needs a different wheel set and re-qualification,
> and the frozen references would need rebasing. See
> [`../ENGINE_ENV.md`](../ENGINE_ENV.md) → "Measurements are hardware-specific".

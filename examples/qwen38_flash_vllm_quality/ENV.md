# ENV — qwen38_flash_vllm_quality

The engine environment is **shared with [`qwen38_flash_vllm`](../qwen38_flash_vllm/ENV.md)**:
same vLLM 0.32.0 venv, same NVFP4 checkpoint, same GB200 gates. Read that card
for the qualified versions and staging; this file adds what the quality gate
needs.

## 0. Hardware / OS gates

Same as qwen38_flash_vllm: one GB200 (≥185 GiB HBM), CUDA 13.0, Python 3.12,
≥140 GiB local NVMe for the staged checkpoint.

## 1. Engine venv (the worker)

Source: `/mnt/workspace/user/venvs/vllm032` — vLLM 0.32.0, torch
2.13.0+cu130, flashinfer 0.7.0.post1, triton 3.7.1, transformers 5.19.0. Pinned
set: [`../qwen38_flash_vllm/engine-requirements.lock.txt`](../qwen38_flash_vllm/engine-requirements.lock.txt).

`grader.args.worker_python` = `/tmp/vllm032/bin/python` (a local-NVMe copy of
the NAS venv). `make_refdata.py`, `seed/bench.py`, `seed/accbench.py` default to
the same (override with `Q38_ENGINE_PYTHON`).

**Stage the venv to local NVMe — engine loads depend on it.** The source venv
lives on NAS (`/mnt/workspace/user/venvs/vllm032`), and `import
vllm`/torch does thousands of small-file metadata reads that NFS handles poorly
(large sequential reads are fast — ~134 MB/s — but per-file lookup/open RPCs
crawl at ~60 ms each, so a NAS import takes ~15 min for torch alone). A local
copy imports in seconds.

Partition benchmark (1000 small files): `/tmp` (local NVMe ext4) create 0.03 s /
stat 0.00 s — fastest; `/cpfs02..05` (shared CPFS) stat ~0.35 s but create 5–8 s
(slow writes) and `/cpfs01` is read-only; NAS create/stat crawl. So `/tmp` is the
target. The copy is bottlenecked by NAS *reads*, not the target: use **high
parallelism** to hide the metadata latency — `xargs -P 48` by site-packages
entry gives ~3 MB/s (vs <1 MB/s at -P 12 or a single tar pipe); throughput rises
on the large `.so` files. The venv relocates cleanly (`bin/python` → system
`python3.12`, `pyvenv.cfg` home `/usr/bin`, relative `.pth`).

```bash
bash /tmp/stage_vllm_fast.sh   # 48-stream cp -a by package; ~1 h one-time
# verify:
env -u PYTHONPATH /tmp/vllm032/bin/python -c "import torch, vllm; print(vllm.__version__)"
```

The checkpoint itself is staged the same way (`/tmp/q38nvme`, few large files —
fast). Re-stage the venv if `/tmp` is cleared.

## 2. Checkpoint staging

Stage `nvidia/Qwen3.8-Flash-Next-NVFP4` to `/tmp/q38nvme` (`grader.args.model_dir`):

```bash
bash /mnt/workspace/user/stage_q38.sh   # parallel copy + sha256 verify
```

The safetensors verify against HF's linked etags. The small config/text files
(`config.json`, `chat_template.jinja`, `tokenizer_config.json`, ...) differ from
HF by design — they are the local NAS adaptations the qwen38 task was qualified
against (MoE FFN fallback etc.); the staged copies come from
`/mnt/workspace/user/models/Qwen3.8-Flash-Next-NVFP4`.

## 3. Tools venv (the verifiers)

`grader.args.verify_python` = `/opt/venv/bin/python`. The heavy verifiers run
here, NOT in the grader venv (stdlib-only) and NOT in the engine venv. Required
packages (present in the host /opt/venv unless noted):

| package | use |
|---|---|
| math_verify | competition-math answer verification |
| pytest | terminal / swe / jobbench hidden tests |
| numpy, scipy | terminal-bench numeric tasks |
| pandas, openpyxl | jobbench / terminal data tasks (openpyxl: `uv pip install --python /opt/venv/bin/python openpyxl==3.1.5`) |
| bs4, lxml | terminal html tasks |
| harbor-rewardkit==0.2.4 | terminal-bench v4 rewardkit checks (if any v4 task is used) |

The vendored LiveCodeBench checker (`tools/vendor/lcb_runner/evaluation`) needs
only numpy + tqdm (both present).

System tools the sandbox tasks use: `git`, `openssl`, `jq`, `gcc`, `sqlite3`,
`/usr/bin/python3` (3.12). A project-local `python` shim (→ /usr/bin/python3) is
created under the sandbox root so tasks calling `python` resolve it.

## 4. Framework venv

```bash
cd /mnt/workspace/user/iterate/v3
env -u VIRTUAL_ENV -u PYTHONPATH uv sync --group dev
```

(The repo's `.venv` may be a dangling symlink to a cleared /tmp venv; remove it
and re-sync if so.)

## 5. Wire task.yaml

- `grader.args.worker_python` → `<vllm032>/bin/python`
- `grader.args.model_dir` → `/tmp/q38nvme`
- `grader.args.verify_python` → `/opt/venv/bin/python`
- `spec.audit.upstream` → `{"q38spec/overlay/": "<vllm032>/lib/python3.12/site-packages/"}`

## 6. Build the bench + baseline

```bash
cd examples/qwen38_flash_vllm_quality
/opt/venv/bin/python -I tools/build_pools.py
/opt/venv/bin/python -I tools/build_agent_tasks.py
/opt/venv/bin/python -I tools/build_jobbench_tasks.py
# terminal/swe tasks: adapt/authored under taskpool/, each proven with
#   /opt/venv/bin/python -I tools/prove_task.py taskpool/<cat>/<name>
/mnt/workspace/user/venvs/vllm032/bin/python make_refdata.py   # screen on stock
```

`make_refdata.py` runs the candidate pool on stock vLLM in two fresh engine
loads (seeds 0, 1), keeps the tasks stock solves in both, and freezes
`taskdata/baseline_acc.json` + the curated `taskdata/tasks/`. It also assembles
the timing workload from `taskdata_timing/` and writes the public subset to
`seed/refdata/tasks/`.

## 7. Verify (acceptance gate)

```bash
cd /mnt/workspace/user/iterate/v3
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
    --task examples/qwen38_flash_vllm_quality/task.yaml --run-dir /tmp/q38q_check --check
```

Pass: stock seed loads, the timing block reads ~1.00x, the accuracy gate passes
(stock solves its own curated bench), off-spec checked, overlay accounting
clean. Warm the flashinfer JIT cache first (see qwen38 ENV.md §5).

> Hardware note: the ~1.00x self-check is relative and transfers; absolute
> speedups are GB200-specific. The accuracy baseline is checkpoint-specific —
> re-screen on a different checkpoint.

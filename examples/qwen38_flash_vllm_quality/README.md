# Qwen3.8-Flash-Next NVFP4 — accuracy-gated specialisation (tier-3)

The **lossy** sibling of [`qwen38_flash_vllm`](../qwen38_flash_vllm/). Evolve
inference accelerations of vLLM 0.32.0 for `nvidia/Qwen3.8-Flash-Next-NVFP4` on
one GB200 that **may change what the engine predicts** — FP8/NVFP4 dense GEMMs,
sparser QSA attention, KV quantisation, relaxed MTP acceptance, fewer routed
experts — as long as the model still **solves a hard benchmark** within an
accuracy tolerance. The gate is the **true metric** (task accuracy), not a
logprob proxy; the score is wall-clock speedup. This mirrors
[`lingbot_va_quality`](../lingbot_va_quality/), which gates on real LIBERO
success rate instead of bit-identical tokens.

## Contract

- **tier-3 `quality_budget`**, probe `bench_accuracy`, distance `accuracy_drop`
  budget 10 points (per category, max aggregate).
- The grader runs the full private bench on the candidate. For **every**
  category, candidate accuracy >= frozen stock baseline − `tolerance_points`
  (and likewise overall). A drop beyond tolerance on any category scores 0.
- The bench tasks are **hard but stock-solvable**: each was screened on stock
  vLLM in two fresh processes (seeds 0, 1) and kept only if it passed both. The
  curated baseline is therefore 1.0 per category; the tolerance is the
  regression allowance.
- **Exact output length** on the timing workload (anti-truncation).
- Score = geomean over the eight scored shapes of per-prompt `stock/candidate`
  speedup, stock re-timed in the same evaluation (`ref_timing: per_eval`).

## The six categories

| category | source | verifier |
|---|---|---|
| math | AIME 2025/2026 + HMMT Feb/Nov 2025 (real competition problems) | `math_verify` on the boxed answer |
| coding | LiveCodeBench v6 **hard** (real problems) | vendored official LCB checker, public+private tests |
| agent | authored BFCL-style deterministic multi-turn db tasks | frozen state predicates + submitted answer |
| terminal | real **terminal-bench-2.1** tasks, adapted to docker-free sandboxes | the task's own pytest suite (hidden until verify) |
| jobbench | authored white-collar data jobs (JobBench style) | pytest recomputing the gold deliverable from inputs |
| swe | authored SWE-bench-style mini-repos, one subtle bug each | hidden FAIL_TO_PASS + PASS_TO_PASS pytest |

Why these sources: the published JobBench tasks are graded by LLM-judge rubrics
and need external data + office-suite deliverables, which do not fit a
deterministic offline gate — so jobbench is authored in that style with exact
computable deliverables. terminal-bench tasks are the real published ones
(their tests/solutions are run with the task author's authorization), adapted by
symlinking `/app` into a per-task sandbox so the original instructions and
verifiers keep their paths. math/coding reuse the datasets and graders from
`/mnt/workspace/user/qbench` (which measured Qwen3.6; the stock baseline
here is re-measured on Qwen3.8-Flash-Next).

## Layout

```
qwen38_flash_vllm_quality/
  task.yaml               tier-3 contract + shapes + grader args + sentinels
  ENV.md                  engine env (shared with qwen38_flash_vllm) + tools venv
  make_refdata.py         screen the pool on stock -> curated tasks + baseline
  TASK_FORMAT.md          the task.json schema + asset layout + proof harness
  grader/src/qwen38_quality_grader/
    grader.py             timing block (score) + accuracy gate
    _worker.py            engine process: gen (timing) + chat (bench) commands
    workload.py           inherited timing workload (passages + offsets)
    bench/
      runner.py           single-shot + multi-turn tool loop, think/tool parsing
      sandbox.py          bash/read/write sandbox, /app symlinks, resource limits
      agent_env.py        deterministic db state machine + state predicates
      verify.py           verifier dispatch (math/lcb/pytest/state/facts/exact)
  tools/
    verify_dispatch.py    heavy verifiers run in /opt/venv (math_verify/LCB/pytest)
    vendor/lcb_runner/    vendored LiveCodeBench evaluation
    prove_task.py         build-time proof: empty fails, reference solution passes
    prove_agent.py        proof for db (agent) tasks
    build_pools.py        math/coding pools from qbench data
    build_agent_tasks.py  agent task generator
    build_jobbench_tasks.py  jobbench task generator
  taskpool/               candidate tasks (all six categories) + solutions
  taskdata_timing/        inherited timing workload (copy of qwen38 taskdata)
  taskdata/               PRIVATE: timing + curated tasks/ + baseline_acc.json
  seed/                   workspace.repo: q38spec overlay + kernels + local tools
    bench.py              local timing harness (speedup + length, vs cached stock)
    accbench.py           local accuracy canary (public bench subset)
    refdata/              public timing refdata + public task subset
```

## Rebuild + verify

```bash
cd /mnt/workspace/user/iterate/v3
env -u VIRTUAL_ENV -u PYTHONPATH uv sync --group dev          # framework venv
# engine venv + checkpoint staging: see ENV.md (shared with qwen38_flash_vllm)

cd examples/qwen38_flash_vllm_quality
# build the candidate pools (math/coding from qbench; agent/jobbench authored)
/opt/venv/bin/python -I tools/build_pools.py --math-per-bench 15 --coding-hard 50
/opt/venv/bin/python -I tools/build_agent_tasks.py
/opt/venv/bin/python -I tools/build_jobbench_tasks.py
# (terminal + swe tasks are adapted/authored under taskpool/; prove each:)
/opt/venv/bin/python -I tools/prove_task.py taskpool/terminal/<name>

# screen on stock + freeze baseline (two fresh engine loads, ~hours)
/mnt/workspace/user/venvs/vllm032/bin/python make_refdata.py

# acceptance gate: stock seed grades ~1.00x and passes the accuracy gate
cd /mnt/workspace/user/iterate/v3
env -u VIRTUAL_ENV -u PYTHONPATH uv run python -m speccomp.driver \
    --task examples/qwen38_flash_vllm_quality/task.yaml --run-dir /tmp/q38q_check --check
```

## Iterate locally (in seed/)

```bash
/mnt/workspace/user/venvs/vllm032/bin/python bench.py        # timing vs stock
/mnt/workspace/user/venvs/vllm032/bin/python accbench.py     # accuracy canary
/mnt/workspace/user/venvs/vllm032/bin/python accbench.py --no-overlay  # stock acc
```

`accbench.py` runs the PUBLIC subset (a few tasks per category, with verifiers);
the graded bench is private and different. A category that collapses locally is
a category that will fail the gate.

## Notes for future edits

- The engine configuration lives in `grader.args.engine`, mirrored in
  `seed/bench.py` and `seed/accbench.py` ENGINE dicts and `make_refdata.py`.
- The worker only does `gen`/`chat`; the bench loop and verifiers are on the
  coordinator side, so an overlay cannot specialise them.
- Heavy verifiers run in `verify_python` (/opt/venv: math_verify, pytest, numpy,
  scipy, pandas, openpyxl, bs4, lxml, rewardkit). The grader venv is stdlib-only.
- Sandbox tasks run model-generated bash with cwd in a fresh temp dir, a
  scrubbed env, resource limits and a catastrophic-command denylist. Only one
  sandbox task runs at a time (the `/app` symlink is global; the grader holds
  the GPU lock and runs serially).
- Re-run `make_refdata.py` for a new engine build/config or to re-screen — never
  to "fix" a mismatch a candidate caused. After a rebuild use a fresh
  `--run-dir` (the driver copies taskdata once).

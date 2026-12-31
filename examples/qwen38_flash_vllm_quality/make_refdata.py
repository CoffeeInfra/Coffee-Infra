#!/usr/bin/env python3
"""Screen the candidate bench against the STOCK engine and freeze the baseline.

The gate is "hard tasks the original model solves". So every candidate task is
run on stock vLLM (no overlay) and only the ones stock solves robustly survive:

  load 1 (fresh engine): every candidate, seed 0  -> passes0
  load 2 (fresh engine): passes0 again, seed 1    -> curated = passes1

Two runs in TWO processes matters: this checkpoint is not bit-reproducible, so a
task stock solves once but not across a reload is a noisy canary, not a gate.
The curated set's baseline accuracy is therefore 1.0 per category by
construction; `tolerance_points` in task.yaml is the regression allowance.

Writes:
  taskdata/                  timing workload (copied from taskdata_timing/) +
                             tasks/ (curated, solution/ stripped) +
                             baseline_acc.json + _screening.json (private)
  seed/refdata/tasks/        a small PUBLIC subset (with verifiers, no solution)
                             for the seed's local accbench.py

Run with the engine interpreter, from the example dir:
  /tmp/vllm032/bin/python make_refdata.py \
      [--categories math,coding,...] [--limit-per-cat N] [--public-per-cat 2]
      [--dry-run]   # assemble timing taskdata + pools, no engine
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

EX = Path(__file__).resolve().parent
sys.path.insert(0, str(EX / "grader" / "src"))

from qwen38_quality_grader.grader import _Worker, _open_gpu_lock  # noqa: E402
from qwen38_quality_grader.bench.runner import Runner  # noqa: E402

CATEGORIES = ["math", "coding", "agent", "terminal", "jobbench", "swe"]


def assemble_timing(taskdata: Path):
    src = EX / "taskdata_timing"
    if not src.is_dir():
        raise SystemExit(f"missing {src}; copy qwen38_flash_vllm/taskdata there first")
    taskdata.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        dst = taskdata / f.name
        if f.is_dir():
            shutil.copytree(f, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(f, dst)
    print(f"timing workload assembled into {taskdata}")


def load_pool(categories, limit_per_cat, taskpool_root):
    tasks = []
    for cat in categories:
        cat_tasks = []
        for tj in sorted((Path(taskpool_root) / cat).glob("*/task.json")):
            t = json.loads(tj.read_text())
            t["_dir"] = str(tj.parent)
            cat_tasks.append(t)
        if limit_per_cat:
            cat_tasks = cat_tasks[:limit_per_cat]
        tasks.extend(cat_tasks)
    return tasks


def run_screen(tasks, engine_cfg, args, seed, logs):
    """One fresh stock engine load; run every task at `seed`."""
    import fcntl
    lock_path = args.gpu_lock
    with _open_gpu_lock(lock_path) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with _Worker("ref", str(EX / "seed"), engine_cfg,
                         logs / f"screen_seed{seed}_stderr.log",
                         float(args.load_timeout), args.worker_python) as w:
                print(f"  engine ready (load {w.ready.get('load_s', 0):.0f}s)", flush=True)

                def chat(messages, tools, sampling, max_tokens):
                    return w.chat(messages, tools, sampling, max_tokens, float(args.chat_timeout))

                runner = Runner(chat, sandbox_root=Path(args.sandbox_root),
                                verify_python=args.verify_python,
                                dispatch=EX / "tools" / "verify_dispatch.py",
                                tools_timeout=float(args.verify_timeout))
                results = []
                tdir = Path("/tmp/q38q_screen_transcripts") / f"seed{seed}"
                for i, t in enumerate(tasks):
                    res = runner.run_task(t, seed=seed, transcript_dir=tdir)
                    results.append(res)
                    print(f"  [{i + 1}/{len(tasks)}] {res['id']}: "
                          f"{'PASS' if res['passed'] else 'FAIL'} "
                          f"({res.get('turns')} turns, {res.get('tokens')} tok, "
                          f"{res.get('wall_s')}s)", flush=True)
                return results
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-cfg", default=str(EX / "refdata_build" / "engine_cfg.json"))
    ap.add_argument("--worker-python", default="/tmp/vllm032/bin/python")
    ap.add_argument("--verify-python", default="/opt/venv/bin/python")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--limit-per-cat", type=int, default=0)
    ap.add_argument("--public-per-cat", type=int, default=2)
    ap.add_argument("--gpu-lock", default="/tmp/qwen38_quality_gpu.lock")
    ap.add_argument("--sandbox-root", default="/tmp/q38q_sandbox")
    ap.add_argument("--load-timeout", type=float, default=7200)
    ap.add_argument("--chat-timeout", type=float, default=1800)
    ap.add_argument("--verify-timeout", type=float, default=600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="reuse a previous seed-0 pass list from taskdata/_screening.json")
    ap.add_argument("--seeds", default="0,1",
                    help="comma-separated seeds, one fresh engine load each (default 0,1)")
    ap.add_argument("--taskpool", default=str(EX / "taskpool"),
                    help="task pool root (stage to local NVMe to avoid slow NFS reads)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    cats = args.categories.split(",")
    taskdata = EX / "taskdata"
    logs = EX / "refdata_build" / "screen_logs"
    logs.mkdir(parents=True, exist_ok=True)
    Path(args.sandbox_root).mkdir(parents=True, exist_ok=True)

    assemble_timing(taskdata)

    # Bundle the heavy verifiers + vendored LCB checker into taskdata so they
    # travel with the private data into the run workspace (the grader resolves
    # them relative to taskdata, not the example dir).
    tools_dst = taskdata / "tools"
    tools_dst.mkdir(exist_ok=True)
    shutil.copy2(EX / "tools" / "verify_dispatch.py", tools_dst / "verify_dispatch.py")
    if (EX / "tools" / "vendor").is_dir():
        shutil.copytree(EX / "tools" / "vendor", tools_dst / "vendor",
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))

    # engine cfg: mirror task.yaml grader.args.engine + model_dir
    cfg_path = Path(args.engine_cfg)
    if not cfg_path.is_file():
        cfg = {
            "model": "/tmp/q38nvme",
            "quantization": "modelopt", "max_model_len": 262144,
            "gpu_memory_utilization": 0.78, "tensor_parallel_size": 1,
            "trust_remote_code": False, "enable_prefix_caching": False,
            "disable_log_stats": True, "max_num_batched_tokens": 16384,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
            "limit_mm_per_prompt": {"image": 8},
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
        }
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"wrote default engine cfg {cfg_path}")

    tasks = load_pool(cats, args.limit_per_cat, args.taskpool)
    print(f"candidate pool: {len(tasks)} tasks across {cats}")
    if args.dry_run:
        print("dry-run: timing assembled, pools loaded; no engine run")
        return

    t0 = time.time()
    screen_path = taskdata / "_screening.json"
    survivors = tasks
    all_results = {}
    passes0 = tasks
    for si, seed in enumerate(seeds):
        if si == 0 and args.resume and screen_path.is_file():
            prev = json.loads(screen_path.read_text())
            ids = set(prev.get("passes0", []))
            survivors = [t for t in tasks if t["id"] in ids]
            passes0 = survivors
            all_results[seed] = prev.get("results0", [])
            print(f"resume: {len(survivors)} seed-0 passes from previous screening", flush=True)
            continue
        print(f"=== screening seed {seed} (fresh engine), {len(survivors)} tasks ===", flush=True)
        res = run_screen(survivors, cfg_path, args, seed, logs)
        all_results[seed] = res
        if si == 0:
            passes0 = [t for t, r in zip(survivors, res) if r["passed"]]
        survivors = [t for t, r in zip(survivors, res) if r["passed"]]
        print(f"seed {seed}: {len(survivors)} survived", flush=True)
    curated = survivors

    # ---- freeze baseline + write taskdata/tasks ----
    by_cat = {}
    for t in curated:
        by_cat.setdefault(t["category"], []).append(t)
    baseline = {"built_at": time.time(), "categories": {}, "per_task": {},
                "screen_runs": len(seeds), "seeds": seeds}
    tasks_out = taskdata / "tasks"
    if tasks_out.exists():
        shutil.rmtree(tasks_out)
    tasks_out.mkdir(parents=True)
    for cat, ts in sorted(by_cat.items()):
        baseline["categories"][cat] = {"acc": 1.0, "n": len(ts)}
        for t in ts:
            baseline["per_task"][t["id"]] = 1.0
            dst = tasks_out / t["id"].replace("/", "__")
            shutil.copytree(t["_dir"], dst, ignore=shutil.ignore_patterns("solution", "__pycache__"))
    baseline["overall"] = 1.0
    baseline["n_tasks"] = len(curated)
    (taskdata / "baseline_acc.json").write_text(json.dumps(baseline, indent=2))

    # ---- public subset (with verifiers, no solution) ----
    pub = EX / "seed" / "refdata" / "tasks"
    if pub.exists():
        shutil.rmtree(pub)
    pub.mkdir(parents=True)
    for cat, ts in sorted(by_cat.items()):
        for t in ts[:args.public_per_cat]:
            dst = pub / t["id"].replace("/", "__")
            shutil.copytree(t["_dir"], dst, ignore=shutil.ignore_patterns("solution", "__pycache__"))

    # ---- screening report ----
    report = {"elapsed_s": round(time.time() - t0, 1),
              "pool": len(tasks), "passes0": [t["id"] for t in passes0],
              "curated": [t["id"] for t in curated],
              "results0": all_results.get(seeds[0], []),
              "results_by_seed": {str(s): all_results.get(s, []) for s in seeds},
              "per_category": {c: len(ts) for c, ts in by_cat.items()}}
    screen_path.write_text(json.dumps(report, indent=2))
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min. curated per category: "
          f"{report['per_category']}")
    print(f"baseline -> {taskdata / 'baseline_acc.json'}")
    print(f"public subset -> {pub}")


if __name__ == "__main__":
    main()

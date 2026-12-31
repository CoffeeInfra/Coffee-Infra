#!/usr/bin/env python3
"""Freeze the STOCK baseline the tier-3 gate compares every candidate against.

Runs `quality_run.sh` once in role `ref` (no overlay) over the graded task subset
and writes:

  taskdata/baseline_sr.json      per-task stock success rate  (the quality gate)
  taskdata/baseline_timing.json  stock inference-seconds-per-episode (the score's
                                 denominator, frozen so a grade does not have to
                                 re-run slow stock episodes)

Both are PRIVATE (grader.private = taskdata). Back up any existing files before
re-freezing: a rebased baseline changes what every later score means.

Run with a python that has pyyaml, e.g. the framework venv:
  env -u VIRTUAL_ENV -u PYTHONPATH uv run python examples/fastwam_quality/make_refdata.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def main() -> int:
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    a = task["grader"]["args"]
    tasks = [int(t) for t in a.get("tasks", [0, 2, 5, 8])]
    suite = str(a.get("task_suite", "libero_10"))
    episodes = int(a.get("episodes_per_task", 10))

    td = HERE / "taskdata"
    td.mkdir(parents=True, exist_ok=True)
    for name in ("baseline_sr.json", "baseline_timing.json"):
        p = td / name
        if p.is_file():
            bak = p.with_suffix(".json.bak")
            bak.write_text(p.read_text())
            print(f"backed up existing {name} -> {bak.name}", flush=True)

    out = Path(tempfile.mkdtemp(prefix="fastwam_quality_ref_"))
    logs = td / "_build_logs"
    logs.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update({"ROLE": "ref", "CODEBASE": "", "OUT_DIR": str(out),
                "TEST_NUM": str(episodes),
                "TASKS": " ".join(str(t) for t in tasks),
                "TASK_SUITE": suite})

    print(f"freezing stock baseline: {suite} tasks {tasks}, {episodes} eps/task", flush=True)
    t0 = time.time()
    with open(logs / "ref_run.log", "w") as log:
        proc = subprocess.run(["bash", str(HERE / "quality_run.sh")], env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    res_file = out / "result.json"
    if not res_file.is_file():
        print(f"FAILED: no result.json (rc={proc.returncode}); see {logs/'ref_run.log'}",
              file=sys.stderr)
        return 1
    res = json.loads(res_file.read_text())

    sr = res.get("sr", {})
    missing = [t for t in tasks if str(t) not in sr]
    if missing:
        print(f"FAILED: no SR for tasks {missing}", file=sys.stderr)
        return 1

    (td / "baseline_sr.json").write_text(json.dumps(sr, indent=2))
    (td / "baseline_timing.json").write_text(json.dumps(
        {"suite": suite, "episodes_per_task": episodes,
         "infer_s": res.get("infer_s"), "episodes": res.get("episodes"),
         "infer_s_per_ep": res.get("infer_s_per_ep"),
         "per_task": res.get("per_task", {})}, indent=2))

    print(f"wrote baseline for {len(sr)} tasks in {time.time()-t0:.0f}s", flush=True)
    for t, v in sr.items():
        print(f"  task {t}: SR {v['sr']*100:.1f}% ({v['successes']}/{v['episodes']}) "
              f"infer {v['infer_s']:.2f}s", flush=True)
    print(f"  stock inference/episode: {res.get('infer_s_per_ep'):.3f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
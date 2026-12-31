#!/usr/bin/env python3
"""Freeze the stock LIBERO-Long success-rate baseline for the tier-3 SR gate.

Runs quality_run.sh in role 'ref' (stock wan_va, no overlay) on the precision
subset at the configured episodes/task, then writes the per-task success rate to
taskdata/baseline_sr.json. The grader gates every candidate against this baseline.

Run with a python that has pyyaml (the framework venv):
  env -u PYTHONPATH uv run python examples/lingbot_va_quality/make_refdata.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def main() -> int:
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    a = task["grader"]["args"]
    tasks = [int(t) for t in a.get("tasks", [2, 5, 6, 8])]
    episodes = int(a.get("episodes_per_task", 20))
    port_base = int(a.get("port_base", 29556)) + 40

    # Use a LOCAL-disk out dir: the model server writes the timing file on every
    # chunk, and frequent small writes to the NAS out dir silently fail (the
    # try/except in cand_server swallows the OSError), leaving infer_s=0.
    out = Path("/tmp/lingbot_quality_baseline")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(ROLE="ref", CODEBASE="", OUT_DIR=str(out), TEST_NUM=str(episodes),
               PORT_BASE=str(port_base), TASKS=" ".join(str(t) for t in tasks))
    print(f"running stock baseline: tasks={tasks} episodes={episodes} port_base={port_base}", flush=True)
    with open(out / "build.log", "w") as log:
        subprocess.run(["bash", str(HERE / "quality_run.sh")], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)

    res = json.loads((out / "result.json").read_text())
    baseline = {t: {"succ": res["sr"][t]["succ"], "total": res["sr"][t]["total"],
                    "sr": res["sr"][t]["sr"]} for t in res["sr"]}
    (HERE / "taskdata" / "baseline_sr.json").write_text(json.dumps(baseline, indent=2))
    # Freeze the stock inference time too, so each grade only runs the candidate
    # (the optimized candidate is much faster than stock; re-running stock every
    # grade would double an already-slow rollout cost).
    timing = {"infer_s_per_ep": res["infer_s_per_ep"], "infer_s": res["infer_s"],
              "chunks": res["chunks"], "total_eps": res["total_eps"]}
    (HERE / "taskdata" / "baseline_timing.json").write_text(json.dumps(timing, indent=2))
    print("baseline SR:", {t: round(v["sr"] * 100, 1) for t, v in baseline.items()}, flush=True)
    print("stock inference/episode:", round(res["infer_s_per_ep"], 3), "s", flush=True)
    print("BASELINE_FROZEN", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

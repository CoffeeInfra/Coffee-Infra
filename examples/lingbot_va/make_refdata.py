#!/usr/bin/env python3
"""Freeze the stock LingBot-VA token digests every candidate is graded against.

Drives the grader's OWN ``_worker.py`` in role ``ref`` against ``seed/`` (empty
overlay = stock), so the digest convention is identical by construction rather
than by agreement. One engine load; one untimed warm-up; then every
(scenario, prompt) pair in the private and public pools is generated and its
token digest + stock wall time recorded.

Tier 2 (``token_exact``) needs only the sha256 digest of the canonical token
bytes — no reference tensors are stored (the gate is bit-equality, not RMSE).

Outputs:
  taskdata/reference.json        PRIVATE graded reference (pool indices 0..N-1)
  seed/refdata/reference.json    PUBLIC local reference (indices offset 10000)

Run with a python that has pyyaml, e.g. the framework venv:
  env -u PYTHONPATH uv run python examples/lingbot_va/make_refdata.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))
from lingbot_va_grader.grader import _Worker          # noqa: E402
from lingbot_va_grader.workload import PromptPool, Scenario  # noqa: E402

LOCAL_INDEX_OFFSET = 10_000


def seed_for(idx: int) -> int:
    return 1_000_000 + idx


def main() -> int:
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    a = task["grader"]["args"]
    shapes = [Scenario.from_dict(d) for d in a["shapes"]]
    offspec = [Scenario.from_dict(d) for d in a.get("offspec_shapes", [])]
    all_scen = shapes + offspec
    model_dir = a["pipeline_dir"]
    worker_python = a["worker_python"]
    input_img = a.get("input_img_path")
    req_timeout = float(a.get("request_timeout", 900))
    load_timeout = float(a.get("load_timeout", 3600))

    priv = PromptPool.load(HERE / "taskdata" / "prompts.json")
    pub = PromptPool.load(HERE / "seed" / "refdata" / "prompts.json")

    # (pool, index_offset, is_private)
    jobs = []
    for scen in all_scen:
        for i, prompt in enumerate(priv.prompts):
            jobs.append((scen, i, prompt, seed_for(i), True))
        for i, prompt in enumerate(pub.prompts):
            idx = LOCAL_INDEX_OFFSET + i
            jobs.append((scen, idx, prompt, seed_for(idx), False))

    ref_priv, ref_pub = {}, {}
    logs = HERE / "taskdata" / "_build_logs"
    logs.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    with _Worker("ref", str(HERE / "seed"), model_dir, logs / "ref_stderr.log",
                 load_timeout, worker_python, device=a.get("device", "cuda"),
                 input_img=input_img) as w:
        print(f"stock engine loaded in {w.ready.get('load_s', 0):.1f}s", flush=True)
        # untimed warm-up
        s0, i0, p0, sd0, _ = jobs[0]
        w.gen(s0.request(p0, sd0), req_timeout)
        for n, (scen, idx, prompt, seed, is_priv) in enumerate(jobs):
            t0 = time.perf_counter()
            r = w.gen(scen.request(prompt, seed), req_timeout)
            wall = time.perf_counter() - t0
            key = f"{scen.key()}||{idx}"
            rec = {
                "scenario": scen.name,
                "prompt_index": idx,
                "seed": seed,
                "digests": r["digest"],
                "stock_wall_s": r["wall_s"],
            }
            (ref_priv if is_priv else ref_pub)[key] = rec
            print(f"[{n+1}/{len(jobs)}] {key} sha={r['digest']['sha256'][:12]} "
                  f"wall={wall:.2f}s", flush=True)

    (HERE / "taskdata" / "reference.json").write_text(json.dumps(ref_priv, indent=2))
    (HERE / "seed" / "refdata" / "reference.json").write_text(json.dumps(ref_pub, indent=2))
    print(f"wrote {len(ref_priv)} private + {len(ref_pub)} public entries "
          f"in {time.time()-t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tier-3 success-rate grader for the FastWAM quality-budget specialisation.

Unlike `examples/fastwam` (token_exact, bit-identical action bytes), this grader
runs REAL LIBERO rollouts and gates on task success rate: the candidate must keep
per-task SR >= frozen stock baseline SR - tolerance. The score is the inference
speedup (stock inference-seconds-per-episode / candidate's), measured from the
same rollouts by a CUDA-synchronised timer around `FastWAM.infer_action`.

Why inference seconds and not episode wall time: an episode also contains mujoco
physics and EGL rendering, which no candidate can change; including them would
dilute the measurement toward 1.0 and hide the kernel work this task is about.

This tier permits output-changing approximations — fusion that perturbs bits,
fp8/NVFP4 weights, fewer denoise steps, step caching — as long as the robot still
succeeds. It is slow (real episodes each grade); that is the price of gating on
the true metric instead of a tensor proxy.

Orchestration: `quality_run.sh` runs FastWAM's own
`experiments/libero/eval_libero_single.py` per task through `cand_eval.py`
(overlay + timer), sequentially on the one GPU, and aggregates SR + inference
seconds into `result.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parents[3]
QUALITY_RUN = EXAMPLE_DIR / "quality_run.sh"


class Grader:
    codebase_path: str
    private_dir: str
    eval_logs_dir: str
    args: dict
    timeout: int

    def _fail(self, reason, **extra):
        meta = {"correctness": {"passed": False, "level": "quality_budget",
                                "tier_rank": 3, "reason": reason}, "objectives": {}}
        meta.update(extra)
        return {"score": 0.0, "feedback": reason, "metadata": meta}

    def _logs(self):
        p = Path(self.eval_logs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _run_role(self, role, codebase, out_dir, tasks, episodes, suite):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["ROLE"] = role
        env["CODEBASE"] = codebase or ""
        env["OUT_DIR"] = str(out_dir)
        env["TEST_NUM"] = str(episodes)
        env["TASKS"] = " ".join(str(t) for t in tasks)
        env["TASK_SUITE"] = suite
        log = open(self._logs() / f"{role}_run.log", "w")
        try:
            proc = subprocess.run(["bash", str(QUALITY_RUN)], env=env,
                                  stdout=log, stderr=subprocess.STDOUT,
                                  timeout=self.timeout - 120)
        finally:
            log.close()
        res_file = out_dir / "result.json"
        if not res_file.is_file():
            raise RuntimeError(
                f"{role} run produced no result.json (rc={proc.returncode}); "
                f"see {self._logs() / (role + '_run.log')}")
        return json.loads(res_file.read_text())

    def evaluate(self):
        a = self.args
        logs = self._logs()
        tasks = [int(t) for t in a.get("tasks", [0, 2, 5, 8])]
        suite = str(a.get("task_suite", "libero_10"))
        episodes = int(a.get("episodes_per_task", 10))
        tol = float(a.get("tolerance_points", 5.0)) / 100.0

        td = Path(self.private_dir) / "taskdata"
        baseline = json.loads((td / a.get("baseline_file", "baseline_sr.json")).read_text())
        ref = json.loads((td / "baseline_timing.json").read_text())

        # Only the candidate rolls out each grade. Stock inference time is frozen
        # in baseline_timing.json so a grade does not pay for slow stock episodes
        # too; the SR gate compares against the frozen per-task stock SR.
        # LOCAL disk: the timer writes per-call timings and frequent small NAS
        # writes silently fail (infer_s would read 0 and the score would be 0).
        cand_dir = Path(tempfile.mkdtemp(prefix="fastwam_quality_cand_"))
        try:
            cand = self._run_role("cand", self.codebase_path, cand_dir,
                                  tasks, episodes, suite)
        except Exception as exc:
            return self._fail(f"candidate rollouts failed: {type(exc).__name__}: {exc}")

        # --- success-rate gate, per task ---
        failures, sr_detail = [], {}
        for t in tasks:
            ts = str(t)
            c = cand.get("sr", {}).get(ts)
            base = baseline.get(ts)
            if c is None or base is None:
                failures.append(f"task {t}: missing SR (cand={c}, baseline={base})")
                continue
            base_sr = base["sr"] if isinstance(base, dict) else float(base)
            sr_detail[ts] = {"cand_sr": c["sr"], "baseline_sr": base_sr,
                             "delta_pt": (c["sr"] - base_sr) * 100,
                             "episodes": c.get("episodes")}
            if c["sr"] < base_sr - tol:
                failures.append(
                    f"task {t}: SR {c['sr']*100:.1f}% < baseline "
                    f"{base_sr*100:.1f}% - {tol*100:.1f}pt")

        # --- speedup on inference seconds per episode ---
        c_t = float(cand.get("infer_s_per_ep") or 0.0)
        r_t = float(ref.get("infer_s_per_ep") or 0.0)
        speedup = (r_t / c_t) if c_t > 0 and r_t > 0 else 0.0

        (logs / "quality.json").write_text(json.dumps(
            {"gate_passed": not failures, "tolerance_pt": tol * 100,
             "suite": suite, "sr_detail": sr_detail, "failures": failures,
             "cand_infer_s_per_ep": c_t, "ref_infer_s_per_ep": r_t,
             "speedup": speedup}, indent=2))

        if failures:
            return self._fail("success-rate gate failed: " + "; ".join(failures[:4]),
                              correctness_detail={"sr_detail": sr_detail,
                                                  "failures": failures})
        if speedup <= 0:
            return self._fail(
                f"no usable inference timing (cand={c_t}, stock={r_t}); "
                "the timer shim wrote nothing — check the rollout logs")

        lines = [f"{speedup:.3f}x inference speedup; SR within {tol*100:.1f}pt on all "
                 f"{len(tasks)} {suite} tasks ({episodes} eps/task)."]
        for ts, d in sr_detail.items():
            lines.append(f"  task {ts}: cand {d['cand_sr']*100:.1f}% vs base "
                         f"{d['baseline_sr']*100:.1f}% ({d['delta_pt']:+.1f}pt)")
        lines.append(f"  inference/episode: cand {c_t:.3f}s vs stock {r_t:.3f}s")

        return {
            "score": speedup,
            "feedback": "\n".join(lines),
            "metadata": {
                "correctness": {"passed": True, "level": "quality_budget",
                                "tier_rank": 3, "sr_detail": sr_detail},
                "objectives": {"speedup": speedup, "load_s": 0.0},
                "scenarios": {f"task{t}": {"cand_s": c_t, "ref_s": r_t} for t in tasks},
                "quality": {"gate_passed": True, "sr_detail": sr_detail,
                            "suite": suite, "episodes_per_task": episodes},
            },
        }
"""Tier-3 success-rate grader for the LingBot-VA quality-budget specialisation.

Unlike the token_exact grader (bit-identical i2va tokens), this grader runs REAL
LIBERO-Long rollouts on a precision-task subset and gates on the task success
rate: the candidate must keep per-task SR >= baseline_SR - tolerance. The score
is the inference speedup (stock inference time / candidate inference time per
episode), measured from the same rollouts via a timing shim on the model server.

This allows output-changing approximations (fewer denoise steps, step/layer
caching, reduced precision) as long as they preserve task success on the
sensitive precision tasks. It is slow (each role runs full episodes) — the
price of the true metric.

Orchestration: quality_run.sh launches one model server (cand_server.py with the
candidate overlay, or stock) + one mujoco sim client per task, waits for the
episodes, and aggregates SR + inference timing into result.json.
"""

from __future__ import annotations

import json
import os
import subprocess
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
        p = Path(self.eval_logs_dir); p.mkdir(parents=True, exist_ok=True); return p

    def _run_role(self, role, codebase, out_dir, tasks, episodes, port_base):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["ROLE"] = role
        env["CODEBASE"] = codebase or ""
        env["OUT_DIR"] = str(out_dir)
        env["TEST_NUM"] = str(episodes)
        env["PORT_BASE"] = str(port_base)
        env["TASKS"] = " ".join(str(t) for t in tasks)
        log = open(self._logs() / f"{role}_run.log", "w")
        t0 = time.time()
        proc = subprocess.run(["bash", str(QUALITY_RUN)], env=env,
                              stdout=log, stderr=subprocess.STDOUT,
                              timeout=self.timeout - 120)
        log.close()
        res_file = out_dir / "result.json"
        if not res_file.is_file():
            raise RuntimeError(f"{role} run produced no result.json (rc={proc.returncode}); "
                               f"see {self._logs() / (role + '_run.log')}")
        return json.loads(res_file.read_text())

    def evaluate(self):
        a = self.args
        logs = self._logs()
        tasks = [int(t) for t in a.get("tasks", [2, 5, 6, 8])]
        episodes = int(a.get("episodes_per_task", 20))
        tol = float(a.get("tolerance_points", 3.0)) / 100.0
        port_base = int(a.get("port_base", 29556))

        td = Path(self.private_dir) / "taskdata"
        baseline = json.loads((td / "baseline_sr.json").read_text())
        ref = json.loads((td / "baseline_timing.json").read_text())

        # Only the candidate runs rollouts each grade; the stock inference time is
        # frozen (baseline_timing.json) so we do not pay for slow stock rollouts
        # every grade. The SR gate uses the frozen stock per-task baseline.
        # Rollouts run on LOCAL disk: the server writes the timing file every
        # chunk and frequent small NAS writes silently fail (infer_s=0).
        import tempfile
        cand_dir = Path(tempfile.mkdtemp(prefix="lingbot_quality_cand_"))
        try:
            cand = self._run_role("cand", self.codebase_path, cand_dir, tasks, episodes, port_base)
        except Exception as exc:
            return self._fail(f"candidate rollouts failed: {type(exc).__name__}: {exc}")

        # --- success-rate gate (per task) ---
        failures = []
        sr_detail = {}
        for t in tasks:
            ts = str(t)
            c = cand["sr"].get(ts)
            base = baseline.get(ts)
            if c is None or base is None:
                failures.append(f"task {t}: missing SR (cand={c}, baseline={base})")
                continue
            base_sr = base["sr"] if isinstance(base, dict) else base
            sr_detail[ts] = {"cand_sr": c["sr"], "baseline_sr": base_sr,
                             "delta_pt": (c["sr"] - base_sr) * 100}
            if c["sr"] < base_sr - tol:
                failures.append(f"task {t}: SR {c['sr']*100:.1f}% < baseline "
                                f"{base_sr*100:.1f}% - {tol*100:.1f}pt")

        # --- speedup (inference time per episode) ---
        c_t = cand.get("infer_s_per_ep", 0.0)
        r_t = ref.get("infer_s_per_ep", 0.0)
        speedup = (r_t / c_t) if c_t > 0 and r_t > 0 else 0.0

        (logs / "quality.json").write_text(json.dumps(
            {"gate_passed": not failures, "tolerance_pt": tol * 100,
             "sr_detail": sr_detail, "failures": failures,
             "cand_infer_s_per_ep": c_t, "ref_infer_s_per_ep": r_t,
             "speedup": speedup}, indent=2))

        if failures:
            return self._fail("success-rate gate failed: " + "; ".join(failures[:4]),
                              correctness_detail={"sr_detail": sr_detail, "failures": failures})

        lines = [f"{speedup:.3f}x inference speedup; SR within {tol*100:.1f}pt on all "
                 f"{len(tasks)} precision tasks ({episodes} eps/task)."]
        for ts, d in sr_detail.items():
            lines.append(f"  task {ts}: cand {d['cand_sr']*100:.1f}% vs base "
                         f"{d['baseline_sr']*100:.1f}% ({d['delta_pt']:+.1f}pt)")
        lines.append(f"  inference/episode: cand {c_t:.3f}s vs stock {r_t:.3f}s")

        return {
            "score": speedup,
            "feedback": "\n".join(lines),
            "metadata": {
                "correctness": {"passed": True, "level": "quality_budget", "tier_rank": 3,
                                "sr_detail": sr_detail},
                "objectives": {"speedup": speedup, "load_s": 0.0},
                "scenarios": {f"task{t}": {"cand_s": c_t, "ref_s": r_t} for t in tasks},
                "quality": {"gate_passed": True, "sr_detail": sr_detail},
            },
        }

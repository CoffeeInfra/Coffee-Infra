#!/usr/bin/env python3
"""Re-grade the gen-0 prefill-attention candidate under the relaxed token gate.

What happened: gen 0 measured commit 58260354 (plan e24e6c47ba7e49c3-
1364a198e431fa45, "route the 16 full-attention layers' chunked prefill off
FlashInfer's default kernel") and the correctness gate failed it on
teacher-forced argmax identity, which at the time allowed ZERO disagreements:
56 of 207736 forced positions chose a different token (0.027%), all in the
long-context shapes. Its score drift was mean 0.00035 nats / worst row 0.0144,
i.e. inside the 0.02 drift budget, so the drift gate passed it. Because
correctness failed first, no timing was recorded (metadata.objectives == {}),
so there is nothing for rescore_run.py to re-price -- that tool only re-applies
the watchdog policy to a measurement that already exists.

The gate now allows min(max(8, 0.01*n), 0.02*n) flips per row, under which this
candidate's worst row (19/16384, allowed 163.84) passes. This script re-runs the
FULL measurement to find out what it is actually worth.

It replays the framework's own path -- no numbers are hand-entered:
  - resolve_run rebuilds the config FROM the run's config.yaml, so the relaxed
    threshold and the corrected static_facts are what the grader uses;
  - SpecExecutor.grade() does its own clean checkout of the commit and re-runs
    the full grader: fresh candidate timing AND fresh stock timing
    (ref_timing: per_eval), then the correctness gates;
  - the audit reads the overlay diff against upstream and gives a real verdict;
  - the result is written back into the plan record exactly the way the run loop
    does it (bayes/infra_engine.py:669-680: true_score, status, objectives,
    result_ref, metadata merge with PLAN_OWNED_METADATA, feedback, store.save).

After this, driver.best_plan() picks the store argmax on resume, so if the
re-grade lands above the parent plus spec.promotion_margin it becomes a parent
of a later generation with no further intervention. If the fresh measurement or
the audit goes the other way, the record keeps whatever they said -- that is the
point of doing it this way rather than editing a score.

Prerequisite: GPU IDLE and the driver STOPPED. A grade is two engine loads and
two timed blocks; a concurrent run would contend for the GPU lock and put noise
into both measurements.

Run:  python3 -u regrade_attention_candidate.py    (from iterate/v4)
"""
import atexit
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from speccomp import audit as auditing
from speccomp import dossier as dsr
from speccomp import isolation
from speccomp.driver import LoggingClaude, make_runner, resolve_run
from speccomp.context import CompilerContext
from speccomp.executor import SpecExecutor
from speccomp.recipes import RecipeLibrary
from speccomp.spec import SpecializationSpec
from speccomp.target import TargetProfile

from bayes.engine import is_comparable_measurement
from bayes.infra_engine import PLAN_OWNED_METADATA
from bayes.plans import PlanStore

RUN_DIR = Path("/mnt/workspace/user/speccomp_runs/qwen38-27b-vllm-overlay-v4-1210")
TASK = ROOT / "examples" / "qwen38_27b_vllm_overlay" / "task.yaml"
PLAN_ID = "e24e6c47ba7e49c3-1364a198e431fa45"
COMMIT = "58260354dee472ec3bc816f715acade1d80236ca"


def _gpu_busy() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return out
    except Exception as e:                      # noqa: BLE001
        return f"(could not query: {e})"


def main() -> int:
    busy = _gpu_busy()
    if busy:
        print(f"ABORT: GPU is not idle:\n{busy}\n"
              "Stop the driver/supervisor first; a concurrent grade contends for "
              "the GPU lock and noises both measurements.", flush=True)
        return 1
    if subprocess.run(["pgrep", "-f", "^python3 -u -m speccomp.driver"],
                      capture_output=True).returncode == 0:
        print("ABORT: a speccomp.driver is running. Stop it first.", flush=True)
        return 1

    # resolve_run on an existing run dir rebuilds the config FROM config.yaml
    # (CLI overrides are ignored on resume), so the relaxed threshold edited
    # into the run dir is what the grader below will use.
    paths, config, task_dir = resolve_run(TASK, [], RUN_DIR)
    print(f"run dir: {paths.run_dir}", flush=True)
    a = config.grader.args
    print(f"token gate: exact={a.get('teacher_argmax_exact')} "
          f"allowance=min(max({a.get('teacher_argmax_abs_floor')}, "
          f"{a.get('teacher_argmax_max_frac')}*n), {a.get('teacher_argmax_cap_frac')}*n)",
          flush=True)

    # ---- isolation, wired as driver.cmd_run does (nonce, not "") ----
    restore_file = paths.run_dir / "isolation_restore.json"
    try:
        isolation.restore(json.loads(restore_file.read_text(encoding="utf-8")))
        restore_file.unlink()
    except (OSError, ValueError):
        pass
    iso = isolation.setup(paths, task_dir, config)
    if iso.changed_modes:
        restore_file.write_text(json.dumps(iso.changed_modes), encoding="utf-8")

        def _put_back():
            isolation.restore(iso.changed_modes)
            isolation.unplant(paths, task_dir)
            restore_file.unlink(missing_ok=True)

        atexit.register(_put_back)
    if not iso.ok:
        print("ABORT: isolation was supposed to hold and does not.", flush=True)
        return 1
    config.spec.agent_uid = iso.uid

    # ---- the same context the driver builds in cmd_run (probe disabled) ----
    audit_policy = auditing.AuditPolicy.from_declaration(config.spec.audit)
    print(f"audit max_diff_bytes: {audit_policy.max_diff_bytes}", flush=True)
    target = TargetProfile()
    spec = SpecializationSpec.from_config(config)
    lib_path = (Path(config.spec.recipe_library)
                if config.spec.recipe_library else RUN_DIR / "recipes.json")
    recipes = RecipeLibrary(lib_path)
    ctx = CompilerContext(spec=spec, target=target, recipes=recipes,
                          use_recipes=True, device_dossier=dsr.Dossier(device=target.device))

    tracker = LoggingClaude(RUN_DIR / "call_log.csv", effort=config.agents.effort)
    agents_env = auditing.settings_env(config.agents.settings, label="agents.settings") or None

    plan_store = PlanStore(paths.shared / "bayes_plans")
    plan = plan_store.get(PLAN_ID)
    if plan is None:
        print(f"ERROR: plan {PLAN_ID} not found in the store", flush=True)
        return 1
    print(f"plan: {plan.id} gen {plan.generation} "
          f"(current true_score={plan.true_score}, status={plan.status})", flush=True)

    # ---- one executor, wired exactly like speccomp/driver.py build() ----
    ex = SpecExecutor(
        paths, config, task_dir, plan_store,
        agent_id="spec-0", model=config.agents.model,
        run_claude=make_runner(tracker, "implement", 12000, env=agents_env),
        require_runtime_metadata=True,
        context=ctx,
    )
    ex.implement_timeout = 12000
    ex.tripwire = iso.nonce
    audit_env = audit_policy.env()
    ex.audit_policy = audit_policy
    ex.audit_run = make_runner(tracker, "audit", audit_policy.timeout,
                               effort=audit_policy.effort or None, env=audit_env or None)

    # ---- the native grade: fresh bench + fresh stock + real audit ----
    print("grading (11 shapes, two engine loads, then audit; expect ~2 h) ...", flush=True)
    result = ex.grade(plan, COMMIT)

    print(f"\n=== re-grade result ===\nstatus: {result.status}\nscore: {result.score}\n"
          f"commit: {result.commit_hash}", flush=True)
    print((result.feedback or "")[:4000], flush=True)

    # ---- write-back, copied from bayes/infra_engine.py:669-680 ----
    plan.commit_hash = result.commit_hash or COMMIT
    if is_comparable_measurement(result):
        plan.true_score = result.score
        plan.status = result.status
        plan.objectives = {k: float(v) for k, v in
                           (result.metadata.get("objectives") or {}).items()}
        plan.result_ref = result.runtime_state_ref
    else:
        plan.true_score = None
        plan.status = result.status or "no_score"
    lineage = {k: v for k, v in (plan.metadata or {}).items()
               if k in PLAN_OWNED_METADATA}
    plan.metadata = {**dict(result.metadata), **lineage}
    plan.feedback = result.feedback
    plan_store.save(plan)

    print(f"\nplan record updated: true_score={plan.true_score} status={plan.status}", flush=True)
    verdict = (plan.metadata or {}).get("audit") or {}
    print(f"audit verdict: {verdict.get('verdict')} ran={verdict.get('ran')} "
          f"failed={verdict.get('failed')} skipped={verdict.get('skipped')}", flush=True)
    eq = (plan.metadata or {}).get("correctness_detail") or {}
    print(f"argmax: {eq.get('argmax_positions_wrong')} wrong / "
          f"{eq.get('argmax_positions_checked')} checked", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

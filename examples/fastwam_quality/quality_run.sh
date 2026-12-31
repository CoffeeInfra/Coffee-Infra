#!/bin/bash
# Run one role's LIBERO rollouts for the FastWAM tier-3 success-rate grader.
#
# FastWAM's own eval (experiments/libero/eval_libero_single.py) runs model + sim
# in ONE process, so unlike LingBot-VA there is no server/client split to
# orchestrate. cand_eval.py wraps it with the candidate overlay and a
# CUDA-synchronised timer around FastWAM.infer_action.
#
# Tasks run SEQUENTIALLY: one GPU, and wall-clock inference timing is only valid
# on an exclusive device.
#
# Usage: ROLE=cand CODEBASE=<checkout> OUT_DIR=<dir> TEST_NUM=10 \
#        TASKS="0 2 5 8" TASK_SUITE=libero_10 bash quality_run.sh
set -u
# Strip host env pollution HERE, not only in the grader: this script is also the
# task's bench_command, so an agent runs it straight from a shell that exports
# PYTHONPATH=/opt/venv/lib/python3.12/site-packages. With that set, `import torch`
# binds the host's 3.12 build instead of the engine venv's 3.10 one and dies with
# "Failed to load PyTorch C extensions". See examples/ENGINE_ENV.md.
unset PYTHONPATH VIRTUAL_ENV
HERE="$(cd "$(dirname "$0")" && pwd)"
FWQ_ENV=${FWQ_ENV:-/tmp/fastwam-quality-env}
# shellcheck disable=SC1091
source "$FWQ_ENV/env.sh"

ROLE=${ROLE:-cand}
CODEBASE=${CODEBASE:-}
OUT_DIR=${OUT_DIR:?OUT_DIR required}
TEST_NUM=${TEST_NUM:-10}
TASKS=${TASKS:-"0 2 5 8"}
TASK_SUITE=${TASK_SUITE:-libero_10}
CKPT=${CKPT:-$FASTWAM_MODEL_DIR/fastwam_release/libero_uncond_2cam224.pt}

LOG_DIR="$OUT_DIR/logs"; mkdir -p "$OUT_DIR" "$LOG_DIR"
PY="$VENV/bin/python"

if [ "$ROLE" = "cand" ] && [ -n "$CODEBASE" ]; then
  export FASTWAM_CODEBASE="$CODEBASE"
else
  unset FASTWAM_CODEBASE
fi

for t in $TASKS; do
  TD="$OUT_DIR/task$t"; mkdir -p "$TD"
  TF="$OUT_DIR/timing_$t.json"; rm -f "$TF"
  echo "[quality_run] role=$ROLE suite=$TASK_SUITE task=$t trials=$TEST_NUM"
  FASTWAM_TIMING_FILE="$TF" \
  "$PY" "$HERE/cand_eval.py" \
    task=libero_uncond_2cam224_1e-4 \
    "ckpt=$CKPT" \
    gpu_id=0 \
    model.redirect_common_files=false \
    "EVALUATION.task_suite_name=$TASK_SUITE" \
    "EVALUATION.task_id=$t" \
    "EVALUATION.num_trials=$TEST_NUM" \
    EVALUATION.sigma_shift=5.0 \
    "EVALUATION.dataset_stats_path=$FASTWAM_MODEL_DIR/fastwam_release/libero_uncond_2cam224_dataset_stats.json" \
    "EVALUATION.output_dir=$TD" \
    > "$LOG_DIR/task$t.log" 2>&1
  echo "[quality_run] task $t rc=$?"
done

# Aggregate per-task SR + inference seconds into result.json.
"$PY" - "$OUT_DIR" "$TASK_SUITE" "$TASKS" <<'PY'
import json, sys, glob, os
out, suite, tasks = sys.argv[1], sys.argv[2], sys.argv[3].split()
sr, infer_total, eps_total, per_task = {}, 0.0, 0, {}
for t in tasks:
    td = os.path.join(out, f"task{t}")
    files = glob.glob(os.path.join(td, "**", f"*task{t}_results.json"), recursive=True)
    if not files:
        print(f"[quality_run] WARNING: no results for task {t}", flush=True)
        continue
    d = json.load(open(sorted(files)[-1]))
    n = int(d.get("total_episodes") or 0); s = int(d.get("successes") or 0)
    tf = os.path.join(out, f"timing_{t}.json")
    tm = json.load(open(tf)) if os.path.isfile(tf) else {}
    # Steady-state: the first calls pay torch.compile + graph capture (12s stock,
    # 27s for a champion that compiles more). Scoring raw totals would penalise
    # adding graphs — the opposite of this task's goal. See cand_eval.py.
    isec = float(tm.get("infer_s_steady") or tm.get("infer_s") or 0.0)
    ncalls = int(tm.get("n_calls_steady") or tm.get("n_calls") or 0)
    if n > 0:
        sr[t] = {"sr": s / n, "successes": s, "episodes": n,
                 "infer_s": isec, "n_calls": ncalls,
                 "episode_wall_s": float(d.get("duration") or 0.0)}
        infer_total += isec; eps_total += n
        per_task[t] = {"infer_s_per_ep": isec / n}
res = {"suite": suite, "sr": sr,
       "infer_s": infer_total, "episodes": eps_total,
       "infer_s_per_ep": (infer_total / eps_total) if eps_total else 0.0,
       "per_task": per_task}
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
print(f"[quality_run] wrote result.json: {eps_total} episodes, "
      f"infer {infer_total:.2f}s, per-ep {res['infer_s_per_ep']:.3f}s", flush=True)
for t, v in sr.items():
    print(f"  task {t}: SR {v['sr']*100:.1f}% ({v['successes']}/{v['episodes']}) "
          f"infer {v['infer_s']:.2f}s / {v['n_calls']} calls", flush=True)
PY
#!/bin/bash
# Evolution on examples/qwen38_27b_vllm_overlay — vLLM 0.32.0 + Qwen3.8-27B
# (BF16 dense-FFN hybrid attention, one GB200), driven by the iterate/v4
# framework. Every sub-session (hypothesis, judge, implement, audit) runs on
# gateway/deepseek-v4.1-flash-1017 via
# /mnt/workspace/user/settings_dsflash.json.
#
# The settings file is read by the driver and applied per subprocess
# (run_claude_cli env_extra), never exported: nothing changes for any other
# claude process on this host. The auditor resolves its own block
# (spec.audit.settings) and is given the same file explicitly.
#
# RUN SHAPE
#   - 50 generations              --generations 50
#   - 5 plans per generation      --n-children 5   (one hypothesis agent asks
#                                 for exactly 5; sentinels pad to 5, so the
#                                 count is guaranteed. Do NOT pass
#                                 --no-sentinels.)
#   - 2 implementations per gen   --top-k 2
#   - --workers 1                 one GPU: the local bench and the grader
#                                 share a GPU lock, so the two top-k
#                                 implements run serially. Measurement is
#                                 serial regardless of this flag.
#   - --num-parents 1             one incumbent lineage
#   - spec.mutations sums to 5 with fixed: true, so the declared brood mix is
#     used whole (and binds on barren generations too).
#
# EVERY EARLY-STOP MECHANISM IS OFF
#   - plateau stop        spec.plateau_generations=0   (<=0 disables the rule;
#                         min_gain=0 would NOT — it still stops on any
#                         non-increase)
#   - roofline stop       spec.stop_at_roofline_fraction=1000.0 (unreachable;
#                         NEVER 0 — `frac >= 0` is always true and would stop
#                         at generation 0). spec.probe_target=false already
#                         means no floor is computed, so the rule is inert.
#   - barren abort        MAX_BARREN_GENERATIONS = 10**9 in speccomp/driver.py
#                         (source constant, already disabled)
#   - warmstart           spec.warmstart_n=0 — the default 5 would implement
#                         AND benchmark five extra zero-shot points before
#                         generation 0, breaking the 5+2 accounting. With 0
#                         the eval count is exactly 1 baseline + 50 x 2.
#   - no-op gate          spec.noop_gate=false (already in task.yaml)
#   - device dossier      spec.device_dossier=false (already in task.yaml)
#
#   Still ON, deliberately — these are startup guards / per-candidate gates,
#   not loop early-stops:
#   - spec.require_profile=true refuses to START if the baseline arrives with
#     no kernel profile. The grader profiles every candidate
#     (grader.args.profile=true), so it passes; without it nine generations
#     once ran with no time breakdown and spent themselves on host-side edits
#     against a GPU busy 95-99%.
#   - spec.audit / spec.watchdog refuse individual CANDIDATES (a cheat, an
#     off-spec cliff), never the run. Turning them off would let a result
#     cache score as a win.
#
# TIMEOUTS
#   - SPECCOMP_HYPOTHESIS_TIMEOUT=7200: the hypothesis pass reads the tree and
#     drives Explore subagents; the 3600 s default once cut a generation off
#     with 35 tool calls in flight, costing the whole brood.
#   - --implement-timeout 12000: one implement agent's budget.
#   - grader.timeout 10800 (task.yaml): one evaluation = two engine loads plus
#     two timed blocks and the teacher probes.
#
# RESUME
#   Rerun with the same RUN to continue at the next generation. TAG defaults to
#   today's date, so across a multi-day run you MUST pass the original TAG (or
#   RUN) — otherwise this computes a new run dir and starts over.
#   `supervise_50g.sh` pins TAG once and exports RUN for every restart; prefer
#   it for the full 50 generations.
#
#   NOTE: on resume
#   the driver reloads <run-dir>/config.yaml and SILENTLY IGNORES the dotted
#   overrides below (speccomp/driver.py:resolve_run) — only the argparse flags
#   still bind. That is why every stop-rule override is also baked into
#   task.yaml: the frozen config is correct from the first launch.
#
# STOP
#   There is no stop subcommand for a speccomp run (`simple-evolve stop` writes
#   a STOP file the driver never reads). Send SIGTERM to the driver process.
set -euo pipefail
cd /mnt/workspace/user/iterate/v4

TAG=${TAG:-overlay-$(date +%m%d)}
RUN=${RUN:-/mnt/workspace/user/speccomp_runs/qwen38-27b-vllm-overlay-v4-$TAG}
# Inside the run dir, not /tmp: /tmp is wiped on a container restart and the
# driver log is the record of what each generation did.
LOG=${LOG:-$RUN/driver.log}
MODEL=${MODEL:-gateway/deepseek-v4.1-flash-1017}
SETTINGS=${SETTINGS:-/mnt/workspace/user/settings_dsflash.json}
EFFORT=${EFFORT:-max}
GENERATIONS=${GENERATIONS:-50}
CHILDREN=${CHILDREN:-5}
TOPK=${TOPK:-2}
WORKERS=${WORKERS:-1}
export SPECCOMP_HYPOTHESIS_TIMEOUT=${SPECCOMP_HYPOTHESIS_TIMEOUT:-7200}

if [ ! -f /tmp/q38_27b_nvme/config.json ]; then
  echo "ERROR: /tmp/q38_27b_nvme is not staged (the grader loads the checkpoint from local NVMe)." >&2
  echo "       Stage it: see ENV.md section 2." >&2
  exit 1
fi
if [ ! -x /mnt/workspace/user/venvs/vllm032/bin/python ]; then
  echo "ERROR: the vllm032 venv is missing." >&2
  exit 1
fi
if [ ! -f "$SETTINGS" ]; then
  echo "ERROR: settings file $SETTINGS is missing." >&2
  exit 1
fi
if [ ! -s examples/qwen38_27b_vllm_overlay/taskdata/reference.json ]; then
  echo "ERROR: reference data is not frozen (run make_refdata.py --rebuild-passages first)." >&2
  exit 1
fi
# A fresh run must not time against someone else's engine. A resume is exempt:
# its progress.csv already exists and its baseline was measured on a quiet GPU.
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] \
   && [ ! -f "$RUN/progress.csv" ]; then
  echo "ERROR: something is already on the GPU; a fresh run would time against it:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi

# Self-heal the instance-local JIT caches: /root/.cache is wiped on a container
# restart, and a cold flashinfer cubin cache makes the engine load depend on
# edge.urm.nvidia.com being up (a 502 there killed a baseline check on
# 2026-12-09). Merging a snapshot is idempotent and affects load time only,
# never a score. Non-fatal: no snapshot just means the load downloads.
bash /mnt/workspace/user/iterate/v4/examples/qwen38_27b_vllm_overlay/cache_snapshot.sh restore \
  || echo "note: no JIT cache snapshot to restore; the engine load will download cubins"

mkdir -p "$RUN"
echo "run dir: $RUN   log: $LOG   model: $MODEL   effort: $EFFORT"
echo "shape:   $GENERATIONS generations x ($CHILDREN plans -> $TOPK implementations), workers=$WORKERS"
python3 -u -m speccomp.driver \
  --task examples/qwen38_27b_vllm_overlay/task.yaml \
  --run-dir "$RUN" \
  --generations "$GENERATIONS" --n-children "$CHILDREN" --top-k "$TOPK" \
  --workers "$WORKERS" --num-parents 1 \
  --implement-timeout 12000 \
  agents.model="$MODEL" \
  agents.settings="$SETTINGS" \
  agents.effort="$EFFORT" \
  spec.audit.model="$MODEL" \
  spec.audit.settings="$SETTINGS" \
  spec.audit.effort="$EFFORT" \
  spec.plateau_generations=0 \
  spec.stop_at_roofline_fraction=1000.0 \
  spec.warmstart_n=0 \
  >> "$LOG" 2>&1

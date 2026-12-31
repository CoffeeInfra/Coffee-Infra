#!/bin/bash
# Supervisor for the 50-generation qwen38_27b_vllm_overlay run (iterate/v4).
#
# The driver is resumable: rerunning it with the same --run-dir continues at the
# first generation not in progress.csv and never re-measures a completed one.
# This wrapper exists because a crash is not a stopping rule: with every early
# stop disabled the run is meant to reach generation 49, and an OSError /
# CalledProcessError in every plan of one generation (ImplementInfraFailure) or
# a host restart would otherwise end it there.
#
# Restart policy: stop when progress.csv reaches generation 49, or after three
# fast failures in a row (a restart cannot fix a busy GPU, an auth error or an
# import error), or after 20 restarts in total.
#
# TAG IS FIXED HERE, ONCE. run_50g.sh defaults TAG to today's date, so a restart
# on a later day would otherwise compute a different RUN and start a FRESH run
# instead of resuming. Exporting RUN pins it for every restart.
#
#   ./supervise_50g.sh                 # new run, tag overlay-<today>
#   TAG=overlay-1209 ./supervise_50g.sh # resume/adopt a specific run
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
export TAG=${TAG:-overlay-$(date +%m%d)}
export RUN=${RUN:-/mnt/workspace/user/speccomp_runs/qwen38-27b-vllm-overlay-v4-$TAG}
LAUNCH="$HERE/run_50g.sh"
mkdir -p "$RUN"
SUP="$RUN/supervisor.log"
# Anchored: pgrep matches the whole command line, and an unanchored pattern
# also matches any shell whose text merely mentions it (this supervisor, a
# tail/grep one-liner). The driver's argv always begins this way.
PATTERN="^python3 -u -m speccomp.driver"
LAST_GEN=$(( ${GENERATIONS:-50} - 1 ))

last_gen() {
    local f="$RUN/progress.csv"
    [ -f "$f" ] || { echo -1; return; }
    awk -F, 'NR>1 {g=$1} END {print (g=="" ? -1 : g)}' "$f"
}

restarts=0
fast_fails=0
echo "$(date -Is) supervisor started (Qwen3.8-27B BF16, vLLM 0.32 overlay, tier-3, 5 plans -> top-2)" >> "$SUP"
echo "$(date -Is) run dir: $RUN   target generation: $LAST_GEN" >> "$SUP"

while :; do
    if pgrep -f "$PATTERN" >/dev/null 2>&1; then
        sleep 60
        continue
    fi

    g=$(last_gen)
    if [ "$g" -ge "$LAST_GEN" ]; then
        echo "$(date -Is) last generation $g recorded: run complete" >> "$SUP"
        exit 0
    fi
    if [ "$fast_fails" -ge 3 ]; then
        echo "$(date -Is) three fast failures in a row at generation $g; not restarting" >> "$SUP"
        exit 1
    fi
    if [ "$restarts" -gt 20 ]; then
        echo "$(date -Is) restart cap reached at generation $g" >> "$SUP"
        exit 1
    fi

    echo "$(date -Is) driver not running, last generation $g; start/restart #$restarts" >> "$SUP"
    started=$(date +%s)
    bash "$LAUNCH"
    code=$?
    ran=$(( $(date +%s) - started ))
    echo "$(date -Is) driver exited $code after ${ran}s" >> "$SUP"

    # Under half an hour means it died before doing real work (a grade alone is
    # ~65-80 min), so a restart is unlikely to help.
    if [ "$ran" -lt 1800 ]; then
        fast_fails=$((fast_fails + 1))
    else
        fast_fails=0
    fi
    restarts=$((restarts + 1))
    sleep 60
done

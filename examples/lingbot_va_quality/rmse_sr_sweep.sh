#!/bin/bash
# RMSE<->SR study: run the LIBERO precision subset at several denoise-step levels
# and record the success rate per level. Pair with rmse_measure.py (action RMSE
# per level) to calibrate an RMSE proxy budget against the true SR metric.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY=${STUDY:-/tmp/rmse_sr_study}
TEST_NUM=${TEST_NUM:-10}
TASKS=${TASKS:-"2 5 6 8"}
mkdir -p "$STUDY"
# levels "video_steps:action_steps"
LEVELS=${LEVELS:-"20:50 15:40 10:30 8:20 5:15 3:10"}
i=0
for lv in $LEVELS; do
  V=${lv%%:*}; A=${lv##*:}
  OUT="$STUDY/sr_${V}_${A}"
  echo "=== level video=$V action=$A -> $OUT ==="
  ROLE=ref CODEBASE="" OUT_DIR="$OUT" TEST_NUM=$TEST_NUM PORT_BASE=$((29656+i*10)) \
    TASKS="$TASKS" LINGBOT_VIDEO_STEPS=$V LINGBOT_ACTION_STEPS=$A \
    bash "$HERE/quality_run.sh" > "$STUDY/run_${V}_${A}.log" 2>&1
  echo "level $V/$A done: $(cat "$OUT/result.json" 2>/dev/null | head -c 300)"
  i=$((i+1))
done
echo "=== SR SWEEP COMPLETE ==="
# summarize SR per level
python3 - "$STUDY" <<'PY'
import json, sys, glob, os
study = sys.argv[1]
rows = []
for d in sorted(glob.glob(os.path.join(study, "sr_*"))):
    f = os.path.join(d, "result.json")
    if os.path.isfile(f):
        r = json.load(open(f))
        name = os.path.basename(d)[3:]
        srs = {t: round(v["sr"]*100,1) for t,v in r["sr"].items()}
        avg = sum(v["sr"] for v in r["sr"].values())/len(r["sr"])*100
        rows.append((name, srs, round(avg,1), round(r["infer_s_per_ep"],1)))
for name, srs, avg, t in rows:
    print(f"{name:>8}  avgSR={avg:5.1f}%  per-task={srs}  infer/ep={t}s")
json.dump(rows, open(os.path.join(study,"sr_summary.json"),"w"), indent=2)
PY
#!/bin/bash
# Run one LIBERO subset evaluation (cand or ref) for the tier-3 SR grader.
# Launches one model server + one sim client per task, waits for all episodes,
# aggregates per-task success rate + inference timing into OUT_DIR/result.json,
# then kills the servers/clients.
#
# Usage: ROLE=cand CODEBASE=<checkout> OUT_DIR=<dir> TEST_NUM=20 PORT_BASE=29556 \
#        TASKS="2 5 6 8" bash quality_run.sh
set -u
ENV_DIR=/mnt/workspace/user/lingbot-va-env
HERE="$(cd "$(dirname "$0")" && pwd)"
ROLE=${ROLE:-cand}
CODEBASE=${CODEBASE:-}
OUT_DIR=${OUT_DIR:?OUT_DIR required}
TEST_NUM=${TEST_NUM:-20}
PORT_BASE=${PORT_BASE:-29556}
TASKS=${TASKS:-"2 5 6 8"}
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"
SERVER_SCRIPT="$HERE/cand_server.py"

read -ra TASK_ARR <<< "$TASKS"
PIDS=()
i=0
for t in "${TASK_ARR[@]}"; do
  PORT=$((PORT_BASE+i)); MASTER_PORT=$((PORT_BASE+20+i))
  SAVE_ROOT="$OUT_DIR/server_vis_$PORT"; mkdir -p "$SAVE_ROOT"
  TIMING_FILE="$OUT_DIR/timing_$PORT.json"
  rm -f "$TIMING_FILE"
  # cand: set LINGBOT_CODEBASE so the overlay applies; ref: leave unset (stock)
  if [ "$ROLE" = "cand" ] && [ -n "$CODEBASE" ]; then
    export LINGBOT_CODEBASE="$CODEBASE"
  else
    unset LINGBOT_CODEBASE
  fi
  export LINGBOT_TIMING_FILE="$TIMING_FILE"
  PORT=$PORT MASTER_PORT=$MASTER_PORT SAVE_ROOT=$SAVE_ROOT SERVER_SCRIPT="$SERVER_SCRIPT" \
    setsid bash "$ENV_DIR/subset_run_server.sh" > "$LOG_DIR/server_$PORT.log" 2>&1 < /dev/null &
  PIDS+=($!)
  i=$((i+1))
done

# wait for all servers to listen
n=${#TASK_ARR[@]}
echo "waiting for $n servers (port base $PORT_BASE)..."
for ((k=0;k<360;k++)); do
  cnt=0
  for ((j=0;j<n;j++)); do
    p=$((PORT_BASE+j))
    ss -tln 2>/dev/null | grep -q ":$p " && cnt=$((cnt+1))
  done
  [ "$cnt" = "$n" ] && break
  sleep 5
done
echo "servers ready"

# launch sim clients
i=0
for t in "${TASK_ARR[@]}"; do
  PORT=$((PORT_BASE+i))
  PORT=$PORT START=$t END=$((t+1)) TEST_NUM=$TEST_NUM OUT_DIR="$OUT_DIR" \
    setsid bash "$ENV_DIR/run_client.sh" > "$LOG_DIR/client_$PORT.log" 2>&1 < /dev/null &
  PIDS+=($!)
  i=$((i+1))
done
echo "clients launched; waiting for $TEST_NUM episodes/task..."

# wait for all per-task JSONs to reach TEST_NUM
for ((k=0;k<3600;k++)); do
  done_cnt=0
  for t in "${TASK_ARR[@]}"; do
    f="$OUT_DIR/libero_10_$t.json"
    if [ -f "$f" ]; then
      tot=$(python3 -c "import json;print(int(json.load(open('$f')).get('total_num',0)))" 2>/dev/null || echo 0)
      [ "$tot" -ge "$TEST_NUM" ] && done_cnt=$((done_cnt+1))
    fi
  done
  [ "$done_cnt" = "$n" ] && break
  sleep 10
done
echo "episodes done (or timeout)"

# aggregate SR + timing
python3 - "$OUT_DIR" "$TEST_NUM" "$PORT_BASE" "$n" "$ROLE" <<'PY'
import json, sys, os
out, test_num, port_base, n, role = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sr = {}; infer_s = 0.0; chunks = 0
tasks = os.environ.get("TASKS", "2 5 6 8").split()
for t in tasks:
    f = os.path.join(out, f"libero_10_{t}.json")
    if os.path.isfile(f):
        d = json.load(open(f)); sr[t] = {"succ": d["succ_num"], "total": d["total_num"], "sr": d["succ_rate"]}
for j in range(n):
    tf = os.path.join(out, f"timing_{port_base+j}.json")
    if os.path.isfile(tf):
        d = json.load(open(tf)); infer_s += d.get("infer_s", 0.0); chunks += d.get("chunks", 0)
total_eps = sum(v["total"] for v in sr.values())
res = {"role": role, "sr": sr, "infer_s": infer_s, "chunks": chunks,
       "infer_s_per_ep": infer_s/total_eps if total_eps else 0.0, "total_eps": total_eps}
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
print("RESULT", json.dumps({k: res[k] for k in ("role","infer_s","chunks","infer_s_per_ep","total_eps")}))
PY

# cleanup: kill server/client process groups
for pid in "${PIDS[@]}"; do
  kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
done
sleep 5
for pid in "${PIDS[@]}"; do
  kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
done
# also kill any lingering model servers / clients on these ports
for ((j=0;j<n;j++)); do
  p=$((PORT_BASE+j))
  pkill -f "wan_va_server.py.*--port $p" 2>/dev/null
  pkill -f "cand_server.py.*--port $p" 2>/dev/null
done
echo "QUALITY_RUN_DONE role=$ROLE"

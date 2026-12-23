#!/usr/bin/env bash
# Detached training run that keeps the laptop awake and reports a hang instead of idling on it.
#   scripts/run_training.sh NAME TASK [extra train_rsl_rl.py args...]
#   scripts/run_training.sh NAME distill --teacher CKPT [extra train_distill.py args...]
# Console log: logs/console/NAME.log   Status: logs/console/NAME.status
set -o pipefail  # not -u: activate_isaaclab.sh reads unset variables
cd "$(dirname "$0")/.."
name=$1; task=$2; shift 2
log=logs/console/$name.log; status=logs/console/$name.status
source ../activate_isaaclab.sh >/dev/null 2>&1
if [ "$task" = distill ]; then cmd=(scripts/train_distill.py --name "$name")
else cmd=(scripts/train_rsl_rl.py --task "$task" --headless --run_name "$name"); fi
echo "running since $(date '+%F %T')" > "$status"
systemd-inhibit --what=sleep:idle --who=isaaclab --why="training $name" \
    python -u "${cmd[@]}" "$@" > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
    sleep 20
    # A healthy run prints every few seconds; the September hang was silent for 30+ minutes.
    if [ $(( $(date +%s) - $(stat -c %Y "$log") )) -gt 600 ]; then
        echo "HUNG: no output for 10 min at $(date '+%F %T'), last $(grep -o 'Learning iteration [0-9]*/[0-9]*' "$log" | tail -1)" > "$status"
        pkill -9 -P $pid; kill -9 $pid; exit 1
    fi
done
wait $pid
# Isaac Sim exits 0 even after a Python traceback, so judge by the log.
if grep -q "Traceback" "$log"; then echo "FAILED (traceback) $(date '+%F %T')" > "$status"
else echo "finished $(date '+%F %T'), last $(grep -o 'Learning iteration [0-9]*/[0-9]*' "$log" | tail -1)" > "$status"; fi

#!/usr/bin/env bash
# Run the whole experiment unattended (ROS 2 Jazzy + Gazebo Harmonic).
#
#   bash scripts/run_experiments.sh                          # 2 driving maps x 5 fog levels x 5 seeds = 50 runs
#   SEEDS="1 2" bash scripts/run_experiments.sh              # fewer repetitions
#   LEVELS="0 4" SEEDS="1" bash scripts/run_experiments.sh   # quick test: 4 runs, about 8 minutes
#   EXTRA="gui:=true" bash scripts/run_experiments.sh        # with the Gazebo window
#
# In every run Nav2 drives on one map (MODES = the driving maps), while all nine maps of the
# "experiment" set are built from the same sensor data and scored on the same frames:
#   LiDAR only, LiDAR only weather-adaptive, radar only, fusion with equal weights, the proposed
#   weather-adaptive fusion and its four sensitivity variants (fog estimated by the chair,
#   fog density x 0.5 and x 2, pessimistic radar).
# So 50 runs give 10 paired runs per map and fog level for perception, and 5 runs per driving
# map and fog level for navigation.
#
# Results: $LOG_DIR/summary.csv (one row per run), $LOG_DIR/maps.csv (one row per run and map),
# one <run>_perception.csv and one <run>.log per run.  Runs already in summary.csv are skipped,
# so the script can be stopped (Ctrl-C twice) and started again.
#
# A run takes about one to two minutes.
#
# WARNING: before and after every run the script stops all Gazebo, Nav2, bridge and
# robot_state_publisher processes on this computer.  Close other ROS projects first.
set -u

MODES="${MODES:-lidar_only fused_adaptive}"
LEVELS="${LEVELS:-0 1 2 3 4}"
SEEDS="${SEEDS:-1 2 3 4 5}"
MAPS="${MAPS:-experiment}"
LOG_DIR="${LOG_DIR:-$HOME/wheelchair_results}"
GOAL_TIMEOUT="${GOAL_TIMEOUT:-240.0}"
WALL_LIMIT="${WALL_LIMIT:-900}"          # give up on a run after this many real seconds
EXTRA="${EXTRA:-}"                       # extra launch arguments, e.g. gui:=true

if ! ros2 pkg prefix smart_wheelchair_fusion > /dev/null 2>&1; then
  echo "Package smart_wheelchair_fusion not found. Build the workspace, then: source install/setup.bash" >&2
  exit 1
fi
# no display (server, SSH): let Gazebo render the LiDAR off-screen
if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && [[ "$EXTRA" != *headless_rendering* ]]; then
  EXTRA="$EXTRA headless_rendering:=true"
fi

cleanup() {
  # make sure nothing of the previous run is left behind (Gazebo, bridge, Nav2, our nodes)
  pkill -INT -f "gz sim" 2>/dev/null
  sleep 2
  pkill -9 -f "gz sim" 2>/dev/null
  pkill -9 -f "ros_gz_bridge/parameter_bridge" 2>/dev/null
  pkill -9 -f "lib/smart_wheelchair_fusion/" 2>/dev/null
  pkill -9 -f "lib/nav2_" 2>/dev/null
  pkill -9 -f "robot_state_publisher" 2>/dev/null
  pkill -9 -f "static_transform_publisher" 2>/dev/null
}

mkdir -p "$LOG_DIR"
total=0; done_runs=0
for mode in $MODES; do for level in $LEVELS; do for seed in $SEEDS; do total=$((total + 1)); done; done; done
cleanup

for mode in $MODES; do
  for level in $LEVELS; do
    for seed in $SEEDS; do
      run_id="${mode//@/__}_fog${level}_seed${seed}"
      done_runs=$((done_runs + 1))
      if [ -f "$LOG_DIR/summary.csv" ] && grep -q "^${run_id}," "$LOG_DIR/summary.csv"; then
        echo "[$done_runs/$total] $run_id already done, skipping"
        continue
      fi
      echo "[$done_runs/$total] $run_id  ($(date +%H:%M:%S))"
      timeout --signal=INT --kill-after=30 "$WALL_LIMIT" \
        ros2 launch smart_wheelchair_fusion experiment.launch.py \
          mode:="$mode" fog_level:="$level" seed:="$seed" run_id:="$run_id" maps:="$MAPS" \
          log_dir:="$LOG_DIR" goal_timeout:="$GOAL_TIMEOUT" $EXTRA \
          > "$LOG_DIR/${run_id}.log" 2>&1
      cleanup
      sleep 2
      if grep -q "^${run_id}," "$LOG_DIR/summary.csv" 2>/dev/null; then
        grep "^${run_id}," "$LOG_DIR/summary.csv" | awk -F, '{print "    outcome: " $7 ", time " $10 " s, collisions " $14 ", F1 " $21}'
      else
        echo "    no result written - see $LOG_DIR/${run_id}.log"
      fi
    done
  done
done
echo "finished. Results: $LOG_DIR/summary.csv and $LOG_DIR/maps.csv"
echo "next:  python3 $(cd "$(dirname "$0")" && pwd)/analyze_results.py $LOG_DIR/summary.csv --out $LOG_DIR/report"

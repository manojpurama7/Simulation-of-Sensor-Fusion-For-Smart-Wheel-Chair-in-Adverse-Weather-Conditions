# smart_wheelchair_fusion – step-by-step simulation guide

Simulation of LiDAR–radar sensor fusion for a smart wheelchair in fog.
ROS 2 Humble · Gazebo Classic 11 · Nav2 · Python 3.10 · Ubuntu 22.04

This guide takes you from an empty Ubuntu installation to the finished
experiment. Work through the steps in order. Each step ends with a **check**:
do not go on until the check works.

> **Status of this package – please read.**
> The algorithms (fog model, radar model, fusion grid, metrics) are covered by
> 23 unit tests and by an offline replay, and the five ROS nodes were exercised
> against a stand-in for the ROS interfaces. The machine on which the package
> was written has **no ROS, Gazebo or Nav2**, so the launch files, the robot
> model and the Nav2 configuration have been checked by reading, not by
> running. Your first launch is therefore the real integration test. If a step
> fails, copy the first error block from the terminal and send it back; such
> errors are usually fixed with a small change.

---

## 0. What is in the package

| Part | File(s) | What it does |
|---|---|---|
| World | `config/scenario_campus_footpath.yaml` → `worlds/campus_footpath_fog0..4.world` | 44 m × 3 m campus footpath with walls, hedges, 8 obstacles, 2 pedestrians |
| Wheelchair | `urdf/wheelchair.urdf` | Differential-drive chair with a 2D LiDAR and a "radar front end" (second ray sensor) |
| **LiDAR fog node** | `smart_wheelchair_fusion/fog_lidar_node.py` | `/lidar/scan_raw` → `/lidar/scan`: range loss, fog echoes, lost beams |
| **Radar node** | `smart_wheelchair_fusion/radar_node.py` | `/radar/scan_raw` → `/radar/detections`: coarse cells, misses, false alarms, ghosts |
| **Fusion node** | `smart_wheelchair_fusion/fusion_node.py` | Both sensors → occupancy grid `/fused_grid`, `/fused_grid_nav` |
| Pedestrians | `smart_wheelchair_fusion/pedestrian_node.py` | Walks the two pedestrians across the path |
| Evaluation | `smart_wheelchair_fusion/evaluation_node.py` | Compares grid and drive with ground truth, writes CSV files |
| Algorithms | `smart_wheelchair_fusion/core/*.py` | Pure Python/NumPy, no ROS – this is where the method lives |
| Navigation | `config/nav2_params.yaml` | Nav2 drives on the fused grid only |
| Tools | `scripts/*.py`, `scripts/run_experiments.sh` | Offline demo, batch runs, analysis and figures |

The fusion node has five **modes** (parameter `mode`):

| Mode | Sensors | Weights | Role in the study |
|---|---|---|---|
| `lidar_only` | LiDAR | standard | Baseline, cases A and B |
| `fused_adaptive` | LiDAR + radar | weather-adaptive | Proposed method, cases C and D |
| `radar_only` | radar | – | Ablation |
| `fused_naive` | LiDAR + radar | equal | Ablation |
| `lidar_adaptive` | LiDAR | weather-adaptive | Ablation |

Fog levels: `0` clear, `1` = 100 m, `2` = 50 m, `3` = 30 m, `4` = 15 m visibility.

---

## 1. Install the software (once)

You need Ubuntu 22.04. If ROS 2 Humble is not installed yet, follow the official
instructions first: <https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html>
(install `ros-humble-desktop`).

Then install everything this package uses:

```bash
sudo apt update
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-robot-state-publisher ros-humble-teleop-twist-keyboard ros-humble-tf2-ros \
  ros-humble-rviz2 python3-colcon-common-extensions python3-numpy python3-yaml \
  python3-matplotlib python3-pytest
```

**Check**

```bash
source /opt/ros/humble/setup.bash
gazebo --version          # must print "Gazebo multi-robot simulator, version 11.x"
ros2 pkg prefix nav2_bringup
```

---

## 2. Build the package (once, and again after you change launch or config files)

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
unzip ~/Downloads/smart_wheelchair_fusion.zip        # creates ~/ros2_ws/src/smart_wheelchair_fusion
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select smart_wheelchair_fusion --symlink-install
source install/setup.bash
```

A `SetuptoolsDeprecationWarning` during the build is harmless.

So that every new terminal is ready, add these lines to the end of `~/.bashrc`:

```bash
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
source ~/ros2_ws/install/setup.bash
```

**Check**

```bash
ros2 pkg executables smart_wheelchair_fusion
```

must list `fog_lidar_node`, `radar_node`, `fusion_node`, `pedestrian_node` and
`evaluation_node`.

---

## 3. Test the algorithms without ROS (2 minutes)

This proves that the method itself works on your machine before Gazebo is involved.

```bash
cd ~/ros2_ws/src/smart_wheelchair_fusion
python3 -m pytest test -q
python3 scripts/offline_demo.py --modes lidar_only fused_adaptive --levels 0 2 4
```

**Check**: pytest reports `23 passed`. The demo prints one line per mode and fog
level. `lidar_only` must fall clearly from level 0 to level 4 (F1 from about
0.98 to about 0.5) while `fused_adaptive` stays above 0.9.

The offline demo replays the scene with a simple 2D ray caster along a fixed
route. It is a pre-check of the perception chain, **not** a substitute for the
Gazebo experiment: there is no physics and no navigation in it.

Optional picture of the resulting maps:

```bash
python3 scripts/offline_demo.py --modes lidar_only fused_adaptive --levels 0 4 --plot ~/grids.png
```

---

## 4. Step 1 – the simulation alone: world, wheelchair, clean sensors

Terminal 1:

```bash
ros2 launch smart_wheelchair_fusion sim.launch.py
```

Gazebo opens with the footpath and the wheelchair at the left end.

Terminal 2:

```bash
ros2 topic list
ros2 topic hz /lidar/scan_raw      # about 15 Hz   (Ctrl-C to stop)
ros2 topic hz /radar/scan_raw      # about 4 Hz
ros2 topic echo /odom --once
```

Drive by hand (keep this terminal focused; `i` forward, `j`/`l` turn, `k` stop):

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

**Check**: the chair moves in Gazebo, both scan topics have the rates above, and
when the chair comes within about 4.5 m of the doorway a pedestrian walks out.

What you are looking at:

* `/lidar/scan_raw` is the **clean** LiDAR scan: 721 beams over 240°, 0.05–25 m.
  Its `intensities` field carries the reflectivity of the surface that was hit.
* `/radar/scan_raw` is **not radar data yet**. Gazebo Classic has no radar
  sensor, so a second ray sensor at the radar position delivers the geometry
  from which the radar node builds radar detections.

Stop with Ctrl-C in terminal 1 before the next step, or leave it running and
start the nodes of steps 2 and 3 in new terminals.

---

## 5. Step 2 – the LiDAR fog node (degraded LiDAR)

With the simulation of step 1 running, in a new terminal:

```bash
ros2 run smart_wheelchair_fusion fog_lidar_node --ros-args -p use_sim_time:=true -p fog_level:=3
```

In another terminal:

```bash
ros2 topic hz /lidar/scan                  # about 15 Hz
ros2 topic echo /weather/fog_alpha --once  # data: 0.1 (approximately)
ros2 param set /fog_lidar_node fog_level 4 # change the fog while it runs
ros2 param set /fog_lidar_node fog_level 0
```

To see the effect, open RViz (`rviz2`), set *Fixed Frame* to `map`, and
add two *LaserScan* displays, one for `/lidar/scan_raw` and one for `/lidar/scan`
(give them different colours).

**Check**: at fog level 0 both scans are identical. At level 3 the far walls
disappear from `/lidar/scan` and a cloud of false points appears 1–3 m in
front of the chair. These are the fog echoes.

What the node does for every beam (file `core/fog_model.py`):

1. computes the echo power of the object from range, reflectivity and fog
   attenuation;
2. computes the echo power of the fog in front of the object;
3. reports the stronger one if it is above the detection threshold – the true
   range, a short false range, or nothing (`inf`).

---

## 6. Step 3 – the radar node

```bash
ros2 run smart_wheelchair_fusion radar_node --ros-args -p use_sim_time:=true
```

```bash
ros2 topic hz /radar/detections            # about 4 Hz
```

In RViz add a *PointCloud2* display for `/radar/detections` (style *Spheres*,
size 0.15 m).

**Check**: the radar points follow walls and obstacles but are coarser than the
LiDAR scan: they jump in steps, some obstacles are missed in single scans, and
now and then a point appears where there is nothing (false alarm) or behind an
object (ghost). Fog does not change them.

Stop both nodes (Ctrl-C) and the simulation before the next step.

---

## 7. Step 4 – fusion: all three custom nodes with RViz

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 nav:=false
```

This starts Gazebo, the fog node, the radar node, the fusion node, the
pedestrians, the evaluation node and RViz with a prepared configuration, but
not Nav2. Drive with the keyboard as in step 1 and watch the grid grow in RViz.

Repeat with the baseline to see the difference:

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 nav:=false mode:=lidar_only
```

**Check**

* `mode:=fused_adaptive`: walls and obstacles appear as dark cells, the area in
  front of the chair is free.
* `mode:=lidar_only` at fog level 3: obstacle cells appear around the chair
  where nothing is – the phantom obstacles caused by fog echoes.
* `ros2 topic hz /fused_grid_nav` shows about 5 Hz.

Useful while it runs:

```bash
ros2 param get /fusion_node mode
ros2 param set /fog_lidar_node fog_level 1     # the fusion node follows automatically
```

---

## 8. Step 5 – navigation: Nav2 drives on the fused grid

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=0 mode:=fused_adaptive
```

Wait until the terminal prints `Managed nodes are active` (10–20 s). Then in
RViz click **2D Goal Pose** in the toolbar, click on the path near its right
end (*x* ≈ 42 m, *y* ≈ 0) and drag to the right. The line that appears is the
planned path.

**Check**: the chair drives to the goal, passes the bench, the bollards, the
bicycle and the barrier, and slows down or stops for the pedestrians.

Now the experiment in miniature:

```bash
# baseline in fog: expect hesitation, stops or a refusal to plan
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 mode:=lidar_only
# proposed method in the same fog
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 mode:=fused_adaptive
```

If the baseline does not move in fog, that is the finding, not a fault: the
phantom obstacles block the planner.

---

## 9. Step 6 – one measured run

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 mode:=fused_adaptive \
  auto_goal:=true seed:=1
```

The evaluation node sends the goal itself as soon as Nav2 is ready, and stops
measuring when the goal is reached, the run is aborted or 240 s of simulated
time have passed.

**Check**: two files appear in `~/wheelchair_results/`:

* `summary.csv` – one line per run: outcome, time to goal, path length,
  collisions, smallest clearance, precision, recall, F1, …
* `<run id>_perception.csv` – map quality twice per second during the run.

---

## 10. Step 7 – the whole experiment

First a quick test with four runs (about 10 minutes):

```bash
LEVELS="0 3" SEEDS="1" bash ~/ros2_ws/src/smart_wheelchair_fusion/scripts/run_experiments.sh
```

Then the main experiment, cases A–D: 2 modes × 5 fog levels × 5 seeds = 50 runs
without windows. Plan about two hours; the script can be interrupted and
continues where it stopped.

```bash
bash ~/ros2_ws/src/smart_wheelchair_fusion/scripts/run_experiments.sh
```

With the three ablation modes (125 runs in total):

```bash
MODES="lidar_only lidar_adaptive radar_only fused_naive fused_adaptive" \
  bash ~/ros2_ws/src/smart_wheelchair_fusion/scripts/run_experiments.sh
```

Each run writes its terminal output to `~/wheelchair_results/<run id>.log`.

---

## 11. Step 8 – tables and figures for the results report

```bash
python3 ~/ros2_ws/src/smart_wheelchair_fusion/scripts/analyze_results.py \
  ~/wheelchair_results/summary.csv --out ~/wheelchair_results/report
```

The folder `report/` then contains:

| File | Content |
|---|---|
| `table_perception.md/.csv` | Precision, recall, F1, accuracy, first-detection range per mode and fog level (mean ± 95 % CI) |
| `table_navigation.md/.csv` | Success rate, collisions, time to goal, path length, SPL, clearance |
| `stats_baseline_vs_fusion.md` | LiDAR only against weather-adaptive fusion at each fog level, with exact permutation test |
| `summary.txt` | The main numbers in sentences |
| `fig_f1.png`, `fig_precision_recall.png`, `fig_first_detection.png`, `fig_false_block.png` | Perception figures |
| `fig_success.png`, `fig_time.png`, `fig_clearance.png` | Navigation figures |

These are the inputs of the results report and presentation of 16 December.

---

## 12. Parameters you may want to change

All parameters of the three nodes are in `config/perception.yaml`, each with a
comment that says where the value comes from. Lines marked `[assumption]` are
values that are chosen, not taken from a source – these are the ones to vary
in a sensitivity check.

| Parameter | File | Default | Meaning |
|---|---|---|---|
| `fog_level` | launch argument | 0 | 0–4 |
| `mode` | launch argument | `fused_adaptive` | see table in section 0 |
| `seed` | launch argument | 0 | sensor noise and pedestrian timing |
| `p_detect`, `false_alarms_per_scan`, `p_ghost` | `perception.yaml`, radar node | 0.9, 2.0, 0.05 | radar quality `[assumption]` |
| `lidar_gate_low`, `lidar_gate_high` | `perception.yaml`, fusion node | 1.5, 3.0 | echo-confidence gate |
| `decay_tau` | `perception.yaml`, fusion node | 15 s | how fast old evidence fades |
| `desired_linear_vel` | `nav2_params.yaml` | 1.0 m/s | driving speed |

After changing a YAML file run `colcon build` again (not needed if you built
with `--symlink-install`).

To change the scene, edit `config/scenario_campus_footpath.yaml` and regenerate
the world files:

```bash
python3 ~/ros2_ws/src/smart_wheelchair_fusion/scripts/generate_world.py
```

---

## 13. Troubleshooting

| Symptom | What to do |
|---|---|
| Gazebo window stays black or closes at once | `source /usr/share/gazebo/setup.sh`, then try again. On a virtual machine also `export LIBGL_ALWAYS_SOFTWARE=1`. The experiment itself does not need the window: add `gui:=false`. |
| `[gzserver-1] process has died` / "Address already in use" | A previous Gazebo is still running: `pkill -9 gzserver; pkill -9 gzclient`, then launch again. |
| The wheelchair does not appear | Look for `spawn_entity` in the terminal output. Check `ros2 topic echo /robot_description --once`. |
| `/lidar/scan_raw` exists but `/lidar/scan` does not | The fog node is not running, or it was started without `use_sim_time:=true`. |
| RViz shows nothing | *Fixed Frame* must be `map`. Wait a few seconds for the transforms. |
| TF warnings "extrapolation into the future" in the first seconds | Normal while everything starts. If they continue, the computer is too slow: use `gui:=false`. |
| Nav2 never prints "Managed nodes are active" | Scroll up to the first line marked `[ERROR]` and send it. Check `ros2 lifecycle get /bt_navigator`. |
| The chair does not start after a goal | The goal must lie on the path (free cells). In `lidar_only` at fog level 2 and above a refusal is the expected result. |
| The simulation runs much slower than real time | Close the Gazebo window (`gui:=false`) and RViz (`rviz:=false`). Results are measured in simulated time, so they do not depend on the speed of your computer. |
| `ModuleNotFoundError: numpy` or `yaml` | `sudo apt install python3-numpy python3-yaml` |
| A batch run leaves no line in `summary.csv` | Read `~/wheelchair_results/<run id>.log`; the first error in it is the cause. |

When you ask for help, send: the command you ran, the first error block from
the terminal, and the output of `ros2 topic list` and `ros2 node list`.

---

## 14. What to save for the report of 2 December

* Screenshot of Gazebo with the footpath and the wheelchair (step 1).
* RViz: clean scan and degraded scan in one picture at fog level 3 (step 2).
* RViz: radar detections over the scene (step 3).
* RViz: fused grid for `lidar_only` and for `fused_adaptive` at fog level 3 (step 4).
* RViz: planned path with costmap during a Nav2 run (step 5).
* The output of `python3 -m pytest test -q` and of `ros2 topic hz` for the main topics.
* `rqt_graph` for the node graph: `ros2 run rqt_graph rqt_graph`.

---

## 15. Glossary for ROS beginners

* **Node** – one running program, e.g. `fusion_node`.
* **Topic** – a named data stream between nodes, e.g. `/lidar/scan`.
  `ros2 topic list`, `ros2 topic echo <topic>`, `ros2 topic hz <topic>`.
* **Launch file** – starts several nodes with their parameters: `ros2 launch <package> <file>`.
* **Parameter** – a setting of a node: `ros2 param list`, `ros2 param get/set`.
* **TF** – the tree of coordinate frames (`map` → `odom` → `base_footprint` →
  `base_link` → `lidar_link`, `radar_link`).
* **use_sim_time** – nodes take the time from the simulator instead of the PC clock.
  All nodes of this package must run with `use_sim_time:=true`; the launch files do this.
* **Costmap** – the grid on which Nav2 plans; here it is filled from `/fused_grid_nav` only.

# Simulation

A powered wheelchair drives 40 m along a campus footpath in fog, past a bench, bollards and crossing
pedestrians. It builds several obstacle maps from the same sensor data at the same time. Nav2 drives on one of
them, and all of them are compared with the true scene.

![The test course in Gazebo: a footpath between walls and hedges with a bench, a bin, bollards, two pedestrians and the wheelchair at the start](images/gazebo_course.png)

*The test course in Gazebo. The wheelchair starts at the lower left. The red and the yellow cylinder are pedestrians who
cross the path, the dark one is a person who stands still. Gazebo shows no fog, because the fog is added to the LiDAR
data afterwards ([how it works](#7-how-it-works)).*

| Folder | Content |
|---|---|
| [`smart_wheelchair_fusion/`](smart_wheelchair_fusion/) | The ROS 2 package: scene, sensor models, fusion, navigation, evaluation, scripts, tests |
| [`results/`](results/) | Raw data of the 50 runs, tables, figures and a notebook that rebuilds them |
| [`conda/`](conda/) | Exact package versions for installing without Ubuntu 24.04 |
| [`images/`](images/) | Pictures for these pages |

**Contents:** [1 Install](#1-install) · [2 Build](#2-build) · [3 Check](#3-check-the-installation) ·
[4 Live demo](#4-live-demo) · [5 Experiment](#5-run-the-experiment) · [6 Analysis](#6-analyse-the-results) ·
[7 How it works](#7-how-it-works) · [8 Assumptions](#8-assumptions) · [9 Troubleshooting](#9-troubleshooting)

> **Only want to check our numbers?** You do not need ROS or Gazebo for that. Go to
> [Analysis](#6-analyse-the-results): one command rebuilds every table and figure from the raw data.

## 1 Install

You need ROS 2 Jazzy, Gazebo Harmonic, Nav2 and a few Python libraries. Choose **one** of the two ways.

### Option A: Ubuntu 24.04 (what we used)

1. Install ROS 2 Jazzy with the
   [official instructions](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
   (package `ros-jazzy-desktop`).
2. Install the rest:

   ```bash
   sudo apt update
   sudo apt install -y ros-jazzy-ros-gz ros-jazzy-navigation2 ros-jazzy-robot-state-publisher \
     ros-jazzy-teleop-twist-keyboard ros-jazzy-rviz2 python3-colcon-common-extensions \
     python3-numpy python3-scipy python3-yaml python3-matplotlib python3-pytest
   ```

3. Load ROS 2 in every new terminal:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

### Option B: any 64-bit Linux, without root rights

The file [`conda/conda-linux-64.txt`](conda/conda-linux-64.txt) lists the exact version of every package. It
installs ROS 2 Jazzy, Nav2 and Gazebo Harmonic into one folder (1.3 GB download, 7 GB on disk).

1. Install [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).
2. Create the environment (download the file from this folder, or clone the repository first, see
   [Build](#2-build)):

   ```bash
   micromamba create -n wheelchair -f conda-linux-64.txt
   ```

3. Load it in every new terminal:

   ```bash
   micromamba activate wheelchair
   ```

## 2 Build

```bash
mkdir -p ~/smart_wheelchair_ws/src
cd ~/smart_wheelchair_ws/src
git clone --depth 1 https://github.com/manojpurama7/Simulation-of-Sensor-Fusion-For-Smart-Wheel-Chair-in-Adverse-Weather-Conditions.git case_study
cd ~/smart_wheelchair_ws
colcon build
source install/setup.bash
```

Run the last line in every new terminal, after loading ROS 2.

## 3 Check the installation

All commands from here on are run in the package folder:

```bash
cd ~/smart_wheelchair_ws/src/case_study/Simulation/smart_wheelchair_fusion
```

**The algorithms, without Gazebo** (15 seconds):

```bash
python3 -m pytest test -q
```

Expected: `46 passed`.

**The whole system, without windows** (about 2 minutes):

```bash
ros2 launch smart_wheelchair_fusion experiment.launch.py fog_level:=3 seed:=1 log_dir:=~/wheelchair_test
```

Expected near the end, with slightly different numbers:

```
run finished: success; time 48.0 s, path 40.1 m, collisions 0, min gap 0.48 m; ...
```

On a computer without a display (server, SSH), add `headless_rendering:=true`.

## 4 Live demo

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 seed:=1 auto_goal:=true
```

Gazebo and RViz open, and the wheelchair starts after 10 to 20 seconds. In RViz you see two maps that are built
from the same sensor data:

![RViz during a drive in fog: the LiDAR-only map above with false obstacles, the fusion map below](images/rviz_live_demo.png)

- **Bottom:** the map Nav2 drives on, with the LiDAR points in fog (cyan), the radar detections (orange) and the
  planned path (green line).
- **Top:** the LiDAR-only map, for comparison. In fog it fills with false obstacles.
- **Green boxes:** the real obstacles.
- **Text:** true and estimated visibility, and the live quality of both maps. It turns red when a false obstacle
  blocks the way.

**Let the fog come in while it drives.** Start with `fog_level:=0`, then in a second terminal:

```bash
ros2 param set /fog_lidar_node fog_level 4
```

**Let the baseline drive.** The wheelchair sees the false obstacles and does not get through:

```bash
ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 seed:=1 auto_goal:=true mode:=lidar_only
```

| Argument | Values | Default |
|---|---|---|
| `fog_level` | `0` clear air, `1` 100 m, `2` 50 m, `3` 30 m, `4` 15 m visibility | `0` |
| `mode` | The map Nav2 drives on: `fused_adaptive`, `lidar_only`, `lidar_adaptive`, `radar_only`, `fused_naive`, `fused_adaptive@fog_estimated` | `fused_adaptive` |
| `auto_goal` | `true`: drive to the goal by itself; `false`: set a goal in RViz with *2D Goal Pose* | `false` |
| `seed` | Random numbers for sensor noise and pedestrians | `0` |
| `gui`, `rviz` | Show the Gazebo or RViz window | `true` |
| `display_maps` | Maps shown above the driving map, e.g. `fused_naive,radar_only` | `auto` |

`ros2 launch smart_wheelchair_fusion bringup.launch.py --show-args` lists all arguments.

## 5 Run the experiment

> **Close other ROS 2 and Gazebo projects first.** Between the runs the script stops every Gazebo and Nav2
> process on the computer.

```bash
bash scripts/run_experiments.sh
```

This repeats our experiment: 2 driving maps × 5 fog levels × 5 seeds = 50 runs, without windows and without any
input. It took about one hour on our PC. The results go to `~/wheelchair_results`. Finished runs are skipped, so
you can stop the script and start it again later.

| Variant | Command |
|---|---|
| Quick test, 4 runs | `LEVELS="0 4" SEEDS="1" bash scripts/run_experiments.sh` |
| Fewer repetitions, 30 runs | `SEEDS="1 2 3" bash scripts/run_experiments.sh` |
| Another driving map | `MODES="lidar_adaptive" bash scripts/run_experiments.sh` |

Your numbers will be close to ours but not identical. The seed fixes the fog, the radar noise and the pedestrians,
but Gazebo adds its own LiDAR noise, and the timing between the ROS nodes differs a little from run to run.

## 6 Analyse the results

This step needs only Python with numpy and matplotlib. For your own runs:

```bash
python3 scripts/analyze_results.py ~/wheelchair_results/summary.csv --out ~/wheelchair_results/report
```

For **our** 50 runs, from the raw data in this repository:

```bash
python3 scripts/analyze_results.py ../results/summary.csv --out my_report
```

This writes the tables, the figures, the statistical tests and the verdicts on the four hypotheses. They are the
same files as in [`results/report/`](results/report/). What each file and each measure means is explained in
[`results/README.md`](results/README.md).

Pictures of a single moment (clean scan, scan in fog, both maps), while the live demo is running:

```bash
python3 scripts/snapshot_figure.py --out ~/wheelchair_snapshots
```

## 7 How it works

```mermaid
flowchart LR
    GZ["Gazebo Harmonic<br/>footpath, wheelchair,<br/>pedestrians"]
    FOG["fog_lidar_node<br/>adds fog to the LiDAR"]
    RAD["radar_node<br/>makes radar detections"]
    FUS["fusion_node<br/>builds 9 maps and<br/>estimates the fog"]
    GOV["speed_governor_node<br/>slows down near people"]
    NAV["Nav2<br/>plans and drives"]
    EVA["evaluation_node<br/>compares all maps<br/>with the true scene"]
    CSV[("summary.csv<br/>maps.csv")]
    GZ -- clean scan --> FOG
    GZ -- clean scan --> RAD
    FOG -- scan in fog --> FUS
    RAD -- detections --> FUS
    FUS -- driving map --> NAV
    FUS -- driving map --> GOV
    GOV -- speed limit --> NAV
    NAV -- speed command --> GZ
    FUS -- all maps --> EVA
    GZ -- true positions --> EVA
    EVA --> CSV
```

**The fusion.** Each map is a grid of 10 cm cells. Each cell stores how likely it is occupied, as log-odds `L`.
Every LiDAR and radar reading adds its evidence `l` to the cells it touches:

```
L_new = clamp(L_old + w · l)
```

In clear air both sensors have the weight `w = 1`. In fog our method lowers the weight of the LiDAR:

- **An echo as weak as the fog's own echo is not believed.** Below 1.5 times the expected fog echo it counts as
  fog, above 3 times as an object, with a gradual change in between.
- **Far readings count less:** `w = exp(−2·α·r)` is the share of the light that survives the way through the fog and
  back (`α` fog density, `r` distance).
- **No echo proves little.** A beam without an echo clears cells only as far as the LiDAR can still see in this fog.

The radar keeps the weight 1, because fog hardly affects it at these distances.

**The nine maps.** They use the same sensor data and differ only in what they do with it:

| Map | LiDAR | Radar | Weather weights | Purpose |
|---|:-:|:-:|:-:|---|
| `lidar_only` | ✓ | – | – | Baseline, drives the wheelchair in half of the runs |
| `fused_adaptive` | ✓ | ✓ | ✓ | Our method, drives the wheelchair in the other half |
| `lidar_adaptive` | ✓ | – | ✓ | Is the radar needed? |
| `fused_naive` | ✓ | ✓ | – | Are the weights needed? |
| `radar_only` | – | ✓ | – | Is the LiDAR needed? |
| `fused_adaptive@fog_estimated` | ✓ | ✓ | ✓ | The wheelchair estimates the fog density itself |
| `fused_adaptive@alpha_x0.5` | ✓ | ✓ | ✓ | The assumed fog density is half the true value |
| `fused_adaptive@alpha_x2` | ✓ | ✓ | ✓ | The assumed fog density is twice the true value |
| `fused_adaptive@radar_pessimistic` | ✓ | ✓ | ✓ | A clearly worse radar |

**Fog levels.** The density `α` and the visibility belong together: visibility = ln(20) / α.

| Level | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Visibility | clear | 100 m | 50 m | 30 m | 15 m |
| `α` [1/m] | 0 | 0.03 | 0.06 | 0.10 | 0.20 |

Where to find each part in the code: [`smart_wheelchair_fusion/README.md`](smart_wheelchair_fusion/README.md).

## 8 Assumptions

- The position of the wheelchair is exact (taken from Gazebo). The study is about seeing obstacles in fog, not about
  localisation.
- Gazebo has no fog for laser scanners and no radar sensor. Both are models on top of clean Gazebo scans. Values that
  no data sheet or paper gives are marked `[assumption]` in
  [`perception.yaml`](smart_wheelchair_fusion/config/perception.yaml).
- Fog does not affect the radar model.
- The wheelchair knows the paved area and the fixed objects of the campus, like a floor plan. It slows down for
  anything on the path that is not on this plan. It never uses the true position of the pedestrians.
- If the way is blocked, the wheelchair waits. It does not turn on the spot or reverse to get free.
- All sensors are 2D: kerbs and overhanging objects are not part of the study.

**Known issue.** In one clear-air run (`lidar_only_fog0_seed2`) all nine maps lost quality together (F1 about 0.88), and
in some early live runs walls appeared slightly rotated after the wheelchair had turned on the spot. We suspect the time
difference between a scan and the position used for it (`lookup_pose_2d` in
[`ros_utils.py`](smart_wheelchair_fusion/smart_wheelchair_fusion/ros_utils.py)). It is still open. The algorithms in this
repository are exactly the ones that produced the published results.

## 9 Troubleshooting

| Problem | What to do |
|---|---|
| `colcon build --symlink-install` stops with *option --editable not recognized* | Newer Python setuptools do not support it. Use plain `colcon build`. |
| `ros2 launch` does not find the package | `source ~/smart_wheelchair_ws/install/setup.bash` in this terminal |
| *No module named 'rclpy'* or *'yaml'* | Another Python is active, for example Anaconda: `conda deactivate`, then load ROS 2 again |
| *Duplicate package names not supported* | There are two copies of the package in the workspace. Keep only one. |
| The Gazebo or RViz window is black or crashes | On Ubuntu 24.04 choose *Ubuntu on Xorg* at the login screen and check the graphics driver. The simulation also runs with `gui:=false`. |
| No scan on `/lidar/scan_raw` when `gui:=false` | Add `headless_rendering:=true` |
| The wheelchair is not at the start after a restart | A Gazebo from the last start is still running: `pkill -9 -f "gz sim"`, then start again |
| Nav2 prints *Failed to create plan* or *detected collision ahead* with `mode:=lidar_only` in fog | No error: this is the result. The false obstacles block the way. |
| The simulation runs slowly | It hardly changes the results, because all nodes use the simulated time. `gui:=false` and `rviz:=false` help most. |
| `ros2 param set` answers *Node not found* | `ros2 daemon stop`, then try again |
| Other ROS computers in the network interfere | `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` in every terminal |

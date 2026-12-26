# smart_wheelchair_fusion

ROS 2 Jazzy package of the simulation. How to install and run it: [`../README.md`](../README.md).
This page shows where to find what in the code.

The mathematics is separated from ROS. Everything in `smart_wheelchair_fusion/core/` is plain Python with NumPy, so it
can be tested without ROS and Gazebo. The nodes only receive messages, call the core code and publish the result.

## Where to find what

| Topic | File | Look for |
|---|---|---|
| **Sensor fusion** | [`core/grid.py`](smart_wheelchair_fusion/core/grid.py) | `LogOddsGrid.update_lidar`, `update_radar`: both sensors add their evidence to the same grid |
| Weather weights | [`core/grid.py`](smart_wheelchair_fusion/core/grid.py) | `echo_confidence`, and the block `if adaptive and alpha > 0.0` |
| Fog model of the LiDAR | [`core/fog_model.py`](smart_wheelchair_fusion/core/fog_model.py) | `FogLidarModel.apply`: object echo, fog echo or lost beam |
| Radar model | [`core/radar_model.py`](smart_wheelchair_fusion/core/radar_model.py) | `simulate_radar`: coarse cells, misses, false alarms, ghosts |
| Fog density estimated by the wheelchair | [`core/fog_estimator.py`](smart_wheelchair_fusion/core/fog_estimator.py) | `FogDensityEstimator.update` |
| Nine maps from the same data | [`core/mapbank.py`](smart_wheelchair_fusion/core/mapbank.py) | `MapBank.update_lidar`, `EXPERIMENT_MAPS` |
| Precision, recall, F1, map error | [`core/metrics.py`](smart_wheelchair_fusion/core/metrics.py) | `Counts`, `score_prepared`, `map_error` |
| Slowing down near people | [`core/speed_governor.py`](smart_wheelchair_fusion/core/speed_governor.py) | `speed_percent`, `SpeedGovernor` |
| Scene: walls, furniture, pedestrians, route | [`config/scenario_campus_footpath.yaml`](config/scenario_campus_footpath.yaml) | Gazebo world, true map and paved area are all made from this file |
| All sensor and fusion values, with sources | [`config/perception.yaml`](config/perception.yaml) | |
| Navigation settings | [`config/nav2_params.yaml`](config/nav2_params.yaml) | |
| Statistics and verdicts on the hypotheses | [`scripts/analyze_results.py`](scripts/analyze_results.py) | `sign_flip_test`, `fisher_exact`, `hypothesis_table` |

## Nodes

| Node | Input | Output |
|---|---|---|
| `fog_lidar_node` | `/lidar/scan_raw` (clean scan from Gazebo) | `/lidar/scan`, `/weather/fog_alpha` |
| `radar_node` | `/radar/scan_raw` (clean scan from the position of the radar) | `/radar/detections` |
| `fusion_node` | `/lidar/scan`, `/radar/detections`, TF | `/fused_grid_nav` (the map Nav2 drives on), `/maps/<name>/grid_nav` (every map), `/weather/fog_estimate`, `/keepout_mask` |
| `speed_governor_node` | `/fused_grid_nav`, `/odom` | `/speed_limit` |
| `pedestrian_node` | `/odom`, pedestrian positions | `/<pedestrian>/cmd_vel` |
| `evaluation_node` | every map, true positions, fog, timing | `summary.csv`, `maps.csv`, live numbers for RViz |

## Launch files

| File | Starts |
|---|---|
| `bringup.launch.py` | Everything with windows: the live demo |
| `experiment.launch.py` | One run without windows, with automatic goal and stop |
| `sim.launch.py`, `perception.launch.py`, `navigation.launch.py` | The three parts one by one |

## Scripts

| Script | Purpose | Needs ROS |
|---|---|:-:|
| `run_experiments.sh` | All runs of the experiment, one after the other | yes |
| `analyze_results.py` | Tables, figures, statistics and hypotheses from the CSV files | no |
| `snapshot_figure.py` | Pictures of one moment: clean scan, scan in fog, two maps | yes |
| `offline_demo.py` | The same comparison in a simple 2D replay without Gazebo | no |
| `benchmark.py` | Computing time of every step on your computer | no |
| `generate_world.py` | Writes the Gazebo world file from the scene file | no |

`python3 scripts/<name>.py --help` shows the options of each Python script.

## Change the scene

Edit `config/scenario_campus_footpath.yaml`, run `colcon build` again and start the simulation. The world, the true map
and the paved area are rebuilt from this file at every start, so they always match.

## Tests

```bash
python3 -m pytest test -q
```

46 tests check the sensor models, the fusion, the fog estimate, the metrics, the speed rule and the generated Gazebo
world, all without ROS.

#!/usr/bin/env python3
"""Measure how long each step of the perception pipeline takes on this computer.

No ROS and no Gazebo needed.  The script builds one realistic LiDAR scan and one
radar scan from the campus-footpath scenario and times every processing step:

    python3 scripts/benchmark.py                 # fog level 3, 200 repetitions
    python3 scripts/benchmark.py --level 4 --repeat 500 --md timing.md

It reports the median and the 95th percentile per call and compares them with
the time budget of the step (one LiDAR scan every 1/15 s, one radar scan every
1/4 s, one grid message every 1/5 s).  The last line adds everything up to the
processor load of the perception nodes on one core for ONE map; the fusion node
keeps one grid per map (5 by default, 9 in the experiment), so multiply the
grid-update rows by the number of maps.  The real per-map times of a Gazebo run
are in maps.csv (lidar_ms_mean, radar_ms_mean) and summary.csv (fusion_scan_ms_mean).

The numbers depend on the computer.  ROS message handling is not included, so the
real nodes need a little more.
"""
import argparse
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from smart_wheelchair_fusion.core.fog_estimator import FogDensityEstimator  # noqa: E402
from smart_wheelchair_fusion.core.pipeline import PerceptionPipeline, SensorSetup  # noqa: E402
from smart_wheelchair_fusion.core.radar_model import simulate_radar  # noqa: E402
from smart_wheelchair_fusion.core.scenario import load_scenario  # noqa: E402
from smart_wheelchair_fusion.core.sim2d import OfflineWorld, sensor_pose  # noqa: E402


def timed(function, repeat: int) -> np.ndarray:
    """Call ``function`` ``repeat`` times and return the durations in milliseconds."""
    function()  # warm-up
    out = np.empty(repeat)
    for k in range(repeat):
        start = time.perf_counter()
        function()
        out[k] = (time.perf_counter() - start) * 1e3
    return out


def main() -> None:
    root = os.path.dirname(HERE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default=os.path.join(root, "config", "scenario_campus_footpath.yaml"))
    parser.add_argument("--level", type=int, default=3, choices=[0, 1, 2, 3, 4], help="fog level")
    parser.add_argument("--repeat", type=int, default=200, help="calls per step")
    parser.add_argument("--pose", type=float, nargs=3, default=[13.2, -0.1, 0.0], metavar=("X", "Y", "YAW"),
                        help="pose of the wheelchair in the scene")
    parser.add_argument("--md", default="", help="also write the table to this Markdown file")
    args = parser.parse_args()

    scenario = load_scenario(args.scenario)
    setup = SensorSetup()
    pipe = PerceptionPipeline(scenario, "fused_adaptive", args.level, seed=1)
    world = OfflineWorld(scenario, np.random.default_rng(1))
    x, y, yaw = args.pose

    lx, ly, lyaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
    lidar_angles = setup.lidar_angles()
    clean, refl = world.scan(lx, ly, lyaw, lidar_angles, pipe.fog.p.range_max)
    ranges, intensity, _ = pipe.fog.apply(clean, refl, pipe.rng)

    rx, ry, ryaw = sensor_pose(x, y, yaw, setup.radar_offset_x)
    radar_angles = setup.radar_raw_angles(pipe.radar_params.fov_deg)
    raw, _ = world.scan(rx, ry, ryaw, radar_angles, pipe.radar_params.range_max)
    detections = simulate_radar(radar_angles, raw, pipe.radar_params, pipe.rng)
    grid = pipe.grid
    estimator = FogDensityEstimator()

    def lidar_update(adaptive: bool):
        grid.update_lidar(lx, ly, lyaw, lidar_angles, ranges, pipe.lidar_ism, alpha=pipe.alpha_est,
                          adaptive=adaptive, clear_range=pipe.clear_range, intensities=intensity,
                          fog_echo_level=pipe.fog_echo_level)

    def publish():
        grid.decay(0.2, pipe.decay_tau)
        grid.as_probability_int8()
        grid.as_trinary_int8()

    lidar_period = 1e3 / setup.lidar_rate
    radar_period = 1e3 / setup.radar_rate
    publish_period = 1e3 / 5.0
    steps = [
        ("fog_lidar_node", f"Fog model, {lidar_angles.size} beams", lidar_period, setup.lidar_rate,
         lambda: pipe.fog.apply(clean, refl, pipe.rng)),
        ("fusion_node", "Fog-density estimator, one scan", lidar_period, setup.lidar_rate,
         lambda: estimator.update(ranges, intensity, 1.0 / setup.lidar_rate)),
        ("fusion_node", "LiDAR grid update, standard model", lidar_period, 0.0,
         lambda: lidar_update(False)),
        ("fusion_node", "LiDAR grid update, weather-adaptive", lidar_period, setup.lidar_rate,
         lambda: lidar_update(True)),
        ("radar_node", f"Radar model, {radar_angles.size} rays in", radar_period, setup.radar_rate,
         lambda: simulate_radar(radar_angles, raw, pipe.radar_params, pipe.rng)),
        ("fusion_node", f"Radar grid update, {len(detections)} detections", radar_period, setup.radar_rate,
         lambda: grid.update_radar(rx, ry, ryaw, detections.ranges, detections.azimuths, pipe.radar_ism)),
        ("fusion_node", "Decay and two grid messages", publish_period, 5.0, publish),
    ]

    header = ["Node", "Step", "Median [ms]", "95th percentile [ms]", "Budget [ms]", "Share of budget [%]"]
    lines, load = [], 0.0
    for node, name, budget, rate, function in steps:
        t = timed(function, args.repeat)
        median, high = float(np.median(t)), float(np.percentile(t, 95))
        load += median * rate  # milliseconds of computing per second of operation
        lines.append([node, name, f"{median:.2f}", f"{high:.2f}", f"{budget:.1f}", f"{100.0 * high / budget:.1f}"])

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            cpu = next((line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")), "")
    except OSError:
        cpu = ""
    machine = (f"{cpu or platform.processor() or platform.machine()}, Python {platform.python_version()}, "
               f"NumPy {np.__version__}")
    summary = (f"Fog level {args.level}, grid {grid.nx} x {grid.ny} cells, {args.repeat} calls per step. "
               f"All steps at their rates need {load:.0f} ms of computing per second "
               f"= {load / 10.0:.1f} % of one core.")

    widths = [max(len(row[k]) for row in [header] + lines) for k in range(len(header))]
    for row in [header] + lines:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    print(summary)
    print("Computer:", machine)

    if args.md:
        with open(os.path.expanduser(args.md), "w", encoding="utf-8") as handle:
            handle.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
            for row in lines:
                handle.write("| " + " | ".join(row) + " |\n")
            handle.write(f"\n{summary}\n\nComputer: {machine}\n")
        print("wrote", args.md)


if __name__ == "__main__":
    main()

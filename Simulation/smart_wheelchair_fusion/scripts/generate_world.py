#!/usr/bin/env python3
"""Write the Gazebo Harmonic world (SDF) from the scenario YAML.

    python3 scripts/generate_world.py                  # from the package folder
    python3 scripts/generate_world.py --scenario config/my_scene.yaml --out worlds

sim.launch.py builds the world from the scenario file on every start, so this
script is only needed to look at the world without ROS:

    gz sim worlds/campus_footpath.sdf

There is one world for all fog levels: fog is added to the LiDAR by
fog_lidar_node, not by the renderer.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # allows running from the source tree

from smart_wheelchair_fusion.core.scenario import load_scenario  # noqa: E402
from smart_wheelchair_fusion.core.world_gen import build_world  # noqa: E402


def main() -> None:
    root = os.path.dirname(HERE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default=os.path.join(root, "config", "scenario_campus_footpath.yaml"))
    parser.add_argument("--out", default=os.path.join(root, "worlds"))
    args = parser.parse_args()
    scenario = load_scenario(args.scenario)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{scenario.name}.sdf")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(build_world(scenario))
    print("wrote", path)


if __name__ == "__main__":
    main()

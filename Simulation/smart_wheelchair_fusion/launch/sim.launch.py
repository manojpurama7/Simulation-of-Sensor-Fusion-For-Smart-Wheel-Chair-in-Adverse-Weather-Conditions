"""Step 1 - Gazebo Harmonic: campus footpath, wheelchair, pedestrians and the ROS 2 bridge.

    ros2 launch smart_wheelchair_fusion sim.launch.py
    ros2 launch smart_wheelchair_fusion sim.launch.py gui:=false seed:=3

Starts
    gz sim                 Gazebo Harmonic with the world built from the scenario file
    robot_state_publisher  the URDF and the fixed frames of the wheelchair
    create                 spawns the wheelchair (ros_gz_sim)
    parameter_bridge       Gazebo <-> ROS 2 topics, see below
    map_to_odom            static transform map -> odom (ideal localisation)
    pedestrian_node        lets the pedestrians cross when the wheelchair comes close

Bridged topics (Gazebo -> ROS 2 unless marked)
    /clock, /odom (true pose), /tf (odom -> base_footprint), /joint_states,
    /lidar/scan_raw, /radar/scan_raw, /<pedestrian>/odom,
    /cmd_vel and /<pedestrian>/cmd_vel (ROS 2 -> Gazebo)

Check in a second terminal:
    ros2 topic hz /lidar/scan_raw      # about 15 Hz
    ros2 topic hz /radar/scan_raw      # about 4 Hz
    ros2 topic echo /odom --once       # position x close to 2.0
"""
import os
import signal
import subprocess
import time

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from smart_wheelchair_fusion.core.scenario import load_scenario
from smart_wheelchair_fusion.core.world_gen import build_world
from smart_wheelchair_fusion.launch_helpers import as_bool, bridge_entries, write_temp

PKG = "smart_wheelchair_fusion"


def stop_old_gazebo():
    """Kill a Gazebo left over from an earlier launch (Ctrl-C does not always stop its server).

    Otherwise the new launch talks to the old simulation: the bridge reports the old
    wheelchair (wherever it ended up) and the new one is never spawned.
    """
    try:
        found = subprocess.run(["pgrep", "-f", "gz sim"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = [int(p) for p in found.split() if p.isdigit() and int(p) != os.getpid()]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    if pids:
        time.sleep(1.0)
    return pids


def launch_setup(context, *args, **kwargs):
    share = get_package_share_directory(PKG)

    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    notes = []
    if as_bool(arg("stop_old_gazebo")):
        stopped = stop_old_gazebo()
        if stopped:
            notes.append(LogInfo(msg=f"[sim] stopped a Gazebo left over from an earlier launch (pid {stopped})"))
    scenario = load_scenario(arg("scenario_file"))
    world = arg("world")
    if not world:  # always build the world from the scenario, so both can never disagree
        world = write_temp(build_world(scenario), f"{scenario.name}_", ".sdf")
    gz_args = f"-r -v {arg('gz_verbosity')}"
    if not as_bool(arg("gui")):
        gz_args += " -s"
        if as_bool(arg("headless_rendering")):
            gz_args += " --headless-rendering"
    gz_args += f" {world}"

    with open(os.path.join(share, "urdf", "wheelchair.urdf"), "r", encoding="utf-8") as handle:
        robot_description = handle.read()
    bridge_file = write_temp(yaml.safe_dump(bridge_entries([p.id for p in scenario.pedestrians]),
                                            sort_keys=False), "gz_bridge_", ".yaml")
    x = arg("x") or str(scenario.start[0])
    y = arg("y") or str(scenario.start[1])
    yaw = arg("yaw") or str(scenario.start[2])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items())

    state_publisher = Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="screen",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}])

    # without -world the spawner waits until Gazebo is up and uses its (only) world
    spawn = Node(
        package="ros_gz_sim", executable="create", output="screen",
        arguments=["-topic", "robot_description", "-name", "wheelchair",
                   "-x", x, "-y", y, "-z", "0.02", "-Y", yaw])

    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge", output="screen",
        parameters=[{"config_file": bridge_file}])

    # Localisation is ideal: the pose comes from the simulator, so map == odom.
    map_to_odom = Node(
        package="tf2_ros", executable="static_transform_publisher", name="map_to_odom", output="log",
        arguments=["--x", "0", "--y", "0", "--z", "0", "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "map", "--child-frame-id", "odom"],
        parameters=[{"use_sim_time": True}])

    pedestrians = Node(
        package=PKG, executable="pedestrian_node", output="screen",
        parameters=[{"scenario_file": arg("scenario_file"), "use_sim_time": True,
                     "seed": int(arg("seed")), "enabled": as_bool(arg("pedestrians"))}])

    return notes + [LogInfo(msg=f"[sim] world file: {world}"), gazebo, state_publisher, spawn, bridge,
                    map_to_odom, pedestrians]


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription([
        # Gazebo's and RViz's windows need X11 mode on Ubuntu 24.04 (Wayland session)
        SetEnvironmentVariable("QT_QPA_PLATFORM", "xcb"),
        DeclareLaunchArgument("gui", default_value="true", description="show the Gazebo window"),
        DeclareLaunchArgument("headless_rendering", default_value="false",
                              description="only with gui:=false on a machine without a display"),
        DeclareLaunchArgument("gz_verbosity", default_value="2", description="Gazebo log level 0..4"),
        DeclareLaunchArgument("world", default_value="",
                              description="custom .sdf world (default: built from the scenario file)"),
        DeclareLaunchArgument("scenario_file",
                              default_value=os.path.join(share, "config", "scenario_campus_footpath.yaml")),
        DeclareLaunchArgument("seed", default_value="0", description="randomises the pedestrians"),
        DeclareLaunchArgument("pedestrians", default_value="true", description="let the pedestrians walk"),
        DeclareLaunchArgument("stop_old_gazebo", default_value="true",
                              description="first stop a Gazebo that is still running from an earlier launch"),
        DeclareLaunchArgument("x", default_value="", description="spawn pose (default: scenario start)"),
        DeclareLaunchArgument("y", default_value=""),
        DeclareLaunchArgument("yaw", default_value=""),
        OpaqueFunction(function=launch_setup),
    ])

"""Step 2 - the perception nodes (run next to sim.launch.py).

    ros2 launch smart_wheelchair_fusion perception.launch.py fog_level:=3
    ros2 launch smart_wheelchair_fusion perception.launch.py fog_level:=3 maps:=experiment

    fog_lidar_node          /lidar/scan_raw -> /lidar/scan (fog), /weather/fog_alpha (true fog)
    radar_node              /radar/scan_raw -> /radar/detections, /radar/scan
    radar_node_pessimistic  only if a map uses the pessimistic radar (sensitivity check)
    fusion_node             all of the above -> one occupancy grid per map:
                            /fused_grid, /fused_grid_nav (the map Nav2 drives on, argument mode),
                            /maps/<map>/grid_nav, /display/<map>, /weather/fog_estimate, /fusion/timing,
                            and once /keepout_mask (off the paved footpath = obstacle for Nav2)

Arguments
    fog_level      0..4 (alpha = 0, 0.03, 0.06, 0.10, 0.20 1/m; visibility clear, 100, 50, 30, 15 m)
    mode           the map Nav2 drives on                              (default fused_adaptive)
    maps           default | experiment | comma-separated map names     (default: default)
                   default    = fused_adaptive, lidar_only, lidar_adaptive, radar_only, fused_naive
                   experiment = default + fused_adaptive@fog_estimated, @alpha_x0.5, @alpha_x2,
                                @radar_pessimistic
    display_maps   maps shown next to the main map in RViz: auto | none | list   (default auto)
    estimate_fog   run the fog-density estimator                       (default true)
    seed           seed of the sensor noise                            (default 0)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from smart_wheelchair_fusion.launch_helpers import (as_bool, load_yaml, needs_pessimistic_radar,
                                                    resolve_display, resolve_maps)

PKG = "smart_wheelchair_fusion"


def launch_setup(context, *args, **kwargs):
    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    params = arg("perception_params")
    seed = int(arg("seed"))
    nav_map = arg("mode") or "fused_adaptive"
    maps = resolve_maps(arg("maps"), nav_map)
    display = resolve_display(arg("display_maps"), maps, nav_map)
    common = {"use_sim_time": True}

    actions = [
        LogInfo(msg=f"[perception] {len(maps)} maps: {', '.join(maps)}; Nav2 drives on {nav_map}"),
        Node(package=PKG, executable="fog_lidar_node", name="fog_lidar_node", output="screen",
             parameters=[params, common, {"seed": seed, "fog_level": int(arg("fog_level"))}]),
        Node(package=PKG, executable="radar_node", name="radar_node", output="screen",
             parameters=[params, common, {"seed": seed}]),
    ]
    if needs_pessimistic_radar(maps):
        # second radar model on the same raw scan, with its own random stream
        pessimistic = load_yaml(arg("radar_pessimistic_params"))["radar_node"]["ros__parameters"]
        pessimistic.update({"detections_topic": "/radar/detections_pessimistic",
                            "scan_topic": "/radar/scan_pessimistic", "seed": seed, "seed_offset": 29,
                            "use_sim_time": True})
        actions.append(Node(package=PKG, executable="radar_node", name="radar_node_pessimistic",
                            output="screen", parameters=[pessimistic]))
    actions.append(Node(
        package=PKG, executable="fusion_node", name="fusion_node", output="screen",
        parameters=[params, common, {"maps": maps, "nav_map": nav_map, "display_maps": display,
                                     "estimate_fog": as_bool(arg("estimate_fog")),
                                     "scenario_file": arg("scenario_file")}]))
    return actions


def generate_launch_description():
    share = get_package_share_directory(PKG)
    config = os.path.join(share, "config")
    return LaunchDescription([
        DeclareLaunchArgument("fog_level", default_value="0", description="fog level 0..4"),
        DeclareLaunchArgument("mode", default_value="fused_adaptive", description="the map Nav2 drives on"),
        DeclareLaunchArgument("maps", default_value="default",
                              description="default | experiment | comma-separated map names"),
        DeclareLaunchArgument("display_maps", default_value="auto",
                              description="maps shown next to the main map in RViz: auto, none or a list"),
        DeclareLaunchArgument("estimate_fog", default_value="true",
                              description="estimate the fog density from the LiDAR scan"),
        DeclareLaunchArgument("seed", default_value="0", description="seed of the sensor noise"),
        DeclareLaunchArgument("scenario_file",
                              default_value=os.path.join(config, "scenario_campus_footpath.yaml"),
                              description="scene file; its paved strips become Nav2's keep-out mask"),
        DeclareLaunchArgument("perception_params", default_value=os.path.join(config, "perception.yaml"),
                              description="parameter file of the perception nodes"),
        DeclareLaunchArgument("radar_pessimistic_params",
                              default_value=os.path.join(config, "perception_radar_pessimistic.yaml"),
                              description="radar values of the pessimistic sensitivity variant"),
        OpaqueFunction(function=launch_setup),
    ])

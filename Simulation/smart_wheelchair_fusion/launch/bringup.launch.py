"""Everything at once: Gazebo, perception, Nav2, evaluation and RViz.

Interactive demo (set a goal with "2D Goal Pose" in RViz, or let it drive itself):

    ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3
    ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3 auto_goal:=true

Arguments
    fog_level       0..4                                                 (default 0)
    mode            the map Nav2 drives on                               (default fused_adaptive)
                    lidar_only | lidar_adaptive | radar_only | fused_naive | fused_adaptive
                    | fused_adaptive@fog_estimated
    maps            maps built and scored in parallel: default | experiment | list
    display_maps    maps shown next to the main map in RViz: auto | none | list (default auto:
                    LiDAR only next to a fusion map, the fusion next to LiDAR only)
    seed            seed for sensor noise and pedestrians                (default 0)
    gui / rviz      show the Gazebo window / RViz                        (default true)
    nav             start Nav2                                           (default true)
    speed_governor  slow down near pedestrians / unexpected obstacles    (default true)
    wait_instead_of_spin  blocked path: wait, never spin or back up      (default true)
    recovery_wait   seconds of one wait recovery                         (default 3.0)
    auto_goal       send the scenario goal automatically                 (default false)
    exit_on_finish  shut everything down when the run ends               (default false)
    run_id, log_dir labels and folder of the result files (default ~/wheelchair_demo_results, so demo
                    runs never mix with the experiment in ~/wheelchair_results)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from smart_wheelchair_fusion.core.mapbank import topic_name
from smart_wheelchair_fusion.launch_helpers import (as_bool, dump_yaml, load_yaml, resolve_display,
                                                    resolve_maps, rviz_layout, write_temp)

PKG = "smart_wheelchair_fusion"
FORWARDED = {
    "sim.launch.py": ["gui", "headless_rendering", "seed", "scenario_file", "pedestrians"],
    "perception.launch.py": ["fog_level", "mode", "maps", "display_maps", "estimate_fog", "seed",
                             "perception_params", "scenario_file"],
    "navigation.launch.py": ["scenario_file", "speed_governor", "wait_instead_of_spin", "recovery_wait"],
}


def launch_setup(context, *args, **kwargs):
    share = get_package_share_directory(PKG)
    launch_dir = os.path.join(share, "launch")

    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    nav_map = arg("mode") or "fused_adaptive"
    maps = resolve_maps(arg("maps"), nav_map)
    display = resolve_display(arg("display_maps"), maps, nav_map)

    def include(name, condition=None):
        values = {key: LaunchConfiguration(key) for key in FORWARDED.get(name, [])}
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, name)),
                                        launch_arguments=values.items(), condition=condition)

    evaluation = Node(
        package=PKG, executable="evaluation_node", output="screen",
        parameters=[{
            "use_sim_time": True,
            "scenario_file": arg("scenario_file"),
            "maps": maps,
            "nav_map": nav_map,
            "display_maps": display,
            "fog_level": int(arg("fog_level")),
            "seed": int(arg("seed")),
            "run_id": arg("run_id") or "auto",
            "log_dir": arg("log_dir"),
            "auto_goal": as_bool(arg("auto_goal")),
            "exit_on_finish": as_bool(arg("exit_on_finish")),
            "goal_timeout": float(arg("goal_timeout")),
        }])

    actions = [include("sim.launch.py"), include("perception.launch.py"),
               include("navigation.launch.py", condition=IfCondition(LaunchConfiguration("nav"))),
               evaluation]
    if as_bool(arg("rviz")):
        layout = rviz_layout(load_yaml(os.path.join(share, "rviz", "wheelchair.rviz")), display, 10.5,
                             topic_name)
        actions.append(Node(
            package="rviz2", executable="rviz2", output="log",
            arguments=["-d", write_temp(dump_yaml(layout), "wheelchair_", ".rviz")],
            parameters=[{"use_sim_time": True}]))
    if as_bool(arg("exit_on_finish")):
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=evaluation, on_exit=[EmitEvent(event=Shutdown(reason="evaluation finished"))])))
    return actions


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription([
        SetEnvironmentVariable("QT_QPA_PLATFORM", "xcb"),
        DeclareLaunchArgument("fog_level", default_value="0"),
        DeclareLaunchArgument("mode", default_value="fused_adaptive"),
        DeclareLaunchArgument("maps", default_value="default"),
        DeclareLaunchArgument("display_maps", default_value="auto"),
        DeclareLaunchArgument("estimate_fog", default_value="true"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("headless_rendering", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("nav", default_value="true"),
        DeclareLaunchArgument("speed_governor", default_value="true"),
        DeclareLaunchArgument("wait_instead_of_spin", default_value="true"),
        DeclareLaunchArgument("recovery_wait", default_value="3.0"),
        DeclareLaunchArgument("pedestrians", default_value="true"),
        DeclareLaunchArgument("auto_goal", default_value="false"),
        DeclareLaunchArgument("exit_on_finish", default_value="false"),
        DeclareLaunchArgument("goal_timeout", default_value="240.0"),
        DeclareLaunchArgument("run_id", default_value="auto"),
        # the experiment writes to ~/wheelchair_results, see experiment.launch.py
        DeclareLaunchArgument("log_dir", default_value="~/wheelchair_demo_results"),
        DeclareLaunchArgument("scenario_file",
                              default_value=os.path.join(share, "config", "scenario_campus_footpath.yaml")),
        DeclareLaunchArgument("perception_params",
                              default_value=os.path.join(share, "config", "perception.yaml")),
        OpaqueFunction(function=launch_setup),
    ])

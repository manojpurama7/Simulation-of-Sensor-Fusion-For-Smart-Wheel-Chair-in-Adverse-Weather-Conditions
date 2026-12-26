"""Step 3 - Nav2 (ROS 2 Jazzy) on top of the fused grid (run next to sim + perception).

    ros2 launch smart_wheelchair_fusion navigation.launch.py

Starts only the Nav2 servers this project needs:
    controller_server   Regulated Pure Pursuit             -> cmd_vel_nav
    planner_server      NavFn (Dijkstra) on the global costmap
    behavior_server     wait / spin / back-up behaviours   -> cmd_vel_nav
    bt_navigator        Nav2's "navigate to pose" behaviour tree; by default the spin and
                        back-up recoveries are taken out, so the chair waits instead
    velocity_smoother   cmd_vel_nav -> cmd_vel (speed and acceleration limits)
    lifecycle_manager   configures and activates the five servers
and next to them
    speed_governor_node slows the chair down near pedestrians and other obstacles that are
                        not on the site plan -> /speed_limit (applied by the controller_server)

Arguments
    nav2_params            Nav2 parameter file                     (default config/nav2_params.yaml)
    scenario_file          scene file: footpath and site plan for the speed governor
    speed_governor         true | false                            (default true)
    wait_instead_of_spin   true | false                            (default true)
    recovery_wait          seconds of one "wait" recovery          (default 3.0)
    log_level              info | warn | error                     (default info)

There is no AMCL and no map server: localisation is ideal and both costmaps
read /fused_grid_nav.  nav2_bringup's navigation_launch.py is not used because
in Jazzy it also starts the docking server, collision monitor, smoother server
and waypoint follower, which this project does not need (the docking server
would even fail without a dock configuration).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from smart_wheelchair_fusion.launch_helpers import as_bool, wait_only_bt, write_temp

PKG = "smart_wheelchair_fusion"
LIFECYCLE_NODES = ["controller_server", "planner_server", "behavior_server", "bt_navigator",
                   "velocity_smoother"]
DEFAULT_TREE = ("behavior_trees", "navigate_to_pose_w_replanning_and_recovery.xml")


def wait_only_tree(wait_s: float):
    """File with Nav2's installed default tree minus spin and back-up, or None to keep the default."""
    try:
        path = os.path.join(get_package_share_directory("nav2_bt_navigator"), *DEFAULT_TREE)
        with open(path, "r", encoding="utf-8") as handle:
            text = wait_only_bt(handle.read(), wait_s)
    except (LookupError, OSError):  # PackageNotFoundError is a LookupError
        return None
    return write_temp(text, "wheelchair_bt_", ".xml") if text else None


def launch_setup(context, *args, **kwargs):
    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    params = arg("nav2_params")
    log_level = arg("log_level") or "info"
    common = {"use_sim_time": True}
    actions = []

    tree = {}
    if as_bool(arg("wait_instead_of_spin")):
        wait_s = float(arg("recovery_wait"))
        path = wait_only_tree(wait_s)
        if path:
            tree = {"default_nav_to_pose_bt_xml": path}
            actions.append(LogInfo(msg=f"[navigation] blocked path: clear the costmaps or wait {wait_s:g} s "
                                       f"(no spinning, no backing up); behaviour tree {path}"))
        else:
            actions.append(LogInfo(msg="[navigation] WARNING: Nav2's default behaviour tree was not found; "
                                       "it is used unchanged (with spin and back-up recoveries)"))

    def server(package, executable, remappings=(), extra=None):
        return Node(package=package, executable=executable, name=executable, output="screen",
                    parameters=[params, common] + ([extra] if extra else []), remappings=list(remappings),
                    arguments=["--ros-args", "--log-level", log_level])

    actions += [
        server("nav2_controller", "controller_server", [("cmd_vel", "cmd_vel_nav")]),
        server("nav2_planner", "planner_server"),
        server("nav2_behaviors", "behavior_server", [("cmd_vel", "cmd_vel_nav")]),
        server("nav2_bt_navigator", "bt_navigator", extra=tree),
        server("nav2_velocity_smoother", "velocity_smoother",
               [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", output="screen",
             arguments=["--ros-args", "--log-level", log_level],
             parameters=[{"use_sim_time": True, "autostart": True, "node_names": LIFECYCLE_NODES}]),
    ]
    if as_bool(arg("speed_governor")):
        actions.append(Node(package=PKG, executable="speed_governor_node", name="speed_governor_node",
                            output="screen", parameters=[common, {"scenario_file": arg("scenario_file")}]))
    else:
        actions.append(LogInfo(msg="[navigation] speed governor off: the chair does not slow down for "
                                   "pedestrians (only Regulated Pure Pursuit's own rules apply)"))
    return actions


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription([
        DeclareLaunchArgument("nav2_params", default_value=os.path.join(share, "config", "nav2_params.yaml")),
        DeclareLaunchArgument("scenario_file",
                              default_value=os.path.join(share, "config", "scenario_campus_footpath.yaml")),
        DeclareLaunchArgument("speed_governor", default_value="true",
                              description="slow down near pedestrians and other unexpected obstacles"),
        DeclareLaunchArgument("wait_instead_of_spin", default_value="true",
                              description="recoveries: clear costmaps and wait only (no spin, no back-up)"),
        DeclareLaunchArgument("recovery_wait", default_value="3.0", description="seconds of one wait recovery"),
        DeclareLaunchArgument("log_level", default_value="info"),
        OpaqueFunction(function=launch_setup),
    ])

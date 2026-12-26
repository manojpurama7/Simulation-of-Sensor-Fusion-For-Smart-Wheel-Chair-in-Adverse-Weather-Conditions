"""One unattended experiment run: no windows, automatic goal, automatic shutdown.

    ros2 launch smart_wheelchair_fusion experiment.launch.py mode:=lidar_only fog_level:=3 seed:=1

Nav2 drives on ``mode``; all maps of the "experiment" set are built from the
same sensor data and scored on the same frames (paired comparison).  Results
are appended to <log_dir>/summary.csv (one row per run) and <log_dir>/maps.csv
(one row per run and map).  Used by scripts/run_experiments.sh, which loops
over driving maps, fog levels and seeds.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

PKG = "smart_wheelchair_fusion"


def generate_launch_description():
    share = get_package_share_directory(PKG)
    defaults = {
        "fog_level": "0", "mode": "fused_adaptive", "maps": "experiment", "seed": "0", "run_id": "auto",
        "log_dir": "~/wheelchair_results", "goal_timeout": "240.0", "headless_rendering": "false",
        # no windows by default; gui:=true runs Gazebo with its window if server-only mode fails
        "gui": "false", "rviz": "false",
        # navigation behaviour (same for every map): slow down near unexpected obstacles, wait instead of spinning
        "speed_governor": "true", "wait_instead_of_spin": "true", "recovery_wait": "3.0",
        "perception_params": os.path.join(share, "config", "perception.yaml"),
    }
    arguments = {name: LaunchConfiguration(name) for name in defaults}
    arguments.update({"auto_goal": "true", "exit_on_finish": "true", "display_maps": "none"})
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()] + [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", "bringup.launch.py")),
                launch_arguments=arguments.items()),
        ])

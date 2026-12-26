"""Helpers for the launch files: map lists, the Gazebo bridge table, the RViz layout.

Kept in the package (not in the launch files) so they can be unit-tested
without ROS.  No ROS imports.
"""
from __future__ import annotations

import copy
import os
import tempfile
from typing import Dict, List, Optional, Sequence

import yaml

from .core.mapbank import DEFAULT_MAPS, EXPERIMENT_MAPS, parse_map_spec

MAP_SETS: Dict[str, List[str]] = {"default": list(DEFAULT_MAPS), "experiment": list(EXPERIMENT_MAPS),
                                  "all": list(EXPERIMENT_MAPS)}

LANE_LABELS = {
    "fused_adaptive": "our fusion",
    "lidar_only": "LiDAR only",
    "lidar_adaptive": "LiDAR + weather weights",
    "radar_only": "radar only",
    "fused_naive": "fusion, equal weights",
}


def as_bool(text) -> bool:
    return str(text).strip().lower() in ("1", "true", "yes", "on")


def resolve_maps(text: str, nav_map: str) -> List[str]:
    """Map names from a launch argument.

    ``default`` (5 maps), ``experiment``/``all`` (9 maps incl. sensitivity
    variants) or a comma-separated list such as ``lidar_only,fused_adaptive``.
    The map Nav2 drives on is always included.  Unknown names raise
    ValueError with the list of valid names.
    """
    key = (text or "").strip()
    if key in ("", "default"):
        names = list(MAP_SETS["default"])
    elif key in MAP_SETS:
        names = list(MAP_SETS[key])
    else:
        names = []
        for item in key.split(","):
            item = item.strip()
            if item and item not in names:
                names.append(item)
    for name in names + [nav_map]:
        parse_map_spec(name)  # raises ValueError for a typo
    if nav_map not in names:
        names.insert(0, nav_map)
    return names


def resolve_display(text: str, maps: Sequence[str], nav_map: str = "fused_adaptive") -> List[str]:
    """Maps shown in RViz next to the map Nav2 drives on.

    ``auto`` shows the other side of the main comparison: LiDAR only when Nav2
    drives on a fusion map, the weather-adaptive fusion when it drives on
    LiDAR only.  ``none`` shows no extra lane.  Otherwise a comma-separated
    list; names that are not in ``maps`` or equal ``nav_map`` are dropped.
    The result is never an empty list, because ROS 2 cannot tell the type of
    an empty list parameter: ``[""]`` stands for "no lanes" (the nodes ignore
    unknown names).
    """
    key = (text or "").strip()
    if key.lower() in ("", "none", "false"):
        return [""]
    if key.lower() == "auto":
        key = "fused_adaptive" if nav_map.split("@")[0].startswith("lidar") else "lidar_only"
    names = []
    for item in key.split(","):
        item = item.strip()
        if item and item in maps and item != nav_map and item not in names:
            names.append(item)
    return names or [""]


def needs_pessimistic_radar(maps: Sequence[str]) -> bool:
    return any(parse_map_spec(m).radar_source == "pessimistic" for m in maps)


def bridge_entries(pedestrian_ids: Sequence[str]) -> List[dict]:
    """Table for ros_gz_bridge's parameter_bridge (config_file)."""

    def entry(ros_topic, gz_topic, ros_type, gz_type, direction):
        return {"ros_topic_name": ros_topic, "gz_topic_name": gz_topic, "ros_type_name": ros_type,
                "gz_type_name": gz_type, "direction": direction}

    items = [
        entry("/clock", "/clock", "rosgraph_msgs/msg/Clock", "gz.msgs.Clock", "GZ_TO_ROS"),
        entry("/cmd_vel", "/cmd_vel", "geometry_msgs/msg/Twist", "gz.msgs.Twist", "ROS_TO_GZ"),
        entry("/odom", "/wheelchair/odom_ground_truth", "nav_msgs/msg/Odometry", "gz.msgs.Odometry",
              "GZ_TO_ROS"),
        entry("/tf", "/wheelchair/tf_ground_truth", "tf2_msgs/msg/TFMessage", "gz.msgs.Pose_V", "GZ_TO_ROS"),
        entry("/joint_states", "/wheelchair/joint_states", "sensor_msgs/msg/JointState", "gz.msgs.Model",
              "GZ_TO_ROS"),
        entry("/lidar/scan_raw", "/lidar/scan_raw", "sensor_msgs/msg/LaserScan", "gz.msgs.LaserScan",
              "GZ_TO_ROS"),
        entry("/radar/scan_raw", "/radar/scan_raw", "sensor_msgs/msg/LaserScan", "gz.msgs.LaserScan",
              "GZ_TO_ROS"),
    ]
    for pid in pedestrian_ids:
        items.append(entry(f"/{pid}/cmd_vel", f"/{pid}/cmd_vel", "geometry_msgs/msg/Twist", "gz.msgs.Twist",
                           "ROS_TO_GZ"))
        items.append(entry(f"/{pid}/odom", f"/{pid}/odom", "nav_msgs/msg/Odometry", "gz.msgs.Odometry",
                           "GZ_TO_ROS"))
    return items


def wait_only_bt(xml_text: str, wait_s: float = 3.0, remove: Sequence[str] = ("Spin", "BackUp")) -> Optional[str]:
    """Nav2's default behaviour tree with the spin and back-up recoveries taken out.

    Nav2's default tree answers a blocked path with "clear the costmaps, spin
    90 degrees, wait 5 s, back up 0.3 m" in turn.  A wheelchair with a person
    on board should not turn on the spot or reverse blindly because a
    pedestrian is in the way, so only "clear the costmaps" and "wait" are kept
    (``wait_s`` seconds).  Everything else - replanning at 1 Hz, the number of
    retries, the node names and ports of the installed Nav2 version - stays as
    it is, because the tree is derived from the installed default file.

    Returns the new XML text, or None if the tree does not have the expected
    shape (the caller then keeps Nav2's default tree).
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in remove:
                parent.remove(child)
    rounds = list(root.iter("RoundRobin"))
    waits = list(root.iter("Wait"))
    if not rounds or not waits or any(len(r) == 0 for r in rounds):
        return None
    for wait in waits:
        wait.set("wait_duration", f"{float(wait_s):g}")
    note = ("<!-- Generated by smart_wheelchair_fusion/launch/navigation.launch.py from Nav2's default "
            "navigate_to_pose tree: recoveries are clearing the costmaps and waiting only (no spin, "
            "no back-up). -->\n")
    return note + ET.tostring(root, encoding="unicode") + "\n"


def write_temp(text: str, prefix: str, suffix: str) -> str:
    """Write text to a new file in the temp folder and return its path."""
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def lane_label(name: str) -> str:
    base, _, variant = name.partition("@")
    label = LANE_LABELS.get(base, base)
    return f"{label} ({variant})" if variant else label


def rviz_layout(base: dict, display_maps: Sequence[str], offset_y: float, map_topic_of) -> dict:
    """RViz configuration with one extra map lane per display map.

    ``base`` is the parsed rviz/wheelchair.rviz; ``map_topic_of`` turns a map
    name into its topic token (core.mapbank.topic_name).  The view is widened
    so that all lanes and the dashboard text fit.
    """
    cfg = copy.deepcopy(base)
    displays = cfg["Visualization Manager"]["Displays"]
    lanes = [m for m in display_maps if m]
    insert_at = next((k + 1 for k, d in enumerate(displays) if d.get("Name") == "Fused grid (probability)"),
                     len(displays))
    for k, name in enumerate(lanes):
        displays.insert(insert_at + k, {
            "Class": "rviz_default_plugins/Map",
            "Name": f"Lane {k + 1}: {lane_label(name)}",
            "Enabled": True,
            "Alpha": 0.85,
            "Color Scheme": "map",
            "Draw Behind": True,
            "Topic": {"Depth": 1, "Durability Policy": "Transient Local", "History Policy": "Keep Last",
                      "Reliability Policy": "Reliable", "Value": f"/display/{map_topic_of(name)}"},
        })
    view = cfg["Visualization Manager"]["Views"]["Current"]
    top = len(lanes) * offset_y + 7.0  # top of the last lane plus the dashboard text
    bottom = -5.5
    view["Y"] = round(0.5 * (top + bottom), 2)
    view["Scale"] = round(min(38.0, 760.0 / (top - bottom)), 1)
    return cfg


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_yaml(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)

"""speed_governor_node - slows the wheelchair down near pedestrians and other unexpected obstacles.

    /fused_grid_nav  (nav_msgs/OccupancyGrid, the map Nav2 drives on)   \\
    /odom            (nav_msgs/Odometry, pose of the wheelchair)          >-->  this node
    this node  --->  /speed_limit             (nav2_msgs/SpeedLimit, percent of the normal speed;
                                               Nav2's controller_server applies it)
               --->  /speed_governor/status   (std_msgs/Float32MultiArray: [percent, gap m (-1 = none)])

The rule is in core/speed_governor.py: anything on the footpath that is not on
the site plan (scenario file) and closer than ``slow_from`` metres ahead of the
chair lowers the speed, down to ``min_percent`` at ``slowest_at`` metres.  The
governor reads the same map as Nav2, so with a worse map (LiDAR only in fog)
the chair also slows down for ghost obstacles.  Stopping is left to the
controller (Regulated Pure Pursuit stops when a collision is imminent).
"""
from __future__ import annotations

import math

import numpy as np
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from .core.scenario import load_scenario
from .core.speed_governor import GovernorSettings, SpeedGovernor, smooth, speed_percent
from .ros_utils import LATCHED_QOS, OUTPUT_QOS, SENSOR_QOS, run_node, yaw_from_quaternion


class SpeedGovernorNode(Node):
    def __init__(self) -> None:
        super().__init__("speed_governor_node")
        dp = self.declare_parameter
        dp("scenario_file", "")
        dp("map_topic", "/fused_grid_nav")
        dp("odom_topic", "/odom")
        dp("speed_limit_topic", "/speed_limit")
        dp("status_topic", "/speed_governor/status")
        dp("enabled", True)
        dp("rate", 10.0)
        dp("occupied_threshold", 65)
        dp("slow_from", 3.0)
        dp("slowest_at", 0.5)
        dp("min_percent", 35.0)
        dp("edge_margin", 0.2)
        dp("plan_margin", 0.3)
        dp("recover_rate", 40.0)
        gp = self.get_parameter
        self.scenario = load_scenario(str(gp("scenario_file").value))
        self.settings = GovernorSettings(
            slow_from=float(gp("slow_from").value), slowest_at=float(gp("slowest_at").value),
            min_percent=float(gp("min_percent").value), edge_margin=float(gp("edge_margin").value),
            plan_margin=float(gp("plan_margin").value), recover_rate=float(gp("recover_rate").value))
        self.settings.check()
        self.enabled = bool(gp("enabled").value)
        self.threshold = int(gp("occupied_threshold").value)

        self.governor = None
        self.occupied = None
        self.pose = None
        self.percent = 100.0
        self.last_tick = None
        self.sent_percent = None
        self.sent_time = -math.inf
        self.slow_since = None

        self.pub_limit = self.create_publisher(SpeedLimit, str(gp("speed_limit_topic").value), OUTPUT_QOS)
        self.pub_status = self.create_publisher(Float32MultiArray, str(gp("status_topic").value), OUTPUT_QOS)
        self.create_subscription(OccupancyGrid, str(gp("map_topic").value), self.on_map, LATCHED_QOS)
        self.create_subscription(Odometry, str(gp("odom_topic").value), self.on_odom, SENSOR_QOS)
        self.create_timer(1.0 / max(float(gp("rate").value), 1.0), self.on_timer)
        s = self.settings
        if self.enabled:
            self.get_logger().info(
                f"speed governor on: slows down below {s.slow_from:.1f} m to anything on the footpath that is "
                f"not on the site plan, {s.min_percent:.0f} % at {s.slowest_at:.1f} m; "
                f"limit -> {gp('speed_limit_topic').value}")
        else:
            self.get_logger().info("speed governor off (enabled:=false): the chair keeps its normal speed")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg: OccupancyGrid) -> None:
        info = msg.info
        nx, ny = int(info.width), int(info.height)
        if nx == 0 or ny == 0:
            return
        ox, oy, res = float(info.origin.position.x), float(info.origin.position.y), float(info.resolution)
        if self.governor is None or not self.governor.matches(ox, oy, res, nx, ny):
            self.governor = SpeedGovernor(self.scenario, self.settings, ox, oy, res, nx, ny)
            self.get_logger().info(
                f"watching {int(self.governor.watch.sum())} footpath cells of the {nx} x {ny} map "
                f"(site plan and the edge of the path left out)")
        self.occupied = np.asarray(msg.data, dtype=np.int8).reshape(ny, nx) >= self.threshold

    def on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        self.pose = (float(pose.position.x), float(pose.position.y), yaw_from_quaternion(pose.orientation))

    def on_timer(self) -> None:
        if not self.enabled or self.governor is None or self.occupied is None or self.pose is None:
            return
        t = self.now()
        gap, _ = self.governor.nearest_gap(self.occupied, *self.pose)
        target = speed_percent(gap, self.settings)
        dt = 0.0 if self.last_tick is None else t - self.last_tick
        self.last_tick = t
        self.percent = smooth(self.percent, target, dt, self.settings.recover_rate)

        status = Float32MultiArray()
        status.data = [float(self.percent), float(gap) if math.isfinite(gap) else -1.0]
        self.pub_status.publish(status)

        # publish on every change of 1 % and once a second, so a late controller also gets the limit
        if self.sent_percent is None or abs(self.percent - self.sent_percent) >= 1.0 or t - self.sent_time >= 1.0:
            limit = SpeedLimit()
            limit.header.stamp = self.get_clock().now().to_msg()
            limit.header.frame_id = "map"
            limit.percentage = True
            limit.speed_limit = float(min(max(self.percent, 1.0), 100.0))
            self.pub_limit.publish(limit)
            self.sent_percent, self.sent_time = self.percent, t

        if self.percent < 95.0 and self.slow_since is None:
            self.slow_since = t
            self.get_logger().info(f"slowing down: unexpected obstacle {gap:.1f} m ahead "
                                   f"-> {self.percent:.0f} % speed")
        elif self.percent >= 95.0 and self.slow_since is not None:
            self.get_logger().info(f"back to normal speed after {t - self.slow_since:.1f} s")
            self.slow_since = None


def main(args=None) -> None:
    run_node(SpeedGovernorNode, args)


if __name__ == "__main__":
    main()

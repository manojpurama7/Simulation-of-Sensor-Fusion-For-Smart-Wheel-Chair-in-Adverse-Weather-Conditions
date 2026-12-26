"""pedestrian_node - walks the pedestrian models through the scene.

    /odom             (nav_msgs/Odometry, true pose of the wheelchair)   \\
    /<pedestrian>/odom (nav_msgs/Odometry, true pose of each pedestrian)  >-->  this node
    this node  --->  /<pedestrian id>/cmd_vel  (geometry_msgs/Twist, one per pedestrian)

In Gazebo each pedestrian is a cylinder with the VelocityControl system (it moves
with the commanded velocity, expressed in its own frame) and the
OdometryPublisher system (its true pose).  Both are bridged to ROS by
sim.launch.py.

Each pedestrian of the scenario file starts when the wheelchair is
``trigger_distance`` metres before its crossing line, walks once from start to
end at its speed, and waits while the wheelchair is directly in front of it.
With ``randomize`` the speed (+-10 %) and the trigger point (+-0.5 m) are drawn
from the seed, so repeated runs differ in a reproducible way.
"""
from __future__ import annotations

import math

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from .core.scenario import load_scenario
from .ros_utils import OUTPUT_QOS, SENSOR_QOS, run_node, yaw_from_quaternion


class PedestrianNode(Node):
    def __init__(self) -> None:
        super().__init__("pedestrian_node")
        self.declare_parameter("scenario_file", "")
        self.declare_parameter("robot_odom_topic", "/odom")
        self.declare_parameter("seed", 0)
        self.declare_parameter("randomize", True)
        self.declare_parameter("yield_distance", 0.9)
        self.declare_parameter("enabled", True)
        gp = self.get_parameter
        scenario = load_scenario(str(gp("scenario_file").value))
        self.yield_distance = float(gp("yield_distance").value)
        self.enabled = bool(gp("enabled").value)
        rng = np.random.default_rng(int(gp("seed").value) + 1000)
        randomize = bool(gp("randomize").value)

        self.peds = []
        for ped in scenario.pedestrians:
            scale = float(rng.uniform(0.9, 1.1)) if randomize else 1.0
            shift = float(rng.uniform(-0.5, 0.5)) if randomize else 0.0
            state = {"ped": ped, "speed": ped.speed * scale, "trigger_x": ped.trigger_x + shift,
                     "active": False, "done": False, "pose": None,
                     "pub": self.create_publisher(Twist, f"/{ped.id}/cmd_vel", OUTPUT_QOS)}
            self.peds.append(state)
            self.create_subscription(Odometry, f"/{ped.id}/odom",
                                     lambda msg, st=state: self.on_ped(msg, st), SENSOR_QOS)
            self.get_logger().info(
                f"{ped.id}: walks {ped.start} -> {ped.end} at {ped.speed * scale:.2f} m/s "
                f"once the wheelchair passes x = {ped.trigger_x + shift:.1f} m")
        self.robot_xy = None
        self.create_subscription(Odometry, str(gp("robot_odom_topic").value), self.on_robot, SENSOR_QOS)
        self.create_timer(0.05, self.on_timer)

    def on_robot(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.robot_xy = (p.x, p.y)

    @staticmethod
    def on_ped(msg: Odometry, state: dict) -> None:
        pose = msg.pose.pose
        state["pose"] = (pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation))

    def on_timer(self) -> None:
        for state in self.peds:
            cmd = Twist()
            ped = state["ped"]
            if self.enabled and self.robot_xy is not None and state["pose"] is not None and not state["done"]:
                rx, ry = self.robot_xy
                px, py, yaw = state["pose"]
                if not state["active"] and rx >= state["trigger_x"]:
                    state["active"] = True
                    self.get_logger().info(f"{ped.id} starts walking")
                if state["active"]:
                    dx, dy = ped.direction
                    walked = (px - ped.start[0]) * dx + (py - ped.start[1]) * dy
                    ahead = (rx - px) * dx + (ry - py) * dy
                    blocked = ahead > 0.0 and math.hypot(rx - px, ry - py) < self.yield_distance
                    if walked >= ped.length - 0.05:
                        state["done"] = True
                        self.get_logger().info(f"{ped.id} has crossed")
                    elif not blocked:
                        # steer back onto the line, then express the velocity in the model frame
                        lateral = -(px - ped.start[0]) * dy + (py - ped.start[1]) * dx
                        vx = state["speed"] * dx + 1.0 * lateral * dy
                        vy = state["speed"] * dy - 1.0 * lateral * dx
                        cmd.linear.x = math.cos(yaw) * vx + math.sin(yaw) * vy
                        cmd.linear.y = -math.sin(yaw) * vx + math.cos(yaw) * vy
            state["pub"].publish(cmd)


def main(args=None) -> None:
    run_node(PedestrianNode, args)


if __name__ == "__main__":
    main()

"""fog_lidar_node - degrades the clean Gazebo LiDAR scan as fog would.

    /lidar/scan_raw  (sensor_msgs/LaserScan, from Gazebo)   --->  this node
    this node  --->  /lidar/scan          (sensor_msgs/LaserScan, degraded)
               --->  /weather/fog_alpha   (std_msgs/Float32, latched)
               --->  /weather/fog_level   (std_msgs/Int32,   latched)

For every beam the node compares the echo of the object (attenuated by the fog)
with the echo of the fog itself and with the detection threshold of the sensor.
The beam then keeps its range, is replaced by a short "phantom" range, or is
lost (range = +inf).  Physics: core/fog_model.py.

Gazebo (Harmonic) has no fog for laser sensors, so the fog is added here.  The
intensity of each clean Gazebo beam is the <laser_retro> value of the surface
it hit; the world stores the reflectivity in percent (e.g. 30 = 0.30), so
``retro_scale`` = 0.01 turns it back into a reflectivity.

Change the fog while everything is running:

    ros2 param set /fog_lidar_node fog_level 3
"""
from __future__ import annotations

import numpy as np
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Int32

from .core.fog_model import (FOG_LEVELS, LABEL_HARD, LABEL_LOST, LABEL_SOFT, FogLidarModel,
                             FogLidarParams, alpha_from_level)
from .ros_utils import LATCHED_QOS, OUTPUT_QOS, SENSOR_QOS, run_node


class FogLidarNode(Node):
    def __init__(self) -> None:
        super().__init__("fog_lidar_node")
        self.declare_parameter("fog_level", 0)  # 0..4, see FOG_LEVELS
        self.declare_parameter("alpha", -1.0)  # >= 0 overrides fog_level [1/m]
        self.declare_parameter("seed", 0)
        self.declare_parameter("input_topic", "/lidar/scan_raw")
        self.declare_parameter("output_topic", "/lidar/scan")
        self.declare_parameter("use_scan_intensity", True)  # Gazebo <laser_retro> = reflectivity
        self.declare_parameter("retro_scale", 0.01)  # <laser_retro> is stored in percent
        self.declare_parameter("frame_id", "lidar_link")  # "" keeps the frame of the input scan
        defaults = FogLidarParams()
        self.declare_parameter("tau_h", defaults.tau_h)
        self.declare_parameter("crossover_r1", defaults.r1)
        self.declare_parameter("crossover_r2", defaults.r2)
        self.declare_parameter("ref_reflectivity", defaults.ref_reflectivity)
        self.declare_parameter("ref_range", defaults.ref_range)
        self.declare_parameter("default_reflectivity", defaults.default_reflectivity)
        self.declare_parameter("soft_noise_octaves", defaults.soft_noise_octaves)
        self.declare_parameter("power_jitter_db", defaults.power_jitter_db)

        gp = self.get_parameter
        params = FogLidarParams(
            tau_h=gp("tau_h").value, r1=gp("crossover_r1").value, r2=gp("crossover_r2").value,
            ref_reflectivity=gp("ref_reflectivity").value, ref_range=gp("ref_range").value,
            default_reflectivity=gp("default_reflectivity").value,
            soft_noise_octaves=gp("soft_noise_octaves").value,
            power_jitter_db=gp("power_jitter_db").value)
        self.use_intensity = bool(gp("use_scan_intensity").value)
        self.retro_scale = float(gp("retro_scale").value)
        self.frame_id = str(gp("frame_id").value)
        self.scans_without_retro = 0
        self.retro_warned = False
        self.rng = np.random.default_rng(int(gp("seed").value))
        self.level = int(gp("fog_level").value)
        alpha = float(gp("alpha").value)
        self.model = FogLidarModel(alpha if alpha >= 0.0 else alpha_from_level(self.level), params)

        self.pub_scan = self.create_publisher(LaserScan, gp("output_topic").value, OUTPUT_QOS)
        self.pub_alpha = self.create_publisher(Float32, "/weather/fog_alpha", LATCHED_QOS)
        self.pub_level = self.create_publisher(Int32, "/weather/fog_level", LATCHED_QOS)
        self.sub = self.create_subscription(LaserScan, gp("input_topic").value, self.on_scan, SENSOR_QOS)
        self.add_on_set_parameters_callback(self.on_parameters)

        self.stats = np.zeros(3, dtype=np.int64)  # lost, hard, soft
        self.create_timer(10.0, self.report)
        self.publish_weather()
        self.describe()

    # ------------------------------------------------------------ parameters
    def on_parameters(self, params) -> SetParametersResult:
        level, alpha = self.level, None
        for p in params:
            if p.name == "fog_level":
                if int(p.value) not in FOG_LEVELS:
                    return SetParametersResult(successful=False, reason="fog_level must be 0..4")
                level = int(p.value)
                alpha = alpha_from_level(level)
            elif p.name == "alpha" and float(p.value) >= 0.0:
                alpha = float(p.value)
        if alpha is not None:
            self.level = level
            self.model.set_alpha(alpha)
            self.publish_weather()
            self.describe()
        return SetParametersResult(successful=True)

    def publish_weather(self) -> None:
        self.pub_alpha.publish(Float32(data=float(self.model.alpha)))
        self.pub_level.publish(Int32(data=int(self.level)))

    def describe(self) -> None:
        m = self.model
        self.get_logger().info(
            f"fog level {self.level}: alpha = {m.alpha:.3f} 1/m, visibility (MOR) = {m.mor:.0f} m, "
            f"10 % target seen up to {m.detection_range():.1f} m, "
            f"fog echo / threshold = {m.phantom_margin():.2f}")

    # ----------------------------------------------------------------- scan
    def on_scan(self, msg: LaserScan) -> None:
        ranges = np.asarray(msg.ranges, dtype=float)
        p = self.model.p
        if abs(p.range_max - msg.range_max) > 1e-3 or abs(p.range_min - msg.range_min) > 1e-3:
            p.range_max, p.range_min = float(msg.range_max), float(msg.range_min)
            alpha = self.model.alpha
            self.model.alpha = -1.0  # force the look-up tables to be rebuilt
            self.model.set_alpha(alpha)
        reflectivity = None
        if self.use_intensity and len(msg.intensities) == ranges.size:
            reflectivity = np.asarray(msg.intensities, dtype=float) * self.retro_scale
            self.check_retro(ranges, reflectivity)
        out, intensity, labels = self.model.apply(ranges, reflectivity, self.rng)
        for k, label in enumerate((LABEL_LOST, LABEL_HARD, LABEL_SOFT)):
            self.stats[k] += int(np.count_nonzero(labels == label))

        scan = LaserScan()
        scan.header = msg.header
        if self.frame_id:
            scan.header.frame_id = self.frame_id
        scan.angle_min, scan.angle_max = msg.angle_min, msg.angle_max
        scan.angle_increment = msg.angle_increment
        scan.time_increment, scan.scan_time = msg.time_increment, msg.scan_time
        scan.range_min, scan.range_max = msg.range_min, msg.range_max
        scan.ranges = out.astype(np.float32).tolist()
        scan.intensities = intensity.astype(np.float32).tolist()
        self.pub_scan.publish(scan)

    def check_retro(self, ranges: np.ndarray, reflectivity: np.ndarray) -> None:
        """Warn once if Gazebo delivers no reflectivity although the beams hit objects."""
        if self.retro_warned:
            return
        hits = np.isfinite(ranges)
        if np.count_nonzero(hits) < 20:
            return
        if np.any(reflectivity[hits] > 0.0):
            self.scans_without_retro = 0
            return
        self.scans_without_retro += 1
        if self.scans_without_retro >= 30:
            self.retro_warned = True
            self.get_logger().warn(
                "the Gazebo scan carries no <laser_retro> intensities; every surface is treated as "
                f"reflectivity {self.model.p.default_reflectivity:.2f}. Check that the world was made "
                "by scripts/generate_world.py and that the GPU lidar uses the ogre2 render engine.")

    def report(self) -> None:
        total = int(self.stats.sum())
        if total:
            lost, hard, soft = (100.0 * self.stats / total).tolist()
            self.get_logger().info(f"beams: {hard:.0f} % object echo, {soft:.0f} % fog echo, {lost:.0f} % lost")
            self.stats[:] = 0


def main(args=None) -> None:
    run_node(FogLidarNode, args)


if __name__ == "__main__":
    main()

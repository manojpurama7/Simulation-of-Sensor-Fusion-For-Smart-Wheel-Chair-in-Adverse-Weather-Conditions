"""radar_node - turns a clean planar scan at the radar mount into radar detections.

    /radar/scan_raw    (sensor_msgs/LaserScan, clean, from Gazebo)  --->  this node
    this node  --->  /radar/detections  (sensor_msgs/PointCloud2: x, y, z, intensity = SNR [dB])
               --->  /radar/scan        (sensor_msgs/LaserScan: nearest detection per azimuth cell)

Gazebo has no radar sensor, so the radar is emulated: the node takes the
geometry a radar beam would meet and applies what makes radar data different
from LiDAR data - coarse range/azimuth cells, missed detections, false alarms
and multipath ghosts.  Fog is not applied.  Model: core/radar_model.py.
"""
from __future__ import annotations

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2

from .core.radar_model import RadarParams, nearest_per_cell, simulate_radar
from .ros_utils import OUTPUT_QOS, SENSOR_QOS, make_cloud, run_node


class RadarNode(Node):
    def __init__(self) -> None:
        super().__init__("radar_node")
        self.declare_parameter("seed", 0)
        self.declare_parameter("input_topic", "/radar/scan_raw")
        self.declare_parameter("detections_topic", "/radar/detections")
        self.declare_parameter("scan_topic", "/radar/scan")
        self.declare_parameter("frame_id", "radar_link")  # "" keeps the frame of the input scan
        self.declare_parameter("seed_offset", 17)  # a second radar instance uses its own random stream
        d = RadarParams()
        for name, value in (
                ("range_min", d.range_min), ("range_max", d.range_max), ("range_res", d.range_res),
                ("azimuth_res_deg", d.azimuth_res_deg), ("fov_deg", d.fov_deg),
                ("sigma_range", d.sigma_range), ("p_detect", d.p_detect),
                ("pd_ref_range", d.pd_ref_range), ("false_alarms_per_scan", d.false_alarms_per_scan),
                ("p_ghost", d.p_ghost), ("ghost_extra_min", d.ghost_extra_min),
                ("ghost_extra_max", d.ghost_extra_max),
                ("max_targets_per_cell", d.max_targets_per_cell)):
            self.declare_parameter(name, value)
        gp = self.get_parameter
        self.params = RadarParams(
            range_min=gp("range_min").value, range_max=gp("range_max").value,
            range_res=gp("range_res").value, azimuth_res_deg=gp("azimuth_res_deg").value,
            fov_deg=gp("fov_deg").value, sigma_range=gp("sigma_range").value,
            p_detect=gp("p_detect").value, pd_ref_range=gp("pd_ref_range").value,
            false_alarms_per_scan=gp("false_alarms_per_scan").value, p_ghost=gp("p_ghost").value,
            ghost_extra_min=gp("ghost_extra_min").value, ghost_extra_max=gp("ghost_extra_max").value,
            max_targets_per_cell=int(gp("max_targets_per_cell").value))
        self.rng = np.random.default_rng(int(gp("seed").value) + int(gp("seed_offset").value))
        self.frame_id = str(gp("frame_id").value)

        self.pub_cloud = self.create_publisher(PointCloud2, gp("detections_topic").value, OUTPUT_QOS)
        self.pub_scan = self.create_publisher(LaserScan, gp("scan_topic").value, OUTPUT_QOS)
        self.sub = self.create_subscription(LaserScan, gp("input_topic").value, self.on_scan, SENSOR_QOS)
        p = self.params
        self.get_logger().info(
            f"radar model: {p.range_res} m x {p.azimuth_res_deg} deg cells, {p.range_min}-{p.range_max} m, "
            f"P_D = {p.p_detect}, {p.false_alarms_per_scan} false alarms per scan")

    def on_scan(self, msg: LaserScan) -> None:
        n = len(msg.ranges)
        angles = msg.angle_min + np.arange(n) * msg.angle_increment
        det = simulate_radar(angles, np.asarray(msg.ranges, dtype=float), self.params, self.rng)
        x, y = det.xy()
        header = msg.header
        if self.frame_id:
            header.frame_id = self.frame_id
        self.pub_cloud.publish(make_cloud(header, x, y, det.snr_db))

        p = self.params
        scan = LaserScan()
        scan.header = header
        scan.angle_increment = p.azimuth_res
        scan.angle_min = -np.deg2rad(p.fov_deg) / 2.0 + p.azimuth_res / 2.0
        scan.angle_max = scan.angle_min + (p.n_cells - 1) * p.azimuth_res
        scan.scan_time = msg.scan_time
        scan.range_min, scan.range_max = p.range_min, p.range_max
        scan.ranges = nearest_per_cell(det, p).astype(np.float32).tolist()
        self.pub_scan.publish(scan)


def main(args=None) -> None:
    run_node(RadarNode, args)


if __name__ == "__main__":
    main()

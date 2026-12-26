"""fusion_node - fuses the fog-degraded LiDAR scan and the radar detections into occupancy grids.

    /lidar/scan                    (sensor_msgs/LaserScan)    \\
    /radar/detections              (sensor_msgs/PointCloud2)   \\
    /radar/detections_pessimistic  (sensor_msgs/PointCloud2)    >-->  this node
    /weather/fog_alpha             (std_msgs/Float32, true fog) /
    TF: map -> ... -> lidar_link, radar_link

    this node  --->  /fused_grid, /fused_grid_nav      the map Nav2 drives on (parameter nav_map)
               --->  /maps/<map>/grid_nav               every map, 0 free / 100 occupied / -1 unseen
               --->  /display/<map>                     side-by-side copies for RViz (shifted sideways)
               --->  /weather/fog_estimate              estimated fog [alpha, alpha_lo, alpha_hi, visibility]
               --->  /fusion/timing                     processing time per map (JSON in std_msgs/String)
               --->  /keepout_mask                      once, latched: 100 off the paved footpath, 0 on it
                                                         (from the scenario file; Nav2 must not leave the path)

How two different sensors end up in one map
-------------------------------------------
1. Common frame.  Each message is placed in the map frame with the TF pose of
   *its own* sensor (extrinsic calibration = the fixed transforms in the URDF).
2. Common language.  An inverse sensor model translates each measurement into
   "how much more likely is this cell occupied / free" (log-odds).
3. Addition.  The log-odds of both sensors are added cell by cell; a weight
   scales the LiDAR evidence down where fog makes it unreliable.

Weather-adaptive weight of the LiDAR (modes ending in "_adaptive")
    weight = exp(-2 * alpha * r)  x  echo confidence
    * exp(-2*alpha*r): share of the laser power that survives the way to a
      cell at range r and back;
    * echo confidence (occupied evidence only): 0 if the return is no stronger
      than the echo fog itself produces at this fog level, 1 if it is clearly
      stronger;
    * beams without any return clear only as far as a dark object would still
      be detectable in this fog.

Several maps at once (core/mapbank.py)
    Every scan is fed to every map in the parameter ``maps``: the baseline,
    the ablations, the proposed method and its variants all see identical
    data, so one run compares all of them (paired comparison).  Nav2 drives on
    ``nav_map``.  ``fused_adaptive@fog_estimated`` uses the fog density the
    wheelchair estimates itself from its LiDAR (core/fog_estimator.py).
"""
from __future__ import annotations

import array
import json
import time

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Float32, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener

from .core.fog_estimator import FogDensityEstimator
from .core.fog_model import FogLidarParams
from .core.grid import LidarISM, RadarISM
from .core.mapbank import DEFAULT_MAPS, MapBank, parse_map_spec
from .core.scenario import drivable_mask, load_scenario
from .ros_utils import LATCHED_QOS, OUTPUT_QOS, SENSOR_QOS, lookup_pose_2d, read_cloud_xy, run_node


class FusionNode(Node):
    def __init__(self) -> None:
        super().__init__("fusion_node")
        dp = self.declare_parameter
        dp("maps", list(DEFAULT_MAPS))
        dp("nav_map", "fused_adaptive")
        dp("display_maps", ["lidar_only"])
        dp("display_offset_y", 10.5)  # sideways shift of the display copies [m]
        dp("map_frame", "map")
        dp("lidar_topic", "/lidar/scan")
        dp("radar_topic", "/radar/detections")
        dp("radar_pessimistic_topic", "/radar/detections_pessimistic")
        dp("publish_rate", 5.0)  # all maps, with one common time stamp per tick [Hz]
        dp("estimate_fog", True)
        dp("scenario_file", "")  # for the keep-out mask (paved strips); "" = no mask
        dp("keepout_topic", "/keepout_mask")
        # grid geometry (keep identical to the scenario file used for evaluation)
        dp("grid_origin_x", -2.0)
        dp("grid_origin_y", -5.0)
        dp("grid_width", 48.0)
        dp("grid_height", 10.0)
        dp("grid_resolution", 0.1)
        # binary Bayes filter
        dp("occupied_probability", 0.70)
        dp("log_odds_min", -2.0)
        dp("log_odds_max", 3.5)
        dp("decay_tau", 15.0)  # s; 0 disables forgetting
        # LiDAR inverse sensor model
        li = LidarISM()
        dp("lidar_l_occ", li.l_occ)
        dp("lidar_l_free", li.l_free)
        dp("lidar_noreturn_clear_range", li.noreturn_clear_range)
        dp("lidar_w_min", li.w_min)
        dp("lidar_gate_low", li.gate_low)
        dp("lidar_gate_high", li.gate_high)
        # radar inverse sensor model
        ri = RadarISM()
        dp("radar_l_occ", ri.l_occ)
        dp("radar_l_free", ri.l_free)
        dp("radar_range_res", ri.range_res)
        dp("radar_azimuth_res_deg", ri.azimuth_res_deg)
        dp("radar_fov_deg", ri.fov_deg)
        dp("radar_range_min", ri.range_min)
        dp("radar_range_max", ri.range_max)
        dp("radar_noreturn_clear_range", ri.noreturn_clear_range)
        dp("radar_weight", ri.weight)
        # LiDAR constants needed to predict its fog-limited range (same as fog_lidar_node)
        fp = FogLidarParams()
        dp("ref_reflectivity", fp.ref_reflectivity)
        dp("ref_range", fp.ref_range)
        dp("tau_h", fp.tau_h)

        gp = self.get_parameter
        specs = [parse_map_spec(name) for name in gp("maps").value]
        self.nav_map = str(gp("nav_map").value)
        if self.nav_map not in [s.name for s in specs]:
            specs.insert(0, parse_map_spec(self.nav_map))
        self.display_maps = [str(m) for m in gp("display_maps").value
                             if str(m) in [s.name for s in specs] and str(m) != self.nav_map]
        self.display_offset_y = float(gp("display_offset_y").value)
        self.map_frame = str(gp("map_frame").value)
        self.decay_tau = float(gp("decay_tau").value)

        lidar_ism = LidarISM(l_occ=gp("lidar_l_occ").value, l_free=gp("lidar_l_free").value,
                             noreturn_clear_range=gp("lidar_noreturn_clear_range").value,
                             w_min=gp("lidar_w_min").value, gate_low=gp("lidar_gate_low").value,
                             gate_high=gp("lidar_gate_high").value)
        radar_ism = RadarISM(
            l_occ=gp("radar_l_occ").value, l_free=gp("radar_l_free").value,
            range_res=gp("radar_range_res").value, azimuth_res_deg=gp("radar_azimuth_res_deg").value,
            fov_deg=gp("radar_fov_deg").value, range_min=gp("radar_range_min").value,
            range_max=gp("radar_range_max").value, max_free_range=gp("radar_range_max").value,
            noreturn_clear_range=gp("radar_noreturn_clear_range").value,
            weight=gp("radar_weight").value)
        self.fog_params = FogLidarParams(ref_reflectivity=gp("ref_reflectivity").value,
                                         ref_range=gp("ref_range").value, tau_h=gp("tau_h").value)
        grid_args = dict(origin_x=gp("grid_origin_x").value, origin_y=gp("grid_origin_y").value,
                         width_m=gp("grid_width").value, height_m=gp("grid_height").value,
                         resolution=gp("grid_resolution").value, l_min=gp("log_odds_min").value,
                         l_max=gp("log_odds_max").value,
                         occupied_probability=gp("occupied_probability").value)
        self.bank = MapBank(specs, grid_args, lidar_ism, radar_ism, self.fog_params)
        self.estimator = None
        if bool(gp("estimate_fog").value) or self.bank.needs_estimate:
            self.estimator = FogDensityEstimator(fog_params=self.fog_params)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub_prob = self.create_publisher(OccupancyGrid, "/fused_grid", LATCHED_QOS)
        self.pub_nav = self.create_publisher(OccupancyGrid, "/fused_grid_nav", LATCHED_QOS)
        self.pub_maps = {name: self.create_publisher(OccupancyGrid, f"/maps/{self.bank[name].spec.topic}/grid_nav",
                                                     LATCHED_QOS)
                         for name in self.bank.names()}
        self.pub_display = {name: self.create_publisher(OccupancyGrid, f"/display/{self.bank[name].spec.topic}",
                                                        LATCHED_QOS)
                            for name in self.display_maps}
        self.pub_fog_est = self.create_publisher(Float32MultiArray, "/weather/fog_estimate", OUTPUT_QOS)
        self.pub_alpha_est = self.create_publisher(Float32, "/weather/fog_alpha_estimated", OUTPUT_QOS)
        self.pub_timing = self.create_publisher(String, "/fusion/timing", OUTPUT_QOS)
        self.publish_keepout(str(gp("scenario_file").value), str(gp("keepout_topic").value))

        self.create_subscription(Float32, "/weather/fog_alpha", self.on_fog, LATCHED_QOS)
        if any(e.spec.use_lidar for e in self.bank.entries.values()) or self.estimator is not None:
            self.create_subscription(LaserScan, gp("lidar_topic").value, self.on_lidar, SENSOR_QOS)
        sources = self.bank.radar_sources()
        if "nominal" in sources:
            self.create_subscription(PointCloud2, gp("radar_topic").value,
                                     lambda msg: self.on_radar(msg, "nominal"), SENSOR_QOS)
        if "pessimistic" in sources:
            self.create_subscription(PointCloud2, gp("radar_pessimistic_topic").value,
                                     lambda msg: self.on_radar(msg, "pessimistic"), SENSOR_QOS)

        self.last_tick = None
        self.last_scan_stamp = None
        self.missing_tf_warned = False
        self.n_lidar = self.n_radar = 0
        self.scan_s = 0.0
        self.scan_n = 0
        self.scan_max = 0.0
        self.create_timer(1.0 / float(gp("publish_rate").value), self.on_timer)
        self.create_timer(2.0, self.publish_timing)
        self.create_timer(10.0, self.report)
        self.get_logger().info(
            f"{len(specs)} maps on identical data: {', '.join(self.bank.names())}; Nav2 drives on "
            f"'{self.nav_map}'; side-by-side display: {self.display_maps or 'none'}; fog estimator "
            f"{'on' if self.estimator is not None else 'off'}")

    # ------------------------------------------------------------- weather
    def on_fog(self, msg: Float32) -> None:
        """True fog density from fog_lidar_node (used by the maps with fog_source 'true')."""
        self.bank.set_true_alpha(float(msg.data))
        alpha = self.bank.alpha_true
        _, clear_range, fog_echo = self.bank.belief.get(alpha)
        self.get_logger().info(
            f"fog alpha = {alpha:.3f} 1/m: LiDAR weight exp(-2*alpha*r) = {np.exp(-2 * alpha * 5.0):.2f} "
            f"at 5 m; fog echo = {fog_echo:.2f} x threshold (returns below "
            f"{self.bank.lidar_ism.gate_low:.1f} x that count as fog); beams without echo clear only "
            f"{clear_range:.1f} m")

    # ------------------------------------------------------------- sensors
    def sensor_pose(self, header):
        pose = lookup_pose_2d(self.tf_buffer, self.map_frame, header.frame_id, header.stamp)
        if pose is None and not self.missing_tf_warned:
            self.get_logger().warn(
                f"no transform {self.map_frame} <- {header.frame_id} yet; measurements are skipped "
                "(normal for the first seconds)")
            self.missing_tf_warned = True
        return pose

    def on_lidar(self, msg: LaserScan) -> None:
        t0 = time.perf_counter()
        ranges = np.asarray(msg.ranges, dtype=float)
        intensities = None
        if len(msg.intensities) == ranges.size:
            intensities = np.asarray(msg.intensities, dtype=float)
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if self.estimator is not None and intensities is not None:
            dt = 1.0 / 15.0 if self.last_scan_stamp is None else min(max(stamp - self.last_scan_stamp, 0.0), 1.0)
            self.bank.set_estimated_alpha(self.estimator.update(ranges, intensities, dt))
        self.last_scan_stamp = stamp
        pose = self.sensor_pose(msg.header)
        if pose is None:
            return
        ism = self.bank.lidar_ism
        ism.range_min = float(msg.range_min)
        ism.range_max = float(msg.range_max)
        ism.max_free_range = float(msg.range_max)
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment
        self.bank.update_lidar(pose[0], pose[1], pose[2], angles, ranges, intensities)
        self.n_lidar += 1
        dt_s = time.perf_counter() - t0
        self.scan_s += dt_s
        self.scan_n += 1
        self.scan_max = max(self.scan_max, dt_s)

    def on_radar(self, msg: PointCloud2, source: str) -> None:
        pose = self.sensor_pose(msg.header)
        if pose is None:
            return
        x, y = read_cloud_xy(msg)
        self.bank.update_radar(source, pose[0], pose[1], pose[2], np.hypot(x, y), np.arctan2(y, x))
        if source == "nominal":
            self.n_radar += 1

    # -------------------------------------------------------------- output
    def on_timer(self) -> None:
        now = self.get_clock().now()
        if self.last_tick is not None:
            dt = (now - self.last_tick).nanoseconds * 1e-9
            if dt > 0.0:
                self.bank.decay(dt, self.decay_tau)
        self.last_tick = now
        stamp = now.to_msg()
        nav = self.bank[self.nav_map]
        nav_msg = self.to_msg(nav.grid.as_trinary_int8(), stamp)
        self.pub_prob.publish(self.to_msg(nav.grid.as_probability_int8(), stamp))
        self.pub_nav.publish(nav_msg)
        self.pub_maps[self.nav_map].publish(nav_msg)
        # every other map with the SAME time stamp: the evaluation scores one complete set per tick
        for name in self.bank.names():
            if name != self.nav_map:
                self.pub_maps[name].publish(self.to_msg(self.bank[name].grid.as_trinary_int8(), stamp))
        for k, name in enumerate(self.display_maps):
            grid = self.bank[name].grid
            self.pub_display[name].publish(
                self.to_msg(grid.as_probability_int8(), stamp, dy=(k + 1) * self.display_offset_y))
        if self.estimator is not None and self.estimator.n_scans > 0:
            lo, hi = self.estimator.alpha_interval(0.9)
            vis = self.estimator.visibility
            self.pub_fog_est.publish(Float32MultiArray(data=[
                float(self.estimator.alpha), float(lo), float(hi), float(min(vis, 9999.0))]))
            self.pub_alpha_est.publish(Float32(data=float(self.estimator.alpha)))

    def publish_timing(self) -> None:
        report = {"maps": self.bank.timing_report(reset=True),
                  "scan_ms_mean": 1e3 * self.scan_s / self.scan_n if self.scan_n else None,
                  "scan_ms_max": 1e3 * self.scan_max if self.scan_n else None,
                  "scans": self.scan_n,
                  "n_maps": len(self.bank.names())}
        self.scan_s, self.scan_n, self.scan_max = 0.0, 0, 0.0
        self.pub_timing.publish(String(data=json.dumps(report, allow_nan=True)))

    def publish_keepout(self, scenario_file: str, topic: str) -> None:
        """Everything off the paved footpath as an obstacle for Nav2 (latched, published once)."""
        if not scenario_file:
            return
        strips = load_scenario(scenario_file).strips
        if not strips:
            self.get_logger().warn("the scenario has no paved strips - Nav2 gets no keep-out mask")
            return
        grid = self.bank[self.nav_map].grid
        on_path = drivable_mask(strips, grid.ox, grid.oy, grid.res, grid.nx, grid.ny)
        self.pub_keepout = self.create_publisher(OccupancyGrid, topic, LATCHED_QOS)
        self.pub_keepout.publish(self.to_msg(np.where(on_path, 0, 100), self.get_clock().now().to_msg()))
        self.get_logger().info(f"keep-out mask on {topic}: {100.0 * on_path.mean():.0f} % of the grid is footpath")

    def to_msg(self, cells: np.ndarray, stamp, dy: float = 0.0) -> OccupancyGrid:
        grid = self.bank[self.nav_map].grid
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.info.map_load_time = stamp
        msg.info.resolution = float(grid.res)
        msg.info.width = int(grid.nx)
        msg.info.height = int(grid.ny)
        msg.info.origin.position.x = float(grid.ox)
        msg.info.origin.position.y = float(grid.oy) + float(dy)
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array("b", cells.astype(np.int8).tobytes())
        return msg

    def report(self) -> None:
        occupied = int(np.count_nonzero(self.bank[self.nav_map].grid.occupied_mask()))
        est = ""
        if self.estimator is not None and self.estimator.n_scans:
            vis = self.estimator.visibility
            est = (f"; estimated fog alpha {self.estimator.alpha:.3f} 1/m "
                   f"(visibility {'clear' if not np.isfinite(vis) or vis > 1000 else f'{vis:.0f} m'}, "
                   f"true alpha {self.bank.alpha_true:.3f})")
        self.get_logger().info(
            f"integrated {self.n_lidar} LiDAR scans and {self.n_radar} radar scans in 10 s; "
            f"{occupied} cells occupied in '{self.nav_map}'{est}")
        self.n_lidar = self.n_radar = 0


def main(args=None) -> None:
    run_node(FusionNode, args)


if __name__ == "__main__":
    main()

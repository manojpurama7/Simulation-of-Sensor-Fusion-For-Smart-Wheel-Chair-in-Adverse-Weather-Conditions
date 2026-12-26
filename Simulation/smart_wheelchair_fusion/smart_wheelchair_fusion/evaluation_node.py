"""evaluation_node - scores every map against ground truth, drives the run, shows a live dashboard.

    /maps/<map>/grid_nav    (nav_msgs/OccupancyGrid, one per map)   \\
    /odom, /<ped>/odom      (nav_msgs/Odometry, true poses)          \\
    /weather/fog_alpha      (std_msgs/Float32, true fog)              >-->  this node
    /weather/fog_estimate   (std_msgs/Float32MultiArray, estimate)   /
    /fusion/timing          (std_msgs/String, JSON)                  /
    /speed_governor/status  (std_msgs/Float32MultiArray)            /
    navigate_to_pose        (nav2_msgs/action, optional)            /

    this node  --->  <log_dir>/summary.csv               one row per run (the map Nav2 drove on)
               --->  <log_dir>/maps.csv                  one row per run and map (paired comparison)
               --->  <log_dir>/<run_id>_perception.csv   one row per evaluated frame
               --->  /ground_truth/markers               true obstacles (also in the side-by-side lanes)
               --->  /dashboard/markers                  live numbers for RViz

Perception: every map is compared cell by cell with the true layout of the
scene around the wheelchair (precision, recall, F1, accuracy; core/metrics.py)
and with the distance of each reported obstacle cell to the nearest real
obstacle (map error, RMSE in metres).  All maps are scored on the same frames,
so the comparison is paired.
Navigation: the true pose gives path length, time, the smallest gap to any
obstacle and collisions (gap <= 0), independent of what the robot believes.
The speed governor's status gives the time the chair was slowed down for
unexpected obstacles (pedestrians, or ghost obstacles of a poor map).

With ``auto_goal:=true`` the node waits until Nav2 is active, sends the goal of
the scenario, and with ``exit_on_finish:=true`` exits afterwards so that the
launch file can shut the whole run down (batch experiments).
"""
from __future__ import annotations

import collections
import csv
import datetime
import json
import math
import os

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point, PoseStamped
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Int32, String
from visualization_msgs.msg import Marker, MarkerArray

from .core.fog_model import alpha_from_level, mor_from_alpha
from .core.mapbank import DEFAULT_MAPS, parse_map_spec
from .core.result_fields import MAPS_FIELDS, SUMMARY_FIELDS
from .core.metrics import (Counts, MapError, dilate, map_error, prepare_scoring, score_prepared,
                           success_weighted_path_length)
from .core.scenario import footprint_shape, load_scenario, outline_points, rasterize, signed_distance
from .ros_utils import LATCHED_QOS, OUTPUT_QOS, SENSOR_QOS, quaternion_from_yaw, yaw_from_quaternion

LABELS = {
    "fused_adaptive": "OUR FUSION (weather-adaptive)",
    "lidar_only": "LiDAR ONLY (baseline)",
    "lidar_adaptive": "LiDAR + weather weights",
    "radar_only": "RADAR ONLY",
    "fused_naive": "FUSION, equal weights",
    "fused_adaptive@fog_estimated": "OUR FUSION, fog estimated",
}


class MapState:
    """Running results of one map during a run."""

    def __init__(self, name: str, window: int):
        self.name = name
        self.spec = parse_map_spec(name)
        self.msg = None
        self.counts = Counts()
        self.error = MapError()
        self.frames = 0
        self.blocked = 0
        self.first_detection = {}
        self.recent = collections.deque(maxlen=window)  # (Counts, MapError, blocked) per frame
        self.lidar_s = 0.0
        self.lidar_n = 0
        self.radar_s = 0.0
        self.radar_n = 0

    def live(self):
        c, e, blocked = Counts(), MapError(), False
        for counts, err, blk in self.recent:
            c, e = c + counts, e + err
        if self.recent:
            blocked = self.recent[-1][2]
        return c, e, blocked


class EvaluationNode(Node):
    def __init__(self) -> None:
        super().__init__("evaluation_node")
        dp = self.declare_parameter
        dp("scenario_file", "")
        dp("maps", list(DEFAULT_MAPS))
        dp("nav_map", "fused_adaptive")
        dp("robot_odom_topic", "/odom")
        dp("fog_level", 0)
        dp("seed", 0)
        dp("run_id", "auto")  # "auto" = map, fog level, seed and start time
        dp("log_dir", "~/wheelchair_results")
        dp("eval_rate", 2.0)
        dp("eval_range", 10.0)
        dp("fov_deg", 240.0)
        dp("lidar_offset_x", 0.54)
        dp("tolerance_cells", 1)
        dp("auto_goal", False)
        dp("goal_timeout", 240.0)
        dp("goal_tolerance", 0.75)
        dp("max_goal_retries", 2)
        dp("exit_on_finish", False)
        dp("display_maps", ["lidar_only"])
        dp("display_offset_y", 10.5)
        dp("live_window_frames", 10)  # dashboard numbers over the last 5 s
        dp("speed_status_topic", "/speed_governor/status")
        gp = self.get_parameter

        self.scenario = load_scenario(str(gp("scenario_file").value))
        self.nav_map = str(gp("nav_map").value)
        names = [str(m) for m in gp("maps").value]
        if self.nav_map not in names:
            names.insert(0, self.nav_map)
        window = int(gp("live_window_frames").value)
        self.maps = {name: MapState(name, window) for name in names}
        self.display_maps = [str(m) for m in gp("display_maps").value
                             if str(m) in self.maps and str(m) != self.nav_map]
        self.display_offset_y = float(gp("display_offset_y").value)
        self.fog_level = int(gp("fog_level").value)
        self.display_level = self.fog_level  # follows live changes of the fog (demo), the CSV keeps fog_level
        self.alpha_true = alpha_from_level(self.fog_level)
        self.seed = int(gp("seed").value)
        self.eval_range = float(gp("eval_range").value)
        self.fov_deg = float(gp("fov_deg").value)
        self.lidar_offset_x = float(gp("lidar_offset_x").value)
        self.tolerance_cells = int(gp("tolerance_cells").value)
        self.auto_goal = bool(gp("auto_goal").value)
        self.goal_timeout = float(gp("goal_timeout").value)
        self.goal_tolerance = float(gp("goal_tolerance").value)
        self.max_goal_retries = int(gp("max_goal_retries").value)
        self.exit_on_finish = bool(gp("exit_on_finish").value)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = str(gp("run_id").value).strip()
        if self.run_id in ("", "auto"):
            self.run_id = f"{self.nav_map}_fog{self.fog_level}_seed{self.seed}_{stamp}"
        self.run_id = self.run_id.replace("@", "__")
        self.log_dir = os.path.expanduser(str(gp("log_dir").value))
        os.makedirs(self.log_dir, exist_ok=True)

        # ground truth that never changes
        self.static_gt = rasterize(self.scenario.static, self.scenario.grid)
        self.static_outlines = {s.id: outline_points(s, 0.05) for s in self.scenario.static}
        self.ped_by_id = {p.id: p for p in self.scenario.pedestrians}

        # run state
        self.robot_pose = None  # true (x, y, yaw)
        self.ped_xy = {}
        fp_pts = np.asarray(self.scenario.footprint, dtype=float)
        self.front = float(fp_pts[:, 0].max())
        self.half_width = 0.5 * float(fp_pts[:, 1].max() - fp_pts[:, 1].min()) + 0.10
        self.mesh = self.scenario.grid.mesh()
        self.path_length = 0.0
        self.last_xy = None
        self.min_clearance = math.inf
        self.current_clearance = float("nan")
        self.collisions = 0
        self.collided_with = []
        self.in_collision = False
        self.last_collision_time = -math.inf
        self.standstill = 0.0
        self.last_state_time = None
        self.started = False
        self.finished = False
        self.start_time = None
        self.end_time = None
        self.phase = "waiting"  # waiting -> navigating -> done
        self.goal_handle = None
        self.nav_retries = 0
        self.retry_at = None
        self.state_future = None
        self.state_skip = 0
        self.fog_estimate = None  # [alpha, lo, hi, visibility]
        self.est_sq = 0.0
        self.est_sum = 0.0
        self.est_n = 0
        self.scan_ms_sum = 0.0
        self.scan_ms_n = 0
        self.scan_ms_max = 0.0
        self.n_maps_fusion = 0
        self.speed_percent = 100.0  # speed governor: current limit and gap to the obstacle
        self.speed_gap = math.inf
        self.speed_time = None
        self.slowed = 0.0

        self.perception_path = os.path.join(self.log_dir, f"{self.run_id}_perception.csv")
        self.perception_file = open(self.perception_path, "w", newline="", encoding="utf-8")
        self.perception_csv = csv.writer(self.perception_file)
        self.perception_csv.writerow(
            ["t", "x", "y", "yaw", "tp_recall", "fn", "tp_precision", "fp", "tn", "fp_free", "precision",
             "recall", "f1", "accuracy", "clearance", "map_rmse_m", "alpha_true", "alpha_est"]
            + [f"f1__{m.spec.topic}" for m in self.maps.values()])

        for state in self.maps.values():
            self.create_subscription(OccupancyGrid, f"/maps/{state.spec.topic}/grid_nav",
                                     lambda msg, st=state: self.on_map(msg, st), LATCHED_QOS)
        self.create_subscription(Odometry, str(gp("robot_odom_topic").value), self.on_robot, SENSOR_QOS)
        for ped_id in self.ped_by_id:
            self.create_subscription(Odometry, f"/{ped_id}/odom",
                                     lambda msg, pid=ped_id: self.on_ped(msg, pid), SENSOR_QOS)
        self.create_subscription(Float32, "/weather/fog_alpha", self.on_fog, LATCHED_QOS)
        self.create_subscription(Int32, "/weather/fog_level", self.on_fog_level, LATCHED_QOS)
        self.create_subscription(Float32MultiArray, "/weather/fog_estimate", self.on_fog_estimate, OUTPUT_QOS)
        self.create_subscription(String, "/fusion/timing", self.on_timing, OUTPUT_QOS)
        self.create_subscription(Float32MultiArray, str(gp("speed_status_topic").value), self.on_speed,
                                 OUTPUT_QOS)
        self.pub_markers = self.create_publisher(MarkerArray, "/ground_truth/markers", LATCHED_QOS)
        self.pub_dashboard = self.create_publisher(MarkerArray, "/dashboard/markers", LATCHED_QOS)
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.state_client = self.create_client(GetState, "/bt_navigator/get_state")
        self.eval_period = 1.0 / float(gp("eval_rate").value)
        self.last_eval = -math.inf
        self.missing_warned = False
        self.create_timer(1.0, self.on_eval_fallback)
        self.create_timer(0.5, self.on_supervise)
        self.create_timer(0.5, self.publish_markers)
        self.get_logger().info(
            f"run '{self.run_id}': Nav2 drives on '{self.nav_map}', {len(self.maps)} maps scored on the same "
            f"frames, fog level {self.fog_level}, seed {self.seed}; results in {self.log_dir}")

    # ------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def obstacles(self):
        """All true obstacles right now: static shapes plus pedestrians."""
        peds = [self.ped_by_id[k].shape_at(*xy) for k, xy in self.ped_xy.items()]
        return list(self.scenario.static) + peds

    def distance_to_goal(self) -> float:
        if self.robot_pose is None:
            return math.inf
        return math.hypot(self.scenario.goal[0] - self.robot_pose[0],
                          self.scenario.goal[1] - self.robot_pose[1])

    # ---------------------------------------------------------- callbacks
    def on_fog(self, msg: Float32) -> None:
        self.alpha_true = max(0.0, float(msg.data))

    def on_fog_level(self, msg: Int32) -> None:
        self.display_level = int(msg.data)

    def on_fog_estimate(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 4:
            self.fog_estimate = [float(v) for v in msg.data[:4]]

    def on_timing(self, msg: String) -> None:
        try:
            report = json.loads(msg.data)
        except ValueError:
            return
        if not self.started or self.finished:
            return
        n = int(report.get("scans") or 0)
        if n and report.get("scan_ms_mean") is not None:
            self.scan_ms_sum += float(report["scan_ms_mean"]) * n
            self.scan_ms_n += n
            self.scan_ms_max = max(self.scan_ms_max, float(report.get("scan_ms_max") or 0.0))
        self.n_maps_fusion = int(report.get("n_maps") or 0)
        for name, t in (report.get("maps") or {}).items():
            state = self.maps.get(name)
            if state is None:
                continue
            for kind in ("lidar", "radar"):
                k = int(t.get(f"{kind}_updates") or 0)
                v = t.get(f"{kind}_ms_mean")
                if k and v is not None and math.isfinite(float(v)):
                    setattr(state, f"{kind}_s", getattr(state, f"{kind}_s") + float(v) * k)
                    setattr(state, f"{kind}_n", getattr(state, f"{kind}_n") + k)

    def on_speed(self, msg: Float32MultiArray) -> None:
        """Speed governor status [percent, gap m (-1 = nothing unexpected ahead)]."""
        if len(msg.data) < 2:
            return
        t = self.now()
        if self.started and not self.finished and self.speed_time is not None and self.speed_percent < 95.0:
            self.slowed += min(max(t - self.speed_time, 0.0), 0.5)
        self.speed_percent = float(msg.data[0])
        gap = float(msg.data[1])
        self.speed_gap = gap if gap >= 0.0 else math.inf
        self.speed_time = t

    def speed_live(self) -> bool:
        """True while the speed governor reports (it is optional)."""
        return self.speed_time is not None and self.now() - self.speed_time < 2.0

    def on_ped(self, msg: Odometry, ped_id: str) -> None:
        p = msg.pose.pose.position
        self.ped_xy[ped_id] = (p.x, p.y)

    def on_robot(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        x, y = pose.position.x, pose.position.y
        self.robot_pose = (x, y, yaw_from_quaternion(pose.orientation))
        t = self.now()
        if self.last_xy is None:
            self.last_xy, self.last_state_time = (x, y), t
            return
        step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        dt = t - self.last_state_time
        if dt <= 0.0:
            return
        if not self.started and not self.auto_goal and step / dt > 0.10:
            self.begin_run()  # manual driving: the run starts with the first movement
        if self.started and not self.finished:
            self.path_length += step
            if step / dt < 0.05:
                self.standstill += dt
            self.check_clearance(t)
        self.last_xy, self.last_state_time = (x, y), t

    def begin_run(self) -> None:
        if not self.started:
            self.started = True
            self.start_time = self.now()
            self.get_logger().info("run started (wheelchair is moving)")

    def check_clearance(self, t: float) -> None:
        robot = footprint_shape(*self.robot_pose, self.scenario.footprint)
        robot_outline = outline_points(robot, 0.05)
        gap, nearest = math.inf, ""
        for shape in self.obstacles():
            if math.hypot(shape.x - robot.x, shape.y - robot.y) > 30.0:
                continue
            d1 = float(np.min(signed_distance(robot_outline[:, 0], robot_outline[:, 1], shape)))
            if d1 > 3.0:
                continue
            outline = self.static_outlines.get(shape.id)
            if outline is None:
                outline = outline_points(shape, 0.05)
            d2 = float(np.min(signed_distance(outline[:, 0], outline[:, 1], robot)))
            d = min(d1, d2)
            if d < gap:
                gap, nearest = d, shape.id
        self.current_clearance = gap
        self.min_clearance = min(self.min_clearance, gap)
        colliding = gap <= 0.0
        if colliding and not self.in_collision and t - self.last_collision_time > 1.0:
            self.collisions += 1
            self.collided_with.append(nearest)
            self.get_logger().warn(f"collision #{self.collisions} with '{nearest}'")
        if colliding:
            self.last_collision_time = t
        self.in_collision = colliding

    # ---------------------------------------------------------- perception
    def on_map(self, msg: OccupancyGrid, state: MapState) -> None:
        """Score a frame as soon as every map of one fusion tick (same time stamp) has arrived."""
        state.msg = msg
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if any(s.msg is None or (s.msg.header.stamp.sec, s.msg.header.stamp.nanosec) != stamp
               for s in self.maps.values()):
            return
        if self.now() - self.last_eval >= self.eval_period - 1e-3:
            self.on_eval()

    def on_eval_fallback(self) -> None:
        """If some map never arrives (mismatched map lists), score the ones that do, and say so."""
        if self.now() - self.last_eval < 3.0 or self.maps[self.nav_map].msg is None:
            return
        missing = [s.name for s in self.maps.values() if s.msg is None]
        if missing and not self.missing_warned:
            self.missing_warned = True
            self.get_logger().warn(f"no grid received for {missing}; check that fusion_node builds the same maps")
        self.on_eval()

    def on_eval(self) -> None:
        nav = self.maps[self.nav_map]
        if self.finished or nav.msg is None or self.robot_pose is None or not self.started:
            return
        self.last_eval = self.now()
        grid = self.scenario.grid
        obstacles = self.obstacles()
        gt = self.static_gt | rasterize(obstacles[len(self.scenario.static):], grid)
        x, y, yaw = self.robot_pose
        sx = x + math.cos(yaw) * self.lidar_offset_x
        sy = y + math.sin(yaw) * self.lidar_offset_x
        frame = prepare_scoring(gt, grid, sx, sy, yaw, self.fov_deg, self.eval_range, self.tolerance_cells)
        gx, gy = self.mesh
        lx = (gx - x) * math.cos(yaw) + (gy - y) * math.sin(yaw)
        ly = -(gx - x) * math.sin(yaw) + (gy - y) * math.cos(yaw)
        zone = (lx > self.front) & (lx < self.front + 1.0) & (np.abs(ly) < self.half_width) & ~dilate(gt, 2)
        furniture = [s for s in obstacles if s.furniture]
        f1_row = []
        nav_counts = nav_err = None
        for state in self.maps.values():
            msg = state.msg
            if msg is None or msg.info.width != grid.nx or msg.info.height != grid.ny:
                if msg is not None:
                    self.get_logger().error(
                        f"map '{state.name}' has a different size than the scenario grid; not evaluated",
                        throttle_duration_sec=10.0)
                f1_row.append("")
                continue
            est = np.asarray(msg.data, dtype=np.int8).reshape(grid.ny, grid.nx) >= 100
            counts = score_prepared(frame, est)
            err = map_error(frame, est)
            blocked = bool(np.any(est & zone))
            state.counts = state.counts + counts
            state.error = state.error + err
            state.frames += 1
            state.blocked += int(blocked)
            state.recent.append((counts, err, blocked))
            f1_row.append(f"{counts.f1:.4f}")
            for shape in furniture:
                if shape.id in state.first_detection:
                    continue
                dist = math.hypot(shape.x - x, shape.y - y)
                ahead = (shape.x - x) * math.cos(yaw) + (shape.y - y) * math.sin(yaw) > 0.0
                if ahead and dist <= 30.0 and np.any(est & dilate(rasterize([shape], grid), self.tolerance_cells)):
                    state.first_detection[shape.id] = round(dist, 2)
            if state.name == self.nav_map:
                nav_counts, nav_err = counts, err
        alpha_est = ""
        if self.fog_estimate is not None:
            a = self.fog_estimate[0]
            self.est_sq += (a - self.alpha_true) ** 2
            self.est_sum += a
            self.est_n += 1
            alpha_est = f"{a:.4f}"
        if nav_counts is not None:
            self.perception_csv.writerow(
                [f"{self.now():.2f}", f"{x:.3f}", f"{y:.3f}", f"{yaw:.4f}", *nav_counts.as_tuple(),
                 f"{nav_counts.precision:.4f}", f"{nav_counts.recall:.4f}", f"{nav_counts.f1:.4f}",
                 f"{nav_counts.accuracy:.4f}", f"{self.current_clearance:.3f}", f"{nav_err.rmse:.4f}",
                 f"{self.alpha_true:.4f}", alpha_est] + f1_row)

    # ------------------------------------------------------------- driving
    def on_supervise(self) -> None:
        if self.finished:
            return
        t = self.now()
        if self.auto_goal:
            if self.phase == "waiting":
                self.wait_for_nav2()
            elif self.phase == "navigating":
                if self.retry_at is not None and t >= self.retry_at:
                    self.retry_at = None
                    self.send_goal()
                elif self.start_time is not None and t - self.start_time > self.goal_timeout:
                    if self.goal_handle is not None:
                        self.goal_handle.cancel_goal_async()
                    self.finish("timeout")
        elif self.started and self.distance_to_goal() <= self.goal_tolerance:
            self.finish("reached")

    def wait_for_nav2(self) -> None:
        """Poll the lifecycle state of bt_navigator; send the goal once it is active."""
        if self.maps[self.nav_map].msg is None or self.robot_pose is None:
            return
        if self.state_future is not None:
            if not self.state_future.done():
                return
            result = self.state_future.result()
            self.state_future = None
            if result is not None and result.current_state.label == "active":
                self.state_skip += 1
                if self.state_skip >= 4:  # give the costmaps two more seconds to fill
                    self.get_logger().info("Nav2 is active, sending the goal")
                    self.phase = "navigating"
                    self.begin_run()
                    self.send_goal()
                return
        if self.state_client.service_is_ready():
            self.state_future = self.state_client.call_async(GetState.Request())

    def send_goal(self) -> None:
        if not self.nav_client.server_is_ready():
            self.retry_at = self.now() + 1.0
            return
        gx, gy, gyaw = self.scenario.goal
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(gx)
        goal.pose.pose.position.y = float(gy)
        q = quaternion_from_yaw(gyaw)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = q[2], q[3]
        self.nav_client.send_goal_async(goal).add_done_callback(self.on_goal_response)

    def on_goal_response(self, future) -> None:
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().warn("goal rejected, trying again")
            self.retry_at = self.now() + 2.0
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.on_goal_result)

    def on_goal_result(self, future) -> None:
        if self.finished:
            return
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.finish("success" if self.distance_to_goal() <= self.goal_tolerance else "stopped_short")
        elif status == GoalStatus.STATUS_ABORTED and self.nav_retries < self.max_goal_retries:
            self.nav_retries += 1
            self.get_logger().warn(f"Nav2 aborted the goal, retry {self.nav_retries}/{self.max_goal_retries}")
            self.retry_at = self.now() + 2.0
        elif status == GoalStatus.STATUS_ABORTED:
            self.finish("aborted")
        else:
            self.finish("canceled")

    # ------------------------------------------------------------- results
    @staticmethod
    def _round(value, digits):
        return round(value, digits) if value is not None and math.isfinite(value) else ""

    def finish(self, outcome: str) -> None:
        if self.finished:
            return
        self.finished = True
        self.phase = "done"
        self.end_time = self.now()
        reached = self.distance_to_goal() <= self.goal_tolerance
        duration = (self.now() - self.start_time) if self.start_time is not None else float("nan")
        straight = self.scenario.straight_line_distance
        wall = datetime.datetime.now().isoformat(timespec="seconds")
        nav = self.maps[self.nav_map]
        c = nav.counts
        found = [v for v in nav.first_detection.values()]
        alpha = alpha_from_level(self.fog_level)
        vis = mor_from_alpha(alpha)
        est_mean = self.est_sum / self.est_n if self.est_n else None
        est_rmse = math.sqrt(self.est_sq / self.est_n) if self.est_n else None
        row = {
            "run_id": self.run_id, "scenario": self.scenario.name, "mode": self.nav_map,
            "fog_level": self.fog_level, "alpha": alpha, "seed": self.seed,
            "outcome": outcome, "reached_goal": int(reached),
            "collision_free_success": int(reached and self.collisions == 0),
            "time_to_goal_s": self._round(duration, 2), "path_length_m": round(self.path_length, 3),
            "straight_line_m": round(straight, 3),
            "spl": round(success_weighted_path_length(reached, self.path_length, straight), 4),
            "collisions": self.collisions, "collided_with": ";".join(self.collided_with),
            "min_clearance_m": self._round(self.min_clearance, 3),
            "mean_speed_mps": self._round(self.path_length / duration, 3) if duration and duration > 0 else "",
            "standstill_s": round(self.standstill, 2),
            "precision": self._round(c.precision, 4), "recall": self._round(c.recall, 4),
            "f1": self._round(c.f1, 4), "accuracy": self._round(c.accuracy, 4),
            "tp_recall": c.tp_recall, "fn": c.fn, "tp_precision": c.tp_precision, "fp": c.fp, "tn": c.tn,
            "fp_free": c.fp_free, "eval_frames": nav.frames,
            "false_block_fraction": round(nav.blocked / nav.frames, 4) if nav.frames else "",
            "mean_first_detection_m": round(float(np.mean(found)), 2) if found else "",
            "first_detection": json.dumps(nav.first_detection, sort_keys=True),
            "nav_retries": self.nav_retries, "wall_time": wall,
            "map_rmse_m": self._round(nav.error.rmse, 4), "map_mean_err_m": self._round(nav.error.mean, 4),
            "visibility_m": round(vis, 1) if math.isfinite(vis) else "",
            "alpha_est_mean": self._round(est_mean, 4), "alpha_est_rmse": self._round(est_rmse, 4),
            "visibility_est_m": (round(mor_from_alpha(est_mean), 1)
                                 if est_mean is not None and est_mean > 1e-3 else ""),
            "fusion_scan_ms_mean": self._round(self.scan_ms_sum / self.scan_ms_n, 3) if self.scan_ms_n else "",
            "fusion_scan_ms_max": self._round(self.scan_ms_max, 3) if self.scan_ms_n else "",
            "n_maps": self.n_maps_fusion or len(self.maps), "sim_time_s": self._round(duration, 2),
            "slowed_s": round(self.slowed, 2) if self.speed_time is not None else ""}
        self._append_csv("summary.csv", SUMMARY_FIELDS, [row])

        rows = []
        for state in self.maps.values():
            mc = state.counts
            mfound = [v for v in state.first_detection.values()]
            rows.append({
                "run_id": self.run_id, "scenario": self.scenario.name, "mode": state.name,
                "driven_by": self.nav_map, "fog_level": self.fog_level, "alpha": alpha, "seed": self.seed,
                "outcome": outcome, "reached_goal": int(reached),
                "collision_free_success": int(reached and self.collisions == 0),
                "precision": self._round(mc.precision, 4), "recall": self._round(mc.recall, 4),
                "f1": self._round(mc.f1, 4), "accuracy": self._round(mc.accuracy, 4),
                "tp_recall": mc.tp_recall, "fn": mc.fn, "tp_precision": mc.tp_precision, "fp": mc.fp,
                "tn": mc.tn, "fp_free": mc.fp_free, "map_rmse_m": self._round(state.error.rmse, 4),
                "map_mean_err_m": self._round(state.error.mean, 4), "eval_frames": state.frames,
                "false_block_fraction": round(state.blocked / state.frames, 4) if state.frames else "",
                "mean_first_detection_m": round(float(np.mean(mfound)), 2) if mfound else "",
                "first_detection": json.dumps(state.first_detection, sort_keys=True),
                "lidar_ms_mean": self._round(state.lidar_s / state.lidar_n, 3) if state.lidar_n else "",
                "radar_ms_mean": self._round(state.radar_s / state.radar_n, 3) if state.radar_n else "",
                "wall_time": wall})
        self._append_csv("maps.csv", MAPS_FIELDS, rows)
        self.perception_file.flush()
        self.get_logger().info(
            f"run finished: {outcome}; time {duration:.1f} s, path {self.path_length:.1f} m, "
            f"collisions {self.collisions}, min gap {self.min_clearance:.2f} m; '{self.nav_map}': "
            f"precision {c.precision:.3f}, recall {c.recall:.3f}, F1 {c.f1:.3f}, "
            f"map error {nav.error.rmse:.3f} m -> {self.log_dir}")
        if self.exit_on_finish:
            raise SystemExit(0)

    def _append_csv(self, name: str, fields, rows) -> None:
        path = os.path.join(self.log_dir, name)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        if not new_file:
            with open(path, "r", newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle), [])
            if header and header != list(fields):
                # a file of an older version: keep its columns so the rows stay aligned
                self.get_logger().warn(
                    f"{path} has the columns of an older version; new columns are left out. "
                    f"Use a fresh log_dir to get all of them.")
                fields = header
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerows(rows)

    def close(self) -> None:
        if self.started and not self.finished:
            self.exit_on_finish = False
            self.finish("interrupted")
        self.perception_file.close()

    # ---------------------------------------------------------------- RViz
    def _shape_marker(self, shape, k: int, dy: float, stamp) -> Marker:
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns, m.id, m.action = "ground_truth", k, Marker.ADD
        m.type = Marker.CYLINDER if shape.kind == "cylinder" else Marker.CUBE
        m.pose.position.x, m.pose.position.y, m.pose.position.z = shape.x, shape.y + dy, 0.02
        q = quaternion_from_yaw(shape.yaw)
        m.pose.orientation.z, m.pose.orientation.w = q[2], q[3]
        if shape.kind == "cylinder":
            m.scale.x = m.scale.y = 2.0 * shape.radius
        else:
            m.scale.x, m.scale.y = shape.sx, shape.sy
        m.scale.z = 0.04
        m.color.r, m.color.g, m.color.b, m.color.a = 0.10, 0.75, 0.25, 0.55
        return m

    def _text(self, ns: str, k: int, x: float, y: float, text: str, stamp, size=0.55,
              color=(1.0, 1.0, 1.0)) -> Marker:
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns, m.id, m.action, m.type = ns, k, Marker.ADD, Marker.TEXT_VIEW_FACING
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 1.0
        m.pose.orientation.w = 1.0
        m.scale.z = size
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 1.0
        m.text = text
        return m

    def _footprint(self, k: int, dy: float, stamp) -> Marker:
        x, y, yaw = self.robot_pose
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns, m.id, m.action, m.type = "chair_ghost", k, Marker.ADD, Marker.LINE_STRIP
        m.pose.orientation.w = 1.0
        m.scale.x = 0.05
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 1.0, 1.0, 1.0
        c, s = math.cos(yaw), math.sin(yaw)
        pts = list(self.scenario.footprint) + [self.scenario.footprint[0]]
        for px, py in pts:
            m.points.append(Point(x=x + c * px - s * py, y=y + s * px + c * py + dy, z=0.05))
        return m

    def _lane_text(self, name: str) -> tuple:
        state = self.maps[name]
        counts, err, blocked = state.live()
        label = LABELS.get(name, name)
        if name == self.nav_map:
            label += "  - Nav2 drives on this map"
        if not state.recent:
            return label, (1.0, 1.0, 1.0)
        f1 = counts.f1
        line = f"{label}\nF1 {f1:.2f}   map error {err.rmse:.2f} m" if math.isfinite(f1) else label
        if blocked:
            line += "\n!! FALSE OBSTACLE RIGHT AHEAD !!"
            return line, (1.0, 0.35, 0.30)
        return line, (1.0, 1.0, 1.0)

    def publish_markers(self) -> None:
        stamp = self.get_clock().now().to_msg()
        obstacles = self.obstacles()
        array = MarkerArray()
        lanes = [0.0] + [(k + 1) * self.display_offset_y for k in range(len(self.display_maps))]
        for lane, dy in enumerate(lanes):
            for k, shape in enumerate(obstacles):
                array.markers.append(self._shape_marker(shape, lane * 1000 + k, dy, stamp))
        self.pub_markers.publish(array)

        dash = MarkerArray()
        rx = self.robot_pose[0] if self.robot_pose is not None else self.scenario.start[0]
        alpha = self.alpha_true
        vis = mor_from_alpha(alpha)
        head = (f"Fog level {self.display_level}: visibility {vis:.0f} m" if math.isfinite(vis)
                else f"Fog level {self.display_level}: clear air")
        if self.fog_estimate is not None:
            a, lo, hi, v = self.fog_estimate
            if a > 1e-3 and v <= 300.0:
                head += f"   |   estimated by the wheelchair: {v:.0f} m"
            else:
                head += "   |   estimated by the wheelchair: clear (> 300 m)"
        if self.started:
            end = self.end_time if self.end_time is not None else self.now()
            t = (end - self.start_time) if self.start_time is not None else 0.0
            gap = f"{self.min_clearance:.2f} m" if math.isfinite(self.min_clearance) else "-"
            head += (f"\nrun {t:.0f} s   driven {self.path_length:.1f} m   smallest gap {gap}   "
                     f"collisions {self.collisions}")
            if self.speed_live():
                head += f"   speed limit {self.speed_percent:.0f} %"
        top = self.scenario.grid.origin_y + self.scenario.grid.height
        # 6 m ahead of the chair is the centre of the RViz view, so the whole header is visible
        dash.markers.append(self._text("dashboard", 0, rx + 6.0, lanes[-1] + top + 1.6, head, stamp, 0.6))
        names = [self.nav_map] + self.display_maps
        for k, (name, dy) in enumerate(zip(names, lanes)):
            text, color = self._lane_text(name)
            dash.markers.append(self._text("lane_labels", k, rx + 2.0, dy + 3.6, text, stamp, 0.5, color))
            if k > 0 and self.robot_pose is not None:
                dash.markers.append(self._footprint(k, dy, stamp))
        dash.markers.append(self._speed_marker(stamp))
        self.pub_dashboard.publish(dash)

    def _speed_marker(self, stamp) -> Marker:
        """Orange note above the chair while the speed governor slows it down."""
        if (self.robot_pose is not None and self.speed_live() and self.speed_percent < 95.0
                and not self.finished):
            where = f"{self.speed_gap:.1f} m ahead" if math.isfinite(self.speed_gap) else "ahead"
            x, y, _ = self.robot_pose
            return self._text("speed_governor", 0, x, y + 1.4,
                              f"slowing down: {self.speed_percent:.0f} % speed\n"
                              f"(unexpected obstacle {where})", stamp, 0.42, (1.0, 0.62, 0.15))
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns, m.id, m.action = "speed_governor", 0, Marker.DELETE
        return m


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EvaluationNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

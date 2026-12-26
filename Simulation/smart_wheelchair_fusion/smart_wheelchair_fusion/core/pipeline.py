"""The perception pipeline as plain Python objects.

``PerceptionPipeline`` bundles exactly what the three ROS nodes do:

    clean LiDAR scan --fog model--> degraded scan --+
                                                     +--> log-odds grid
    clean radar-mount scan --radar model--> detections

The ROS nodes call the same classes, so everything verified here offline is the
code that runs in Gazebo.  ``run_offline`` drives the wheelchair footprint along
a fixed route through the 2D scenario and scores the grid; it is used by the
tests and by scripts/offline_demo.py.

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .fog_model import FogLidarModel, FogLidarParams, alpha_from_level
from .grid import LidarISM, LogOddsGrid, RadarISM
from .metrics import Counts, dilate, score_grid
from .radar_model import RadarParams, simulate_radar
from .scenario import Scenario, clearance, footprint_shape, rasterize
from .sim2d import OfflineWorld, follow_polyline, sensor_pose

# mode name -> (use LiDAR, use radar, weather-adaptive weights)
MODES: Dict[str, tuple] = {
    "lidar_only": (True, False, False),      # baseline: standard LiDAR mapping
    "lidar_adaptive": (True, False, True),   # ablation: weather-aware LiDAR without radar
    "radar_only": (False, True, False),      # ablation: radar alone
    "fused_naive": (True, True, False),      # ablation: both sensors, equal trust
    "fused_adaptive": (True, True, True),    # proposed: both sensors, weather-adaptive weights
}


@dataclass
class SensorSetup:
    """Mounting and scan pattern of both sensors (shared by ROS nodes and tests)."""

    lidar_offset_x: float = 0.54  # sensor position ahead of the drive axle [m]
    radar_offset_x: float = 0.50
    lidar_fov_deg: float = 240.0
    lidar_res_deg: float = 1.0 / 3.0  # 0.33 deg
    lidar_rate: float = 15.0
    lidar_range_noise: float = 0.01  # 1 sigma [m]
    radar_raw_res_deg: float = 0.5  # resolution of the clean scan fed to the radar model
    radar_rate: float = 4.0

    def lidar_angles(self) -> np.ndarray:
        n = int(round(self.lidar_fov_deg / self.lidar_res_deg)) + 1
        half = np.deg2rad(self.lidar_fov_deg) / 2.0
        return np.linspace(-half, half, n)

    def radar_raw_angles(self, fov_deg: float) -> np.ndarray:
        n = int(round(fov_deg / self.radar_raw_res_deg)) + 1
        half = np.deg2rad(fov_deg) / 2.0
        return np.linspace(-half, half, n)


class PerceptionPipeline:
    """Fog model + radar model + fusion grid with one switch for the mode."""

    def __init__(self, scenario: Scenario, mode: str = "fused_adaptive", fog_level: int = 0,
                 seed: int = 0, fog_params: FogLidarParams | None = None,
                 radar_params: RadarParams | None = None, lidar_ism: LidarISM | None = None,
                 radar_ism: RadarISM | None = None, decay_tau: float = 15.0,
                 l_min: float = -2.0, l_max: float = 3.5, occupied_probability: float = 0.70,
                 alpha_scale: float = 1.0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
        self.mode = mode
        self.use_lidar, self.use_radar, self.adaptive = MODES[mode]
        self.rng = np.random.default_rng(seed)
        self.alpha = alpha_from_level(fog_level)
        self.fog = FogLidarModel(self.alpha, fog_params)
        self.radar_params = radar_params or RadarParams()
        self.lidar_ism = lidar_ism or LidarISM(range_max=self.fog.p.range_max,
                                               max_free_range=self.fog.p.range_max,
                                               noreturn_clear_range=self.fog.p.ref_range)
        self.radar_ism = radar_ism or RadarISM(
            range_res=self.radar_params.range_res, azimuth_res_deg=self.radar_params.azimuth_res_deg,
            fov_deg=self.radar_params.fov_deg, range_min=self.radar_params.range_min,
            range_max=self.radar_params.range_max, max_free_range=self.radar_params.range_max)
        g = scenario.grid
        self.grid = LogOddsGrid(g.origin_x, g.origin_y, g.width, g.height, g.resolution,
                                l_min, l_max, occupied_probability)
        self.decay_tau = decay_tau
        # What the fusion believes about the fog.  alpha_scale = 1 is the nominal case (the fog
        # density is known exactly); any other value emulates a wrong fog estimate and is used
        # for the sensitivity check only.  The sensor itself always sees the true fog.
        self.alpha_scale = float(alpha_scale)
        self.alpha_est = self.alpha * self.alpha_scale
        believed = self.fog if self.alpha_scale == 1.0 else FogLidarModel(self.alpha_est, fog_params)
        # range up to which "no echo" still means "no object" in the believed fog
        self.clear_range = believed.detection_range(believed.p.ref_reflectivity)
        # intensity of a pure fog echo at the believed fog level (units of the detection threshold)
        self.fog_echo_level = believed.phantom_margin()

    def lidar_update(self, sx, sy, yaw, angles, clean_ranges, reflectivity=None):
        """Degrade a clean scan and (if the mode uses LiDAR) add it to the grid."""
        ranges, intensity, labels = self.fog.apply(clean_ranges, reflectivity, self.rng)
        if self.use_lidar:
            self.grid.update_lidar(sx, sy, yaw, angles, ranges, self.lidar_ism, alpha=self.alpha_est,
                                   adaptive=self.adaptive, clear_range=self.clear_range,
                                   intensities=intensity, fog_echo_level=self.fog_echo_level)
        return ranges, intensity, labels

    def radar_update(self, sx, sy, yaw, raw_angles, raw_ranges):
        """Turn a clean scan into detections and (if the mode uses radar) add them."""
        scan = simulate_radar(raw_angles, raw_ranges, self.radar_params, self.rng)
        if self.use_radar:
            self.grid.update_radar(sx, sy, yaw, scan.ranges, scan.azimuths, self.radar_ism)
        return scan

    def tick(self, dt: float) -> None:
        self.grid.decay(dt, self.decay_tau)


# Route used for the offline preview: a hand-drawn slalom through the scene.
DEFAULT_ROUTE = np.array([
    [2.0, 0.0], [6.0, -0.35], [9.5, -0.35], [13.0, 0.0], [18.5, 0.0], [22.0, 0.50],
    [24.5, 0.50], [27.5, -0.60], [29.5, -0.40], [31.5, 0.55], [34.0, 0.30], [39.5, -0.50],
    [42.0, 0.0]])


@dataclass
class OfflineResult:
    mode: str
    fog_level: int
    seed: int
    counts: Counts
    first_detection: Dict[str, float]  # obstacle id -> distance at first detection [m]
    min_clearance: float
    false_block_fraction: float  # share of frames with a phantom obstacle right ahead
    phantom_fraction: float  # share of LiDAR returns that were fog echoes
    lost_fraction: float  # share of LiDAR beams without any return
    grid: LogOddsGrid = field(repr=False, default=None)
    snapshots: List[dict] = field(repr=False, default_factory=list)

    @property
    def mean_first_detection(self) -> float:
        vals = [v for v in self.first_detection.values() if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")


def run_offline(scenario: Scenario, mode: str = "fused_adaptive", fog_level: int = 0, seed: int = 0,
                speed: float = 1.0, route: np.ndarray | None = None, eval_range: float = 10.0,
                setup: SensorSetup | None = None, snapshot_at=(), **pipeline_kwargs) -> OfflineResult:
    """Replay the scenario open-loop along ``route`` and score the fused grid."""
    setup = setup or SensorSetup()
    route = DEFAULT_ROUTE if route is None else np.asarray(route, dtype=float)
    pipe = PerceptionPipeline(scenario, mode, fog_level, seed, **pipeline_kwargs)
    world = OfflineWorld(scenario, np.random.default_rng(seed + 1000), jitter=True)
    static_gt = rasterize(scenario.static, scenario.grid)
    lidar_angles = setup.lidar_angles()
    radar_angles = setup.radar_raw_angles(pipe.radar_params.fov_deg)
    length = float(np.sum(np.hypot(*np.diff(route, axis=0).T)))

    dt = 1.0 / 60.0
    t = 0.0
    travelled = 0.0
    next_lidar = next_radar = next_eval = 0.0
    counts = Counts()
    first: Dict[str, float] = {}
    min_clear = np.inf
    n_soft = n_hit = n_lost = n_beams = 0
    n_frames = n_blocked = 0
    gx, gy = scenario.grid.mesh()
    half_width = 0.5 * (max(p[1] for p in scenario.footprint) - min(p[1] for p in scenario.footprint)) + 0.10
    front = max(p[0] for p in scenario.footprint)
    snapshots: List[dict] = []
    pending = sorted(snapshot_at)

    while travelled < length:
        x, y, yaw = follow_polyline(route, travelled)
        world.step(dt, x, y)
        if t >= next_lidar:
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
            clean, refl = world.scan(sx, sy, syaw, lidar_angles, pipe.fog.p.range_max)
            clean = clean + pipe.rng.normal(0.0, setup.lidar_range_noise, clean.size)
            _, _, labels = pipe.lidar_update(sx, sy, syaw, lidar_angles, clean, refl)
            n_soft += int(np.count_nonzero(labels == 2))
            n_hit += int(np.count_nonzero(labels == 1))
            n_lost += int(np.count_nonzero(labels == 0))
            n_beams += labels.size
            next_lidar += 1.0 / setup.lidar_rate
        if t >= next_radar:
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.radar_offset_x)
            raw, _ = world.scan(sx, sy, syaw, radar_angles, pipe.radar_params.range_max)
            pipe.radar_update(sx, sy, syaw, radar_angles, raw)
            next_radar += 1.0 / setup.radar_rate
        if t >= next_eval:
            pipe.tick(0.5)
            shapes = world.shapes()
            gt = static_gt | rasterize(shapes[len(scenario.static):], scenario.grid)
            est = pipe.grid.occupied_mask()
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
            counts = counts + score_grid(est, gt, scenario.grid, sx, sy, syaw,
                                         setup.lidar_fov_deg, eval_range)
            # phantom obstacle in the 1 m stop zone ahead of the chair (would halt Nav2)
            lx = (gx - x) * np.cos(yaw) + (gy - y) * np.sin(yaw)
            ly = -(gx - x) * np.sin(yaw) + (gy - y) * np.cos(yaw)
            zone = (lx > front) & (lx < front + 1.0) & (np.abs(ly) < half_width)
            n_frames += 1
            n_blocked += int(np.any(est & zone & ~dilate(gt, 2)))
            robot = footprint_shape(x, y, yaw, scenario.footprint)
            targets = [s for s in shapes if s.furniture]
            for shape in targets:
                min_clear = min(min_clear, clearance(robot, shape))
                if shape.id in first:
                    continue
                dist = float(np.hypot(shape.x - x, shape.y - y))
                ahead = (shape.x - x) * np.cos(yaw) + (shape.y - y) * np.sin(yaw) > 0.0
                if not ahead or dist > 30.0:
                    continue
                if np.any(est & dilate(rasterize([shape], scenario.grid), 1)):
                    first[shape.id] = dist
            next_eval += 0.5
            if pending and travelled >= pending[0]:
                pending.pop(0)
                snapshots.append({"travelled": travelled, "pose": (x, y, yaw),
                                  "probability": pipe.grid.probability().copy(),
                                  "observed": pipe.grid.observed.copy(),
                                  "occupied": est.copy(), "ground_truth": gt.copy(),
                                  "shapes": shapes})
        t += dt
        travelled += speed * dt

    for shape in scenario.furniture:
        first.setdefault(shape.id, float("nan"))
    returns = max(n_hit + n_soft, 1)
    return OfflineResult(mode, fog_level, seed, counts, first, float(min_clear),
                         n_blocked / max(n_frames, 1), n_soft / returns,
                         n_lost / max(n_beams, 1), pipe.grid, snapshots)

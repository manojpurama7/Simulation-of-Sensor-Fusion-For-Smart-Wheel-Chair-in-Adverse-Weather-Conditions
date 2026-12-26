"""Offline paired replay: every map of a MapBank on identical sensor data.

This is the evaluation the ROS nodes perform in Gazebo, without ROS: the
wheelchair footprint follows a fixed route through the 2D scenario, one fog
model degrades the LiDAR, two radar models (nominal and pessimistic) turn the
same clean scans into detections, the fog estimator runs on the degraded scan,
and *all* maps are updated and scored on the same frames.

Used by scripts/offline_demo.py --paired, by the unit tests and to check the
algorithms before the Gazebo experiment.

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np

from .fog_estimator import FogDensityEstimator
from .fog_model import FogLidarModel, FogLidarParams, alpha_from_level, mor_from_alpha
from .grid import LidarISM, RadarISM
from .mapbank import EXPERIMENT_MAPS, MapBank
from .metrics import Counts, MapError, dilate, map_error, prepare_scoring, score_prepared
from .pipeline import DEFAULT_ROUTE, SensorSetup
from .radar_model import RadarParams, simulate_radar
from .scenario import Scenario, rasterize
from .sim2d import OfflineWorld, follow_polyline, sensor_pose

PESSIMISTIC_RADAR = dict(p_detect=0.80, false_alarms_per_scan=6.0, p_ghost=0.10)


@dataclass
class MapResult:
    counts: Counts = field(default_factory=Counts)
    error: MapError = field(default_factory=MapError)
    first_detection: Dict[str, float] = field(default_factory=dict)
    frames: int = 0
    blocked: int = 0

    @property
    def false_block_fraction(self) -> float:
        return self.blocked / self.frames if self.frames else float("nan")

    @property
    def mean_first_detection(self) -> float:
        vals = [v for v in self.first_detection.values() if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")


@dataclass
class PairedResult:
    fog_level: int
    seed: int
    maps: Dict[str, MapResult]
    alpha_true: float
    alpha_trace: np.ndarray  # estimated alpha per LiDAR scan
    timing: dict

    @property
    def alpha_rmse(self) -> float:
        a = self.alpha_trace[self.alpha_trace.size // 10:]  # skip the first 10 % (start-up)
        return float(np.sqrt(np.mean((a - self.alpha_true) ** 2))) if a.size else float("nan")

    @property
    def visibility_estimate(self) -> float:
        a = float(np.median(self.alpha_trace[self.alpha_trace.size // 10:]))
        return mor_from_alpha(a) if a > 1e-3 else float("inf")


def run_paired(scenario: Scenario, fog_level: int = 0, seed: int = 0, maps: Iterable = EXPERIMENT_MAPS,
               speed: float = 1.0, route: np.ndarray | None = None, eval_range: float = 10.0,
               setup: SensorSetup | None = None, radar_params: RadarParams | None = None,
               fog_params: FogLidarParams | None = None, decay_tau: float = 15.0) -> PairedResult:
    setup = setup or SensorSetup()
    route = DEFAULT_ROUTE if route is None else np.asarray(route, dtype=float)
    fog = FogLidarModel(alpha_from_level(fog_level), fog_params)
    radar_nominal = radar_params or RadarParams()
    radar_pess = RadarParams(**{**radar_nominal.__dict__, **PESSIMISTIC_RADAR})
    g = scenario.grid
    bank = MapBank(list(maps), dict(origin_x=g.origin_x, origin_y=g.origin_y, width_m=g.width,
                                    height_m=g.height, resolution=g.resolution),
                   LidarISM(range_max=fog.p.range_max, max_free_range=fog.p.range_max,
                            noreturn_clear_range=fog.p.ref_range),
                   RadarISM(range_res=radar_nominal.range_res, azimuth_res_deg=radar_nominal.azimuth_res_deg,
                            fov_deg=radar_nominal.fov_deg, range_min=radar_nominal.range_min,
                            range_max=radar_nominal.range_max, max_free_range=radar_nominal.range_max),
                   fog_params)
    bank.set_true_alpha(fog.alpha)
    estimator = FogDensityEstimator(fog_params=fog_params)
    rng_fog = np.random.default_rng(seed)
    rng_radar = {"nominal": np.random.default_rng(seed + 17), "pessimistic": np.random.default_rng(seed + 29)}
    radar_by_source = {"nominal": radar_nominal, "pessimistic": radar_pess}
    world = OfflineWorld(scenario, np.random.default_rng(seed + 1000), jitter=True)
    static_gt = rasterize(scenario.static, g)
    lidar_angles = setup.lidar_angles()
    radar_angles = setup.radar_raw_angles(radar_nominal.fov_deg)
    length = float(np.sum(np.hypot(*np.diff(route, axis=0).T)))
    results = {name: MapResult() for name in bank.names()}
    gx, gy = g.mesh()
    fp = scenario.footprint
    half_width = 0.5 * (max(p[1] for p in fp) - min(p[1] for p in fp)) + 0.10
    front = max(p[0] for p in fp)

    dt = 1.0 / 60.0
    t = travelled = 0.0
    next_lidar = next_radar = next_eval = 0.0
    alpha_trace: List[float] = []
    while travelled < length:
        x, y, yaw = follow_polyline(route, travelled)
        world.step(dt, x, y)
        if t >= next_lidar:
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
            clean, refl = world.scan(sx, sy, syaw, lidar_angles, fog.p.range_max)
            clean = clean + rng_fog.normal(0.0, setup.lidar_range_noise, clean.size)
            ranges, intensity, _ = fog.apply(clean, refl, rng_fog)
            bank.set_estimated_alpha(estimator.update(ranges, intensity, 1.0 / setup.lidar_rate))
            alpha_trace.append(estimator.alpha)
            bank.update_lidar(sx, sy, syaw, lidar_angles, ranges, intensity)
            next_lidar += 1.0 / setup.lidar_rate
        if t >= next_radar:
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.radar_offset_x)
            raw, _ = world.scan(sx, sy, syaw, radar_angles, radar_nominal.range_max)
            for source in bank.radar_sources():
                scan = simulate_radar(radar_angles, raw, radar_by_source[source], rng_radar[source])
                bank.update_radar(source, sx, sy, syaw, scan.ranges, scan.azimuths)
            next_radar += 1.0 / setup.radar_rate
        if t >= next_eval:
            bank.decay(0.5, decay_tau)
            shapes = world.shapes()
            gt = static_gt | rasterize(shapes[len(scenario.static):], g)
            sx, sy, syaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
            frame = prepare_scoring(gt, g, sx, sy, syaw, setup.lidar_fov_deg, eval_range)
            lx = (gx - x) * np.cos(yaw) + (gy - y) * np.sin(yaw)
            ly = -(gx - x) * np.sin(yaw) + (gy - y) * np.cos(yaw)
            zone = (lx > front) & (lx < front + 1.0) & (np.abs(ly) < half_width) & ~dilate(gt, 2)
            targets = [s for s in shapes if s.furniture]
            for name in bank.names():
                est = bank[name].grid.occupied_mask()
                res = results[name]
                res.counts = res.counts + score_prepared(frame, est)
                res.error = res.error + map_error(frame, est)
                res.frames += 1
                res.blocked += int(np.any(est & zone))
                for shape in targets:
                    if shape.id in res.first_detection:
                        continue
                    dist = float(np.hypot(shape.x - x, shape.y - y))
                    ahead = (shape.x - x) * np.cos(yaw) + (shape.y - y) * np.sin(yaw) > 0.0
                    if ahead and dist <= 30.0 and np.any(est & dilate(rasterize([shape], g), 1)):
                        res.first_detection[shape.id] = dist
            next_eval += 0.5
        t += dt
        travelled += speed * dt
    for res in results.values():
        for shape in scenario.furniture:
            res.first_detection.setdefault(shape.id, float("nan"))
    return PairedResult(fog_level, seed, results, fog.alpha, np.asarray(alpha_trace), bank.timing_report())

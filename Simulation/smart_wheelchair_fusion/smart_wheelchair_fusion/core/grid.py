"""Log-odds occupancy grid and the two inverse sensor models.

Fusion happens here.  Each cell stores the log-odds of being occupied,

    L = log( p / (1 - p) ),

and every measurement of either sensor *adds* its evidence to the cells it
touches (binary Bayes filter, Elfes 1989; Thrun, Burgard and Fox 2005):

    L_new = clamp( L_old + w * l_sensor )

* ``l_sensor`` comes from the inverse sensor model of that sensor
  (positive for "occupied", negative for "free");
* ``w`` is the reliability weight of that sensor for that cell.  It is 1 in
  clear weather.  In fog the LiDAR weight is the product of two factors that
  both come from the fog model: the two-way transmittance exp(-2*alpha*r),
  and - for "occupied" evidence only - an echo confidence that is 0 for
  returns no stronger than a fog echo and 1 for clearly stronger ones;
* clamping bounds the certainty so the map can still change when the world
  does (clamping update policy, Hornung et al. 2013).

Because evidence is additive, the two sensors never have to arrive at the same
time or in a fixed order: each scan is integrated when it arrives, using the
pose of its own sensor at its own time stamp.

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fog_model import lidar_reliability, two_way_transmittance


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


@dataclass
class LidarISM:
    """Inverse sensor model of the LiDAR (values are the OctoMap defaults)."""

    l_occ: float = 0.85  # log-odds added to the cell of a return  (p = 0.70)
    l_free: float = -0.40  # log-odds added to cells a beam passed   (p = 0.40)
    range_min: float = 0.05
    range_max: float = 25.0
    max_free_range: float = 25.0  # never clear farther than this
    noreturn_clear_range: float = 8.0  # a beam without return clears up to here
    w_min: float = 0.05  # floor of the weather-dependent weight
    # Echo confidence (weather-adaptive mode): a return whose intensity is below
    # gate_low x the expected fog echo is treated as fog, above gate_high x as
    # a solid object, linear in between.
    gate_low: float = 1.5
    gate_high: float = 3.0


def echo_confidence(intensity, fog_echo_level: float, gate_low: float = 1.5, gate_high: float = 3.0):
    """Confidence (0..1) that a return of the given intensity is a solid object.

    ``fog_echo_level`` is the intensity the fog itself returns at the current
    fog level (FogLidarModel.phantom_margin(), in units of the detection
    threshold).  With no fog echo to compete with, every return is trusted.
    """
    intensity = np.asarray(intensity, dtype=float)
    if fog_echo_level <= 0.0:
        return np.ones(intensity.shape)
    ratio = intensity / fog_echo_level
    return np.clip((ratio - gate_low) / max(gate_high - gate_low, 1e-6), 0.0, 1.0)


@dataclass
class RadarISM:
    """Inverse sensor model of the radar: weaker evidence, wider footprint."""

    l_occ: float = 0.62  # p = 0.65
    l_free: float = -0.20  # p = 0.45
    range_res: float = 0.175
    azimuth_res_deg: float = 1.8
    fov_deg: float = 240.0
    range_min: float = 0.5
    range_max: float = 30.0
    max_free_range: float = 30.0
    noreturn_clear_range: float = 15.0  # an empty azimuth cell clears up to here
    weight: float = 1.0  # fog does not reduce radar reliability

    @property
    def azimuth_res(self) -> float:
        return float(np.deg2rad(self.azimuth_res_deg))

    @property
    def n_cells(self) -> int:
        return int(round(self.fov_deg / self.azimuth_res_deg))


class LogOddsGrid:
    """Fixed 2D grid in the map frame.  Arrays are indexed [iy, ix]."""

    def __init__(self, origin_x: float, origin_y: float, width_m: float, height_m: float,
                 resolution: float = 0.1, l_min: float = -2.0, l_max: float = 3.5,
                 occupied_probability: float = 0.70):
        self.res = float(resolution)
        self.ox = float(origin_x)
        self.oy = float(origin_y)
        self.nx = int(round(width_m / self.res))
        self.ny = int(round(height_m / self.res))
        self.l_min = float(l_min)
        self.l_max = float(l_max)
        self.l_occupied = logit(occupied_probability)
        self.L = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.observed = np.zeros((self.ny, self.nx), dtype=bool)

    # -------------------------------------------------------------- geometry
    def reset(self) -> None:
        self.L.fill(0.0)
        self.observed.fill(False)

    def cells_of(self, x, y) -> np.ndarray:
        """Flat indices of the cells containing the points (points outside are dropped)."""
        ix = np.floor((np.asarray(x) - self.ox) / self.res).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.oy) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.unique(iy[ok] * self.nx + ix[ok])

    def centres_of(self, flat_idx):
        iy, ix = np.divmod(np.asarray(flat_idx), self.nx)
        return self.ox + (ix + 0.5) * self.res, self.oy + (iy + 0.5) * self.res

    def cell_centre_mesh(self):
        x = self.ox + (np.arange(self.nx) + 0.5) * self.res
        y = self.oy + (np.arange(self.ny) + 0.5) * self.res
        return np.meshgrid(x, y)

    def trace(self, sx: float, sy: float, world_angles, free_dist) -> np.ndarray:
        """Flat indices of all cells crossed by rays of the given lengths."""
        world_angles = np.asarray(world_angles, dtype=float)
        free_dist = np.asarray(free_dist, dtype=float)
        if free_dist.size == 0 or not np.any(free_dist > 0.0):
            return np.empty(0, dtype=np.int64)
        step = 0.5 * self.res
        k_max = int(np.ceil(float(free_dist.max()) / step))
        s = (np.arange(k_max) + 0.5) * step
        mask = s[None, :] < free_dist[:, None]
        px = sx + np.cos(world_angles)[:, None] * s[None, :]
        py = sy + np.sin(world_angles)[:, None] * s[None, :]
        return self.cells_of(px[mask], py[mask])

    def _add(self, flat_idx, log_odds) -> None:
        if np.size(flat_idx) == 0:
            return
        flat = self.L.reshape(-1)
        flat[flat_idx] = np.clip(flat[flat_idx] + log_odds, self.l_min, self.l_max)
        self.observed.reshape(-1)[flat_idx] = True

    # ---------------------------------------------------------------- LiDAR
    def update_lidar(self, sx: float, sy: float, yaw: float, angles, ranges,
                     ism: LidarISM | None = None, *, alpha: float = 0.0,
                     adaptive: bool = False, clear_range: float | None = None,
                     intensities=None, fog_echo_level: float = 0.0) -> None:
        """Integrate one LiDAR scan taken at sensor pose (sx, sy, yaw).

        Standard model (``adaptive=False``): the cell of every return gains
        l_occ, every cell crossed before it gains l_free, a beam without return
        clears up to ``noreturn_clear_range``.  Within one scan "occupied"
        wins over "free" for the same cell, as in OctoMap.

        ``adaptive=True`` switches the weather-aware model on:

        * all evidence is weighted by exp(-2*alpha*r) (``lidar_reliability``);
        * "occupied" evidence is also weighted by the echo confidence, so a
          return that is no stronger than the fog echo expected at this fog
          level (``fog_echo_level``) adds almost nothing, while the cells in
          front of it are still cleared;
        * a beam without return only clears as far as a dark object could still
          have been detected in the current fog (``clear_range``), because
          beyond that range "no echo" no longer means "no object".
        """
        ism = ism or LidarISM()
        angles = np.asarray(angles, dtype=float)
        ranges = np.asarray(ranges, dtype=float)
        world = yaw + angles

        hit = np.isfinite(ranges) & (ranges >= ism.range_min) & (ranges <= ism.range_max)
        # +inf = nothing within range (REP 117); nan / -inf = invalid reading, ignored
        no_return = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges > ism.range_max))

        hx = sx + np.cos(world[hit]) * ranges[hit]
        hy = sy + np.sin(world[hit]) * ranges[hit]
        occ_idx = self.cells_of(hx, hy)

        free_dist = np.zeros(ranges.size)
        free_dist[hit] = np.maximum(ranges[hit] - self.res, 0.0)  # stop before the hit cell
        clear = ism.noreturn_clear_range
        if adaptive and clear_range is not None:
            clear = min(clear, float(clear_range))
        free_dist[no_return] = clear
        free_dist = np.minimum(free_dist, ism.max_free_range)
        free_idx = np.setdiff1d(self.trace(sx, sy, world, free_dist), occ_idx, assume_unique=True)

        if adaptive and alpha > 0.0:
            fx, fy = self.centres_of(free_idx)
            w_free = lidar_reliability(np.hypot(fx - sx, fy - sy), alpha, ism.w_min)
            cx, cy = self.centres_of(occ_idx)
            w_occ = two_way_transmittance(np.hypot(cx - sx, cy - sy), alpha)
            if intensities is not None and fog_echo_level > 0.0 and occ_idx.size:
                # best echo confidence among the beams that end in each cell
                conf = echo_confidence(np.asarray(intensities, dtype=float)[hit], fog_echo_level,
                                       ism.gate_low, ism.gate_high)
                ix = np.floor((hx - self.ox) / self.res).astype(np.int64)
                iy = np.floor((hy - self.oy) / self.res).astype(np.int64)
                inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
                best = np.zeros(self.nx * self.ny)
                np.maximum.at(best, iy[inside] * self.nx + ix[inside], conf[inside])
                w_occ = w_occ * best[occ_idx]
            w_occ = np.maximum(ism.w_min, w_occ)
        else:
            w_free = w_occ = 1.0
        self._add(free_idx, ism.l_free * w_free)
        self._add(occ_idx, ism.l_occ * w_occ)

    # ---------------------------------------------------------------- radar
    def update_radar(self, sx: float, sy: float, yaw: float, det_ranges, det_azimuths,
                     ism: RadarISM | None = None) -> None:
        """Integrate one radar detection list taken at sensor pose (sx, sy, yaw).

        A detection is not a point: the object lies somewhere inside one
        range-azimuth resolution cell, so occupied evidence is spread over the
        grid cells covered by that polar cell.  Free evidence is added along
        every azimuth cell up to its first detection.
        """
        ism = ism or RadarISM()
        det_r = np.asarray(det_ranges, dtype=float)
        det_a = np.asarray(det_azimuths, dtype=float)
        ok = np.isfinite(det_r) & (det_r >= ism.range_min) & (det_r <= ism.range_max)
        det_r, det_a = det_r[ok], det_a[ok]
        half_fov = np.deg2rad(ism.fov_deg) / 2.0

        if det_r.size:
            n_az = int(np.clip(np.ceil(ism.range_max * ism.azimuth_res / self.res) + 1, 3, 15))
            d_r = np.linspace(-0.5, 0.5, 3) * ism.range_res
            d_a = np.linspace(-0.5, 0.5, n_az) * ism.azimuth_res
            rr = det_r[:, None, None] + d_r[None, :, None]
            aa = yaw + det_a[:, None, None] + d_a[None, None, :]
            occ_idx = self.cells_of(sx + rr * np.cos(aa), sy + rr * np.sin(aa))
        else:
            occ_idx = np.empty(0, dtype=np.int64)

        first = np.full(ism.n_cells, np.inf)
        if det_r.size:
            cell = np.floor((det_a + half_fov) / ism.azimuth_res).astype(int)
            inside = (cell >= 0) & (cell < ism.n_cells)
            np.minimum.at(first, cell[inside], det_r[inside])
        free_dist = np.where(np.isfinite(first), first - ism.range_res, ism.noreturn_clear_range)
        free_dist = np.clip(free_dist, 0.0, ism.max_free_range)
        centres = -half_fov + (np.arange(ism.n_cells) + 0.5) * ism.azimuth_res
        sub = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0]) * ism.azimuth_res
        ray_angles = (yaw + centres[:, None] + sub[None, :]).reshape(-1)
        free_idx = self.trace(sx, sy, ray_angles, np.repeat(free_dist, sub.size))
        free_idx = np.setdiff1d(free_idx, occ_idx, assume_unique=True)

        self._add(free_idx, ism.l_free * ism.weight)
        self._add(occ_idx, ism.l_occ * ism.weight)

    # ------------------------------------------------------------- temporal
    def decay(self, dt: float, tau: float) -> None:
        """Let old evidence fade (time constant tau) so stale cells are forgotten."""
        if tau > 0.0 and dt > 0.0:
            self.L *= float(np.exp(-dt / tau))

    # --------------------------------------------------------------- output
    def probability(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.L.astype(np.float64)))

    def occupied_mask(self) -> np.ndarray:
        return self.L >= self.l_occupied

    def as_probability_int8(self) -> np.ndarray:
        """Row-major int8 array for nav_msgs/OccupancyGrid: 0..100, -1 = never observed."""
        out = np.rint(self.probability() * 100.0).astype(np.int8)
        out[~self.observed] = -1
        return out

    def as_trinary_int8(self) -> np.ndarray:
        """Row-major int8 array for the costmap: 100 occupied, 0 free, -1 never observed."""
        out = np.zeros((self.ny, self.nx), dtype=np.int8)
        out[self.occupied_mask()] = 100
        out[~self.observed] = -1
        return out

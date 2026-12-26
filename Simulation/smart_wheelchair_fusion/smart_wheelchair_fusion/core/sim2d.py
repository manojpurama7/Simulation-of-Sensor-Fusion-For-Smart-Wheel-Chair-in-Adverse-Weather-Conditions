"""Offline 2D world: exact ray casting against the scenario shapes.

This is *not* the simulation used for the study (that is Gazebo).  It exists so
the fog model, the radar model and the fusion code can be tested and previewed
on any computer in a few seconds, with the same scene geometry.

No ROS imports.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .scenario import Pedestrian, Scenario, Shape


def cast_rays(ox: float, oy: float, world_angles, shapes: Sequence[Shape], max_range: float):
    """Exact range of every ray to the nearest shape.

    Returns ``(ranges, hit)`` where ``hit`` is the index of the shape that was
    hit (-1 for no hit) and ranges are inf where nothing lies within max_range.
    """
    ang = np.asarray(world_angles, dtype=float)
    dx, dy = np.cos(ang), np.sin(ang)
    best = np.full(ang.size, np.inf)
    hit = np.full(ang.size, -1, dtype=int)
    for k, shape in enumerate(shapes):
        if shape.kind == "cylinder":
            fx, fy = ox - shape.x, oy - shape.y
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - shape.radius**2
            disc = b * b - c
            with np.errstate(invalid="ignore"):
                t = -b - np.sqrt(disc)
            t = np.where((disc >= 0.0) & (t > 0.0), t, np.inf)
        else:
            c, s = np.cos(shape.yaw), np.sin(shape.yaw)
            lx = c * (ox - shape.x) + s * (oy - shape.y)
            ly = -s * (ox - shape.x) + c * (oy - shape.y)
            ldx = c * dx + s * dy
            ldy = -s * dx + c * dy
            hx, hy = shape.sx / 2.0, shape.sy / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                tx1, tx2 = (-hx - lx) / ldx, (hx - lx) / ldx
                ty1, ty2 = (-hy - ly) / ldy, (hy - ly) / ldy
            # rays parallel to a slab: inside the slab -> never limiting, outside -> miss
            par_x = np.abs(ldx) < 1e-12
            par_y = np.abs(ldy) < 1e-12
            tx_lo = np.where(par_x, np.where(abs(lx) <= hx, -np.inf, np.inf), np.minimum(tx1, tx2))
            tx_hi = np.where(par_x, np.where(abs(lx) <= hx, np.inf, -np.inf), np.maximum(tx1, tx2))
            ty_lo = np.where(par_y, np.where(abs(ly) <= hy, -np.inf, np.inf), np.minimum(ty1, ty2))
            ty_hi = np.where(par_y, np.where(abs(ly) <= hy, np.inf, -np.inf), np.maximum(ty1, ty2))
            t_in = np.maximum(tx_lo, ty_lo)
            t_out = np.minimum(tx_hi, ty_hi)
            t = np.where((t_out >= t_in) & (t_out > 0.0), np.maximum(t_in, 0.0), np.inf)
        closer = t < best
        best[closer] = t[closer]
        hit[closer] = k
    out_of_range = best > max_range
    best[out_of_range] = np.inf
    hit[out_of_range] = -1
    return best, hit


class PedestrianState:
    """Kinematic pedestrian with the same rules as pedestrian_node.py."""

    def __init__(self, ped: Pedestrian, speed_scale: float = 1.0, trigger_shift: float = 0.0):
        self.ped = ped
        self.speed = ped.speed * speed_scale
        self.trigger_x = ped.trigger_x + trigger_shift
        self.walked = 0.0
        self.active = False

    @property
    def xy(self):
        return self.ped.position(self.walked)

    def step(self, dt: float, robot_x: float, robot_y: float, yield_distance: float = 0.9) -> None:
        if not self.active and robot_x >= self.trigger_x:
            self.active = True
        if not self.active or self.walked >= self.ped.length:
            return
        px, py = self.xy
        dx, dy = self.ped.direction
        ahead = (robot_x - px) * dx + (robot_y - py) * dy
        if ahead > 0.0 and np.hypot(robot_x - px, robot_y - py) < yield_distance:
            return  # the chair is right in front: wait
        self.walked = min(self.walked + self.speed * dt, self.ped.length)


class OfflineWorld:
    """Scenario plus moving pedestrians, with clean LiDAR / radar ray casting."""

    def __init__(self, scenario: Scenario, rng: np.random.Generator | None = None, jitter: bool = False):
        self.scenario = scenario
        rng = rng or np.random.default_rng(0)
        self.peds: List[PedestrianState] = []
        for ped in scenario.pedestrians:
            scale = float(rng.uniform(0.9, 1.1)) if jitter else 1.0
            shift = float(rng.uniform(-0.5, 0.5)) if jitter else 0.0
            self.peds.append(PedestrianState(ped, scale, shift))

    def shapes(self) -> List[Shape]:
        return list(self.scenario.static) + [p.ped.shape_at(*p.xy) for p in self.peds]

    def step(self, dt: float, robot_x: float, robot_y: float) -> None:
        for ped in self.peds:
            ped.step(dt, robot_x, robot_y)

    def scan(self, sx: float, sy: float, yaw: float, angles, max_range: float):
        """Clean scan from sensor pose; returns (ranges, reflectivity per beam)."""
        shapes = self.shapes()
        ranges, hit = cast_rays(sx, sy, yaw + np.asarray(angles), shapes, max_range)
        refl = np.array([shapes[k].reflectivity if k >= 0 else 0.0 for k in hit])
        return ranges, refl


def sensor_pose(x: float, y: float, yaw: float, offset_x: float, offset_y: float = 0.0):
    """Map-frame pose of a sensor mounted at (offset_x, offset_y) in base_link."""
    c, s = np.cos(yaw), np.sin(yaw)
    return x + c * offset_x - s * offset_y, y + s * offset_x + c * offset_y, yaw


def follow_polyline(points: np.ndarray, distance: float):
    """Pose (x, y, yaw) after travelling ``distance`` along a polyline."""
    seg = np.diff(points, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.r_[0.0, np.cumsum(seg_len)]
    d = float(np.clip(distance, 0.0, cum[-1]))
    k = int(min(np.searchsorted(cum, d, side="right") - 1, seg_len.size - 1))
    t = (d - cum[k]) / max(seg_len[k], 1e-9)
    x, y = points[k] + t * seg[k]
    return float(x), float(y), float(np.arctan2(seg[k, 1], seg[k, 0]))

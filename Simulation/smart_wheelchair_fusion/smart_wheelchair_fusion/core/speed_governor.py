"""Speed governor: the wheelchair slows down when something unexpected is close.

The chair knows the site plan of the campus (walls, hedges, fences, street
furniture) from the scenario file, the way a service robot knows the floor
plan of its building.  Every occupied cell of the map Nav2 drives on that lies
on the footpath but not on the site plan is unexpected: a pedestrian, or a
ghost obstacle that the fog put into the map.  The closer the nearest
unexpected cell ahead of the chair, the lower the speed:

    gap >= slow_from     100 % of the normal speed
    gap <= slowest_at    min_percent
    in between           linear

``gap`` is the distance between the cell and the wheelchair footprint.  Only
cells ahead of the drive axle count, so a person behind the chair does not
slow it down.  The speed comes back gradually (recover_rate, percent per
second) and drops at once.

The governor only lowers the speed limit (nav2_msgs/SpeedLimit, applied by
Nav2's controller_server).  Stopping stays with the controller: Regulated Pure
Pursuit stops the chair when a collision is imminent.  The pedestrians' true
positions are never used; the governor sees exactly the map Nav2 sees.

No ROS imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .metrics import dilate
from .scenario import GridSpec, Scenario, drivable_mask, footprint_box, rasterize


@dataclass
class GovernorSettings:
    slow_from: float = 3.0      # m, gap at which the chair starts to slow down
    slowest_at: float = 0.5     # m, gap at which it has reached min_percent
    min_percent: float = 35.0   # % of the normal speed (desired_linear_vel of the controller)
    edge_margin: float = 0.2    # m along the edge of the footpath that is ignored (walls, hedges)
    plan_margin: float = 0.3    # m around site-plan objects that still counts as that object
    recover_rate: float = 40.0  # % per second when the speed comes back

    def check(self) -> None:
        if not 0.0 <= self.slowest_at < self.slow_from:
            raise ValueError("speed governor: need 0 <= slowest_at < slow_from")
        if not 0.0 < self.min_percent <= 100.0:
            raise ValueError("speed governor: min_percent must be in (0, 100]")
        if self.recover_rate <= 0.0:
            raise ValueError("speed governor: recover_rate must be positive")


def speed_percent(gap: float, settings: GovernorSettings) -> float:
    """Speed limit in percent for the gap (m) to the nearest unexpected obstacle."""
    if not math.isfinite(gap) or gap >= settings.slow_from:
        return 100.0
    if gap <= settings.slowest_at:
        return float(settings.min_percent)
    share = (gap - settings.slowest_at) / (settings.slow_from - settings.slowest_at)
    return float(settings.min_percent + (100.0 - settings.min_percent) * share)


def smooth(previous: float, target: float, dt: float, rate: float) -> float:
    """Drop to a lower limit at once; rise towards a higher one by at most rate * dt."""
    if target <= previous:
        return float(target)
    return float(min(target, previous + rate * max(dt, 0.0)))


class SpeedGovernor:
    """Finds the nearest unexpected obstacle ahead of the chair in an occupancy grid."""

    def __init__(self, scenario: Scenario, settings: GovernorSettings, origin_x: float, origin_y: float,
                 resolution: float, nx: int, ny: int) -> None:
        settings.check()
        self.settings = settings
        self.geometry = (float(origin_x), float(origin_y), float(resolution), int(nx), int(ny))
        grid = GridSpec(float(origin_x), float(origin_y), nx * resolution, ny * resolution, float(resolution))
        on_path = drivable_mask(scenario.strips, origin_x, origin_y, resolution, nx, ny)
        k_edge = int(round(settings.edge_margin / resolution))
        inner = ~dilate(~on_path, k_edge) if k_edge > 0 else on_path
        plan = rasterize([s for s in scenario.static if s.mapped], grid)
        k_plan = int(round(settings.plan_margin / resolution))
        known = dilate(plan, k_plan) if k_plan > 0 else plan
        self.watch = inner & ~known  # cells where an obstacle is unexpected
        cx, cy, sx, sy = footprint_box(scenario.footprint)
        self.box = (cx - sx / 2.0, cx + sx / 2.0, cy - sy / 2.0, cy + sy / 2.0)  # x0, x1, y0, y1 in base_link
        self.xs = origin_x + (np.arange(nx) + 0.5) * resolution
        self.ys = origin_y + (np.arange(ny) + 0.5) * resolution
        self.reach = settings.slow_from + float(max(abs(v) for v in self.box)) + 2.0 * resolution
        self.last_cell = None  # map (x, y) of the nearest unexpected cell of the last call

    def matches(self, origin_x: float, origin_y: float, resolution: float, nx: int, ny: int) -> bool:
        ox, oy, res, gx, gy = self.geometry
        return (gx, gy) == (int(nx), int(ny)) and abs(res - resolution) < 1e-6 \
            and abs(ox - origin_x) < 1e-6 and abs(oy - origin_y) < 1e-6

    def nearest_gap(self, occupied: np.ndarray, x: float, y: float, yaw: float) -> Tuple[float, int]:
        """(gap in m, number of unexpected cells within slow_from) for the chair at (x, y, yaw).

        ``occupied`` is a boolean grid (rows = y) of the same geometry.  The gap
        is inf when nothing unexpected is ahead.
        """
        ox, oy, res, nx, ny = self.geometry
        self.last_cell = None
        i0 = max(int(math.floor((x - self.reach - ox) / res)), 0)
        i1 = min(int(math.floor((x + self.reach - ox) / res)) + 1, nx)
        j0 = max(int(math.floor((y - self.reach - oy) / res)), 0)
        j1 = min(int(math.floor((y + self.reach - oy) / res)) + 1, ny)
        if i0 >= i1 or j0 >= j1:
            return math.inf, 0
        jj, ii = np.nonzero(occupied[j0:j1, i0:i1] & self.watch[j0:j1, i0:i1])
        if jj.size == 0:
            return math.inf, 0
        px = self.xs[i0 + ii] - x
        py = self.ys[j0 + jj] - y
        c, s = math.cos(yaw), math.sin(yaw)
        lx = c * px + s * py
        ly = -s * px + c * py
        ahead = lx >= 0.0
        if not np.any(ahead):
            return math.inf, 0
        lx, ly = lx[ahead], ly[ahead]
        x0, x1, y0, y1 = self.box
        dx = np.maximum(np.maximum(x0 - lx, lx - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - ly, ly - y1), 0.0)
        gap = np.maximum(np.hypot(dx, dy) - 0.5 * res, 0.0)
        k = int(np.argmin(gap))
        self.last_cell = (float(px[ahead][k] + x), float(py[ahead][k] + y))
        near = int(np.count_nonzero(gap < self.settings.slow_from))
        return float(gap[k]), near

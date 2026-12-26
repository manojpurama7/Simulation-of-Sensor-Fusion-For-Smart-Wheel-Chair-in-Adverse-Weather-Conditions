"""Evaluation measures for the fused occupancy grid.

Perception is scored cell by cell against the ground-truth map of the scene,
but only where the sensors could have seen something:

* a planar range sensor sees the *surface* of an obstacle, not its inside, so
  recall is counted on ground-truth surface cells that are in line of sight;
* a one-cell tolerance absorbs discretisation (the radar cell alone is wider
  than a grid cell).

Counts are returned, not ratios, so a run can be summarised by summing counts
over time (micro-average), which stays well defined when a single frame has no
obstacle in view.

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scenario import GridSpec


def dilate(mask: np.ndarray, n: int = 1) -> np.ndarray:
    """Binary dilation with the 8-neighbourhood, repeated n times (pure NumPy)."""
    out = mask.copy()
    for _ in range(max(0, int(n))):
        padded = np.pad(out, 1)
        acc = np.zeros_like(out)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc |= padded[dy:dy + out.shape[0], dx:dx + out.shape[1]]
        out = acc
    return out


def visible_cells(gt_occ: np.ndarray, grid: GridSpec, sx: float, sy: float, yaw: float,
                  fov_deg: float = 240.0, max_range: float = 10.0, n_rays: int = 961):
    """Cells a perfect planar sensor at (sx, sy, yaw) would observe.

    Returns two masks: free cells crossed before the first obstacle of each ray,
    and the first obstacle cell of each ray (visible surface).
    """
    res = grid.resolution
    half = np.deg2rad(fov_deg) / 2.0
    ang = yaw + np.linspace(-half, half, n_rays)
    s = (np.arange(int(np.ceil(max_range / (0.5 * res)))) + 0.5) * 0.5 * res
    px = sx + np.cos(ang)[:, None] * s[None, :]
    py = sy + np.sin(ang)[:, None] * s[None, :]
    ix = np.floor((px - grid.origin_x) / res).astype(int)
    iy = np.floor((py - grid.origin_y) / res).astype(int)
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    occ = np.zeros(px.shape, dtype=bool)
    occ[inside] = gt_occ[iy[inside], ix[inside]]
    blocked = occ | ~inside  # leaving the grid also ends the ray
    first = np.where(blocked.any(axis=1), blocked.argmax(axis=1), s.size)
    k = np.arange(s.size)[None, :]
    before = (k < first[:, None]) & inside
    at_hit = (k == first[:, None]) & inside & occ

    vis_free = np.zeros_like(gt_occ)
    vis_occ = np.zeros_like(gt_occ)
    vis_free[iy[before], ix[before]] = True
    vis_occ[iy[at_hit], ix[at_hit]] = True
    vis_free &= ~gt_occ
    return vis_free, vis_occ


def sector_mask(grid: GridSpec, sx: float, sy: float, yaw: float, fov_deg: float, max_range: float):
    """Cells inside the evaluated sector in front of the sensor."""
    gx, gy = grid.mesh()
    dx, dy = gx - sx, gy - sy
    bearing = np.arctan2(dy, dx) - yaw
    bearing = np.arctan2(np.sin(bearing), np.cos(bearing))
    return (np.hypot(dx, dy) <= max_range) & (np.abs(bearing) <= np.deg2rad(fov_deg) / 2.0)


@dataclass
class Counts:
    tp_recall: int = 0  # visible ground-truth surface cells that were found
    fn: int = 0  # visible ground-truth surface cells that were missed
    tp_precision: int = 0  # reported cells that lie on a real obstacle
    fp: int = 0  # reported cells with no obstacle nearby
    tn: int = 0  # visible free cells correctly not reported
    fp_free: int = 0  # visible free cells wrongly reported

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def as_tuple(self):
        return (self.tp_recall, self.fn, self.tp_precision, self.fp, self.tn, self.fp_free)

    @property
    def precision(self) -> float:
        n = self.tp_precision + self.fp
        return self.tp_precision / n if n else float("nan")

    @property
    def recall(self) -> float:
        n = self.tp_recall + self.fn
        return self.tp_recall / n if n else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if not np.isfinite(p) or not np.isfinite(r) or (p + r) == 0.0:
            return float("nan")
        return 2.0 * p * r / (p + r)

    @property
    def accuracy(self) -> float:
        n = self.tp_recall + self.fn + self.tn + self.fp_free
        return (self.tp_recall + self.tn) / n if n else float("nan")


@dataclass
class ScoringFrame:
    """Everything about one evaluation frame that does not depend on the map being scored.

    Computing it once and scoring several maps against it (``score_prepared``)
    is what makes the paired evaluation of many maps per frame cheap.
    """

    sector: np.ndarray  # cells inside the evaluated sector
    vis_free: np.ndarray  # free cells the sensor could see
    vis_occ: np.ndarray  # obstacle surface cells the sensor could see
    near_gt: np.ndarray  # true obstacles grown by the tolerance
    clear_free: np.ndarray  # visible free cells outside the tolerance band
    tolerance_cells: int
    dist_to_obstacle: np.ndarray = None  # metres from every cell to the nearest true obstacle


def prepare_scoring(gt_occ: np.ndarray, grid: GridSpec, sx: float, sy: float, yaw: float,
                    fov_deg: float = 240.0, max_range: float = 10.0, tolerance_cells: int = 1,
                    with_distance: bool = True) -> ScoringFrame:
    vis_free, vis_occ = visible_cells(gt_occ, grid, sx, sy, yaw, fov_deg, max_range)
    sector = sector_mask(grid, sx, sy, yaw, fov_deg, max_range)
    near_gt = dilate(gt_occ, tolerance_cells)
    dist = obstacle_distance(gt_occ, grid.resolution) if with_distance else None
    return ScoringFrame(sector, vis_free, vis_occ, near_gt, vis_free & ~near_gt, int(tolerance_cells), dist)


def score_prepared(frame: ScoringFrame, est_occ: np.ndarray) -> Counts:
    """Counts of one estimated occupied mask against a prepared frame."""
    est = est_occ & frame.sector
    near_est = dilate(est_occ, frame.tolerance_cells)
    tp_recall = int(np.count_nonzero(frame.vis_occ & near_est))
    tp_precision = int(np.count_nonzero(est & frame.near_gt))
    return Counts(
        tp_recall=tp_recall,
        fn=int(np.count_nonzero(frame.vis_occ)) - tp_recall,
        tp_precision=tp_precision,
        fp=int(np.count_nonzero(est)) - tp_precision,
        tn=int(np.count_nonzero(frame.clear_free & ~est_occ)),
        fp_free=int(np.count_nonzero(frame.clear_free & est_occ)),
    )


def score_grid(est_occ: np.ndarray, gt_occ: np.ndarray, grid: GridSpec, sx: float, sy: float,
               yaw: float, fov_deg: float = 240.0, max_range: float = 10.0,
               tolerance_cells: int = 1) -> Counts:
    """Compare an estimated occupied mask with ground truth around the sensor."""
    frame = prepare_scoring(gt_occ, grid, sx, sy, yaw, fov_deg, max_range, tolerance_cells,
                            with_distance=False)
    return score_prepared(frame, est_occ)


# ------------------------------------------------------------------ map error (RMSE)
def obstacle_distance(gt_occ: np.ndarray, resolution: float) -> np.ndarray:
    """Distance [m] from every cell to the nearest true obstacle cell.

    Uses SciPy's exact Euclidean distance transform when available and a
    chamfer (3-4) approximation in pure NumPy otherwise (error < 8 %).
    """
    if not np.any(gt_occ):
        return np.full(gt_occ.shape, np.inf)
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~gt_occ) * float(resolution)
    except ImportError:  # pragma: no cover - SciPy is installed on the target system
        big = 1e9
        d = np.where(gt_occ, 0.0, big)
        ny, nx = d.shape
        for _ in range(2):  # two forward/backward passes are enough for convex-ish layouts
            for iy in range(ny):
                row = d[iy]
                if iy > 0:
                    up = d[iy - 1]
                    row = np.minimum(row, up + 3.0)
                    row[1:] = np.minimum(row[1:], up[:-1] + 4.0)
                    row[:-1] = np.minimum(row[:-1], up[1:] + 4.0)
                for ix in range(1, nx):
                    row[ix] = min(row[ix], row[ix - 1] + 3.0)
                d[iy] = row
            for iy in range(ny - 1, -1, -1):
                row = d[iy]
                if iy < ny - 1:
                    dn = d[iy + 1]
                    row = np.minimum(row, dn + 3.0)
                    row[1:] = np.minimum(row[1:], dn[:-1] + 4.0)
                    row[:-1] = np.minimum(row[:-1], dn[1:] + 4.0)
                for ix in range(nx - 2, -1, -1):
                    row[ix] = min(row[ix], row[ix + 1] + 3.0)
                d[iy] = row
        return d / 3.0 * float(resolution)


@dataclass
class MapError:
    """Running sums for the obstacle-position error of the reported obstacle cells."""

    sq_sum: float = 0.0
    abs_sum: float = 0.0
    n: int = 0
    max: float = 0.0

    def __add__(self, other: "MapError") -> "MapError":
        return MapError(self.sq_sum + other.sq_sum, self.abs_sum + other.abs_sum, self.n + other.n,
                        max(self.max, other.max))

    @property
    def rmse(self) -> float:
        return float(np.sqrt(self.sq_sum / self.n)) if self.n else float("nan")

    @property
    def mean(self) -> float:
        return self.abs_sum / self.n if self.n else float("nan")


def map_error(frame: ScoringFrame, est_occ: np.ndarray, cap: float = 5.0) -> MapError:
    """Distance of every reported obstacle cell in the sector to the nearest real obstacle.

    0 for a perfect map; a phantom obstacle 2 m from anything real adds 2 m.
    Distances are capped at ``cap`` metres so one far-away blunder cannot dominate.
    """
    if frame.dist_to_obstacle is None:
        raise ValueError("prepare_scoring(..., with_distance=True) is needed for the map error")
    d = frame.dist_to_obstacle[est_occ & frame.sector]
    if d.size == 0:
        return MapError()
    d = np.minimum(d, cap)
    return MapError(float(np.sum(d * d)), float(np.sum(d)), int(d.size), float(d.max()))


def success_weighted_path_length(success: bool, path_length: float, shortest: float) -> float:
    """SPL of Anderson et al. (2018) for one episode."""
    if not success or path_length <= 0.0:
        return 0.0
    return shortest / max(path_length, shortest)

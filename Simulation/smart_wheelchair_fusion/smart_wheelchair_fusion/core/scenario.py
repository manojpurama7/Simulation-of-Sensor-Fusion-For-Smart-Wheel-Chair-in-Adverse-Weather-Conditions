"""Scenario description: obstacles, pedestrians, robot start/goal, ground truth.

One YAML file (config/scenario_campus_footpath.yaml) describes the test scene.
From it we derive

* the Gazebo world (world_gen.py),
* the ground-truth occupancy map and clearances used for evaluation,
* the offline 2D ray caster used for tests and previews (sim2d.py).

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np
import yaml


@dataclass
class Shape:
    """A vertical prism seen from above: an oriented box or a cylinder."""

    id: str
    kind: str  # "box" or "cylinder"
    x: float
    y: float
    yaw: float = 0.0
    sx: float = 0.0  # box size along its own x axis
    sy: float = 0.0  # box size along its own y axis
    radius: float = 0.0
    height: float = 1.0
    reflectivity: float = 0.3
    color: Tuple[float, float, float] = (0.6, 0.6, 0.6)
    furniture: bool = False
    mapped: bool = True  # part of the site plan the wheelchair knows (False: a person)

    def moved(self, x: float, y: float) -> "Shape":
        return Shape(self.id, self.kind, x, y, self.yaw, self.sx, self.sy, self.radius,
                     self.height, self.reflectivity, self.color, self.furniture, self.mapped)


@dataclass
class Pedestrian:
    id: str
    start: Tuple[float, float]
    end: Tuple[float, float]
    speed: float = 1.2
    trigger_distance: float = 5.0
    radius: float = 0.25
    height: float = 1.7
    reflectivity: float = 0.1
    color: Tuple[float, float, float] = (0.8, 0.2, 0.2)

    @property
    def length(self) -> float:
        return float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))

    @property
    def direction(self) -> Tuple[float, float]:
        d = max(self.length, 1e-9)
        return ((self.end[0] - self.start[0]) / d, (self.end[1] - self.start[1]) / d)

    @property
    def trigger_x(self) -> float:
        """Robot x coordinate at which this pedestrian starts walking."""
        return min(self.start[0], self.end[0]) - self.trigger_distance

    def position(self, walked: float) -> Tuple[float, float]:
        s = float(np.clip(walked, 0.0, self.length))
        dx, dy = self.direction
        return self.start[0] + dx * s, self.start[1] + dy * s

    def shape_at(self, x: float, y: float) -> Shape:
        return Shape(self.id, "cylinder", x, y, radius=self.radius, height=self.height,
                     reflectivity=self.reflectivity, color=self.color, furniture=True, mapped=False)


@dataclass
class GridSpec:
    origin_x: float
    origin_y: float
    width: float
    height: float
    resolution: float

    @property
    def nx(self) -> int:
        return int(round(self.width / self.resolution))

    @property
    def ny(self) -> int:
        return int(round(self.height / self.resolution))

    def mesh(self):
        x = self.origin_x + (np.arange(self.nx) + 0.5) * self.resolution
        y = self.origin_y + (np.arange(self.ny) + 0.5) * self.resolution
        return np.meshgrid(x, y)


@dataclass
class Scenario:
    name: str
    description: str
    grid: GridSpec
    start: Tuple[float, float, float]
    goal: Tuple[float, float, float]
    footprint: List[Tuple[float, float]]
    static: List[Shape] = field(default_factory=list)
    pedestrians: List[Pedestrian] = field(default_factory=list)
    strips: List[dict] = field(default_factory=list)

    @property
    def furniture(self) -> List[Shape]:
        return [s for s in self.static if s.furniture]

    @property
    def straight_line_distance(self) -> float:
        return float(np.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1]))


def load_scenario(path: str) -> Scenario:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    g = raw["grid"]
    grid = GridSpec(float(g["origin"][0]), float(g["origin"][1]), float(g["size"][0]),
                    float(g["size"][1]), float(g["resolution"]))
    static = []
    for item in raw.get("static", []):
        kind = item["type"]
        if kind not in ("box", "cylinder"):
            raise ValueError(f"unknown shape type {kind!r} for {item.get('id')}")
        size = item.get("size", [0.0, 0.0])
        static.append(Shape(
            id=str(item["id"]), kind=kind, x=float(item["center"][0]), y=float(item["center"][1]),
            yaw=float(item.get("yaw", 0.0)), sx=float(size[0]), sy=float(size[1]),
            radius=float(item.get("radius", 0.0)), height=float(item.get("height", 1.0)),
            reflectivity=float(item.get("reflectivity", 0.3)),
            color=tuple(float(c) for c in item.get("color", (0.6, 0.6, 0.6))),
            furniture=bool(item.get("furniture", False)), mapped=bool(item.get("mapped", True))))
    peds = []
    for item in raw.get("pedestrians", []):
        peds.append(Pedestrian(
            id=str(item["id"]), start=(float(item["start"][0]), float(item["start"][1])),
            end=(float(item["end"][0]), float(item["end"][1])), speed=float(item.get("speed", 1.2)),
            trigger_distance=float(item.get("trigger_distance", 5.0)),
            radius=float(item.get("radius", 0.25)), height=float(item.get("height", 1.7)),
            reflectivity=float(item.get("reflectivity", 0.1)),
            color=tuple(float(c) for c in item.get("color", (0.8, 0.2, 0.2)))))
    robot = raw["robot"]
    return Scenario(
        name=str(raw.get("name", "scenario")), description=str(raw.get("description", "")),
        grid=grid, start=tuple(float(v) for v in robot["start"]),
        goal=tuple(float(v) for v in robot["goal"]),
        footprint=[(float(p[0]), float(p[1])) for p in robot["footprint"]],
        static=static, pedestrians=peds, strips=list(raw.get("path", {}).get("strips", [])))


# ----------------------------------------------------------------- geometry
def drivable_mask(strips: Sequence[dict], origin_x: float, origin_y: float, resolution: float,
                  nx: int, ny: int) -> np.ndarray:
    """True for every cell whose centre lies on a paved strip (where the wheelchair may drive).

    The lawn and everything outside the paving is not drivable.  Nav2 gets the
    rest of the grid as a keep-out mask, so the planner cannot take a short
    cut across the lawn.  Strips are axis-aligned boxes {center, size}.
    """
    xs = origin_x + (np.arange(nx) + 0.5) * resolution
    ys = origin_y + (np.arange(ny) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    inside = np.zeros((ny, nx), dtype=bool)
    for strip in strips:
        (cx, cy), (sx, sy) = strip["center"], strip["size"]
        inside |= ((np.abs(gx - float(cx)) <= float(sx) / 2.0 + 1e-9)
                   & (np.abs(gy - float(cy)) <= float(sy) / 2.0 + 1e-9))
    return inside


def signed_distance(px, py, shape: Shape):
    """Signed distance from points to the outline of a shape (negative inside)."""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    dx, dy = px - shape.x, py - shape.y
    if shape.kind == "cylinder":
        return np.hypot(dx, dy) - shape.radius
    c, s = np.cos(shape.yaw), np.sin(shape.yaw)
    qx = np.abs(c * dx + s * dy) - shape.sx / 2.0
    qy = np.abs(-s * dx + c * dy) - shape.sy / 2.0
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside


def rasterize(shapes: Sequence[Shape], grid: GridSpec) -> np.ndarray:
    """Ground-truth occupancy: a cell is occupied if a shape reaches its centre region."""
    gx, gy = grid.mesh()
    occ = np.zeros(gx.shape, dtype=bool)
    reach = 0.5 * grid.resolution
    for shape in shapes:
        ext = max(shape.radius, 0.5 * float(np.hypot(shape.sx, shape.sy))) + grid.resolution
        ix0 = max(int((shape.x - ext - grid.origin_x) / grid.resolution), 0)
        ix1 = min(int((shape.x + ext - grid.origin_x) / grid.resolution) + 1, grid.nx)
        iy0 = max(int((shape.y - ext - grid.origin_y) / grid.resolution), 0)
        iy1 = min(int((shape.y + ext - grid.origin_y) / grid.resolution) + 1, grid.ny)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        sub = signed_distance(gx[iy0:iy1, ix0:ix1], gy[iy0:iy1, ix0:ix1], shape) <= reach
        occ[iy0:iy1, ix0:ix1] |= sub
    return occ


def outline_points(shape: Shape, spacing: float = 0.05) -> np.ndarray:
    """Points on the outline of a shape, shape (N, 2)."""
    if shape.kind == "cylinder":
        n = max(12, int(np.ceil(2.0 * np.pi * shape.radius / spacing)))
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return np.c_[shape.x + shape.radius * np.cos(t), shape.y + shape.radius * np.sin(t)]
    hx, hy = shape.sx / 2.0, shape.sy / 2.0
    corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy], [hx, hy]])
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        pts.append(a + (b - a) * np.linspace(0.0, 1.0, n, endpoint=False)[:, None])
    local = np.vstack(pts)
    c, s = np.cos(shape.yaw), np.sin(shape.yaw)
    return np.c_[shape.x + c * local[:, 0] - s * local[:, 1], shape.y + s * local[:, 0] + c * local[:, 1]]


def footprint_box(footprint: Sequence[Tuple[float, float]]):
    """Bounding box of the robot footprint in base_link: (cx, cy, size_x, size_y)."""
    pts = np.asarray(footprint, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, hi[0] - lo[0], hi[1] - lo[1]


def footprint_shape(x: float, y: float, yaw: float, footprint) -> Shape:
    """The (rectangular) robot footprint as a box shape in the map frame."""
    cx, cy, sx, sy = footprint_box(footprint)
    c, s = np.cos(yaw), np.sin(yaw)
    return Shape("robot", "box", x + c * cx - s * cy, y + s * cx + c * cy, yaw, sx, sy)


def clearance(robot: Shape, obstacle: Shape, obstacle_outline: np.ndarray | None = None) -> float:
    """Smallest gap between the robot footprint and an obstacle (<= 0 means contact)."""
    d1 = float(np.min(signed_distance(*outline_points(robot, 0.05).T, obstacle)))
    pts = outline_points(obstacle, 0.05) if obstacle_outline is None else obstacle_outline
    d2 = float(np.min(signed_distance(pts[:, 0], pts[:, 1], robot)))
    return min(d1, d2)

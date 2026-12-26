"""Several occupancy grids fed with exactly the same sensor data.

Why
---
To compare perception methods fairly, every method should see the *same*
scans: same fog echoes, same radar false alarms, same pedestrians.  The map
bank keeps one log-odds grid per method ("map") and feeds every incoming scan
to all of them.  One Gazebo run then evaluates all methods at once (a paired
comparison), while Nav2 drives on one of them.

Map names
---------
A map is a perception mode (see core/pipeline.py, MODES), optionally with one
variant after an "@":

    fused_adaptive                      proposed method, fog density known
    lidar_only                          baseline
    fused_adaptive@fog_estimated        fog density estimated by the wheelchair itself
    fused_adaptive@alpha_x0.5           sensitivity: fusion assumes half the true fog density
    fused_adaptive@alpha_x2             sensitivity: ... twice the true fog density
    fused_adaptive@radar_pessimistic    sensitivity: worse radar (separate radar stream)

ROS topic names may not contain "@" or ".", so ``topic_name`` turns the map
name into a valid topic name ("fused_adaptive@alpha_x0.5" ->
"fused_adaptive__alpha_x0p5").

No ROS imports.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .fog_model import FogLidarModel, FogLidarParams
from .grid import LidarISM, LogOddsGrid, RadarISM
from .pipeline import MODES

DEFAULT_MAPS = ["fused_adaptive", "lidar_only", "lidar_adaptive", "radar_only", "fused_naive"]
EXPERIMENT_MAPS = DEFAULT_MAPS + ["fused_adaptive@fog_estimated", "fused_adaptive@alpha_x0.5",
                                  "fused_adaptive@alpha_x2", "fused_adaptive@radar_pessimistic"]


@dataclass(frozen=True)
class MapSpec:
    name: str
    mode: str
    alpha_scale: float = 1.0
    fog_source: str = "true"  # "true" | "estimated"
    radar_source: str = "nominal"  # "nominal" | "pessimistic"

    @property
    def use_lidar(self) -> bool:
        return MODES[self.mode][0]

    @property
    def use_radar(self) -> bool:
        return MODES[self.mode][1]

    @property
    def adaptive(self) -> bool:
        return MODES[self.mode][2]

    @property
    def topic(self) -> str:
        return topic_name(self.name)


def topic_name(name: str) -> str:
    """Valid ROS topic token for a map name."""
    out = name.strip().replace("@", "__").replace("+", "__").replace(".", "p").replace("-", "m")
    out = re.sub(r"[^A-Za-z0-9_]", "_", out)
    if not out or out[0].isdigit():
        out = "m_" + out
    return out


def parse_map_spec(text: str) -> MapSpec:
    """Turn 'mode' or 'mode@variant' into a MapSpec (raises ValueError if invalid)."""
    name = str(text).strip()
    base, _, variant = name.partition("@")
    if base not in MODES:
        raise ValueError(f"unknown perception mode {base!r} in map {name!r}; valid: {sorted(MODES)}")
    alpha_scale, fog_source, radar_source = 1.0, "true", "nominal"
    for part in [v for v in variant.split("+") if v] if variant else []:
        if part.startswith("alpha_x"):
            try:
                alpha_scale = float(part[len("alpha_x"):])
            except ValueError as exc:
                raise ValueError(f"bad alpha scale in map {name!r}") from exc
            if alpha_scale < 0.0:
                raise ValueError(f"alpha scale must be >= 0 in map {name!r}")
        elif part == "fog_estimated":
            fog_source = "estimated"
        elif part == "radar_pessimistic":
            radar_source = "pessimistic"
        else:
            raise ValueError(f"unknown variant {part!r} in map {name!r} "
                             "(use alpha_x<k>, fog_estimated or radar_pessimistic)")
    use_lidar, use_radar, adaptive = MODES[base]
    if (alpha_scale != 1.0 or fog_source != "true") and not adaptive:
        raise ValueError(f"map {name!r}: fog variants need a weather-adaptive mode")
    if radar_source != "nominal" and not use_radar:
        raise ValueError(f"map {name!r}: radar variant needs a mode that uses the radar")
    return MapSpec(name, base, alpha_scale, fog_source, radar_source)


class FogBelief:
    """Fog-dependent constants of the LiDAR model, cached per fog density.

    For an assumed fog density alpha the fusion needs
      * how far a beam without echo can still be trusted ("clear range"), and
      * how strong a pure fog echo is (threshold units).
    alpha is rounded to ``step`` so that a continuously changing estimate does
    not rebuild the fog model for every scan.
    """

    def __init__(self, fog_params: FogLidarParams | None = None, step: float = 0.0025):
        self.fog_params = fog_params or FogLidarParams()
        self.step = float(step)
        self._cache: Dict[float, Tuple[float, float]] = {}

    def get(self, alpha: float) -> Tuple[float, float, float]:
        a = max(0.0, float(alpha))
        q = round(round(a / self.step) * self.step, 6) if self.step > 0.0 else a
        if q not in self._cache:
            model = FogLidarModel(q, self.fog_params)
            self._cache[q] = (model.detection_range(self.fog_params.ref_reflectivity), model.phantom_margin())
        clear_range, fog_echo_level = self._cache[q]
        return q, clear_range, fog_echo_level


@dataclass
class _Timing:
    lidar_s: float = 0.0
    lidar_n: int = 0
    lidar_max: float = 0.0
    radar_s: float = 0.0
    radar_n: int = 0
    radar_max: float = 0.0

    def add(self, kind: str, seconds: float) -> None:
        if kind == "lidar":
            self.lidar_s += seconds
            self.lidar_n += 1
            self.lidar_max = max(self.lidar_max, seconds)
        else:
            self.radar_s += seconds
            self.radar_n += 1
            self.radar_max = max(self.radar_max, seconds)

    def as_dict(self) -> dict:
        return {
            "lidar_ms_mean": 1e3 * self.lidar_s / self.lidar_n if self.lidar_n else float("nan"),
            "lidar_ms_max": 1e3 * self.lidar_max if self.lidar_n else float("nan"),
            "radar_ms_mean": 1e3 * self.radar_s / self.radar_n if self.radar_n else float("nan"),
            "radar_ms_max": 1e3 * self.radar_max if self.radar_n else float("nan"),
            "lidar_updates": self.lidar_n, "radar_updates": self.radar_n,
        }


@dataclass
class MapEntry:
    spec: MapSpec
    grid: LogOddsGrid
    timing: _Timing = field(default_factory=_Timing)
    alpha_used: float = 0.0


class MapBank:
    """One log-odds grid per map, all updated from the same measurements."""

    def __init__(self, specs: Iterable, grid_args: dict, lidar_ism: LidarISM | None = None,
                 radar_ism: RadarISM | None = None, fog_params: FogLidarParams | None = None):
        self.entries: Dict[str, MapEntry] = {}
        for spec in specs:
            spec = spec if isinstance(spec, MapSpec) else parse_map_spec(spec)
            if spec.name in self.entries:
                raise ValueError(f"map {spec.name!r} is listed twice")
            topics = {e.spec.topic for e in self.entries.values()}
            if spec.topic in topics:
                raise ValueError(f"maps would share the topic name {spec.topic!r}")
            self.entries[spec.name] = MapEntry(spec, LogOddsGrid(**grid_args))
        if not self.entries:
            raise ValueError("the map bank needs at least one map")
        self.lidar_ism = lidar_ism or LidarISM()
        self.radar_ism = radar_ism or RadarISM()
        self.belief = FogBelief(fog_params)
        self.alpha_true = 0.0
        self.alpha_estimated: Optional[float] = None

    # ------------------------------------------------------------------ fog
    def set_true_alpha(self, alpha: float) -> None:
        self.alpha_true = max(0.0, float(alpha))

    def set_estimated_alpha(self, alpha: Optional[float]) -> None:
        self.alpha_estimated = None if alpha is None else max(0.0, float(alpha))

    def believed_alpha(self, spec: MapSpec) -> float:
        base = self.alpha_true
        if spec.fog_source == "estimated":
            # until the estimator has produced a value, assume clear air (the cautious
            # choice would be dense fog, but the estimate arrives within one scan)
            base = self.alpha_estimated if self.alpha_estimated is not None else 0.0
        return base * spec.alpha_scale

    @property
    def needs_estimate(self) -> bool:
        return any(e.spec.fog_source == "estimated" for e in self.entries.values())

    def radar_sources(self) -> List[str]:
        return sorted({e.spec.radar_source for e in self.entries.values() if e.spec.use_radar})

    # -------------------------------------------------------------- updates
    def update_lidar(self, sx: float, sy: float, yaw: float, angles, ranges, intensities=None) -> None:
        for e in self.entries.values():
            if not e.spec.use_lidar:
                continue
            t0 = time.perf_counter()
            if e.spec.adaptive:
                alpha, clear_range, fog_echo = self.belief.get(self.believed_alpha(e.spec))
            else:
                alpha, clear_range, fog_echo = 0.0, None, 0.0
            e.alpha_used = alpha
            e.grid.update_lidar(sx, sy, yaw, angles, ranges, self.lidar_ism, alpha=alpha,
                                adaptive=e.spec.adaptive, clear_range=clear_range,
                                intensities=intensities, fog_echo_level=fog_echo)
            e.timing.add("lidar", time.perf_counter() - t0)

    def update_radar(self, source: str, sx: float, sy: float, yaw: float, ranges, azimuths) -> None:
        for e in self.entries.values():
            if not e.spec.use_radar or e.spec.radar_source != source:
                continue
            t0 = time.perf_counter()
            e.grid.update_radar(sx, sy, yaw, ranges, azimuths, self.radar_ism)
            e.timing.add("radar", time.perf_counter() - t0)

    def decay(self, dt: float, tau: float) -> None:
        for e in self.entries.values():
            e.grid.decay(dt, tau)

    # --------------------------------------------------------------- output
    def timing_report(self, reset: bool = True) -> dict:
        out = {name: e.timing.as_dict() for name, e in self.entries.items()}
        if reset:
            for e in self.entries.values():
                e.timing = _Timing()
        return out

    def names(self) -> List[str]:
        return list(self.entries.keys())

    def __getitem__(self, name: str) -> MapEntry:
        return self.entries[name]

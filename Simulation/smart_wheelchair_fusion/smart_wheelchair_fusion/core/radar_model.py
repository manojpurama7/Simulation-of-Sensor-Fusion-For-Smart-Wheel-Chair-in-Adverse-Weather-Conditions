"""Range-azimuth radar model.

Turns a *clean* planar range scan taken at the radar mount (Gazebo ray sensor,
or the offline ray caster) into the kind of sparse detection list a scanning
radar delivers:

* coarse azimuth cells (default 1.8 deg) and range bins (default 0.175 m),
  the values documented for the Navtech CTS350-X in the RADIATE dataset;
* missed detections, with detection probability falling as 1/R^4 beyond a
  reference range (radar equation);
* false alarms (clutter) spread uniformly over the field of view;
* occasional multipath ghosts behind a real target.

Fog is deliberately *not* modelled: millimetre-wave attenuation in fog is a
fraction of a decibel over the tens of metres used here.

No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RadarParams:
    range_min: float = 0.5  # blind zone [m]
    range_max: float = 30.0  # used part of the 100 m instrumented range [m]
    range_res: float = 0.175  # range bin [m]
    azimuth_res_deg: float = 1.8  # azimuth cell [deg]
    fov_deg: float = 240.0  # usable sector at the front mount [deg]
    sigma_range: float = 0.05  # range jitter before binning [m]
    p_detect: float = 0.90  # detection probability up to pd_ref_range
    pd_ref_range: float = 20.0  # beyond this P_D falls with (R_ref / R)^4
    false_alarms_per_scan: float = 2.0  # mean of the Poisson clutter count
    p_ghost: float = 0.05  # probability of a multipath ghost per detection
    ghost_extra_min: float = 0.5  # ghost appears this much farther ... [m]
    ghost_extra_max: float = 3.0  # ... up to this much farther [m]
    max_targets_per_cell: int = 2  # range-separated targets kept per azimuth cell

    @property
    def azimuth_res(self) -> float:
        return float(np.deg2rad(self.azimuth_res_deg))

    @property
    def n_cells(self) -> int:
        return int(round(self.fov_deg / self.azimuth_res_deg))

    def cell_centres(self) -> np.ndarray:
        half = np.deg2rad(self.fov_deg) / 2.0
        return -half + (np.arange(self.n_cells) + 0.5) * self.azimuth_res


@dataclass
class RadarScan:
    """Detections of one radar revolution, in the radar frame."""

    ranges: np.ndarray  # [m]
    azimuths: np.ndarray  # [rad], 0 = straight ahead, counter-clockwise positive
    snr_db: np.ndarray  # rough signal-to-noise ratio [dB]
    kind: np.ndarray  # 0 = real target, 1 = ghost, 2 = false alarm (ground truth)

    def __len__(self) -> int:
        return int(self.ranges.size)

    def xy(self):
        return self.ranges * np.cos(self.azimuths), self.ranges * np.sin(self.azimuths)


KIND_TARGET, KIND_GHOST, KIND_FALSE_ALARM = 0, 1, 2


def params_from_file(path: str) -> RadarParams:
    """Radar parameters from a perception parameter file (block ``radar_node``).

    Lets the offline replay use exactly the values a ROS run would use, e.g. the
    pessimistic radar of the sensitivity check.
    """
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        block = yaml.safe_load(handle)["radar_node"]["ros__parameters"]
    known = RadarParams.__dataclass_fields__
    return RadarParams(**{key: value for key, value in block.items() if key in known})


def detection_probability(r, params: RadarParams):
    """P_D(R): constant up to the reference range, then the radar-equation roll-off."""
    r = np.asarray(r, dtype=float)
    roll_off = np.minimum(1.0, (params.pd_ref_range / np.maximum(r, 1e-3)) ** 4)
    return params.p_detect * roll_off


def simulate_radar(angles, ranges, params: RadarParams | None = None,
                   rng: np.random.Generator | None = None) -> RadarScan:
    """Convert a fine, noise-free scan into radar detections.

    ``angles``/``ranges`` describe the clean scan in the radar frame.  Rays
    without an object must carry inf (or any value outside the range limits).
    """
    p = params or RadarParams()
    rng = rng or np.random.default_rng()
    angles = np.asarray(angles, dtype=float)
    ranges = np.asarray(ranges, dtype=float)

    half_fov = np.deg2rad(p.fov_deg) / 2.0
    valid = np.isfinite(ranges) & (ranges >= p.range_min) & (ranges <= p.range_max)
    valid &= (angles >= -half_fov) & (angles < half_fov)
    cell = np.floor((angles + half_fov) / p.azimuth_res).astype(int)
    centres = p.cell_centres()

    det_r, det_a, det_kind = [], [], []
    if np.any(valid):
        order = np.lexsort((ranges[valid], cell[valid]))
        cells_sorted = cell[valid][order]
        ranges_sorted = ranges[valid][order]
        starts = np.flatnonzero(np.r_[True, np.diff(cells_sorted) != 0])
        ends = np.r_[starts[1:], cells_sorted.size]
        for s, e in zip(starts, ends):
            c = int(cells_sorted[s])
            if not 0 <= c < centres.size:
                continue
            kept = 0
            last = -np.inf
            for r in ranges_sorted[s:e]:  # ascending range inside one azimuth cell
                if r - last < 2.0 * p.range_res:
                    continue  # same range cluster as the previous target
                last = r
                kept += 1
                if rng.random() < detection_probability(r, p):
                    det_r.append(r)
                    det_a.append(centres[c])
                    det_kind.append(KIND_TARGET)
                if kept >= p.max_targets_per_cell:
                    break

    det_r = np.asarray(det_r, dtype=float)
    det_a = np.asarray(det_a, dtype=float)
    det_kind = np.asarray(det_kind, dtype=np.int8)

    # multipath ghosts: a longer propagation path puts them behind the target
    if det_r.size and p.p_ghost > 0.0:
        ghost = rng.random(det_r.size) < p.p_ghost
        if np.any(ghost):
            extra = rng.uniform(p.ghost_extra_min, p.ghost_extra_max, int(ghost.sum()))
            det_r = np.r_[det_r, det_r[ghost] + extra]
            det_a = np.r_[det_a, det_a[ghost]]
            det_kind = np.r_[det_kind, np.full(int(ghost.sum()), KIND_GHOST, np.int8)]

    # false alarms: uniform over the range-azimuth map
    n_fa = int(rng.poisson(p.false_alarms_per_scan)) if p.false_alarms_per_scan > 0.0 else 0
    if n_fa:
        det_r = np.r_[det_r, rng.uniform(p.range_min, p.range_max, n_fa)]
        det_a = np.r_[det_a, centres[rng.integers(0, centres.size, n_fa)]]
        det_kind = np.r_[det_kind, np.full(n_fa, KIND_FALSE_ALARM, np.int8)]

    # measurement noise and range binning (real targets and ghosts only)
    real = det_kind != KIND_FALSE_ALARM
    det_r = det_r + np.where(real, rng.normal(0.0, p.sigma_range, det_r.size), 0.0)
    det_r = np.rint(det_r / p.range_res) * p.range_res
    keep = (det_r >= p.range_min) & (det_r <= p.range_max)
    det_r, det_a, det_kind = det_r[keep], det_a[keep], det_kind[keep]

    snr = 13.0 + 40.0 * np.log10(p.pd_ref_range / np.maximum(det_r, p.range_min))
    snr = np.clip(snr, 13.0, 60.0) + rng.normal(0.0, 2.0, det_r.size)
    snr = np.where(det_kind == KIND_FALSE_ALARM, rng.uniform(10.0, 14.0, det_r.size), snr)
    return RadarScan(det_r, det_a, snr, det_kind)


def nearest_per_cell(scan: RadarScan, params: RadarParams) -> np.ndarray:
    """Nearest detection range in every azimuth cell (inf where the cell is empty)."""
    out = np.full(params.n_cells, np.inf)
    if len(scan) == 0:
        return out
    half_fov = np.deg2rad(params.fov_deg) / 2.0
    cell = np.floor((scan.azimuths + half_fov) / params.azimuth_res).astype(int)
    ok = (cell >= 0) & (cell < params.n_cells)
    np.minimum.at(out, cell[ok], scan.ranges[ok])
    return out

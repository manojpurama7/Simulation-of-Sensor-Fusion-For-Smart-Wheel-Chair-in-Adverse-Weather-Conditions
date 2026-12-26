"""Online estimate of the fog density from the LiDAR's own fog echoes.

Why
---
The weather-adaptive fusion needs the fog extinction coefficient alpha.  In the
simulation the fog node knows it, a real wheelchair does not.  This module lets
the wheelchair measure it itself, from the scan it already has: fog scatters
light straight back into the sensor, and how strong and how frequent these fog
echoes are depends on how dense the fog is.

Model (the same physics as core/fog_model.py)
---------------------------------------------
For a beam that meets no solid object close by, the peak fog echo, in units of
the detection threshold, is

    I = m(alpha) * 10^(e / 10),   e ~ N(0, sigma^2)   (receiver fluctuation, dB)

where m(alpha) is the "phantom margin" of the fog model (0 in clear air, 0.58,
1.06, 1.56, 2.29 at the four fog levels).  The sensor only reports the echo if
I >= 1.  Every LiDAR scan therefore gives two kinds of evidence about
mu = 10*log10(m):

* beams that came back with a weak echo close to the sensor (candidate fog
  echoes): their level in dB, y = 10*log10(I), is an exact observation of
  mu + e;
* beams that came back with nothing at all: the fog echo stayed below the
  threshold, i.e. mu + e < 0 dB (a censored observation).

Beams with a strong or a far return say nothing about the fog and are ignored.

Algorithm: Bayesian grid (histogram) filter over mu
---------------------------------------------------
    1. predict:  random walk of mu (the fog may change) plus a small chance of a
                 sudden change (somebody walks into a fog bank);
    2. update:   add the log-likelihood of the scan,
                 n_lost * log Phi(-mu / sigma) + sum_i log N(y_i; mu, sigma^2)
                 (with a small outlier term, so that one odd return cannot fake fog);
    3. estimate: posterior median of mu -> margin m -> alpha (monotonic table).

This is the same Bayesian principle as the occupancy grid (prior x likelihood,
in log form), applied to one quantity instead of 48,000 cells.

No ROS imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fog_model import FogLidarModel, FogLidarParams, mor_from_alpha


def _log_ndtr(z: np.ndarray) -> np.ndarray:
    """log of the standard normal CDF, accurate in the far left tail (no SciPy needed)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    left = z < -5.0
    if np.any(~left):
        zz = z[~left]
        out[~left] = np.log(np.clip(0.5 * np.vectorize(math.erfc)(-zz / math.sqrt(2.0)), 1e-300, 1.0))
    if np.any(left):
        zl = z[left]
        # asymptotic series of the Mills ratio
        out[left] = (-0.5 * zl**2 - np.log(-zl) - 0.5 * math.log(2.0 * math.pi)
                     + np.log1p(-1.0 / zl**2 + 3.0 / zl**4))
    return out


@dataclass
class FogEstimatorParams:
    r_fog_max: float = 3.5  # fog echoes lie closer than this [m] (peak ~1.6 m x 2^U(-1, 1))
    i_fog_max: float = 4.0  # ... and are weaker than this (threshold units)
    sigma_db: float = 1.0  # receiver fluctuation, as in the fog model [dB]
    outlier_rate: float = 0.002  # chance that a fog-free beam still gives a weak, close return
    #                              (dark object at the edge of the range, edge of a pole)
    walk_db_per_s: float = 0.6  # how fast the fog density may drift (1 sigma)
    jump_probability_per_s: float = 0.05  # chance of a sudden change of fog per second
    mu_min_db: float = -15.0  # grid of mu = 10 log10(phantom margin)
    mu_max_db: float = 12.0
    mu_step_db: float = 0.05
    alpha_max: float = 0.30  # largest fog density in the table [1/m] (visibility 10 m);
    # the fog echo stops growing near 0.35 1/m, where attenuation starts to dominate


class FogDensityEstimator:
    """Bayesian grid filter that estimates the fog extinction coefficient alpha."""

    def __init__(self, params: FogEstimatorParams | None = None, fog_params: FogLidarParams | None = None):
        self.p = params or FogEstimatorParams()
        p = self.p
        self.mu = np.arange(p.mu_min_db, p.mu_max_db + p.mu_step_db / 2.0, p.mu_step_db)
        self.log_post = np.full(self.mu.size, -math.log(self.mu.size))  # flat prior
        # Look-up table phantom margin m(alpha) from the fog model (monotonic increasing).
        fog_params = fog_params or FogLidarParams()
        self.alpha_table = np.concatenate(([0.0], np.geomspace(1e-3, p.alpha_max, 160)))
        self.margin_table = np.array([FogLidarModel(a, fog_params).phantom_margin() for a in self.alpha_table])
        if np.any(np.diff(self.margin_table) <= 0.0):
            raise RuntimeError("phantom margin is not monotonic in alpha; check the fog parameters")
        # log P(echo below threshold | mu) for every grid value, used for lost beams
        self._log_lost = _log_ndtr(-self.mu / p.sigma_db)
        # density of an outlier level over the candidate window [0 dB, 10 log10(i_fog_max)]
        self._u_outlier = 1.0 / max(10.0 * math.log10(p.i_fog_max), 1e-6)
        self.n_scans = 0
        self.last_counts = (0, 0)

    # ------------------------------------------------------------------ filter
    def predict(self, dt: float) -> None:
        """Random walk of mu plus a small probability of a jump anywhere."""
        p = self.p
        dt = max(0.0, float(dt))
        sigma_cells = p.walk_db_per_s * math.sqrt(dt) / p.mu_step_db
        post = np.exp(self.log_post - self.log_post.max())
        if sigma_cells > 0.05:
            half = int(math.ceil(4.0 * sigma_cells))
            k = np.arange(-half, half + 1)
            kernel = np.exp(-0.5 * (k / sigma_cells) ** 2)
            post = np.convolve(post, kernel / kernel.sum(), mode="same")
        post /= post.sum()
        jump = min(1.0, p.jump_probability_per_s * dt)
        post = (1.0 - jump) * post + jump / post.size
        self.log_post = np.log(np.maximum(post, 1e-300))

    def scan_statistics(self, ranges, intensities):
        """Split one scan into candidate fog echoes (levels in dB) and lost beams."""
        p = self.p
        r = np.asarray(ranges, dtype=float)
        i = np.asarray(intensities, dtype=float)
        lost = np.isposinf(r)
        cand = np.isfinite(r) & (r < p.r_fog_max) & (i >= 1.0) & (i < p.i_fog_max)
        y_db = 10.0 * np.log10(i[cand])
        return int(np.count_nonzero(lost)), y_db

    def update(self, ranges, intensities, dt: float = 1.0 / 15.0) -> float:
        """Feed one LiDAR scan (ranges [m], intensities [threshold units]); returns alpha."""
        self.predict(dt)
        n_lost, y_db = self.scan_statistics(ranges, intensities)
        s, eps = self.p.sigma_db, self.p.outlier_rate
        # lost beams: fog echo below the threshold (and no outlier)
        log_lik = n_lost * (math.log1p(-eps) + self._log_lost)
        if y_db.size:
            # candidates: fog echo with level y_i, or (rarely) an outlier with a level spread
            # uniformly over the candidate window - a robust mixture likelihood
            dens = np.exp(-0.5 * ((y_db[:, None] - self.mu[None, :]) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
            log_lik = log_lik + np.sum(np.log((1.0 - eps) * dens + eps * self._u_outlier), axis=0)
        self.log_post = self.log_post + log_lik
        self.log_post -= self.log_post.max()
        self.n_scans += 1
        self.last_counts = (n_lost, int(y_db.size))
        return self.alpha

    # --------------------------------------------------------------- estimates
    def _posterior(self) -> np.ndarray:
        post = np.exp(self.log_post - self.log_post.max())
        return post / post.sum()

    def mu_quantile(self, q: float) -> float:
        cdf = np.cumsum(self._posterior())
        return float(np.interp(q, cdf, self.mu))

    def alpha_from_mu(self, mu_db: float) -> float:
        margin = 10.0 ** (mu_db / 10.0)
        if margin <= self.margin_table[1]:
            # below the smallest tabulated fog: scale linearly towards clear air
            return float(self.alpha_table[1] * margin / self.margin_table[1])
        return float(np.interp(margin, self.margin_table, self.alpha_table))

    @property
    def alpha(self) -> float:
        """Posterior median of the fog extinction coefficient [1/m]."""
        return self.alpha_from_mu(self.mu_quantile(0.5))

    def alpha_interval(self, level: float = 0.9):
        lo = self.alpha_from_mu(self.mu_quantile(0.5 - level / 2.0))
        hi = self.alpha_from_mu(self.mu_quantile(0.5 + level / 2.0))
        return lo, hi

    @property
    def visibility(self) -> float:
        """Estimated meteorological optical range [m] (inf = clear)."""
        a = self.alpha
        return mor_from_alpha(a) if a > 1e-3 else float("inf")

"""Physically based fog model for a 2D LiDAR scan.

The model follows the LiDAR fog simulation of Hahner et al. (ICCV 2021), which
builds on the optical signal model of Rasshofer et al. (2011):

* every beam is treated as a linear system: received power = transmitted pulse
  convolved with the impulse response of the scene;
* a solid object is a *hard target* whose echo is attenuated by exp(-2*alpha*R0);
* the fog between sensor and object is a *soft target* that scatters a little of
  the pulse back from every range element (backscatter coefficient beta);
* whichever of the two echoes is stronger decides what the sensor reports.

On top of the published model this module adds one thing a navigation study
needs: a detection threshold.  A real scanner reports nothing when the
strongest echo is below its noise floor, so a beam can also be *lost*.  The
threshold is anchored on a datasheet value (range at 10 % remission).

All powers are normalised by C_A * P_0 * (2 / c), the common factor of the
hard- and soft-target terms, so only ratios matter.

No ROS imports: the module is used by fog_lidar_node.py, by the fusion node
(to derive weather-dependent weights) and by the offline tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_LIGHT = 299_792_458.0  # speed of light [m/s]
LN20 = float(np.log(20.0))  # MOR = ln(20) / alpha  (5 % contrast threshold)

# Extinction coefficient alpha [1/m] per fog level.  The five levels are the
# ones used by Huang et al. (L4DR, AAAI 2025) so results can be related to a
# published severity scale.
FOG_LEVELS = {0: 0.0, 1: 0.03, 2: 0.06, 3: 0.10, 4: 0.20}

LABEL_LOST = 0  # no echo above the detection threshold
LABEL_HARD = 1  # echo of the solid object
LABEL_SOFT = 2  # echo of the fog itself (phantom return)


def alpha_from_level(level: int) -> float:
    """Extinction coefficient [1/m] for fog level 0..4."""
    if int(level) not in FOG_LEVELS:
        raise ValueError(f"fog level must be one of {sorted(FOG_LEVELS)}, got {level}")
    return FOG_LEVELS[int(level)]


def mor_from_alpha(alpha: float) -> float:
    """Meteorological optical range [m]: path over which a beam drops to 5 %."""
    return float("inf") if alpha <= 0.0 else LN20 / alpha


def beta_from_alpha(alpha: float) -> float:
    """Backscatter coefficient [1/(m sr)], beta = 0.046 / MOR (Rasshofer et al.)."""
    return 0.0 if alpha <= 0.0 else 0.046 / mor_from_alpha(alpha)


def two_way_transmittance(r, alpha: float):
    """Fraction of optical power that survives the trip to range r and back."""
    return np.exp(-2.0 * alpha * np.asarray(r, dtype=float))


@dataclass
class FogLidarParams:
    """Sensor constants of the simulated 2D LiDAR.

    Defaults describe a compact outdoor 2D time-of-flight scanner in the class
    of the SICK TiM571 (25 m working range, 8 m at 10 % remission).  The pulse
    width and the crossover ranges are not published for such sensors and are
    taken from Hahner et al.; they are documented assumptions.
    """

    tau_h: float = 20e-9  # half-power pulse width [s]
    r1: float = 0.9  # range where receiver starts to see the beam [m]
    r2: float = 1.0  # range of full overlap [m]
    ref_reflectivity: float = 0.10  # reference target: 10 % remission
    ref_range: float = 8.0  # clear-air range of the reference target [m]
    default_reflectivity: float = 0.30  # used when the scan carries no intensity
    range_min: float = 0.05
    range_max: float = 25.0
    soft_noise_octaves: float = 1.0  # fog returns are scaled by 2**U(-k, k)
    power_jitter_db: float = 1.0  # log-normal receiver fluctuation (1 sigma)
    table_step: float = 0.02  # integration step [m]
    target_step: float = 0.05  # step of the look-up table over R0 [m]


class FogLidarModel:
    """Applies fog of extinction coefficient ``alpha`` to clean range readings."""

    def __init__(self, alpha: float = 0.0, params: FogLidarParams | None = None):
        self.p = params or FogLidarParams()
        self.alpha = -1.0
        self.set_alpha(alpha)

    # ------------------------------------------------------------------ tables
    def set_alpha(self, alpha: float) -> None:
        alpha = max(0.0, float(alpha))
        if alpha == self.alpha:
            return
        self.alpha = alpha
        self.beta = beta_from_alpha(alpha)
        self.mor = mor_from_alpha(alpha)
        self._build_tables()

    @property
    def pulse_length(self) -> float:
        """Range extent of the sin^2 pulse, c * tau_H [m]."""
        return C_LIGHT * self.p.tau_h

    @property
    def p_min(self) -> float:
        """Detection threshold: echo of the reference target at its clear range."""
        return (self.p.ref_reflectivity / np.pi) / self.p.ref_range**2

    def _build_tables(self) -> None:
        """Pre-compute, for every target range R0, the peak of the fog echo.

        soft(R; R0) = beta * J(R; R0),
        J(R; R0) = integral over r <= R0 of
                   sin^2(pi (R - r) / (c tau_H)) * exp(-2 alpha r) * xi(r) / r^2 dr

        which is Eq. (21) of Hahner et al. written in range instead of time.
        The integral has no closed form; it is evaluated as a discrete
        convolution of the fog response g(r) with the pulse shape w(d).
        """
        p = self.p
        dr = p.table_step
        length = self.pulse_length
        r = np.arange(dr / 2.0, p.range_max + length + dr, dr)  # fog elements
        xi = np.clip((r - p.r1) / max(p.r2 - p.r1, 1e-6), 0.0, 1.0)  # crossover
        g = np.exp(-2.0 * self.alpha * r) * xi / r**2
        d = np.arange(0.0, length + dr / 2.0, dr)
        w = np.sin(np.pi * d / length) ** 2  # pulse weight over the lag R - r

        self._r0_grid = np.arange(0.0, p.range_max + p.target_step, p.target_step)
        n0 = self._r0_grid.size
        peak = np.zeros(n0)
        peak_range = np.zeros(n0)

        full = np.convolve(g, w) * dr  # response of an unbounded fog column
        r_axis = (np.arange(full.size) + 0.5) * dr
        k_full = int(np.argmax(full))
        # Beyond this target range the fog column is long enough for the full peak.
        r_cut = r_axis[k_full] + dr
        for j, r0 in enumerate(self._r0_grid):
            if r0 >= r_cut:
                peak[j] = full[k_full]
                peak_range[j] = r_axis[k_full]
                continue
            n_keep = int(np.searchsorted(r, r0, side="right"))  # fog only before R0
            if n_keep == 0:
                continue
            resp = np.convolve(g[:n_keep], w) * dr
            k = int(np.argmax(resp))
            peak[j] = resp[k]
            peak_range[j] = (k + 0.5) * dr
        # A hard target is reported at the pulse peak, i.e. c*tau_H/2 after the
        # echo starts.  The same shift is applied to the fog echo so both are
        # expressed as "range of the pulse peak".
        self._soft_j = peak
        self._soft_range = np.clip(peak_range - length / 2.0, p.range_min, None)

    # ------------------------------------------------------------- components
    def hard_power(self, r0, reflectivity):
        """Normalised echo power of a Lambertian object at range r0.

        The crossover function xi is *not* applied to solid objects.  In the
        published model it creates a blind zone below about 1 m, which is right
        for the automotive sensor it was fitted to but not for a compact 2D
        scanner that measures down to 0.05 m.  xi is kept in the fog integral,
        where it fixes how much near-field backscatter the receiver collects.
        """
        r0 = np.asarray(r0, dtype=float)
        refl = np.asarray(reflectivity, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            power = (refl / np.pi) * np.exp(-2.0 * self.alpha * r0) / r0**2
        return np.where(np.isfinite(r0) & (r0 > 0.0), power, 0.0)

    def soft_peak(self, r0):
        """(power, range) of the strongest fog echo in front of a target at r0."""
        r0 = np.asarray(r0, dtype=float)
        capped = np.where(np.isfinite(r0), np.clip(r0, 0.0, self.p.range_max), self.p.range_max)
        idx = np.clip(np.rint(capped / self.p.target_step).astype(int), 0, self._r0_grid.size - 1)
        return self.beta * self._soft_j[idx], self._soft_range[idx]

    # ------------------------------------------------------------------ apply
    def apply(self, ranges, reflectivity=None, rng: np.random.Generator | None = None):
        """Degrade one scan.

        Parameters
        ----------
        ranges : clean ranges [m]; +inf or a value beyond range_max means
            "no object"; -inf, nan or a value below range_min means "invalid /
            too close" and is passed on as nan (REP 117).
        reflectivity : per-beam diffuse reflectivity (0..1); values <= 0 or a
            missing array fall back to ``default_reflectivity``.

        Returns ``(ranges_out, intensity_out, labels)`` where intensity is the
        received power in units of the detection threshold and labels are
        LABEL_LOST / LABEL_HARD / LABEL_SOFT.
        """
        p = self.p
        rng = rng or np.random.default_rng()
        r0 = np.asarray(ranges, dtype=float).copy()
        n = r0.size
        invalid = np.isnan(r0) | np.isneginf(r0) | (r0 < p.range_min)
        has_target = np.isfinite(r0) & (r0 >= p.range_min) & (r0 <= p.range_max)
        r0[~has_target] = np.inf

        if reflectivity is None:
            refl = np.full(n, p.default_reflectivity)
        else:
            refl = np.asarray(reflectivity, dtype=float).copy()
            refl[~np.isfinite(refl) | (refl <= 0.0)] = p.default_reflectivity
            refl = np.clip(refl, 0.0, 1.0)

        p_hard = self.hard_power(r0, refl)
        p_soft, r_soft = self.soft_peak(r0)
        if p.power_jitter_db > 0.0:
            p_hard = p_hard * 10.0 ** (rng.normal(0.0, p.power_jitter_db, n) / 10.0)
            p_soft = p_soft * 10.0 ** (rng.normal(0.0, p.power_jitter_db, n) / 10.0)

        p_best = np.maximum(p_hard, p_soft)
        detected = p_best >= self.p_min
        soft_wins = detected & (p_soft > p_hard)
        hard_wins = detected & ~soft_wins

        out = np.full(n, np.inf)
        out[hard_wins] = r0[hard_wins]
        if np.any(soft_wins):
            k = p.soft_noise_octaves
            noise = 2.0 ** rng.uniform(-k, k, int(soft_wins.sum())) if k > 0.0 else 1.0
            r_fog = r_soft[soft_wins] * noise
            # a fog echo cannot lie behind the object that ends the fog column
            r_fog = np.minimum(r_fog, np.where(np.isfinite(r0[soft_wins]), r0[soft_wins], np.inf))
            out[soft_wins] = np.clip(r_fog, p.range_min, p.range_max)

        intensity = np.where(detected, p_best / self.p_min, 0.0)
        labels = np.full(n, LABEL_LOST, dtype=np.int8)
        labels[hard_wins] = LABEL_HARD
        labels[soft_wins] = LABEL_SOFT
        out[invalid] = np.nan
        intensity[invalid] = 0.0
        labels[invalid] = LABEL_LOST
        return out, intensity, labels

    # ---------------------------------------------------------------- queries
    def detection_range(self, reflectivity: float | None = None, *, competing_fog: bool = True) -> float:
        """Largest range at which an object of the given reflectivity is reported.

        With ``competing_fog`` the object must also beat the fog echo, which is
        the stricter (and realistic) condition in dense fog.
        """
        refl = self.p.ref_reflectivity if reflectivity is None else float(reflectivity)
        r = self._r0_grid[1:]
        ok = self.hard_power(r, refl) >= self.p_min
        if competing_fog:
            soft, _ = self.soft_peak(r)
            ok &= self.hard_power(r, refl) >= soft
        return float(r[ok].max()) if np.any(ok) else 0.0

    def phantom_margin(self) -> float:
        """Peak fog echo of an empty beam divided by the detection threshold.

        Values >= 1 mean that fog alone triggers returns (phantom obstacles).
        """
        soft, _ = self.soft_peak(np.array([np.inf]))
        return float(soft[0] / self.p_min)

    def phantom_range(self) -> float:
        """Nominal range [m] at which fog returns are reported (before noise)."""
        _, r_soft = self.soft_peak(np.array([np.inf]))
        return float(r_soft[0])


def lidar_reliability(r, alpha: float, w_min: float = 0.05):
    """Weather-dependent weight of LiDAR evidence for a cell at range r.

    The weight is the two-way transmittance exp(-2*alpha*r): the fraction of
    the clear-weather signal that still reaches the receiver.  It equals 1 in
    clear air, stays high close to the sensor and falls with range and with
    fog density.  ``w_min`` keeps a little weight so consistent returns can
    still accumulate.
    """
    return np.maximum(w_min, two_way_transmittance(r, alpha))

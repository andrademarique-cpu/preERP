"""How far the filter's estimate goes inside a solid.

When the arm touches something the filter's model lacks, the estimate drifts
and the estimated pose passes through the solid. NIS does not measure that (it
measures innovation, not geometry); this does.

Input: two series of SIGNED tool-obstacle distance (negative = inside), one at
the true pose and one at the estimate, both measured in the PLANT geometry
(``erp.sim.plant.distances``). Numpy only.

Why against the truth and not against zero: MuJoCo contact is soft, so the plant
itself sinks a few millimetres into what it touches. That penetration is not the
filter's; what the filter is charged with is the EXCESS over it.
``test_penetration.py`` pairs this with the broken variant that measures
against zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from erp.core.types import Array

__all__ = ["PenetrationSummary", "penetration", "penetration_summary"]

THRESHOLD_M = 1e-3


def penetration(dist: npt.ArrayLike) -> Array:
    """Depth inside the solid, m: ``max(0, -dist)``. Zero outside, never negative.

    Not ``abs(dist)``: that would count the clearance of a tool OUTSIDE as if it
    were inside.
    """
    d = np.asarray(dist, dtype=np.float64)
    return np.asarray(np.maximum(0.0, -d), dtype=np.float64)


@dataclass(frozen=True)
class PenetrationSummary:
    """Summary of one run. Lengths in mm, times in s.

    max_pen_est_mm, max_pen_true_mm:
        Deepest penetration of the estimated and of the true pose. The second
        is the reachable floor (soft contact), not an error.
    max_excess_mm:
        max(p_est - p_true): what the FILTER adds. The headline figure.
    integral_mm_s:
        Trapezoidal integral of max(0, excess): depth times duration. Separates
        a short deep clip from a long shallow one with the same maximum.
    clip_fraction:
        Fraction of samples with excess > threshold. Per sample, not weighted
        by dt: assumes the demo's uniform tick grid.
    recovery_s:
        For each true contact (d_true <= 0), the time from when it ENDS until
        the excess returns to <= threshold; the worst of all. ``inf`` if it
        never returns before the run ends (persistent drift), ``0.0`` if there
        was no contact.
    max_excess_sigma:
        max(excess / sigma_n) over samples with excess > threshold, sigma_n
        being the effector std along the obstacle normal. Up to ~2 the filter
        admits it does not know; much more is an OVERCONFIDENT clip, the real
        error. ``nan`` without sigma or without excess.
    n_contacts:
        Number of true contact episodes.
    """

    max_pen_est_mm: float
    max_pen_true_mm: float
    max_excess_mm: float
    integral_mm_s: float
    clip_fraction: float
    recovery_s: float
    max_excess_sigma: float
    n_contacts: int


def _episodes(contact: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[(start, end)) of each contiguous run of True."""
    c = np.r_[False, contact, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(c))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def penetration_summary(
    t: npt.ArrayLike,
    d_est: npt.ArrayLike,
    d_true: npt.ArrayLike,
    sigma_n: npt.ArrayLike | None = None,
    threshold_m: float = THRESHOLD_M,
) -> PenetrationSummary:
    """Summarise two 1-D signed-distance series (m) on the grid ``t`` (s).

    ``sigma_n`` (m), if given, is the effector std along the obstacle normal,
    ``sqrt(n^T C n)`` with C from ``erp.analysis.propagate_to_site``.
    """
    tt = np.asarray(t, dtype=np.float64)
    de = np.asarray(d_est, dtype=np.float64)
    dv = np.asarray(d_true, dtype=np.float64)
    if not (tt.shape == de.shape == dv.shape) or tt.ndim != 1:
        raise ValueError(f"t, d_est and d_true must be 1-D and equal: {tt.shape}, "
                         f"{de.shape}, {dv.shape}")
    # Checked before knowing whether there is any excess: otherwise a malformed
    # sigma passes silently on clean runs and only fails on the first clip.
    s = None if sigma_n is None else np.asarray(sigma_n, dtype=np.float64)
    if s is not None and s.shape != tt.shape:
        raise ValueError(f"sigma_n has shape {s.shape}, expected {tt.shape}")
    p_est, p_true = penetration(de), penetration(dv)
    excess = p_est - p_true
    pos = np.maximum(0.0, excess)
    integral = float(np.sum(0.5 * (pos[1:] + pos[:-1]) * np.diff(tt))) if len(tt) > 1 else 0.0
    clips = excess > threshold_m

    episodes = _episodes(dv <= 0.0)
    recovery = 0.0
    for _, end in episodes:
        if end >= len(tt):
            continue            # contact lasts until the end: there is no "after"
        ok = np.flatnonzero(excess[end:] <= threshold_m)
        # `end` is the first sample without contact: 0 s if the excess is already down.
        r = float(tt[end + ok[0]] - tt[end]) if len(ok) else np.inf
        recovery = max(recovery, r)

    excess_sigma = np.nan
    if s is not None and clips.any():
        excess_sigma = float(np.max(excess[clips] / s[clips]))

    return PenetrationSummary(
        max_pen_est_mm=float(p_est.max(initial=0.0)) * 1e3,
        max_pen_true_mm=float(p_true.max(initial=0.0)) * 1e3,
        max_excess_mm=float(excess.max(initial=0.0)) * 1e3,
        integral_mm_s=integral * 1e3,
        clip_fraction=float(clips.mean()) if len(tt) else 0.0,
        recovery_s=recovery,
        max_excess_sigma=excess_sigma,
        n_contacts=len(episodes),
    )

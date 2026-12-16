"""The verdict on a run: NEES, NIS and coverage.

A filter is judged by NEES and NIS, never by looking at a trajectory: an
estimate that tracks the truth while believing itself ten times more precise
than it is draws a perfect plot. Without truth there is no NEES (on the real arm
only NIS is computable), so truth is optional here and its fields are ``None``
rather than an invented zero, which would read as "perfect".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from erp.core.linalg import nees_of
from erp.core.types import Array

__all__ = ["ConsistencyReport", "consistency_report"]

# Fraction of the run discarded at the front: the first half is dominated by the
# convergence transient from P0, so scoring it measures the initial condition.
DEFAULT_WARMUP_FRACTION = 0.5

# Nominal coverage of a 2-sigma band for a scalar Gaussian: erf(sqrt(2)).
NOMINAL_2SIGMA_COVERAGE = 0.9545


@dataclass(frozen=True, slots=True, eq=False)
class ConsistencyReport:
    """Consistency figures of a run, already cut to the window.

    ``eq=False`` because :attr:`coverage_2sigma` is an array (the generated
    ``__eq__`` would call ``bool()`` on an elementwise comparison and raise).
    Everything is a median, except :attr:`nis_mean`; the gap between mean and
    median is itself information (a tail).

    Attributes
    ----------
    nis_median, nis_mean:
        NIS over the window. Dimensionless.
    nis_target:
        Degrees of freedom of the measurement, ``len(rows)``.
    n_nis:
        Samples in the NIS.
    nees_median, nees_target, n_nees:
        State NEES, its target ``nx`` and sample count; ``None``/0 without truth.
    site_nees_median:
        Effector NEES (3 dof), or ``None``. Where the estimate is used, and it
        depends on all three joints at once.
    coverage_2sigma:
        (3,) fraction of steps with ``|error| <= 2 sigma`` per world axis, or
        ``None``. Nominal 0.9545. Per axis because degradation is usually on one
        axis, and averaging would hide it.
    window_start:
        Index where the window started, so a report can be reproduced.
    """

    nis_median: float
    nis_mean: float
    nis_target: int
    n_nis: int
    nees_median: float | None
    nees_target: int | None
    n_nees: int
    site_nees_median: float | None
    coverage_2sigma: Array | None
    window_start: int

    def summary(self) -> str:
        """One line per metric, with its target beside it (a NIS of 29 means
        nothing without the 12)."""
        lines = [
            f"NIS      median {self.nis_median:8.2f}  mean {self.nis_mean:8.2f}"
            f"   (target {self.nis_target}, n = {self.n_nis})"
        ]
        if self.nees_median is None:
            lines.append("NEES     not computable: the run has no state truth")
        else:
            lines.append(
                f"NEES     median {self.nees_median:8.2f}"
                f"                     (target {self.nees_target}, n = {self.n_nees})"
            )
        if self.site_nees_median is None:
            lines.append("NEES ee  not computable: the run has no effector truth")
        else:
            lines.append(
                f"NEES ee  median {self.site_nees_median:8.2f}"
                "                     (target 3)"
            )
        if self.coverage_2sigma is not None:
            cov = " / ".join(f"{c:.2f}" for c in self.coverage_2sigma)
            lines.append(
                f"2-sigma coverage per axis  {cov}"
                f"        (nominal {NOMINAL_2SIGMA_COVERAGE:.2f})"
            )
        return "\n".join(lines)


def _window(n: int, warmup_fraction: float) -> int:
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError(f"warmup_fraction must be in [0, 1), got {warmup_fraction}")
    return int(n * warmup_fraction)


def _nees_series(err: Array, P: Array) -> Array:
    """``e^T P^-1 e`` per sample, reusing :func:`erp.core.linalg.nees_of`
    rather than a second definition of the arithmetic."""
    return np.asarray([nees_of(e, S) for e, S in zip(err, P, strict=True)], dtype=np.float64)


def consistency_report(
    nis: Array,
    *,
    nz: int,
    err: Array | None = None,
    P: Array | None = None,
    p_true: Array | None = None,
    p_est: Array | None = None,
    C_site: Array | None = None,
    warmup_fraction: float = DEFAULT_WARMUP_FRACTION,
) -> ConsistencyReport:
    """Build the verdict on a run.

    Parameters
    ----------
    nis:
        (m,) NIS per measurement.
    nz:
        Degrees of freedom of the measurement, ``len(rows)``: the NIS target.
    err, P:
        (n, nx) state error ``x_true - x_est`` and (n, nx, nx) filter covariance,
        for the state NEES. Both or neither.
    p_true, p_est, C_site:
        (n, 3) m true and estimated site position and (n, 3, 3) m^2 its FULL
        covariance (see :func:`~erp.analysis.propagate_to_site`), for the
        effector NEES and coverage. All three or none.
    warmup_fraction:
        Leading fraction discarded (default half).

    Medians, not means: NEES is heavy-tailed (brief moments of small P and bad
    linearisation put the 99th percentile orders above the median).

    Raises
    ------
    ValueError
        On a half-given optional group, mismatched shapes or empty ``nis``: a
        report on inconsistent inputs would return numbers of the right shape
        and the wrong meaning.
    """
    nis = np.asarray(nis, dtype=np.float64)
    if nis.ndim != 1 or nis.size == 0:
        raise ValueError(f"nis must be (m,) and non-empty, got {nis.shape}")
    if nz <= 0:
        raise ValueError(f"nz must be > 0, got {nz}")

    k = _window(nis.size, warmup_fraction)
    nis_w = nis[k:]

    nees_median: float | None = None
    nees_target: int | None = None
    n_nees = 0
    if (err is None) != (P is None):
        raise ValueError("err and P go together or not at all")
    if err is not None and P is not None:
        err = np.asarray(err, dtype=np.float64)
        P = np.asarray(P, dtype=np.float64)
        if err.ndim != 2 or P.ndim != 3 or P.shape[0] != err.shape[0]:
            raise ValueError(
                f"err (n, nx) and P (n, nx, nx) incompatible: {err.shape}, {P.shape}"
            )
        nx = err.shape[1]
        if P.shape[1:] != (nx, nx):
            raise ValueError(f"P should be (n, {nx}, {nx}), got {P.shape}")
        j = _window(err.shape[0], warmup_fraction)
        series = _nees_series(err[j:], P[j:])
        nees_median = float(np.median(series))
        nees_target = int(nx)
        n_nees = int(series.size)

    site_nees_median: float | None = None
    coverage: Array | None = None
    site_given = (p_true is not None, p_est is not None, C_site is not None)
    if any(site_given) and not all(site_given):
        raise ValueError("p_true, p_est and C_site go all three or none")
    if p_true is not None and p_est is not None and C_site is not None:
        p_true = np.asarray(p_true, dtype=np.float64)
        p_est = np.asarray(p_est, dtype=np.float64)
        C_site = np.asarray(C_site, dtype=np.float64)
        if p_true.ndim != 2 or p_true.shape[1] != 3 or p_true.shape != p_est.shape:
            raise ValueError(
                f"p_true and p_est must be equal (n, 3): {p_true.shape}, {p_est.shape}"
            )
        if C_site.shape != (p_true.shape[0], 3, 3):
            raise ValueError(f"C_site should be ({p_true.shape[0]}, 3, 3), got {C_site.shape}")
        j = _window(p_true.shape[0], warmup_fraction)
        e_site = p_true[j:] - p_est[j:]
        site_nees_median = float(np.median(_nees_series(e_site, C_site[j:])))
        sig = np.sqrt(np.einsum("nii->ni", C_site[j:]))
        coverage = np.asarray((np.abs(e_site) <= 2.0 * sig).mean(axis=0), dtype=np.float64)

    return ConsistencyReport(
        nis_median=float(np.median(nis_w)),
        nis_mean=float(nis_w.mean()),
        nis_target=int(nz),
        n_nis=int(nis_w.size),
        nees_median=nees_median,
        nees_target=nees_target,
        n_nees=n_nees,
        site_nees_median=site_nees_median,
        coverage_2sigma=coverage,
        window_start=k,
    )

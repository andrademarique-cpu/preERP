"""Time alignment between a setpoint and what was measured."""

from __future__ import annotations

import numpy as np

from erp.core.types import Array

__all__ = ["estimate_lag"]


def estimate_lag(
    t_ref: Array,
    q_ref_deg: Array,
    t_meas: Array,
    q_meas_deg: Array,
    max_lag_s: float = 0.6,
    n: int = 241,
) -> float:
    """Delay, in s, that best aligns the measurement with the setpoint (min RMS).

    Positive = the measurement LAGS the setpoint. The shifted setpoint is
    interpolated onto the measurement's REAL timestamps, using only samples
    inside the valid window so start-up does not invent correlation.

    Units: ``t_ref`` and ``t_meas`` in s (absolute monotonic host time);
    ``q_ref_deg`` and ``q_meas_deg`` in degrees, (N, k), one column per joint.

    The sweep is an ``n``-point grid over [0, max_lag_s] (2.5 ms by default), so
    400 and 405 ms are adjacent grid points: three arm recordings gave 400, 405
    and 400 ms, a spread between recordings, not of the estimator.

    Returns NaN (does not raise) with too few samples in the window: the usual
    caller is a plot, and a gap beats aborting on a short log.
    """
    if len(t_meas) < 4:
        return float("nan")
    inside = (t_meas >= t_ref[0] + max_lag_s) & (t_meas <= t_ref[-1])
    if inside.sum() < 4:
        return float("nan")
    tm, qm = t_meas[inside], q_meas_deg[inside]
    best, best_lag = np.inf, float("nan")
    for lag in np.linspace(0.0, max_lag_s, n):
        ref = np.column_stack([np.interp(tm - lag, t_ref, q_ref_deg[:, k])
                               for k in range(q_ref_deg.shape[1])])
        rms = float(np.sqrt(np.mean((qm - ref) ** 2)))
        if rms < best:
            best, best_lag = rms, lag
    return best_lag

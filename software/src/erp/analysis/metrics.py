"""Real-arm bench metrics: the estimate against a reference READ from the arm.

On hardware there is no truth. The closest thing is the pose the arm reports
(``get_angles``, the servo potentiometers), read ~10 times a second with an
unknown latency. These functions compare the filter's estimate against that
reference and score the FSR contact against the distance given by the read
pose. Used by ``scripts/analyze_real_session.py``; numpy only.

Two things a metric here never does, on purpose:

- **It does not interpolate the reference.** The ESTIMATE (dense, one point per
  tick) is interpolated onto the reference's (sparse) timestamps; the other way
  round would invent points of a 10 Hz series.
- **It does not score the boundary.** With the reference within ``band`` of the
  surface, touching or not depends on millimetres neither the map nor the
  potentiometers resolve; those samples are counted apart.

Units: times in s (absolute host time base), angles in rad, signed distances in
m (negative = inside the solid).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from erp.analysis.lag import estimate_lag
from erp.core.types import Array

__all__ = [
    "ContactConfusion",
    "JointError",
    "best_offset",
    "contact_confusion",
    "episodes",
    "interpolate",
    "joint_error",
    "joint_nees",
    "nis_by_window",
    "onset_latencies",
]


def interpolate(t_dst: npt.ArrayLike, t_src: npt.ArrayLike, v_src: npt.ArrayLike) -> Array:
    """(n,) or (n, k) values of ``v_src`` linearly interpolated at ``t_dst``.

    NaN outside ``[t_src[0], t_src[-1]]``: ``np.interp`` would repeat the end
    value, and an estimate "frozen" before it started would be scored.
    """
    td = np.asarray(t_dst, dtype=np.float64)
    ts = np.asarray(t_src, dtype=np.float64)
    vs = np.asarray(v_src, dtype=np.float64)
    if vs.shape[0] != ts.size:
        raise ValueError(f"t_src has {ts.size} points and v_src {vs.shape[0]}")
    v2 = vs.reshape(ts.size, -1)
    out = np.column_stack([np.interp(td, ts, v2[:, j]) for j in range(v2.shape[1])])
    out[(td < ts[0]) | (td > ts[-1])] = np.nan
    return np.asarray(out.reshape((td.size, *vs.shape[1:])), dtype=np.float64)


@dataclass(frozen=True)
class JointError:
    """``q_est(t - offset) - q_ref(t)`` at the reference's valid timestamps.

    err: (n, k) rad, one row per reference timestamp inside the estimate.
    t: (n,) s, those timestamps.
    rms, max_abs: (k,) rad per joint.
    rms_total: rad, over all joints and samples.
    """

    t: Array
    err: Array
    rms: Array
    max_abs: Array
    rms_total: float
    offset: float


def joint_error(
    t_ref: npt.ArrayLike,
    q_ref: npt.ArrayLike,
    t_est: npt.ArrayLike,
    q_est: npt.ArrayLike,
    offset: float = 0.0,
) -> JointError:
    """Error of the estimate against the reference, (n, k) rad.

    ``offset`` (s) is how LATE the reference arrives: the arm reading at ``t``
    describes the pose at ``t - offset``, so the estimate is evaluated there.
    ``t_est`` must be the instant the estimate DESCRIBES (the filter's,
    ``t0 + steps * dt``), not the tick that produced it: the filter runs
    ``buffer_horizon`` behind the tick.
    """
    tr = np.asarray(t_ref, dtype=np.float64)
    qr = np.atleast_2d(np.asarray(q_ref, dtype=np.float64))
    if qr.shape[0] != tr.size:
        qr = qr.T
    qe = interpolate(tr - float(offset), t_est, q_est).reshape(tr.size, -1)
    ok = np.all(np.isfinite(qe), axis=1) & np.all(np.isfinite(qr), axis=1)
    err = qe[ok] - qr[ok]
    if err.shape[0] == 0:
        nan = np.full(qr.shape[1], np.nan)
        return JointError(tr[ok], err, nan, nan, float("nan"), float(offset))
    return JointError(
        t=tr[ok],
        err=np.asarray(err, dtype=np.float64),
        rms=np.asarray(np.sqrt(np.mean(err**2, axis=0)), dtype=np.float64),
        max_abs=np.asarray(np.max(np.abs(err), axis=0), dtype=np.float64),
        rms_total=float(np.sqrt(np.mean(err**2))),
        offset=float(offset),
    )


def best_offset(
    t_ref: npt.ArrayLike,
    q_ref: npt.ArrayLike,
    t_est: npt.ArrayLike,
    q_est: npt.ArrayLike,
    max_s: float = 0.5,
    n: int = 201,
) -> float:
    """The ``offset`` (s, in [-max_s, max_s]) minimising the RMS of ``joint_error``.

    Separates a delay from a bias: an estimate that tracks well but shifted in
    time gives an error that grows with speed and vanishes once shifted.
    Positive = the READING arrives late; NEGATIVE = the ESTIMATE lags the
    reading. It is ``erp.analysis.estimate_lag`` in both directions, keeping the
    one with the lower RMS (NaN if neither works). Searching only [0, max_s]
    reported "0 ms" on a session where the estimate lagged the arm by ~250 ms.
    """
    te = np.asarray(t_est, dtype=np.float64)
    qe = np.asarray(q_est, dtype=np.float64).reshape(te.size, -1)
    tr = np.asarray(t_ref, dtype=np.float64)
    qr = np.asarray(q_ref, dtype=np.float64).reshape(tr.size, -1)
    candidates = [float(estimate_lag(te, qe, tr, qr, max_lag_s=max_s, n=n)),
                  -float(estimate_lag(tr, qr, te, qe, max_lag_s=max_s, n=n))]
    best, best_rms = float("nan"), np.inf
    for d in candidates:
        if not np.isfinite(d):
            continue
        rms = joint_error(tr, qr, te, qe, offset=d).rms_total
        if np.isfinite(rms) and rms < best_rms:
            best, best_rms = d, rms
    return best


def joint_nees(err: npt.ArrayLike, P: npt.ArrayLike) -> tuple[Array, Array]:
    """-> (NEES (n,), 2-sigma coverage per joint (k,)).

    ``err`` (n, k) and ``P`` (n, k, k): the WHOLE position block of the filter
    covariance at each sample, not its diagonal. The joints are correlated in P
    (the parallelogram couples link1 and link2), and a diagonal-only NEES
    measures something else. The target is k (mean) or the chi2_k median (2.37
    for k = 3). Approximate against the arm reading: the reference's own error
    (potentiometers, latency) is charged to the filter here.
    """
    e = np.asarray(err, dtype=np.float64)
    Pa = np.asarray(P, dtype=np.float64)
    if e.ndim != 2 or Pa.shape != (*e.shape, e.shape[1]):
        raise ValueError(f"err (n, k) and P (n, k, k): {e.shape}, {Pa.shape}")
    nees = np.einsum("ni,ni->n", e, np.linalg.solve(Pa, e[..., None])[..., 0])
    sig = np.sqrt(np.einsum("nii->ni", Pa))
    cov = np.mean(np.abs(e) <= 2.0 * sig, axis=0) if e.shape[0] else np.full(e.shape[1], np.nan)
    return np.asarray(nees, dtype=np.float64), np.asarray(cov, dtype=np.float64)


def episodes(t: npt.ArrayLike, active: npt.ArrayLike) -> list[tuple[float, float]]:
    """[(t_start, t_end)] of each contiguous run of True.

    ``t_end`` is the timestamp of the first sample AFTER the run (the last one if
    the run reaches the end), so a run lasts its full length.
    """
    tt = np.asarray(t, dtype=np.float64)
    a = np.asarray(active, dtype=bool)
    if a.shape != tt.shape:
        raise ValueError(f"t {tt.shape} and active {a.shape}")
    c = np.r_[False, a, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(c))
    out: list[tuple[float, float]] = []
    for i0, i1 in zip(edges[::2], edges[1::2], strict=True):
        out.append((float(tt[i0]), float(tt[min(i1, tt.size - 1)])))
    return out


def onset_latencies(
    onsets: npt.ArrayLike,
    ref_onsets: npt.ArrayLike,
    window: float = 1.0,
) -> Array:
    """For each FSR contact onset, ``t_on - t_ref`` of the NEAREST reference onset
    within ``window`` s; NaN if there is none.

    Positive: the FSR fires after the read pose enters the solid. Negative: it
    fires BEFORE, which on a latency-free bench means the map (the solid is
    lower than modelled) or a late reading.
    """
    on = np.asarray(onsets, dtype=np.float64)
    ref = np.asarray(ref_onsets, dtype=np.float64)
    out = np.full(on.size, np.nan)
    if ref.size == 0:
        return out
    for i, t in enumerate(on):
        j = int(np.argmin(np.abs(ref - t)))
        if abs(ref[j] - t) <= window:
            out[i] = t - ref[j]
    return out


@dataclass(frozen=True)
class ContactConfusion:
    """FSR ON/OFF reading against the reference distance, per sample.

    tp: ON with the reference inside (d < -band). fp: ON with the reference
    outside (d > band). tn, fn: the same for OFF. boundary: |d| <= band, not
    scored. no_ref: samples without a reference (NaN).
    """

    tp: int
    fp: int
    tn: int
    fn: int
    boundary: int
    no_ref: int
    band: float

    @property
    def precision(self) -> float:
        """tp / (tp + fp): of the ON readings, how many had the pose inside."""
        n = self.tp + self.fp
        return self.tp / n if n else float("nan")

    @property
    def sensitivity(self) -> float:
        """tp / (tp + fn): of the poses inside, how many read ON."""
        n = self.tp + self.fn
        return self.tp / n if n else float("nan")


def contact_confusion(on: npt.ArrayLike, d_ref: npt.ArrayLike,
                      band: float = 2e-3) -> ContactConfusion:
    """Count FSR hits and misses against ``d_ref`` (m), outside the band."""
    o = np.asarray(on, dtype=bool)
    d = np.asarray(d_ref, dtype=np.float64)
    if o.shape != d.shape:
        raise ValueError(f"on {o.shape} and d_ref {d.shape}")
    if band < 0.0:
        raise ValueError(f"band must be >= 0, got {band}")
    ok = np.isfinite(d)
    inside = ok & (d < -band)
    outside = ok & (d > band)
    return ContactConfusion(
        tp=int(np.sum(o & inside)), fp=int(np.sum(o & outside)),
        tn=int(np.sum(~o & outside)), fn=int(np.sum(~o & inside)),
        boundary=int(np.sum(ok & ~inside & ~outside)), no_ref=int(np.sum(~ok)),
        band=float(band),
    )


def nis_by_window(
    t_nis: npt.ArrayLike,
    nis: npt.ArrayLike,
    t_events: npt.ArrayLike,
    width: float = 0.5,
) -> tuple[Array, Array]:
    """-> (NIS within ``width`` s of some event, NIS of the rest).

    Shows whether high NIS lives at the contacts: if the ``near`` median is the
    one far from target, the problem is the contact, not the IMUs.
    """
    tn = np.asarray(t_nis, dtype=np.float64)
    v = np.asarray(nis, dtype=np.float64)
    ev = np.sort(np.asarray(t_events, dtype=np.float64))
    if tn.shape != v.shape:
        raise ValueError(f"t_nis {tn.shape} and nis {v.shape}")
    if ev.size == 0:
        return np.zeros(0), v.copy()
    i = np.clip(np.searchsorted(ev, tn), 1, ev.size) - 1
    j = np.clip(i + 1, 0, ev.size - 1)
    dist = np.minimum(np.abs(tn - ev[i]), np.abs(tn - ev[j]))
    near = dist <= width
    return np.asarray(v[near], dtype=np.float64), np.asarray(v[~near], dtype=np.float64)

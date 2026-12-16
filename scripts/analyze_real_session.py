"""The FSR bench: replay a recorded session with and without the FSR and score it against the arm.

    python scripts/analyze_real_session.py data/sessions/<date>
    python scripts/analyze_real_session.py data/sessions/A data/sessions/B   # joint table
    python scripts/analyze_real_session.py <dir> --vary threshold=30,50,100 map_mm=-6,-3
    python scripts/analyze_real_session.py <dir> --vary acc=full,gravity
    python scripts/analyze_real_session.py <dir> --export-trajectory floor.csv

READS a ``demo_teleop_real.py`` session folder recorded by ``teleop_log_real.py``
(``meta.json`` + CSVs, format 2; run ``scripts/migrate_sessions.py`` on older
ones). Sessions before 2026-12-14 have no log and cannot be analysed.

1. REPLAYS the filter with ``demo_teleop_real.build_filter`` (the SAME function as
   the live loop) and, tick by tick, the measurements that entered that tick
   (``samples.csv``) at its instant (``ticks.csv``). The runner's clock is the
   tick's, so it is arithmetic: the session's configuration must give the recorded
   ``x`` BIT FOR BIT. If not, the analysis stops and says at which tick it split
   (code or configuration changed since). Only after that gate:

     no_fsr    EKFFSR with ``fsr_row=None`` and the measurement WITHOUT the FSR
               row: exactly ``EKF``. (``fsr_row=None`` alone is not enough: with
               the row inside, ``EKF.update`` would take the mV as innovation.)
     with_fsr  the session's, if the session had the FSR.
     variants  ``--vary key=v1,v2``, one key at a time on ``with_fsr``:
               ``threshold`` (in the row's unit), ``pen_on`` (m) and ``map_mm``
               (raises or lowers every map solid, mm). Also, without the FSR,
               ``huber`` and ``acc`` (``acc=full,gravity``, see
               ``demo_teleop_real.ACC_MODEL``).

   All run on the SAME data: the difference is the FSR and nothing else.

2. THE REFERENCE is the arm: each good ``get_angles`` in ``arm.csv``, stamped at
   the midpoint between request and response. Through the MuJoCo map it gives the
   signed dome-solid distance of the READ pose (``d_ref``) and the effector
   position. NOT truth: the servos' potentiometers, with unknown latency (hence
   the error is also reported at the best offset).

3. MEASURES, per configuration: joint and effector error against the reading
   (free and near contact), estimate penetration (``d_est``) against the reading's,
   NIS (median, mean, p95; near and away from contacts), joint NEES with the FULL
   P block and its 2-sigma coverage, and the contact corrections. Independent of
   the configuration: the FSR against ``d_ref`` (confusion matrix outside a band,
   onset latency, ``d_ref`` at each onset -- its median estimates how far the map
   is off) and session health (ticks, IMU, readings, ``send_ms``).

4. FALSIFICATION, every run: if no FSR reading corrected anything in ``with_fsr``,
   ``no_fsr`` and ``with_fsr`` must be bit-identical. If they still differ, the
   comparison is inventing a difference and the numbers below are void.

5. THE BENCHMARK PER CYCLE (the 2026-12-15 handoff "EKF benchmark: RMSE, NEES
   and NIS"), on the session's configuration only. A cycle is one pass of a
   ``--trajectory`` (``ticks.csv``'s ``traj_pass``/``traj_state``): from its start
   to the next pass's start, the last one to the end of the log (the arm lags the
   plan ~0.4 s, so the pause at home is kept). A hand-driven session is one cycle,
   number 0. Per cycle, on the filter's IMU-update grid:

     RMSE, bias (mean of ref - est) and max per joint, wrapped to +-180 degrees,
     with the RMSE ``P`` predicts beside it; NEES over link1/link2 (J2, J3) with
     ``P_qq + R_ref`` (``--ref-std-deg``) and the share of steps inside the
     single-run 95 % chi-square bounds; J1 (the base, vertical axis: gravity says
     nothing about it) as its own NEES; NIS against ``m`` and its 95 % share; and
     the lag-1 autocorrelation of the whitened innovation (0 if white).

   Over the COMPLETE cycles of a session (and, with several sessions, of each
   trajectory) the NEES is averaged across cycles at each time since the cycle's
   start and checked against the R-run bounds. Each cycle is also written as
   ``analysis/runs/cycle_NN.npz`` in the handoff's format: ``t`` (s from the
   cycle's start), ``q_ref``, ``q_est`` (N, 3) rad, ``P`` (N, nx, nx) joints
   first, after the update, ``nu`` (N, m) and ``S`` (N, m, m) before it; plus
   ``t_abs``, ``nis``, ``cycle``, ``complete``, ``ref_offset_s``,
   ``ref_std_deg``, ``ref_t``/``ref_q`` (the raw readings) and ``joint_names``.
   ``P`` and ``S`` are not in the log: the bit-for-bit replay rebuilds them, so
   this works on any session that passes the gate. ``S`` is the one ``_correct``
   formed (Huber-inflated ``R`` included); the replay checks it gives the NIS.
   ``q_ref`` is the reading at ``t + offset`` (the best offset above).

   Not done here: the handoff's random initial estimate per run (a session
   initialises once, at rest), the inclinometer check of the reference (pass
   its spread as ``--ref-std-deg``), the baselines, and a settling cut.

Writes ``<dir>/analysis/``: ``report.txt``, ``metrics.json``, ``runs/`` and, with
matplotlib, three PNGs. Not linted by CI: run ``ruff`` by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import demo_teleop_real as dr
import mujoco as mj
import numpy as np
from teleop_log_real import load_session

from erp.analysis import (
    best_offset,
    contact_confusion,
    episodes,
    interpolate,
    joint_error,
    joint_nees,
    nis_by_window,
    onset_latencies,
    penetration_summary,
)
from erp.core.linalg import make_spd
from erp.core.types import Measurement
from erp.estimators import EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import load_config
from erp.sim.dynamics import MujocoContactGeometry

BAND_M = 2e-3            # unscored boundary of the confusion matrix
NEAR_M = 5e-3            # "near contact": d_ref below this
NIS_WINDOW_S = 0.5       # NIS "near" a contact onset
ONSET_WINDOW_S = 1.0     # FSR and reference onsets that are paired
MAX_OFFSET_S = 0.5
NEES_JOINTS = (1, 2)     # link1, link2 (J2, J3); J1 (vertical axis) is reported apart
CONF = 0.95              # the chi-square bounds' coverage
POOL_DT_S = 0.02         # grid the cycles' NEES is averaged on, s since cycle start


def chi2_cdf(x: float, k: float) -> float:
    """CDF of chi-square with ``k`` dof: the regularised gamma P(k/2, x/2).

    Series below ``a + 1``, Lentz continued fraction above (Numerical Recipes
    6.2). Here because SciPy is not a declared dependency.
    """
    a, h = 0.5 * k, 0.5 * x
    if h <= 0.0:
        return 0.0
    front = math.exp(-h + a * math.log(h) - math.lgamma(a))
    if h < a + 1.0:
        term = total = 1.0 / a
        ap = a
        for _ in range(10000):
            ap += 1.0
            term *= h / ap
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return min(1.0, total * front)
    tiny = 1e-300
    b = h + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    frac = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        frac *= d * c
        if abs(d * c - 1.0) < 1e-16:
            break
    return max(0.0, 1.0 - front * frac)


def chi2_ppf(p: float, k: float) -> float:
    """Inverse of ``chi2_cdf`` by bisection (monotone, so it cannot miss)."""
    lo, hi = 0.0, max(1.0, 2.0 * k)
    while chi2_cdf(hi, k) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chi2_cdf(mid, k) < p else (lo, mid)
    return 0.5 * (lo + hi)


def mean_bounds(dof: int, runs: int, conf: float = CONF) -> tuple[float, float]:
    """Two-sided ``conf`` bounds of the MEAN of ``runs`` chi-square(``dof``) values:
    chi2(runs * dof) / runs. One run, dof 2: 0.05 to 7.38; ten runs: 0.96 to 3.42."""
    a = 0.5 * (1.0 - conf)
    n = dof * runs
    return chi2_ppf(a, n) / runs, chi2_ppf(1.0 - a, n) / runs


@dataclass
class Config:
    """A filter configuration to replay the session with."""

    name: str
    fsr: bool
    threshold: float | None = None
    pen_on: float | None = None
    map_m: float = 0.0
    # Update Huber (`EKF.huber`). "session" = the session's (None before
    # 2026-12-14); 0 in `--vary huber=0` = no Huber.
    huber: float | str | None = "session"
    # The filter's accelerometer. "session" = the session's ("full" before 2026-12-15).
    acc: str = "session"


@dataclass
class Replay:
    """What one configuration produced. Absolute times, s."""

    config: Config
    t_x: Any                 # (n_ticks,) instant x DESCRIBES: t0 + steps * dt
    x: Any                   # (n_ticks, nx)
    Pqq: Any                 # (n_ticks, 3, 3) joint position block
    d_est: Any               # (n_ticks,) m, NaN without a map
    t_nis: Any
    nis: Any
    contacts: list[tuple[float, Any]] = field(default_factory=list)
    discarded: int = 0
    geo: Any = None
    # With `capture`, one row per IMU update, aligned with `t_nis`: x and P
    # AFTER it, innovation `nu` and `S` BEFORE it. None otherwise (memory).
    upd: dict[str, Any] | None = None


def session_acc(meta: dict[str, Any]) -> str:
    """The accelerometer the session ran with: "full" if it did not record one."""
    return str((meta.get("constants") or {}).get("ACC_MODEL", "full"))


def session_rest_q(meta: dict[str, Any]) -> Any:
    """The pose the session's filter started at rest in, model rad (``repr`` in
    ``meta.json``, so the same bits); None = home, as before 2026-12-16."""
    q = meta.get("rest_q_rad")
    return None if q is None else np.array([float(v) for v in q], dtype=np.float64)


def capture_updates(ekf: Any, n_imu: int) -> list[tuple[Any, ...]]:
    """Record ``(nu, S, x, P, nis)`` of every IMU correction ``ekf`` applies.

    Wraps THIS instance's ``_correct`` (the estimator is not touched): ``S`` is
    formed with the same arithmetic ``_correct`` uses, before calling it, then x
    and P are read after it. Contact corrections (``EKFFSR``, 1 channel) are
    told apart by size and skipped. The call itself is unchanged, so the replay
    stays bit for bit (the gate checks it).
    """
    out: list[tuple[Any, ...]] = []
    original = ekf._correct

    def correct(y: Any, H: Any, R_k: Any) -> float:
        S = make_spd(H @ ekf.P @ H.T + R_k)
        nis = original(y, H, R_k)
        if y.size == n_imu:
            out.append((y.copy(), S, ekf.x.copy(), ekf.P.copy(), nis))
        return float(nis)

    ekf._correct = correct
    return out


def replay(meta: dict[str, Any], tables: dict[str, Any], c: Config,
           capture: bool = False) -> Replay:
    """Run ``c``'s filter over the recorded measurements, tick by tick.

    ``capture``: also keep x, P, nu and S of every IMU update (``Replay.upd``)."""
    cfg = load_config()
    f = dr.build_filter(cfg, prop=meta["prop"], fsr=c.fsr, imu_kind=meta["imu"],
                        threshold=c.threshold if c.threshold is not None
                        else meta["fsr_threshold"],
                        pen_on=c.pen_on, map_shift_m=c.map_m,
                        horizon_s=float(meta["horizon_s"]),
                        huber=((meta.get("constants") or {}).get("HUBER_K")
                               if c.huber == "session" else c.huber),
                        accelerometer=(session_acc(meta) if c.acc == "session" else c.acc),
                        q_rest=session_rest_q(meta))
    ticks, smp = tables["ticks"], tables["samples"]
    t0 = float(meta["t0"])
    if not np.isclose(f.horizon, meta["horizon_s"]):
        raise SystemExit(f"horizon {f.horizon} != the session's {meta['horizon_s']}")
    clock = {"t": t0}
    runner = FilterRunner(f.ekf, t0=t0, buffer_horizon=f.horizon,
                          clock=dr._FnClock(lambda: clock["t"]), record=False)
    applied = dr.wrap_update(f.ekf, lambda: runner.steps)
    cap = capture_updates(f.ekf, len(meta["imu_rows"])) if capture else None
    n = int(f.sensor_rows.size)
    zcols = [f"z_{i}" for i in range(n)]
    if any(k not in smp for k in zcols):
        raise SystemExit(f"{c.name}: the session does not have {n} measurement columns")
    Z = np.column_stack([smp[k] for k in zcols]) if len(smp["tick"]) else np.zeros((0, n))
    tick_m = smp["tick"].astype(int)
    t_m = smp["t_sample"]
    t_ticks = ticks["t"]
    nt = t_ticks.size
    lo = np.searchsorted(tick_m, np.arange(nt), side="left")
    hi = np.searchsorted(tick_m, np.arange(nt), side="right")
    x = np.empty((nt, f.nx))
    Pqq = np.empty((nt, 3, 3))
    d_est = np.full(nt, np.nan)
    t_x = np.empty(nt)
    t_nis: list[float] = []
    nis: list[float] = []
    contacts: list[tuple[float, Any]] = []
    for k in range(nt):
        clock["t"] = float(t_ticks[k])
        for i in range(lo[k], hi[k]):
            runner.ingest(Measurement(z=Z[i], timestamp=float(t_m[i]), rows=f.sensor_rows,
                                      R=f.sensor_R, source="replay"))
        runner.advance_to_safe(clock["t"])
        for step, _, _, v in applied:
            t_nis.append(t0 + step * f.dt)
            nis.append(v)
        applied.clear()
        x[k] = f.ekf.x
        Pqq[k] = f.ekf.P[:3, :3]
        t_x[k] = t0 + runner.steps * f.dt
        if f.geo is not None:
            d_est[k] = f.geo.distance(f.ekf.x)[0]
        if isinstance(f.ekf, EKFFSR):
            contacts.extend((t0 + ct.step * f.dt, ct) for ct in f.ekf.take_contacts())
    upd = None
    if cap is not None:
        # One IMU correction per applied update, in order, with the same NIS.
        nis_cap = np.array([v[4] for v in cap])
        if nis_cap.size != len(nis) or not np.array_equal(nis_cap, np.array(nis)):
            raise SystemExit(f"{c.name}: captured {nis_cap.size} IMU corrections for"
                             f" {len(nis)} updates, or a different NIS: S is not the"
                             " filter's. The per-cycle benchmark would be wrong.")
        upd = {"nu": np.array([v[0] for v in cap]), "S": np.array([v[1] for v in cap]),
               "x": np.array([v[2] for v in cap]), "P": np.array([v[3] for v in cap])}
    return Replay(config=c, t_x=t_x, x=x, Pqq=Pqq, d_est=d_est, t_nis=np.array(t_nis),
                  nis=np.array(nis), contacts=contacts, discarded=runner.discarded,
                  geo=f.geo, upd=upd)


def gate(meta: dict[str, Any], tables: dict[str, Any], r: Replay) -> float:
    """max |x replayed - x recorded|. Must be exactly 0.0."""
    ticks = tables["ticks"]
    xr = np.column_stack([ticks[f"x_{i}"] for i in range(int(meta["nx"]))])
    diff = np.abs(r.x - xr)
    worst = float(diff.max()) if diff.size else 0.0
    if worst != 0.0:
        k = int(np.flatnonzero(diff.max(axis=1) > 0.0)[0])
        raise SystemExit(
            f"the replay does NOT reproduce the session: max |dx| = {worst:.3e}, first"
            f" differing tick {k} of {len(diff)}. Code or configuration changed since it"
            f" was recorded (session git: {meta['git'].get('commit', '?')[:8]}, diff"
            f" {meta['git'].get('diff_sha256', '?')[:8]}). Nothing below would hold."
        )
    return worst


@dataclass
class Reference:
    """The arm's read-back pose and what the map says about it."""

    t: Any           # (m,) s, request-response midpoint
    q: Any           # (m, 3) model rad
    qpos: Any        # (m, nv)
    n_failures: int
    round_trip: Any  # (m_all,) s, response - request


def reference(meta: dict[str, Any], tables: dict[str, Any]) -> Reference:
    b = tables["arm"]
    is_ang = b["kind"] == "angles" if b["kind"].dtype.kind == "U" else np.ones(0, bool)
    ok = is_ang & (b["ok"] == 1)
    api = np.column_stack([b[f"v_{i}"][ok] for i in range(4)])
    q = dr.JMAP.to_model_rad(api) if ok.any() else np.zeros((0, 3))
    t = 0.5 * (b["t_request"][ok] + b["t_response"][ok])
    rt = (b["t_response"] - b["t_request"])[is_ang]
    return Reference(t=t, q=q, qpos=dr.qpos_from_joints(q, float(meta["c_tendon"])),
                     n_failures=int(np.sum(is_ang & (b["ok"] != 1))), round_trip=rt)


class Map:
    """One configuration's map, to evaluate poses: distance and effector."""

    def __init__(self, meta: dict[str, Any], map_m: float, nx: int) -> None:
        plant_xml = dr.resolve_repo_path(*dr.base.PROP_MODELS[meta["prop"]].parts)
        self.model, self.data = dr.load_map(plant_xml, map_m)
        self.nv = int(self.model.nv)
        self.nx = nx
        self.geo = (MujocoContactGeometry(self.model, self.data, nx=nx)
                    if meta["prop"] in dr.base.FSR_PROPS else None)
        self.site = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "effector")

    def distance(self, qpos: Any) -> Any:
        if self.geo is None:
            return np.full(len(qpos), np.nan)
        x = np.zeros(self.nx)
        out = np.empty(len(qpos))
        for i, qp in enumerate(qpos):
            x[: self.nv] = qp
            out[i] = self.geo.distance(x)[0]
        return out

    def effector(self, qpos: Any) -> Any:
        """(m, 3) m, world position of the ``effector`` site (the dome with the FSR)."""
        if self.site < 0:
            return np.full((len(qpos), 3), np.nan)
        out = np.empty((len(qpos), 3))
        for i, qp in enumerate(qpos):
            self.data.qpos[: self.nv] = qp
            mj.mj_kinematics(self.model, self.data)
            out[i] = self.data.site_xpos[self.site]
        return out


def _p(v: Any, q: float) -> float:
    a = np.asarray(v, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def fsr_read(meta: dict[str, Any], tables: dict[str, Any]) -> tuple[Any, Any] | None:
    """(t, reading minus rest) of each sample, or None if the session had no FSR."""
    if not meta["fsr"]:
        return None
    smp = tables["samples"]
    col = f"z_{len(meta['sensor_rows']) - 1}"
    return smp["t_sample"], smp[col]


def measure(meta: dict[str, Any], tables: dict[str, Any], r: Replay, ref: Reference,
            mp: Map, fsr: tuple[Any, Any] | None, offset: float) -> dict[str, Any]:
    """One configuration's metrics against the reference."""
    m: dict[str, Any] = {"config": r.config.__dict__, "discarded": r.discarded}
    nv = int(meta["nv"])
    d_ref = mp.distance(ref.qpos)
    for name, off in (("zero", 0.0), ("best", offset)):
        e = joint_error(ref.t, ref.q, r.t_x, r.x[:, :3], offset=off)
        m[f"joint_error_{name}"] = {
            "offset_s": off, "n": int(e.err.shape[0]),
            "rms_deg": np.rad2deg(e.rms).tolist(),
            "max_deg": np.rad2deg(e.max_abs).tolist(),
            "rms_total_deg": float(np.rad2deg(e.rms_total)),
        }
    xi = interpolate(ref.t - offset, r.t_x, r.x[:, :nv])
    ok = np.all(np.isfinite(xi), axis=1)
    err = xi[ok, :3] - ref.q[ok]
    zones = {"free": d_ref[ok] > NEAR_M, "near": d_ref[ok] <= NEAR_M}
    if not np.isfinite(d_ref).any():
        zones = {"all": np.ones(int(ok.sum()), bool)}
    m["error_by_zone_deg"] = {
        z: {"n": int(s.sum()),
            "rms": np.rad2deg(np.sqrt(np.mean(err[s] ** 2, axis=0))).tolist() if s.any() else None}
        for z, s in zones.items()
    }
    p_est, p_ref = mp.effector(xi[ok]), mp.effector(ref.qpos[ok])
    de = (p_est - p_ref) * 1e3
    m["effector_mm"] = {"rms": float(np.sqrt(np.mean(np.sum(de**2, axis=1)))) if len(de) else None,
                        "p95": _p(np.linalg.norm(de, axis=1), 95),
                        "rms_vertical": float(np.sqrt(np.mean(de[:, 2] ** 2))) if len(de) else None}
    # Joint NEES with the full P block, at the nearest tick.
    k = np.clip(np.searchsorted(r.t_x, ref.t[ok] - offset), 0, len(r.t_x) - 1)
    nees, cov = joint_nees(err, r.Pqq[k])
    m["joint_nees"] = {"median": _p(nees, 50),
                       "mean": float(np.mean(nees)) if nees.size else None,
                       "target_median": 2.37, "coverage_2sigma": cov.tolist()}
    m["nis"] = {"n": int(r.nis.size), "median": _p(r.nis, 50), "p95": _p(r.nis, 95),
                "mean": float(np.mean(r.nis)) if r.nis.size else None,
                "target": len(meta["imu_rows"])}
    if fsr is not None:
        t_f, v_f = fsr
        thr = r.config.threshold if r.config.threshold is not None else float(meta["fsr_threshold"])
        onsets = [a for a, _ in episodes(t_f, v_f > thr)]
        near, far = nis_by_window(r.t_nis, r.nis, onsets, NIS_WINDOW_S)
        m["nis"]["near_contact_median"] = _p(near, 50)
        m["nis"]["away_from_contact_median"] = _p(far, 50)
    # Penetration of the estimate against the read pose's, at the read stamps.
    if mp.geo is not None and ok.any():
        d_est_ref = mp.distance(xi[ok])
        rp = penetration_summary(ref.t[ok], d_est_ref, d_ref[ok])
        m["penetration"] = {k2: float(v) if isinstance(v, float) else v
                            for k2, v in rp.__dict__.items()}
        m["penetration"]["max_d_est_ticks_mm"] = float(-np.nanmin(np.r_[r.d_est, 0.0]) * 1e3)
    on = [c for _, c in r.contacts if c.in_contact and c.innovation is not None]
    off = [c for _, c in r.contacts if not c.in_contact and c.innovation is not None]
    m["corrections"] = {
        "on": len(on), "off": len(off),
        "innovation_on_mm_median": _p([c.innovation * 1e3 for c in on], 50),
        "d_before_on_mm_median": _p([c.d_before * 1e3 for c in on], 50),
        "nis_on_median": _p([c.nis for c in on], 50),
    }
    return m


def measure_fsr(meta: dict[str, Any], ref: Reference, mp: Map,
                fsr: tuple[Any, Any] | None) -> dict[str, Any] | None:
    """The FSR against the read pose. Independent of the filter."""
    if fsr is None or mp.geo is None or ref.t.size == 0:
        return None
    t_f, v_f = fsr
    thr = float(meta["fsr_threshold"])
    d_ref = mp.distance(ref.qpos)
    # The FSR reading NEAREST each arm reading (20 vs 12.5 Hz).
    j = np.clip(np.searchsorted(t_f, ref.t), 1, len(t_f) - 1)
    j = np.where(np.abs(t_f[j - 1] - ref.t) < np.abs(t_f[j] - ref.t), j - 1, j)
    near = np.abs(t_f[j] - ref.t) <= 0.05
    on_ref = v_f[j] > thr
    cm = contact_confusion(on_ref[near], d_ref[near], band=BAND_M)
    onsets_f = np.array([a for a, _ in episodes(t_f, v_f > thr)])
    onsets_r = np.array([a for a, _ in episodes(ref.t, d_ref <= 0.0)])
    lat = onset_latencies(onsets_f, onsets_r, ONSET_WINDOW_S)
    d_on = (np.array([d_ref[int(np.argmin(np.abs(ref.t - t)))] for t in onsets_f])
            if onsets_f.size else np.zeros(0))
    return {
        "threshold": thr, "unit": meta["fsr_unit"], "band_mm": BAND_M * 1e3,
        "confusion": {"tp": cm.tp, "fp": cm.fp, "tn": cm.tn, "fn": cm.fn,
                      "boundary": cm.boundary, "no_ref": cm.no_ref,
                      "precision": cm.precision, "sensitivity": cm.sensitivity},
        "onsets_fsr": int(onsets_f.size), "onsets_ref": int(onsets_r.size),
        "onset_latency_s_median": _p(lat, 50),
        "d_ref_at_onset_mm": {"median": _p(d_on * 1e3, 50), "p10": _p(d_on * 1e3, 10),
                              "p90": _p(d_on * 1e3, 90)},
        "d_ref_min_mm": float(np.nanmin(d_ref) * 1e3),
    }


def health(meta: dict[str, Any], tables: dict[str, Any], ref: Reference) -> dict[str, Any]:
    ticks, smp, sp = tables["ticks"], tables["samples"], tables["setpoints"]
    dt_tick = np.diff(ticks["t"]) * 1e3
    dt_imu = np.diff(smp["t_sample"]) * 1e3 if smp["t_sample"].size > 1 else np.zeros(0)
    dur = float(ticks["t"][-1] - ticks["t"][0]) if ticks["t"].size > 1 else float("nan")
    rd = meta.get("reader") or {}
    return {
        "duration_s": dur,
        "tick_ms": {"p50": _p(dt_tick, 50), "p99": _p(dt_tick, 99), "max": _p(dt_tick, 100)},
        "compute_ms": {"p50": _p(ticks["ms_compute"], 50), "p99": _p(ticks["ms_compute"], 99)},
        "imu": {"hz": smp["t_sample"].size / dur if dur > 0 else None,
                "max_gap_ms": _p(dt_imu, 100), "discarded": int(ticks["discarded"][-1])},
        "readback": {"good": int(ref.t.size), "failures": ref.n_failures,
                     "hz": ref.t.size / dur if dur > 0 else None,
                     "round_trip_ms": {"p50": _p(ref.round_trip * 1e3, 50),
                                       "p99": _p(ref.round_trip * 1e3, 99)},
                     "exceptions": rd.get("exceptions"), "errors": rd.get("errors")},
        "setpoints": {"n": int(sp["t"].size),
                      "hz": sp["t"].size / dur if dur > 0 else None,
                      "send_ms": {"p50": _p(sp["send_ms"], 50), "p99": _p(sp["send_ms"], 99),
                                  "max": _p(sp["send_ms"], 100)}},
        "slow": _slow(tables["arm"]),
        "stalls": _stalls(tables),
    }


def _stalls(tables: dict[str, Any], threshold_ms: float = 50.0) -> dict[str, Any]:
    """Slow ``send``s and the arm reading they waited behind.

    A ``send`` waits for the arm lock while ``ArmReader`` has a read in flight; an
    unanswered read holds it ~0.2 s, and meanwhile the Qt tick stalls. For each
    ``send`` over ``threshold_ms``, the overlapping read that took longest, by kind
    and whether it answered. Also how many slow ticks had a slow ``send``: if all,
    the stall is the port, not compute or drawing. That is how
    ``get_error_information`` was found in ``20261214-144513``.
    """
    c, b, tk = tables["setpoints"], tables["arm"], tables["ticks"]
    sm = c["send_ms"]
    slow = np.flatnonzero(sm > threshold_ms)
    cause: dict[str, int] = {}
    rt = b["t_response"] - b["t_request"]
    for i in slow:
        t_a, t_b = c["t"][i], c["t"][i] + sm[i] * 1e-3
        over = np.flatnonzero((b["t_request"] <= t_b) & (b["t_response"] >= t_a))
        if over.size == 0:
            key = "no reading"
        else:
            k = over[int(np.argmax(rt[over]))]
            key = f"{b['kind'][k]} {'ok' if b['ok'][k] == 1 else 'FAILED'}"
        cause[key] = cause.get(key, 0) + 1
    slow_ticks = set(np.flatnonzero(tk["ms_compute"] > threshold_ms))
    with_send = slow_ticks & set(c["tick"][slow].astype(int))
    return {"threshold_ms": threshold_ms, "slow_sends": int(slow.size), "behind": cause,
            "slow_ticks": len(slow_ticks), "slow_ticks_with_slow_send": len(with_send)}


def _slow(b: dict[str, Any]) -> dict[str, Any]:
    """``is_moving`` / ``get_error_information``: how many readings and which values."""
    if b["kind"].dtype.kind != "U":
        return {}
    out: dict[str, Any] = {}
    for kind in ("is_moving", "get_error_information"):
        s = (b["kind"] == kind) & (b["ok"] == 1)
        if s.any():
            vals, count = np.unique(b["v_0"][s], return_counts=True)
            out[kind] = {str(int(v)): int(c) for v, c in zip(vals, count, strict=True)}
    return out


@dataclass
class Cycle:
    """One pass of the trajectory, absolute s on the tick clock."""

    k: int              # 1.. for passes; 0 = a hand-driven session as a whole
    t_start: float
    t_end: float        # next pass's start, or the log's end
    complete: bool      # the plan reached its end (not aborted, not cut)


def cycles(tables: dict[str, Any]) -> list[Cycle]:
    """The session's passes from ``ticks.csv`` (``traj_pass``, ``traj_state``)."""
    tk = tables["ticks"]
    t = tk["t"]
    st = tk["traj_state"]
    ps = tk["traj_pass"].astype(int)
    if st.dtype.kind != "U" or not np.any(st == "pass"):
        return [Cycle(0, float(t[0]), float(t[-1]), True)]
    starts = []
    for k in np.unique(ps[st == "pass"]):
        i = int(np.flatnonzero((ps == k) & (st == "pass"))[0])
        starts.append((int(k), float(t[i])))
    out = []
    for j, (k, ts) in enumerate(starts):
        te = starts[j + 1][1] if j + 1 < len(starts) else float(t[-1])
        done = bool(np.any((ps == k) & np.isin(st, ("pause", "tail", "done"))))
        out.append(Cycle(k, ts, te, done))
    return out


def cycle_masks(tables: dict[str, Any], t_abs: Any) -> list[tuple[Cycle, Any]]:
    """(cycle, boolean mask over ``t_abs``) per cycle: from its start to the next
    one's (excluded), the last one to the log's end (included)."""
    cyc = cycles(tables)
    out = []
    for i, c in enumerate(cyc):
        last = i == len(cyc) - 1
        out.append((c, (t_abs >= c.t_start) & ((t_abs <= c.t_end) if last
                                                else (t_abs < c.t_end))))
    return out


def per_cycle(tables: dict[str, Any], r: Replay, ref: Reference, offset: float,
              ref_var: float) -> tuple[list[dict[str, Any]], list[tuple[Any, Any]]]:
    """``cycle_metrics`` for every cycle of a captured replay (no files written).

    -> (metrics per cycle, (t since start, NEES) of each COMPLETE cycle). The
    reading at ``t + offset`` describes the pose the estimate has at ``t``."""
    u = r.upd
    assert u is not None, "replay with capture=True"
    q_ref_all = interpolate(r.t_nis + offset, ref.t, ref.q)
    out, series = [], []
    for c, s in cycle_masks(tables, r.t_nis):
        q_ref = q_ref_all[s]
        ok = np.all(np.isfinite(q_ref), axis=1)
        m = cycle_metrics(wrap_angle(q_ref[ok] - u["x"][s, :3][ok]), u["P"][s][ok],
                          u["nu"][s], u["S"][s], ref_var)
        nees = m.pop("_nees", None)
        if c.complete and nees is not None:
            series.append((r.t_nis[s][ok] - c.t_start, nees))
        out.append({"cycle": c.k, "complete": c.complete, "t_start_s": c.t_start,
                    "duration_s": c.t_end - c.t_start, **m})
    return out, series


def wrap_angle(a: Any) -> Any:
    """To (-pi, pi]."""
    return np.asarray(-((-np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi), dtype=np.float64)


def cycle_metrics(e: Any, P: Any, nu: Any, S: Any, ref_var: float) -> dict[str, Any]:
    """The handoff's numbers for one cycle. ``e`` (n, 3) wrapped ref - est, rad,
    rows with a reference only; ``P`` (n, nx, nx) at those rows; ``nu``/``S`` at
    EVERY update of the cycle. Also -> ``nees`` series under key ``_nees``."""
    m = nu.shape[1]
    out: dict[str, Any] = {"n_ref": int(e.shape[0]), "n_updates": int(nu.shape[0])}
    if e.shape[0]:
        d = np.einsum("nii->ni", P[:, :3, :3])
        out["rmse_deg"] = np.rad2deg(np.sqrt(np.mean(e**2, axis=0))).tolist()
        out["bias_deg"] = np.rad2deg(np.mean(e, axis=0)).tolist()
        out["max_deg"] = np.rad2deg(np.max(np.abs(e), axis=0)).tolist()
        out["rmse_pred_deg"] = np.rad2deg(np.sqrt(np.mean(d, axis=0))).tolist()
        ix = list(NEES_JOINTS)
        Pq = P[:, ix][:, :, ix] + ref_var * np.eye(len(ix))
        ej = e[:, ix]
        nees = np.einsum("ni,ni->n", ej, np.linalg.solve(Pq, ej[..., None])[..., 0])
        lo, hi = mean_bounds(len(ix), 1)
        out["nees"] = {"joints": [dr.base.JOINT_NAMES[i] for i in ix], "mean": float(nees.mean()),
                       "median": float(np.median(nees)), "ideal": len(ix),
                       "bounds": [lo, hi],
                       "in_bounds": float(np.mean((nees >= lo) & (nees <= hi)))}
        out["nees_j1_mean"] = float(np.mean(e[:, 0] ** 2 / (d[:, 0] + ref_var)))
        out["_nees"] = nees
    if nu.shape[0]:
        nis = np.einsum("ni,ni->n", nu, np.linalg.solve(S, nu[..., None])[..., 0])
        lo, hi = mean_bounds(m, 1)
        w = np.linalg.solve(np.linalg.cholesky(S), nu[..., None])[..., 0]
        a, b = w[:-1], w[1:]
        den = np.sqrt(np.sum(a**2, axis=0) * np.sum(b**2, axis=0))
        lag1 = np.sum(a * b, axis=0) / np.where(den > 0, den, np.nan)
        out["nis"] = {"mean": float(nis.mean()), "median": float(np.median(nis)),
                      "ideal": m, "bounds": [lo, hi],
                      "in_bounds": float(np.mean((nis >= lo) & (nis <= hi))),
                      "lag1_autocorr_mean": float(np.nanmean(lag1)) if a.size else None}
    return out


def pooled_nees(series: list[tuple[Any, Any]]) -> dict[str, Any] | None:
    """NEES averaged ACROSS cycles at each time since the cycle's start.

    ``series``: (t, nees) per complete cycle. Each is put on a ``POOL_DT_S`` grid
    up to the shortest cycle (linear interpolation; NEES is a smooth-ish series at
    100 Hz against a 12.5 Hz reference), averaged, and checked against the bounds
    of a mean of R chi-square values. Neighbouring steps are correlated, so the
    share inside is a description, not a test with n independent samples.
    """
    series = [(t, v) for t, v in series if len(t) > 1]
    if len(series) < 2:
        return None
    dof = len(NEES_JOINTS)
    t_end = min(float(t[-1]) for t, _ in series)
    grid = np.arange(0.0, t_end, POOL_DT_S)
    avg = np.mean([np.interp(grid, t, v) for t, v in series], axis=0)
    lo, hi = mean_bounds(dof, len(series))
    return {"cycles": len(series), "mean": float(avg.mean()), "ideal": dof,
            "bounds": [lo, hi], "in_bounds": float(np.mean((avg >= lo) & (avg <= hi))),
            "grid_s": [0.0, t_end, POOL_DT_S]}


def bench(folder: Path, meta: dict[str, Any], tables: dict[str, Any], r: Replay,
          ref: Reference, offset: float, ref_std_deg: float
          ) -> tuple[list[dict[str, Any]], list[tuple[Any, Any]]]:
    """Per-cycle metrics and ``analysis/runs/cycle_NN.npz``.

    -> (metrics per cycle, (t since start, NEES) of each COMPLETE cycle)."""
    u = r.upd
    assert u is not None, "replay with capture=True"
    ref_var = float(np.deg2rad(ref_std_deg)) ** 2
    dest = folder / "analysis" / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("cycle_*.npz"):
        old.unlink()
    t_abs = r.t_nis
    # The reading at t + offset describes the pose the estimate has at t.
    q_ref_all = interpolate(t_abs + offset, ref.t, ref.q)
    for c, s in cycle_masks(tables, t_abs):
        rs = (ref.t - offset >= c.t_start) & (ref.t - offset < c.t_end)
        np.savez_compressed(
            dest / f"cycle_{c.k:02d}.npz", t=t_abs[s] - c.t_start, q_ref=q_ref_all[s],
            q_est=u["x"][s, :3], P=u["P"][s], nu=u["nu"][s], S=u["S"][s], t_abs=t_abs[s],
            nis=r.nis[s], cycle=c.k, complete=c.complete, ref_offset_s=offset,
            ref_std_deg=ref_std_deg, ref_t=ref.t[rs], ref_q=ref.q[rs],
            joint_names=np.array(dr.base.JOINT_NAMES[:3]))
    out, series = per_cycle(tables, r, ref, offset, ref_var)
    t0 = float(meta["t0"])
    for m in out:
        m["t_start_s"] -= t0
    return out, series


def _cycle_rows(res: dict[str, Any]) -> list[str]:
    b = res.get("bench")
    if not b:
        return []
    L = ["", f"PER CYCLE (session's filter; reference std {b['ref_std_deg']:g} deg"
             + (" -- NOT measured, R_ref = 0" if b["ref_std_deg"] == 0 else "")
             + f"; offset {res['offset_s'] * 1e3:.0f} ms):",
         "  NEES over link1+link2 (J2, J3) + R_ref, ideal 2; J1 (base) apart, ideal 1;"
         f" NIS ideal {b['nis_ideal']}; [x%] = steps inside the single-step {CONF:.0%} bounds",
         f"  {'cyc':>3} {'ok':>3} {'dur s':>6}  {'RMSE J1/J2/J3 deg':>19}  {'pred by P':>17}"
         f"  {'bias J2/J3':>11}  {'NEES J23':>14}  {'J1':>6}  {'NIS':>14}  {'lag1':>5}"]
    for c in b["cycles"]:
        if "rmse_deg" not in c:
            L.append(f"  {c['cycle']:3d} {'y' if c['complete'] else 'n':>3}"
                     f" {c['duration_s']:6.1f}  no reference in this cycle")
            continue
        r_, p_, b_ = c["rmse_deg"], c["rmse_pred_deg"], c["bias_deg"]
        ne, ni = c["nees"], c.get("nis", {})
        L.append(f"  {c['cycle']:3d} {'y' if c['complete'] else 'n':>3} {c['duration_s']:6.1f}"
                 f"  {r_[0]:5.2f} {r_[1]:5.2f} {r_[2]:5.2f}    {p_[0]:5.2f} {p_[1]:5.2f}"
                 f" {p_[2]:5.2f}  {b_[1]:+5.2f} {b_[2]:+5.2f}"
                 f"  {ne['mean']:7.2f} [{ne['in_bounds']:4.0%}]  {c['nees_j1_mean']:6.2f}"
                 f"  {ni.get('mean', float('nan')):7.2f} [{ni.get('in_bounds', 0):4.0%}]"
                 f"  {ni.get('lag1_autocorr_mean') or float('nan'):5.2f}")
    p = b.get("pooled")
    if p:
        L.append(f"  NEES J23 averaged over {p['cycles']} complete cycles: mean {p['mean']:.2f}"
                 f" (ideal {p['ideal']}), {p['in_bounds']:.0%} of steps inside"
                 f" [{p['bounds'][0]:.2f}, {p['bounds'][1]:.2f}] (target ~{CONF:.0%})")
    else:
        L.append("  (fewer than 2 complete cycles: no average across cycles)")
    L.append(f"  per-cycle npz: analysis/runs/cycle_NN.npz ({len(b['cycles'])} file(s))")
    return L


def _row(name: str, m: dict[str, Any]) -> str:
    je = m["joint_error_best"]
    pen = m.get("penetration", {})
    co = m["corrections"]
    ef = m["effector_mm"]
    rms = float("nan") if ef["rms"] is None else ef["rms"]
    rz = float("nan") if ef["rms_vertical"] is None else ef["rms_vertical"]
    return (f"  {name:<22} err {je['rms_total_deg']:6.2f} deg  effector"
            f" {rms:6.1f} mm (z {rz:5.1f})"
            f"  pen max {pen.get('max_pen_est_mm', float('nan')):5.1f} mm excess"
            f" {pen.get('max_excess_mm', float('nan')):5.1f} mm  NIS med {m['nis']['median']:8.2f}"
            f"  NEES med {m['joint_nees']['median']:8.2f}  ON {co['on']:3d} OFF {co['off']:3d}")


def report(folder: Path, meta: dict[str, Any], res: dict[str, Any]) -> str:
    L = [f"session {folder.name}  ({meta['date']}, git {meta['git'].get('commit', '?')[:8]})",
         f"  arm {meta['arm']['name']}  imu {meta['imu']}  prop {meta['prop']}"
         f"  fsr {'yes' if meta['fsr'] else 'no'}",
         f"  trajectory {(meta['trajectory'] or {}).get('name', 'teleop by hand')}",
         f"  gate: replayed bit for bit, max |dx| = {res['gate']:.1e}",
         f"  offset (best, with the session's config): {res['offset_s'] * 1e3:.0f} ms"
         + ("  (the ESTIMATE lags the arm)" if res["offset_s"] < 0
            else "  (the reading arrives late)"),
         "", "PER CONFIGURATION (error at the best offset; against the arm's READING):"]
    for name, m in res["configs"].items():
        L.append(_row(name, m))
    if res.get("falsification"):
        L += ["", f"FALSIFICATION: {res['falsification']}"]
    L += _cycle_rows(res)
    if res.get("fsr"):
        f = res["fsr"]
        c = f["confusion"]
        di = f["d_ref_at_onset_mm"]
        L += ["", f"FSR against the read pose (threshold {f['threshold']:g} {f['unit']}, band"
                  f" {f['band_mm']:g} mm):",
              f"  TP {c['tp']}  FP {c['fp']}  TN {c['tn']}  FN {c['fn']}  boundary {c['boundary']}"
              f"  precision {c['precision']:.2f}  sensitivity {c['sensitivity']:.2f}",
              f"  onsets: FSR {f['onsets_fsr']}, reference {f['onsets_ref']}; median"
              f" latency {f['onset_latency_s_median'] * 1e3:.0f} ms",
              f"  d_ref at each FSR onset: median {di['median']:.1f} mm"
              f" (p10 {di['p10']:.1f}, p90 {di['p90']:.1f})"
              "  -- far from 0 = the map is off; try --vary map_mm=<-median>"]
    s = res["health"]
    sm = s["setpoints"]["send_ms"]
    L += ["", "HEALTH:",
          f"  {s['duration_s']:.1f} s; tick p50 {s['tick_ms']['p50']:.1f}"
          f" p99 {s['tick_ms']['p99']:.1f}"
          f" max {s['tick_ms']['max']:.1f} ms; compute p99 {s['compute_ms']['p99']:.1f} ms",
          f"  IMU {s['imu']['hz'] or 0:.1f} Hz, max gap {s['imu']['max_gap_ms']:.0f} ms,"
          f" discarded {s['imu']['discarded']}",
          f"  arm readback {s['readback']['hz'] or 0:.1f} Hz, {s['readback']['failures']} failures,"
          f" round trip p50 {s['readback']['round_trip_ms']['p50']:.1f} p99"
          f" {s['readback']['round_trip_ms']['p99']:.1f} ms",
          f"  setpoints {s['setpoints']['hz'] or 0:.1f} Hz, send p50 {sm['p50']:.2f}"
          f" p99 {sm['p99']:.2f} max {sm['max']:.2f} ms",
          f"  slow {s['slow'] or '-'}",
          f"  stalls: {s['stalls']['slow_ticks']} compute ticks > 50 ms,"
          f" {s['stalls']['slow_ticks_with_slow_send']} with a slow send;"
          f" {s['stalls']['slow_sends']} sends > 50 ms behind"
          f" {s['stalls']['behind'] or '-'}"]
    return "\n".join(L)


def figures(folder: Path, meta: dict[str, Any], reps: dict[str, Replay], ref: Reference,
            mp: Map, fsr: tuple[Any, Any] | None, offset: float) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    t0 = float(meta["t0"])
    shades: list[tuple[float, float]] = []
    if fsr is not None:
        shades = episodes(fsr[0] - t0, fsr[1] > float(meta["fsr_threshold"]))
    out: list[Path] = []

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 7))
    for name, r in reps.items():
        e = joint_error(ref.t, ref.q, r.t_x, r.x[:, :3], offset=offset)
        for j in range(3):
            ax[j].plot(e.t - t0, np.rad2deg(e.err[:, j]), lw=0.8, label=name)
    for j, jn in enumerate(dr.base.JOINT_NAMES[:3]):
        ax[j].set_ylabel(f"{jn} [deg]")
        for a, b in shades:
            ax[j].axvspan(a, b, color="0.85", lw=0)
    ax[0].legend(fontsize=8)
    ax[-1].set_xlabel("t [s]  (shaded: FSR ON)")
    fig.suptitle(f"joint error against the arm's reading (offset {offset * 1e3:.0f} ms)")
    out.append(folder / "joint_error.png")
    fig.savefig(out[-1], dpi=120)
    plt.close(fig)

    if mp.geo is not None:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(ref.t - t0, mp.distance(ref.qpos) * 1e3, "k.", ms=3, label="arm reading")
        for name, r in reps.items():
            ax.plot(r.t_x - t0, r.d_est * 1e3, lw=0.8, label=name)
        for a, b in shades:
            ax.axvspan(a, b, color="0.85", lw=0)
        ax.axhline(0.0, color="0.5", lw=0.5)
        ax.set_ylabel("d dome-solid [mm]")
        ax.set_xlabel("t [s]")
        ax.legend(fontsize=8)
        out.append(folder / "distance.png")
        fig.savefig(out[-1], dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    for name, r in reps.items():
        ax.semilogy(r.t_nis - t0, r.nis, lw=0.6, label=name)
    ax.axhline(len(meta["imu_rows"]), color="k", ls="--", lw=0.8)
    for a, b in shades:
        ax.axvspan(a, b, color="0.85", lw=0)
    ax.set_ylabel("NIS")
    ax.set_xlabel("t [s]")
    ax.legend(fontsize=8)
    out.append(folder / "nis.png")
    fig.savefig(out[-1], dpi=120)
    plt.close(fig)
    return out


def configurations(meta: dict[str, Any], vary: list[str]) -> list[Config]:
    """The session's first (the gate), then no_fsr and the variants."""
    live = Config("session", fsr=bool(meta["fsr"]), threshold=float(meta["fsr_threshold"]),
                  pen_on=float(meta["pen_on_m"]) if meta["pen_on_m"] else None)
    out = [live]
    if meta["fsr"]:
        out.append(Config("no_fsr", fsr=False))
    elif meta["prop"] in dr.base.FSR_PROPS:
        print("the session had no FSR (--no-fsr): no with_fsr to compare")
    for v in vary:
        key, _, vals = v.partition("=")
        if not meta["fsr"] and key not in ("huber", "acc"):
            raise SystemExit("--vary needs a session with the FSR (except huber and acc)")
        for s in vals.split(","):
            c = Config(f"{key}={s}", fsr=bool(meta["fsr"]), threshold=live.threshold,
                       pen_on=live.pen_on)
            if key == "acc":
                if s not in dr.MujocoDynamics.ACCELEROMETERS:
                    raise SystemExit(f"--vary acc: {s!r}; choices"
                                     f" {', '.join(dr.MujocoDynamics.ACCELEROMETERS)}")
                c.acc = s
                out.append(c)
                continue
            val = float(s)
            if key == "huber":
                c.huber = val if val > 0.0 else None
            elif key == "threshold":
                c.threshold = val
            elif key == "pen_on":
                c.pen_on = val
            elif key == "map_mm":
                c.map_m = val * 1e-3
            else:
                raise SystemExit(f"--vary: key {key!r}; choices threshold, pen_on, map_mm,"
                                 " huber, acc")
            out.append(c)
    return out


def analyze(folder: Path, vary: list[str], with_figures: bool,
            ref_std_deg: float = 0.0) -> dict[str, Any]:
    meta, tables = load_session(folder)
    configs = configurations(meta, vary)
    reps: dict[str, Replay] = {}
    res: dict[str, Any] = {"session": folder.name, "configs": {}}
    for c in configs:
        print(f"  replaying {c.name} ...", flush=True)
        reps[c.name] = replay(meta, tables, c, capture=c.name == "session")
        if c.name == "session":
            res["gate"] = gate(meta, tables, reps[c.name])
    # The session's run is with_fsr in the table if it had the FSR.
    if meta["fsr"]:
        reps = {("with_fsr" if k == "session" else k): v for k, v in reps.items()}
    ref = reference(meta, tables)
    if ref.t.size < 4:
        raise SystemExit(f"{folder.name}: {ref.t.size} good arm readings; recorded with"
                         " --no-readback? Without a reference there is no bench.")
    fsr = fsr_read(meta, tables)
    first = next(iter(reps.values()))
    offset = best_offset(ref.t, ref.q, first.t_x, first.x[:, :3], max_s=MAX_OFFSET_S)
    offset = 0.0 if not np.isfinite(offset) else offset
    res["offset_s"] = offset
    maps: dict[float, Map] = {}
    for name, r in reps.items():
        mm = r.config.map_m
        if mm not in maps:
            maps[mm] = Map(meta, mm, int(meta["nx"]))
        res["configs"][name] = measure(meta, tables, r, ref, maps[mm], fsr, offset)
    if "with_fsr" in reps and "no_fsr" in reps:
        corrected = any(c.innovation is not None for _, c in reps["with_fsr"].contacts)
        same = np.array_equal(reps["with_fsr"].x, reps["no_fsr"].x)
        if not corrected:
            res["falsification"] = ("OK: no contact correction and with/without FSR"
                                    " bit-identical" if same else
                                    "FAILED: with no correction, with and without FSR DIFFER."
                                    " The comparison invents differences; do not use these.")
        else:
            res["falsification"] = (f"not applicable: the FSR corrected"
                                    f" ({res['configs']['with_fsr']['corrections']['on']} ON);"
                                    " with and without FSR "
                                    f"{'identical (!)' if same else 'differ'}")
    res["fsr"] = measure_fsr(meta, ref, maps[0.0], fsr)
    per_cycle, series = bench(folder, meta, tables, first, ref, offset, ref_std_deg)
    first.upd = None        # P per update is large; the npz files have it
    res["bench"] = {"ref_std_deg": ref_std_deg, "nis_ideal": len(meta["imu_rows"]),
                    "cycles": per_cycle, "pooled": pooled_nees(series)}
    res["health"] = health(meta, tables, ref)
    dest = folder / "analysis"
    dest.mkdir(exist_ok=True)
    text = report(folder, meta, res)
    (dest / "report.txt").write_text(text + "\n", encoding="utf-8")
    (dest / "metrics.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    if with_figures:
        res["figures"] = [str(p) for p in figures(dest, meta, reps, ref, maps[0.0], fsr, offset)]
    print(text)
    res["trajectory"] = (meta["trajectory"] or {}).get("name", "teleop")
    res["_nees_series"] = series        # not in metrics.json: for the joint table
    return res


def export_trajectory(folder: Path, out: Path) -> None:
    """A session's ``setpoints.csv`` -> ``t,j1,j2,j3,j4`` in API degrees.

    Turns a hand-driven session (e.g. floor touches) into a repeatable bench plan
    (``--trajectory``). Setpoints are only sent when they change, so home is
    prepended one period before the first.
    """
    _, tables = load_session(folder)
    c = tables["setpoints"]
    if c["t"].size == 0:
        raise SystemExit("the session sent no setpoint")
    api = np.column_stack([c[f"api_{i}"] for i in range(4)])
    t = c["t"] - c["t"][0] + 1.0 / dr.STREAM_RATE_HZ
    t = np.r_[0.0, t]
    api = np.vstack([dr.JMAP.to_api_deg(np.zeros(3))[0], api])
    np.savetxt(out, np.column_stack([t, api]), delimiter=",", fmt="%.4f",
               header="t,j1,j2,j3,j4", comments="")
    print(f"{len(t)} points, {t[-1]:.1f} s -> {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--vary", nargs="*", default=[],
                    help="key=v1,v2 on with_fsr; keys threshold, pen_on (m), map_mm, huber, acc")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--export-trajectory", type=Path, default=None,
                    help="write ONE session's setpoints as a t,j1..j4 plan and exit")
    ap.add_argument("--ref-std-deg", type=float, default=0.0,
                    help="std of the get_angles reference, degrees, added to P_qq in the"
                         " per-cycle NEES (default 0: not measured; the handoff measures it"
                         " against an inclinometer)")
    args = ap.parse_args(argv)
    if args.ref_std_deg < 0.0:
        ap.error("--ref-std-deg must be >= 0")
    if args.export_trajectory is not None:
        if len(args.sessions) != 1:
            ap.error("--export-trajectory reads a single session")
        export_trajectory(args.sessions[0], args.export_trajectory)
        return 0
    results = []
    for s in args.sessions:
        print(f"\n== {s}")
        results.append(analyze(s, args.vary, not args.no_figures, args.ref_std_deg))
    if len(results) > 1:
        print("\nJOINT TABLE (by trajectory):")
        for tr in sorted({r["trajectory"] for r in results}):
            print(f" {tr}")
            group = [r for r in results if r["trajectory"] == tr]
            for r in group:
                for name, m in r["configs"].items():
                    print(_row(f"{r['session']}/{name}", m))
            # The handoff's repeats: every complete cycle of this plan, all sessions.
            cyc = [c for r in group for c in r["bench"]["cycles"]
                   if c["complete"] and "rmse_deg" in c]
            if cyc and tr != "teleop":
                rm = np.sqrt(np.mean([np.square(c["rmse_deg"]) for c in cyc], axis=0))
                p = pooled_nees([s for r in group for s in r["_nees_series"]])
                print(f"   {len(cyc)} complete cycles: RMSE J1/J2/J3"
                      f" {rm[0]:.2f} / {rm[1]:.2f} / {rm[2]:.2f} deg, mean NEES J23"
                      f" {np.mean([c['nees']['mean'] for c in cyc]):.2f}"
                      + ("" if p is None else
                         f", averaged across cycles {p['in_bounds']:.0%} inside"
                         f" [{p['bounds'][0]:.2f}, {p['bounds'][1]:.2f}]"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

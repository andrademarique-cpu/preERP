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

Writes ``<dir>/analysis/``: ``report.txt``, ``metrics.json`` and, with matplotlib,
three PNGs. Not linted by CI: run ``ruff`` by hand.
"""

from __future__ import annotations

import argparse
import json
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


def session_acc(meta: dict[str, Any]) -> str:
    """The accelerometer the session ran with: "full" if it did not record one."""
    return str((meta.get("constants") or {}).get("ACC_MODEL", "full"))


def replay(meta: dict[str, Any], tables: dict[str, Any], c: Config) -> Replay:
    """Run ``c``'s filter over the recorded measurements, tick by tick."""
    cfg = load_config()
    f = dr.build_filter(cfg, prop=meta["prop"], fsr=c.fsr, imu_kind=meta["imu"],
                        threshold=c.threshold if c.threshold is not None
                        else meta["fsr_threshold"],
                        pen_on=c.pen_on, map_shift_m=c.map_m,
                        horizon_s=float(meta["horizon_s"]),
                        huber=((meta.get("constants") or {}).get("HUBER_K")
                               if c.huber == "session" else c.huber),
                        accelerometer=(session_acc(meta) if c.acc == "session" else c.acc))
    ticks, smp = tables["ticks"], tables["samples"]
    t0 = float(meta["t0"])
    if not np.isclose(f.horizon, meta["horizon_s"]):
        raise SystemExit(f"horizon {f.horizon} != the session's {meta['horizon_s']}")
    clock = {"t": t0}
    runner = FilterRunner(f.ekf, t0=t0, buffer_horizon=f.horizon,
                          clock=dr._FnClock(lambda: clock["t"]), record=False)
    applied = dr.wrap_update(f.ekf, lambda: runner.steps)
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
    return Replay(config=c, t_x=t_x, x=x, Pqq=Pqq, d_est=d_est, t_nis=np.array(t_nis),
                  nis=np.array(nis), contacts=contacts, discarded=runner.discarded,
                  geo=f.geo)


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


def analyze(folder: Path, vary: list[str], with_figures: bool) -> dict[str, Any]:
    meta, tables = load_session(folder)
    configs = configurations(meta, vary)
    reps: dict[str, Replay] = {}
    res: dict[str, Any] = {"session": folder.name, "configs": {}}
    for c in configs:
        print(f"  replaying {c.name} ...", flush=True)
        reps[c.name] = replay(meta, tables, c)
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
    args = ap.parse_args(argv)
    if args.export_trajectory is not None:
        if len(args.sessions) != 1:
            ap.error("--export-trajectory reads a single session")
        export_trajectory(args.sessions[0], args.export_trajectory)
        return 0
    results = []
    for s in args.sessions:
        print(f"\n== {s}")
        results.append(analyze(s, args.vary, not args.no_figures))
    if len(results) > 1:
        print("\nJOINT TABLE (by trajectory):")
        for tr in sorted({r["trajectory"] for r in results}):
            print(f" {tr}")
            for r in (r for r in results if r["trajectory"] == tr):
                for name, m in r["configs"].items():
                    print(_row(f"{r['session']}/{name}", m))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fit each IMU's mounting rotation from still poses in recorded sessions.

    python scripts/calibrate_imu_mounting.py data/sessions/A [data/sessions/B ...]
    python scripts/calibrate_imu_mounting.py data/sessions/A --test data/sessions/C
    python scripts/calibrate_imu_mounting.py data/sessions/A --no-write

WHY. Each chip is mounted a few degrees rotated from the model's site. The rest
bias of ``demo_teleop_real.py`` hides that as an additive vector, which holds at
home and nowhere else: the residual grows with pose and the filter shifts J2/J3.
In ``20261215-184753`` IMU_0 was rotated 4.4 degrees (the 0.73 m/s^2 of "bias" at
home) and IMU_1 5.9, almost all about its gravity axis at home, which the rest
window cannot see and the filter read as J1 moving. ``erp.calibration.mounting``
explains the fit and its limits.

HOW. Per session (``teleop_log_real.py`` format, real IMU):
  - STILL WINDOWS: ``get_angles`` (``arm.csv``) moving less than ``STILL_TOL_DEG``
    for at least ``MIN_STILL_S``, minus the first ``MARGIN_S``, gyros below
    ``GYRO_MAX``.
  - MEASURED: the window's mean accelerometer BEFORE the bias, in the chip frame
    with the config's axis map (``samples + bias``, and if the session already ran
    with a mounting rotation, ``R^T`` of that, from ``meta.mounting``).
  - EXPECTED: the filter's GRAVITY ``h`` (``accelerometer="gravity"``) at the
    arm's read-back pose, ``act`` from the parallelogram.
  - FIT: ``mounting_rotation`` (Wahba) per IMU over all windows.

And it TESTS it, since a fit measured only on its own data says nothing: with
``--test`` on those sessions' windows; without, leaving one session out at a time
(with only one, even windows against odd). For each tested window it prints what
remains after subtracting that session's rest bias (its first window, at home),
without and with the rotation: the residual the filter would see.

WRITES ``data/processed/imu_mounting.json`` (R per link, angle, axis, residuals,
sessions) after confirmation. ``demo_teleop_real.py`` reads it at start with the
real IMU and records the matrices in ``meta.json``. Not linted by CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import demo_teleop_real as dr
import numpy as np
from teleop_log_real import FORMAT, load_session

from erp.calibration import MountingFit, mounting_rotation
from erp.io.config import load_config
from erp.io.paths import repo_root

STILL_TOL_DEG = 0.25
MIN_STILL_S = 1.0
MARGIN_S = 0.3
GYRO_MAX = 0.05          # rad/s, norm per IMU: `REST_GYRO_MAX`'s
MIN_SAMPLES = 10


class UnusableSession(Exception):
    """The session lacks what the fit needs (simulated IMU, no log)."""


@dataclass
class Window:
    session: str
    t: tuple[float, float]    # s from t0
    q_deg: Any                # (3,) read pose
    measured: dict[str, Any]  # link -> (3,) m/s^2, chip frame
    expected: dict[str, Any]  # link -> (3,) m/s^2, site frame


class Gravity:
    """The filter's gravity ``h``, at a read-back arm pose."""

    def __init__(self, prop: str) -> None:
        f = dr.build_filter(load_config(), prop=prop, fsr=False, imu_kind="real",
                            horizon_s=0.002, accelerometer="gravity")
        self.dyn = f.ekf.dyn
        self.nx = f.nx
        self.nv = int(f.model_b.nv)
        self.nu = int(f.model_b.nu)
        self.rows = {link: dr.rows_of(f.model_b, f"{link}_acc") for link in dr.LINKS}

    def __call__(self, q: Any, c_tendon: float) -> dict[str, Any]:
        x = np.zeros(self.nx)
        x[: self.nv] = dr.qpos_from_joints(q, c_tendon)[0]
        x[2 * self.nv:] = q
        z = self.dyn.observe(x, np.zeros(self.nu))[0]
        return {link: z[r] for link, r in self.rows.items()}


def windows(folder: Path, grav: dict[str, Gravity]) -> list[Window]:
    if not (folder / "meta.json").is_file():
        raise UnusableSession("no meta.json (predates the 2026-12-14 log)")
    meta, T = load_session(folder)
    if meta.get("format") != FORMAT or meta.get("imu") != "real":
        raise UnusableSession("simulated IMU")
    if meta["prop"] not in grav:
        grav[meta["prop"]] = Gravity(meta["prop"])
    g = grav[meta["prop"]]
    t0 = float(meta["t0"])
    c = float(meta["c_tendon"])
    b = T["arm"]
    ok = (b["kind"] == "angles") & (b["ok"] == 1)
    tb = 0.5 * (b["t_request"][ok] + b["t_response"][ok]) - t0
    qb = dr.JMAP.to_model_rad(np.column_stack([b[f"v_{i}"][ok] for i in range(4)]))
    smp = T["samples"]
    tm = smp["t_sample"] - t0
    n = len(meta["imu_rows"])
    Z = np.column_stack([smp[f"z_{i}"] for i in range(n)])
    bias = np.array([float(v) for v in meta["bias"]])[:n]
    raw = Z + bias
    # Columns per link, from the config's decoder (same order as `z`).
    dec = dr.build_decoder(load_config().imu)
    col_acc = {link: dec.indices_of([f"{link}_acc"]) for link in dr.LINKS}
    col_gyr = {link: dec.indices_of([f"{link}_gyro"]) for link in dr.LINKS}
    mounting = (meta.get("mounting") or {}).get("R") or {}
    for link, M in mounting.items():   # undo the rotation the session ran with
        Rt = np.asarray(M, dtype=np.float64)
        raw[:, col_acc[link]] = raw[:, col_acc[link]] @ Rt
        raw[:, col_gyr[link]] = raw[:, col_gyr[link]] @ Rt
    out: list[Window] = []
    i = 0
    while i < len(tb):
        j = i
        while j + 1 < len(tb) and np.abs(np.rad2deg(qb[j + 1] - qb[i])).max() < STILL_TOL_DEG:
            j += 1
        a, z = tb[i] + MARGIN_S, tb[j]
        i = j + 1
        if z - a < MIN_STILL_S - MARGIN_S:
            continue
        m = (tm >= a) & (tm <= z)
        m &= np.all([np.linalg.norm(raw[:, col_gyr[k]], axis=1) < GYRO_MAX
                     for k in dr.LINKS], axis=0)
        if m.sum() < MIN_SAMPLES:
            continue
        q = qb[(tb >= a - MARGIN_S) & (tb <= z)].mean(axis=0)
        out.append(Window(folder.name, (float(a), float(z)), np.rad2deg(q),
                          {k: raw[m][:, col_acc[k]].mean(axis=0) for k in dr.LINKS},
                          g(q[None], c)))
    return out


def fit(ws: list[Window]) -> dict[str, MountingFit]:
    return {link: mounting_rotation(np.array([w.measured[link] for w in ws]),
                                    np.array([w.expected[link] for w in ws]))
            for link in dr.LINKS}


def test(ws: list[Window], fits: dict[str, MountingFit]) -> None:
    """Residual, m/s^2, after each session's rest bias: without and with R."""
    print("  window                        J2     J3   | no rotation (link1 | link2)"
          "               | with rotation")
    for ses in sorted({w.session for w in ws}):
        ss = [w for w in ws if w.session == ses]
        home = ss[0]
        for w in ss[1:]:
            row = f"  {ses} {w.t[0]:5.1f}-{w.t[1]:5.1f}  {w.q_deg[1]:6.1f} {w.q_deg[2]:6.1f} |"
            for R in (None, "fit"):
                parts = []
                for link in dr.LINKS:
                    M = np.eye(3) if R is None else fits[link].R
                    bias = M @ home.measured[link] - home.expected[link]
                    r = M @ w.measured[link] - bias - w.expected[link]
                    parts.append(np.array2string(r, precision=2, suppress_small=True))
                row += " " + " ".join(parts) + " |"
            print(row)


def summary(fits: dict[str, MountingFit], ws: list[Window]) -> None:
    for link, f in fits.items():
        print(f"  {link}: {f.angle_deg:.2f} degrees about {np.round(f.axis, 3)};"
              f" spread {f.spread_deg:.1f} degrees; residual median"
              f" {np.median(f.residuals):.3f}, max {f.residuals.max():.3f} m/s^2"
              f" ({len(ws)} windows)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--test", nargs="*", type=Path, default=[],
                    help="sessions kept OUT of the fit and measured on")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    grav: dict[str, Gravity] = {}
    by_session: dict[str, list[Window]] = {}
    for c in args.sessions:
        try:
            by_session[c.name] = windows(c, grav)
        except UnusableSession as exc:
            print(f"{c.name}: {exc}, skipped")
    for s in [k for k, ws in by_session.items() if not ws]:
        print(f"{s}: no still window, skipped")
        del by_session[s]
    if not by_session:
        raise SystemExit("no session has still windows")
    for s, ws in by_session.items():
        print(f"{s}: {len(ws)} still windows, J2 {min(w.q_deg[1] for w in ws):.0f}.."
              f"{max(w.q_deg[1] for w in ws):.0f}, J3 {min(w.q_deg[2] for w in ws):.0f}.."
              f"{max(w.q_deg[2] for w in ws):.0f} degrees")
    every = [w for ws in by_session.values() for w in ws]
    try:
        fits = fit(every)
    except ValueError as exc:
        raise SystemExit(f"cannot fit: {exc}") from None
    print("\nFIT (all windows of the given sessions):")
    summary(fits, every)

    print("\nTEST (what the filter would see; tested windows were not in the fit):")
    if args.test:
        try:
            held_out = [w for c in args.test for w in windows(c, grav)]
        except UnusableSession as exc:
            raise SystemExit(f"--test: {exc}") from None
        test(held_out, fits)
    elif len(by_session) > 1:
        for s in by_session:
            if len(by_session[s]) < 2:
                continue    # home only: nothing to test
            rest = [w for k, ws in by_session.items() if k != s for w in ws]
            try:
                test(by_session[s], fit(rest))
            except ValueError as exc:
                print(f"  {s}: cannot fit without it ({exc})")
    else:
        ws = every
        try:
            test(ws[:1] + ws[1::2], fit(ws[0::2]))
        except ValueError as exc:
            print(f"  cannot fit with half the windows ({exc})")

    if args.no_write:
        return 0
    path = repo_root() / dr.MOUNTING_RELATIVE
    r = input(f"\nWrite {dr.MOUNTING_RELATIVE.as_posix()}"
              f"{' (replaces the current one)' if path.is_file() else ''}? [y/N] ").strip().lower()
    if r != "y":
        print("nothing written")
        return 0
    data = {
        "format": 1,
        "date": datetime.now().isoformat(timespec="seconds"),
        "sessions": sorted(by_session),
        "note": "R maps the chip frame (config axis map applied) to the site frame:"
                " v_site = R @ v. Accelerometer and gyro of the same chip.",
        "links": {link: {"R": f.R.tolist(), "angle_deg": f.angle_deg,
                         "axis": f.axis.tolist(), "spread_deg": f.spread_deg,
                         "residuals_m_s2": f.residuals.tolist()}
                  for link, f in fits.items()},
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dr.MOUNTING_RELATIVE.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

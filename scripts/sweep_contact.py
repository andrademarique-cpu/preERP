"""Sweep the TOOL's solref/solimp: the stiffest contact that is still stable.

    python scripts/sweep_contact.py

No flags, no viewer. The result is NOT used from here: the winner is written by
hand into ``mechanical/mujoco_assets/contact.xml``, the contact configuration of
EVERY simulation. This script is only the tool to choose it.

WHY THE TOOL IS ENOUGH. The only colliding part of the arm is the tool class
(contype = 2: ``ee_collider``, ``fsr_cyl``, ``fsr_tip``); floor and props are
passive (conaffinity = 2). With a higher ``priority`` the tool's parameters win
WHOLE in every contact (without it MuJoCo mixes them with the solid's 0.02 1
default). So one set holds for the floor, stairs, box, and the filter's MODELLED
floor, which uses the same geoms.

WHAT IT MEASURES, plant only (no filter), with the same scripts as
``measure_penetration.py`` and ``Teleop.jog``'s setpoint ramp:

  pen_hold   median of the tool's deepest penetration while resting, mm
  pen_max    peak, mm (the impact)
  flicker    fraction of steps WITHOUT force in the SETTLED part of a rest (gaps
             <= 20 ms, excluding SETTLE_S at impact and release). The bounce at
             dt = 2 ms: the force blinks to 0
  chatter    rms(f - 20 ms moving mean) / mean(f), settled, no convolution
             edges: fast oscillation
  cyl        fraction of the normal force on ``fsr_cyl`` (outside the
             ``<touch>``); only on plants with the adapter
  warn       solver warnings (mjData.warning) + NaN

RULE. Passes if, in EVERY run, flicker == 0, chatter < CHATTER_MAX, warn == 0, and
on the vertical floor cyl < CYL_MAX. The winner has the lowest pen_hold on the floor
with the adapter (that is EKFFSR's ``pen_on``) among those passing WHOSE stiffer
neighbour (next k, same zeta and solimp) also passes: the stability edge depends on
the effective mass, which changes with pose, and one notch of margin separates
"stable in these scripts" from "stable".

FALSIFICATION. k = 1e5 with zeta 1.6 and 2.5 bounced in the first pass; it is run
anyway and MUST fail. If it passes, the script exits with 2 and names no winner.

Not linted by CI.
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_teleop as base
import measure_penetration as mp

from erp.io.paths import resolve_repo_path
from erp.sim.plant import geoms_by_class, load_model
from erp.trajectory import slew_limit

# -- the grid -------------------------------------------------------------------
# NEGATIVE solref = (-k, -b): direct stiffness and damping, 1/s^2 and 1/s.
# b from a zeta: b = 2 zeta sqrt(k) (zeta = 1 critical).
#
# Second pass (2026-11-09), refined around the edge the first found (60 candidates,
# k 1e5-3e5, zeta 0.7-2.5, solimp 0.9-0.999): DAMPING sets the limit, at
# k dt^2 + 2 b dt ~ 4; every zeta 2.5 bounces, and the old -1e5 -1e3 sat on the edge
# (bouncing in `lateral` with a stiff ee_collider). solimp 0.99 0.999 cuts
# penetration ~5x without destabilising.
K = (1.0e5, 1.25e5, 1.5e5, 1.75e5, 2.0e5, 2.25e5, 2.5e5)
ZETA = (0.5, 0.7, 0.85, 1.0)
# (d0, dmax): contact impedance. Width 0.001 m, mid 0.5, power 2 like MuJoCo's default.
SOLIMP = ((0.95, 0.99), (0.99, 0.999), (0.995, 0.9995))
# FALSIFICATION: these MUST fail (they bounced in the first pass).
FALSE_ZETA = (1.6, 2.5)
FALSE_K = 1.0e5

CHATTER_MAX = 0.10
CYL_MAX = 0.02
GAP_MAX_STEPS = 10            # 20 ms: a longer gap is a new rest, not a bounce
SETTLE_S = 0.10               # the impact is dropped before pen_hold and chatter

# (script name, with adapter). `floor` with both tips: the ee_collider is a
# flat-faced cylinder against a plane, the multi-contact case. `box`: the bare arm
# resting the ee_collider on the box (MyPalletizer260_box.xml).
RUNS = (("floor", True), ("floor", False), ("lateral", True), ("stairs", True),
        ("box", False))
PEN_ON_RUN = ("floor", True)
XML_BOX = mp.XML_ARM.with_name("MyPalletizer260_box.xml")


@dataclass(frozen=True)
class Contact:
    k: float
    zeta: float
    solimp: tuple[float, float]

    @property
    def solref(self) -> tuple[float, float]:
        return (-self.k, -2.0 * self.zeta * np.sqrt(self.k))

    def margin(self, dt: float) -> float:
        """k dt^2 + 2 b dt: the first pass bounced above ~4 (at dt = 2 ms)."""
        return self.k * dt**2 + 2.0 * (2.0 * self.zeta * np.sqrt(self.k)) * dt

    def label(self) -> str:
        sr = self.solref
        return (f"{sr[0]:.2e} {sr[1]:5.0f} | {self.solimp[0]} {self.solimp[1]} "
                f"[{self.margin(0.002):.2f}]")


def apply(model: Any, c: Contact | None) -> None:
    """Write the contact into the tool geoms. None = the XML as is."""
    if c is None:
        return
    tool, _ = geoms_by_class(model)
    model.geom_priority[tool] = 1
    model.geom_solref[tool] = c.solref
    model.geom_solimp[tool] = (c.solimp[0], c.solimp[1], 0.001, 0.5, 2.0)


@dataclass
class Result:
    pen_hold_mm: float
    pen_max_mm: float
    flicker: float
    chatter: float
    cyl: float
    warn: int
    resting_s: float

    def passes(self, vertical: bool) -> bool:
        ok = (self.flicker == 0.0 and self.chatter < CHATTER_MAX and self.warn == 0
              and self.resting_s > 0.0)
        if vertical and not np.isnan(self.cyl):
            ok = ok and self.cyl < CYL_MAX
        return ok


def _rests(con: np.ndarray) -> list[tuple[int, int]]:
    """Spans [i0, i1) in contact, joining gaps of <= GAP_MAX_STEPS."""
    idx = np.flatnonzero(con)
    if idx.size == 0:
        return []
    spans, i0, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        if i - prev > GAP_MAX_STEPS + 1:
            spans.append((i0, prev + 1))
            i0 = int(i)
        prev = int(i)
    spans.append((i0, prev + 1))
    return spans


def box_script(q0: np.ndarray) -> mp.Script:
    """Lower the ee_collider onto the box and push 1 cm below the lid.

    The box is at (0, 0.160) with the lid at z = 0.080 (prop_box.xml), i.e. az 90
    degrees = J1 0. If 1 cm down has no pose, 5 mm is tried: it still pushes.
    """
    model = mj.MjModel.from_xml_path(str(resolve_repo_path(*XML_BOX.parts)))
    g = model.geom("box_geom").id
    cx, cy, cz = (float(v) for v in model.geom_pos[g])
    lid = cz + float(model.geom_size[g][2])
    r = float(np.hypot(cx, cy))
    above = mp.pose_for(model, 0.0, r, lid + 0.04, q0)
    for depth in (0.010, 0.005):
        try:
            below = mp.pose_for(model, 0.0, r, lid - depth, above)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("no pose to push the box")
    tgt, dur = mp.by_stops([(above, 0.3), (below, mp.HOLD_S), (above, 0.3), (q0, 0.0)], q0)
    return mp.Script("box", XML_BOX, dur, tgt)


def run(name: str, with_fsr: bool, c: Contact | None) -> Result:
    model0, _ = load_model(resolve_repo_path(*mp.XML_ARM.parts))
    q0 = np.asarray(model0.key("home").ctrl[:3], dtype=np.float64)
    g = box_script(q0) if name == "box" else mp.script(name, q0, with_fsr=with_fsr)
    model, data = load_model(resolve_repo_path(*g.plant.parts))
    # Like `Teleop.set_target`: the target is clipped to `ctrlrange`.
    lo, hi = np.asarray(model.actuator_ctrlrange, dtype=np.float64)[:3].T
    apply(model, c)
    tool, _ = geoms_by_class(model)
    tool_set = {int(h) for h in tool}
    cyl_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "fsr_cyl")

    ctrl = np.asarray(data.ctrl[:3], dtype=np.float64).copy()
    for _ in range(base.WARMUP_STEPS):
        data.ctrl[:3] = ctrl
        mj.mj_step(model, data)
    warn0 = int(sum(w.number for w in data.warning))

    dt = float(model.opt.timestep)
    n_tick = max(1, round((1.0 / base.RENDER_HZ) / dt))
    tick_s = 1.0 / base.RENDER_HZ
    pen, f_tot, f_cyl = [], [], []
    f6 = np.zeros(6)
    t, nan = 0.0, False
    while t < g.duration_s:
        ctrl = slew_limit(ctrl, np.clip(g.target(t), lo, hi), base.SLEW_RAD_S * tick_s)
        for _ in range(n_tick):
            data.ctrl[:3] = ctrl
            mj.mj_step(model, data)
            t += dt
            p, ft, fc = 0.0, 0.0, 0.0
            for i in range(int(data.ncon)):
                ct = data.contact[i]
                g1, g2 = int(ct.geom1), int(ct.geom2)
                if g1 not in tool_set and g2 not in tool_set:
                    continue
                mj.mj_contactForce(model, data, i, f6)
                fn = max(0.0, float(f6[0]))
                p = max(p, -float(ct.dist))
                ft += fn
                if cyl_id >= 0 and cyl_id in (g1, g2):
                    fc += fn
            pen.append(p)
            f_tot.append(ft)
            f_cyl.append(fc)
        if not np.all(np.isfinite(data.qpos)):
            nan = True
            break

    pen_a, f_a, fc_a = np.array(pen), np.array(f_tot), np.array(f_cyl)
    warn = int(sum(w.number for w in data.warning)) - warn0 + int(nan)
    spans = _rests(f_a > 0.0)
    settle = round(SETTLE_S / dt)
    # Everything is measured on the SETTLED part of each rest (SETTLE_S trimmed at
    # each end): the first pass counted the impact's micro-bounce as flicker
    # (0.02-0.03 for EVERY stable candidate, the XML included) and the "same"
    # convolution's edge as chatter (0.12 on the stairs for all).
    gaps = length = 0
    still: list[np.ndarray] = []
    chat: list[float] = []
    n_mean = GAP_MAX_STEPS
    for i0, i1 in spans:
        if i1 - i0 <= 2 * settle + n_mean:
            continue
        sl = slice(i0 + settle, i1 - settle)
        fs = f_a[sl]
        gaps += int(np.sum(fs == 0.0))
        length += fs.size
        still.append(pen_a[sl])
        mean = np.convolve(fs, np.ones(n_mean) / n_mean, mode="valid")
        centre = fs[(n_mean - 1) // 2:(n_mean - 1) // 2 + mean.size]
        if fs.mean() > 0.0:
            chat.append(float(np.sqrt(np.mean((centre - mean) ** 2)) / fs.mean()))
    pen_q = np.concatenate(still) if still else np.array([np.nan])
    return Result(
        pen_hold_mm=float(np.nanmedian(pen_q) * 1e3),
        pen_max_mm=float(pen_a.max(initial=0.0) * 1e3),
        flicker=gaps / length if length else 0.0,
        chatter=max(chat) if chat else 0.0,
        cyl=float(fc_a.sum() / f_a.sum()) if cyl_id >= 0 and f_a.sum() > 0 else float("nan"),
        warn=warn,
        resting_s=length * dt,
    )


def row(lbl: str, ms: dict[tuple[str, bool], Result], ok: bool) -> str:
    cells = []
    for r in RUNS:
        m = ms[r]
        cyl = "  -  " if np.isnan(m.cyl) else f"{m.cyl:5.2f}"
        cells.append(f"{m.pen_hold_mm:5.2f}/{m.pen_max_mm:5.2f} {m.flicker:5.3f} "
                     f"{m.chatter:5.3f} {cyl} {m.warn:2d}")
    return f"{lbl:<28}{'OK ' if ok else '-- '}" + " | ".join(cells)


def main() -> int:
    false = [Contact(FALSE_K, z, s) for s in SOLIMP for z in FALSE_ZETA]
    cands: list[Contact | None] = [None] + [
        Contact(k, z, s) for s, z, k in itertools.product(SOLIMP, ZETA, K)
    ] + list(false)
    head = " | ".join(f"{n}{'+fsr' if f else ''}: pen hold/max  flick chatt  cyl  w"
                      for n, f in RUNS)
    print(f"{'solref | solimp (d0 dmax)':<28}   {head}")
    results: dict[Contact | None, tuple[dict[tuple[str, bool], Result], bool]] = {}
    for c in cands:
        ms = {r: run(*r, c) for r in RUNS}
        ok = all(m.passes(vertical=r[0] == "floor") for r, m in ms.items())
        results[c] = (ms, ok)
        print(row("current XML" if c is None else c.label(), ms, ok), flush=True)

    def neighbour(c: Contact) -> Contact | None:
        i = K.index(c.k)
        return Contact(K[i + 1], c.zeta, c.solimp) if i + 1 < len(K) else None

    eligible = []
    for c, (ms, ok) in results.items():
        if c is None or not ok or c in false:
            continue
        v = neighbour(c)
        if v is not None and results[v][1]:
            eligible.append((ms[PEN_ON_RUN].pen_hold_mm, ms[PEN_ON_RUN].chatter, c))

    print()
    false_pass = [c for c in false if results[c][1]]
    if false_pass:
        print("FALSIFICATION BROKEN: " + ", ".join(c.label() for c in false_pass)
              + " pass -- they bounced in the first pass. The rule does not discriminate;"
              " do not trust the winner.")
        return 2
    print(f"falsification ok: the {len(false)} candidates that bounced fail.")
    if not eligible:
        print("No candidate passes with margin.")
        return 1
    pen, chat, c = min(eligible, key=lambda e: (e[0], e[1]))
    sr = c.solref
    print(f"WINNER: solref=\"{sr[0]:.4g} {sr[1]:.4g}\" "
          f"solimp=\"{c.solimp[0]} {c.solimp[1]} 0.001 0.5 2\"  "
          f"(zeta {c.zeta}; pen_hold floor+fsr {pen:.2f} mm, chatter {chat:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

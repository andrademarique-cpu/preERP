"""Tour of the 6 steps with cubic splines, without hitting the stairs.

    python scripts/plan_stairs.py               # plan, check and save the plan
    python scripts/plan_stairs.py --show        # also show it in MuJoCo
    python scripts/plan_stairs.py --show --pace 0.3   # slow motion
    python scripts/plan_stairs.py --show --close      # camera close to the dome
    python scripts/plan_stairs.py --no-avoid    # falsification: no lift, MUST fail
    python scripts/plan_stairs.py --measured-angles   # targets = measured angles

TARGETS FROM THE XML (the default). Each step's target is the tip (``effector``
site) at the CENTRE OF THE TOP FACE of its block in ``prop_real_stairs.xml``,
``--press`` mm inside, solved by inverse kinematics in the model (``aim``). That is
how the stairs are fine-tuned by hand: moving a block's ``pos`` (x, y) moves where
the real arm rests, and changing its height (z and size, both = height / 2) raises
or lowers it. The XML becomes "where to aim", absorbing the model's kinematic
error too.
  - ``--press`` 0 by default: GEOMETRIC CONTACT, the tip exactly on the top. Tune
    the XML with that until the real dome barely touches each step, then press
    with ``--press`` (mm, < 8). For reference: with ruler heights, the 2026-12-15
    hand takes leave the model's tip 0.5 to 3.1 mm below the top (median 2.0; the
    model's adapter is longer than the real one), so with the ruler XML and press
    0 the real dome ends ~2 mm above the real top.
  - The real-bench / 3D-model mismatch is corrected BY HAND in the XML; the script
    does not second-guess it. With a measured CSV, the table shows each target
    against the hand-taken tip, for reference only, and WARNS (without refusing) if
    a target is more than ``LOW_WARN_MM`` (5) below it: with position servos,
    going too low pushes the dome into the real block. ``--max-low <mm>`` makes
    that a refusal.
  - Running ``calibrate_stairs.py`` with the arm rewrites the measured blocks'
    (x, y): it overwrites hand tuning. Heights are kept.

``--measured-angles`` uses the hand-measured angles with the FSR tip mounted (the
newest ``stair_poses_mean*.csv``) as targets instead.

WHAT IT DOES. Tours home -> A1 -> A2 -> A3 -> B1 -> B2 -> B3 -> home, resting the
tip on each step. Each move between two steps is a CUBIC SPLINE IN JOINT ANGLES
(``erp.trajectory.clamped_cubic_spline``) through four knots:

    P_a  -- departure step, still (velocity 0)
    U_a  -- above P_a, at the safe height ``--height`` (not stopping)
    U_b  -- above P_b, at the same height (not stopping)
    P_b  -- arrival step, still (velocity 0)

``U`` moves J2/J3 with J1 fixed until the tip is at the safe height over the SAME
(x, y): vertical up and down, travel on top. Knot times come from the largest
joint move at ``--vel`` degrees/s.

HOW IT IS CHECKED. Sampled at 200 Hz; at each sample the pose goes into the model
(kinematics, ``mj_forward``) and ``mj_geomDistance`` measures each tool geom's
(``contype=2``) distance to each block and to the board. The rule:

  - board and other blocks: distance >= ``--margin`` (10 mm by default);
  - the departure or arrival block, while the dome is OVER it (within its
    footprint plus ``XY_SLACK_M`` and no more than ``REST_TOL_M`` below its top):
    the dome may touch it -- the goal -- and the rest of the tool only must not
    pass through it (>= 0).

A failing move (collision or joint limits) is retried STOPPING at U (three
rest-to-rest pieces, straighter, no overshoot), then raising the safe height 1 cm
at a time. The whole plan also goes through ``JMAP.validate`` with the J3(J2)
envelope: API boxes, XML ranges, measured envelope and peak speed <= 120 deg/s.

WHY THE REST TOLERANCE IS NOT ZERO. With measured angles the MODEL's dome ends 2.8
to 6.2 mm inside each block: the model's adapter (36.5 mm, PROVISIONAL dimensions
in MyPalletizer260_fsr.xml) is ~4 mm longer than the real one. Elsewhere the error
is on the SAFE side: the model thinks the tip is lower than it is.

WHAT IT DOES NOT DO. Sends nothing to the robot: it plans, checks and saves
``data/processed/stair_plan.csv`` (t, J1..J4 in API degrees, 25 Hz). It knows
nothing of the real arm's ~395 ms lag: the plan is the setpoint.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_teleop_real import jmap_with_envelope
from mirror_arm import (
    MAX_PRESS_MM,
    XML_FSR_STAIRS,
    classify,
    latest_csv,
    paint,
    set_q,
    tendon_sum,
)

from erp.io.paths import resolve_repo_path
from erp.sim.plant import load_model
from erp.trajectory import clamped_cubic_spline, resample

ORDER = ("A1", "A2", "A3", "B1", "B2", "B3")
CHECK_HZ = 200.0           # sampling to check collisions
PLAN_RATE_HZ = 25.0        # the saved CSV: the rate it is sent to the arm at
T_MIN_S = 0.4              # no piece between knots lasts less than this
XY_SLACK_M = 0.012         # measured steps land 3-10 mm from the block centre
REST_TOL_M = 0.008         # the model's dome enters up to 6.2 mm (long tip)
LOW_WARN_MM = 5.0          # target below the hand take: warn (no refusal)
DIST_MAX_M = 0.05          # mj_geomDistance searches no further
GREEN = np.array([0.1, 0.8, 0.2, 0.8], dtype=np.float32)
RED = np.array([0.95, 0.1, 0.1, 1.0], dtype=np.float32)


@dataclass
class Scene:
    """The loaded model and the ids the check needs."""

    model: Any
    data: Any
    l0: float
    tool: list[int]
    dome: int
    blocks: dict[str, int]
    floor: int

    @classmethod
    def load(cls, xml: Path) -> Scene:
        model, data = load_model(resolve_repo_path(*xml.parts))
        tool = [g for g in range(model.ngeom) if int(model.geom_contype[g]) == 2]
        names = {model.geom(g).name: g for g in range(model.ngeom)}
        dome = names.get("fsr_tip", names["ee_collider"])
        blocks = {n.removeprefix("stair_"): g for n, g in names.items()
                  if n.startswith("stair_")}
        if set(blocks) != set(ORDER):
            raise SystemExit(f"{xml.name} lacks the 6 blocks stair_A1..stair_B3: {sorted(blocks)}")
        return cls(model, data, tendon_sum(model), tool, dome, blocks, names["floor"])

    def tip(self, q: np.ndarray) -> np.ndarray:
        """(3,) position of the ``effector`` site (the dome's tip), m, world frame."""
        set_q(self.model, self.data, q, self.l0)
        return np.asarray(self.data.site("effector").xpos, dtype=np.float64).copy()

    def top(self, block: str) -> tuple[np.ndarray, float]:
        """((x, y) of the centre, z of the top face) of a block, m."""
        g = self.blocks[block]
        pos, size = self.model.geom_pos[g], self.model.geom_size[g]
        return np.array(pos[:2], dtype=np.float64), float(pos[2] + size[2])


def aim(sc: Scene, point: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """(3,) model radians (J1-J3) putting the tip at ``point`` (m, world frame).

    Gauss-Newton on all three joints with a finite-difference Jacobian, steps
    clipped to 0.2 rad so as not to jump branch far from the seed.
    """
    x = np.array(seed, dtype=np.float64)
    for _ in range(50):
        p = sc.tip(x)
        f = p - point
        if np.max(np.abs(f)) < 1e-6:
            return x
        jac = np.zeros((3, 3))
        for k in range(3):
            dx = x.copy()
            dx[k] += 1e-6
            jac[:, k] = (sc.tip(dx) - p) / 1e-6
        x -= np.clip(np.linalg.solve(jac, f), -0.2, 0.2)
    raise RuntimeError(f"tip unreachable at {np.round(point * 1000, 1)} mm")


def targets_from_xml(sc: Scene, measured: dict[str, np.ndarray], press_m: float,
                     max_low_m: float | None) -> dict[str, np.ndarray]:
    """{step: (3,) rad} with the tip at its block's top centre, ``press_m`` inside.

    ``measured`` (the hand takes, may be empty) seeds the IK and is the table's
    reference. A target more than ``LOW_WARN_MM`` below its take is warned about;
    more than ``max_low_m`` (if not None) is refused.
    """
    p0 = sc.tip(np.zeros(3))
    out: dict[str, np.ndarray] = {}
    problems: list[str] = []
    print(f"\ntargets from the XML: tip at the centre of each top, {press_m * 1000:.1f} mm"
          " inside\n")
    print(f"{'step':<8}{'x cm':>8}{'y cm':>8}{'z cm':>8}   vs hand take:    "
          f"{'dx mm':>6}{'dy mm':>7}{'dz mm':>7}{'dJ1':>7}{'dJ2':>6}{'dJ3':>6} degrees")
    for p in ORDER:
        c, top = sc.top(p)
        point = np.array([c[0], c[1], top - press_m])
        meas = measured.get(p)
        if meas is not None:
            seeds = [meas]
        else:
            az = np.arctan2(c[1], c[0]) - np.arctan2(p0[1], p0[0])
            seeds = [np.array([az, 0.3, 0.0]), np.array([-az, 0.3, 0.0])]
        q = None
        for s in seeds:
            try:
                q = aim(sc, point, s)
                break
            except (RuntimeError, np.linalg.LinAlgError):
                continue
        if q is None:
            problems.append(f"{p}: the centre of its top is unreachable")
            continue
        out[p] = q
        line = f"{p:<8}{point[0] * 100:8.2f}{point[1] * 100:8.2f}{point[2] * 100:8.2f}   "
        if meas is None:
            print(line + "  (no hand take)")
            continue
        d = (point - sc.tip(meas)) * 1000.0
        dq = np.rad2deg(q - meas)
        print(line + f"{'':16}{d[0]:+6.1f}{d[1]:+7.1f}{d[2]:+7.1f}"
              f"{dq[0]:+7.1f}{dq[1]:+6.1f}{dq[2]:+6.1f}")
        if max_low_m is not None and d[2] < -max_low_m * 1000.0:
            problems.append(f"{p}: the target is {-d[2]:.1f} mm below the hand take"
                            f" (--max-low {max_low_m * 1000:g})")
        elif d[2] < -LOW_WARN_MM:
            print(f"  WARNING {p}: {-d[2]:.1f} mm below the hand take; if the real dome"
                  " already touched there, it will push the block")
    if problems:
        for pr in problems:
            print(f"TARGET REFUSED: {pr}")
        raise SystemExit("PLAN REFUSED by its targets. Not saved.")
    if not measured:
        print("(no measured CSV: no hand take to compare with)")
    return out


def above(sc: Scene, q: np.ndarray, z_goal: float) -> np.ndarray:
    """Same J1 and same tip (x, y) as ``q``, with the tip at height ``z_goal``.

    Gauss-Newton on (horizontal radius, z) with J2/J3 free and a finite-difference
    Jacobian in the model.
    """
    p0 = sc.tip(q)
    goal = np.array([np.hypot(p0[0], p0[1]), z_goal])
    x = np.array(q, dtype=np.float64)

    def rz(v: np.ndarray) -> np.ndarray:
        p = sc.tip(v)
        return np.array([np.hypot(p[0], p[1]), p[2]])

    for _ in range(30):
        f = rz(x) - goal
        if np.max(np.abs(f)) < 1e-5:
            return x
        jac = np.zeros((2, 2))
        for k in (1, 2):
            dx = x.copy()
            dx[k] += 1e-5
            jac[:, k - 1] = (rz(dx) - rz(x)) / 1e-5
        x[1:] -= np.linalg.solve(jac, f)
    raise RuntimeError(f"no pose at z = {z_goal * 100:.1f} cm above q = {np.rad2deg(q)}")


@dataclass
class Leg:
    """One move between two stops, with its check result."""

    start: str
    end: str
    t: np.ndarray
    q: np.ndarray
    mode: str
    height_m: float
    clearance_mm: float = np.inf
    worst: str = ""
    bad: list[float] = field(default_factory=list)
    limits: str = ""   # empty if the leg respects boxes, XML and envelope

    @property
    def ok(self) -> bool:
        return not self.bad and not self.limits


def knot_times(knots: list[np.ndarray], vel_rad_s: float) -> np.ndarray:
    """Time of each knot: the largest joint move between knots at ``vel_rad_s``."""
    dur = [max(T_MIN_S, float(np.max(np.abs(b - a))) / vel_rad_s)
           for a, b in itertools.pairwise(knots)]
    return np.concatenate([[0.0], np.cumsum(dur)])


def spline(knots: list[np.ndarray], vel_rad_s: float, stop: bool) -> tuple[np.ndarray, ...]:
    """(t, q) sampled at CHECK_HZ. ``stop``: zero velocity at every knot."""
    tk = knot_times(knots, vel_rad_s)
    qk = np.array(knots)
    if not stop:
        t = np.arange(0.0, tk[-1], 1.0 / CHECK_HZ)
        t = np.append(t, tk[-1])
        return t, clamped_cubic_spline(tk, qk, t)[0]
    ts, qs = [], []
    for i in range(len(knots) - 1):
        t = np.arange(tk[i], tk[i + 1], 1.0 / CHECK_HZ)
        ts.append(t)
        qs.append(clamped_cubic_spline(tk[i:i + 2], qk[i:i + 2], t)[0])
    ts.append(np.array([tk[-1]]))
    qs.append(qk[-1:])
    return np.concatenate(ts), np.vstack(qs)


def check(sc: Scene, leg: Leg, margin_m: float) -> None:
    """Fill the leg's ``clearance_mm``, ``worst`` and ``bad`` per the docstring's rule."""
    m, d = sc.model, sc.data
    ends = [b for b in (leg.start, leg.end) if b in sc.blocks]
    clearance, worst, bad = np.inf, "", []
    for t, q in zip(leg.t, leg.q, strict=True):
        p = sc.tip(q)
        ok = True
        for name, g_obs in [("board", sc.floor), *sc.blocks.items()]:
            resting = False
            if name in ends:
                c, z_top = sc.top(name)
                resting = (np.max(np.abs(p[:2] - c)) <= 0.015 + XY_SLACK_M
                           and p[2] >= z_top - REST_TOL_M)
            for g in sc.tool:
                dist = float(mj.mj_geomDistance(m, d, g, g_obs, DIST_MAX_M, None))
                if resting:
                    if g == sc.dome:
                        continue          # touching the step is the goal
                    required = 0.0        # the rest must not pass through it
                else:
                    required = margin_m
                    if dist < clearance:
                        clearance, worst = dist, f"{name} ({m.geom(g).name})"
                if dist < required:
                    ok = False
        if not ok:
            bad.append(float(t))
    leg.clearance_mm, leg.worst, leg.bad = clearance * 1000.0, worst, bad


def check_limits(jmap: Any, sc: Scene, leg: Leg) -> None:
    """Fill ``limits`` with what ``JointMap.validate`` objects to, or leave it empty.

    Per leg, not only at the end, because it decides the retry: a spline PASSING a
    knot with velocity can overshoot. Measured: with steps 1 to 15 cm from the base,
    lifting the tip to 12 cm asks J2 ~1 degree and the smooth spline takes J2 down to
    -5.7 (the API reaches -2). Stopping at each knot makes each piece a rest-to-rest
    cubic, monotone between its ends.
    """
    try:
        jmap.validate(leg.q, sc.model, leg.t, verbose=False)
        leg.limits = ""
    except ValueError as err:
        leg.limits = str(err).splitlines()[1].strip(" -")


def plan_leg(sc: Scene, jmap: Any, start: str, qa: np.ndarray, end: str,
             qb: np.ndarray, args: argparse.Namespace) -> Leg:
    """The first plan passing the check: smooth, then stopping, then higher."""
    vel = np.deg2rad(args.vel)
    if args.no_avoid:
        t, q = spline([qa, qb], vel, stop=False)
        leg = Leg(start, end, t, q, "direct", 0.0)
        check(sc, leg, args.margin / 1000.0)
        check_limits(jmap, sc, leg)
        return leg
    leg = None
    for lift in range(4):
        z = args.height / 100.0 + 0.01 * lift
        knots = [qa]
        if start != "home":
            knots.append(above(sc, qa, z))
        if end != "home":
            knots.append(above(sc, qb, z))
        knots.append(qb)
        for stop in (False, True):
            t, q = spline(knots, vel, stop)
            leg = Leg(start, end, t, q, "stopping at U" if stop else "smooth", z)
            check(sc, leg, args.margin / 1000.0)
            check_limits(jmap, sc, leg)
            if leg.ok:
                return leg
    assert leg is not None
    return leg


def join(legs: list[Leg]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate the legs into one (t, q), without repeating the stops."""
    ts, qs, t0 = [], [], 0.0
    for i, leg in enumerate(legs):
        sl = slice(0 if i == 0 else 1, None)
        ts.append(leg.t[sl] + t0)
        qs.append(leg.q[sl])
        t0 += leg.t[-1]
    return np.concatenate(ts), np.vstack(qs)


def surface_below(sc: Scene, p: np.ndarray) -> tuple[str, float]:
    """(name, top z in m) of the surface under the tip: a step or the board.

    A step counts if the tip is over its footprint plus ``XY_SLACK_M``, the same rule
    ``check`` uses for "over".
    """
    for name in sc.blocks:
        c, z_top = sc.top(name)
        if np.max(np.abs(p[:2] - c)) <= 0.015 + XY_SLACK_M:
            return name, z_top
    return "board", 0.0


def squashed_dome(r: float, c: float) -> tuple[float, float]:
    """(horizontal radius, height) of the half dome of radius ``r`` squashed by ``c``, m.

    Silicone is nearly incompressible, so the half sphere's VOLUME, (2/3) pi r^3, is
    kept with a half ellipsoid of height h = r - c: a^2 h = r^3, a = r sqrt(r / h).
    Geometry, not a material model: it says how much the rubber must squash for
    the pose to be possible, not with what force. The FSR measures that.
    """
    h = max(r - c, 0.15 * r)   # do not draw a dome of zero height
    return r * float(np.sqrt(r / h)), h


def squash_colour(c_mm: float) -> np.ndarray:
    """Grey undeformed -> orange at 3 mm -> red from MAX_PRESS_MM."""
    grey = np.array([0.2, 0.2, 0.22, 1.0])
    orange = np.array([1.0, 0.55, 0.1, 1.0])
    red = np.array([0.95, 0.1, 0.1, 1.0])
    if c_mm <= 3.0:
        f = c_mm / 3.0
        return np.asarray(grey + f * (orange - grey), dtype=np.float32)
    f = min(1.0, (c_mm - 3.0) / (MAX_PRESS_MM - 3.0))
    return np.asarray(orange + f * (red - orange), dtype=np.float32)


def show(sc: Scene, t: np.ndarray, q: np.ndarray, legs: list[Leg],
         pace: float = 1.0, close: bool = False) -> None:
    """Play the plan in a loop, with the tip's trail and the squashed rubber.

    The model's dome is a RIGID sphere: pressing sinks it into the step. Here it is
    hidden while touching and the SQUASHED half dome is drawn instead
    (``squashed_dome``), coloured by how much it deforms (``squash_colour``).

    ``pace`` < 1 plays in slow motion; ``close`` makes the camera follow the tip.
    """
    m, d = sc.model, sc.data
    colours = {g: m.geom_rgba[g].copy() for g in sc.blocks.values()}
    r_dome = float(m.geom_size[sc.dome][0])
    rgba_dome = m.geom_rgba[sc.dome].copy()
    bad = {round(x, 6) for x in join_bad(legs)}
    stride = max(1, len(t) // 400)
    trail = [(sc.tip(q[i]), round(float(t[i]), 6) in bad) for i in range(0, len(t), stride)]
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        scn = v.user_scn
        n_trail = min(len(trail), scn.maxgeom - 1)   # the last slot is the dome
        for i in range(n_trail):
            p, is_bad = trail[i]
            mj.mjv_initGeom(scn.geoms[i], mj.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.002, 0.0, 0.0]), p, np.eye(3).flatten(),
                            RED if is_bad else GREEN)
        scn.ngeom = n_trail
        if close:
            v.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = m.geom_bodyid[sc.dome]
            v.cam.distance = 0.18
            v.cam.elevation = -8.0
        print("Window open: the plan loops. Close it to finish.")
        t0 = time.perf_counter()
        while v.is_running():
            now = ((time.perf_counter() - t0) * pace) % t[-1]
            i = min(int(np.searchsorted(t, now)), len(t) - 1)
            with v.lock():
                set_q(m, d, q[i], sc.l0)
                states = classify(m, d)
                paint(m, colours, states)
                p = np.array(d.site("effector").xpos, dtype=np.float64)
                surf, z_surf = surface_below(sc, p)
                gap_mm = (p[2] - z_surf) * 1000.0
                if gap_mm < 0.0:
                    # The rubber touches: hide the rigid sphere and draw it squashed.
                    c = -gap_mm / 1000.0
                    a, h = squashed_dome(r_dome, c)
                    centre = np.array(d.geom_xpos[sc.dome], dtype=np.float64)
                    m.geom_rgba[sc.dome][3] = 0.0
                    mj.mjv_initGeom(scn.geoms[n_trail], mj.mjtGeom.mjGEOM_ELLIPSOID,
                                    np.array([a, a, h]), centre,
                                    np.asarray(d.geom_xmat[sc.dome], dtype=np.float64),
                                    squash_colour(-gap_mm))
                    scn.ngeom = n_trail + 1
                else:
                    m.geom_rgba[sc.dome] = rgba_dome
                    scn.ngeom = n_trail
                deg = np.rad2deg(q[i])
                lines = [f"t {now:5.1f} / {t[-1]:.1f} s",
                         f"J1 {deg[0]:6.1f}  J2 {deg[1]:6.1f}  J3 {deg[2]:6.1f}",
                         f"tip {p[2] * 1000:6.1f} mm above the board"]
                name = surf if surf == "board" else f"step {surf} (top {z_surf * 100:.0f} cm)"
                if gap_mm >= 0.0:
                    lines.append(f"over {name}: {gap_mm:5.1f} mm to go")
                else:
                    pct = -gap_mm / (r_dome * 1000.0) * 100.0
                    lines.append(f"resting on {name}")
                    lines.append(f"RUBBER SQUASHED: {-gap_mm:4.1f} mm"
                                 f" ({pct:.0f}% of the dome's height)")
                lines += [f"COLLISION {k.removeprefix('stair_')}: {mm:.1f} mm"
                          for k, (e, mm) in sorted(states.items()) if e == "collision"]
                v.set_texts((mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT,
                             "\n".join(lines), None))
            v.sync()
            time.sleep(1.0 / 60.0)


def join_bad(legs: list[Leg]) -> list[float]:
    """Instants with a collision, in the whole plan's time."""
    out, t0 = [], 0.0
    for leg in legs:
        out += [x + t0 for x in leg.bad]
        t0 += leg.t[-1]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=None,
                    help="measured step angles (default: the newest)")
    ap.add_argument("--height", type=float, default=12.0,
                    help="safe tip height for travelling, cm above the board")
    ap.add_argument("--margin", type=float, default=10.0,
                    help="minimum distance to board and blocks, mm")
    ap.add_argument("--vel", type=float, default=30.0,
                    help="joint speed to distribute times, degrees/s (the arm does 120)")
    ap.add_argument("--show", action="store_true", help="show the plan in MuJoCo")
    ap.add_argument("--pace", type=float, default=1.0,
                    help="playback speed with --show: 0.5 = half-speed slow motion")
    ap.add_argument("--close", action="store_true",
                    help="with --show: the camera follows the tip closely to see the rubber")
    ap.add_argument("--no-avoid", action="store_true",
                    help="falsification: go straight from step to step, no lift. Must fail")
    ap.add_argument("--no-save", action="store_true", help="do not write the plan CSV")
    ap.add_argument("--measured-angles", action="store_true",
                    help="targets = the CSV's measured angles, not each block's top centre")
    ap.add_argument("--press", type=float, default=0.0,
                    help="XML targets: how far the tip goes below the top, mm")
    ap.add_argument("--max-low", type=float, default=None,
                    help="refuse (not just warn) targets more than this below the hand take, mm")
    args = ap.parse_args()
    from_xml = not args.measured_angles
    if not 0.0 <= args.press < REST_TOL_M * 1000.0:
        raise SystemExit(f"--press between 0 and {REST_TOL_M * 1000:g} mm")

    sc = Scene.load(XML_FSR_STAIRS)
    jmap = jmap_with_envelope(real_arm=False)
    csv = args.csv or latest_csv()
    if csv is None and not from_xml:
        raise SystemExit("no data/raw/stair_poses_mean*.csv: measure the steps first")
    targets: dict[str, np.ndarray] = {}
    if csv is not None:
        rows = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
        targets = {f"{r['staircase']}{r['step']}":
                   jmap.to_model_rad([[r["j1"], r["j2"], r["j3"]]])[0]
                   for r in np.atleast_1d(rows)}
    missing = [p for p in ORDER if p not in targets]
    if from_xml:
        print(f"targets from the blocks of {XML_FSR_STAIRS.name}; reference: "
              f"{csv.name if csv is not None else 'none'}")
        targets = targets_from_xml(sc, {p: q for p, q in targets.items() if p in ORDER},
                                   args.press / 1000.0,
                                   None if args.max_low is None else args.max_low / 1000.0)
    elif missing:
        raise SystemExit(f"{csv.name} lacks the steps {missing}")
    else:
        print(f"steps from {csv.name}; model {XML_FSR_STAIRS.name}")

    stops = [("home", np.zeros(3)), *[(p, targets[p]) for p in ORDER], ("home", np.zeros(3))]
    legs = [plan_leg(sc, jmap, a, qa, b, qb, args)
            for (a, qa), (b, qb) in itertools.pairwise(stops)]

    print(f"\n{'leg':<12}{'mode':<15}{'height':>8}{'dur':>7}{'clearance':>10}  near")
    for leg in legs:
        state = "" if not leg.bad else f"   COLLIDES in {len(leg.bad)} samples"
        if leg.limits:
            state += f"   LIMITS: {leg.limits}"
        h = f"{leg.height_m * 100:.0f} cm" if leg.height_m else "-"
        print(f"{leg.start + '->' + leg.end:<12}{leg.mode:<15}{h:>8}{leg.t[-1]:6.1f}s"
              f"{leg.clearance_mm:8.1f}mm  {leg.worst}{state}")
    t, q = join(legs)
    print(f"total {t[-1]:.1f} s, {len(t)} samples at {CHECK_HZ:.0f} Hz\n")

    failed = [leg for leg in legs if not leg.ok]
    try:
        jmap.validate(q, sc.model, t)
        limits_ok = True
    except ValueError as err:
        print(err)
        limits_ok = False

    if failed or not limits_ok:
        print(f"\nPLAN REFUSED: {len(failed)} leg(s) colliding or out of limits"
              f"{'' if limits_ok else ', limits violated'}. Not saved.")
    elif not args.no_save:
        t25, q25 = resample(t, q, PLAN_RATE_HZ)
        api = jmap.to_api_deg(q25)
        out = resolve_repo_path("data", "processed", "stair_plan.csv", must_exist=False)
        np.savetxt(out, np.column_stack([t25, api]), delimiter=",",
                   header="t,j1,j2,j3,j4", comments="", fmt="%.4f")
        print(f"\nPLAN OK. Saved to {out} ({len(t25)} setpoints at {PLAN_RATE_HZ:.0f} Hz,"
              " API degrees)")
    else:
        print("\nPLAN OK.")

    if args.show:
        show(sc, t, q, legs, args.pace, args.close)
    return 1 if (failed or not limits_ok) else 0


if __name__ == "__main__":
    sys.exit(main())

"""Mirror of the real MyPalletizer260 in MuJoCo: move it by hand and the model copies it.

    python scripts/mirror_arm.py                    # live on COM7, releases the servos
    python scripts/mirror_arm.py --port COM6
    python scripts/mirror_arm.py --no-release       # read only; the arm stays stiff
    python scripts/mirror_arm.py --no-arm           # no hardware: tours the recorded poses
    python scripts/mirror_arm.py --no-stairs        # the arm alone, no blocks
    python scripts/mirror_arm.py --tip bare         # without the FSR adapter (the old tip)

THE TIP. By default the model carries the FSR adapter (cylinder + dome,
``MyPalletizer260_fsr.xml``), and the ``effector`` site is at the dome's tip, 36.5
mm lower than without it. Poses measured without the adapter (2026-10-21) put
their green spheres 3.65 cm inside the blocks with ``--tip fsr``: expected, not an
error. The newest ``stair_poses_mean*.csv`` is used.

WHAT IT DOES. Reads ``get_angles()`` at ~15 Hz, converts API degrees to model
radians with ``demo_teleop_real.JMAP`` and puts that pose in the model WITHOUT
simulating -- ``mj_forward``, never ``mj_step``. Pure kinematics.

It also draws a green sphere wherever the MODEL puts the tip for each pose in
``data/raw/stair_poses_mean*.csv`` (the hand-measured stair touches). If resting
the tool on a real step puts the model's tip on its sphere, model and reading
agree there.

THE STAIRS ARE SOLID. By default it loads the arm plus the 6 measured bench
blocks (``prop_real_stairs.xml``, 3 x 3 cm bases, heights 3 / 6 / 9 cm). Without
physics the mirror cannot STOP the tip entering a block (a hand moves the real
arm), but it DETECTS it from the contacts ``mj_forward`` computes and paints the
block per ``classify``:

  YELLOW  the dome PRESSES the step from above: over its footprint (plus
          ``XY_SLACK_M``) and squashing at most ``MAX_PRESS_MM``. The goal: the
          dome is silicone over an FSR and has to be pressed.
  RED     COLLISION: the cylinder (not the dome) enters more than
          ``COLLISION_TOL_MM``, or the dome enters from the side, or squashes
          more than ``MAX_PRESS_MM``.
  (none)  a graze below ``COLLISION_TOL_MM``.

The figures come from the 30 takes of 2026-10-28 with the tip at 35.1 mm: pressing
squashes the model's dome 0 to 6.5 mm (median ~3).

ONLY ``get_angles()``, ``release_all_servos()`` and ``focus_servo()`` go over the
port. No motion command.

WRITING ``qpos`` IS NOT ``demo_teleop``'s TRAP. There, writing ``qpos`` breaks the
tendon equality and the next simulated step gives 345 m/s^2. Here nothing is
simulated and ``act`` is computed to satisfy the equality: q_link1 + q_link2 +
q_act = L0, with L0 read from the model's ``home`` keyframe (1.5693). Measured
residual 3.7e-06 in any pose, the same as at ``home``.

WHAT IT DOES NOT SHOW. J4 (tip rotation) is not in the model. Without simulation
the XML's joint ranges limit nothing. And it says nothing about the EKF: no IMUs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import mujoco as mj
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_teleop_real import JMAP

from erp.io.paths import resolve_repo_path
from erp.sim.plant import load_model

XML_RELATIVE = Path("mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml")
XML_STAIRS = XML_RELATIVE.with_name("MyPalletizer260_stairs.xml")
# With the FSR adapter the `effector` site drops 36.5 mm to the dome's tip.
XML_FSR = XML_RELATIVE.with_name("MyPalletizer260_fsr.xml")
XML_FSR_STAIRS = XML_RELATIVE.with_name("MyPalletizer260_fsr_stairs.xml")
RATE_HZ = 15.0          # arm read rate
MARK_RADIUS_M = 0.006   # sphere per step, radius in m
GREEN = np.array([0.1, 0.8, 0.2, 0.6], dtype=np.float32)
RED = np.array([0.95, 0.1, 0.1, 1.0], dtype=np.float32)
YELLOW = np.array([1.0, 0.85, 0.1, 1.0], dtype=np.float32)
COLLISION_TOL_MM = 3.0  # graze tolerated on the rest of the tool
MAX_PRESS_MM = 8.0      # how far the dome may squash when pressing: measured up to 6.5
XY_SLACK_M = 0.012      # measured steps land 3-10 mm from the block centre


def read(mc: Any) -> np.ndarray | None:
    """(4,) API degrees, or None if the reply did not come or came short.

    ``get_angles()`` returns -1 on error, so the type is checked before the length.
    Same rule as ``MyPalletizerArm.read``.
    """
    a = mc.get_angles()
    if not isinstance(a, (list, tuple)) or len(a) < 3:
        return None
    q = np.full(4, np.nan)
    q[: min(4, len(a))] = a[:4]
    return q


def tendon_sum(model: Any) -> float:
    """L0 = q_link1 + q_link2 + q_act satisfying the equality, rad, from ``home``."""
    k = model.key("home").qpos
    return float(k[1] + k[2] + k[3])


def set_pose(model: Any, data: Any, api_deg: np.ndarray, l0: float) -> None:
    """Put the pose of (4,) API degrees in ``data`` and recompute kinematics."""
    set_q(model, data, JMAP.to_model_rad(api_deg[None, :3])[0], l0)


def set_q(model: Any, data: Any, q_rad: np.ndarray, l0: float) -> None:
    """As ``set_pose``, from (3,) model radians [rot, link1, link2]. ``act`` from the
    tendon equality, velocities zero: a snapshot, not a dynamic state."""
    rot, link1, link2 = (float(v) for v in q_rad[:3])
    data.qpos[:4] = [rot, link1, link2, l0 - link1 - link2]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)


def step_points(model: Any, csv: Path | None) -> list[tuple[str, np.ndarray]]:
    """(name, tip position in m, world frame) per row of the mean-pose CSV."""
    if csv is None or not csv.exists():
        return []
    rows = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    d = mj.MjData(model)
    l0 = tendon_sum(model)
    out = []
    for r in np.atleast_1d(rows):
        set_pose(model, d, np.array([r["j1"], r["j2"], r["j3"], 0.0]), l0)
        out.append((f"{r['staircase']}{r['step']}", d.site("effector").xpos.copy()))
    return out


def draw_marks(scn: Any, points: list[tuple[str, np.ndarray]]) -> None:
    """One translucent sphere per step in ``scn`` (the viewer's ``user_scn``)."""
    n = min(len(points), scn.maxgeom)
    for i in range(n):
        mj.mjv_initGeom(scn.geoms[i], mj.mjtGeom.mjGEOM_SPHERE,
                        np.array([MARK_RADIUS_M, 0.0, 0.0]), points[i][1],
                        np.eye(3).flatten(), GREEN)
    scn.ngeom = n


def classify(model: Any, data: Any) -> dict[str, tuple[str, float]]:
    """{obstacle: (state, mm)} with state "press", "collision" or "graze".

    The tool is every geom of collision class 2 (``contype=2``), chosen by class
    so it holds if the tip changes. The dome is ``fsr_tip`` if the model has the
    adapter, otherwise ``ee_collider``. "mm" is the deepest overlap of any tool geom
    against that obstacle (MuJoCo's ``dist`` is negative on overlap). An obstacle
    in collision stays so even if the dome also presses it.
    """
    tool = {g for g in range(model.ngeom) if int(model.geom_contype[g]) == 2}
    names = {model.geom(g).name: g for g in tool}
    dome = names.get("fsr_tip", names.get("ee_collider"))
    p = data.site("effector").xpos
    rank = {"graze": 0, "press": 1, "collision": 2}
    out: dict[str, tuple[str, float]] = {}
    for c in data.contact[: data.ncon]:
        if c.geom1 in tool:
            g, other = int(c.geom1), int(c.geom2)
        elif c.geom2 in tool:
            g, other = int(c.geom2), int(c.geom1)
        else:
            continue
        mm = -float(c.dist) * 1000.0
        name = model.geom(other).name or f"geom {other}"
        state = "collision" if mm > COLLISION_TOL_MM else "graze"
        if g == dome and name.startswith("stair_"):
            centre = model.geom_pos[other][:2]
            top = model.geom_pos[other][2] + model.geom_size[other][2]
            over = bool(np.max(np.abs(p[:2] - centre)) <= model.geom_size[other][0] + XY_SLACK_M)
            pressing = p[2] >= top - MAX_PRESS_MM / 1000.0
            state = "press" if over and pressing else "collision"
        old, mm_old = out.get(name, ("graze", 0.0))
        out[name] = (max(state, old, key=rank.__getitem__), max(mm, mm_old))
    return out


def paint(model: Any, colours: dict[int, np.ndarray],
          states: dict[str, tuple[str, float]]) -> None:
    """Yellow if the dome presses the block, red on collision; otherwise its colour."""
    for gid, rgba in colours.items():
        state = states.get(model.geom(gid).name, ("graze", 0.0))[0]
        model.geom_rgba[gid] = {"press": YELLOW, "collision": RED}.get(state, rgba)


def overlay(data: Any, api_deg: np.ndarray | None, points: list[tuple[str, np.ndarray]],
            failures: int, states: dict[str, tuple[str, float]] | None = None) -> str:
    """The corner text: angles, tip, nearest step and contacts."""
    if api_deg is None:
        return "waiting for an arm reading..."
    p = data.site("effector").xpos
    lines = ["  ".join(f"J{k + 1} {v:7.1f}" for k, v in enumerate(api_deg)),
             f"tip  x {p[0] * 100:6.1f}  y {p[1] * 100:6.1f}  z {p[2] * 100:6.1f} cm"]
    if points:
        name, x = min(points, key=lambda nx: float(np.linalg.norm(nx[1] - p)))
        lines.append(f"nearest step {name}: {np.linalg.norm(x - p) * 100:.1f} cm away")
    label = {"press": "pressing", "collision": "COLLISION with", "graze": "grazing"}
    for name, (state, mm) in sorted((states or {}).items()):
        lines.append(f"{label[state]} {name.removeprefix('stair_')}: {mm:.1f} mm")
    if failures:
        lines.append(f"consecutive failed reads: {failures}")
    return "\n".join(lines)


def recorded_tour(points_csv: Path | None) -> list[np.ndarray]:
    """(4,) API-degree poses from the CSV, for ``--no-arm``."""
    if points_csv is None or not points_csv.exists():
        return [np.zeros(4), np.array([45.0, 30.0, 10.0, 0.0])]
    rows = np.genfromtxt(points_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return [np.array([r["j1"], r["j2"], r["j3"], 0.0]) for r in np.atleast_1d(rows)]


def latest_csv() -> Path | None:
    """The newest ``stair_poses_mean*.csv`` in ``data/raw/``, or None."""
    raw = resolve_repo_path("data", "raw", must_exist=False)
    cands = sorted(raw.glob("stair_poses_mean*.csv"), key=lambda f: f.stat().st_mtime)
    return cands[-1] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", default="COM7", help="the arm's serial port")
    ap.add_argument("--no-release", action="store_true",
                    help="do not release the servos: pose only, cannot be moved by hand")
    ap.add_argument("--no-arm", action="store_true",
                    help="open no port: tour the CSV's poses")
    ap.add_argument("--csv", type=Path, default=None,
                    help="mean-pose CSV for the marks (default: the newest)")
    ap.add_argument("--no-stairs", action="store_true",
                    help="load the arm alone, without the stair blocks")
    ap.add_argument("--tip", choices=("fsr", "bare"), default="fsr",
                    help="fsr: with the dome adapter (default). bare: the arm without it")
    args = ap.parse_args()

    xml = {("fsr", False): XML_FSR_STAIRS, ("fsr", True): XML_FSR,
           ("bare", False): XML_STAIRS, ("bare", True): XML_RELATIVE}[
        (args.tip, args.no_stairs)]
    model, data = load_model(resolve_repo_path(*xml.parts))
    l0 = tendon_sum(model)
    colours = {g: model.geom_rgba[g].copy() for g in range(model.ngeom)
               if model.geom(g).name.startswith("stair_")}
    print(f"model: {xml.name} ({len(colours)} stair blocks)")
    csv = args.csv or latest_csv()
    points = step_points(model, csv)
    print(f"marks: {len(points)} steps from {csv}" if points else "no step marks")

    mc = None
    released = False
    if not args.no_arm:
        from pymycobot import MyPalletizer260

        try:
            mc = MyPalletizer260(args.port)
        except Exception as err:   # serial.SerialException; pyserial is not imported here
            if "denied" in str(err).lower() or "denegado" in str(err).lower():
                raise SystemExit(
                    f"{args.port} is BUSY in another program (access denied). Usually a"
                    " notebook that opened the arm and is still alive: restart its kernel"
                    " or close the other program, and run this again."
                ) from err
            raise
        time.sleep(0.5)   # let the port open before the first read
        q0 = read(mc)
        if q0 is None:
            raise SystemExit(f"get_angles() returned no angles on {args.port}: "
                             "arm off, wrong port or another program using it.")
        print("current pose (API degrees): "
              + ", ".join(f"J{k + 1}={v:.1f}" for k, v in enumerate(q0)))

    try:
        if mc is not None and not args.no_release:
            input("The servos will be RELEASED and the arm goes limp. Hold it and press Enter... ")
            mc.release_all_servos()
            released = True

        tour = recorded_tour(csv) if mc is None else []
        period = 1.0 / RATE_HZ
        q: np.ndarray | None = None
        failures = 0
        with mujoco.viewer.launch_passive(model, data, show_left_ui=False,
                                          show_right_ui=False) as v:
            draw_marks(v.user_scn, points)
            print("Window open. Close it (or Ctrl+C here) to finish.")
            t0 = time.perf_counter()
            i = 0
            while v.is_running():
                if mc is not None:
                    new = read(mc)
                    if new is None:
                        failures += 1
                    else:
                        q, failures = new, 0
                else:
                    # No arm: interpolate between recorded poses, 2 s each.
                    s = (time.perf_counter() - t0) / 2.0
                    k = int(s)
                    a, b = tour[k % len(tour)], tour[(k + 1) % len(tour)]
                    f = min(1.0, 2.0 * (s - k))   # 1 s travelling, 1 s still
                    q = a + f * (b - a)
                with v.lock():
                    if q is not None:
                        set_pose(model, data, q, l0)
                    states = classify(model, data)
                    paint(model, colours, states)
                    v.set_texts((mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT,
                                 overlay(data, q, points, failures, states), None))
                v.sync()
                # Absolute deadlines, not an accumulated sleep(period) (see core.clock.RateLoop).
                i += 1
                wait = t0 + i * period - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    i = int((time.perf_counter() - t0) / period)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        if released:
            input("HOLD the arm: Enter to re-enable the servos... ")
            for sid in (1, 2, 3, 4):
                mc.focus_servo(sid)
            print("servos active.")


if __name__ == "__main__":
    main()

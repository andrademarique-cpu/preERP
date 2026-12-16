"""Calibrate the (x, y) of the bench's 6 steps by resting the real arm on each.

    python scripts/calibrate_stairs.py                      # all 6, 3 takes each, COM7
    python scripts/calibrate_stairs.py --port COM6 --takes 5
    python scripts/calibrate_stairs.py --steps A2,B3        # only those; the rest kept
    python scripts/calibrate_stairs.py --from-csv data/raw/stair_poses_mean_X.csv
                                                            # no arm: redo from a CSV
    python scripts/calibrate_stairs.py --no-write           # measure and show, XML untouched

WHY. ``plan_stairs.py`` uses two things that must match the bench:
  - each step's ANGLES (the newest ``data/raw/stair_poses_mean*.csv``);
  - the BLOCKS of ``mechanical/mujoco_assets/prop_real_stairs.xml``, which the
    tour's collisions are checked against.
If the stairs moved, both must be redone. This script measures once and updates
both, so they cannot fall out of step.

HOW. Releases the servos (only ``get_angles()``, ``release_all_servos()`` and
``focus_servo()`` go over the port, NO motion command). For each step it asks to
rest the FSR dome at the CENTRE of the top, still, and press Enter. It reads
``N_READS`` times and rejects the take if any axis moved more than ``TOL_DEG``.
Between takes, lift and rest again: the spread between takes is the hand-placement
error, reported in mm.

Each take goes through the model WITH the adapter (``MyPalletizer260_fsr.xml``,
pure kinematics, the mirror's ``set_pose``) and gives the ``effector`` site, the
dome's tip. The block centre is the takes' mean (x, y).

HEIGHT IDENTIFIES THE STEP. Each staircase has a 3, a 6 and a 9 cm block (ruler
values, in the XML). The model's tip, rested properly, lands -0.3 to -4.8 mm from
the top (the model's adapter is ~4 mm longer than the real one). So each measured
step is assigned to the block of ITS staircase whose top is nearest the tip:
  - if that is another name within ``Z_WARN_MM``, it is RENAMED: the operator
    rested on another step than asked. It happens: on 2026-12-14 "B1" and "B3" were
    touched in reverse (+57.9 mm above the 3 cm top, i.e. -2.1 from the 9 cm one;
    -60.6 below the 9 cm top, i.e. -0.6 from the 3 cm one). Renaming applies to
    the CSVs too, which is what the plan uses;
  - if NO block of the staircase fits, the height really CHANGED: the new top is
    the tip minus the median offset of those that did fit (the model tip's excess
    length), rounded to 0.5 mm; the block still rests on the board (z = height / 2).
``--no-rename`` turns the first off: whatever does not fit its own block changes
height. That is the falsification: on the 2026-12-14 data it gives a B1 of 8.90 cm
and a B3 of 3.05, right geometry with the names reversed.
The (x, y) does not depend on the tip's length: ``act`` stays vertical through the
parallelogram, and with or without the adapter the tip lands on the same (x, y)
to 0.1 mm.

WHAT IT WRITES.
  - ``data/raw/stair_poses_raw_<date>.csv`` (each take) and
    ``data/raw/stair_poses_mean_<date>.csv`` (one row per step). With ``--steps``
    the mean copies the unmeasured steps from the previous CSV, since
    ``plan_stairs.py`` needs all 6 in the newest.
  - ``prop_real_stairs.xml``: the ``pos`` (x, y) of each measured ``stair_*``, and
    z and height only if the height changed, after confirmation, plus a comment
    line with the date and CSV. Git is the backup.
  - With ``--from-csv`` and a rename, a pair of corrected CSVs with a new date
    (the original is untouched; with ``--no-write``, nothing).
Then it verifies: recompiles ``MyPalletizer260_fsr_stairs.xml`` and, for each
measured pose, the tip must land on the centre of ITS block.

WHAT IT DOES NOT DO. Measure block orientation (aligned with world x/y; a 3 x 3 cm
base against a 3.6 cm dome barely changes contact). Plan: at the end it prints the
``plan_stairs.py`` command, which checks collisions and limits with the new blocks.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_arm import XML_FSR, XML_FSR_STAIRS, latest_csv, read, set_pose, tendon_sum

from erp.io.paths import resolve_repo_path
from erp.sim.plant import load_model

ORDER = ("A1", "A2", "A3", "B1", "B2", "B3")   # the same as plan_stairs.py
PROP_XML = Path("mechanical/mujoco_assets/prop_real_stairs.xml")
N_READS = 10             # reads per take
RATE_HZ = 15.0           # at which they are read
TOL_DEG = 1.0            # peak-to-peak motion tolerated during a take
SPREAD_WARN_MM = 5.0     # takes of one step further apart than this: warn
Z_WARN_MM = (-15.0, 5.0)  # model tip relative to the top; outside: warn
MOVE_WARN_MM = 40.0      # a block jumping more than this: warn (A/B swapped?)
SIDE_M = 0.030           # each block's base
MARK = "calibrate_stairs.py"


# -- model ----------------------------------------------------------------------

class Kinematics:
    """The arm with the FSR adapter, only to turn angles into the tip."""

    def __init__(self) -> None:
        self.model, self.data = load_model(resolve_repo_path(*XML_FSR.parts))
        self.l0 = tendon_sum(self.model)

    def tip(self, api_deg: np.ndarray) -> np.ndarray:
        """(3,) ``effector`` site (dome tip) in m, world frame, for (>=3,) API degrees."""
        q = np.zeros(4)
        q[:3] = np.asarray(api_deg, dtype=np.float64)[:3]
        set_pose(self.model, self.data, q, self.l0)
        return np.asarray(self.data.site("effector").xpos, dtype=np.float64).copy()


# -- the blocks' XML ----------------------------------------------------------------

_GEOM = re.compile(r'(<geom\s+name="stair_(?P<n>[AB]\d)"[^>]*?\bpos=")(?P<pos>[^"]*)(")')
_SIZE = re.compile(r'<geom\s+name="stair_(?P<n>[AB]\d)"[^>]*?\bsize="(?P<size>[^"]*)"')
_SIZE_SUB = re.compile(r'(<geom\s+name="stair_(?P<n>[AB]\d)"[^>]*?\bsize=")(?P<size>[^"]*)(")')


def xml_blocks(text: str) -> dict[str, tuple[np.ndarray, float]]:
    """{step: ((x, y, z) of the centre in m, top z in m)} read from the XML."""
    sizes = {m["n"]: [float(v) for v in m["size"].split()] for m in _SIZE.finditer(text)}
    out = {}
    for m in _GEOM.finditer(text):
        pos = np.array([float(v) for v in m["pos"].split()])
        out[m["n"]] = (pos, float(pos[2] + sizes[m["n"]][2]))
    if set(out) != set(ORDER):
        raise SystemExit(f"{PROP_XML.name} lacks the 6 blocks stair_A1..stair_B3: {sorted(out)}")
    return out


def rewrite_xml(text: str, centres: dict[str, np.ndarray], note: str,
                tops: dict[str, float] | None = None) -> str:
    """The XML with each block in ``centres`` moved in (x, y), and z and height of
    those in ``tops``.

    ``tops`` gives the new top in m: the block rests on the board, with ``pos`` z and
    ``size`` z both half of it. Everything else is untouched.

    The note goes in a marked comment right after ``<body name="real_stairs">``; an
    earlier calibration's comment is replaced.
    """
    tops = tops or {}

    def move(m: re.Match[str]) -> str:
        n = m["n"]
        if n not in centres and n not in tops:
            return m.group(0)
        x, y, z = m["pos"].split()
        if n in centres:
            x, y = (f"{v:.4f}" for v in centres[n][:2])
        if n in tops:
            z = f"{tops[n] / 2:.4f}"
        return f"{m.group(1)}{x} {y} {z}{m.group(4)}"

    def height(m: re.Match[str]) -> str:
        n = m["n"]
        if n not in tops:
            return m.group(0)
        sx, sy, _ = m["size"].split()
        return f"{m.group(1)}{sx} {sy} {tops[n] / 2:.4f}{m.group(4)}"

    new, k = _GEOM.subn(move, text)
    if k != len(ORDER):
        raise RuntimeError(f"expected {len(ORDER)} stair_* geoms, found {k}")
    new = _SIZE_SUB.sub(height, new)
    comment = f"<!-- {MARK}: {note} -->"
    old = re.compile(rf"<!-- {re.escape(MARK)}:.*?-->")
    if old.search(new):
        return old.sub(lambda _: comment, new, count=1)
    body = re.search(r'([ \t]*)<body name="real_stairs">\n', new)
    if body is None:
        raise RuntimeError('no <body name="real_stairs"> in the XML')
    indent = body.group(1) + "  "
    return new[:body.end()] + f"{indent}{comment}\n" + new[body.end():]


# -- capture with the arm ----------------------------------------------------------

def take(mc: Any, *, clock: Callable[[], float] = time.perf_counter,
         sleep: Callable[[float], None] = time.sleep) -> tuple[np.ndarray, np.ndarray] | str:
    """(mean, std) of ``N_READS`` reads in API degrees, or a rejection reason."""
    reads, period, t0 = [], 1.0 / RATE_HZ, clock()
    for i in range(N_READS):
        wait = t0 + i * period - clock()
        if wait > 0:
            sleep(wait)
        q = read(mc)
        if q is not None:
            reads.append(q)
    if len(reads) < max(3, N_READS // 2):
        return f"only {len(reads)} of {N_READS} valid reads"
    d = np.array(reads)
    mov = float(np.nanmax(np.ptp(d, axis=0)))
    if mov > TOL_DEG:
        return f"the arm moved {mov:.2f} degrees during the read (tol {TOL_DEG})"
    return np.nanmean(d, axis=0), np.nanstd(d, axis=0)


def capture(mc: Any, steps: list[str], takes: int, kin: Kinematics,
            old: dict[str, tuple[np.ndarray, float]],
            confirm: Callable[[str], str] = input) -> list[dict[str, Any]]:
    """One row per accepted take: staircase, step, rep, t, j1..j4, s1..s4.

    Servos are released at the start and ALWAYS re-enabled at the end.
    """
    rows: list[dict[str, Any]] = []
    confirm("The servos will be RELEASED and the arm goes limp. Hold it and press Enter... ")
    mc.release_all_servos()
    try:
        for p in steps:
            old_centre, top = old[p]
            rep = 1
            while rep <= takes:
                action = "LIFT and rest again" if rep > 1 else "rest"
                r = confirm(f"[{p} take {rep}/{takes}] {action} the dome at the CENTRE of the"
                            " top, still, and Enter (s=skip step, q=finish) ")
                r = (r or "").strip().lower()
                if r == "q":
                    print("Finished early: using what was captured so far.")
                    return rows
                if r == "s":
                    break
                res = take(mc)
                if isinstance(res, str):
                    print(f"  {res}: repeating.")
                    continue
                m, s = res
                x = kin.tip(m)
                dxy = (x[:2] - old_centre[:2]) * 1000.0
                print(f"  OK  J1 {m[0]:7.2f}  J2 {m[1]:7.2f}  J3 {m[2]:7.2f}   tip x"
                      f" {x[0] * 100:6.2f} y {x[1] * 100:6.2f} cm; against the current block"
                      f" dx {dxy[0]:+5.1f} dy {dxy[1]:+5.1f} mm,"
                      f" z {(x[2] - top) * 1000:+5.1f} mm from the top")
                rows.append({"staircase": p[0], "step": int(p[1:]), "rep": rep,
                             "t": time.perf_counter(),
                             **{f"j{j + 1}": float(m[j]) for j in range(4)},
                             **{f"s{j + 1}": float(s[j]) for j in range(4)}})
                rep += 1
    except KeyboardInterrupt:
        print("Interrupted: using what was captured so far.")
    finally:
        confirm("HOLD the arm: Enter to re-enable the servos... ")
        for sid in (1, 2, 3, 4):
            mc.focus_servo(sid)
        print("servos active.")
    return rows


# -- CSVs ---------------------------------------------------------------------------

COLS_RAW = ["staircase", "step", "rep", "t", "j1", "j2", "j3", "j4", "s1", "s2", "s3", "s4"]
COLS_MEAN = ["staircase", "step", "n", "j1", "j2", "j3", "j4", "d1", "d2", "d3", "d4"]
_INT_COLS = ("staircase", "step", "rep", "n")


def read_csv(path: Path) -> list[dict[str, Any]]:
    """Rows of a pose CSV (raw or mean) as dicts."""
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                                       encoding="utf-8"))
    return [{k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in rows.dtype.names}
            for r in rows]


def write_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) if c in _INT_COLS else f"{float(r[c]):.6f}"
                             for c in cols) + "\n")


def average(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{step: mean row} with mean and std ACROSS takes, API degrees."""
    groups: dict[str, list[list[float]]] = {}
    for r in rows:
        groups.setdefault(f"{r['staircase']}{r['step']}", []).append(
            [float(r[f"j{j}"]) for j in range(1, 5)])
    out = {}
    for p, qs in groups.items():
        q = np.array(qs)
        out[p] = {"staircase": p[0], "step": int(p[1:]), "n": len(q),
                  **{f"j{j + 1}": q[:, j].mean() for j in range(4)},
                  **{f"d{j + 1}": q[:, j].std() for j in range(4)}}
    return out


# -- from takes to centres ----------------------------------------------------------

def centres(rows: list[dict[str, Any]],
            kin: Kinematics) -> dict[str, tuple[np.ndarray, float, int]]:
    """{step: ((x, y, z) mean tip in m, max xy spread in mm, n takes)}.

    A row from a MEAN CSV counts its ``n`` takes, but its spread is 0: the
    individual takes are not there.
    """
    tips: dict[str, list[np.ndarray]] = {}
    n_takes: dict[str, int] = {}
    for r in rows:
        p = f"{r['staircase']}{r['step']}"
        tips.setdefault(p, []).append(
            kin.tip(np.array([r["j1"], r["j2"], r["j3"]], dtype=np.float64)))
        n_takes[p] = n_takes.get(p, 0) + int(r.get("n", 1))
    out = {}
    for p, xs in tips.items():
        a = np.array(xs)
        c = a.mean(axis=0)
        spread = float(np.max(np.linalg.norm(a[:, :2] - c[:2], axis=1))) * 1000.0
        out[p] = (c, spread, n_takes[p])
    return out


def identify(measured: dict[str, tuple[np.ndarray, float, int]],
             old: dict[str, tuple[np.ndarray, float]],
             rename: bool = True) -> tuple[dict[str, str], dict[str, float]]:
    """({measured: block}, {block: new top in m}) by the tip's HEIGHT.

    The module docstring's rule. SystemExit if two measured steps land on the same
    block: renaming cannot fix that.
    """
    lo, hi = (v / 1000.0 for v in Z_WARN_MM)
    dest: dict[str, str] = {}
    offsets: list[float] = []
    for p, (c, _, _) in measured.items():
        own = [b for b in ORDER if b[0] == p[0]] if rename else [p]
        b = min(own, key=lambda b: abs(c[2] - old[b][1]))
        dz = c[2] - old[b][1]
        if lo <= dz <= hi:
            dest[p] = b
            offsets.append(dz)
        else:
            dest[p] = p      # no block fits: the height changed
    used = list(dest.values())
    dup = sorted({b for b in used if used.count(b) > 1})
    if dup:
        raise SystemExit(f"two measured steps land on the same block {dup}"
                         f" ({dest}): measure those again")
    offset = float(np.median(offsets)) if offsets else 0.0
    tops = {dest[p]: round((c[2] - offset) * 2000.0) / 2000.0
            for p, (c, _, _) in measured.items()
            if not lo <= c[2] - old[dest[p]][1] <= hi}
    return dest, tops


def warnings(new: dict[str, np.ndarray], every: dict[str, np.ndarray]) -> list[str]:
    """What makes no physical sense: two 3 cm blocks overlapping."""
    out = []
    names = sorted(every)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a not in new and b not in new:
                continue
            d = np.abs(every[a][:2] - every[b][:2])
            if d[0] < SIDE_M and d[1] < SIDE_M:
                out.append(f"{a} and {b} OVERLAP (centres {d[0] * 1000:.0f} x"
                           f" {d[1] * 1000:.0f} mm apart, base {SIDE_M * 1000:.0f} mm): a"
                           " misnamed or badly rested step")
    return out


def verify(measured: dict[str, dict[str, Any]]) -> list[str]:
    """Recompile the model with the new blocks and see where each measured pose lands.

    Returns problems (empty = fine): each pose's tip must land over ITS block's
    footprint and within ``Z_WARN_MM`` of its top, and the arm at home must touch none.
    """
    from mirror_arm import classify, set_q

    model, data = load_model(resolve_repo_path(*XML_FSR_STAIRS.parts))
    l0 = tendon_sum(model)
    out = []
    for p, r in measured.items():
        set_pose(model, data, np.array([r["j1"], r["j2"], r["j3"], 0.0]), l0)
        tip = np.asarray(data.site("effector").xpos)
        g = model.geom(f"stair_{p}")
        d = np.abs(tip[:2] - np.asarray(model.geom_pos[g.id][:2])) * 1000.0
        if np.max(d) > 1.0:
            out.append(f"{p}: the mean pose lands {d[0]:.1f} x {d[1]:.1f} mm from the centre")
        top = float(model.geom_pos[g.id][2] + model.geom_size[g.id][2])
        dz = (float(tip[2]) - top) * 1000.0
        if not Z_WARN_MM[0] <= dz <= Z_WARN_MM[1]:
            out.append(f"{p}: the tip is {dz:+.1f} mm from its top")
    set_q(model, data, np.zeros(3), l0)
    touching = {k: v for k, v in classify(model, data).items() if k.startswith("stair_")}
    if touching:
        out.append(f"at home the tool touches {sorted(touching)}")
    return out


# -- main ---------------------------------------------------------------------------

def open_arm(port: str) -> Any:
    from pymycobot import MyPalletizer260

    try:
        mc = MyPalletizer260(port)
    except Exception as err:   # serial.SerialException; pyserial is not imported here
        if "denied" in str(err).lower() or "denegado" in str(err).lower():
            raise SystemExit(f"{port} is BUSY in another program (access denied): a notebook"
                             " or a demo with the arm open. Close it and retry.") from err
        raise
    time.sleep(0.5)   # let the port open before the first read
    q0 = read(mc)
    if q0 is None:
        raise SystemExit(f"get_angles() returned no angles on {port}: arm off,"
                         " wrong port or another program using it.")
    print("current pose (API degrees): " + ", ".join(f"J{k + 1}={v:.1f}" for k, v in enumerate(q0)))
    return mc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", default="COM7", help="the arm's serial port")
    ap.add_argument("--takes", type=int, default=3, help="takes per step")
    ap.add_argument("--steps", default=",".join(ORDER),
                    help="which to measure, comma-separated (default: all 6)")
    ap.add_argument("--from-csv", type=Path, default=None,
                    help="no arm: take the angles from this CSV (raw or mean)")
    ap.add_argument("--no-write", action="store_true",
                    help="show only: write neither the XML nor corrected CSVs")
    ap.add_argument("--yes", action="store_true", help="write the XML without asking")
    ap.add_argument("--no-rename", action="store_true",
                    help="do not reassign steps by height: whatever does not fit changes height")
    args = ap.parse_args()

    steps = [p.strip().upper() for p in args.steps.split(",") if p.strip()]
    if not steps or any(p not in ORDER for p in steps):
        raise SystemExit(f"--steps: each one of {ORDER}, got {args.steps!r}")
    if args.takes < 1:
        raise SystemExit("--takes >= 1")

    kin = Kinematics()
    xml_path = resolve_repo_path(*PROP_XML.parts)
    text = xml_path.read_text(encoding="utf-8")
    old = xml_blocks(text)
    previous = latest_csv()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw_dir = resolve_repo_path("data", "raw", must_exist=False)

    if args.from_csv is not None:
        rows = [r for r in read_csv(args.from_csv)
                if f"{r['staircase']}{r['step']}" in steps]
        source = args.from_csv.name
        print(f"angles from {args.from_csv} ({len(rows)} rows); no port is opened")
    else:
        mc = open_arm(args.port)
        rows = capture(mc, steps, args.takes, kin, old)
        if not rows:
            print("nothing captured: nothing is written.")
            return 1
        source = ""

    measured = centres(rows, kin)
    if not measured:
        raise SystemExit("none of the requested steps is in the data")

    # By height: renames first (they change which block each take belongs to, so
    # they go BEFORE writing the CSVs), new heights after.
    dest, tops = identify(measured, old, rename=not args.no_rename)
    renames = {p: b for p, b in dest.items() if p != b}
    for p, b in renames.items():
        z = measured[p][0][2]
        print(f"RENAMED: what was measured as {p} is {b} by height: tip at"
              f" {z * 1000:.1f} mm, top of {b} {old[b][1] * 1000:.0f} mm"
              f" ({(z - old[b][1]) * 1000:+.1f}), of {p} {old[p][1] * 1000:.0f} mm")
    if renames:
        for r in rows:
            b = dest.get(f"{r['staircase']}{r['step']}")
            if b is not None:
                r["step"] = int(b[1:])
        measured = centres(rows, kin)
    for b, top in tops.items():
        print(f"NEW HEIGHT: {b} from {old[b][1] * 1000:.0f} to {top * 1000:.1f} mm"
              " (no block of its staircase fits the tip)")

    if args.from_csv is None or (renames and not args.no_write):
        mean = average(rows)
        # The unmeasured ones, from the previous CSV: plan_stairs.py needs all 6.
        missing = [p for p in ORDER if p not in mean]
        if missing and previous is not None:
            for r in read_csv(previous):
                p = f"{r['staircase']}{r['step']}"
                if p in missing:
                    mean[p] = r
            print(f"steps {missing} copied from {previous.name}")
        raw_csv = raw_dir / f"stair_poses_raw_{stamp}.csv"
        mean_csv = raw_dir / f"stair_poses_mean_{stamp}.csv"
        if "rep" in rows[0]:
            write_csv(raw_csv, COLS_RAW, rows)
        write_csv(mean_csv, COLS_MEAN, [mean[p] for p in ORDER if p in mean])
        print(f"saved {mean_csv.name}{' and ' + raw_csv.name if 'rep' in rows[0] else ''}"
              f"{' (names corrected)' if renames else ''}; plan_stairs.py uses it as the"
              " newest")
        source = f"{source} -> {mean_csv.name}" if source else mean_csv.name

    print(f"\n{'step':<8}{'n':>3}{'x cm':>9}{'y cm':>9}{'old x':>10}{'old y':>9}"
          f"{'moves mm':>10}{'spr mm':>9}{'top mm':>10}{'z vs top':>12}")
    new: dict[str, np.ndarray] = {}
    alerts: list[str] = []
    for p in ORDER:
        if p not in measured:
            continue
        c, spread, n = measured[p]
        prev, prev_top = old[p]
        top = tops.get(p, prev_top)
        moves = float(np.linalg.norm(c[:2] - prev[:2])) * 1000.0
        dz = (c[2] - top) * 1000.0
        mark = "*" if p in tops else " "
        print(f"{p:<8}{n:>3}{c[0] * 100:9.2f}{c[1] * 100:9.2f}{prev[0] * 100:10.2f}"
              f"{prev[1] * 100:9.2f}{moves:10.1f}{spread:9.1f}{top * 1000:9.1f}{mark}"
              f"{dz:+11.1f}")
        new[p] = c
        if spread > SPREAD_WARN_MM:
            alerts.append(f"{p}: takes up to {spread:.1f} mm apart (warning from"
                          f" {SPREAD_WARN_MM:g}): hand placement not repeatable")
        if moves > MOVE_WARN_MM:
            alerts.append(f"{p}: the block moves {moves:.0f} mm. If the stairs did not move"
                          " that much, check the names: A is POSITIVE J1 (x < 0)")
    if tops:
        alerts.append("top with * = new height; measure the block with a ruler to confirm")
    every = {p: (new[p] if p in new else old[p][0]) for p in ORDER}
    alerts += warnings(new, every)
    for a in alerts:
        print(f"WARNING: {a}")

    if args.no_write:
        print(f"\n--no-write: {PROP_XML.name} untouched.")
        return 0
    if not args.yes:
        r = input(f"\nWrite these blocks to {PROP_XML.name}? [y/N] ").strip().lower()
        if r not in ("y", "yes"):
            print("XML not written.")
            return 0
    d = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    note = f"(x, y) of {', '.join(p for p in ORDER if p in new)} measured {d} from {source}"
    note += ("; new height of " + ", ".join(sorted(tops)) + ", the rest from a ruler" if tops
             else "; z and height from a ruler")
    xml_path.write_text(rewrite_xml(text, new, note, tops), encoding="utf-8")
    print(f"wrote {xml_path} (git diff shows it)")

    problems = verify(average(rows))
    for pr in problems:
        print(f"VERIFICATION: {pr}")
    if not problems:
        print("verified: the model compiles, each pose lands on its block and home "
              "touches nothing.")
    print("\nnext: python scripts/plan_stairs.py --show   (checks collisions and limits"
          " with the new blocks and remakes data/processed/stair_plan.csv)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

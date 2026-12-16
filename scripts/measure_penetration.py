"""How far the blind EKF's estimate sinks into solids. No viewer.

    python scripts/measure_penetration.py --scenario free        # control: 0 mm
    python scripts/measure_penetration.py --scenario floor       # floor NOT modelled
    python scripts/measure_penetration.py --scenario floor --filter-models floor   # A/B
    python scripts/measure_penetration.py --scenario lateral     # J1 against B3's side
    python scripts/measure_penetration.py --scenario stairs      # data/processed/stair_plan.csv
    python scripts/measure_penetration.py --scenario floor --degrade swap        # MUST clip
    python scripts/measure_penetration.py --scenario all         # the whole table
    python scripts/measure_penetration.py --scenario floor --filter-models none floor --fsr --plot
                                        # + an `fsr` column: EKFFSR, the FSR as ON/OFF contact

THE SYMPTOM: when the arm touches something the filter's model lacks, the estimate
drifts and the estimated pose goes through the solid. ``demo_teleop.py``'s ghost
shows it; this counts it. It runs the SAME ``Teleop`` as the demo (plant +
``LiveSimSensor`` + blind EKF + ``FilterRunner``) with the keyboard replaced by a
script of targets, and after each tick puts the true and estimated poses into the
PLANT's geometry and asks MuJoCo for the signed tool-obstacle distance
(``erp.sim.plant.distances``).

THE FILTER IS CHARGED THE EXCESS over truth, not raw penetration: MuJoCo contact is
soft and the plant itself sinks a few mm. Only the tool counts (``contype = 2``):
links pass through solids in the plant too, with no truth to compare against.

``--filter-models`` is the comparison that matters:
  none   the filter on the bare arm WITHOUT a solid floor (the default since
         ``blind_variant`` turns it off): every contact is unmodelled dynamics.
  floor  the bare arm WITH a solid floor: floor modelled, props not.
  all    the filter compiled from the SAME wrapper as the plant: it knows every
         solid. Only meaningful as a bound: the real system has no such model.

The sigma along the normal comes from ``propagate_to_site`` on the FILTER model's
``effector`` site. In the FSR scenario that site is on the bare arm's tip, not the
dome (35.1 mm lower): same rigid body covariance, a lever arm a few cm off. Good
for orders of magnitude, not a fine number.

Not linted by CI.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_teleop as base
from mirror_arm import set_q, tendon_sum

from erp.analysis import PenetrationSummary, penetration_summary, propagate_to_site
from erp.io.paths import resolve_repo_path
from erp.sensors.mujoco import rows_of
from erp.sim.plant import distances, geoms_by_class

XML_ARM = base.XML_RELATIVE
XML_FSR = XML_ARM.with_name("MyPalletizer260_fsr.xml")
XML_FSR_STAIRS = XML_ARM.with_name("MyPalletizer260_fsr_stairs.xml")
# ON threshold and resting sink: defined ONCE, in demo_teleop.py. With the contact
# before the `tool` class (-1e5 -1e3, default solimp) the sink was 0.75-0.96 mm.
FSR_THRESHOLD_N = base.FSR_THRESHOLD_N
PEN_ON_M = base.PEN_ON_M
STAIR_PLAN = ("data", "processed", "stair_plan.csv")

HOLD_S = 1.5           # how long it pushes against the solid
TAIL_S = 2.0           # still at home at the end: shows whether the drift stays
THRESHOLD_MM = 1.0


# -- scripts --------------------------------------------------------------------


@dataclass
class Script:
    """A joint target as a function of time, and the plant it runs on."""

    name: str
    plant: Path
    duration_s: float
    target: Callable[[float], np.ndarray]   # t (s) -> (3,) rad [rot, link1, link2]


def by_stops(stops: list[tuple[np.ndarray, float]], q0: np.ndarray) -> tuple[Any, float]:
    """Stepped target: go to each stop and stay ``wait`` s.

    Travel time is the largest joint move at SLEW_RAD_S (``Teleop.jog``'s ramp)
    plus 20 %, so each stop is reached before the next. -> (target, duration).
    """
    times, goals, q = [0.0], [q0], q0
    t = 0.0
    for goal, wait in stops:
        t += 1.2 * float(np.max(np.abs(goal - q))) / base.SLEW_RAD_S + wait
        times.append(t)
        goals.append(goal)
        q = goal
    times_a = np.array(times)

    def target(t: float) -> np.ndarray:
        i = int(np.searchsorted(times_a, t, side="right"))
        return np.asarray(goals[min(i, len(goals) - 1)], dtype=np.float64)

    return target, t + TAIL_S


def pose_for(model: Any, rot: float, r: float, z: float, q_init: np.ndarray) -> np.ndarray:
    """(3,) rad with J1 = ``rot`` and the ``effector`` site at radius ``r``, height ``z`` (m).

    Gauss-Newton on (link1, link2), finite-difference Jacobian over the kinematics
    with the tendon equality (``set_q``).
    """
    data = mj.MjData(model)
    l0 = tendon_sum(model)
    x = np.array([rot, q_init[1], q_init[2]], dtype=np.float64)

    def rz(v: np.ndarray) -> np.ndarray:
        set_q(model, data, v, l0)
        p = data.site("effector").xpos
        return np.array([np.hypot(p[0], p[1]), p[2]])

    goal = np.array([r, z])
    for _ in range(50):
        f = rz(x) - goal
        if np.max(np.abs(f)) < 1e-5:
            return x
        jac = np.zeros((2, 2))
        for k in (1, 2):
            dx = x.copy()
            dx[k] += 1e-6
            jac[:, k - 1] = (rz(dx) - rz(x)) / 1e-6
        x[1:] -= np.linalg.solve(jac, f)
    raise RuntimeError(f"no pose for r = {r:.3f} m, z = {z:.3f} m")


def script(name: str, q0: np.ndarray, with_fsr: bool = False) -> Script:
    # `with_fsr`: free and floor run on the arm WITH the adapter (same dynamics,
    # another tip and stiff contact), so every column shares one plant.
    arm = XML_FSR if with_fsr else XML_ARM
    if name == "free":
        # Away from everything: no point of this path goes below ~5 cm.
        tgt, dur = by_stops([(np.array([1.0, 0.6, -0.5]), HOLD_S), (q0, 0.0)], q0)
        return Script(name, arm, dur, tgt)

    if name == "floor":
        # link1 at its stop (1.57) with link2 at 0: the setpoint is ~4 cm below
        # the floor, so the servo PUSHES against it all the time.
        tgt, dur = by_stops([(np.array([0.0, 1.57, 0.0]), HOLD_S), (q0, 0.0)], q0)
        return Script(name, arm, dur, tgt)

    if name == "lateral":
        # B3 (tallest and outermost, az 66 degrees) from the side: lower the tool to
        # half the block's height with J1 = 0 (az 90, nothing in between) and turn
        # J1 towards the block's centre. The plant stops at the face; the setpoint
        # keeps pushing.
        model = mj.MjModel.from_xml_path(str(resolve_repo_path(*XML_FSR_STAIRS.parts)))
        g = model.geom("stair_B3").id
        cx, cy, cz = (float(v) for v in model.geom_pos[g])
        r = float(np.hypot(cx, cy))
        az_block = float(np.arctan2(cy, cx))
        # J1 = 0 points at az 90 (measured: the tip at x ~ 0, y > 0).
        rot_block = az_block - np.pi / 2
        above = pose_for(model, 0.0, r, cz + 0.08, q0)
        below = pose_for(model, 0.0, r, cz + 0.005, above)
        against = np.array([rot_block, below[1], below[2]])
        tgt, dur = by_stops([(above, 0.3), (below, 0.5), (against, HOLD_S),
                             (below, 0.5), (above, 0.3), (q0, 0.0)], q0)
        return Script(name, XML_FSR_STAIRS, dur, tgt)

    if name == "stairs":
        # The bench plan: lowers the dome onto each step, i.e. brings contact ON
        # PURPOSE (the planner avoids collisions, not resting).
        path = resolve_repo_path(*STAIR_PLAN)
        plan = np.loadtxt(path, delimiter=",", skiprows=1)
        t_plan = plan[:, 0]
        q_plan = np.deg2rad(plan[:, 1:4])      # JMAP is the identity (demo_teleop_real)

        def tgt_fn(t: float) -> np.ndarray:
            return np.array([np.interp(t, t_plan, q_plan[:, j]) for j in range(3)])

        return Script(name, XML_FSR_STAIRS, float(t_plan[-1]) + TAIL_S, tgt_fn)

    raise SystemExit(f"unknown scenario: {name}")


# -- one run ----------------------------------------------------------------------


@dataclass
class Run:
    t: np.ndarray            # (N,) s
    names: list[str]         # obstacles
    d_est: np.ndarray        # (N, K) m
    d_true: np.ndarray       # (N, K) m
    normal: np.ndarray       # (N, K, 3) obstacle normal at the ESTIMATED pose
    sigma_n: np.ndarray      # (N, K) m, effector sigma along that normal
    nis: np.ndarray          # (M,) NIS of the applied updates
    t_nis: np.ndarray        # (M,) s, each one's sample stamp
    q_true: np.ndarray       # (N, 3) rad
    q_est: np.ndarray        # (N, 3) rad
    n_on: int = 0            # FSR corrections applied ON
    n_off: int = 0           # and OFF (estimate inside with the FSR not pressed)


def run(g: Script, models: str, degrade: str, threshold_n: float = FSR_THRESHOLD_N) -> Run:
    """One run. ``models`` = none | floor | all | fsr.

    ``fsr``: contact-free dynamics (the arm with the adapter, same mass) +
    ``EKFFSR`` with the map = the plant XML. The ``fsr_force`` row travels in the
    same sample as the IMUs (``LiveSimSensor``, 20 Hz, noise ``SIG_FSR_N``) and
    ``FilterRunner`` hands it to ``EKFFSR.update``, at ITS stamp's step.

    Measured (2026-11-15, machine A), ``--scenario floor --filter-models none fsr``:

        FSR in the IMU line          p_est   mm*s   recov    ON/OFF   final err [deg]
        20 Hz, sigma 0.2 N           10.97   1.41   0.05 s    50/3    0.23 0.79 0.75
        20 Hz, noiseless             10.97   1.41   0.05 s    50/3    0.23 0.79 0.75
        60 Hz (IMUs too), 0.2 N       0.80   0.27   0.00 s   150/5    0.03 0.01 0.09
        no FSR (floor/none)          22.27   2.87   0.13 s      -     0.06 0.24 0.60

    The FSR's noise weighs nothing (bit-identical) and its RATE is everything. At
    20 Hz the FSR halves the no-FSR penetration; at 60 Hz it nearly removes it.
    CAREFUL: the 60 Hz row also raised the IMU rate (same sample), so it does not
    isolate the contact rate.
    """
    plant_xml = resolve_repo_path(*g.plant.parts)
    # The FILTER's arm carries the same tip as the plant. Same dynamics (massless
    # adapter), but what the MODELLED floor touches differs: on the bare arm the
    # lowest collider is `ee_collider`, 33 mm above the dome, and the `floor`
    # column would never touch anything (bit-identical to `none`).
    with_adapter = g.plant in (XML_FSR, XML_FSR_STAIRS)
    filter_arm = XML_FSR if with_adapter else XML_ARM
    if models == "all":
        blind_xml = plant_xml
    else:
        blind_xml = resolve_repo_path(*filter_arm.parts)
    if models == "fsr" and not with_adapter:
        raise SystemExit(f"`fsr` needs a plant with the adapter, not {g.plant.name}")
    teleop = base.Teleop(plant_xml, degrade, blind_xml=blind_xml,
                         floor_collides=models in ("floor", "all"),
                         geometry_xml=plant_xml if models == "fsr" else None,
                         pen_on=PEN_ON_M, fsr=models == "fsr", threshold_n=threshold_n)
    n_steps = max(1, round((1.0 / base.RENDER_HZ) / teleop.dt))
    model = teleop.model
    data_m = mj.MjData(model)      # OWN data: never write the plant's qpos
    tool, obs = geoms_by_class(model)
    nv = int(teleop.model_b.nv)

    ts, de, dv, nn, qt, qe, XH, PP = [], [], [], [], [], [], [], []
    t_nis: list[float] = []
    while teleop.t < g.duration_s:
        q = g.target(teleop.t)
        for i in range(3):
            teleop.set_target(i, float(q[i]))
        teleop.jog()
        teleop.step(n_steps)
        t_nis.extend(ts_m for ts_m, _, _ in teleop.updates)
        d_true, _ = distances(model, data_m, teleop.data.qpos, tool, obs)
        d_est, normal = distances(model, data_m, teleop.ekf.x[:nv], tool, obs)
        ts.append(teleop.t)
        dv.append(d_true)
        de.append(d_est)
        nn.append(normal)
        qt.append(teleop.q_true.copy())
        qe.append(teleop.q_est.copy())
        XH.append(teleop.ekf.x.copy())
        PP.append(teleop.ekf.P.copy())

    rows = rows_of(teleop.model_b, "effector_pos")
    _, C = propagate_to_site(np.array(XH), np.array(PP), teleop.model_b, teleop.data_b, rows)
    normal_a = np.array(nn)
    # sigma_n = sqrt(n^T C n) per obstacle; zero normal (no direction) -> nan.
    var_n = np.einsum("nki,nij,nkj->nk", normal_a, C, normal_a)
    sigma_n = np.where(var_n > 0.0, np.sqrt(np.maximum(var_n, 0.0)), np.nan)
    return Run(
        t=np.array(ts), names=[model.geom(int(o)).name for o in obs],
        d_est=np.array(de), d_true=np.array(dv), normal=normal_a, sigma_n=sigma_n,
        nis=np.array(teleop.nis), t_nis=np.array(t_nis),
        q_true=np.array(qt), q_est=np.array(qe), n_on=teleop.n_on, n_off=teleop.n_off,
    )


def summarize(c: Run) -> tuple[PenetrationSummary, dict[str, PenetrationSummary]]:
    """(global, per obstacle). Global = the nearest obstacle at each instant."""
    per_obs = {
        n: penetration_summary(c.t, c.d_est[:, k], c.d_true[:, k], c.sigma_n[:, k],
                               THRESHOLD_MM / 1e3)
        for k, n in enumerate(c.names)
    }
    k_min = np.argmin(c.d_est, axis=1)
    idx = np.arange(len(c.t))
    glob = penetration_summary(c.t, c.d_est[idx, k_min], c.d_true.min(axis=1),
                               c.sigma_n[idx, k_min], THRESHOLD_MM / 1e3)
    return glob, per_obs


def row(name: str, r: PenetrationSummary) -> str:
    rec = "inf" if np.isinf(r.recovery_s) else f"{r.recovery_s:.2f}"
    sig = "-" if np.isnan(r.max_excess_sigma) else f"{r.max_excess_sigma:.1f}"
    return (f"{name:<26}{r.n_contacts:>4}{r.max_pen_true_mm:>9.2f}{r.max_pen_est_mm:>9.2f}"
            f"{r.max_excess_mm:>9.2f}{r.integral_mm_s:>10.2f}{r.clip_fraction:>8.3f}"
            f"{rec:>8}{sig:>8}")


HEADER = (f"{'run':<26}{'cont':>4}{'p_true':>9}{'p_est':>9}{'excess':>9}"
          f"{'mm*s':>10}{'frac':>8}{'recov':>8}{'x sig':>8}\n"
          f"{'':<26}{'':>4}{'mm':>9}{'mm':>9}{'mm':>9}{'':>10}{'':>8}{'s':>8}{'':>8}")


def save_csv(c: Run, path: Path) -> None:
    cols = ["t"] + [f"d_est_{n}" for n in c.names] + [f"d_true_{n}" for n in c.names] \
        + ["q_true_rot", "q_true_link1", "q_true_link2", "q_est_rot", "q_est_link1", "q_est_link2"]
    data = np.column_stack([c.t, c.d_est, c.d_true, c.q_true, c.q_est])
    np.savetxt(path, data, delimiter=",", header=",".join(cols), comments="", fmt="%.6g")


# Palette: categorical slots 1-5 of the reference palette, validated (CVD and
# normal vision pass; aqua/yellow/magenta stay < 3:1 against the background, so
# joint curves carry direct labels as well as the legend).
BG = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
CONTACT = "#ecebe7"
C_TRUE = "#2a78d6"       # slot 1
C_EST = "#eb6834"        # slot 2
C_JOINTS = ("#1baf7a", "#eda100", "#e87ba4")   # slots 3-5: rot, link1, link2
JOINT_LABELS = ("J1 rot", "J2 link1", "J3 link2")
MODEL_TITLE = {
    "none": "filter WITHOUT the solid (floor not modelled)",
    "floor": "filter WITH a solid floor",
    "all": "filter with ALL solids",
    "fsr": "filter WITHOUT the solid + FSR ON/OFF",
}
D_VIEW_MM = (-12.0, 30.0)   # distance saturates at DIST_MAX (50 mm): the view is clipped


def _style(ax: Any) -> None:
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)


def _shade_contact(ax: Any, c: Run) -> None:
    contact = c.d_true.min(axis=1) <= 0.0
    ax.fill_between(c.t, 0, 1, where=contact, transform=ax.get_xaxis_transform(),
                    color=CONTACT, lw=0, zorder=0)


def ab_figure(runs: list[tuple[str, Run]], scenario: str) -> Any:
    """One column per filter model; rows: distance, joint error, NIS.

    SIGNED distance (not penetration clipped at 0), to show the case that matters:
    truth rising while the estimate stays below zero. The band is +-2 sigma of the
    estimate along the normal; an estimate outside its own band w.r.t. truth is the
    overconfident clip. Y axes shared per row.
    """
    import matplotlib.pyplot as plt

    n = len(runs)
    fig, axs = plt.subplots(3, n, sharex="col", sharey="row", squeeze=False,
                            figsize=(5.2 * n + 0.6, 7.6),
                            gridspec_kw={"height_ratios": [1.4, 1.0, 0.8]})
    fig.patch.set_facecolor(BG)
    labels: list[tuple[Any, float, np.ndarray]] = []   # (axis, final t, final error per joint)

    for j, (models, c) in enumerate(runs):
        k = np.argmin(c.d_est, axis=1)
        idx = np.arange(len(c.t))
        d_est = c.d_est[idx, k] * 1e3
        d_true = c.d_true.min(axis=1) * 1e3
        sig = np.nan_to_num(c.sigma_n[idx, k]) * 1e3
        r, _ = summarize(c)
        ax_d, ax_q, ax_n = axs[:, j]
        for ax in (ax_d, ax_q, ax_n):
            _style(ax)
            _shade_contact(ax, c)

        # -- row 1: signed distance
        ax_d.axhspan(-1e3, 0.0, color="#f6f5f2", lw=0, zorder=0)
        ax_d.axhline(0.0, color=INK_2, lw=0.8)
        ax_d.fill_between(c.t, d_est - 2 * sig, d_est + 2 * sig, color=C_EST,
                          alpha=0.18, lw=0, label="estimate ±2 sigma")
        ax_d.plot(c.t, d_true, color=C_TRUE, lw=2, label="truth")
        ax_d.plot(c.t, d_est, color=C_EST, lw=2, label="estimate")
        ax_d.set_ylim(min(D_VIEW_MM[0], float(np.min(d_est)) * 1.15), D_VIEW_MM[1])
        ax_d.text(0.01, 0.03, "inside the solid", transform=ax_d.transAxes,
                  color=INK_2, fontsize=8, va="bottom")
        # The worst excess, marked and labelled: the run's figure.
        excess = np.maximum(0.0, -d_est) - np.maximum(0.0, -d_true)
        i_max = int(np.argmax(excess))
        if excess[i_max] > THRESHOLD_MM:
            ax_d.plot([c.t[i_max]] * 2, [d_true[i_max] if d_true[i_max] < 0 else 0.0,
                                          d_est[i_max]], color=INK, lw=1)
            ax_d.plot(c.t[i_max], d_est[i_max], "o", ms=8, mfc=C_EST,
                      mec=BG, mew=2, zorder=5)
            sig_txt = ("" if np.isnan(r.max_excess_sigma)
                       else f" = {r.max_excess_sigma:.1f} sigma")
            ax_d.annotate(f"{excess[i_max]:.1f} mm inside{sig_txt}",
                          (c.t[i_max], d_est[i_max]), xytext=(8, -14),
                          textcoords="offset points", color=INK, fontsize=9)
        ax_d.set_title(MODEL_TITLE.get(models, models), color=INK, fontsize=10,
                       loc="left", pad=18)
        rec = "∞" if np.isinf(r.recovery_s) else f"{r.recovery_s:.2f} s"
        ax_d.text(0.0, 1.02, f"max excess {r.max_excess_mm:.2f} mm · "
                  f"{r.integral_mm_s:.2f} mm·s · recovery {rec}",
                  transform=ax_d.transAxes, color=INK_2, fontsize=8)

        # -- row 2: joint error, labelled at the end of each curve
        err = np.rad2deg(c.q_est - c.q_true)
        for i in range(3):
            ax_q.plot(c.t, err[:, i], color=C_JOINTS[i], lw=2, label=JOINT_LABELS[i])
        ax_q.axhline(0.0, color=INK_2, lw=0.8)
        labels.append((ax_q, c.t[-1], err[-1]))

        # -- row 3: NIS per update, log scale
        ax_n.plot(c.t_nis, c.nis, "o", ms=3, color=INK_2, label="NIS")
        ax_n.axhline(12.0, color=INK_2, lw=0.8, ls="--")
        ax_n.text(c.t[-1] * 1.21, 12.0, "target 12", color=INK_2, fontsize=8,
                  va="bottom", ha="right",
                  bbox={"facecolor": BG, "edgecolor": "none", "pad": 1})
        ax_n.set_yscale("log")
        ax_n.set_xlabel("t [s]", color=INK_2, fontsize=9)
        ax_n.set_xlim(c.t[0], c.t[-1] * 1.22)    # room for the joint labels

    axs[0, 0].set_ylabel("tool-solid distance [mm]", color=INK_2, fontsize=9)
    axs[1, 0].set_ylabel("joint error [°]", color=INK_2, fontsize=9)
    axs[2, 0].set_ylabel("NIS (log)", color=INK_2, fontsize=9)

    # One legend on top: the same series in every column.
    from matplotlib.patches import Patch

    h, lab = axs[0, 0].get_legend_handles_labels()
    hq, labq = axs[1, 0].get_legend_handles_labels()
    h += [*hq, Patch(color=CONTACT)]
    lab += [*labq, "true contact"]
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=8,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f"Estimate clipping into solids — scenario «{scenario}»",
                 color=INK, fontsize=12, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.935))

    # Direct labels at the end of each joint curve, spread vertically so they do
    # not overlap. After layout: the spacing is in pixels of the drawn axis.
    fig.canvas.draw()
    for ax, t_end, e_end in labels:
        y_px = ax.transData.transform(np.column_stack([np.full(3, t_end), e_end]))[:, 1]
        order = np.argsort(y_px)
        min_px = 11.0 * fig.dpi / 72.0
        pos = y_px.copy()
        for a, b in itertools.pairwise(order):
            pos[b] = max(pos[b], pos[a] + min_px)
        pos -= (pos[order].mean() - y_px[order].mean())   # re-centre the group
        for i in range(3):
            ax.annotate(f"{JOINT_LABELS[i]} {e_end[i]:+.1f}°", (t_end, e_end[i]),
                        xytext=(6, (pos[i] - y_px[i]) * 72.0 / fig.dpi),
                        textcoords="offset points", color=INK_2, fontsize=8,
                        va="center")
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default="floor",
                    choices=("free", "floor", "lateral", "stairs", "all"))
    ap.add_argument("--filter-models", nargs="+", default=["none"],
                    choices=("none", "floor", "all", "fsr"),
                    help="one or more; with --plot, one column each")
    ap.add_argument("--degrade", default="none", choices=base.DEGRADATIONS)
    ap.add_argument("--csv", type=Path, default=None, help="time series of ONE run")
    ap.add_argument("--plot", action="store_true",
                    help="one figure per scenario, columns = filter models ([viz])")
    ap.add_argument("--png", type=Path, default=None,
                    help="folder to save figures to instead of opening windows")
    ap.add_argument("--fsr", action="store_true",
                    help="add the `fsr` column (EKFFSR) and put the adapter on the plant")
    ap.add_argument("--fsr-threshold", type=float, default=FSR_THRESHOLD_N,
                    help="<touch> force counted as ON, N")
    args = ap.parse_args(argv)

    q0 = np.asarray(base.Teleop(resolve_repo_path(*XML_ARM.parts), "none").q0)
    scenarios = (("free", "floor", "lateral", "stairs") if args.scenario == "all"
                 else (args.scenario,))
    models = (("none", "floor", "all") if args.scenario == "all"
              else tuple(dict.fromkeys(args.filter_models)))
    if args.fsr and "fsr" not in models:
        models = (*models, "fsr")
    with_fsr = "fsr" in models
    plans = [(e, m) for e in scenarios for m in models]
    figs: dict[str, list[tuple[str, Run]]] = {}

    print(HEADER)
    for sc, mdl in plans:
        g = script(sc, q0, with_fsr)
        c = run(g, mdl, args.degrade, args.fsr_threshold)
        glob, per_obs = summarize(c)
        label = f"{sc}/{mdl}" + ("" if args.degrade == "none" else f"/{args.degrade}")
        print(row(label, glob))
        for n, r in per_obs.items():
            if r.n_contacts or r.max_excess_mm > THRESHOLD_MM:
                print(row(f"  {n}", r))
        med = float(np.median(c.nis)) if len(c.nis) else float("nan")
        print(f"{'':<26}NIS median {med:.2f}, max {c.nis.max(initial=0):.1f}, "
              f"n = {len(c.nis)};  final |q_est - q_true| "
              f"{np.rad2deg(np.abs(c.q_est[-1] - c.q_true[-1])).round(2)} degrees")
        if mdl == "fsr":
            print(f"{'':<26}FSR: {c.n_on} ON corrections, {c.n_off} OFF")
        if args.csv and len(plans) == 1:
            save_csv(c, args.csv)
            print(f"series in {args.csv}")
        if args.plot or args.png:
            figs.setdefault(sc, []).append((mdl, c))

    if figs:
        import matplotlib

        if args.png:
            matplotlib.use("Agg")      # no window: files only
        import matplotlib.pyplot as plt

        for sc, runs in figs.items():
            fig = ab_figure(runs, sc)
            if args.png:
                args.png.mkdir(parents=True, exist_ok=True)
                suffix = "" if args.degrade == "none" else f"_{args.degrade}"
                path = args.png / f"penetration_{sc}{suffix}.png"
                fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
                print(f"figure in {path}")
        if not args.png:
            plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

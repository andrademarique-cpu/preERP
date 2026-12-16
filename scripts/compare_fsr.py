"""Compare a stair-bench session WITH the FSR against runs without it: figures and tables.

    python scripts/compare_fsr.py --fsr data/sessions/20261216-013018 \
        --no-fsr data/sessions/20261216-002735 --out data/results/fsr_vs_no_fsr

THREE RUNS, from two sessions recorded by ``demo_teleop_real.py``:

  fsr_on       the FSR session as it ran (EKFFSR with the FSR row);
  fsr_off_same the SAME session's measurements replayed with the FSR left out
               (``analyze_real_session``'s ``no_fsr``): the fairest comparison,
               since arm, IMU noise, homing and J1 drift are identical;
  fsr_off_run  the no-FSR session (``--no-fsr``) as it ran: a different run,
               so J1 drift and homing differ by chance.

Everything is computed by ``analyze_real_session``'s functions (the replay is
gated bit for bit against the recording first), so the numbers are the ones its
``report.txt`` gives. Against the arm's ``get_angles`` readback, which is a
reference, not truth (``R_ref`` 0 unless ``--ref-std-deg``).

WRITES to ``--out``: ``rmse_per_cycle.png``, ``bias_per_cycle.png``,
``consistency_per_cycle.png``, ``session_metrics.png``, ``error_3sigma.png``,
``distance_cycle.png``, ``per_cycle.csv`` (one row per run and cycle),
``summary.csv`` and ``summary.md`` (the table view of every figure, with the
caveats), and ``metrics.json``. Not linted by CI: run ``ruff`` by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import analyze_real_session as ars
import numpy as np
from teleop_log_real import load_session

from erp.analysis import best_offset, interpolate

# Light-surface reference palette (dataviz skill, references/palette.md): the
# first three categorical slots, validated all-pairs; colour follows the run.
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BAND = "#efefef"
RUNS = {
    "fsr_on": ("FSR on", "#257de0"),
    "fsr_off_same": ("FSR off, same data (replayed)", "#f47230"),
    "fsr_off_run": ("FSR off, its own run", "#00b894"),
}
JOINTS = ("J1 base", "J2 link1", "J3 link2")


def load_run(folder: Path, fsr: bool, ref_std_deg: float,
             offset: float | None = None) -> dict[str, Any]:
    """Replay one configuration of a session (gated if it is the session's own)
    and compute everything the figures need. ``offset`` None = the session's best."""
    meta, tables = load_session(folder)
    own = bool(meta["fsr"]) == fsr
    c = (ars.Config("session", fsr=bool(meta["fsr"]), threshold=float(meta["fsr_threshold"]),
                    pen_on=float(meta["pen_on_m"]) if meta["pen_on_m"] else None)
         if own else ars.Config("no_fsr", fsr=False))
    print(f"  replaying {folder.name} ({'as recorded' if own else 'without the FSR'}) ...",
          flush=True)
    r = ars.replay(meta, tables, c, capture=True)
    if own:
        ars.gate(meta, tables, r)
    ref = ars.reference(meta, tables)
    if offset is None:
        off = best_offset(ref.t, ref.q, r.t_x, r.x[:, :3], max_s=ars.MAX_OFFSET_S)
        offset = 0.0 if not np.isfinite(off) else float(off)
    mp = ars.Map(meta, 0.0, int(meta["nx"]))
    fsr_rd = ars.fsr_read(meta, tables)
    session = ars.measure(meta, tables, r, ref, mp, fsr_rd, offset)
    cyc, series = ars.per_cycle(tables, r, ref, offset, float(np.deg2rad(ref_std_deg)) ** 2)
    # Whole-session error and 1-sigma per joint on the update grid, for the 3-sigma plot.
    u = r.upd
    assert u is not None
    q_ref = interpolate(r.t_nis + offset, ref.t, ref.q)
    err = np.rad2deg(ars.wrap_angle(q_ref - u["x"][:, :3]))
    sig = np.rad2deg(np.sqrt(np.einsum("nii->ni", u["P"][:, :3, :3])))
    t_first = cyc[0]["t_start_s"]
    out = {
        "folder": folder.name, "meta": meta, "offset": offset, "session": session,
        "cycles": cyc, "pooled": ars.pooled_nees(series),
        "t": r.t_nis - t_first, "err": err, "sig": sig,
        "t_x": r.t_x - t_first, "d_est": r.d_est,
        "ref_t": ref.t - offset - t_first, "d_ref": mp.distance(ref.qpos),
        "fsr": None if fsr_rd is None else (fsr_rd[0] - t_first, fsr_rd[1]),
        "cycle_starts": [cc["t_start_s"] - t_first for cc in cyc],
    }
    r.upd = None
    return out


# -- figures ---------------------------------------------------------------------

def _style(plt: Any) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9, "font.size": 9, "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
    })


# "FSR off, same data" is drawn wider and UNDER "FSR on": where the two are
# identical (most of J1/J3) the blue line shows an orange edge instead of hiding.
WIDTH = {"fsr_on": 2.0, "fsr_off_same": 4.2, "fsr_off_run": 2.0}
ORDER = {"fsr_on": 5, "fsr_off_same": 4, "fsr_off_run": 3}


def _header(fig: Any, title: str, sub: str, names: list[str] | None = None,
            extra: list[tuple[Any, str]] | None = None) -> float:
    """Title, subtitle and a one-row legend at FIXED inch offsets from the top, so
    they never collide whatever the figure height. -> top of the plot area (0-1)."""
    from matplotlib.lines import Line2D

    h = float(fig.get_figheight())
    fig.text(0.01, 1 - 0.10 / h, title, ha="left", va="top", fontsize=13,
             fontweight="bold", color=TEXT)
    fig.text(0.01, 1 - 0.40 / h, sub, ha="left", va="top", fontsize=9, color=TEXT_2)
    if not names and not extra:
        return 1 - 0.75 / h
    handles = [Line2D([], [], color=RUNS[n][1], lw=2, marker="o", ms=5,
                      markeredgecolor=SURFACE, markeredgewidth=1.0) for n in names or []]
    labels = [RUNS[n][0] for n in names or []]
    handles += [hd for hd, _ in extra or []]
    labels += [lb for _, lb in extra or []]
    fig.legend(handles, labels, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1 - 0.62 / h), labelcolor=TEXT)
    return 1 - 0.98 / h


def _plain_log(ax: Any) -> None:
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    f = ScalarFormatter()
    f.set_scientific(False)
    ax.yaxis.set_major_formatter(f)
    ax.yaxis.set_minor_formatter(NullFormatter())


def _cycle_lines(ax: Any, runs: dict[str, Any], key: Any, names: list[str]) -> None:
    for n in names:
        cyc = [c for c in runs[n]["cycles"] if c["complete"] and "rmse_deg" in c]
        x = [c["cycle"] for c in cyc]
        y = [key(c) for c in cyc]
        ax.plot(x, y, color=RUNS[n][1], lw=WIDTH[n], marker="o",
                ms=5 if n != "fsr_off_same" else 7, markeredgecolor=SURFACE,
                markeredgewidth=1.0, zorder=ORDER[n])
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("cycle")


def fig_rmse(runs: dict[str, Any], names: list[str], out: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for j, ax in enumerate(axes):
        _cycle_lines(ax, runs, lambda c, j=j: c["rmse_deg"][j], names)
        ax.set_title(JOINTS[j], loc="left")
        ax.set_ylabel("RMSE [deg]")
        ax.set_ylim(bottom=0)
    top = _header(fig, "Joint RMSE per cycle, against the arm's readback",
                  "Lower is better. J1 (base) is unobservable from gravity and can drift;"
                  " only contact with a step tells the filter where it points.", names)
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "rmse_per_cycle.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_bias(runs: dict[str, Any], names: list[str], out: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, j in zip(axes, (1, 2), strict=True):
        ax.axhline(0.0, color=TEXT_2, lw=0.8, zorder=2)
        _cycle_lines(ax, runs, lambda c, j=j: c["bias_deg"][j], names)
        ax.set_title(JOINTS[j], loc="left")
        ax.set_ylabel("bias, mean of ref - est [deg]")
    top = _header(fig, "Steady joint bias per cycle",
                  "A constant offset the innovations cannot see (mounting, homing, model);"
                  " 0 = no bias.", names)
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "bias_per_cycle.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_consistency(runs: dict[str, Any], names: list[str], out: Path, plt: Any) -> Path:
    m = len(runs[names[0]]["meta"]["imu_rows"])
    panels = [
        ("NEES J2+J3, mean per cycle", lambda c: c["nees"]["mean"], 2.0, True, None),
        ("NEES J1 (base), mean per cycle", lambda c: c["nees_j1_mean"], 1.0, True, None),
        ("NIS, mean per cycle", lambda c: c["nis"]["mean"], float(m), True, None),
        ("NEES J2+J3: steps inside 95% bounds", lambda c: 100 * c["nees"]["in_bounds"],
         95.0, False, (0, 100)),
        ("NIS: steps inside 95% bounds", lambda c: 100 * c["nis"]["in_bounds"], 95.0, False,
         (0, 100)),
        ("Innovation lag-1 autocorrelation", lambda c: c["nis"]["lag1_autocorr_mean"], 0.0,
         False, (-0.05, 1.0)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (title, key, ideal, log, ylim) in zip(axes.flat, panels, strict=True):
        _cycle_lines(ax, runs, key, names)
        ax.axhline(ideal, color=TEXT_2, lw=1.0, zorder=2)
        ax.annotate(f"ideal {ideal:g}", xy=(1.0, ideal), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color=TEXT_2)
        if log:
            ax.set_yscale("log")
            _plain_log(ax)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0, 0].set_ylabel("log scale")
    axes[1, 0].set_ylabel("% of steps")
    top = _header(fig, "Does the covariance describe the error? (NEES, NIS, whiteness)",
                  "On the grey line = consistent. NEES/NIS above it = overconfident, below"
                  " = too cautious; lag-1 above 0 = innovations correlated in time.", names)
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "consistency_per_cycle.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_session(runs: dict[str, Any], names: list[str], out: Path, plt: Any) -> Path:
    panels = [
        ("Effector RMSE [mm]", lambda s: s["effector_mm"]["rms"]),
        ("Estimate inside a step, integral [mm*s]",
         lambda s: s["penetration"]["integral_mm_s"]),
        ("Deepest estimate penetration [mm]", lambda s: s["penetration"]["max_pen_est_mm"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (title, key) in zip(axes, panels, strict=True):
        vals = [float(key(runs[n]["session"])) for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, height=0.55, color=[RUNS[n][1] for n in names], zorder=3)
        for yi, v in zip(y, vals, strict=True):
            ax.text(v, yi, f"  {v:.1f}", va="center", ha="left", fontsize=9, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels([RUNS[n][0] for n in names], color=TEXT)
        ax.set_xlim(0, max(vals) * 1.25)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=10)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    top = _header(fig, "Whole session: where the effector is, and how far the estimate"
                       " sinks into the steps",
                  "Lower is better. Against the readback, through the stairs map.")
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "session_metrics.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_error_3sigma(runs: dict[str, Any], names: list[str], out: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(3, len(names), figsize=(5.2 * len(names), 8.4), sharex=True,
                             sharey="row")
    for col, n in enumerate(names):
        r = runs[n]
        k = slice(None, None, 4)        # 100 Hz -> 25 Hz for drawing
        t, e, s = r["t"][k], r["err"][k], r["sig"][k]
        for j in range(3):
            ax = axes[j, col]
            ok = np.isfinite(e[:, j])
            ax.fill_between(t, -3 * s[:, j], 3 * s[:, j], color=RUNS[n][1], alpha=0.22,
                            lw=0, zorder=2)
            ax.plot(t[ok], e[ok, j], color=RUNS[n][1], lw=1.0, zorder=3)
            for x in r["cycle_starts"][1:]:
                ax.axvline(x, color=GRID, lw=0.8, zorder=1)
            inside = float(np.mean(np.abs(r["err"][:, j][np.isfinite(r["err"][:, j])])
                                   <= 3 * r["sig"][:, j][np.isfinite(r["err"][:, j])]))
            ax.text(0.01, 0.96, f"inside +-3 sigma: {inside:.0%}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8, color=TEXT, zorder=6,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
            if col == 0:
                ax.set_ylabel(f"{JOINTS[j]}\nerror [deg]")
            if j == 0:
                ax.set_title(RUNS[n][0], loc="left", fontsize=10, color=TEXT)
        axes[-1, col].set_xlabel("time from the first cycle [s]  (gridlines: cycle starts)")
    for j in range(3):
        # From the ERROR, not the band: the base's band grows to tens of degrees.
        e_all = np.concatenate([np.abs(runs[n]["err"][:, j]) for n in names])
        lim = float(np.ceil(np.nanpercentile(e_all, 99.9) * 1.15))
        axes[j, 0].set_ylim(-lim, lim)
    top = _header(fig, "Joint error (readback - estimate) with the filter's own +-3 sigma"
                       " band (shaded)",
                  "A consistent filter keeps ~99.7% of its error inside the band; the share"
                  " is printed in each panel.")
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "error_3sigma.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_distance(runs: dict[str, Any], names: list[str], cycle: int, out: Path,
                 plt: Any) -> Path:
    base = runs[names[0]]
    starts = base["cycle_starts"]
    a = starts[cycle - 1]
    b = starts[cycle] if cycle < len(starts) else base["t_x"][-1]
    fig, ax = plt.subplots(figsize=(13, 4.4))
    if base["fsr"] is not None:
        thr = float(base["meta"]["fsr_threshold"])
        for t0, t1 in ars.episodes(base["fsr"][0], base["fsr"][1] > thr):
            if t1 >= a and t0 <= b:
                ax.axvspan(max(t0, a) - a, min(t1, b) - a, color=BAND, lw=0, zorder=1)
    ax.axhline(0.0, color=TEXT_2, lw=0.8, zorder=2)
    for n in names:
        r = runs[n]
        s = (r["t_x"] >= a) & (r["t_x"] <= b)
        ax.plot(r["t_x"][s] - a, r["d_est"][s] * 1e3, color=RUNS[n][1],
                lw=WIDTH[n] * 0.8, zorder=ORDER[n])
    rs = (base["ref_t"] >= a) & (base["ref_t"] <= b)
    ax.plot(base["ref_t"][rs] - a, base["d_ref"][rs] * 1e3, "o", color=TEXT, ms=2.5,
            zorder=6)
    ax.set_ylim(-8, 25)
    ax.set_xlabel(f"time in cycle {cycle} [s]")
    ax.set_ylabel("dome to nearest step [mm]  (< 0: inside)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    extra = [(Line2D([], [], color=TEXT, marker="o", ms=4, lw=0), "the arm's readback"),
             (Patch(color=BAND), "FSR reads ON")]
    top = _header(fig, f"Cycle {cycle}: estimated dome-to-step distance, same data with and"
                       " without the FSR",
                  "Clipped at 25 mm to show the six contacts; below 0 the estimate is inside"
                  " the step. Where blue and orange part, the FSR moved the estimate.",
                  names, extra)
    fig.tight_layout(rect=(0, 0, 1, top))
    p = out / "distance_cycle.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# -- tables ------------------------------------------------------------------------

def tables(runs: dict[str, Any], names: list[str], out: Path, caveats: list[str]) -> None:
    rows = []
    for n in names:
        for c in runs[n]["cycles"]:
            if "rmse_deg" not in c:
                continue
            rows.append({
                "run": n, "session": runs[n]["folder"], "cycle": c["cycle"],
                "complete": c["complete"],
                **{f"rmse_{k}_deg": round(c["rmse_deg"][i], 4) for i, k in enumerate("123")},
                **{f"bias_{k}_deg": round(c["bias_deg"][i], 4) for i, k in enumerate("123")},
                **{f"max_{k}_deg": round(c["max_deg"][i], 4) for i, k in enumerate("123")},
                **{f"rmse_pred_{k}_deg": round(c["rmse_pred_deg"][i], 4)
                   for i, k in enumerate("123")},
                "nees_j23_mean": round(c["nees"]["mean"], 3),
                "nees_j23_in95": round(c["nees"]["in_bounds"], 4),
                "nees_j1_mean": round(c["nees_j1_mean"], 3),
                "nis_mean": round(c["nis"]["mean"], 3),
                "nis_in95": round(c["nis"]["in_bounds"], 4),
                "lag1": round(c["nis"]["lag1_autocorr_mean"], 4),
            })
    with open(out / "per_cycle.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = []
    for n in names:
        r = runs[n]
        s, cyc = r["session"], [c for c in r["cycles"] if c["complete"] and "rmse_deg" in c]
        rm = np.sqrt(np.mean([np.square(c["rmse_deg"]) for c in cyc], axis=0))
        bias = np.mean([c["bias_deg"] for c in cyc], axis=0)
        p = r["pooled"] or {}
        summ.append({
            "run": RUNS[n][0], "session": r["folder"], "cycles": len(cyc),
            "rmse_j1_deg": rm[0], "rmse_j2_deg": rm[1], "rmse_j3_deg": rm[2],
            "bias_j2_deg": bias[1], "bias_j3_deg": bias[2],
            "effector_rmse_mm": s["effector_mm"]["rms"],
            "pen_integral_mm_s": s["penetration"]["integral_mm_s"],
            "pen_max_mm": s["penetration"]["max_pen_est_mm"],
            "nees_j23_mean": float(np.mean([c["nees"]["mean"] for c in cyc])),
            "nees_j1_mean": float(np.mean([c["nees_j1_mean"] for c in cyc])),
            "nis_mean": float(np.mean([c["nis"]["mean"] for c in cyc])),
            "lag1": float(np.mean([c["nis"]["lag1_autocorr_mean"] for c in cyc])),
            "nees_avg_in_bounds": p.get("in_bounds"),
            "contact_on": s["corrections"]["on"], "contact_off": s["corrections"]["off"],
            "offset_ms": r["offset"] * 1e3,
        })
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    def col(key: str, fmt: str) -> str:
        return " | ".join(fmt.format(r[key]) if r[key] is not None else "-" for r in summ)

    L = ["# FSR on vs FSR off: stair bench", "",
         " | ".join(["Metric", *[f"{r['run']} (`{r['session']}`)" for r in summ]]),
         " | ".join(["---"] * (len(summ) + 1)),
         f"Complete cycles | {col('cycles', '{}')}",
         f"RMSE J1 base [deg] | {col('rmse_j1_deg', '{:.2f}')}",
         f"RMSE J2 [deg] | {col('rmse_j2_deg', '{:.2f}')}",
         f"RMSE J3 [deg] | {col('rmse_j3_deg', '{:.2f}')}",
         f"Bias J2 [deg] | {col('bias_j2_deg', '{:+.2f}')}",
         f"Bias J3 [deg] | {col('bias_j3_deg', '{:+.2f}')}",
         f"Effector RMSE [mm] | {col('effector_rmse_mm', '{:.1f}')}",
         f"Estimate inside a step [mm*s] | {col('pen_integral_mm_s', '{:.1f}')}",
         f"Deepest penetration [mm] | {col('pen_max_mm', '{:.1f}')}",
         f"NEES J2+J3 mean (ideal 2) | {col('nees_j23_mean', '{:.1f}')}",
         f"NEES J1 mean (ideal 1) | {col('nees_j1_mean', '{:.2f}')}",
         f"NIS mean (ideal 12) | {col('nis_mean', '{:.1f}')}",
         f"Innovation lag-1 (ideal 0) | {col('lag1', '{:.2f}')}",
         f"NEES avg over cycles inside 95% bounds | {col('nees_avg_in_bounds', '{:.0%}')}",
         "Contact corrections ON / OFF | "
         + " | ".join(f"{r['contact_on']} / {r['contact_off']}" for r in summ),
         f"Reference offset [ms] | {col('offset_ms', '{:.0f}')}",
         "", "RMSE over cycles is the root of the mean squared per-cycle RMSE; bias,"
         " NEES, NIS and lag-1 are means of the per-cycle values.", "",
         "## Caveats", "", *[f"- {c}" for c in caveats], "",
         "## Figures", "",
         "- `rmse_per_cycle.png`, `bias_per_cycle.png`: accuracy per cycle.",
         "- `consistency_per_cycle.png`: NEES, NIS, share inside the 95% bounds, whiteness.",
         "- `session_metrics.png`: effector RMSE and how far the estimate sinks into steps.",
         "- `error_3sigma.png`: error over the session with the filter's own +-3 sigma.",
         "- `distance_cycle.png`: one cycle's dome-to-step distance, with and without the FSR.",
         "- `per_cycle.csv`, `summary.csv`: the numbers behind every figure."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--fsr", type=Path, required=True, help="the session recorded WITH the FSR")
    ap.add_argument("--no-fsr", type=Path, required=True, help="a session recorded --no-fsr")
    ap.add_argument("--out", type=Path, default=Path("data/results/fsr_vs_no_fsr"))
    ap.add_argument("--cycle", type=int, default=5, help="cycle drawn in distance_cycle.png")
    ap.add_argument("--ref-std-deg", type=float, default=0.0,
                    help="std of the get_angles reference, degrees (default 0: not measured)")
    args = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m_on, _ = load_session(args.fsr)
    m_off, _ = load_session(args.no_fsr)
    if not m_on["fsr"] or m_off["fsr"]:
        ap.error("--fsr must be a session with the FSR and --no-fsr one without it")
    runs: dict[str, Any] = {}
    runs["fsr_on"] = load_run(args.fsr, True, args.ref_std_deg)
    # Same data, same reference offset: only the FSR differs.
    runs["fsr_off_same"] = load_run(args.fsr, False, args.ref_std_deg,
                                    offset=runs["fsr_on"]["offset"])
    runs["fsr_off_run"] = load_run(args.no_fsr, False, args.ref_std_deg)
    names = list(RUNS)

    ref_unc = ("not measured (R_ref = 0)" if args.ref_std_deg == 0
               else f"{args.ref_std_deg:g} deg")
    caveats = [
        "The reference is the arm's `get_angles` readback (servo potentiometers), not"
        f" truth; its uncertainty is {ref_unc}.",
        "\"FSR off, same data\" replays the FSR session's own measurements without the FSR"
        " row: the only difference from \"FSR on\" is the FSR. It is the fair comparison.",
        "\"FSR off, its own run\" is a different run: J1 drift and homing differ by chance.",
    ]
    t_on, t_off = (m_on.get("trajectory") or {}), (m_off.get("trajectory") or {})
    if t_on.get("sha256") != t_off.get("sha256"):
        caveats.append("The two sessions ran DIFFERENT plan files (sha256 "
                       f"{str(t_on.get('sha256'))[:10]} vs {str(t_off.get('sha256'))[:10]}),"
                       " e.g. a re-planned step; compare the runs with that in mind.")
    if (m_on.get("rest_q_rad") is None) != (m_off.get("rest_q_rad") is None):
        caveats.append("One session started the filter at the read rest pose and the other"
                       " at [0, 0, 0] (`--init-zero` behaviour before 2026-12-16).")
    if m_on.get("prop") != m_off.get("prop"):
        caveats.append(f"Different props: {m_on.get('prop')} vs {m_off.get('prop')}.")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _style(plt)
    figs = [fig_rmse(runs, names, out, plt), fig_bias(runs, names, out, plt),
            fig_consistency(runs, names, out, plt), fig_session(runs, names, out, plt),
            fig_error_3sigma(runs, names, out, plt),
            fig_distance(runs, ["fsr_on", "fsr_off_same"], args.cycle, out, plt)]
    tables(runs, names, out, caveats)
    keep = {n: {k: runs[n][k] for k in ("folder", "offset", "session", "cycles", "pooled")}
            for n in names}
    (out / "metrics.json").write_text(json.dumps({"runs": keep, "caveats": caveats}, indent=2,
                                                 default=float), encoding="utf-8")
    print(f"\nwrote {len(figs)} figures and 3 tables to {out}")
    print((out / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

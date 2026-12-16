"""Fit and test the simulated FSR inside the silicone dome.

    python scripts/fit_fsr.py                       # fit, test in MuJoCo, compare
    python scripts/fit_fsr.py --plot                # + figures (matplotlib, [viz] extra)
    python scripts/fit_fsr.py --dead-zone 0.60 --jump 2.5 --origin 0.52   # tune

WHAT IT DOES. ``erp.calibration.fsr.FSRModel`` turns the dome's GEOMETRIC
penetration (m; 0 at MuJoCo's contact) into what the FSR reads: force (N),
millivolts above rest and ohm. This script:

  1. Fits the F(delta) curve and the V(F) table on the LOADING branch (phase 1) of
     the bench run's ODD cycles, with delta = z - h1 per cycle. The origin (h1),
     dead zone and jump are NOT fitted: they were chosen (2026-12-09) and come in
     through the options.
  2. Replays the EVEN cycles in ``Silicone_fsr.xml`` (kinematic replay, as section
     8 of ``notebooks/fsr_bench_cell1kg.ipynb``): impose z, call mj_forward and
     read the model's penetration. The simulated FSR is compared with the bench V
     minus 142 mV.
  3. Does the same with broken variants (falsifications), which must come out
     worse: geometric origin (delta = p) and no dead zone.
  4. Prints ``FSR402_SILICONE`` ready to paste into
     ``software/src/erp/calibration/fsr.py``. It edits NO file.

THE TWO COORDINATES. p is the geometric penetration: the MuJoCo model's and, on
the bench, the stroke z (the sphere was fitted with contact at z = 0).
delta = p - h1 is the indentation from where the cell passed 0.1 N; the dead zone
(0.553 mm, mean of h2 - h1) and jump (2.3 N, mean force at h2) were measured from
h1. See ``docs/fsr_model.md``.

The bench data are Git LFS: without ``git lfs pull`` they are pointers.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

from erp.calibration.fsr import FSR402_SILICONE, FSRModel, fit_fsr_model
from erp.io.paths import resolve_repo_path

DEFAULT_CSV = resolve_repo_path("electronics", "FSR", "fsr-bench-20261109-1931_cell1kg.csv")
DEFAULT_H1H2 = resolve_repo_path("electronics", "FSR", "h1-h2-cell1kg.csv")
SILICONE_XML = resolve_repo_path("mechanical", "mujoco_assets", "Silicone_fsr.xml")

# Chosen, not fitted (2026-12-09). Means of the 50 cycles of h1-h2-cell1kg.csv.
ORIGIN_MM = 0.519      # h1: the cell passes 0.1 N
DEAD_ZONE_MM = 0.553   # h2 - h1: the FSR passes 100 mV
JUMP_N = 2.3           # cell force at h2
V_REST_MV = 142.0      # the logger's floor: every sample at rest

LOAD, HOLD, UNLOAD, REST = 1, 2, 3, 4


def load_csv(path: Path) -> np.ndarray:
    # Without `git lfs pull` the file is a three-line pointer, and genfromtxt
    # would fail with an error that does not say why.
    with open(path, encoding="utf-8") as fh:
        if fh.readline().startswith("version https://git-lfs"):
            raise SystemExit(f"{path.name} is a Git LFS pointer: run `git lfs pull`")
    return np.genfromtxt(path, delimiter=",", names=True)


@dataclasses.dataclass
class Bench:
    """The bench run per sample, in the model's units."""

    z_m: np.ndarray       # stroke = geometric penetration (m)
    delta_m: np.ndarray   # z - h1 of the cycle (m)
    F_n: np.ndarray       # cell force minus the cycle's baseline (N)
    mv: np.ndarray        # FSR V minus rest (mV)
    phase: np.ndarray
    cycle: np.ndarray
    h1_m: dict[int, float]
    h2_m: dict[int, float]


def read_bench(csv: Path, h1h2: Path) -> Bench:
    run, hh = load_csv(csv), load_csv(h1h2)
    z = run["z_mm"]
    phase = run["phase"].astype(int)
    cycle = run["cycle"].astype(int)
    h1 = {int(c): float(v) / 1e3 for c, v in zip(hh["cycle"], hh["h1_mm"], strict=True)}
    h2 = {int(c): float(v) / 1e3 for c, v in zip(hh["cycle"], hh["h2_mm"], strict=True)}
    F = np.full_like(z, np.nan)
    delta = np.full_like(z, np.nan)
    for k in h1:
        s = cycle == k
        # Baseline: the median load before touching (z < 0), the notebook's section 7.
        F[s] = run["F_N"][s] - np.median(run["F_N"][s & (phase == LOAD) & (z < 0.0)])
        delta[s] = z[s] * 1e-3 - h1[k]
    return Bench(z * 1e-3, delta, F, run["V_mV"] - V_REST_MV, phase, cycle, h1, h2)


def fit(b: Bench, origin_m: float, dead_m: float, jump_n: float) -> FSRModel:
    m = (b.cycle >= 1) & (b.cycle % 2 == 1) & (b.phase == LOAD)
    return fit_fsr_model(
        b.delta_m[m], b.F_n[m], b.mv[m],
        contact_origin_m=origin_m, dead_zone_m=dead_m, jump_force_n=jump_n,
    )


def mujoco_penetration(z_m: np.ndarray) -> np.ndarray:
    """Geometric penetration (m) of the sphere with the stroke z imposed."""
    import mujoco as mj

    from erp.sim.plant import sensor_layout

    model = mj.MjModel.from_xml_path(str(SILICONE_XML))
    data = mj.MjData(model)
    row = sensor_layout(model)["center_pos"]
    r = float(model.geom_size[model.geom("sphere").id][0])
    mj.mj_resetDataKeyframe(model, data, model.key("resting").id)
    q0 = float(data.qpos[0])
    p = np.empty_like(z_m)
    for i, zi in enumerate(z_m):
        data.qpos[0] = q0 - zi
        mj.mj_forward(model, data)
        p[i] = r - float(data.sensordata[row][2])
    return p


def report(
    name: str, model: FSRModel, b: Bench, p: np.ndarray, even: np.ndarray
) -> dict[str, float]:
    sim = model.millivolts(p)
    err = sim - b.mv
    out: dict[str, float] = {}
    phases = [(LOAD, "load"), (HOLD, "hold"), (UNLOAD, "unload"), (REST, "rest")]
    for f, label in phases:
        m = even & (b.phase == f)
        out[label] = float(np.sqrt(np.mean(err[m] ** 2)))
    # Before the bench turns on (z < h2 while loading): the bench reads ~0.
    pre = np.zeros_like(even)
    onsets = []
    for k in np.unique(b.cycle[even]):
        s = (b.cycle == k) & (b.phase == LOAD)
        pre |= s & (b.z_m < b.h2_m[int(k)])
        on = np.flatnonzero(s & (sim > 0.0))
        z_on = b.z_m[on[0]] if on.size else np.nan
        onsets.append(z_on - b.h2_m[int(k)])
    a = np.array(onsets) * 1e3
    out["pre_rms"] = float(np.sqrt(np.mean(err[pre] ** 2)))
    out["onset_mean_mm"] = float(np.nanmean(a))
    out["onset_std_mm"] = float(np.nanstd(a, ddof=1))
    out["onset_max_mm"] = float(np.nanmax(np.abs(a)))
    print(
        f"  {name:<22} rms mV: load {out['load']:6.1f}  hold {out['hold']:6.1f}  "
        f"unload {out['unload']:6.1f}  rest {out['rest']:5.1f}  "
        f"before-h2 {out['pre_rms']:6.1f}"
        f"   onset - h2: {out['onset_mean_mm']:+.3f} +- {out['onset_std_mm']:.3f} mm"
        f" (worst {out['onset_max_mm']:.3f})"
    )
    return out


def as_code(m: FSRModel) -> str:
    f = ", ".join(repr(float(x)) for x in m.force_table_n)
    v = ", ".join(repr(float(x)) for x in m.mv_table)
    return (
        "FSR402_SILICONE = FSRModel(\n"
        f"    contact_origin_m={m.contact_origin_m!r},\n"
        f"    dead_zone_m={m.dead_zone_m!r},\n"
        f"    jump_force_n={m.jump_force_n!r},\n"
        f"    gain_n={m.gain_n!r},\n"
        f"    exponent={m.exponent!r},\n"
        f"    force_table_n=np.array(({f})),\n"
        f"    mv_table=np.array(({v})),\n"
        ")"
    )


def plot(model: FSRModel, b: Bench, p: np.ndarray, even: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ld = even & (b.phase == LOAD)
    ax[0].plot(b.delta_m[ld] * 1e3, b.F_n[ld], ".", ms=2, alpha=0.3, label="bench (even, load)")
    d = np.linspace(-0.5, 2.0, 400) * 1e-3
    ax[0].plot(d * 1e3, model.force(d + model.contact_origin_m), "k", label="model")
    ax[0].set(xlabel="delta = z - h1 (mm)", ylabel="F (N)", title="Force vs indentation")
    ax[0].legend()
    ax[1].plot(b.F_n[ld], b.mv[ld], ".", ms=2, alpha=0.3)
    ax[1].plot(model.force_table_n, model.mv_table, "ko-", ms=3)
    ax[1].set(xlabel="F (N)", ylabel="V - 142 (mV)", title="V(F) table")
    k = int(np.unique(b.cycle[even])[0])
    s = b.cycle == k
    t = np.arange(np.count_nonzero(s)) / 50.0
    ax[2].plot(t, b.mv[s], label="bench")
    ax[2].plot(t, model.millivolts(p[s]), label="model in MuJoCo")
    ax[2].set(xlabel="t (s)", ylabel="V - 142 (mV)", title=f"Cycle {k}")
    ax[2].legend()
    fig.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--h1h2", type=Path, default=DEFAULT_H1H2)
    ap.add_argument("--origin", type=float, default=ORIGIN_MM,
                    help="h1, mm of geometric penetration")
    ap.add_argument("--dead-zone", type=float, default=DEAD_ZONE_MM, help="mm past h1")
    ap.add_argument("--jump", type=float, default=JUMP_N, help="N at turn-on")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)

    b = read_bench(a.csv, a.h1h2)
    origin, dead = a.origin / 1e3, a.dead_zone / 1e3
    model = fit(b, origin, dead, a.jump)
    print(
        f"Fit (odd cycles, load): exponent {model.exponent:.2f}, "
        f"gain {model.gain_n:.3f} N/mm^n, "
        f"threshold {model.threshold_m * 1e3:.3f} mm geometric"
    )

    even = (b.cycle >= 1) & (b.cycle % 2 == 0)
    ld = even & (b.phase == LOAD) & (b.delta_m >= dead)
    rms_F = np.sqrt(np.mean((model.force(b.delta_m[ld] + origin) - b.F_n[ld]) ** 2))
    print(f"F(delta) on the even cycles, load, past the threshold: rms {rms_F:.3f} N")

    p = np.full_like(b.z_m, np.nan)
    p[even] = mujoco_penetration(b.z_m[even])
    print(f"MuJoCo: max |p - z| = {np.nanmax(np.abs(p[even] - b.z_m[even])):.2e} m "
          "(the model's penetration IS the bench's stroke)")

    print("\nEven cycles in Silicone_fsr.xml, simulated FSR against the bench:")
    report("model", model, b, p, even)
    print("Falsifications (must come out worse):")
    report("geometric origin", dataclasses.replace(model, contact_origin_m=0.0), b, p, even)
    report("no dead zone", fit(b, origin, 0.0, 0.0), b, p, even)

    # Not a falsification: the cost of the jump decision. Rises continuously from
    # 0 mV at the threshold (the table starts at (0 N, 0 mV)).
    print("Comparison, not falsification:")
    cont = fit(b, origin, dead, 0.0)
    cont = dataclasses.replace(
        cont,
        force_table_n=np.r_[0.0, cont.force_table_n],
        mv_table=np.r_[0.0, cont.mv_table],
    )
    report("no jump (continuous)", cont, b, p, even)

    print("\nTo paste into software/src/erp/calibration/fsr.py:\n")
    print(as_code(model))
    same = all(
        np.array_equal(
            np.asarray(getattr(model, f.name)), np.asarray(getattr(FSR402_SILICONE, f.name))
        )
        for f in dataclasses.fields(FSRModel)
    )
    print(f"\nEqual to the package's FSR402_SILICONE: {'yes' if same else 'NO'}")

    if a.plot:
        plot(model, b, p, even)
    return 0


if __name__ == "__main__":
    sys.exit(main())

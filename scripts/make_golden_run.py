"""Freeze the blind EKF's reference run (ADR-0002, phase P0.5).

Reproduces the ESTIMATION HALF of `notebooks/mypalletizer260EKF.ipynb` against the
recorded log `data/raw/imu_trajectory_raw.csv` and saves what it produces to
`data/processed/golden_ekf_run.npz`. No hardware: the arm and the Teensy already
ran, and their output is committed.

Why it exists: refactors are checked against a frozen numeric output.
`software/tests/test_golden_run.py` imports `run_pipeline` from here, so one
implementation both generates and verifies, and the fixture cannot drift from
the code it defends. Since P8 this script is configuration and one call; every
piece of the estimation path lives in the package.

    python scripts/make_golden_run.py            # writes the .npz (deliberate act)
    python scripts/make_golden_run.py --check    # runs and compares, writes nothing
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from erp.analysis import consistency_report, estimate_lag, propagate_to_site
from erp.calibration import rest_bias
from erp.estimators import EKF
from erp.fusion import FilterRunner
from erp.io.paths import repo_root, resolve_repo_path
from erp.sensors import IMUDecoder, ReplaySensor
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q
from erp.sim.plant import blind_variant, load_model, warmup_to_rest
from erp.trajectory import sine_sweep

# --- configuration, identical to the notebook's ---------------------------

XML_RELATIVE_PATH = Path("mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml")
IMU_CSV_RELATIVE = Path("data/raw/imu_trajectory_raw.csv")
GOLDEN_RELATIVE = Path("data/processed/golden_ekf_run.npz")

PERIOD_S = 3                        # s per trajectory cycle
AMPLITUDES_DEG = (30.0, 10.0, 20.0)  # rot, link1, link2
WARMUP_STEPS = 100

IMU_KEYS = [
    "IMU_0.ax", "IMU_0.ay", "IMU_0.az",
    "IMU_1.ax", "IMU_1.ay", "IMU_1.az",
    "IMU_0.wx", "IMU_0.wy", "IMU_0.wz",
    "IMU_1.wx", "IMU_1.wy", "IMU_1.wz",
]

# Physical wiring: IMU_0 on link1, IMU_1 on link2. Fitted against a MuJoCo replay
# (48 signed permutations, both chip->link assignments), reproduced on two
# recordings: gyro rms 0.06-0.10 rad/s against 0.34 for the swapped wiring.
# Matches config/estimation.yaml; test_config.py asserts it.
IMU_LAYOUT = {
    "link1_acc":  ("IMU_0.ax", "IMU_0.ay", "IMU_0.az"),
    "link2_acc":  ("IMU_1.ax", "IMU_1.ay", "IMU_1.az"),
    "link1_gyro": ("IMU_0.wx", "IMU_0.wy", "IMU_0.wz"),
    "link2_gyro": ("IMU_1.wx", "IMU_1.wy", "IMU_1.wz"),
}
M_IMU0_LINK1 = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]   # Rz(-90)
M_IMU1_LINK2 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]   # Rz(+90)
IMU_AXIS_MAPS = {
    "link1_acc": M_IMU0_LINK1, "link1_gyro": M_IMU0_LINK1,
    "link2_acc": M_IMU1_LINK2, "link2_gyro": M_IMU1_LINK2,
}

SIG_ACC = 0.05          # m/s^2 per channel -- nominal until R is calibrated
SIG_GYRO = 0.005        # rad/s per channel -- nominal until R is calibrated
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) per step: DWNA at dt = 2 ms
SIG_ACT_BLIND = 5e-3    # rad per step: activation random walk
SIG_CM = 1e-4           # rad per step along the common mode (q_j, a_j)
REST_S = 0.4            # s: still window at the start of the log
REST_GYRO_MAX = 0.05    # rad/s: a gyro norm above this is NOT rest


# --- the run -----------------------------------------------------------------


def run_pipeline(
    root_dir: Path | None = None,
    *,
    layout: dict[str, tuple[str, ...]] | None = None,
    axis_maps: dict[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """The notebook's estimation half, end to end, without hardware.

    Deterministic: there is no RNG on this path (noise only appears in
    `SimSensor`, unused here -- the measurements are the recorded ones).

    `layout` / `axis_maps` exist to FALSIFY the fixture: the test re-runs this
    with the wiring swapped and requires that it does NOT reproduce the frozen
    run. A fixture insensitive to the wiring defends nothing.

    -> dict with the arrays the fixture freezes and the summary scalars.
    """
    layout = IMU_LAYOUT if layout is None else layout
    axis_maps = IMU_AXIS_MAPS if axis_maps is None else axis_maps
    root = repo_root() if root_dir is None else Path(root_dir)
    model_path = (root / XML_RELATIVE_PATH).resolve()
    csv_path = (root / IMU_CSV_RELATIVE).resolve()
    for p in (model_path, csv_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}")

    # -- 1. plant and trajectory (cells 1, 3, 4) ----------------------------
    model, data = load_model(model_path)
    dt = model.opt.timestep

    # The trajectory comes from the package so the notebook and this script
    # cannot disagree about it: this script REGENERATES `sensor_log_sim`, from
    # which `lag_imu` is computed, and `--check` would pass either way.
    t, q_target, _ = sine_sweep(AMPLITUDES_DEG, PERIOD_S, dt)
    n_samples = len(t)

    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[:3] = q_target[0]
    for _ in range(WARMUP_STEPS):
        mj.mj_step(model, data)
    data.time = 0.0
    sensor_log_sim = np.empty((n_samples, model.nsensordata), dtype=np.float64)
    for i in range(n_samples):
        data.ctrl[:3] = q_target[i]
        mj.mj_step(model, data)
        # sensordata is read AFTER the step: mj_step computes the sensors on the
        # state BEFORE integrating, so this row is the instant i*dt.
        sensor_log_sim[i] = data.sensordata

    # -- 2. IMU configuration (cell 9) ---------------------------------------
    imu_decoder = IMUDecoder(IMU_KEYS, layout, axis_maps)
    imu_rows = rows_of(model, *layout)
    imu_R = make_R(model, SIG_ACC, SIG_GYRO)[np.ix_(imu_rows, imu_rows)]

    # -- 3. the recorded log, decoded with TODAY's configuration -------------
    replay = ReplaySensor.from_legacy_imu_csv(csv_path, imu_decoder, rows=imu_rows,
                                              R=imu_R, name="imu")
    ms = replay.drain()
    if not ms:
        raise RuntimeError(f"{csv_path.name} has no samples")
    imu_t = np.array([m.timestamp for m in ms])
    imu_z = np.stack([m.z for m in ms])

    # -- 4. arm lag, over the 6 gyro channels (cell 16) ---------------------
    # Gyro columns come from `rows_of`, NOT a hand-written slice: a sensor added
    # above them in the XML shifts every row, and a slice keeps returning
    # numbers, from the wrong sensor (ADR-0002 3.6).
    col = {name: imu_decoder.indices_of([name]) for name in layout}
    gyro_sim = sensor_log_sim[:, rows_of(model, "link1_gyro", "link2_gyro")]
    gyro_real = imu_z[:, np.r_[col["link1_gyro"], col["link2_gyro"]]]
    lag_imu = estimate_lag(t, gyro_sim, imu_t, gyro_real)
    if not np.isfinite(lag_imu):
        lag_imu = 0.0

    # -- 5. blind model, rest state and bias (cells 18, 19) ------------------
    model_blind, data_blind = blind_variant(model_path)
    assert model_blind.nsensordata == model.nsensordata, "the <sensor> block must be the same"
    ef_rows = rows_of(model_blind, "effector_pos")

    x_rest = np.r_[warmup_to_rest(model, data, q_target[0]), q_target[0]]
    h_rest = h_dyn(x_rest, np.zeros(model_blind.nu), model_blind, data_blind)[imu_rows]

    # An invalid calibration is fatal HERE: carrying on would subtract a zero
    # bias, which looks exactly like success. The 0.4 s window at ~20 Hz holds
    # 8 samples, below `calibration_from_samples`' live default of 20.
    #
    # `expected_rest=h_rest` applies to ALL channels, gyro included. The gyro
    # channels of `h_rest` are up to 2.4e-4 rad/s, not zero: residual velocity
    # from `warmup_to_rest`, a MODEL artifact folded into the SENSOR bias.
    # Expecting zero is better physics and moves the frozen run by 4.7% of
    # `sig_gyro` on two channels, so it is not done here.
    cal = rest_bias(
        imu_t, imu_z,
        expected_rest=h_rest,
        gyro_idx=imu_decoder.indices_of(["link1_gyro", "link2_gyro"]),
        acc_idx=imu_decoder.indices_of(["link1_acc", "link2_acc"]),
        rest_s=REST_S,
        max_gyro_norm=REST_GYRO_MAX,
    )
    if not cal.valid:
        raise ValueError(cal.note)
    imu_bias = cal.bias

    # The bias goes in THROUGH THE DECODER and the log is decoded again, rather
    # than subtracted afterwards: the same mechanism `apply_calibration` uses on
    # the live sensor (`IMUDecoder.apply` does `raw @ axis_map - b`), so offline
    # and live do one thing. This is why the log is saved RAW.
    imu_decoder.b = imu_bias
    ms = ReplaySensor.from_legacy_imu_csv(csv_path, imu_decoder, rows=imu_rows,
                                          R=imu_R, name="imu").drain()

    # The calibrated `R` (`cal.R`) is UNUSED on purpose. Over these 8 still
    # samples it is 3-8x tighter than nominal, because it is the noise floor AT
    # REST: it says nothing about motion or model error. Adopting it would make
    # an already over-confident filter (NIS 29 against a target of 12) worse.
    # `test_calibration.py` measures it.

    # -- 6. the filter (cell 19) ---------------------------------------------
    R_full = make_R(model_blind, SIG_ACC, SIG_GYRO)
    Q_blind = make_Q(model_blind, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
    P0 = np.diag([np.deg2rad(1.0) ** 2] * 4
                 + [np.deg2rad(5.0) ** 2] * 4
                 + [np.deg2rad(0.5) ** 2] * 3)

    # The EKF holds a `DiscreteDynamics`, not an MjModel; `MujocoDynamics`
    # satisfies it with physics.
    dyn = MujocoDynamics(model_blind, data_blind)
    ekf = EKF(x_rest, P0, Q_blind, R_full, dyn)

    # The runner passes each `Measurement`'s own `R` into the update. Today it
    # equals the block of `R_full`, which is why the frozen run does not move.
    runner = FilterRunner(ekf, t0=0.0)
    t_start = time.perf_counter()
    hist = runner.run(ms)
    T_ekf, XH_ekf, PP_ekf, NIS_ekf = hist.t, hist.x, hist.P, hist.nis
    # The recorded log is ordered and at 50 ms (~25 steps between samples):
    # nothing can arrive late. If this fires, the log is no longer what the
    # fixture froze and the numbers below are not comparable.
    if hist.discarded:
        raise RuntimeError(f"{hist.discarded} measurements discarded as late")
    p_ef, C_ef = propagate_to_site(XH_ekf, PP_ekf, model_blind, data_blind, ef_rows)
    sig_ef = np.sqrt(np.einsum("nii->ni", C_ef))      # (N, 3) m, 1 sigma per world axis
    wall_s = time.perf_counter() - t_start

    moving = imu_t >= REST_S
    out: dict[str, Any] = {
        "T_ekf": T_ekf,
        "XH_ekf": XH_ekf,
        "NIS_ekf": NIS_ekf,
        "p_ef": p_ef,
        "sig_ef": sig_ef,
        "imu_bias": imu_bias,
        "x_rest": x_rest,
        "lag_imu": np.float64(lag_imu),
        "nis_median_moving": np.float64(np.median(NIS_ekf[moving])),
        "nis_mean_moving": np.float64(NIS_ekf[moving].mean()),
        "sig_ef_median_mm": np.median(sig_ef, axis=0) * 1e3,
        "n_measurements": np.int64(len(imu_t)),
        "n_steps": np.int64(len(T_ekf)),
        # Shape of the blind model (na = 3, nx = 11, the plant's nsensordata):
        # if it changes, nothing above is comparable.
        "na_blind": np.int64(model_blind.na),
        "nx_blind": np.int64(2 * model_blind.nv + model_blind.na),
        "nsensordata": np.int64(model_blind.nsensordata),
    }
    if verbose:
        print(f"blind EKF: {len(imu_t)} measurements, {len(T_ekf)} steps over "
              f"{T_ekf[-1]:.2f} s, ran in {wall_s:.1f} s")
        print("rest bias subtracted:", np.round(imu_bias, 3))
        print(f"arm lag vs MuJoCo (gyro): {lag_imu * 1e3:.0f} ms")
        print(f"NIS while moving ({moving.sum()} samples, target {len(imu_rows)}): "
              f"mean {out['nis_mean_moving']:.1f}, median {out['nis_median_moving']:.1f}")
        # Consistency over the SAME window. warmup_fraction=0.0 because `moving`
        # already cut the initial rest. No state truth (this is the real arm),
        # so NEES is None rather than a misleading zero.
        print(consistency_report(NIS_ekf[moving], nz=len(imu_rows),
                                 warmup_fraction=0.0).summary())
        print("effector sigma [mm] x/y/z, median:",
              np.round(out["sig_ef_median_mm"], 1))
        print("final joints [deg] (rot, link1, link2):",
              np.round(np.rad2deg(XH_ekf[-1, :3]), 2))
    return out


def _metadata() -> dict[str, Any]:
    return {
        "meta_mujoco": mj.__version__,
        "meta_numpy": np.__version__,
        "meta_python": platform.python_version(),
        "meta_platform": platform.platform(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="run and compare against the existing .npz, without writing")
    ap.add_argument("--rtol", type=float, default=1e-12)
    args = ap.parse_args(argv)

    root = repo_root()
    out_path = resolve_repo_path(GOLDEN_RELATIVE, must_exist=False)
    result = run_pipeline(root, verbose=True)

    if args.check:
        if not out_path.is_file():
            print(f"\n{out_path} does not exist; run without --check to create it", file=sys.stderr)
            return 1
        ref = np.load(out_path)
        bad = []
        for key in sorted(k for k in result if not k.startswith("meta_")):
            if key not in ref.files:
                bad.append(f"{key}: not in the fixture")
                continue
            a, b = np.asarray(result[key]), np.asarray(ref[key])
            if a.shape != b.shape:
                bad.append(f"{key}: shape {a.shape} vs {b.shape}")
            elif not np.allclose(a, b, rtol=args.rtol, atol=0.0):
                d = np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))
                bad.append(f"{key}: max rtol {d:.3e} > {args.rtol:.0e}")
        if bad:
            print("\nDIFFERENCES against the fixture:", file=sys.stderr)
            for line in bad:
                print("  " + line, file=sys.stderr)
            return 1
        print(f"\nOK: reproduces {out_path.name} at rtol={args.rtol:.0e}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **result, **_metadata())
    size_kb = out_path.stat().st_size / 1024
    print(f"\nwrote {out_path.relative_to(root)} ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

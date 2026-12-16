"""Three-way demo: plant truth, noisy virtual sensor, EKF estimate.

ADR-0002 phase P8's acceptance artifact, and what to run to *see* the filter work.

    python scripts/demo_three_way.py                 # headless, writes the figures
    python scripts/demo_three_way.py --live          # also opens the MuJoCo viewer
    python scripts/demo_three_way.py --degrade swap  # the same run, broken on purpose

WHAT IT SHOWS, AND WHAT IT DOES NOT. The three signals share units and are not
interchangeable:

  truth      the UNEDITED plant model, integrated under the command. Exists only
             in simulation; it is not the model the filter runs on.
  measured   `SimSensor` over that recorded output, with noise drawn from
             N(0, R) and released at ~20 Hz with latency.
  estimated  `h(x_hat)` of the blind EKF, which runs on `blind_variant` and never
             sees the command.

The uncomfortable part, which the script also prints: the virtual sensor draws
its noise from THE SAME `R` the filter is given, and the plant IS the model, so
the filter gets exactly the world it assumes. Measured here: NIS median ~9.6
against a target of 12. On the real arm the same filter gives a median of 29.
That gap is the demo's honest content.

So this is a PLUMBING check (timestamps, row indices, axis maps, the loop), not
evidence that the estimator is good. The evidence is NEES and NIS, computed by
`erp.analysis.consistency_report`, never how well one line follows another.

`--degrade` exists so the demo CAN fail. The live loop has no tests on purpose
(it needs a screen and blocks); the arithmetic under it is covered by
`test_viz.py` and `test_analysis.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from erp.analysis import consistency_report, propagate_to_site
from erp.core.clock import RateLoop, WallClock
from erp.core.types import Measurement
from erp.estimators import EKF
from erp.fusion import FilterRunner
from erp.io.config import build_decoder, load_config
from erp.io.paths import resolve_repo_path
from erp.sensors import SimSensor
from erp.sensors.base import shared_rows_R
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q, state_dim
from erp.sim.plant import blind_variant, load_model, warmup_to_rest

XML_RELATIVE = Path("mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml")
FIGURE_DIR = Path("data/processed/figures")

# Identical to `make_golden_run.py`'s: the demo must be comparable with the frozen
# run, and two sets of constants would be two experiments.
PERIOD_S = 3
AMPLITUDES_DEG = (30.0, 10.0, 20.0)
WARMUP_STEPS = 100
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) per step: DWNA at dt = 2 ms
SIG_ACT_BLIND = 5e-3    # rad per step: activation random walk
SIG_CM = 1e-4           # rad per step along the common mode
IMU_RATE_HZ = 20.0
IMU_LATENCY_S = 0.005

DEGRADATIONS = ("none", "swap", "zeros", "overconfident")


def build_truth(xml_path: Path) -> dict[str, Any]:
    """Integrate the UNEDITED plant under the command and record what it reads.

    The plant, not `blind_variant`: the unedited model GENERATES truth and is
    never the one the filter runs on (`test_plant.py` asserts the plant fails
    the filter's `na == 3` contract).

    -> dict with t (s), sensordata (N, nsensordata), q_target (N, 3) rad and the
       plant model for the viewer.
    """
    from erp.trajectory import sine_sweep

    model, data = load_model(xml_path)
    dt = float(model.opt.timestep)
    t, q_target, _ = sine_sweep(AMPLITUDES_DEG, PERIOD_S, dt)

    data.ctrl[:3] = q_target[0]
    for _ in range(WARMUP_STEPS):
        mj.mj_step(model, data)

    n = len(t)
    sensordata = np.empty((n, model.nsensordata), dtype=np.float64)
    qpos = np.empty((n, model.nq), dtype=np.float64)
    for i in range(n):
        data.ctrl[:3] = q_target[i]
        mj.mj_step(model, data)
        # sensordata is read AFTER the step, as in the frozen run.
        sensordata[i] = data.sensordata
        qpos[i] = data.qpos
    return {"t": t, "sensordata": sensordata, "qpos": qpos, "q_target": q_target,
            "model": model, "dt": dt}


def run_estimator(truth: dict[str, Any], xml_path: Path, degrade: str) -> dict[str, Any]:
    """Run the blind EKF over a `SimSensor` built from the truth."""
    cfg = load_config()
    decoder = build_decoder(cfg.imu)
    model_b, data_b = blind_variant(xml_path)
    nx = state_dim(model_b)

    # The rows are ALWAYS the right ones. A permutation applied to both sides
    # (truth and measurement) is consistent and breaks nothing.
    imu_rows = rows_of(model_b, *cfg.imu.layout)
    ef_rows = rows_of(model_b, "effector_pos")

    sensordata = truth["sensordata"]
    if degrade == "swap":
        # The wiring the fit rejects: link2's reading delivered in link1's slot.
        # `rows` still says link1, so the filter compares its prediction for one
        # link against the other's accelerometer. No shape or unit changes: the
        # silent failure mode of ADR-0002 3.3.
        sensordata = np.array(truth["sensordata"], copy=True)
        for a, b in (("link1_acc", "link2_acc"), ("link1_gyro", "link2_gyro")):
            ra, rb = rows_of(model_b, a), rows_of(model_b, b)
            sensordata[:, ra] = truth["sensordata"][:, rb]
            sensordata[:, rb] = truth["sensordata"][:, ra]

    R = make_R(model_b, cfg.imu.sig_acc, cfg.imu.sig_gyro)[np.ix_(imu_rows, imu_rows)]

    sensor = SimSensor(
        truth["t"], sensordata, rows=imu_rows, R=R,
        rate_hz=IMU_RATE_HZ, latency_s=IMU_LATENCY_S, seed=0,
    )
    ms = sensor.drain()
    if degrade == "overconfident":
        # The filter's R travels in the measurement, not the EKF constructor's:
        # `FilterRunner.ingest` passes `m.R` to `update`, so degrading `EKF.R`
        # would do nothing. The noise was drawn with the honest R; here it is
        # only declared 100x smaller, a filter that thinks it is 10x more precise.
        rows_ro, R_small = shared_rows_R(imu_rows, R / 100.0)
        ms = [Measurement(m.z, m.timestamp, rows_ro, R_small, m.source) for m in ms]

    q0 = truth["q_target"][0]
    x_raw = np.zeros(nx)
    x_raw[: model_b.nv] = data_b.qpos[: model_b.nv]     # keyframe `home`, no warmup
    x_warm = np.r_[warmup_to_rest(model_b, data_b, q0), q0]
    x0 = x_raw if degrade == "zeros" else x_warm

    # STATIC bias of a bad start, in sigmas of the worst channel. Measured here:
    # h(x_warm)[link2_acc_x] = 9.810 m/s^2 against 4.144 from the keyframe,
    # 5.7 m/s^2 over a sigma of 0.05 -> ~113 sigma.
    u0 = np.zeros(model_b.nu)
    dh = np.abs(h_dyn(x_raw, u0, model_b, data_b)[imu_rows]
                - h_dyn(x_warm, u0, model_b, data_b)[imu_rows])
    rest_bias_sigmas = float((dh / np.sqrt(np.diag(R))).max())

    Q = make_Q(model_b, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
    P0 = np.diag([np.deg2rad(1.0) ** 2] * nx)
    ekf = EKF(x0.copy(), P0, Q, R, MujocoDynamics(model_b, data_b))

    runner = FilterRunner(ekf, t0=0.0)
    hist = runner.run(ms)
    p_est, C_est = propagate_to_site(hist.x, hist.P, model_b, data_b, ef_rows)

    # Effector truth: the plant publishes it as a `framepos` sensor, so it comes
    # from the same log without recomputing kinematics.
    ef_rows_plant = rows_of(truth["model"], "effector_pos")
    p_true_full = truth["sensordata"][:, ef_rows_plant]
    p_true = np.asarray([
        p_true_full[min(round(tk / truth["dt"]), len(p_true_full) - 1)] for tk in hist.t
    ])

    return {
        "hist": hist, "imu_rows": imu_rows, "decoder": decoder,
        "t_meas": np.asarray([m.timestamp for m in ms]),
        "y_meas": np.asarray([m.z for m in ms]),
        "p_est": p_est, "C_est": C_est, "p_true": p_true,
        "model_b": model_b, "data_b": data_b, "nz": len(imu_rows), "discarded": hist.discarded,
        "rest_bias_sigmas": rest_bias_sigmas,
    }


def _figures(truth: dict[str, Any], est: dict[str, Any], out_dir: Path, degrade: str) -> None:
    from erp.viz.figures import effector_band, sensor_compare, three_way

    out_dir.mkdir(parents=True, exist_ok=True)
    hist = est["hist"]
    rows = est["imu_rows"]
    t_meas, y_meas = est["t_meas"], est["y_meas"]

    # Two channels, one of each kind (accelerometer, gyro). Twelve would not be
    # readable and the question is the same.
    channels = [0, 6]
    labels = [f"{n}_{a}" for n, a in (("link1_acc", "x"), ("link1_gyro", "x"))]
    idx = np.clip((hist.t / truth["dt"]).round().astype(int), 0, len(truth["t"]) - 1)
    y_truth = truth["sensordata"][np.ix_(idx, rows)][:, channels]

    from erp.sim.mujoco import h_dyn
    u = np.zeros(est["model_b"].nu)
    y_est = np.asarray([
        h_dyn(x, u, est["model_b"], est["data_b"])[rows][channels] for x in hist.x
    ])

    suffix = "" if degrade == "none" else f"_{degrade}"
    three_way(
        hist.t, y_truth, t_meas, y_meas[:, channels], hist.t, y_est,
        labels=labels, ylabel="m/s^2 and rad/s, site frame",
        title=f"plant vs simulated IMU vs blind EKF ({degrade})",
    ).savefig(out_dir / f"three_way{suffix}.png")

    sensor_compare(
        hist.t_update, hist.nis, nis_target=float(est["nz"]),
        title=f"NIS per applied measurement ({degrade})",
    ).savefig(out_dir / f"sensor_compare{suffix}.png")

    effector_band(
        hist.t, est["p_est"], est["C_est"], p_true=est["p_true"],
        title=f"end-effector, +-2 sigma ({degrade})",
    ).savefig(out_dir / f"effector_band{suffix}.png")
    print(f"figures in {out_dir}")


def _live(truth: dict[str, Any], est: dict[str, Any]) -> None:
    """MuJoCo viewer with the arm moving, paced by a `RateLoop`.

    `RateLoop`, not a cumulative `sleep(1/rate)`: over 76 ticks at 25 Hz the
    cumulative loop ends 65.4 ms late with a monotonically growing error, against
    0.0 ms with absolute deadlines.
    """
    import mujoco.viewer

    model, dt = truth["model"], truth["dt"]
    data = mj.MjData(model)
    n = len(truth["t"])
    stride = max(1, round((1.0 / 60.0) / dt))   # ~60 fps, not one frame per step
    print("viewer open: close it to finish")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for tick in RateLoop(WallClock(), 60.0, count=n // stride):
            if not viewer.is_running():
                break
            i = min(tick.i * stride, n - 1)
            data.qpos[:] = truth["qpos"][i]
            mj.mj_forward(model, data)
            viewer.sync()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--degrade", choices=DEGRADATIONS, default="none",
                    help="break the run on purpose, so the demo can fail")
    ap.add_argument("--out", type=Path, default=None, help="figure directory")
    ap.add_argument("--no-figures", action="store_true", help="report only")
    args = ap.parse_args(argv)

    xml_path = resolve_repo_path(*XML_RELATIVE.parts)
    truth = build_truth(xml_path)
    est = run_estimator(truth, xml_path, args.degrade)
    hist = est["hist"]

    kw: dict[str, Any] = {
        "nz": est["nz"], "p_true": est["p_true"],
        "p_est": est["p_est"], "C_site": est["C_est"],
    }
    rep = consistency_report(np.asarray(hist.nis), warmup_fraction=0.5, **kw)
    rep_all = consistency_report(np.asarray(hist.nis), warmup_fraction=0.0, **kw)
    print(f"\n=== three-way demo (degrade = {args.degrade}) ===")
    print(f"{len(hist.t)} steps, {len(hist.nis)} updates, "
          f"{est['discarded']} discarded")
    print("\n-- second half (the standard verdict) --")
    print(rep.summary())
    # The full window too: dropping the first half drops P0's transient ON
    # PURPOSE, and a badly initialised start LIVES in that transient.
    print("\n-- full window --")
    print(rep_all.summary())
    print(
        f"\nstatic bias of starting from the keyframe instead of the servoed equilibrium:"
        f" {est['rest_bias_sigmas']:.0f} sigma on the worst channel.\n"
        "Precisely: that bias does NOT survive the run. The tendon equality returns\n"
        "the state to equilibrium in ~2 physics steps, before the first measurement\n"
        "arrives (5 ms latency = 2.5 steps), so `--degrade zeros` leaves the NIS\n"
        "intact. It is a bias of h(x0), not a degraded run. The toggles that DO\n"
        "degrade are swap and overconfident."
    )
    print(
        "\nWhat it means: the virtual sensor draws its noise from the SAME R the\n"
        "filter is given and the plant IS the model, so this checks the plumbing\n"
        "(timestamps, rows, axes, loop), not the estimator's quality. On the real\n"
        "arm the same filter gives NIS median 29 against the target 12.\n"
        "To see the demo fail: --degrade swap | overconfident."
    )

    if not args.no_figures:
        _figures(truth, est, args.out or resolve_repo_path(*FIGURE_DIR.parts,
                                                           must_exist=False), args.degrade)
    if args.live:
        _live(truth, est)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

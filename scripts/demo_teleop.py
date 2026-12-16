"""Interactive demo: drive the plant from the keyboard and watch the blind EKF follow.

    python scripts/demo_teleop.py
    python scripts/demo_teleop.py --degrade swap          # the ghost detaches
    python scripts/demo_teleop.py --degrade overconfident
    python scripts/demo_teleop.py --no-plots --no-panel   # 3D scene only
    python scripts/demo_teleop.py --prop box              # a box to bump into
    python scripts/demo_teleop.py --prop stair            # a three-step staircase
    python scripts/demo_teleop.py --prop fsr              # FSR tip + contact window
    python scripts/demo_teleop.py --prop fsr_stairs       # the same, with the real stairs
    python scripts/demo_teleop.py --prop fsr --no-fsr     # falsification: map without FSR

    python scripts/demo_teleop.py --no-save               # do not record the session
    python scripts/demo_teleop.py --replay data/sessions/teleop-sim/<date>
    python scripts/demo_teleop.py --replay <dir> --headless   # bit-for-bit comparison

EVERY SESSION IS RECORDED in ``data/sessions/teleop-sim/<date>/`` (see
``teleop_log.py``). The demo is deterministic, so the recorded setpoint is enough
to redo the whole session: ``--replay`` reruns it in the window, and with
``--headless`` compares the estimate tick by tick and reports the first
difference. Measured: a 241-tick session replays EXACTLY; with ``SIG_ACT_BLIND``
changed it diverges at tick 0.

THE FSR (``--prop fsr``, ``fsr_stairs``). The ``fsr_force`` row (the dome's
``<touch>``, N) travels in the SAME sample as the IMUs, through ``LiveSimSensor``
and ``FilterRunner``, and ``EKFFSR.update`` diverts it to
``update_contact(F > 1 N)``: ON puts the dome on the surface, OFF pulls out an
estimate left inside. Shown: a fourth plot window (FSR force; signed dome-solid
distance, plant vs estimate, each correction marked), the ghost's dome painted
(green ON, orange OFF, red inside with no correction) and the state in the
scene corner.

ONE WINDOW (``teleop_window.py``): 3D scene, plots and panel. The scene is
rendered off-screen with ``mujoco.Renderer``.

FINE CONTROL:
  - keys 1..5: five levels, from 0.6 rad/s to 0.01 rad/s, and M for step mode
    (one fixed step per key press, 5 to 0.1 degrees by level);
  - joint keys move WHILE held, anywhere in the window. The control panel
    (``build_panel``) adds -/+ buttons and an exact angle (0.1 degree);
  - the ramp: keys and panel move a TARGET, and the setpoint moves towards it at
    most SLEW_RAD_S (``erp.trajectory.slew_limit``), so a typed angle or ``O``
    (home) is never a step.

THE THESIS. The EKF is blind to the setpoint **by construction**: ``EKF`` has no
place for a ``u``, and a test asserts it by signature. It estimates the three
servo activations from two noisy IMUs and nothing else. When you move a joint
the ghost lags and then catches up: the filter *inferring* a command it never
received.

THE THREE SIGNALS (same magnitude, not interchangeable):

  truth      the UNEDITED plant model, integrated under your setpoint. Exists only
             in simulation; not the model the filter runs on.
  measured   ``LiveSimSensor`` sampling that plant at ~20 Hz, N(0, R) noise and
             transport latency.
  estimate   ``h(x_hat)`` of the blind EKF, running on ``blind_variant``.

THE CAVEAT (also printed on exit): the virtual sensor draws its noise from the
SAME ``R`` given to the filter, and the plant IS the model. On the real arm the
same filter gives median NIS 29 against ~9.6 here. This checks PLUMBING
(timestamps, row indices, axis maps, loop), not estimator quality.
``--degrade`` exists so the demo CAN fail.

THE LOOP HAS NO TESTS (it needs a screen). The arithmetic below it is covered:
``test_live_sensor.py``, ``test_viz_live.py`` (ring buffer, ghost geoms incl. the
``dataid`` trap), ``test_sensor_contract.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from erp.analysis import consistency_report
from erp.estimators import EKF, EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import build_decoder, load_config
from erp.io.paths import repo_root, resolve_repo_path
from erp.sensors import LiveSimSensor
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoContactGeometry, MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q, state_dim
from erp.sim.plant import blind_variant, load_model, warmup_to_rest
from erp.trajectory import slew_limit

# The bare arm. ALWAYS the FILTER's model, whatever prop the plant carries.
XML_RELATIVE = Path("mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml")

# `--prop` -> PLANT model. `<include>` is static, so "one prop at a time" is "one
# file per prop"; the wrappers are the arm plus an <include>.
#
# THE FILTER DOES NOT SEE THEM, which is why they exist: `Teleop` compiles
# `blind_variant` from XML_RELATIVE, never from the wrapper, so a bump reaches the
# filter as UNMODELLED DYNAMICS and NIS jumps. Verified that a wrapper moves
# nothing the script indexes (nsensordata 15, the same 12 IMU rows, ctrlrange,
# the meshes' geom_dataid): prop geoms are appended at the END.
PROP_MODELS = {
    "none": XML_RELATIVE,
    "box": XML_RELATIVE.with_name("MyPalletizer260_box.xml"),
    "stair": XML_RELATIVE.with_name("MyPalletizer260_stair.xml"),
    # The two REAL bench staircases, measured (prop_real_stairs.xml).
    "stairs": XML_RELATIVE.with_name("MyPalletizer260_stairs.xml"),
    # The arm with the FSR adapter (dome + <touch> fsr_force), no props.
    "fsr": XML_RELATIVE.with_name("MyPalletizer260_fsr.xml"),
    # The adapter + the real bench staircases.
    "fsr_stairs": XML_RELATIVE.with_name("MyPalletizer260_fsr_stairs.xml"),
}
# Plants with the FSR. With them the FILTER runs on the arm WITH the adapter (it
# is massless: `test_plant.py` checks step by step that its dynamics equal the
# bare arm's) because only that model has the `fsr_force` row, and the solids MAP
# is the plant itself. See `build_teleop`.
FSR_PROPS = ("fsr", "fsr_stairs")

# The FSR as a contact reading (`erp.estimators.EKFFSR`). ON = force above this.
# Measured in the plant: 0 N 16 mm above the floor and 24-32 N resting, so 1 N
# separates cleanly. `scripts/measure_penetration.py` reads these same values.
FSR_THRESHOLD_N = 1.0
# How far the dome sinks resting, with the `tool` contact class
# (mechanical/mujoco_assets/contact.xml): median 0.44 mm on the floor and 0.32 mm
# on the stairs (scripts/sweep_contact.py).
PEN_ON_M = 0.0004
# Noise of the VIRTUAL FSR, N. Nominal, not measured. Small on purpose: with a 1 N
# threshold, 0.2 N puts a free reading (0 N) 5 sigma from ON. 0.5 N would give a
# false ON in ~2% of samples, each pulling the free estimate onto the surface.
SIG_FSR_N = 0.2
# How long the ghost's dome stays painted after a correction, s.
FLASH_S = 0.3

# Identical to `make_golden_run.py` and `demo_three_way.py`: the three runs must
# be comparable.
WARMUP_STEPS = 100
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) per step: DWNA at dt = 2 ms
SIG_ACT_BLIND = 5e-3/3    # rad per step: activation random walk
SIG_CM = 1e-4           # rad per step along the common mode
IMU_RATE_HZ = 20.0
IMU_LATENCY_S = 0.005
# Joint stops in the FILTER's model: off since 2026-12-14 (see `build_teleop`).
# Recorded in each session's meta.json, so replaying an older session warns.
FILTER_LIMITS = False

RENDER_HZ = 60.0        # the Qt tick; ~8 physics steps per tick at dt = 2 ms
PLOT_HZ = 30.0          # redraw every other tick
DEGRADATIONS = ("none", "swap", "overconfident", "zeros")

# Fine-control levels, keys 1..5: (jog speed in rad/s, step in degrees).
LEVELS = (
    (0.6, 5.0),
    (0.3, 2.0),
    (0.1, 0.5),
    (0.03, 0.2),
    (0.01, 0.1),
)
# Speed limit of the SETPOINT, not the target: it turns a typed angle into a
# ramp. 1 rad/s is below the ~2 rad/s where the servos saturate (which looks like
# a filter problem without being one) and above level 1, so jogging is not delayed.
SLEW_RAD_S = 1.0

# Keys -> (actuator index, sign), as ord(UPPERCASE): both GLFW's and `Qt.Key_*`
# code for letters and digits. The map avoids MuJoCo's passive-viewer render-flag
# shortcuts (W/S/R/G/K/L), which could not be undone from Python, in case the
# viewer is ever used again.
KEYMAP = {
    ord("Q"): (0, +1.0), ord("A"): (0, -1.0),
    ord("E"): (1, +1.0), ord("D"): (1, -1.0),
    ord("U"): (2, +1.0), ord("J"): (2, -1.0),
}
KEY_GHOST = ord("P")
KEY_HOME = ord("O")
KEY_STOP = ord("X")
KEY_STEP_MODE = ord("M")
KEYS_LEVEL = {ord(str(i + 1)): i for i in range(len(LEVELS))}
HELP = """
  Q / A   rot_servo    +/-        P     ghost on/off
  E / D   link1_servo  +/-        O     back to home
  U / J   link2_servo  +/-        X     stop moving
  1 .. 5  level (1 fast, 5 fine)  M     step mode on/off
                                  ESC   quit (or close the window)

  ONE WINDOW: 3D scene in the centre, plots on the right, panel below. Plots and
  panel can be moved, tabbed or floated; the "View" menu shows them again. Joint
  keys move WHILE held and stop on release or when the window loses focus. In
  step mode (M) each key press moves one fixed step. The panel's -/+ buttons do
  the same, and the slider or number box sets an exact angle (degrees, 0.1
  resolution); the setpoint ramps towards it at most 1 rad/s.

  CAMERA: left button rotates, right translates, wheel zooms; Shift switches
  axis. Double click resets the camera.

  The 4th joint (`act`) is tendon-coupled, range [0, 0]: it follows, it is not
  commanded.
"""


class SimClock:
    """The simulation clock, as a ``Clock``. Not a wall clock.

    Giving the runner THIS clock releases a held sample when SIMULATION time
    reaches it; a wall clock would release samples at the wrong moment whenever
    the demo runs slower or faster than real time.
    """

    def __init__(self, owner: Teleop) -> None:
        self._owner = owner

    def now(self) -> float:
        return self._owner.t

    def sleep_until(self, t: float) -> None:
        """No-op: the physics loop advances time, not this clock."""


class Teleop:
    """State of an interactive session. One tick = several physics steps.

    ``self.t`` advances ``dt`` per physics step and is the ONLY time base: the
    sensor stamps with it, the filter advances with it and latency is released
    with it. Mixing it with ``perf_counter()`` would shift every sample by the
    (constant, silent) difference between the two bases.
    """

    def __init__(
        self, xml_path: Path, degrade: str, blind_xml: Path | None = None,
        floor_collides: bool = False, geometry_xml: Path | None = None,
        pen_on: float = 0.0, fsr: bool = False, threshold_n: float = FSR_THRESHOLD_N,
        filter_limits: bool = True,
    ) -> None:
        """``fsr``: the ``fsr_force`` row goes into the sensor and on to
        ``EKFFSR.update``. Needs ``geometry_xml`` and a blind model with that row
        (the arm with the adapter). With ``geometry_xml`` and ``fsr=False`` the
        filter has a map but no FSR: the ``--no-fsr`` falsification.

        ``filter_limits``: whether the FILTER's model has joint stops (see
        ``blind_variant(joint_limits=)``). The demo passes ``False``; the default
        ``True`` keeps ``measure_penetration.py`` measuring what it measured."""
        self.degrade = degrade
        self.pen_on = float(pen_on)
        if fsr and geometry_xml is None:
            raise ValueError("fsr=True needs geometry_xml (the solids map)")
        cfg = load_config()
        build_decoder(cfg.imu)      # validate the config wiring before starting

        # TWO FILES. `xml_path` is the PLANT and may carry a prop; `blind_xml` is
        # the FILTER's model and is always the bare arm. Compiling the blind
        # model from the wrapper would put the prop inside the filter, and a
        # bump would stop being unmodelled dynamics while the demo kept running.
        self.model, self.data = load_model(xml_path)
        self.dt = float(self.model.opt.timestep)
        # `floor_collides`: whether the FILTER's floor is solid. Off by default
        # (touching the floor is unmodelled dynamics, like a prop);
        # `scripts/measure_penetration.py` turns it on for the A/B comparison.
        self.model_b, self.data_b = blind_variant(
            blind_xml or xml_path, floor_collides=floor_collides,
            joint_limits=filter_limits,
        )
        self.nx = state_dim(self.model_b)

        self.imu_rows = rows_of(self.model_b, *cfg.imu.layout)
        self.imu_rows_plant = rows_of(self.model, *cfg.imu.layout)
        # Acceleration columns within the 12-vector, found by NAME: they depend
        # on the config's `layout` order, and a different order would plot the
        # gyro in m/s^2 without any error.
        self.acc_cols = np.array([
            int(np.flatnonzero(self.imu_rows == r)[0])
            for name in ("link1_acc", "link2_acc")
            for r in rows_of(self.model_b, name)
        ])
        R_full = make_R(self.model_b, cfg.imu.sig_acc, cfg.imu.sig_gyro)
        self.R = R_full[np.ix_(self.imu_rows, self.imu_rows)]

        # Initial setpoint: the `home` keyframe (act = 1.5693, not 1.57, so the
        # tendon equality holds exactly).
        self.ctrl = np.asarray(self.data.ctrl[:3], dtype=np.float64).copy()
        self.ctrl_range = np.asarray(self.model.actuator_ctrlrange, dtype=np.float64)
        self.q0 = self.ctrl.copy()
        for _ in range(WARMUP_STEPS):
            self.data.ctrl[:3] = self.ctrl
            mj.mj_step(self.model, self.data)

        # `swap`: link2's reading delivered in link1's slot, with `rows` still
        # saying link1. Nothing changes shape or units: the silent failure mode.
        # One side only: swapping both sides is consistent and degrades nothing.
        self.swap_pairs: list[tuple[Any, Any]] = []
        if degrade == "swap":
            self.swap_pairs = [
                (rows_of(self.model, a), rows_of(self.model, b))
                for a, b in (("link1_acc", "link2_acc"), ("link1_gyro", "link2_gyro"))
            ]

        R_declared = self.R / 100.0 if degrade == "overconfident" else self.R
        self.t = 0.0

        # THE FSR IS ONE MORE ROW OF THE SAME SAMPLE, at the end, so the 12 IMU
        # values stay at positions 0-11 of `m.z`. The row index is the blind
        # model's and must equal the plant's (the sensor reads the PLANT's
        # sensordata with the FILTER's indices; `fsr_force` is row 15 in both).
        self.fsr_row: int | None = None
        sensor_rows, sensor_R = self.imu_rows, R_declared
        if fsr:
            row_b, row_p = rows_of(self.model_b, "fsr_force"), rows_of(self.model, "fsr_force")
            if not np.array_equal(row_b, row_p):
                raise SystemExit(
                    f"fsr_force is row {row_b} in the filter and {row_p} in the plant"
                )
            self.fsr_row = int(row_b[0])
            self.fsr_row_plant = int(row_p[0])
            sensor_rows = np.r_[self.imu_rows, self.fsr_row]
            n = self.imu_rows.size
            sensor_R = np.zeros((n + 1, n + 1))
            sensor_R[:n, :n] = R_declared
            sensor_R[n, n] = SIG_FSR_N**2
        self.sensor = LiveSimSensor(
            rows=sensor_rows, R=sensor_R, rate_hz=IMU_RATE_HZ,
            latency_s=IMU_LATENCY_S, seed=0, clock=lambda: self.t, keep_truth=False,
        )

        # `zeros`: start from the keyframe instead of the servoed equilibrium. A
        # 113-sigma bias in h(x0) that does NOT survive: the tendon restores the
        # state in ~2 steps, before the first measurement at 5 ms.
        x_raw = np.zeros(self.nx)
        x_raw[: self.model_b.nv] = self.data_b.qpos[: self.model_b.nv]
        x_warm = np.r_[warmup_to_rest(self.model_b, self.data_b, self.q0), self.q0]
        x0 = x_raw if degrade == "zeros" else x_warm

        Q = make_Q(self.model_b, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
        P0 = np.diag([np.deg2rad(1.0) ** 2] * self.nx)
        dyn = MujocoDynamics(self.model_b, self.data_b)
        # `geometry_xml`: the solids MAP for the FSR, the PLANT's XML loaded
        # separately. The filter's dynamics stay contact-free.
        self.geo: MujocoContactGeometry | None = None
        if geometry_xml is None:
            self.ekf: EKF = EKF(x0.copy(), P0, Q, R_declared, dyn)
        else:
            map_model, map_data = load_model(geometry_xml)
            self.geo = MujocoContactGeometry(map_model, map_data, nx=self.nx)
            self.ekf = EKFFSR(x0.copy(), P0, Q, R_declared, dyn, self.geo, pen_on=pen_on,
                              fsr_row=self.fsr_row, threshold_n=threshold_n)
        # `buffer_horizon` = the sensor latency, NOT 0.0. With horizon 0,
        # `advance_to_safe(t)` IS `advance_to(t)`: the filter runs ahead and
        # every sample arrives 5 ms in its past and is discarded (measured: 0 of
        # 60 updates applied, no error, viewer and plots running). The `clock`
        # is mandatory with a horizon > 0, or each sample waits for its successor.
        #
        # And the horizon is rounded UP to whole physics steps: `_step_of` uses
        # `round`, 5 ms is 2.5 steps of 2 ms, so the watermark always lands on a
        # rounding tie and Python rounds ties to even. Measured with 5 ms: 41 of
        # 58 discarded, NIS median 6242 against 12.
        horizon = np.ceil(IMU_LATENCY_S / self.dt) * self.dt
        self.runner = FilterRunner(
            self.ekf, t0=0.0, buffer_horizon=float(horizon),
            clock=SimClock(self), record=False,
        )
        # EVERY update is taken from the EKF itself, not from `runner.ingest`,
        # which returns only the LAST one released per call (measured: the filter
        # applied 576, the demo counted 529). `EKFFSR.update` calls
        # `super().update`, so each one passes here ONCE.
        # (filter step, z[rows], innovation, NIS), drained in `step`.
        self._applied: list[tuple[int, Any, Any, float]] = []
        original_update = self.ekf.update

        def recorded_update(z: Any, rows: Any, R: Any = None) -> tuple[Any, float]:
            y, nis = original_update(z, rows, R)
            self._applied.append((self.runner.steps, np.asarray(z)[rows].copy(),
                                  np.asarray(y).copy(), float(nis)))
            return y, nis

        self.ekf.update = recorded_update  # type: ignore[method-assign]

        # TARGET and SETPOINT differ: keys and panel move `target`; the servos get
        # `ctrl`, which moves towards `target` at most SLEW_RAD_S.
        self.target = self.ctrl.copy()
        self.level = 0                  # index into LEVELS; 0 is key 1
        self.step_mode = False
        self.held: dict[int, float] = {}
        self.show_ghost = True
        self.nis: list[float] = []
        self.applied = 0
        # Updates applied in the LAST tick, for the plots: (sample time, z, NIS).
        self.updates: list[tuple[float, Any, float]] = []
        # The same with everything, for `teleop_log`: (step, time, z, y, NIS).
        self.tick_updates: list[tuple[int, float, Any, Any, float]] = []

        # Contact state of the LAST tick (map only). Distances in m, negative inside.
        self.fsr_measured: list[tuple[float, float]] = []        # (time, N)
        self.corrections: list[tuple[float, bool, float]] = []   # (t, ON?, d before)
        self.plant_force = float("nan")
        self.fsr_last = float("nan")
        self.d_plant = float("nan")
        self.d_est = float("nan")
        self.n_on = 0
        self.n_off = 0
        self.t_last: tuple[float, bool] | None = None      # for the flash

    # -- keyboard -----------------------------------------------------------

    def on_key(self, code: int) -> None:
        """A NON-joint key (level, M, X, P, O), or a joint key arriving without a
        release. Codes as ord(UPPERCASE). The window sends joint keys through
        ``press``/``release``; the latching branch below is for callers without
        release events.
        """
        if code in KEYMAP:
            idx, sign = KEYMAP[code]
            if self.step_mode:
                self.nudge(idx, sign)
            else:
                self.held[idx] = sign
        elif code in KEYS_LEVEL:
            self.level = KEYS_LEVEL[code]
        elif code == KEY_STEP_MODE:
            self.step_mode = not self.step_mode
            # A latched joint would keep running with no key to stop it in step mode.
            self.held.clear()
        elif code == KEY_STOP:
            self.stop()
        elif code == KEY_GHOST:
            self.show_ghost = not self.show_ghost
        elif code == KEY_HOME:
            self.home()

    # -- target -------------------------------------------------------------

    @property
    def jog_rad_s(self) -> float:
        return LEVELS[self.level][0]

    @property
    def step_deg(self) -> float:
        return LEVELS[self.level][1]

    def set_target(self, idx: int, value_rad: float) -> None:
        """Absolute target of a joint (rad), clipped to ``ctrlrange``.

        Not a symmetric +-limit: this arm's ranges are asymmetric (rot +-2.79,
        link1 0..1.57, link2 -1.6055..1.04).
        """
        lo, hi = self.ctrl_range[idx]
        self.target[idx] = float(np.clip(value_rad, lo, hi))

    def nudge(self, idx: int, sign: float) -> None:
        """One step of ``step_deg`` degrees on the target."""
        self.set_target(idx, self.target[idx] + sign * np.deg2rad(self.step_deg))

    def stop(self) -> None:
        """Stop WHERE THE SETPOINT IS, not where the target was heading."""
        self.held.clear()
        self.target[:] = self.ctrl

    def home(self) -> None:
        """Back to home, AS A RAMP. Also stops held keys, or it would leave again."""
        self.held.clear()
        self.target[:] = self.q0

    def jog(self) -> None:
        """One control tick: move the target with the active keys, and the setpoint
        towards the target at most SLEW_RAD_S. ``held`` is emptied by ``release``,
        loss of focus, KEY_STOP or the ``ctrlrange`` limit, not here."""
        tick_s = 1.0 / RENDER_HZ
        for idx, sign in self.held.items():
            self.set_target(idx, self.target[idx] + sign * self.jog_rad_s * tick_s)
        self.ctrl[:] = slew_limit(self.ctrl, self.target, SLEW_RAD_S * tick_s)

    # -- one tick -----------------------------------------------------------

    def step(self, n_steps: int) -> tuple[Any, Any]:
        """Advance ``n_steps`` of physics, sample, filter. -> (reading, h(x_hat))."""
        self.updates = []
        for _ in range(n_steps):
            self.data.ctrl[:3] = self.ctrl
            mj.mj_step(self.model, self.data)
            self.t += self.dt

            reading = np.asarray(self.data.sensordata, dtype=np.float64).copy()
            if self.swap_pairs:
                for ra, rb in self.swap_pairs:
                    reading[ra], reading[rb] = (
                        np.array(reading[rb]), np.array(reading[ra]),
                    )
            self.sensor.poll(self.t, reading)

        # Drain and filter ONCE per tick, not per physics step: per step,
        # `advance_to_safe` would push the filter to `t - horizon` exactly at the
        # sample the sensor is about to release, beating its own measurement.
        # Order matters too: ingest first (each `_apply` advances to ITS
        # timestamp), then catch up to the present.
        self.fsr_measured = []
        for m in self.sensor.drain():
            if self.fsr_row is not None:
                self.fsr_measured.append((float(m.timestamp), float(m.z[-1])))
                self.fsr_last = float(m.z[-1])
            # The return value is NOT used: see `recorded_update`.
            self.runner.ingest(m)
        # `advance_to_safe`, not `advance_to(now)`: the sensor stamps the SAMPLE
        # instant and delivers it later.
        self.runner.advance_to_safe(self.t)
        # Stamped with the filter STEP it was applied at, which is the sample's.
        self.tick_updates = [
            (step, self.runner.t0 + step * self.dt, z, y, nis)
            for step, z, y, nis in self._applied
        ]
        self._applied.clear()
        for _, t_m, z, _, nis in self.tick_updates:
            self.nis.append(nis)
            self.applied += 1
            self.updates.append((t_m, z, nis))
        if self.geo is not None:
            self._contact()

        y_plant = np.asarray(self.data.sensordata, dtype=np.float64)[self.imu_rows_plant]
        u0 = np.zeros(self.model_b.nu)
        y_est = h_dyn(self.ekf.x, u0, self.model_b, self.data_b)[self.imu_rows]
        return y_plant, y_est

    def _contact(self) -> None:
        """Fill the tick's contact state: plant force and d, estimate d, and the
        corrections ``EKFFSR`` applied.

        ``d`` comes from the SAME ``ContactGeometry`` the filter uses, for the
        truth with the plant's ``qpos`` in ``x[:nv]``. A correction is stamped
        with its step (``Contact.step``), not the tick.
        """
        assert self.geo is not None
        nv = int(self.model_b.nv)
        x_plant = np.zeros(self.nx)
        x_plant[:nv] = np.asarray(self.data.qpos[:nv], dtype=np.float64)
        self.d_plant = self.geo.distance(x_plant)[0]
        self.d_est = self.geo.distance(self.ekf.x)[0]
        if self.fsr_row is not None:
            self.plant_force = float(self.data.sensordata[self.fsr_row_plant])
        self.corrections = []
        if isinstance(self.ekf, EKFFSR):
            for c in self.ekf.take_contacts():
                if c.innovation is None:
                    continue          # OFF with the estimate outside: nothing changed
                t_c = self.runner.t0 + c.step * self.dt
                self.corrections.append((t_c, c.in_contact, c.d_before))
                self.n_on += c.in_contact
                self.n_off += not c.in_contact
                self.t_last = (t_c, c.in_contact)

    @property
    def q_true(self) -> Any:
        return np.asarray(self.data.qpos[:3], dtype=np.float64)

    @property
    def q_est(self) -> Any:
        return np.asarray(self.ekf.x[:3], dtype=np.float64)

    def ghost_data(self) -> Any:
        """Put x_hat in an MjData and run mj_forward, to draw the ghost."""
        self.data_b.qpos[: self.model_b.nv] = self.ekf.x[: self.model_b.nv]
        self.data_b.qvel[: self.model_b.nv] = self.ekf.x[self.model_b.nv : 2 * self.model_b.nv]
        if self.model_b.na:
            self.data_b.act[:] = self.ekf.x[2 * self.model_b.nv :]
        mj.mj_forward(self.model_b, self.data_b)
        return self.data_b


def _check_ghost_starts_on_the_arm(teleop: Teleop, tol: float = 1e-5) -> float:
    """Check that plant and ghost start in the SAME pose. -> error in m.

    Measured: 8.1e-08 m (both start from the same servoed equilibrium). It
    compares POSES, not meshes: a wrong ``dataid`` leaves poses intact, and
    ``test_viz_live.py`` covers that against ``mjv_updateScene``.

    BODIES are matched by NAME, not geoms by index: the FSR model inserts
    ``fsr_cyl``/``fsr_tip`` INSIDE ``act`` and shifts later ids (index matching
    reported 0.2 m of "error" with identical poses). Plant-only bodies (props,
    ``fsr``) have no counterpart and are skipped.
    """
    db = teleop.ghost_data()
    mb, mp = teleop.model_b, teleop.model
    pairs = [
        (mj.mj_name2id(mp, mj.mjtObj.mjOBJ_BODY, name), i)
        for i in range(1, int(mb.nbody))
        if (name := mj.mj_id2name(mb, mj.mjtObj.mjOBJ_BODY, i))
    ]
    missing = [i for p, i in pairs if p < 0]
    if missing:
        raise SystemExit(f"ghost bodies without a plant counterpart: {missing}")
    ip, ib = (np.array(c) for c in zip(*pairs, strict=True))
    err = float(np.abs(np.asarray(teleop.data.xpos)[ip] - np.asarray(db.xpos)[ib]).max())
    if err > tol:
        raise SystemExit(
            f"plant and ghost start in different poses: {err:.3e} m"
            f" > {tol:.1e}. The EKF's initial state no longer matches the plant's."
        )
    return err


JOINT_NAMES = ("rot", "link1", "link2")


def mode_text(teleop: Teleop) -> str:
    speed, step = LEVELS[teleop.level]
    mode = "step" if teleop.step_mode else "continuous"
    return (f"level {teleop.level + 1}/{len(LEVELS)}: {speed:g} rad/s, "
            f"step {step:g} deg  |  {mode} mode (M)")


def contact_text(teleop: Any, threshold: float = FSR_THRESHOLD_N, unit: str = "N") -> str:
    """FSR state for the scene corner. Distances in mm, < 0 inside.

    ``threshold`` and ``unit`` are the reading's: N in simulation (the
    ``<touch>``), mV above rest with the real FSR (``demo_teleop_real.py``)."""
    if teleop.fsr_row is None:
        fsr = "FSR   no reading (--no-fsr): nothing corrects"
    elif np.isnan(teleop.fsr_last):
        fsr = "FSR   waiting for the first sample"
    else:
        on = "ON " if teleop.fsr_last > threshold else "OFF"
        fsr = f"FSR   {teleop.fsr_last:5.1f} {unit}  {on}  (threshold {threshold:g} {unit})"
    return "\n".join([
        fsr,
        f"d plant     {1e3 * teleop.d_plant:+6.1f} mm",
        f"d estimate  {1e3 * teleop.d_est:+6.1f} mm",
        f"corrections  ON {teleop.n_on}   OFF {teleop.n_off}",
    ])


def paint_dome(scn: Any, teleop: Any) -> None:
    """Paint the GHOST's dome by what the FSR did. Call after ``draw_ghost``.

    A slightly larger coloured sphere over the dome: green for a recent ON
    correction, orange for an OFF that pulled it out (both for ``FLASH_S``), red
    if the estimate is INSIDE a solid with nothing correcting it. Nothing if it is
    outside and quiet. Same colours as the contact window's markers.
    """
    from erp.viz.live import CONTACT_OFF, CONTACT_ON

    g = mj.mj_name2id(teleop.model_b, mj.mjtObj.mjOBJ_GEOM, "fsr_tip")
    if g < 0 or scn.ngeom >= scn.maxgeom:
        return
    recent = teleop.t_last is not None and teleop.t - teleop.t_last[0] < FLASH_S
    if recent:
        assert teleop.t_last is not None
        rgb = np.array(CONTACT_ON if teleop.t_last[1] else CONTACT_OFF) / 255.0
        rgba = np.r_[rgb, 0.85]
    elif teleop.d_est < 0.0:
        rgba = np.array([0.90, 0.10, 0.10, 0.75])
    else:
        return
    db = teleop.data_b          # `ghost_data()` already ran mj_forward with x_hat
    r = 1.06 * float(teleop.model_b.geom_size[g][0])
    mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([r, 0.0, 0.0]), np.asarray(db.geom_xpos[g], dtype=np.float64),
                    np.asarray(db.geom_xmat[g], dtype=np.float64),
                    rgba.astype(np.float32))
    scn.ngeom += 1


def press(teleop: Any, j: int, sign: float) -> None:
    """Joint key or button PRESSED: one step in step mode, otherwise the joint
    keeps moving until ``release``. Used by the window and the panel."""
    if teleop.step_mode:
        teleop.nudge(j, sign)
    else:
        teleop.held[j] = sign


def release(teleop: Any, j: int, sign: float) -> None:
    """Joint key or button RELEASED. Stops only if it is still THIS direction:
    the opposite key may have taken over meanwhile."""
    if teleop.held.get(j) == sign:
        del teleop.held[j]


def open_window(teleop: Any, *, title: str, plots: Any, panel: Any) -> Any:
    """The single window (``teleop_window.TeleopWindow``): scene, plots and panel.

    Shared by both demos. ``teleop`` is a ``Teleop`` or a ``TeleopReal``; it
    uses ``model``/``data`` (the PLANT, drawn solid), ``held``, ``step_mode``,
    ``nudge`` and ``on_key``.
    """
    from teleop_window import SceneView, TeleopWindow

    view = SceneView(teleop.model, teleop.data)
    window = TeleopWindow(
        view,
        title=title,
        keymap=KEYMAP,
        others=(KEY_STEP_MODE, KEY_STOP, KEY_HOME, KEY_GHOST),
        digits=tuple(KEYS_LEVEL),
        press=lambda j, s: press(teleop, j, s),
        release=lambda j, s: release(teleop, j, s),
        release_all=teleop.held.clear,
        on_key=teleop.on_key,
        plots=() if plots is None else plots.windows,
        panel=panel,
    )
    window.resize(1600, 950)
    window.showMaximized()
    return window


def build_panel(teleop: Teleop) -> Any:
    """The fine-control panel: one row per joint, in DEGREES.

    Per row: - button, slider (0.1 degree resolution), number box, + button, and
    the target / setpoint / plant / estimate readout. Slider and box set the
    TARGET; the setpoint ramps towards it (SLEW_RAD_S). The -/+ buttons move
    the joint WHILE held. Returned UNSHOWN: ``open_window`` docks it.

    Lives in the script, not ``erp.viz``: it subclasses Qt, which ``erp.viz.live``
    avoids on purpose for strict mypy. It touches only ``teleop.target``,
    ``held``, ``level`` and ``step_mode``: NEVER ``qpos`` (that breaks the tendon
    equality, 345 m/s^2 on ``link2_acc_x``), and never the EKF.
    """
    from pyqtgraph.Qt import QtCore, QtWidgets

    Qt = QtCore.Qt

    class Panel(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("fine control -- plant setpoint")
            self._syncing = False
            lay = QtWidgets.QVBoxLayout(self)

            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("level"))
            self.level_box = QtWidgets.QComboBox()
            for i, (speed, step) in enumerate(LEVELS):
                self.level_box.addItem(f"{i + 1}: {speed:g} rad/s, step {step:g} deg")
            self.level_box.currentIndexChanged.connect(self._on_level)
            top.addWidget(self.level_box)
            self.step_box = QtWidgets.QCheckBox("step mode (M)")
            self.step_box.toggled.connect(self._on_step_mode)
            top.addWidget(self.step_box)
            top.addStretch(1)
            lay.addLayout(top)

            grid = QtWidgets.QGridLayout()
            self.sliders: list[Any] = []
            self.spins: list[Any] = []
            self.readouts: list[Any] = []
            for j, name in enumerate(JOINT_NAMES):
                lo, hi = np.rad2deg(teleop.ctrl_range[j])
                minus = QtWidgets.QPushButton("-")
                plus = QtWidgets.QPushButton("+")
                slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
                slider.setRange(int(np.ceil(lo * 10)), int(np.floor(hi * 10)))
                slider.setMinimumWidth(260)
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(float(lo), float(hi))
                spin.setDecimals(1)
                spin.setSingleStep(0.1)
                spin.setSuffix(" deg")
                spin.setKeyboardTracking(False)   # apply on Enter, not per digit
                readout = QtWidgets.QLabel()
                readout.setMinimumWidth(330)
                # No keyboard focus except the box, so letters are not swallowed.
                for w in (minus, plus, slider):
                    w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                minus.pressed.connect(lambda j=j: self._press(j, -1.0))
                minus.released.connect(lambda j=j: self._release(j, -1.0))
                plus.pressed.connect(lambda j=j: self._press(j, +1.0))
                plus.released.connect(lambda j=j: self._release(j, +1.0))
                slider.valueChanged.connect(lambda v, j=j: self._set_deg(j, v / 10.0))
                spin.valueChanged.connect(lambda v, j=j: self._set_deg(j, v))
                spin.editingFinished.connect(self.setFocus)

                grid.addWidget(QtWidgets.QLabel(f"<b>{name}</b>"), j, 0)
                grid.addWidget(minus, j, 1)
                grid.addWidget(slider, j, 2)
                grid.addWidget(spin, j, 3)
                grid.addWidget(plus, j, 4)
                grid.addWidget(readout, j, 5)
                self.sliders.append(slider)
                self.spins.append(spin)
                self.readouts.append(readout)
            lay.addLayout(grid)

            bottom = QtWidgets.QHBoxLayout()
            for text, fn in (("home (O)", teleop.home), ("stop (X)", teleop.stop)):
                b = QtWidgets.QPushButton(text)
                b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                b.clicked.connect(fn)
                bottom.addWidget(b)
            bottom.addStretch(1)
            lay.addLayout(bottom)
            lay.addWidget(QtWidgets.QLabel(
                "Anywhere in the window: Q/A, E/D, U/J move WHILE held. "
                "1..5 level, M step mode, X stop, O home, P ghost, ESC quit."
            ))
            self.refresh()

        # -- input ---------------------------------------------------------

        def _press(self, j: int, sign: float) -> None:
            press(teleop, j, sign)

        def _release(self, j: int, sign: float) -> None:
            release(teleop, j, sign)

        def _set_deg(self, j: int, deg: float) -> None:
            if self._syncing:
                return
            teleop.held.pop(j, None)
            teleop.set_target(j, float(np.deg2rad(deg)))

        def _on_level(self, i: int) -> None:
            if not self._syncing:
                teleop.level = int(i)

        def _on_step_mode(self, on: bool) -> None:
            if not self._syncing and bool(on) != teleop.step_mode:
                teleop.on_key(KEY_STEP_MODE)

        # -- output --------------------------------------------------------

        def refresh(self) -> None:
            """Readouts and controls in sync with ``teleop``, once per tick. A
            control in use (slider held, box focused) is not overwritten;
            ``_syncing`` stops our own writes from being taken as commands."""
            self._syncing = True
            try:
                if self.level_box.currentIndex() != teleop.level:
                    self.level_box.setCurrentIndex(teleop.level)
                if self.step_box.isChecked() != teleop.step_mode:
                    self.step_box.setChecked(teleop.step_mode)
                q_p = np.rad2deg(teleop.q_true)
                q_e = np.rad2deg(teleop.q_est)
                for j in range(len(JOINT_NAMES)):
                    tgt = float(np.rad2deg(teleop.target[j]))
                    if not self.sliders[j].isSliderDown():
                        self.sliders[j].setValue(round(tgt * 10))
                    if not self.spins[j].hasFocus():
                        self.spins[j].setValue(tgt)
                    self.readouts[j].setText(
                        f"target {tgt:7.1f}  setpoint "
                        f"{np.rad2deg(teleop.ctrl[j]):7.1f}  plant {q_p[j]:7.1f}  "
                        f"estimate {q_e[j]:7.1f}"
                    )
            finally:
                self._syncing = False

    return Panel()


def run(teleop: Teleop, with_plots: bool, with_panel: bool = True,
        log: Any = None, script: Any = None) -> None:
    """The loop. Qt owns the main loop; everything lives in ONE window.

    ``log``: a ``teleop_log.SessionLog`` recording each tick.
    ``script``: (ticks, 3) recorded setpoints, rad. With a script the keyboard
    does NOT move the joints and the window closes at the end (``--replay``).
    """
    import time
    import traceback

    from pyqtgraph.Qt import QtCore, QtWidgets

    from erp.viz.ghost import draw_ghost

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    plots = None
    if with_plots:
        from erp.viz.live import LivePlots

        # link1 and link2 acceleration (x, y, z), plant joints over NIS, and with
        # a solids map a contact window (FSR force over signed dome distance,
        # truth vs estimate, corrections marked). Fixed y axes (see
        # `erp.viz.live`): with autoscale, 0.05 m/s^2 of rest noise fills the plot.
        plots = LivePlots(
            links=["link1", "link2"],
            joint_labels=["rot", "link1", "link2"],
            nis_target=float(teleop.imu_rows.size),
            title=f"blind EKF vs plant (degrade = {teleop.degrade})",
            contact=None if teleop.geo is None else (FSR_THRESHOLD_N, teleop.pen_on),
            show=False,
        )

    panel = build_panel(teleop) if with_panel else None

    n_steps = max(1, round((1.0 / RENDER_HZ) / teleop.dt))
    acc = teleop.acc_cols
    state: dict[str, Any] = {"frame": 0}
    err0 = _check_ghost_starts_on_the_arm(teleop)
    print(f"ghost on the plant at start: {err0:.1e} m apart")
    print(HELP)

    window = open_window(
        teleop, title=f"teleop -- blind EKF vs plant (degrade = {teleop.degrade})",
        plots=plots, panel=panel,
    )
    view = window.view

    def ghost(scn: Any) -> None:
        # On the PLANT's scene, already built by `update_scene`: `append`.
        if teleop.show_ghost:
            draw_ghost(scn, teleop.model_b, teleop.ghost_data(), append=True)
            if teleop.geo is not None:
                paint_dome(scn, teleop)

    def tick() -> None:
        # Qt does NOT let an exception escape the tick (it prints and goes on),
        # so it is recorded here, with its traceback, first.
        t_start = time.perf_counter()
        try:
            _tick()
        except Exception:
            if log is not None:
                log.error(traceback.format_exc())
            raise
        if log is not None and not window.closed:
            log.tick(teleop, 1e3 * (time.perf_counter() - t_start))

    def _tick() -> None:
        if window.closed:
            app.quit()
            return
        if script is None:
            teleop.jog()
        elif state["frame"] < len(script):
            # The RECORDED setpoint, bit for bit. `target` follows only so the
            # panel shows it.
            teleop.ctrl[:] = script[state["frame"]]
            teleop.target[:] = teleop.ctrl
        else:
            print(f"end of script: {len(script)} ticks replayed")
            window.close()
            return
        y_plant, y_est = teleop.step(n_steps)

        view.texts["bottom_left"] = mode_text(teleop)
        if teleop.geo is not None and state["frame"] % max(1, round(RENDER_HZ / PLOT_HZ)) == 0:
            view.texts["top_right"] = contact_text(teleop)
        view.render(ghost)
        if panel is not None:
            panel.refresh()

        if plots is not None:
            plots.push_plant(teleop.t, y_plant[acc], teleop.q_true)
            plots.push_estimate(teleop.t, y_est[acc], teleop.q_est)
            # Stamped at the SAMPLE instant, not arrival.
            for t_m, z, nis in teleop.updates:
                plots.push_measurement(t_m, z[acc])
                plots.push_nis(t_m, nis)
            if plots.contact is not None:
                plots.contact.push_state(teleop.t, teleop.plant_force,
                                         teleop.d_plant, teleop.d_est)
                for t_m, f in teleop.fsr_measured:
                    plots.contact.push_measurement(t_m, f)
                for t_c, on, d in teleop.corrections:
                    plots.contact.push_correction(t_c, on, d)
        state["frame"] += 1
        if plots is not None and state["frame"] % max(1, round(RENDER_HZ / PLOT_HZ)) == 0:
            plots.redraw()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(int(1000.0 / RENDER_HZ))
    app.exec() if hasattr(app, "exec") else app.exec_()
    timer.stop()

    # Plots and panel live INSIDE the window: closing it closes them.
    if not window.closed:
        window.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--degrade", choices=DEGRADATIONS, default="none",
                    help="break the run on purpose, so the demo can fail")
    ap.add_argument("--no-plots", action="store_true", help="without the live plots")
    ap.add_argument("--no-panel", action="store_true", help="without the fine-control panel")
    ap.add_argument("--prop", choices=tuple(PROP_MODELS), default="none",
                    help="object to bump into. ONE AT A TIME: they are separate files")
    ap.add_argument("--no-fsr", action="store_true",
                    help=f"with --prop {'/'.join(FSR_PROPS)}: the filter has the map but"
                         " NOT the FSR. The falsification: the estimate enters the solid"
                         " and nothing pulls it out")
    ap.add_argument("--no-save", action="store_true",
                    help="do not record the session (by default it goes to"
                         " data/sessions/teleop-sim/<date>/, see teleop_log.py)")
    ap.add_argument("--replay", type=Path, default=None, metavar="DIR",
                    help="redo a recorded session with its own setpoints; degrade,"
                         " prop and FSR come from its meta.json")
    ap.add_argument("--headless", action="store_true",
                    help="with --replay: no window; compare the estimate tick by tick"
                         " against the recording")
    args = ap.parse_args(argv)
    if args.headless and args.replay is None:
        ap.error("--headless only makes sense with --replay")

    script = None
    if args.replay is not None:
        from teleop_log import load

        meta, recorded = load(args.replay)
        for k in ("degrade", "prop", "no_fsr"):
            setattr(args, k, meta["args"][k])
        _warn_differences(meta)
        script = recorded["ctrl"]
        print(f"replaying {args.replay}: {len(script)} ticks, degrade = {args.degrade},"
              f" prop = {args.prop}{', no FSR' if args.no_fsr else ''}")

    with_fsr = args.prop in FSR_PROPS
    if args.no_fsr and not with_fsr:
        ap.error(f"--no-fsr only makes sense with --prop {' / '.join(FSR_PROPS)}")
    teleop = build_teleop(args.degrade, args.prop, args.no_fsr)

    if args.replay is not None and args.headless:
        return _replay_headless(teleop, recorded)

    log = None
    if script is None and not args.no_save:
        from teleop_log import SessionLog

        log = SessionLog(
            repo_root(), teleop,
            args={"degrade": args.degrade, "prop": args.prop, "no_fsr": args.no_fsr},
            constants=constants_of(teleop),
            argv=sys.argv if argv is None else ["demo_teleop.py", *argv],
        )
        print(f"recording the session in {log.dir}")
    reason = "window closed"
    try:
        run(teleop, with_plots=not args.no_plots, with_panel=not args.no_panel,
            log=log, script=script)
    except BaseException as e:
        reason = f"exception: {e!r}"
        raise
    finally:
        if log is not None:
            print(f"session saved in {log.close(teleop, reason)}")
    _summary(teleop, args)
    return 0


def constants_of(teleop: Teleop) -> dict[str, Any]:
    """Everything that changes the run and is not a setpoint. Goes to meta.json."""
    return {
        "dt": teleop.dt,
        "steps_per_tick": max(1, round((1.0 / RENDER_HZ) / teleop.dt)),
        **_constants(),
        "sensor_seed": 0,
    }


def _warn_differences(meta: dict[str, Any]) -> None:
    """Warn BEFORE replaying if constants or code are no longer the session's.
    Does not stop: replaying with a fix in place is the point, and then the
    estimate MUST diverge from the recording."""
    old = meta["constants"]
    for k, v in _constants().items():
        if k not in old:
            print(f"  NOTE: {k} = {v} now; the session predates this constant")
        elif old[k] != v:
            print(f"  NOTE: {k} = {v} now, {old[k]} in the session")
    git = meta.get("git", {})
    from teleop_log import git_info

    now = git_info(repo_root())
    if git.get("commit") != now.get("commit") or git.get("diff_sha256") != now.get("diff_sha256"):
        print(f"  NOTE: the code is not the session's (commit {str(git.get('commit'))[:7]}"
              f" -> {str(now.get('commit'))[:7]}, or the uncommitted diff changed)."
              " A divergence may be that.")


def _constants() -> dict[str, Any]:
    return {
        "RENDER_HZ": RENDER_HZ, "IMU_RATE_HZ": IMU_RATE_HZ, "IMU_LATENCY_S": IMU_LATENCY_S,
        "SIG_ALPHA": SIG_ALPHA, "SIG_ACT_BLIND": SIG_ACT_BLIND, "SIG_CM": SIG_CM,
        "WARMUP_STEPS": WARMUP_STEPS, "SLEW_RAD_S": SLEW_RAD_S, "PEN_ON_M": PEN_ON_M,
        "FSR_THRESHOLD_N": FSR_THRESHOLD_N, "SIG_FSR_N": SIG_FSR_N,
        "FILTER_LIMITS": FILTER_LIMITS,
    }


def _replay_headless(teleop: Teleop, recorded: dict[str, Any]) -> int:
    """Redo the session without a window and compare the estimate tick by tick.

    Bit for bit, no tolerance: with the same code the run is deterministic, so ANY
    difference is a code or constant change, or a loop that stopped being
    deterministic. -> 0 if it reproduced exactly, 1 otherwise.
    """
    n_steps = max(1, round((1.0 / RENDER_HZ) / teleop.dt))
    ctrl, x_rec, applied_rec = recorded["ctrl"], recorded["x"], recorded["applied"]
    first: int | None = None
    worst = 0.0
    for k, c in enumerate(ctrl):
        teleop.ctrl[:] = c
        teleop.target[:] = c
        teleop.step(n_steps)
        dx = float(np.abs(np.asarray(teleop.ekf.x) - x_rec[k]).max())
        worst = max(worst, dx)
        if first is None and (dx > 0.0 or teleop.applied != applied_rec[k]):
            first = k
            print(f"  first difference at tick {k} (t = {teleop.t:.3f} s):"
                  f" max |dx| = {dx:.3e}, applied {teleop.applied} vs {applied_rec[k]}")
    print(f"{len(ctrl)} ticks, {teleop.runner.steps} predicts, {teleop.applied} updates,"
          f" {teleop.runner.discarded} discarded")
    if first is None:
        print("REPRODUCED EXACTLY: the estimate matches the recording bit for bit.")
        return 0
    print(f"Does NOT reproduce: max |x - x_recorded| = {worst:.3e} over the session.")
    return 1


def build_teleop(degrade: str, prop: str, no_fsr: bool) -> Teleop:
    """The ``Teleop`` for a flag combination. Used by the live session and by
    ``--replay``, so both choose models the SAME way.

    The PLANT carries the prop; the FILTER never does. With the FSR the filter
    runs on the arm WITH the adapter (the only model with the ``fsr_force`` row;
    massless, same dynamics), and the solids MAP is the plant itself, entering
    only as a measurement. No joint stops in the filter's model: link1's rest is
    its lower stop, and ``F`` across that edge lost the filter in session
    20261214-133721 (see ``blind_variant(joint_limits=)``).
    """
    with_fsr = prop in FSR_PROPS
    plant_xml = resolve_repo_path(*PROP_MODELS[prop].parts)
    blind_xml = resolve_repo_path(*(PROP_MODELS["fsr"] if with_fsr else XML_RELATIVE).parts)
    if prop != "none":
        print(f"prop: {prop} ({PROP_MODELS[prop].name}). Not in the filter's dynamics.")
    if with_fsr:
        print("FSR: " + ("NOT given to the filter (--no-fsr)." if no_fsr else
                         f"enters EKFFSR as ON/OFF, threshold {FSR_THRESHOLD_N:g} N."))
    return Teleop(plant_xml, degrade, blind_xml=blind_xml,
                  geometry_xml=plant_xml if with_fsr else None,
                  pen_on=PEN_ON_M, fsr=with_fsr and not no_fsr,
                  filter_limits=FILTER_LIMITS)


def _summary(teleop: Teleop, args: argparse.Namespace) -> None:
    """What the demo prints on exit."""
    with_fsr = args.prop in FSR_PROPS
    print(f"\n=== teleop (degrade = {args.degrade}, prop = {args.prop}"
          f"{', no FSR' if args.no_fsr else ''}) ===")
    print(f"{teleop.runner.steps} predicts, {teleop.applied} updates applied, "
          f"{teleop.runner.discarded} discarded")
    if with_fsr:
        print(f"contact: {teleop.n_on} ON corrections, {teleop.n_off} OFF")
    if teleop.nis:
        rep = consistency_report(np.asarray(teleop.nis), nz=int(teleop.imu_rows.size),
                                 warmup_fraction=0.5)
        print(rep.summary())
    else:
        print("no updates: nothing moved or the window closed too fast")
    print(
        "\nWhat it means: the virtual sensor draws its noise from the SAME R given to\n"
        "the filter and the plant IS the model, so this checks the plumbing\n"
        "(timestamps, rows, axes, loop), not estimator quality. On the real arm the\n"
        "same filter gives median NIS 29 against a target of 12.\n"
        "To watch the demo fail: --degrade swap | overconfident."
    )
    if args.prop != "none":
        print(
            "\nWith a prop loaded: it is in the PLANT, not in the filter's model.\n"
            "Until you touch it NIS reads as usual; on impact it jumps, because the\n"
            "filter has nothing to explain the contact force with. That jump is\n"
            "UNMODELLED DYNAMICS, the only part of this demo that is not plumbing."
        )


if __name__ == "__main__":
    raise SystemExit(main())

"""Teleop of the REAL MyPalletizer260: drive the arm and watch the blind EKF follow.

    python scripts/demo_teleop_real.py                              # dry run: no hardware
    python scripts/demo_teleop_real.py --imu real                   # IMUs only (COM7)
    python scripts/demo_teleop_real.py --arm real --arm-port COM6 --imu real
    python scripts/demo_teleop_real.py ... --plant-delay            # plant delayed 0.395 s
    python scripts/demo_teleop_real.py --prop fsr                   # + the FSR (dry: the <touch>)
    python scripts/demo_teleop_real.py --prop fsr --imu real        # + the real FSR (FSR.v_mv)
    python scripts/demo_teleop_real.py --prop fsr_stairs ...        # map with the real stairs
    python scripts/demo_teleop_real.py --prop fsr --no-fsr ...      # falsification: map, no FSR
    python scripts/demo_teleop_real.py ... --trajectory sweep --prop fsr     # T0, no contact
    python scripts/demo_teleop_real.py ... --prop fsr_stairs \
        --trajectory data/processed/stair_plan.csv --repetitions 3          # bench T1, stairs
    python scripts/demo_teleop_real.py ... --prop fsr_stairs \
        --trajectory data/processed/stair_plan.csv --contact                # each step 5 mm lower

THE SIBLING OF ``demo_teleop.py``, with the same structure (a session object, a
60 Hz Qt tick and ONE window from ``demo_teleop.open_window``) and other sources
for each signal:

  plant      the UNEDITED plant model, integrated in real time under the SETPOINT
             sent to the arm. A MODEL OF THE COMMAND, not truth: on hardware there
             is no truth. With ``--plant-delay`` it sees the setpoint ``arm_lag_s``
             (0.395 s, measured) late.
  measured   the real IMUs (Teensy, ``SerialIMUSensor``), decoded to the site frame
             with the rest bias subtracted: exactly what the filter receives.
  estimate   the notebook's blind EKF (cells 18-19), live. The ghost.

WITHOUT ``--plant-delay`` THE GHOST RUNS ~0.4 s BEHIND THE PLANT while moving,
even with a perfect filter: the arm's transport lag (firmware command queue).

THE FILTER IS THE NOTEBOOK'S, not ``demo_teleop.py``'s: ``P0`` is cell 18's
(1/5/0.5 degrees) and the rest state is warmed up in the PLANT model, at the
pose the arm READS after homing (median of ``REST_POSE_READS`` ``get_angles``),
not at [0, 0, 0]: homing accepts 2 degrees per joint, and that offset would
otherwise end up in the bias (``--init-zero`` restores the old start). ``Q``, ``R``,
sigmas and wiring are ``make_golden_run.py``'s; wiring comes from
``config/estimation.yaml``. The bias is estimated as in cell 19 (``rest_bias``
with ``expected_rest = h(x_rest)``), live, from ~1 s still after homing, and
subtracted from each ``z``. ``apply_calibration`` is NOT used: it would also
install the rest-window ``R``, 3-8x narrower than nominal, which P6 rejected.

THE FSR (``--prop fsr``, ``fsr_stairs``), as in ``demo_teleop.py``: the filter
becomes ``EKFFSR`` on the arm WITH the adapter (the only model with the
``fsr_force`` row), the solids MAP is the prop's XML, and the FSR reading is one
more row of the SAME ``Measurement`` as the IMUs.

  --imu sim    the row is the plant's ``<touch>``, in N, threshold 1 N, noise 0.2 N.
  --imu real   the row is ``FSR.v_mv``, the FSR402 divider voltage the ErisMPUFSR
               firmware sends ON THE SAME LINE as the IMUs (start it streaming
               ``IMU_0 IMU_1 FSR``). In mV, NOT N: the arm has no force
               calibration. Its rest level, measured in the same window as the IMU
               bias, is subtracted like one more bias, so the filter sees "mV above
               rest" and the threshold (``--fsr-threshold-mv``, 50 by default) is in
               those units. 50 mV is not measured on the arm: it lies between the
               ADC noise (0.8 mV per count, 16 readings averaged) and the first
               value the bench FSR gives on firing (128 mV above rest). Firmware
               that does not send ``FSR.v_mv`` gets EVERY line rejected and the IMU
               wait aborts.

The filter's dynamics stay contact-free; floor and stairs enter only as an ON/OFF
measurement. NEITHER ``ctrlrange`` NOR THE ENVELOPE KNOW ABOUT THE FLOOR: with
the adapter the dome can reach below the table, which on the real arm is a servo
pushing against it. At rest the dome is 186 mm above the floor (130 mm above the
stairs with ``fsr_stairs``); to touch, go down at a fine level.

SAFETY -- what the script does and does NOT do:

  - By default it touches NO hardware: ``--arm dry`` (``DryRunArm`` with the
    measured lag) and ``--imu sim``. The real arm needs ``--arm real --arm-port
    COMx`` AND typing ``yes`` at the console.
  - Before moving: homing to [0, 0, 0] at speed 30, and ARRIVAL is verified by
    reading angles (2 degrees per joint, 3 reads in a row; otherwise abort).
    ``sync_send_angles`` alone is not enough: in pymycobot 4.0.7 it can return
    before the arm starts and always returns 1. Second net: if the arm still
    moves during the rest window, the gyro invalidates the bias and it aborts.
  - Keys move a TARGET; the setpoint ramps towards it at most ``--slew`` (0.5
    rad/s by default) and jog speeds are capped to that. Each setpoint is clipped
    to the XML's ``ctrlrange`` (checked at start to lie INSIDE the API limits) and
    then to the measured J3(J2) ENVELOPE (``data/processed/j2j3_envelope.csv``).
    pymycobot checks NOTHING; each arm's ``send`` runs ``check_setpoint`` and
    raises if anything escapes. With the real arm the envelope is mandatory, with
    two recordings per side.
  - At most 25 Hz of setpoints (the measured ceiling; the rest queues in the
    firmware and that is the lag), only when the setpoint changed, no catch-up
    bursts. A final range and step guard runs before each send.
  - Joint keys and -/+ buttons move ONLY while held; release, switching app or X
    stops. Nothing stays latched.
  - Stop (X), closing the window, ESC, Ctrl-C or a dead IMU stop sending. Servos
    are NOT released on exit: ``release_all_servos`` would drop the arm under
    gravity.
  - Stopping takes as long as the firmware queue: ~0.4 s. **The emergency stop is
    the power switch, not this script.**
  - The EKF NEVER feeds a setpoint: the filter is only drawn.

EVERY SESSION IS SAVED in ``data/sessions/<date>/`` (git-ignored; promote a good
one by hand), created at START: the RAW IMU CSV (rest block at negative times),
``commands.npz`` and ``summary.txt`` on exit, and the tick-by-tick log of
``teleop_log_real.py``: filter state, each update and FSR reading, each setpoint
with its ``send`` time, and the arm's READ-BACK pose (``get_angles`` in a thread,
``--read-hz``, ``--no-readback``), the bench's reference.
``analyze_real_session.py`` replays the session bit for bit. ``--save`` also saves
a dry run.

BENCH TRAJECTORIES (``--trajectory``): a repeatable plan instead of the keys --
``sweep`` (T0, ``sine_sweep``, away from every solid: the no-contact control) or a
CSV ``t,j1..j4`` in API degrees like ``stair_plan.csv``. Checked before asking
'yes' (home, boxes, envelope, ``ctrlrange``, minimum distance in the model),
slowed down if needed to stay within ``PACE_MARGIN`` of the slew cap, and passed
through the SAME ramp and guards as the keys. X or home abort it; at the end
(``TAIL_S`` later) the window closes itself.

``--contact [MM]`` (5 by default, needs a CSV plan and ``--prop fsr_stairs``)
pushes the plan MM below itself at every step, so the dome presses and the FSR
fires. The stops are found in the plan (tip-height minima in the model, with a
climb of ``CONTACT_BLEND_M`` on both sides), each is re-aimed by IK at the same
tip (x, y) MM lower, and the joint offset fades in over the last
``CONTACT_BLEND_M`` of descent and out over the climb. Travel stays as planned.
The lowered plan goes through the same checks; the plan's minimum dome-solid
distance then comes out about -MM, by design. ``plan_stairs.py --press`` does
the same at plan time, with its collision check; this flag leaves the CSV as is.

THE LOOP HAS NO TESTS: it needs a screen and hardware. What was verified without
hardware is in ``docs/demo_teleop.md``. Scripts are not linted by CI: run ``ruff``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import signal
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import demo_teleop as base
import mujoco as mj
import numpy as np

from erp.analysis import consistency_report
from erp.calibration import rest_bias
from erp.core.types import Measurement
from erp.estimators import EKF, EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import ImuConfig, build_decoder, load_config
from erp.io.log import MeasurementLog
from erp.io.paths import repo_root, resolve_repo_path
from erp.robot import ArmInterface, CoupledLimit, DryRunArm, JointMap, MyPalletizerArm
from erp.robot.palletizer import ENVELOPE_RELATIVE, palletizer_joint_map
from erp.sensors import IMUDecoder, LiveSimSensor, SerialIMUSensor
from erp.sensors.clock import ArrivalClock
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoContactGeometry, MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q, state_dim
from erp.sim.plant import blind_variant, load_model, warmup_to_rest
from erp.trajectory import sine_sweep, slew_limit

# -- the filter: notebook cell 18, identical to make_golden_run.py ------------
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) per step: DWNA at dt = 2 ms
SIG_ACT_BLIND = 5e-3    # rad per step: activation random walk
SIG_CM = 1e-4           # rad per step along the common mode
# Per-channel Huber in each update (`EKF.huber`). Without it one off-plane gyro
# spike (-1.54 rad/s, 300 sigma) threw link1 20 degrees and the filter never came
# back (`20261214-163650`; replayed: 7.85 -> 2.74 deg RMS).
HUBER_K = 3.0
# What the filter's accelerometer reads (`MujocoDynamics(accelerometer=)`).
# "gravity" drops `mj_forward`'s instantaneous qacc. With "full" the filter sat
# at a wrong fixed point (`20261215-184753`: still at J2 14.76 / J3 -0.08 deg,
# estimate 10.8 / -3.9 with NIS ~7). Replayed: J2/J3 RMS 3.13 / 3.38 -> 2.14 /
# 1.14 deg (0.90 / 0.70 with the mounting rotation). Older sessions do not record
# it and are replayed with "full".
ACC_MODEL = "gravity"
P0_DIAG = np.array(
    [np.deg2rad(1.0) ** 2] * 4 + [np.deg2rad(5.0) ** 2] * 4 + [np.deg2rad(0.5) ** 2] * 3
)
REST_GYRO_MAX = 0.05    # rad/s: gyro norm above which "it was not still"

# -- the arm: notebook cells 7, 12, 14 and 15 ---------------------------------
# The package's map (`erp.robot.palletizer`), here without the envelope:
# `jmap_with_envelope` adds it with the demo's warnings. `MyPalletizerArm`
# applies it anyway.
JMAP = palletizer_joint_map(envelope=None)
STREAM_RATE_HZ = 25.0   # measured ceiling of send (+ get_angles) on one port
STREAM_SPEED = 100      # firmware scale 1..100, NOT degrees/s
HOMING_SPEED = 30
# Home arrival, verified by reading angles: 2 degrees per joint, 3 reads in a
# row every 0.2 s. 20 s cover the whole range at speed 30.
HOME_TOL_DEG = 2.0
HOME_STABLE_READS = 3
HOME_POLL_S = 0.2
HOME_TIMEOUT_S = 20.0
IMU_WAIT_S = 15.0
SETTLE_S = 0.5          # after homing, before the rest window
# `get_angles` reads after settling whose median is the pose the filter starts
# in. Homing accepts HOME_TOL_DEG (2) per joint: 20261216-005432 stopped at J2
# -1.66, and starting the filter at [0, 0, 0] baked that into the rest bias (J2
# bias -0.8 degrees in every cycle, J2/J3 NEES doubled).
REST_POSE_READS = 5
REST_WINDOW_S = 1.0     # ~100 samples at 100 Hz
MIN_REST_SAMPLES = 10
# Consecutive rest windows until one is still, capped at this many s. RETRY
# rather than lengthen: after homing the servos keep correcting for 2-3 s
# (20261214-171028: four real 50-200 ms ramps of 0.08-0.25 rad/s in the last 3 s).
# A LONGER window fails MORE often; the 0.05 guard is right to reject them.
REST_TIMEOUT_S = 10.0

# Setpoint cap. 0.5 rad/s for the real arm; the sim uses 1.0. More than 1.0 is
# refused with the real arm.
SLEW_RAD_S = 0.5
SLEW_MAX_REAL = 1.0
MAX_PLANT_STEPS = 20    # per tick: a UI stall must not become a spiral
SIM_IMU_LATENCY_S = 0.005
# Fixed gyro axis range, measured at the 0.5 rad/s cap. Accelerometer: +-20.
GYRO_RANGE = (-1.5, 1.5)
LINKS = ("link1", "link2")
KINDS = ("acc", "gyro")

# -- the FSR (`--prop fsr`, `fsr_stairs`) --------------------------------------
# Props this script accepts: the bare arm or the FSR adapter, with or without the
# measured REAL stairs. Not `demo_teleop.py`'s box or invented staircase: with the
# real arm they are solids that do not exist.
PROPS = ("none", *base.FSR_PROPS)
# ErisMPUFSR firmware key: FSR402 divider voltage, mV
# (3V3 -- FSR -- pin 14 -- 10 kOhm -- GND; ~0 with no force).
FSR_KEY = "FSR.v_mv"
# ON threshold of the REAL FSR, mV ABOVE THE REST LEVEL. NOT measured on the arm
# (see the module docstring).
FSR_THRESHOLD_MV = 50.0
# Sigma of the real FSR row in `R`, mV. Enters no arithmetic (`EKFFSR` only uses
# the threshold crossing); it exists because `Measurement` carries an `R` per row.
SIG_FSR_MV = 5.0
# Fixed axis of the contact window with the real FSR, mV.
FSR_RANGE_MV = (-100.0, 2500.0)
# `--contact`: how far below the plan's tip each stop is pushed, mm (default),
# and the most allowed: `mirror_arm.MAX_PRESS_MM`, how far the dome may squash
# (measured up to 6.5). With press 0 the real dome ends ~2 mm ABOVE the real top
# (`plan_stairs.py`), so 5 mm squashes it ~3 mm.
CONTACT_MM = 5.0
CONTACT_MAX_MM = 8.0
# The offset fades in over the last this-many metres of tip descent onto a stop
# (and out over the climb); a stop is a tip-height minimum the plan climbs at
# least this far out of on both sides. 30 mm: the planner travels at 12 cm.
CONTACT_BLEND_M = 0.03

# -- bench trajectories (`--trajectory`) ----------------------------------------
# The plan is slowed so its fastest joint stays at this fraction of the slew cap.
PACE_MARGIN = 0.9
START_WAIT_S = 2.0      # at home after opening the window, before the first pass
PASS_PAUSE_S = 1.5      # at home between passes
TAIL_S = 2.0            # logging after the last point: the arm arrives ~0.4 s late
# T0, the no-contact sweep (`--trajectory sweep`): `sine_sweep`, one cycle per
# joint. Peak speed 0.33 rad/s on rot. `check_trajectory` aborts if the dome gets
# closer than SWEEP_D_MIN_M to a solid.
SWEEP_AMP_DEG = (30.0, 10.0, 10.0)
SWEEP_PERIOD_S = 10.0
SWEEP_D_MIN_M = 0.03

# -- arm readback (`ArmReader`, in teleop_log_real.py) -------------------------
# `get_angles` in a thread, at an integer fraction of the setpoint rate, half way
# between two sends: 25 / 2 = 12.5 Hz by default.
READ_HZ = 12.5

# -- IMU mounting (`scripts/calibrate_imu_mounting.py`) -------------------------
# Each chip's rotation w.r.t. the model site, composed with the config's axis map,
# real IMU only. Without the file: identity and a warning (the rest bias hides the
# tilt at home only; the estimate drifts with pose, see `erp.calibration.mounting`).
MOUNTING_RELATIVE = Path("data/processed/imu_mounting.json")
# Tilt allowed to remain at rest AFTER the rotation, against the arm's read-back
# pose, degrees. The fit itself leaves up to ~1.4 degrees; a stale mounting shows
# as 4.8 / 6 degrees.
MOUNTING_WARN_DEG = 2.0


def load_mounting(imu_kind: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """-> ({link: R (3, 3)}, what goes to ``meta.json``). Empty with the sim IMU.

    ``R`` maps a vector from the chip frame (config axis map applied) to the site
    frame: ``v_site = R @ v``. Same for accelerometer and gyro of one chip.
    """
    if imu_kind != "real":
        return {}, None
    path = repo_root() / MOUNTING_RELATIVE
    if not path.is_file():
        print(f"WARNING: no {MOUNTING_RELATIVE.as_posix()}: IMUs without a mounting"
              " rotation. The estimate drifts ~4 degrees with pose"
              " (scripts/calibrate_imu_mounting.py).")
        return {}, {"file": None}
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    R = {link: np.asarray(v["R"], dtype=np.float64) for link, v in data["links"].items()}
    for link, M in R.items():
        if M.shape != (3, 3) or not np.allclose(M @ M.T, np.eye(3), atol=1e-9) \
                or not np.isclose(np.linalg.det(M), 1.0):
            raise SystemExit(f"{MOUNTING_RELATIVE.as_posix()}: R of {link} is not a rotation")
    info = {"file": MOUNTING_RELATIVE.as_posix(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "R": {link: M.tolist() for link, M in R.items()}}
    angles = ", ".join(f"{k} {v['angle_deg']:.2f} deg" for k, v in data["links"].items())
    print(f"IMU mounting: {angles} ({MOUNTING_RELATIVE.as_posix()})")
    return R, info


def maps_with_mounting(axis_maps: dict[str, Any], mounting: dict[str, Any]) -> dict[str, Any]:
    """The config's ``axis_maps`` with each link's mounting rotation in front."""
    out = dict(axis_maps)
    for sensor, M in axis_maps.items():
        link = sensor.rsplit("_", 1)[0]
        if link in mounting:
            out[sensor] = mounting[link] @ np.asarray(M, dtype=np.float64)
    return out


def decoder_with_fsr(imu: ImuConfig, mounting: dict[str, Any] | None = None) -> IMUDecoder:
    """The config's decoder PLUS the FSR row, at the end.

    ``fsr_force`` is the ``<touch>``'s name in the adapter model, so
    ``rows_of(model, *layout)`` gives the 12 IMU rows then row 15, in ``z``'s
    order. The IMUs are exactly ``build_decoder``'s, with the mounting rotation
    in front if there is one.
    """
    return IMUDecoder(
        (*imu.keys, FSR_KEY),
        {**imu.layout, "fsr_force": (FSR_KEY,)},
        {**maps_with_mounting(dict(imu.axis_maps), mounting or {}), "fsr_force": np.eye(1)},
    )


def imu_decoder(imu: ImuConfig, mounting: dict[str, Any] | None = None) -> IMUDecoder:
    """``build_decoder`` with the mounting rotation in front (no FSR)."""
    if not mounting:
        return build_decoder(imu)
    return IMUDecoder(imu.keys, imu.layout, maps_with_mounting(dict(imu.axis_maps), mounting))


class _FnClock:
    """A ``Clock`` over a time function. ``FilterRunner`` only reads ``now``."""

    def __init__(self, fn: Callable[[], float]) -> None:
        self._fn = fn

    def now(self) -> float:
        return float(self._fn())

    def sleep_until(self, t: float) -> None:
        """Unused: the QTimer paces the loop, not the runner."""


# -- a session's filter: the live loop and the replay build it the SAME way ----


@dataclasses.dataclass
class FilterSetup:
    """A session's filter and the models behind it.

    Built by the SAME function (``build_filter``) in the live loop and in
    ``analyze_real_session.py``'s replay: two copies would drift, and the replay
    would stop proving anything about the live run.

    Distances in m; rows are blind-model ``sensordata`` indices.
    """

    model: Any          # PLANT: the arm (with adapter and prop if any)
    data: Any           # its MjData, left at the rest equilibrium
    model_b: Any        # the filter's BLIND model
    data_b: Any
    dt: float           # s, physics step
    nx: int
    imu_rows: Any       # the 12 IMU rows
    imu_rows_plant: Any
    R: Any              # (12, 12): the IMU block
    fsr_row: int | None
    fsr_row_plant: int
    sensor_rows: Any    # imu_rows, plus the FSR row AT THE END if the FSR enters
    sensor_R: Any
    x_rest: Any         # initial state: rest warmed up in the plant
    h_rest: Any         # h(x_rest) on the IMU rows
    geo: MujocoContactGeometry | None
    ekf: EKF
    pen_on: float       # m; 0 without a map
    threshold: float    # ON threshold, in the FSR row's units
    unit: str           # "N" (virtual FSR) or "mV" (real FSR)
    horizon: float      # s, buffer_horizon rounded to whole steps
    accelerometer: str  # the filter's `h` ("full" / "gravity"), for `rest_state`


def rest_state(model: Any, data: Any, model_b: Any, data_b: Any, dyn: Any,
               imu_rows: Any, accelerometer: str, q_rest: Any) -> tuple[Any, Any]:
    """(x_rest, h_rest): the filter's initial state at rest at ``q_rest`` (3,)
    model rad, and its OWN prediction of the IMU rows there.

    ``x_rest`` is the PLANT model's servoed equilibrium at HOME (``warmup_to_rest``,
    run on ``data``, which it overwrites) with activations 0, SHIFTED by
    ``q_rest``: joints and activations move by it, the parallelogram joint
    ``act`` is re-closed (link1 + link2 + act = the same constant). Not warmed up
    AT ``q_rest``: link1's home is its lower STOP in the plant (ctrlrange starts
    at 0), so a J2 read below home (-1.66 degrees in 20261216-005432) would
    settle back on the stop and be lost. The filter's model has no stops
    (``FILTER_LIMITS``), so it holds the shifted state. ``q_rest`` all zero gives
    exactly the old start, bit for bit. ``h_rest`` is what the rest bias is
    measured against, with the filter's ``h`` ("full" = exactly ``h_dyn``).
    """
    q = np.asarray(q_rest, dtype=np.float64).reshape(3)
    x_rest = np.r_[warmup_to_rest(model, data, np.zeros(3)), np.zeros(3)]
    if np.any(q != 0.0):
        nv = int(model_b.nv)
        c = float(x_rest[1] + x_rest[2] + x_rest[3])
        x_rest[:3] += q
        x_rest[3] = c - x_rest[1] - x_rest[2]
        x_rest[2 * nv:] += q
    h_rest = (h_dyn(x_rest, np.zeros(model_b.nu), model_b, data_b)
              if accelerometer == "full"
              else dyn.observe(x_rest, np.zeros(model_b.nu))[0])[imu_rows]
    return x_rest, h_rest


def load_map(plant_xml: Path, shift_m: float = 0.0) -> tuple[Any, Any]:
    """The solids MAP: the plant XML, with its own MjData.

    ``shift_m`` raises (or lowers) in z EVERY fixed body carrying a solid
    (``conaffinity & 2``): floor and stairs together. The replay's knob for "the
    table is not where the model thinks". ``body_pos`` moves, not ``geom_pos``
    (a body rotated about z would shift a geom sideways). Fails if a solid hangs
    straight off ``<worldbody>`` (body 0 cannot move); none does today.
    """
    m, d = load_model(plant_xml)
    if shift_m != 0.0:
        bodies = {int(m.geom_bodyid[g]) for g in range(int(m.ngeom))
                  if int(m.geom_conaffinity[g]) & 2}
        if 0 in bodies:
            raise SystemExit("a map solid hangs off <worldbody>: it cannot be shifted")
        moving = [b for b in bodies if int(m.body_weldid[b]) != 0]
        if moving:
            raise SystemExit(f"bodies with solids that are not fixed: {moving}")
        for b in sorted(bodies):
            m.body_pos[b, 2] += float(shift_m)
    return m, d


def build_filter(
    cfg: Any,
    *,
    prop: str,
    fsr: bool,
    imu_kind: str,
    fsr_threshold_mv: float = FSR_THRESHOLD_MV,
    threshold: float | None = None,
    pen_on: float | None = None,
    map_shift_m: float = 0.0,
    horizon_s: float | None = None,
    huber: float | None = HUBER_K,
    accelerometer: str = ACC_MODEL,
    q_rest: Any = None,
) -> FilterSetup:
    """Models, rows, ``R``, rest state and the EKF (or ``EKFFSR``) of a session.

    ``prop``: one of ``PROPS``. With an FSR prop, plant and map are that XML and
    the filter runs on the arm with the adapter. ``fsr``: the FSR reading enters
    ``EKFFSR.update``; with an FSR prop and ``fsr=False`` the filter has a map but
    no FSR (``--no-fsr``): ``fsr_row`` is None and ``update`` is exactly ``EKF``'s.
    ``imu_kind`` fixes the row's unit: "sim" = N of the ``<touch>``, "real" = mV.

    ``threshold`` (in the row's unit; overrides ``fsr_threshold_mv`` and the dry
    run's 1 N), ``pen_on`` (m) and ``map_shift_m`` are replay knobs.

    ``horizon_s`` (``buffer_horizon``, rounded to whole steps): None chooses by
    IMU. "sim": the config's (50 ms), since ``LiveSimSensor`` stamps the sample
    instant and delivers 5 ms later. "real": ONE step (2 ms), since
    ``SerialIMUSensor`` stamps ARRIVAL, so no sample arrives after its stamp and a
    horizon only delayed the estimate (replaying `20261214-161250`: 300 ms behind
    the arm with 50 ms against 252.5 ms with 2 ms, 0 discarded either way).

    ``huber`` and ``accelerometer``: the replay passes the session's own; sessions
    before 2026-12-14 have no Huber, before 2026-12-15 were "full".

    ``q_rest`` (3,) model rad: the pose the filter starts at rest in. None =
    home [0, 0, 0]. The live loop builds at home and moves the start to the READ
    pose after homing (``TeleopReal._start_at_read_pose``); the replay passes the
    session's recorded ``rest_q_rad`` here (absent before 2026-12-16 = home).
    """
    if prop not in PROPS:
        raise ValueError(f"prop must be one of {PROPS}, not {prop!r}")
    if fsr and prop not in base.FSR_PROPS:
        raise ValueError(f"fsr=True needs an FSR prop {base.FSR_PROPS}")
    if imu_kind not in ("sim", "real"):
        raise ValueError(f"imu must be 'sim' or 'real', not {imu_kind!r}")
    with_map = prop in base.FSR_PROPS
    # PLANT: adapter and prop. FILTER: the arm with the adapter (massless, same
    # dynamics) only because it is the one with the `fsr_force` row.
    plant_xml = resolve_repo_path(*base.PROP_MODELS[prop].parts)
    blind_xml = resolve_repo_path(
        *(base.PROP_MODELS["fsr"] if with_map else base.XML_RELATIVE).parts
    )
    model, data = load_model(plant_xml)
    # No joint stops in the FILTER's model, as in `demo_teleop` (see
    # `blind_variant(joint_limits=)`). Commands stay limited by `check_setpoint`.
    model_b, data_b = blind_variant(blind_xml, joint_limits=base.FILTER_LIMITS)
    dt = float(model.opt.timestep)
    nx = state_dim(model_b)

    imu_rows = rows_of(model_b, *cfg.imu.layout)
    imu_rows_plant = rows_of(model, *cfg.imu.layout)
    R_full = make_R(model_b, cfg.imu.sig_acc, cfg.imu.sig_gyro)
    R = R_full[np.ix_(imu_rows, imu_rows)]

    # THE FSR IS ONE MORE ROW OF THE SAME SAMPLE, at the end: the 12 IMU values
    # stay at positions 0-11. The row must be the same in plant and filter.
    unit = "N" if imu_kind == "sim" else "mV"
    if threshold is None:
        threshold = base.FSR_THRESHOLD_N if imu_kind == "sim" else float(fsr_threshold_mv)
    fsr_row: int | None = None
    fsr_row_plant = -1
    sensor_rows, sensor_R = imu_rows, R
    if fsr:
        row_b, row_p = rows_of(model_b, "fsr_force"), rows_of(model, "fsr_force")
        if not np.array_equal(row_b, row_p):
            raise SystemExit(f"fsr_force is row {row_b} in the filter and {row_p} in the plant")
        fsr_row = int(row_b[0])
        fsr_row_plant = int(row_p[0])
        sensor_rows = np.r_[imu_rows, fsr_row]
        n = imu_rows.size
        sensor_R = np.zeros((n + 1, n + 1))
        sensor_R[:n, :n] = R
        sig = base.SIG_FSR_N if imu_kind == "sim" else SIG_FSR_MV
        sensor_R[n, n] = sig**2

    # Rest at `q_rest` (home by default), from the PLANT's home equilibrium (cell
    # 18). Leaves `data` at that equilibrium: the plant models the command, and
    # the command starts at home whatever pose the arm actually rests in.
    Q = make_Q(model_b, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
    dyn = MujocoDynamics(model_b, data_b, accelerometer=accelerometer)
    q_r = np.zeros(3) if q_rest is None else np.asarray(q_rest, dtype=np.float64)
    x_rest, h_rest = rest_state(model, data, model_b, data_b, dyn, imu_rows,
                                accelerometer, q_r)
    # The solids MAP. `threshold_n` is in THE ROW'S UNITS: `EKFFSR` only
    # compares `z[row] > threshold_n`, and with the real FSR that is mV.
    geo: MujocoContactGeometry | None = None
    pen = 0.0
    if with_map:
        pen = base.PEN_ON_M if pen_on is None else float(pen_on)
        map_model, map_data = load_map(plant_xml, map_shift_m)
        geo = MujocoContactGeometry(map_model, map_data, nx=nx)
        ekf: EKF = EKFFSR(x_rest.copy(), np.diag(P0_DIAG), Q, R_full, dyn, geo,
                          pen_on=pen, fsr_row=fsr_row, threshold_n=threshold)
    else:
        ekf = EKF(x_rest.copy(), np.diag(P0_DIAG), Q, R_full, dyn)
    ekf.huber = huber
    if horizon_s is not None:
        H = float(horizon_s)
    elif imu_kind == "real":
        H = dt
    else:
        H = float(cfg.time.buffer_horizon_s)
    # Whole 2 ms steps: a horizon on a rounding tie discards half the samples.
    # The epsilon stops 0.050/0.002 = 25.000...04 becoming 26 steps.
    horizon = float(np.ceil(H / dt - 1e-9) * dt)
    return FilterSetup(
        model=model, data=data, model_b=model_b, data_b=data_b, dt=dt, nx=nx,
        imu_rows=imu_rows, imu_rows_plant=imu_rows_plant, R=R,
        fsr_row=fsr_row, fsr_row_plant=fsr_row_plant,
        sensor_rows=sensor_rows, sensor_R=sensor_R, x_rest=x_rest, h_rest=h_rest,
        geo=geo, ekf=ekf, pen_on=pen, threshold=threshold, unit=unit, horizon=horizon,
        accelerometer=accelerometer,
    )


Applied = tuple[int, Any, Any, float]
"""One applied update: (filter step, z[rows], innovation, NIS)."""


def wrap_update(ekf: EKF, steps: Callable[[], int]) -> list[Applied]:
    """Record EVERY update the filter applies. -> the list; the caller empties it.

    ``FilterRunner.ingest`` returns only the LAST update it releases per call
    (in ``demo_teleop.py`` 47 of 576 were lost that way). The runner calls
    ``ekf.update`` once per applied measurement, so wrapping it sees all.
    ``steps`` gives the runner's predicts at that moment, which is the sample's
    step. ``analyze_real_session.py`` uses the same wrapper.
    """
    applied: list[Applied] = []
    original = ekf.update

    def recorded_update(z: Any, rows: Any, R: Any = None) -> tuple[Any, float]:
        y, nis = original(z, rows, R)
        idx = np.asarray(rows, dtype=np.intp)
        applied.append((int(steps()), np.asarray(z, dtype=np.float64)[idx].copy(),
                        np.asarray(y, dtype=np.float64).copy(), float(nis)))
        return y, nis

    ekf.update = recorded_update  # type: ignore[method-assign]
    return applied


def qpos_from_joints(q: Any, c_tendon: float) -> Any:
    """(N, 3) joints [rot, link1, link2] in rad -> (N, 4) qpos with ``act``.

    ``act`` is set by the parallelogram equality, link1 + link2 + act = c.
    ``c_tendon`` comes from the plant's warmed REST (``x_rest[1:4].sum()``), not
    the XML's ``polycoef``: the equality is soft and settles slightly off under
    gravity, and the dome distance must come from the pose the model really has.
    """
    qa = np.atleast_2d(np.asarray(q, dtype=np.float64))
    return np.column_stack([qa, c_tendon - qa[:, 1] - qa[:, 2]])


@dataclasses.dataclass(frozen=True)
class Trajectory:
    """A bench setpoint plan. ``t`` is PLAN time (s, from 0), played on the clock
    at ``pace`` (0.5 = twice as slow). ``q`` (N, 3) in model rad."""

    name: str
    t: Any
    q: Any
    pace: float
    repetitions: int
    sha256: str | None
    contact_mm: float = 0.0     # `--contact`: each stop this far below the CSV's

    @property
    def duration(self) -> float:
        """Plan duration, PLAN s (on the clock: ``duration / pace``)."""
        return float(self.t[-1])

    def sample(self, t_plan: float) -> Any:
        return np.array([np.interp(t_plan, self.t, self.q[:, k]) for k in range(3)])


def lower_stops(t: Any, q: Any, prop: str, depth_m: float) -> tuple[Any, list[str]]:
    """The plan ``q`` (N, 3 model rad) with the tip ``depth_m`` lower at every stop.

    A stop is a sample where the tip (the ``effector`` site of ``prop``'s model,
    kinematics only, ``act`` from the ``home`` tendon sum as ``plan_stairs.py``
    does) is lowest, with the plan climbing at least ``CONTACT_BLEND_M`` out of it
    on both sides before going any lower. Each stop is re-aimed by Gauss-Newton IK
    at the same (x, y), ``depth_m`` lower; the joint offset ``dq`` enters with
    weight ``smoothstep(1 - (z - z_stop) / CONTACT_BLEND_M)`` while the tip is
    within ``CONTACT_BLEND_M`` above the stop (1 at the stop, 0 at the edge with
    zero slope), so travel is untouched and the setpoint has no jump. Returns the
    new ``q`` and one report line per stop. Refuses a plan with no stop.
    """
    model, data = load_model(resolve_repo_path(*base.PROP_MODELS[prop].parts))
    key = model.key("home").qpos
    c = float(key[1] + key[2] + key[3])

    def tip(qj: Any) -> Any:
        data.qpos[:4] = qpos_from_joints(qj, c)[0]
        mj.mj_kinematics(model, data)
        return np.asarray(data.site("effector").xpos, dtype=np.float64).copy()

    q = np.asarray(q, dtype=np.float64)
    z = np.array([tip(qi)[2] for qi in q])
    n = len(z)
    stops: list[int] = []
    for k in range(1, n - 1):
        # Left: climb CONTACT_BLEND_M without going lower; right: the same,
        # strictly (one stop per flat dwell, its last sample).
        j = k - 1
        while j >= 0 and z[j] >= z[k] and z[j] < z[k] + CONTACT_BLEND_M:
            j -= 1
        if j < 0 or z[j] < z[k]:
            continue
        j = k + 1
        while j < n and z[j] > z[k] and z[j] < z[k] + CONTACT_BLEND_M:
            j += 1
        if j < n and z[j] > z[k]:
            stops.append(k)
    if not stops:
        raise SystemExit("--contact: the plan has no stop to press (no tip-height minimum"
                         f" with a {CONTACT_BLEND_M * 1e3:.0f} mm climb on both sides)")

    out = q.copy()
    lines = []
    for k in stops:
        goal = tip(q[k]) - np.array([0.0, 0.0, depth_m])
        x = q[k].copy()
        for _ in range(50):
            f = tip(x) - goal
            if np.max(np.abs(f)) < 1e-6:
                break
            jac = np.zeros((3, 3))
            for i in range(3):
                dx = x.copy()
                dx[i] += 1e-6
                jac[:, i] = (tip(dx) - tip(x)) / 1e-6
            x -= np.clip(np.linalg.solve(jac, f), -0.05, 0.05)
        else:
            raise SystemExit(f"--contact: no pose {depth_m * 1e3:g} mm below the stop at"
                             f" t = {t[k]:.2f} s")
        dq = x - q[k]
        lo = k
        while lo > 0 and z[lo - 1] < z[k] + CONTACT_BLEND_M:
            lo -= 1
        hi = k
        while hi < n - 1 and z[hi + 1] < z[k] + CONTACT_BLEND_M:
            hi += 1
        s = 1.0 - (z[lo:hi + 1] - z[k]) / CONTACT_BLEND_M
        out[lo:hi + 1] += (s * s * (3.0 - 2.0 * s))[:, None] * dq
        lines.append(f"  stop at t = {t[k]:6.2f} s, tip z {z[k] * 1e3:6.1f} -> "
                     f"{goal[2] * 1e3:6.1f} mm: dq = "
                     f"{np.round(np.rad2deg(dq), 2).tolist()} degrees")
    return out, lines


def load_trajectory(arg: str, jmap: JointMap, slew_rad_s: float,
                    repetitions: int, contact_mm: float = 0.0,
                    prop: str = "none") -> Trajectory:
    """``sweep`` (T0, no contact) or a CSV ``t,j1,j2,j3,j4`` in API degrees.

    The format of ``data/processed/stair_plan.csv``. ``contact_mm`` > 0 lowers
    each stop by that much (``lower_stops``, on ``prop``'s model) BEFORE the
    checks. Checked BEFORE asking 'yes':
    the first point at home (HOME_TOL_DEG), each point through ``check_setpoint``
    (API boxes and J3(J2) envelope), and with repetitions that the plan ends
    where it starts. Sets the pace so the fastest joint runs at ``PACE_MARGIN``
    of the slew cap.
    """
    if repetitions < 1:
        raise SystemExit(f"--repetitions must be >= 1, got {repetitions}")
    if arg == "sweep":
        t, q, _ = sine_sweep(np.asarray(SWEEP_AMP_DEG), SWEEP_PERIOD_S,
                             1.0 / STREAM_RATE_HZ)
        name, sha = "sweep", None
    else:
        path = Path(arg)
        if not path.exists():
            path = repo_root() / arg
        if not path.exists():
            raise SystemExit(f"no such trajectory: {arg}")
        raw = path.read_bytes()
        head = raw.decode("utf-8").splitlines()[0].replace(" ", "")
        if not head.startswith("t,j1,j2,j3"):
            raise SystemExit(f"{path.name}: the header is {head!r}, expected t,j1,j2,j3,j4")
        a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        t = a[:, 0] - a[0, 0]
        q = jmap.to_model_rad(a[:, 1:5] if a.shape[1] >= 5 else
                              np.column_stack([a[:, 1:4], np.zeros(len(a))]))
        name, sha = str(path), hashlib.sha256(raw).hexdigest()
    if len(t) < 2 or np.any(np.diff(t) <= 0.0):
        raise SystemExit(f"{name}: times must increase strictly")
    if contact_mm > 0.0:
        if sha is None:
            raise SystemExit("--contact needs a CSV plan: the sweep is the no-contact control")
        q, lines = lower_stops(t, q, prop, contact_mm / 1000.0)
        print(f"--contact: {len(lines)} stop(s) of {path.name} lowered {contact_mm:g} mm")
        print("\n".join(lines))
        # Its own name, so a pressed run never groups with the plain plan.
        name = f"{name} contact {contact_mm:g} mm"
    api = jmap.to_api_deg(q)[:, :3]
    home = jmap.to_api_deg(np.zeros(3))[0, :3]
    if np.max(np.abs(api[0] - home)) > HOME_TOL_DEG:
        raise SystemExit(f"{name}: starts at {np.round(api[0], 2).tolist()} degrees, not at"
                         f" home (tolerance {HOME_TOL_DEG}): the loop starts at home.")
    if repetitions > 1 and np.max(np.abs(api[-1] - api[0])) > HOME_TOL_DEG:
        raise SystemExit(f"{name}: ends at {np.round(api[-1], 2).tolist()} degrees, far"
                         " from where it starts; it cannot repeat.")
    for i, qi in enumerate(q):
        try:
            jmap.check_setpoint(qi)
        except ValueError as e:
            raise SystemExit(f"{name}: point {i} (t = {t[i]:.2f} s) fails: {e}") from e
    v_peak = float(np.max(np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]))
    pace = min(1.0, PACE_MARGIN * slew_rad_s / v_peak) if v_peak > 0 else 1.0
    return Trajectory(name=name, t=t, q=q, pace=pace, repetitions=int(repetitions),
                      sha256=sha, contact_mm=float(contact_mm))


def check_trajectory(traj: Trajectory, prop: str) -> float:
    """Every point inside ``ctrlrange`` (otherwise the loop would clip it
    silently), and the plan's minimum dome-solid distance, m (NaN without a map).

    For the sweep (T0), a distance below ``SWEEP_D_MIN_M`` aborts: the no-contact
    control must not graze anything.
    """
    plant_xml = resolve_repo_path(*base.PROP_MODELS[prop].parts)
    model, data = load_model(plant_xml)
    rng = np.asarray(model.actuator_ctrlrange[:3], dtype=np.float64)
    out = (traj.q < rng[:, 0] - 1e-9) | (traj.q > rng[:, 1] + 1e-9)
    if out.any():
        i = int(np.flatnonzero(out.any(axis=1))[0])
        raise SystemExit(f"{traj.name}: point {i} leaves the XML's ctrlrange")
    if prop not in base.FSR_PROPS:
        return float("nan")
    q0 = np.zeros(3)
    x_rest = warmup_to_rest(model, data, q0)
    nv = int(model.nv)
    c = float(x_rest[1] + x_rest[2] + x_rest[3])
    map_model, map_data = load_model(plant_xml)
    geo = MujocoContactGeometry(map_model, map_data, nx=2 * nv)
    qpos = qpos_from_joints(traj.q, c)
    d = np.array([geo.distance(np.r_[qp, np.zeros(nv)])[0] for qp in qpos])
    d_min = float(d.min())
    if traj.name == "sweep" and d_min < SWEEP_D_MIN_M:
        raise SystemExit(f"the sweep passes {d_min * 1e3:.1f} mm from a solid (minimum"
                         f" {SWEEP_D_MIN_M * 1e3:.0f} mm): not a no-contact control")
    return d_min


def check_ctrlrange_inside_api(jmap: JointMap, ctrl_range: Any) -> None:
    """Fail if any ``ctrlrange`` end (rad) falls outside the API (degrees).

    Today: rot +-159.9 inside +-162, link1 0..90 inside -2..90, link2 -91.99..59.6
    inside -92..60 (link2's floor is 0.01 degrees from the API's, on purpose).
    """
    for j, api_id in enumerate(jmap.api_ids):
        lo, hi = jmap.api_limits_deg[api_id]
        for v in ctrl_range[j]:
            deg = float(np.rad2deg(v) * jmap.signs[j] + jmap.offsets_deg[j])
            if not lo - 1e-9 <= deg <= hi + 1e-9:
                raise SystemExit(
                    f"ctrlrange of {jmap.names[j]} reaches {deg:.2f} degrees, outside"
                    f" the API [{lo}, {hi}]. Nothing is sent."
                )


def jmap_with_envelope(real_arm: bool) -> JointMap:
    """``JMAP`` with the measured J3(J2) envelope, or without it if there is no file.

    With the real arm the envelope is MANDATORY and must be ready (two recordings
    per side: the margin is their spread). Checked HERE, before the checklist, so
    as not to ask 'yes' and fail later. The dry run uses it even if not ready.

    The fit's known trap: every hand recording so far came out with the max/min
    labels INVERTED, because the side of the arm that feels "up" is negative J3
    in the API. The fit cell in ``notebooks/Palletizer.ipynb`` refuses to export
    in that case.
    """
    path = resolve_repo_path(*ENVELOPE_RELATIVE, must_exist=False)
    if not path.exists():
        if real_arm:
            raise SystemExit(f"missing {path}: the J3(J2) envelope is mandatory with the"
                             " real arm. Run the fit in notebooks/Palletizer.ipynb.")
        print(f"WARNING: no {path.name}; the dry run uses only the API boxes.")
        return JMAP
    env = CoupledLimit.from_csv(path)
    if not env.ready:
        if real_arm:
            raise SystemExit(f"the J3(J2) envelope is not ready for the real arm:"
                             f" {env.not_ready_reason}. Repeat the recordings."
                             " Nothing moved.")
        print(f"WARNING: envelope not ready for the real arm ({env.not_ready_reason});"
              " the dry run uses it anyway.")
    lo, hi = env.driver_span_deg
    print(f"J3(J2) envelope from {path.name}: J2 measured over [{lo:.1f}, {hi:.1f}] degrees")
    return dataclasses.replace(JMAP, coupled=env)


class TeleopReal:
    """State of a session on the real arm. Same shape as ``Teleop``.

    Exposes what ``demo_teleop.build_panel`` reads (``target``, ``ctrl``,
    ``ctrl_range``, ``held``, ``level``, ``step_mode``, ``q_true``, ``q_est``,
    ``nudge``, ``set_target``, ``stop``, ``home``, ``on_key``).

    ONE time base, ``clock()`` in absolute ``perf_counter`` seconds, because that
    is what ``SerialIMUSensor`` stamps. ``clock`` and ``sleep`` are injected for
    headless dry runs.
    """

    def __init__(
        self,
        *,
        arm: ArmInterface,
        real_arm: bool,
        imu: str = "sim",
        imu_port: str | None = None,
        imu_transport: Any = None,
        plant_delay_s: float = 0.0,
        slew_rad_s: float = SLEW_RAD_S,
        prop: str = "none",
        fsr: bool = False,
        fsr_threshold_mv: float = FSR_THRESHOLD_MV,
        trajectory: Trajectory | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        start_at_read_pose: bool = True,
    ) -> None:
        """``prop``, ``fsr``, ``imu``, ``fsr_threshold_mv``: as in ``build_filter``.
        ``trajectory``: a bench plan; with it the joint keys move nothing and
        X / home abort it (see ``_follow_trajectory``). ``start_at_read_pose``:
        the filter starts at the pose read after homing, not at [0, 0, 0]
        (``--init-zero`` turns it off)."""
        if real_arm and slew_rad_s > SLEW_MAX_REAL:
            raise SystemExit(f"--slew {slew_rad_s} > {SLEW_MAX_REAL} rad/s with the real arm")
        self.arm = arm
        # The ARM's map, not the module's `JMAP`: it carries the envelope and is
        # what `send` really checks.
        self.jmap = arm.jmap
        self.real_arm = bool(real_arm)
        self.clock = clock
        self._sleep = sleep
        self.slew_rad_s = float(slew_rad_s)
        self.plant_delay_s = float(plant_delay_s)

        cfg = load_config()
        self.cfg = cfg
        self.prop = prop
        # Bias at ZERO in the decoder: it is subtracted separately. Mounting only
        # with the real IMU: the simulated one is already in the site frame.
        self.mounting, self.mounting_info = load_mounting(imu)
        self.decoder = (decoder_with_fsr(cfg.imu, self.mounting) if fsr
                        else imu_decoder(cfg.imu, self.mounting))
        # Models, rows, R, rest and filter: `build_filter`, the SAME function
        # `analyze_real_session.py` replays with.
        f = build_filter(cfg, prop=prop, fsr=fsr, imu_kind=imu,
                         fsr_threshold_mv=fsr_threshold_mv)
        self.filter = f
        self.model, self.data = f.model, f.data
        self.model_b, self.data_b = f.model_b, f.data_b
        self.dt = f.dt
        self.nx = f.nx
        self.imu_rows = f.imu_rows
        self.imu_rows_plant = f.imu_rows_plant
        self.R = f.R
        self.fsr_row = f.fsr_row
        self.fsr_row_plant = f.fsr_row_plant
        self.fsr_unit = f.unit
        self.fsr_threshold = f.threshold
        sensor_rows, sensor_R = f.sensor_rows, f.sensor_R
        if self.fsr_row is not None:
            blocks = [s for s, _ in self.decoder.blocks]
            if not np.array_equal(sensor_rows, rows_of(self.model_b, *blocks)):
                raise SystemExit("the FSR decoder does not follow the row order")
        self.sensor_rows = sensor_rows
        # Columns to plot within the 12-vector, in `LivePlots`' order (link, then
        # kind, then axis), found by NAME.
        self.plot_cols = np.array([
            int(np.flatnonzero(self.imu_rows == r)[0])
            for link in LINKS for kind in KINDS
            for r in rows_of(self.model_b, f"{link}_{kind}")
        ])
        self.gyro_idx = self.decoder.indices_of(["link1_gyro", "link2_gyro"])
        self.acc_idx = self.decoder.indices_of(["link1_acc", "link2_acc"])

        self.q0 = np.zeros(3)
        self.x_rest = f.x_rest
        self.h_rest = f.h_rest
        # link1 + link2 + act at rest: the parallelogram equality as it settles.
        self.c_tendon = float(self.x_rest[1] + self.x_rest[2] + self.x_rest[3])
        self.geo = f.geo
        self.ekf = f.ekf
        self.pen_on = f.pen_on
        self.horizon = f.horizon
        self.runner: FilterRunner | None = None
        # Every applied update, from `wrap_update`; `step` empties it.
        self._applied = wrap_update(
            self.ekf, lambda: self.runner.steps if self.runner is not None else 0)

        self.ctrl_range = np.asarray(self.model.actuator_ctrlrange[:3], dtype=np.float64)
        check_ctrlrange_inside_api(self.jmap, self.ctrl_range)
        self.ctrl = self.q0.copy()
        self.target = self.q0.copy()
        # With the real arm start at level 3 (0.1 rad/s, 0.5 degree steps).
        self.level = 2 if self.real_arm else 0
        self.step_mode = False
        self.held: dict[int, float] = {}
        self.show_ghost = True

        self.imu_kind = imu
        if imu == "sim":
            self.sensor: Any = LiveSimSensor(
                rows=sensor_rows, R=sensor_R, rate_hz=cfg.imu.rate_hz,
                latency_s=SIM_IMU_LATENCY_S, seed=0, clock=self.clock, keep_truth=False,
            )
        elif imu == "real":
            # ARRIVAL stamps: the firmware sends no time. With the FSR, `FSR.v_mv`
            # comes on the SAME line with the same stamp.
            self.sensor = SerialIMUSensor(
                imu_port, self.decoder, sensor_rows, sensor_R, fmt=cfg.imu.fmt,
                clock=ArrivalClock(0.0), transport=imu_transport,
                on_text=lambda s: print(f"[IMU] {s}"),
            )
        else:
            raise ValueError(f"imu must be 'sim' or 'real', not {imu!r}")

        # With the FSR, the last element is the FSR rest level (see `prepare`).
        self.bias = np.zeros(sensor_rows.size)
        self.fsr_rest = float("nan")
        self.cal: Any = None
        self.rest_attempts: list[str] = []      # the note of each rest window
        self.rest_tilt_deg: dict[str, float] | None = None
        self.log = MeasurementLog()
        self.t0 = float("nan")
        self.t_plant = float(self.clock())
        self._ctrl_hist: deque[tuple[float, Any]] = deque([(-np.inf, self.q0.copy())])
        self._t_jog = float("nan")
        self._next_send = float("inf")
        self._last_sent = self.q0.copy()
        self._t_last_sent = float("nan")
        self.sent: list[tuple[float, Any]] = []
        self.faulted: str | None = None
        self.nis: list[float] = []
        self.applied = 0
        self.updates: list[tuple[float, Any, float]] = []
        self.meas_new: list[tuple[float, Any]] = []
        # The LAST tick's, for `teleop_log_real.RealSessionLog`:
        # (step, step stamp, z, innovation, NIS) per applied update,
        # (stamp, Contact) per FSR reading through `EKFFSR.update`,
        # (t, q rad, `send` ms) per setpoint, and the arm readings.
        self.tick_updates: list[tuple[int, float, Any, Any, float]] = []
        self.tick_contacts: list[tuple[float, Any]] = []
        self.tick_sends: list[tuple[float, Any, float]] = []
        self.tick_reads: list[Any] = []

        # ONE lock for the arm: `send` (Qt thread) and `read` (`ArmReader`'s
        # thread). `DryRunArm.read` mutates its state and has no lock of its own.
        self.arm_lock = threading.Lock()
        self.t_send_end = -float("inf")     # self.clock base; see send_if_due
        self.reader: Any = None             # an `ArmReader`, if the arm is read
        self.home_reading: Any = None       # last homing reading, API degrees
        # The pose the filter starts at rest in (`_start_at_read_pose`): model rad
        # and the median API reading it came from. None = home [0, 0, 0].
        self.start_at_read_pose = bool(start_at_read_pose)
        self.rest_q: Any = None
        self.rest_api_deg: Any = None

        # Bench trajectory. States: wait -> pass -> (pause -> pass)* -> tail ->
        # done; `aborted` if X, home or a fault cut it.
        self.traj = trajectory
        self.traj_state = "none" if trajectory is None else "wait"
        self.traj_pass = 0
        # One entry per pass (cycle): {"pass", "t_start", "t_plan_end", "outcome"},
        # absolute s on the tick clock; outcome running / complete / aborted.
        # `analyze_real_session.py` cuts the session into runs with `ticks.csv`'s
        # `traj_pass`/`traj_state` (older sessions lack this); this is the summary.
        self.passes: list[dict[str, Any]] = []
        self._t_state = float("nan")
        self.traj_clips = 0      # ticks where the plan fell outside and was clipped
        self.traj_holds = 0      # ticks where the ramp could not keep up with the plan
        # The last tick's instant, absolute s. `demo_teleop.paint_dome` compares
        # it with `t_last`, in the same base.
        self.t = float("nan")

        # Contact state of the LAST tick (map only). Same names as
        # `demo_teleop.Teleop`, because `contact_text` and `paint_dome` come from
        # there. Distances in m, negative inside; the FSR reading in `fsr_unit`,
        # rest level removed.
        self.fsr_measured: list[tuple[float, float]] = []        # (stamp, reading)
        self.corrections: list[tuple[float, bool, float]] = []   # (t, ON?, d before)
        self.plant_force = float("nan")
        self.fsr_last = float("nan")
        self.d_plant = float("nan")
        self.d_est = float("nan")
        self.n_on = 0
        self.n_off = 0
        self.t_last: tuple[float, bool] | None = None

    # -- start --------------------------------------------------------------

    def prepare(self) -> None:
        """IMU -> homing -> rest -> bias -> t0. Blocks; runs before the loop.

        Aborts (SystemExit) if the IMU sends nothing or no rest window is valid:
        an invalid calibration comes with a ZERO bias and looks like success.
        """
        if self.imu_kind == "real":
            self.sensor.start()
            if not self.sensor.wait_first(IMU_WAIT_S):
                hint = ""
                if self.fsr_row is not None and self.sensor.rejected:
                    hint = (f" ({self.sensor.rejected} lines rejected: is the firmware"
                            f" sending {FSR_KEY}? On the serial console: S_OFF,"
                            " S_F IMU_0 IMU_1 FSR, S_ON. Without FSR: --no-fsr)")
                raise SystemExit(f"the IMU sent nothing in {IMU_WAIT_S:.0f} s{hint}")
        self._home_arm()
        self._collect(SETTLE_S)           # homing samples are discarded
        if self.start_at_read_pose:
            self._start_at_read_pose()     # BEFORE the bias: it is measured against h_rest

        n_imu = self.imu_rows.size
        t_limit = float(self.clock()) + REST_TIMEOUT_S
        self.rest_attempts = []
        while True:
            t, Z = self._collect(REST_WINDOW_S)
            if len(t) < MIN_REST_SAMPLES:
                raise SystemExit(f"rest: {len(t)} samples in {REST_WINDOW_S} s,"
                                 f" {MIN_REST_SAMPLES} needed. The IMU is not sending.")
            cal = rest_bias(
                t - t[0], Z[:, :n_imu], expected_rest=self.h_rest, gyro_idx=self.gyro_idx,
                acc_idx=self.acc_idx, rest_s=np.inf, max_gyro_norm=REST_GYRO_MAX,
                min_samples=MIN_REST_SAMPLES,
            )
            # `rest_bias`'s advice ("Shorten rest_s.") is for a window at the start
            # of a log; here the window is the whole collection.
            note = str(cal.note).removesuffix(" Shorten rest_s.").rstrip(".")
            self.rest_attempts.append(note)
            if cal.valid:
                break
            if float(self.clock()) + REST_WINDOW_S > t_limit:
                raise SystemExit(
                    f"INVALID rest calibration in {len(self.rest_attempts)} windows"
                    f" of {REST_WINDOW_S:g} s ({REST_TIMEOUT_S:g} s); the last: {note}."
                    " Not continuing: the bias would be zero. The arm is not still or"
                    " the IMU is wrong.")
            print(f"rest: window {len(self.rest_attempts)} not still"
                  f" ({note.split(': ', 1)[-1].split(' (')[0]}); retrying")
        self.cal = cal
        self.bias = np.asarray(cal.bias, dtype=np.float64)
        self.rest_tilt_deg = self._rest_tilt(Z[:, :n_imu])
        if self.fsr_row is not None:
            self.bias = np.r_[self.bias, self._fsr_rest(Z[:, n_imu])]

        self.sensor.drain()
        self.t0 = float(self.clock())
        # The runner's clock is the TICK's instant (`self.t`), frozen during the
        # tick, not the wall read at each `ingest`. That is what makes the session
        # replayable bit for bit: given tick instants and each tick's samples
        # (`ticks.csv`, `samples.csv`), the filter is arithmetic.
        self.t = self.t0
        self.runner = FilterRunner(self.ekf, t0=self.t0, buffer_horizon=self.horizon,
                                   clock=_FnClock(lambda: self.t), record=False)
        self._t_jog = self.t0
        self._next_send = self.t0
        self._t_last_sent = self.t0
        self._t_state = self.t0

    def _start_at_read_pose(self) -> None:
        """Move the filter's initial state to the pose the arm READS at rest.

        Homing accepts ``HOME_TOL_DEG`` per joint, and the servos stop short of
        home by up to that much. Starting at [0, 0, 0] then charges the offset to
        the rest bias, which ``rest_bias`` measures against ``h_rest``: a constant
        joint bias for the whole session (J2 -0.8 degrees in 20261216-005432). So
        the median of ``REST_POSE_READS`` ``get_angles`` after settling becomes the
        rest pose: ``x_rest``, ``h_rest`` and ``ekf.x`` are rebuilt there
        (``rest_state``, the home equilibrium shifted by the reading, computed on a
        scratch ``MjData``: the plant, a model of the COMMAND, stays at home, and
        so do ``ctrl``, ``target`` and ``c_tendon``).
        ``P`` is untouched. The pose goes to ``meta.json`` (``rest_q_rad``, as
        ``repr``) so the replay starts from the same bits.
        """
        reads: list[Any] = []
        for _ in range(3 * REST_POSE_READS):
            with self.arm_lock:
                a = self.arm.read()
            if a is not None:
                reads.append(np.asarray(a, dtype=np.float64))
            if len(reads) >= REST_POSE_READS:
                break
            self._sleep(0.05)
        if not reads:
            raise SystemExit("no get_angles reading at rest: cannot start the filter at the"
                             " arm's pose (--init-zero starts it at [0, 0, 0])")
        api = np.median(np.array(reads), axis=0)
        q = np.asarray(self.jmap.to_model_rad(api[None, :])[0, :3], dtype=np.float64)
        f = self.filter
        x_rest, h_rest = rest_state(self.model, mj.MjData(self.model), self.model_b,
                                    self.data_b, self.ekf.dyn, self.imu_rows,
                                    f.accelerometer, q)
        self.ekf.x = x_rest.copy()
        self.x_rest, self.h_rest = x_rest, h_rest
        self.rest_q, self.rest_api_deg = q, api
        print(f"filter starts at the read pose {np.round(api[:3], 2).tolist()} degrees"
              f" ({len(reads)} reads), not [0, 0, 0]")

    def _rest_tilt(self, Z: Any) -> dict[str, float]:
        """Angle between the gravity read at rest and the model's, per link, degrees.

        What the additive bias is about to hide: right at home only, worse with
        pose. With an up-to-date mounting rotation it stays < ``MOUNTING_WARN_DEG``.
        Measured against the arm's READ-BACK pose, not [0, 0, 0]: homing accepts up
        to ``HOME_TOL_DEG`` of error (J2 -1.4 degrees in 20261215-193031 gave 0.83 /
        1.63 degrees against the model's home by itself).
        """
        expected = self.h_rest
        if self.home_reading is not None:
            q = JMAP.to_model_rad(self.home_reading)
            nv = int(self.model_b.nv)
            x = np.zeros(self.nx)
            x[:nv] = qpos_from_joints(q, self.c_tendon)[0]
            x[2 * nv:] = q[0]
            expected = self.ekf.dyn.observe(x, np.zeros(self.model_b.nu))[0][self.imu_rows]
        out: dict[str, float] = {}
        zm = np.mean(np.asarray(Z, dtype=np.float64), axis=0)
        for link in LINKS:
            i = self.decoder.indices_of([f"{link}_acc"])
            a, e = zm[i], expected[i]
            c = float(a @ e / (np.linalg.norm(a) * np.linalg.norm(e)))
            out[link] = float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))
        if self.imu_kind == "real":
            txt = ", ".join(f"{k} {v:.2f}" for k, v in out.items())
            where = "the arm's read-back pose" if self.home_reading is not None else "home"
            print(f"IMU tilt at rest, after mounting, against {where}: {txt} degrees")
            if max(out.values()) > MOUNTING_WARN_DEG:
                print(f"WARNING: more than {MOUNTING_WARN_DEG:g} degrees. If the IMUs moved,"
                      " re-fit with scripts/calibrate_imu_mounting.py: the rest bias hides"
                      " it at home and the estimate drifts with pose.")
        return out

    def _fsr_rest(self, v: Any) -> float:
        """FSR rest level (window median), in ``fsr_unit``.

        Subtracted from each reading like the IMU bias, so the threshold is "above
        rest" (the bench showed a logger-dependent floor, 142 mV). Aborts if any
        rest sample, minus that level, exceeds the threshold: the FSR was pressed
        or the level jumps, and either way the filter would read ON in the air.
        """
        level = float(np.median(v))
        worst = float(np.max(np.abs(v - level)))
        if worst > self.fsr_threshold:
            raise SystemExit(
                f"the FSR was not quiet at rest: it moved {worst:.1f}"
                f" {self.fsr_unit} from its median {level:.1f}, threshold"
                f" {self.fsr_threshold:g}. Not continuing: it would read ON untouched."
            )
        self.fsr_rest = level
        print(f"FSR at rest: {level:.1f} {self.fsr_unit} (subtracted; worst deviation"
              f" {worst:.1f}, ON threshold {self.fsr_threshold:g} {self.fsr_unit} above rest)")
        return level

    def _home_arm(self) -> None:
        """Homing to [0, 0, 0] at speed 30, and NOT continuing until SEEN arriving.

        Sent like the notebook (``sync_send_angles`` if the transport has it, a
        plain ``send`` otherwise), but **that call is no confirmation**: in
        pymycobot 4.0.7 it returns as soon as ``is_moving()`` reads 0, and always
        returns 1. With ~0.4 s of firmware queue the first ``is_moving()`` can come
        before the arm starts. Arrival is verified separately (``_wait_home``).
        """
        # `check_setpoint`, not `to_api_deg`: `sync_send_angles` bypasses `send`.
        api = self.jmap.check_setpoint(self.q0)
        print(f"homing to {api[:3].tolist()} degrees, speed {HOMING_SPEED} ...")
        mc = getattr(self.arm, "mc", None)
        if mc is not None and hasattr(mc, "sync_send_angles"):
            mc.sync_send_angles([float(d) for d in api], HOMING_SPEED)
        else:
            self.arm.send(self.q0, speed=HOMING_SPEED)
        self._wait_home(api)

    def _wait_home(self, api: Any) -> None:
        """Read angles until all three joints are within HOME_TOL_DEG of ``api`` for
        HOME_STABLE_READS reads in a row; abort after HOME_TIMEOUT_S. Several
        reads, not one: they cover the ~0.4 s before the arm starts and a lone good
        read mid-motion. A bad ``get_angles`` reply counts as "no reading".
        """
        t_end = float(self.clock()) + HOME_TIMEOUT_S
        good = 0
        last: Any = None
        while good < HOME_STABLE_READS:
            if float(self.clock()) > t_end:
                seen = ("no valid get_angles reading" if last is None else
                        f"last error {np.max(np.abs(last[:3] - api[:3])):.1f} degrees,"
                        f" angles {np.round(last[:3], 1).tolist()}")
                raise SystemExit(
                    f"the arm did NOT reach home in {HOME_TIMEOUT_S:.0f} s ({seen})."
                    f" Not continuing. Tolerance {HOME_TOL_DEG} degrees per joint."
                )
            self._sleep(HOME_POLL_S)
            with self.arm_lock:
                a = self.arm.read()
            self.home_reading = None if a is None else np.asarray(a, dtype=np.float64)
            if a is None:
                good = 0
                continue
            last = np.asarray(a, dtype=np.float64)
            err = float(np.max(np.abs(last[:3] - api[:3])))
            good = good + 1 if err <= HOME_TOL_DEG else 0
        print(f"at home: {np.round(last[:3], 2).tolist()} degrees"
              f" (error {np.max(np.abs(last[:3] - api[:3])):.2f})")

    def _collect(self, seconds: float) -> tuple[Any, Any]:
        """Gather ``seconds`` of raw samples. -> (absolute t, Z without bias removed)."""
        t_end = float(self.clock()) + seconds
        ts: list[float] = []
        zs: list[Any] = []
        while float(self.clock()) < t_end:
            self._advance_plant(float(self.clock()))
            batch = self.sensor.drain()
            self.log.extend(batch)
            for m in batch:
                ts.append(float(m.timestamp))
                zs.append(np.asarray(m.z, dtype=np.float64))
            self._sleep(0.02)
        Z = np.array(zs) if zs else np.empty((0, self.sensor_rows.size))
        return np.array(ts), Z

    # -- keyboard (same interface as Teleop) ----------------------------------

    def on_key(self, code: int) -> None:
        """A non-joint key (level, M, X, P, O). Joint keys from the window go
        through ``demo_teleop.press``/``release``. The ``KEYMAP`` branch is for
        callers WITHOUT release events: with the real arm it takes ONE step and
        never latches a joint."""
        if code in base.KEYMAP:
            idx, sign = base.KEYMAP[code]
            if self.step_mode or self.real_arm:
                self.nudge(idx, sign)
            else:
                self.held[idx] = sign
        elif code in base.KEYS_LEVEL:
            self.level = base.KEYS_LEVEL[code]
        elif code == base.KEY_STEP_MODE:
            self.step_mode = not self.step_mode
            self.held.clear()
        elif code == base.KEY_STOP:
            self.stop()
        elif code == base.KEY_GHOST:
            self.show_ghost = not self.show_ghost
        elif code == base.KEY_HOME:
            self.home()

    @property
    def jog_rad_s(self) -> float:
        """The level's speed, capped at the slew: the target never runs ahead of
        the setpoint, so on release the arm stops where it was going."""
        return min(base.LEVELS[self.level][0], self.slew_rad_s)

    @property
    def step_deg(self) -> float:
        return base.LEVELS[self.level][1]

    def set_target(self, idx: int, value_rad: float) -> None:
        """A joint's target, clipped to ``ctrlrange`` and then to the J3(J2)
        envelope. Raising link1 with link2 high LOWERS link2's target: the whole
        vector moves, not only joint ``idx``."""
        lo, hi = self.ctrl_range[idx]
        self.target[idx] = float(np.clip(value_rad, lo, hi))
        self.target[:] = self.jmap.clamp_rad(self.target)

    def nudge(self, idx: int, sign: float) -> None:
        self.set_target(idx, self.target[idx] + sign * np.deg2rad(self.step_deg))

    def stop(self) -> None:
        """Stop where the SETPOINT is; the arm gets there ~0.4 s later. A running
        trajectory is aborted."""
        self._abort_trajectory()
        self.held.clear()
        self.target[:] = self.ctrl

    def home(self) -> None:
        self._abort_trajectory()
        self.held.clear()
        self.target[:] = self.q0

    @property
    def traj_active(self) -> bool:
        return self.traj_state in ("wait", "pass", "pause", "tail")

    @property
    def traj_done(self) -> bool:
        """The whole plan finished, tail included: the loop may close."""
        return self.traj_state == "done"

    def _abort_trajectory(self) -> None:
        if self.traj_active:
            print(f"\ntrajectory ABORTED in pass {self.traj_pass} ({self.traj_state})")
            self.traj_state = "aborted"
            if self.passes and self.passes[-1]["outcome"] == "running":
                self.passes[-1]["outcome"] = "aborted"

    def _follow_trajectory(self, now: float) -> None:
        """The target comes from the plan; joint keys do not count.

        The setpoint still goes through the usual ramp, envelope and guard: the
        plan proposes, it does not command. ``traj_holds`` counts ticks where the
        ramp held it back, ``traj_clips`` points clipped; both go to the log,
        because a distorted pass is not the plan.
        """
        tr = self.traj
        assert tr is not None
        if self.traj_state == "wait" and now - self._t_state >= START_WAIT_S:
            self.traj_state, self._t_state, self.traj_pass = "pass", now, 1
            self.passes.append({"pass": 1, "t_start": now, "t_plan_end": None,
                                "outcome": "running"})
            print(f"trajectory: pass 1 of {tr.repetitions}")
        elif self.traj_state == "pause" and now - self._t_state >= PASS_PAUSE_S:
            self.traj_state, self._t_state = "pass", now
            self.traj_pass += 1
            self.passes.append({"pass": self.traj_pass, "t_start": now, "t_plan_end": None,
                                "outcome": "running"})
            print(f"trajectory: pass {self.traj_pass} of {tr.repetitions}")
        elif self.traj_state == "tail" and now - self._t_state >= TAIL_S:
            self.traj_state = "done"
            print("trajectory: finished")
        if self.traj_state != "pass":
            return
        t_plan = (now - self._t_state) * tr.pace
        q = tr.sample(t_plan)
        legal = self.jmap.clamp_rad(np.clip(q, self.ctrl_range[:, 0], self.ctrl_range[:, 1]))
        if np.max(np.abs(legal - q)) > 1e-9:
            self.traj_clips += 1
        self.target[:] = legal
        if t_plan >= tr.duration:
            last = self.traj_pass >= tr.repetitions
            self.traj_state, self._t_state = ("tail" if last else "pause"), now
            self.passes[-1].update(t_plan_end=now, outcome="complete")

    def fault(self, why: str) -> None:
        """Stop sending setpoints for the rest of this session."""
        self.faulted = why
        self.stop()

    # -- one tick -------------------------------------------------------------

    def jog(self, now: float) -> None:
        """Target from the active keys, setpoint ramped towards the target.

        With REAL elapsed time, not 1/60 (the QTimer is not exact), capped at 0.1 s
        so a UI stall is not a jump."""
        el = min(max(0.0, now - self._t_jog), 0.1)
        self._t_jog = now
        if self.traj_active:
            self._follow_trajectory(now)
        else:
            for idx, sign in self.held.items():
                self.set_target(idx, self.target[idx] + sign * self.jog_rad_s * el)
        step = self.slew_rad_s * el
        nxt = slew_limit(self.ctrl, self.target, step)
        self.ctrl[:] = self._inside_envelope(self.ctrl, nxt, step)
        if self.traj_state == "pass" and np.max(np.abs(self.ctrl - self.target)) > 1e-9:
            self.traj_holds += 1
        self._ctrl_hist.append((now, self.ctrl.copy()))

    def _inside_envelope(self, prev: Any, nxt: Any, step: float) -> Any:
        """``nxt`` inside the envelope, without exceeding ``step`` per joint.

        Needed even with the target inside: ``slew_limit`` moves each joint on its
        own, and the path between two envelope points can leave it. Clipping
        ``nxt`` fixes it almost always, but the table has local slopes above 1
        (1.76 between J2 = 56 and 59 degrees), where the clip could move link2 more
        than ``step`` and trip ``_guard``. Then link1 holds and only link2 is
        clipped, towards ``prev``'s interval; that step is always possible.
        """
        c = self.jmap.clamp_rad(nxt)
        env = self.jmap.coupled
        if env is None or np.max(np.abs(c - prev)) <= step + 1e-12:
            return c
        held = np.array(nxt, dtype=np.float64)
        kd = self.jmap.api_ids.index(env.driver_api_id)
        held[kd] = prev[kd]
        return self.jmap.clamp_rad(held)

    def send_if_due(self, now: float) -> None:
        """At most STREAM_RATE_HZ, only if the setpoint changed, no bursts."""
        if self.faulted is not None or now < self._next_send:
            return
        period = 1.0 / STREAM_RATE_HZ
        self._next_send += period
        if self._next_send <= now:
            self._next_send = now + period       # a delay is skipped, not repaid
        if np.array_equal(self.ctrl, self._last_sent):
            return
        q = self.ctrl.copy()
        self._guard(q, now)
        # `send`'s duration is what the Qt tick waits: with `ArmReader` running, an
        # unanswered `get_angles` holds the lock up to 0.15 s. Measured in WALL time.
        t_a = time.perf_counter()
        with self.arm_lock:
            self.arm.send(q, speed=STREAM_SPEED)
            # Under the lock: `ArmReader` waits SEND_GUARD_S after this (a
            # `get_angles` right after a send fails and stalls).
            self.t_send_end = float(self.clock())
        send_ms = 1e3 * (time.perf_counter() - t_a)
        self._last_sent = q
        self._t_last_sent = now
        self.sent.append((now, q))
        self.tick_sends.append((now, q, send_ms))

    def _guard(self, q: Any, now: float) -> None:
        """The last guard before the port. If it trips, the code above is broken:
        it raises and the loop stops sending."""
        lo, hi = self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        if np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9):
            raise RuntimeError(f"setpoint outside ctrlrange: {q}")
        allowed = self.slew_rad_s * max(now - self._t_last_sent, 1.0 / STREAM_RATE_HZ)
        if np.max(np.abs(q - self._last_sent)) > allowed * 1.05 + 1e-9:
            raise RuntimeError(
                f"setpoint step {np.max(np.abs(q - self._last_sent)):.4f} rad >"
                f" {allowed:.4f} allowed by the {self.slew_rad_s} rad/s cap"
            )

    def _plant_ctrl(self, t: float) -> Any:
        """The setpoint the plant sees at ``t - plant_delay_s``, INTERPOLATED.

        History has one point per tick (60 Hz) and the plant asks per step
        (500 Hz). Holding the last point added up to a tick of lag (``--plant-delay``
        measured 411 ms instead of 395); interpolating makes the added lag exactly
        ``plant_delay_s``.
        """
        t_seen = t - self.plant_delay_s
        hist = self._ctrl_hist
        # After pruning, hist[0] is the last point <= t_seen and hist[1], if any,
        # the first one after it.
        while len(hist) >= 2 and hist[1][0] <= t_seen:
            hist.popleft()
        ta, qa = hist[0]
        if len(hist) == 1 or not np.isfinite(ta):
            return qa
        tb, qb = hist[1]
        return qa + (t_seen - ta) / (tb - ta) * (qb - qa)

    def _advance_plant(self, now: float) -> None:
        """Integrate the plant up to ``now``. In ``sim`` mode the IMU samples it."""
        n = int((now - self.t_plant) / self.dt)
        if n > MAX_PLANT_STEPS:
            self.t_plant += (n - MAX_PLANT_STEPS) * self.dt   # time skipped, not physics
            n = MAX_PLANT_STEPS
        for _ in range(max(n, 0)):
            self.data.ctrl[:3] = self._plant_ctrl(self.t_plant + self.dt)
            mj.mj_step(self.model, self.data)
            self.t_plant += self.dt
            if self.imu_kind == "sim":
                self.sensor.poll(self.t_plant, self.data.sensordata)

    def step(self, now: float) -> tuple[Any, Any]:
        """Plant up to ``now``, drain, subtract bias, filter. -> (plant, h(x_hat)).

        Same order as the sim demo: drain and ingest ONCE per tick, then
        ``advance_to_safe``. ``SensorError`` propagates; the loop turns it into
        ``fault``."""
        assert self.runner is not None, "prepare() before the loop"
        self.updates = []
        self.meas_new = []
        self.fsr_measured = []
        self.t = now
        self._advance_plant(now)
        batch = self.sensor.drain()
        self.log.extend(batch)
        for m in batch:
            z = np.asarray(m.z, dtype=np.float64) - self.bias
            self.meas_new.append((float(m.timestamp), z))
            if self.fsr_row is not None:
                self.fsr_measured.append((float(m.timestamp), float(z[-1])))
                self.fsr_last = float(z[-1])
            mc = Measurement(z=z, timestamp=m.timestamp, rows=m.rows, R=m.R, source=m.source)
            # The return value is NOT used: `wrap_update` counts every update.
            self.runner.ingest(mc)
        self.runner.advance_to_safe(now)
        # Stamp = the filter STEP it was applied at, which is the sample's.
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
        y_est = h_dyn(self.ekf.x, np.zeros(self.model_b.nu), self.model_b, self.data_b)
        return y_plant, y_est[self.imu_rows]

    def _contact(self) -> None:
        """The tick's contact state, as ``demo_teleop.Teleop._contact``.

        Here the plant is the COMMAND model: its ``d`` says where the setpoint put
        the dome, not where it is. Its force is plotted only in the dry run; with
        the real FSR it would be N against mV, so it stays NaN (a gap, not a zero
        that looks "free").
        """
        assert self.geo is not None and self.runner is not None
        nv = int(self.model_b.nv)
        x_plant = np.zeros(self.nx)
        x_plant[:nv] = np.asarray(self.data.qpos[:nv], dtype=np.float64)
        self.d_plant = self.geo.distance(x_plant)[0]
        self.d_est = self.geo.distance(self.ekf.x)[0]
        if self.fsr_row is not None and self.imu_kind == "sim":
            self.plant_force = float(self.data.sensordata[self.fsr_row_plant])
        self.corrections = []
        self.tick_contacts = []
        if isinstance(self.ekf, EKFFSR):
            for c in self.ekf.take_contacts():
                # ALL go to the log, including OFF without a correction: they say
                # the FSR was read and the filter did nothing.
                self.tick_contacts.append((self.runner.t0 + c.step * self.dt, c))
                if c.innovation is None:
                    continue
                t_c = self.runner.t0 + c.step * self.dt
                self.corrections.append((t_c, c.in_contact, c.d_before))
                self.n_on += c.in_contact
                self.n_off += not c.in_contact
                self.t_last = (t_c, c.in_contact)

    def tick(self, now: float) -> tuple[Any, Any]:
        self.tick_sends = []
        self.tick_reads = self.reader.drain() if self.reader is not None else []
        self.jog(now)
        self.send_if_due(now)
        return self.step(now)

    @property
    def q_true(self) -> Any:
        """Joints of the COMMAND MODEL (rad). The panel labels it 'plant'."""
        return np.asarray(self.data.qpos[:3], dtype=np.float64)

    @property
    def q_est(self) -> Any:
        return np.asarray(self.ekf.x[:3], dtype=np.float64)

    def ghost_data(self) -> Any:
        """x_hat in an MjData, with mj_forward, to draw the ghost."""
        nv = self.model_b.nv
        self.data_b.qpos[:nv] = self.ekf.x[:nv]
        self.data_b.qvel[:nv] = self.ekf.x[nv : 2 * nv]
        if self.model_b.na:
            self.data_b.act[:] = self.ekf.x[2 * nv :]
        mj.mj_forward(self.model_b, self.data_b)
        return self.data_b

    # -- output ---------------------------------------------------------------

    def save(self, out: Path) -> Path:
        """Raw IMU CSV, setpoints and summary in ``out``, the session folder."""
        out.mkdir(parents=True, exist_ok=True)
        src = self.sensor.name
        if self.imu_kind == "real":
            # `decoder.b` stayed zero (the bias is subtracted separately), so
            # `to_raw` reconstructs EVERY sample exactly. With the FSR, `keys` ends
            # in `FSR.v_mv`: the raw voltage, rest level not subtracted.
            self.log.save_csv(out / "imu_raw.csv", src, t_ref=self.t0,
                              column_names=list(self.decoder.keys),
                              transform=self.decoder.to_raw)
        else:
            self.log.save_csv(out / "imu_sim.csv", src, t_ref=self.t0,
                              column_names=self.decoder.column_names())
        t_s = np.array([t for t, _ in self.sent]) - self.t0
        q_s = np.array([q for _, q in self.sent]).reshape(-1, 3)
        np.savez(out / "commands.npz", t=t_s, q_rad=q_s,
                 api_deg=self.jmap.to_api_deg(q_s) if len(q_s) else np.empty((0, 4)))
        lines = [
            f"arm: {self.arm.name}",
            f"imu: {self.imu_kind}  plant_delay_s: {self.plant_delay_s}"
            f"  slew_rad_s: {self.slew_rad_s}  horizon_s: {self.horizon}",
            f"bias ({'valid' if self.cal is not None and self.cal.valid else 'NONE'}): "
            f"{np.array2string(self.bias, precision=5)}",
            f"steps {self.runner.steps if self.runner else 0}  applied {self.applied}"
            f"  discarded {self.runner.discarded if self.runner else 0}"
            f"  sends {len(self.sent)}",
            f"fault: {self.faulted}",
            f"prop: {self.prop}  fsr: {'yes' if self.fsr_row is not None else 'no'}",
            "filter rest pose: " + ("home [0, 0, 0]" if self.rest_api_deg is None else
                                    f"read {np.round(self.rest_api_deg[:3], 2).tolist()} deg"),
        ]
        if self.fsr_row is not None:
            lines.append(f"fsr rest level {self.fsr_rest:.2f} {self.fsr_unit}"
                         f"  threshold {self.fsr_threshold:g} {self.fsr_unit} above rest")
        if self.geo is not None:
            lines.append(f"contact corrections ON {self.n_on}  OFF {self.n_off}")
        if self.traj is not None:
            lines.append(f"trajectory {self.traj.name}  pace {self.traj.pace:.3f}"
                         f"  pass {self.traj_pass}/{self.traj.repetitions}"
                         f"  state {self.traj_state}  clipped {self.traj_clips}"
                         f"  slew-limited {self.traj_holds}")
            for p in self.passes:
                end = p["t_plan_end"]
                lines.append(f"  pass {p['pass']}: {p['outcome']}, start"
                             f" {p['t_start'] - self.t0:.2f} s, plan end "
                             + ("-" if end is None else f"{end - self.t0:.2f} s"))
        if self.nis:
            lines.append(f"NIS median {np.median(self.nis):.2f}  mean {np.mean(self.nis):.2f}"
                         f"  (n = {len(self.nis)}, target {self.imu_rows.size})")
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def run(teleop: TeleopReal, with_plots: bool, with_panel: bool, log: Any = None) -> None:
    """The loop: ``demo_teleop.run``'s, on the wall clock, in the same single window.

    ``log``: a ``teleop_log_real.RealSessionLog`` recording each tick. ANY tick
    exception stops the setpoints and closes the loop the normal way: PyQt5
    ABORTS the process on an exception escaping a slot, and then the ``finally``
    that saves the session does not run. With a log, the traceback goes to
    ``meta.json``."""
    from pyqtgraph.Qt import QtCore, QtWidgets

    from erp.viz.ghost import draw_ghost

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    # Ctrl-C: Qt swallows KeyboardInterrupt. The tick returns to Python 60 times a
    # second, so the handler runs.
    signal.signal(signal.SIGINT, lambda *_: app.quit())

    plots = None
    if with_plots:
        from erp.viz.live import LivePlots

        plots = LivePlots(
            links=list(LINKS),
            joint_labels=list(base.JOINT_NAMES),
            nis_target=float(teleop.imu_rows.size),
            kinds=[("acc", "m/s^2", (-20.0, 20.0)), ("gyro", "rad/s", GYRO_RANGE)],
            truth_label="command model",
            title=f"blind EKF vs setpoint ({teleop.arm.name}, imu {teleop.imu_kind})",
            # With a map, the fourth window (also with `--no-fsr`: there the
            # estimate goes inside and nothing pulls it out).
            contact=None if teleop.geo is None else (teleop.fsr_threshold, teleop.pen_on),
            contact_units=teleop.fsr_unit,
            **({} if teleop.fsr_unit == "N" else {"contact_range": FSR_RANGE_MV}),
            show=False,
        )
    panel = base.build_panel(teleop) if with_panel else None

    cols = teleop.plot_cols
    state: dict[str, Any] = {"frame": 0}
    # The check compares plant and ghost body by body, to catch a wiring error.
    # It needs both at the SAME pose, but the filter now starts at the READ pose
    # (`_start_at_read_pose`) and the plant at home: so check with the ghost at
    # the home start (`filter.x_rest`), put the estimate back, and report the
    # read-pose offset apart. `ekf.x` is restored as the same object.
    x_live = teleop.ekf.x
    try:
        teleop.ekf.x = teleop.filter.x_rest.copy()
        err0 = base._check_ghost_starts_on_the_arm(teleop)
    finally:
        teleop.ekf.x = x_live
    print(f"ghost on the plant at the home start: {err0:.1e} m apart")
    if teleop.rest_api_deg is not None:
        print(f"the estimate starts at the read pose instead, joints"
              f" {np.round(np.rad2deg(teleop.ekf.x[:3] - teleop.filter.x_rest[:3]), 2).tolist()}"
              " degrees from home")
    print(base.HELP)
    if teleop.real_arm:
        print("  REAL ARM: joint keys move ONLY while held; release, switching window\n"
              "  or X stops. The arm arrives ~0.4 s later. The emergency stop is the\n"
              "  power switch.\n")

    window = base.open_window(
        teleop,
        title=f"teleop REAL -- blind EKF vs setpoint ({teleop.arm.name}, imu {teleop.imu_kind})",
        plots=plots, panel=panel,
    )
    view = window.view

    def ghost(scn: Any) -> None:
        if teleop.show_ghost:
            draw_ghost(scn, teleop.model_b, teleop.ghost_data(), append=True)
            if teleop.geo is not None:
                base.paint_dome(scn, teleop)

    def tick() -> None:
        # After a fault Qt may still fire the timer before quitting: not one more
        # tick, not one more setpoint.
        if window.closed or teleop.faulted is not None:
            app.quit()
            return
        try:
            _tick()
        except Exception as e:
            # SensorError (dead reader), RuntimeError (the guard) or a bug: in all
            # three cases no further setpoint leaves.
            teleop.fault(f"{type(e).__name__}: {e}")
            print(f"\nFAULT, no more setpoints: {teleop.faulted}")
            if log is not None:
                log.error(traceback.format_exc())
            app.quit()

    def _tick() -> None:
        t_start = time.perf_counter()
        now = float(teleop.clock())
        y_plant, y_est = teleop.tick(now)
        if log is not None:
            log.tick(teleop, 1e3 * (time.perf_counter() - t_start))
        if teleop.traj_done:
            app.quit()
            return

        runner = teleop.runner
        view.texts["bottom_left"] = (
            f"{base.mode_text(teleop)}\n"
            f"IMU applied {teleop.applied}  discarded "
            f"{runner.discarded if runner else 0}  setpoints {len(teleop.sent)}"
            + _trajectory_text(teleop)
        )
        every = max(1, round(base.RENDER_HZ / base.PLOT_HZ))
        if teleop.geo is not None and state["frame"] % every == 0:
            view.texts["top_right"] = base.contact_text(
                teleop, threshold=teleop.fsr_threshold, unit=teleop.fsr_unit
            )
        view.render(ghost)
        if panel is not None:
            panel.refresh()

        if plots is not None:
            t_rel = now - teleop.t0
            plots.push_plant(t_rel, y_plant[cols], teleop.q_true)
            plots.push_estimate(t_rel, y_est[cols], teleop.q_est)
            for t_m, z in teleop.meas_new:
                plots.push_measurement(t_m - teleop.t0, z[cols])
            for t_m, _, nis in teleop.updates:
                plots.push_nis(t_m - teleop.t0, nis)
            if plots.contact is not None:
                plots.contact.push_state(t_rel, teleop.plant_force,
                                         teleop.d_plant, teleop.d_est)
                for t_m, f in teleop.fsr_measured:
                    plots.contact.push_measurement(t_m - teleop.t0, f)
                for t_c, on, d in teleop.corrections:
                    plots.contact.push_correction(t_c - teleop.t0, on, d)
        state["frame"] += 1
        if plots is not None and state["frame"] % every == 0:
            plots.redraw()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(int(1000.0 / base.RENDER_HZ))
    try:
        app.exec() if hasattr(app, "exec") else app.exec_()
    finally:
        timer.stop()
        # Closing the window is also stopping: nothing more goes to the port.
        if teleop.faulted is None:
            teleop.fault("end of session")
        if not window.closed:
            window.close()


def _trajectory_text(teleop: TeleopReal) -> str:
    """One line with the bench plan's state, or nothing without a plan."""
    tr = teleop.traj
    if tr is None:
        return ""
    return (f"\ntrajectory {Path(tr.name).name}: {teleop.traj_state}, pass"
            f" {teleop.traj_pass}/{tr.repetitions}, pace {tr.pace:.2f}  (X aborts)")


CHECKLIST = """
  REAL ARM. Before continuing:
    - zero calibration is done (robot and model zeros agree);
    - nothing and nobody is within the arm's reach;
    - one hand on the power switch: it is the emergency stop;
    - the arm will HOME to [0, 0, 0] at speed 30, from wherever it is.
"""
CHECKLIST_FSR = """\
    - the FSR adapter is mounted. NEITHER ctrlrange NOR the envelope know about the
      floor or the stairs: the dome can go below the table. To touch, approach
      at a fine level (keys 3-5) or in step mode (M).
"""


def constants() -> dict[str, Any]:
    """This module's constants that define the session, for ``meta.json``."""
    return {
        "SIG_ALPHA": SIG_ALPHA, "SIG_ACT_BLIND": SIG_ACT_BLIND, "SIG_CM": SIG_CM,
        "HUBER_K": HUBER_K, "ACC_MODEL": ACC_MODEL,
        "P0_DIAG": [float(v) for v in P0_DIAG], "REST_GYRO_MAX": REST_GYRO_MAX,
        "STREAM_RATE_HZ": STREAM_RATE_HZ, "STREAM_SPEED": STREAM_SPEED,
        "HOMING_SPEED": HOMING_SPEED, "SETTLE_S": SETTLE_S, "REST_WINDOW_S": REST_WINDOW_S,
        "REST_POSE_READS": REST_POSE_READS,
        "REST_TIMEOUT_S": REST_TIMEOUT_S,
        "SLEW_RAD_S": SLEW_RAD_S, "SIM_IMU_LATENCY_S": SIM_IMU_LATENCY_S,
        "PEN_ON_M": base.PEN_ON_M, "FSR_THRESHOLD_N": base.FSR_THRESHOLD_N,
        "SIG_FSR_N": base.SIG_FSR_N, "SIG_FSR_MV": SIG_FSR_MV,
        "FILTER_LIMITS": base.FILTER_LIMITS, "RENDER_HZ": base.RENDER_HZ,
        "PACE_MARGIN": PACE_MARGIN, "START_WAIT_S": START_WAIT_S,
        "PASS_PAUSE_S": PASS_PAUSE_S, "TAIL_S": TAIL_S,
        "SWEEP_AMP_DEG": list(SWEEP_AMP_DEG), "SWEEP_PERIOD_S": SWEEP_PERIOD_S,
    }


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--arm", choices=("dry", "real"), default="dry",
                    help="dry = DryRunArm with the measured lag (default); real = pymycobot")
    ap.add_argument("--arm-port", default=None, help="e.g. COM6; required with --arm real")
    ap.add_argument("--imu", choices=("sim", "real"), default="sim",
                    help="sim = LiveSimSensor on the plant (default); real = Teensy")
    ap.add_argument("--imu-port", default=cfg.imu.port, help=f"default {cfg.imu.port}")
    ap.add_argument("--plant-delay", action="store_true",
                    help=f"the plant sees the setpoint {cfg.imu.arm_lag_s} s late (arm_lag_s)")
    ap.add_argument("--slew", type=float, default=SLEW_RAD_S,
                    help=f"setpoint cap in rad/s (default {SLEW_RAD_S};"
                         f" max {SLEW_MAX_REAL} with the real arm)")
    ap.add_argument("--prop", choices=PROPS, default="none",
                    help="fsr = the FSR adapter with the floor as a map; fsr_stairs = the"
                         " same with the measured real stairs. The FSR enters the filter"
                         " (EKFFSR) as ON/OFF")
    ap.add_argument("--no-fsr", action="store_true",
                    help="with --prop fsr/fsr_stairs: the filter has the map but does NOT"
                         " get the FSR. The falsification: the estimate enters the solid"
                         " and nothing pulls it out")
    ap.add_argument("--fsr-threshold-mv", type=float, default=FSR_THRESHOLD_MV,
                    help=f"with --imu real: FSR ON threshold in mV above rest"
                         f" (default {FSR_THRESHOLD_MV:g}, NOT measured on the arm). In the"
                         f" dry run the threshold is {base.FSR_THRESHOLD_N:g} N")
    ap.add_argument("--no-plots", action="store_true", help="without the live plots")
    ap.add_argument("--no-panel", action="store_true", help="without the control panel")
    ap.add_argument("--no-save", action="store_true", help="do not save the session")
    ap.add_argument("--save", action="store_true",
                    help="also save a dry run with no hardware (--arm dry --imu sim)")
    ap.add_argument("--trajectory", default=None,
                    help="bench plan: 'sweep' (T0, no contact) or a CSV t,j1..j4 in API"
                         " degrees, e.g. data/processed/stair_plan.csv. Joint keys do not"
                         " move; X or home abort it")
    ap.add_argument("--contact", type=float, nargs="?", const=CONTACT_MM, default=0.0,
                    metavar="MM",
                    help=f"with a CSV --trajectory and --prop fsr_stairs: push every"
                         f" stop of the plan MM lower (default {CONTACT_MM:g}, at most"
                         f" {CONTACT_MAX_MM:g}) so the dome presses and the FSR fires")
    ap.add_argument("--init-zero", action="store_true",
                    help="start the filter at home [0, 0, 0] as before 2026-12-16, not at"
                         " the pose read after homing (A/B comparisons)")
    ap.add_argument("--repetitions", type=int, default=1,
                    help="passes of the plan, back to home between passes (default 1)")
    ap.add_argument("--read-hz", type=float, default=READ_HZ,
                    help=f"get_angles in a thread, rounded to 25/n Hz (default {READ_HZ:g})")
    ap.add_argument("--no-readback", action="store_true",
                    help="do not read the arm during the loop (the session cannot be scored)")
    ap.add_argument("--read-is-moving", action="store_true",
                    help="also request is_moving every 1 s. Off by default: a failing"
                         " request stalls the loop ~0.2 s (teleop_log_real.py)")
    args = ap.parse_args(argv)

    if args.contact:
        if not 0.0 < args.contact <= CONTACT_MAX_MM:
            ap.error(f"--contact between 0 and {CONTACT_MAX_MM:g} mm")
        if args.trajectory is None or args.trajectory == "sweep":
            ap.error("--contact needs a CSV --trajectory, e.g. data/processed/stair_plan.csv")
        # The stops are on the stairs: a map without them would read the press
        # as contact with nothing.
        if args.prop != "fsr_stairs":
            ap.error("--contact needs --prop fsr_stairs")
    with_fsr = args.prop in base.FSR_PROPS
    if args.no_fsr and not with_fsr:
        ap.error(f"--no-fsr only makes sense with --prop {' / '.join(base.FSR_PROPS)}")
    if args.fsr_threshold_mv <= 0.0:
        ap.error("--fsr-threshold-mv must be > 0")
    real_arm = args.arm == "real"
    if real_arm and not args.arm_port:
        ap.error("--arm real needs --arm-port (e.g. COM6)")
    if with_fsr:
        print(f"prop: {args.prop} ({base.PROP_MODELS[args.prop].name}). It is the filter's"
              " MAP; its dynamics stay contact-free.")
        source = "the plant's <touch>" if args.imu == "sim" else FSR_KEY
        thr = (f"{base.FSR_THRESHOLD_N:g} N" if args.imu == "sim"
               else f"{args.fsr_threshold_mv:g} mV")
        print("FSR: " + ("NOT given to the filter (--no-fsr)." if args.no_fsr else
                         f"enters EKFFSR as ON/OFF ({source}), threshold {thr} above rest."))
    jmap = jmap_with_envelope(real_arm)     # with the real arm, before asking 'yes'
    traj = None
    if args.trajectory is not None:
        # Before asking 'yes': a plan that fails must not open the port.
        traj = load_trajectory(args.trajectory, jmap, args.slew, args.repetitions,
                               contact_mm=args.contact, prop=args.prop)
        d_min = check_trajectory(traj, args.prop)
        print(f"trajectory {traj.name}: {len(traj.t)} points, {traj.duration:.1f} s of"
              f" plan, pace {traj.pace:.3f} ({traj.duration / traj.pace:.1f} s per pass),"
              f" {traj.repetitions} pass(es)"
              + ("" if np.isnan(d_min) else
                 f"; minimum dome-solid distance in the MODEL {d_min * 1e3:.1f} mm"))
    elif args.repetitions != 1:
        ap.error("--repetitions only makes sense with --trajectory")
    hardware = real_arm or args.imu == "real"
    save = (hardware or args.save) and not args.no_save
    folder = (repo_root() / "data" / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S")
              if save else None)
    if real_arm:
        print(CHECKLIST + (CHECKLIST_FSR if with_fsr else ""))
        if input("  Type 'yes' to continue: ").strip().lower() != "yes":
            print("cancelled, nothing moved")
            return 1
        arm: ArmInterface = MyPalletizerArm(args.arm_port, jmap, speed=STREAM_SPEED,
                                            blocking_send=False)
    else:
        arm = DryRunArm(jmap, latency_s=cfg.imu.arm_lag_s)

    with arm:
        teleop = TeleopReal(
            arm=arm, real_arm=real_arm, imu=args.imu, imu_port=args.imu_port,
            plant_delay_s=cfg.imu.arm_lag_s if args.plant_delay else 0.0,
            slew_rad_s=args.slew, prop=args.prop, fsr=with_fsr and not args.no_fsr,
            fsr_threshold_mv=args.fsr_threshold_mv, trajectory=traj,
            start_at_read_pose=not args.init_zero,
        )
        log = None
        try:
            teleop.prepare()
            print(f"valid rest bias ({teleop.cal.note}); t0 set, starting the loop")
            # The reader is built BEFORE the log (which records its rate) but
            # started AFTER: `RealSessionLog` asks the firmware version on the
            # same port.
            if not args.no_readback:
                from teleop_log_real import ArmReader

                teleop.reader = ArmReader(arm, teleop.arm_lock, hz=args.read_hz,
                                          send_period=1.0 / STREAM_RATE_HZ,
                                          t0=teleop.t0, clock=teleop.clock,
                                          slow=("is_moving",) if args.read_is_moving else (),
                                          last_send=lambda: teleop.t_send_end)
            if folder is not None:
                from teleop_log_real import RealSessionLog

                log = RealSessionLog(folder, teleop, args=vars(args), argv=sys.argv,
                                     constants=constants(), root=repo_root())
                print(f"recording the session in {folder}")
            if teleop.reader is not None:
                teleop.reader.start()
                print(f"reading the arm at {teleop.reader.hz:.2f} Hz"
                      f" (slow: {', '.join(teleop.reader.slow) or 'none'})")
            run(teleop, with_plots=not args.no_plots, with_panel=not args.no_panel, log=log)
        finally:
            # The reader first: it must release the lock before `with arm` closes
            # the port.
            if teleop.reader is not None:
                teleop.reader.stop()
            if teleop.faulted is None:
                teleop.fault("exit")
            if teleop.imu_kind == "real":
                teleop.sensor.stop()
            if folder is not None and teleop.runner is not None:
                where = teleop.save(folder)
                if log is not None:
                    log.close(teleop, teleop.faulted)
                print(f"session saved in {where}")

    runner = teleop.runner
    print(f"\n=== real teleop (arm = {args.arm}, imu = {args.imu},"
          f" plant_delay = {teleop.plant_delay_s} s, prop = {args.prop}"
          f"{', no FSR' if args.no_fsr else ''}) ===")
    print(f"{runner.steps if runner else 0} predicts, {teleop.applied} updates,"
          f" {runner.discarded if runner else 0} discarded, {len(teleop.sent)} setpoints."
          f" End reason: {teleop.faulted}")
    if with_fsr:
        print(f"contact: {teleop.n_on} ON corrections, {teleop.n_off} OFF")
    if teleop.reader is not None:
        rs = teleop.reader.summary()
        print(f"arm readings: {rs['ok']} good, {rs['failures']} failures,"
              f" {rs['exceptions']} exceptions")
    if traj is not None:
        print(f"trajectory: {teleop.traj_state}, pass {teleop.traj_pass}/{traj.repetitions},"
              f" {teleop.traj_clips} ticks clipped, {teleop.traj_holds} held back"
              " by the ramp")
    if teleop.nis:
        rep = consistency_report(np.asarray(teleop.nis), nz=int(teleop.imu_rows.size),
                                 warmup_fraction=0.5)
        print(rep.summary())
    print(
        "\nWhat it means: the PLANT is a model of the SETPOINT, not truth -- on\n"
        "hardware there is none. Without --plant-delay the ghost runs ~0.4 s behind\n"
        "it while moving, from the arm's transport lag, not the filter. Offline on\n"
        "real data this filter gave median NIS 29 against a target of 12. A nonzero\n"
        "`discarded` is the first thing to look at."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

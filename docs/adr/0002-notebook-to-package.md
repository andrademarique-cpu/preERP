# ADR-0002 — From notebook to package

- **Status:** accepted. Phases P0–P8 are done; **P7.5 is the one unbuilt phase.**
- **Date:** 2026-09-19; condensed to current content 2026-12-15.
- **Subject:** `notebooks/mypalletizer260EKF.ipynb` → `software/src/erp/`

## 1. Context

The target is the **Elephant Robotics MyPalletizer260**: a blind EKF over MuJoCo
dynamics, fed by two IMUs streamed from a Teensy 3.6 over USB serial. The
notebook ran that end to end first — trajectory, real arm, MuJoCo replay of the
same setpoints, IMU log, filter, end-effector covariance. This ADR moved it into
the `erp` package **without changing a number the notebook prints**, so the same
code runs offline, online, and against the real arm.

### 1.1 Three capability milestones

Capabilities the framework holds, not alternative products. Each stays
available once reached: M1 becomes the regression suite, M2 the place where
scheduling faults are injected before hardware meets them.

| | **M1 — simulated estimation** | **M2 — real-time simulated operation** | **M3 — physical operation** |
|---|---|---|---|
| Capability | the filter is consistent against MuJoCo data with known truth | commands and measurements on independent clocks, filter consuming them online | the same code drives the real arm and real IMUs |
| Hardware | none | none | arm + Teensy |
| Achieved when | the package reproduces the golden run; `ConsistencyReport` on simulated data lands at NIS 11–13 (target 12) and effector NEES 1.8–2.2 (target 3) | one driver runs command and measurement streams at a **non-integer rate ratio** with the filter online, reports achieved rate and jitter, counts every dropped and reordered sample, survives injected faults | that same driver, unmodified, runs against `SerialIMUSensor` and `MyPalletizerArm`; only configuration differs; `ClockSync` on and `R` from `calibrate()` |
| Status | **structurally closed, numerically open** (§ 6) | filter in the loop (P5), live teleop demo; no `Session`, no fault injection (P7.5) | the teleop demo runs on the arm and Teensy online; firmware sends no device timestamp; `R` nominal |

## 2. Decision: the architecture as built

### 2.1 Package map

```
software/src/erp/
├── core/          types (Measurement, CalibrationResult), linalg (make_spd, nees_of),
│                  clock (Clock, WallClock, VirtualClock, RateLoop)
├── models/        base (DiscreteDynamics, ContactGeometry protocols), linear (LinearDynamics)
├── sim/           mujoco (f/F/h/H + paired forms, make_Q), plant (load_model, blind_variant,
│                  warmup_to_rest, sensor_layout, contact distances), dynamics (MujocoDynamics,
│                  MujocoContactGeometry)
├── estimators/    ekf (EKF over a DiscreteDynamics), ekf_fsr (EKFFSR: FSR as ON/OFF contact)
├── sensors/       base (Sensor), stream, imu_serial, replay, sim, live, clock (ClockSync), mujoco
├── robot/         base (ArmInterface, JointMap, CoupledLimit), dry_run, mypalletizer, palletizer
├── trajectory.py  sine_sweep, resample, slew_limit, clamped_cubic_spline
├── fusion/        runner (FilterRunner, History) -- the only place time logic lives
├── calibration/   rest (rest_bias, calibration_from_samples), fsr (FSRModel), mounting (Wahba)
├── analysis/      lag, site (propagate_to_site), consistency, penetration, metrics
├── viz/           geometry, theme, figures (matplotlib, [viz]); strips, ghost, live (pyqtgraph, [live])
└── io/            log (MeasurementLog), paths, config (YAML -> frozen dataclasses)
```

Not built: `runtime/` (P7.5).

### 2.2 Import direction

| Layer | Packages | Rule |
|---|---|---|
| 0 | `core`, `models` | numpy only; no hardware, no mujoco, no wall clock (except `core/clock.py`) |
| 1 | `sim`, `estimators` | mujoco allowed in `sim` only; `sensors` never |
| 2 | `sensors`, `robot` | devices; `robot` is a **command sink**, never a measurement source |
| 3 | `fusion`, `io`, `calibration` | `fusion` takes a `Measurement` (a `core` type) and never imports `sensors` or `robot`; `calibration` is imported by `sensors`, never the reverse |
| 3.5 | `runtime` (P7.5) | the only module allowed to name a driver class |
| 4 | `analysis`, `viz` | read-only consumers |
| app | notebooks, scripts | may import anything |

`erp.io` does not re-export `config` (which imports `IMUDecoder`), and `erp.viz`
re-exports only `geometry`, so both stay importable without hardware or extras.

### 2.3 Core interfaces

**The EKF does not hold an `MjModel`.**

```python
class DiscreteDynamics(Protocol):        # erp/models/base.py
    nx: int; nz: int; nu: int; dt: float
    def step(self, x, u) -> tuple[Array, Array]: ...     # (x_next, F) at (x, u)
    def observe(self, x, u) -> tuple[Array, Array]: ...  # (z, H) at (x, u)
```

Paired returns guarantee the value and its Jacobian come from the same
linearisation point. (They also halve the `MjData` loads, but that saves ~8%, not
50%: `mjd_transitionFD` runs `nx+1` evaluations and is the real cost.) Process and
measurement models are not split, because MuJoCo computes both from one load.

The EKF over a `LinearDynamics` equals a closed-form Kalman filter to machine
precision with mujoco absent from `sys.modules` — the proof that the abstraction
holds. The EKF is **blind to the control permanently**: `u_blind` is a zeros
vector and neither `predict` nor `update` takes a `u`.

`FilterRunner(est, t0=, buffer_horizon=, clock=)` — `advance_to`,
`advance_to_safe`, `ingest(m)`, `run(ms)`, `.discarded`. `ArmInterface` — `send`,
`read`, `close`; each arm's `send` runs `JointMap.check_setpoint` before touching
its transport.

**Deliberately excluded:** a plugin or registry layer; a DI container; a
`KalmanFilter` separate from `EKF`; a process/measurement model split; `asyncio`;
any ROS 2 layer until the online path is proven.

### 2.4 Clock and rate management

> The command period is a **scheduling parameter**. The sensor period is a
> **property of the device**. Neither is derived from the other, and no code may
> assume an integer ratio between them.

```
 cmd   25 Hz   C...C...C...C...C...C...C        40 ms, a scheduling choice
 imu   20 Hz   M....M....M....M....M....        50 ms, set by firmware (now ~100 Hz)
 ekf  500 Hz   |||||||||||||||||||||||||         2 ms, set by the XML
 update        U....U....U....U....U....        one per IMU line, NEVER per command
```

- **`Clock` is injected.** `WallClock` for M2/M3, `VirtualClock` for M1 (a 3 s
  trajectory becomes a millisecond test). `VirtualClock` cannot drive a threaded
  live sensor.
- **`RateLoop` uses absolute deadlines** (`t0 + i / rate_hz`) and reports achieved
  rate, jitter, worst gap and missed ticks. A cumulative-sleep loop ends +65.4 ms
  late over 76 ticks at 25 Hz. The counters matter because the arm has no fresh
  mode: surplus setpoints queue in its firmware.
- **Threads, not async.** One reader thread per live sensor (`serial.readline()`
  releases the GIL), one main thread on `RateLoop`. The only shared state is a
  bounded deque with counted `overruns`; a dead reader raises `SensorError` on the
  next empty drain.
- **In the filter:** advance to the measurement's stamp, not the tick; a
  measurement older than the filter step is dropped and counted; `buffer_horizon`
  trades latency for ordering and must be a whole number of physics steps;
  commands never touch the filter.

### 2.5 The M2 → M3 guarantee (P7.5, not built)

1. **Two ABCs carry the difference**: `Sensor` and `ArmInterface`, each with one
   parametrised contract suite over all implementations.
2. **One construction point**: `erp/runtime/session.py` (`Mode` BATCH / PACED /
   HARDWARE, `Session`, `build_session`, `build_sensor`) is the only module that
   may name `SimSensor`, `SerialIMUSensor`, `ReplaySensor`, `DryRunArm` or
   `MyPalletizerArm`.
3. **No wall clock below `runtime/`** except `core/clock.py`.
4. **Cross-mode parity is a test**: M1 and M2 over the same log give the same
   filter output.
5. **M2 injects the M3 failure modes**: per-sample latency and jitter, drops, a
   drifting/wrapping device clock, a mid-run reader death. Injected latencies must
   be **unequal** between sensors, or nothing reorders and the test proves nothing.

P7.5 also carries `MeasurementLog` storing `R` (deferred because it changes the
CSV format the golden run reads). The two CI greps for (2) and (3) fail on prose
as originally written; use the import/call-site-filtered forms in
`.claude/skills/goal/references/invariants.md` §§ 4–5.

**What M2 cannot prove.** Timestamps are exact by construction; `R` is exactly
right (the simulated IMU draws from the filter's own `R`); the plant is the model.
So when M3 is switched on, nothing should need editing and the numbers should get
worse. They do: NIS median 29 on the real golden log against 9.59 simulated.

## 3. Migration discipline

For every function: move it **unchanged** (with its measured numbers), import it
in the notebook and delete the cell definition, re-run and diff against the golden
fixture, and only then clean it up. Never refactor and relocate in one commit.
Measured constants move with the code they annotate, or into this ADR; they are
not deleted.

`data/processed/golden_ekf_run.npz` is a frozen end-to-end run over the committed
IMU log, and `scripts/make_golden_run.py --check` diffs it at `rtol=1e-12`. Every
phase left it green without moving a digit. Regenerating it is a deliberate act,
committed with the log it came from.

## 4. Phase record

| Phase | Milestone | What landed | Key measurement |
|---|---|---|---|
| P0 | M1 | tree green (ruff, mypy strict); mujoco and pyyaml core deps, scipy dropped | — |
| P0.5 | M1 | golden-run fixture + `--check` | reproduces at `rtol=1e-12`; the swapped IMU wiring must fail it |
| P1 | M1 | `erp.sim.plant`, `io.paths.repo_root` (searches for `pyproject.toml` from the module) | plant must fail `na == 3` |
| P2 | M2 | `erp.robot`: `ArmInterface`, `DryRunArm`, `MyPalletizerArm`, `JointMap` | out-of-range setpoints raise before the transport |
| P3 | M1 | `erp.trajectory` (reshaped: the risk was five copies of the sine formula, not `qd`) | bit-identical to the notebook formula |
| P3.5 | M2 | `erp.core.clock` | absolute deadlines +0.0 ms vs cumulative +65.4 ms |
| P4 | M1 | `DiscreteDynamics`, `MujocoDynamics`, EKF rewrite | EKF = closed-form KF without mujoco; Joseph min eig +5.0e-19 vs −3.6e-17 |
| P5 | M2 | `erp.fusion.FilterRunner`; `run_imu_ekf` deleted; filter inside `run_trajectory`'s drain hook | `advance_to(now)` loses 1 of 61 at 5 ms latency, `advance_to_safe` none |
| P6 | M3 | `erp.calibration.rest_bias` | a rest-window `R` is 3–8× tighter than nominal: returned, not used |
| P7 | M3 | `erp.io.config`; `config/estimation.yaml` is the single wiring definition (IMU_0 → link1, IMU_1 → link2) | the swapped wiring fits worse (gyro rms 0.06–0.10 vs 0.34 rad/s) |
| P7.5 | M2/M3 | **not started** (§ 2.5) | — |
| P8 | all | `erp.analysis` (lag, site, consistency), `erp.viz`, `scripts/demo_three_way.py` | NIS median 9.59 simulated; falsifications 65 530 (`R` 100× tight), 74 725 (one-sided swap) |

Outside the roadmap, built on top of P8: the interactive teleop demos
(`docs/demo_teleop.md`), `EKFFSR` and contact geometry, the FSR model, the IMU
mounting calibration and the gravity-only accelerometer model.

## 5. Test obligations

Every diagnostic ships with a deliberately broken variant asserted to fail it; a
consistency test that cannot fail is not evidence. The per-phase falsifications
are in § 4. The `mujoco` pytest marker means "needs mujoco **and** the Git-LFS
model assets"; everything else runs in `pytest -m "not mujoco"`.

## 6. Open questions

1. **M1's numeric band.** `demo_three_way.py` gives NIS median **9.59** (mean
   11.12) and effector NEES median **1.79**, 2σ coverage 1.00 / 1.00 / 0.97 — both
   just below their bands. The band came from a `sig_act` sweep, a different
   experiment. A filter slightly under its NIS target claims more noise than it
   has, the safe direction, so this is a decision, not a bug. **Do not move the
   band to fit the number.**
2. **Should M2 run sensors on real threads?** A `threaded=True` flag on
   `SimSensor` would test overruns and `SensorError` before hardware, at the cost
   of determinism. Recommended: add it, default off, run the contract suite both
   ways.
3. **How fast can M3 command?** 25 Hz is the measured ceiling of `send` plus
   `get_angles` on one port. Moving the readback changes it; the IMU rate must
   not move with it.
4. **`effector_pos` as a measurement.** It is in `sensordata` and only read out.
   An external tracker would make it an update channel with no code change; keep
   its row indices stable.

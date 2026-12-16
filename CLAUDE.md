# CLAUDE.md

Guidance for Claude Code and other contributors working in this repository. This
is the only agent guide; do not add a second one (an `AGENTS.md` existed once and
drifted into being wrong). Read this before `README.md`.

## Commands

**Commands shown to the user are short**: the user runs them from the repo root,
so write `python scripts/x.py` with repo-relative paths, no `cd`, no absolute
paths, no interpreter path.

**Commands the agent runs use the interpreter's full path.** This checkout is
worked on from two machines, and the project env is named differently on each.
Find out which one you are on first:

| Machine | conda root | Project env | Interpreter |
|---|---|---|---|
| A | `C:\Users\nicoa\anaconda3` | **`erp`** | `C:\Users\nicoa\anaconda3\envs\erp\python.exe` |
| B | `C:\Users\nicoa\miniconda3` | **`EKF`** | `C:\Users\nicoa\miniconda3\envs\EKF\python.exe` |

Both are Python 3.11.15 with numpy 2.4.6, mujoco 3.11.0, mypy 2.3.1, pytest 9.1.1,
matplotlib 3.11.1, pyyaml 6.0.3, pyserial 3.5, pyqtgraph 0.14.0, PyQt5 5.15.11,
pymycobot 4.0.7 and `erp` installed editable (ruff 0.16.3 in `erp`, 0.16.4 in
`EKF`). `ruff`/`mypy` live in the env's `Scripts\`. Never install into `base` (on
A, spyder needs base's PyQt5). When you state a fact about an env, say which
machine you checked it on.

**On machine A, Windows Smart App Control can block MuJoCo** (`import mujoco` →
`ImportError: initialization failed`; it is off now). That is an environment
failure, not a regression: run `python -c "import mujoco"` before trusting a red
mujoco test there.

```bash
# Setup, from the REPO ROOT (the only pyproject.toml is there; note the ".")
git lfs install && git lfs pull        # meshes, the golden log and the fixture are LFS objects
conda env create -f environment.yml     # interpreter + pip install -e .[dev,viz]
pip install -e ".[dev]"                 # + [viz] matplotlib, [live] pyqtgraph/PyQt5, [app] hardware

# The checks CI runs, in order. Last run: machine A, 2026-12-16, branch chore/cleanup-english
# (with uncommitted script changes in the tree; ruff check scripts also clean).
ruff check software/src software/tests  # clean
mypy software/src                       # strict; clean, 53 files
grep -rEl "^\s*(from|import)\s+erp\.(sensors)" software/src/erp/estimators software/src/erp/models
                                        # must print nothing
pytest -q                               # 454 passed, 1 skipped, ~5 s

pytest -q -m "not mujoco"               # the fast loop: 371 passed, 1 skipped, 83 deselected, ~3 s
python scripts/make_golden_run.py --check   # must print: OK: reproduces golden_ekf_run.npz at rtol=1e-12

# One file / one test / by name
pytest -q software/tests/test_ekf_fsr.py
pytest -q software/tests/test_ekf_fsr.py::<test_name>
pytest -q -k "huber and not mujoco"
```

`scripts/` is **not** linted or type-checked by CI; run `ruff check scripts` by
hand after changing one (it is clean today).

### The golden check

`data/processed/golden_ekf_run.npz` is a frozen end-to-end run of the filter over
`data/raw/imu_trajectory_raw.csv`; `--check` re-runs the pipeline and diffs it at
`rtol=1e-12`. `test_golden_run.py` imports `run_pipeline`, so `pytest` covers it.
**Run it before and after any change to the estimation path.** Every refactor so
far has passed it without moving a digit, and that is the only reason any of them
can be believed.

- If it fails after a refactor, the refactor changed the numbers. **Do not
  regenerate the fixture to make it pass, and do not loosen `--rtol`.**
- **If it goes red, suspect the log before the code.** It was red once because a
  re-recorded CSV was committed without regenerating the fixture. The diagnosis:
  point `run_pipeline(root_dir=...)` at a shadow root holding the previously
  committed CSV (`git show <rev>:<path>` plus the LFS object). If that reproduces
  the fixture, the code is innocent. Then either restore the log
  (`git checkout <rev> -- data/raw/imu_trajectory_raw.csv`) or regenerate the
  fixture deliberately, in one commit with the CSV, saying so.
- Soft spots: `rtol=1e-12` has only been checked on Windows (the fixture's
  metadata: Python 3.11.15, numpy 2.4.6, mujoco 3.11.0); CI runs ubuntu 3.10/3.11.
  The honest fix for a cross-platform failure is ~1e-9, not a per-platform fixture.

### Hardware switches

**`notebooks/mypalletizer260EKF.ipynb` cells 14–15 have `SEND_TO_ROBOT = True` and
`RUN_ROBOT_WITH_IMU = True` committed, with `COM6`/`COM7` hard-coded.** Running
the notebook top to bottom opens both serial ports and drives the arm. Never
execute those cells. `scripts/demo_teleop_real.py` defaults to `--arm dry --imu
sim`; `--arm real` moves the arm and needs the user's go.

### Dependencies

- Declared **once**, in `pyproject.toml`. `environment.yml` supplies only the
  interpreter and pip; do not re-add package lists there.
- **mujoco and pyyaml are core**, not extras: MuJoCo *is* the model, and
  `erp.io.config` parses YAML at import. `[app]` is device access only
  (`pyserial`, `pymycobot`, both imported lazily).
- Both `[app]` packages are installed in both envs, so a local `pytest` never
  tests the lazy-import boundaries (`erp.robot` → pymycobot,
  `sensors/imu_serial.py` → pyserial). Only CI, which installs `.[dev]`, does.
- **Unresolved: `[dev]` lists `pyqtgraph` and `PyQt6`, while `[live]` lists
  `PyQt5`.** CI therefore has a Qt binding and no longer tests that `erp` imports
  clean without one; re-installing `.[dev]` locally puts both bindings in one env.
  Decide which binding is intended before relying on either extra.
- The ruff rule set is pinned by `[tool.ruff.lint] select` (`E,F,I,UP,B,RUF`). If
  lint fails, fix the code, not `select`.
- **Python 3.10 is the floor** (`requires-python`, mypy, ruff, CI). The envs are
  3.11, so mypy and ruff are what catch 3.11-only syntax locally.

## What this project is

`erp` supports state estimation on an **Elephant Robotics MyPalletizer260** 4-DOF
arm: a blind EKF over MuJoCo dynamics, fed by two MPU-style IMUs and a fingertip
FSR streamed from a Teensy 3.6 over USB serial. It is one of three coupled tracks
(software / mechanical / electronics & firmware); this repo's code is in
`software/`, `scripts/` and `notebooks/`.

`notebooks/mypalletizer260EKF.ipynb` is the end-to-end application; the package
grew by extracting pieces of it (ADR-0002). Where new code goes: if it would work
unchanged against a different arm or a recorded log, it belongs in `erp`; if it
knows about *this* trajectory, *this* API's degree conventions or *this* plot, it
stays in the notebook or a script. Measured constants move with the code they
annotate; they are never deleted.

**Non-goals — do not add these:** grasp planning, manipulation policy,
learning-based control, or hard real-time guarantees in Python (<1 kHz timing is
firmware's job). If a task drifts toward these, flag it.

## The one rule

> Hardware access enters the stack through `Sensor`, and nowhere else.

`core/`, `models/`, `estimators/` and `sim/` never import `sensors/`, `firmware/`
or ROS 2. Every estimator must run in a notebook, in CI and against recorded data
with no hardware attached. New measurement backend → a `Sensor` subclass
(`SerialIMUSensor`, `ReplaySensor`, `SimSensor`, `LiveSimSensor`, or a new
`StreamSensor`).

**CI's grep is narrower than the rule.** It does not catch relative imports
(`from ..sensors import ...`), does not scan `sim/`, `core/`, `io/` or `fusion/`,
and cannot see reach-through via another module. Verify by reading imports.
`calibration/` is imported by `sensors/`, never the reverse; `erp.io` does not
re-export `config` (which imports `IMUDecoder`), and a subprocess test pins it.

**MuJoCo is the deliberate exception**: it is the model, not hardware. Exactly
four modules touch the mujoco API:

```
software/src/erp/sim/mujoco.py       f/F/h/H, the paired forms, make_Q
software/src/erp/sim/plant.py        load_model, blind_variant, sensor_layout, contact distances
software/src/erp/sensors/mujoco.py   rows_of, make_R
software/src/erp/viz/ghost.py        draw_ghost -- rendering only; nothing it returns reaches a filter
```

`erp.sim.mujoco` is the only module that calls `mj.*` for **dynamics**, and every
function there wraps its result in `np.asarray(..., dtype=np.float64)` or
`int(...)`, so no `Any` leaks into the estimator under strict mypy (mujoco ships
no `py.typed`). Add physics there and wrap it in a class elsewhere. `models/` and
`core/` stay mujoco-free.

## Architecture: MuJoCo is the model, the measurement is a row index

Nobody writes down `A`, `B`, `h` or a Jacobian; the filter asks MuJoCo.

1. **`sim/mujoco.py`**: `f_dyn`/`F_dyn`/`h_dyn`/`H_dyn` load the state into an
   `MjData` (`mj_resetData` first), run `mj_step`/`mj_forward` and read back; `F`
   and `H` come from `mjd_transitionFD`. State is `[qpos[:nv], qvel[:nv],
   act[:na]]` — `nv`, not `nq` (tangent space). `state_dim` is the only source for
   `nx`. The paired forms `step_with_jacobian` / `observe_with_jacobian` return
   `(x_next, F)` / `(z, H)` from one load. **`observe_with_jacobian`'s second
   `mj_forward` is not redundant**: `mjd_transitionFD` leaves `sensordata` at its
   last perturbation (a `z` wrong by 4.3e-4).
2. **`models/base.py`**: `DiscreteDynamics` (`nx, nz, nu, dt, step, observe`) and
   `ContactGeometry` (`distance(x) -> (d, D)`), numpy-only protocols.
   Implementations: `sim/dynamics.MujocoDynamics`, `MujocoContactGeometry`,
   `models/linear.LinearDynamics`.
3. **`estimators/ekf.py` — `EKF`**: Joseph form, `np.linalg.solve`, `make_spd`
   after every touch of `P`; holds a `DiscreteDynamics`, never an `MjModel`.
   **Blind to the control permanently** — `u_blind` is a zeros vector, no method
   takes a `u`, and a test asserts it by signature. Do not add a `u`.
   - `update(z, rows, R=None)` takes a per-measurement `R`, else
     `self.R[ix_(rows, rows)]`.
   - `EKF.huber` (default `None`): a channel more than `k` σ out of its own `S`
     enters with `R` inflated to exactly `k` σ. `demo_teleop_real.py` uses 3; one
     300-σ gyro spike otherwise lost the filter for good.
   - **The accelerometer model.** The default `h` reads `mj_forward`'s instantaneous
     `qacc`, which on this arm is ~100× more sensitive to a small state offset than
     gravity is to the pose (servo kp/M ≈ 9000 s⁻², tendon `solref` 0.004 on the
     near-massless `act`), so the filter explains any static residual with a
     phantom acceleration and J2/J3 park degrees off. `MujocoDynamics(
     accelerometer="gravity")` (`qacc := 0`, ~280 µs vs ~80) fixes it and the real
     demo uses it (`ACC_MODEL`). **The default stays `"full"`**, so the golden run
     is untouched; sessions replay with their recorded `ACC_MODEL` (absent = full).
4. **The blind model.** `erp.sim.plant.blind_variant` compiles the arm XML
   through `MjSpec` (the XML has an `<include>` and relative mesh paths) and sets
   every actuator to `mjDYN_INTEGRATOR`: `na` 0 → 3, `nx` 8 → 11. Those
   activations are what the filter estimates in place of the command. The plant
   generates truth and is never the filter's model; `test_plant.py` asserts the
   plant *fails* `na == 3`.
   - `blind_variant(joint_limits=False)` drops the joint stops from the filter's
     model; both teleop demos use it. link1's rest pose *is* its lower stop, and
     the stop switching on and off inside the filter gave `|eig F|` 464.6 and a
     lost filter (NIS mean 767 → 22 without it). **The default stays `True`**
     because the golden run touches that stop: flipping it moves `XH_ekf`.
5. **`core/types.py` — `Measurement`** is `(z, timestamp, rows, R, source)`;
   `rows` index `data.sensordata`. That is the whole coupling between a device and
   the filter. `rows` and `R` are one shared, **read-only** array per sensor
   (`shared_rows_R`); a test asserts a write raises.
6. **`sensors/clock.py` — `ClockSync`**: device → host time by a sliding-window
   minimum of `arrival - device_time`, with 32-bit `micros()` unwrapped. Written,
   tested, and unused until the firmware sends a timestamp.
7. **Contact enters through the measurement, never the dynamics.**
   `estimators/ekf_fsr.EKFFSR(EKF)` adds `update_contact(bool)` over a
   `ContactGeometry` built on a *map* model (the plant XML with its solids,
   `conaffinity = 2`). So `EKFFSR` needs three models: plant (truth), blind
   (dynamics), map (contact); blind and map share `nv` and joint order.
   - **ON** is an equality `d(x) = -pen_on`. **OFF** is an inequality `d >= 0`,
     applied only when the estimate is inside a solid; otherwise `x` and `P` stay
     bit-identical. Never make OFF an equality (a light touch reads OFF too).
   - It reuses the Joseph arithmetic through `EKF._correct`; add any new
     measurement type the same way.
   - **The FSR reaches it as a row of the `Measurement`**: `fsr_force`, row 15 of
     `MyPalletizer260_fsr.xml` (newtons in sim; on the real arm, `FSR.v_mv` in mV
     above rest). With `fsr_row` set, `EKFFSR.update` splits it off and calls
     `update_contact(F > threshold_n)`. **Never let that row reach plain
     `EKF.update`**: the blind model's touch reads 0, so the whole force becomes
     innovation.
   - The FSR's rate matters more than its noise (20 Hz: 10.97 mm of estimate
     penetration; 60 Hz: 0.80 mm). Modelling the floor in the dynamics gave
     0.36 mm, so "floor in the dynamics" is a live option (`measure_penetration.py`).

**Two time rules**, which any change to sensors or the loop must keep:

- **One monotonic host time base, `time.perf_counter()`, absolute.** No sensor
  rebases to its own `t0`. `Measurement.timestamp` is the **sample** instant,
  not the arrival; transport latency is removed by the sensor.
- **Device-clock conversion is the `Sensor`'s job** and never leaks upward.

**The loop.** `run_trajectory` (notebook) ticks on `core.clock.RateLoop`, calls
`drain()` on every sensor after each `send`, and with `runner=` a `FilterRunner`
the filter runs inside the loop; the same runner replays a log via `run()`. Live
sensors have their own reader threads.

- **Advance with `advance_to_safe(t)`, not `advance_to(now)`.** A filter advanced
  to now drops samples stamped in its past — intermittently (1 of 61 at 5 ms
  latency, up to half at 20 ms), which is what lets it survive a demo.
- **`buffer_horizon`** is how far behind real time the estimate runs. `0.0` is
  right for a replayed log. A live source needs it > 0 **and a whole number of
  physics steps** (`ceil(latency/dt)*dt`): 0 applied 0 of 58 updates; 5 ms (2.5
  steps) lands on a `round` tie and dropped 41 of 58; 6 ms dropped none. Drain
  and ingest once per render tick, not per physics step.
- **Give the runner a `Clock` whenever `buffer_horizon > 0`**, or each sample
  waits for its successor.
- No event-timeline machinery and no `InputHistory`; the old `FusionEngine`
  design is not the plan.

**Load-bearing numerics.** `make_spd` after every operation on `P` (otherwise NEES
can come out negative); Joseph form (plain `(I-KH)P` gave min eigenvalue −3.6e-17
on an extreme case, Joseph +5.0e-19); `np.linalg.solve`, never an inverse;
propagate the **full** covariance block, never `sqrt(diag(P))` (the effector
ellipsoid sits a median 24.9° off-axis, so per-axis sigmas understate the worst
direction by up to 39.7%); one 12-channel update, not four 3-channel ones (~360
µs vs ~1.4 ms).

## Hardware facts (measured; expensive to re-derive)

- **Wiring**: IMU_0 → `link1`, IMU_1 → `link2`, each Rz(∓90°) from chip to site
  axes, fitted over all 48 signed permutations and both assignments (gyro rms
  0.06–0.10 rad/s vs 0.34 swapped). `config/estimation.yaml` is the single
  definition; `test_config.py` fails if `make_golden_run.py` disagrees.
- **IMU mounting**: IMU_0 is 4.76° and IMU_1 5.96° off their sites.
  `scripts/calibrate_imu_mounting.py` fits the rotations (Wahba,
  `erp.calibration.mounting`) into `data/processed/imu_mounting.json`;
  `demo_teleop_real.py` composes them into the real IMU's axis maps and warns if
  the rest tilt left exceeds 2° (IMUs re-mounted). The rest bias only absorbs the
  tilt at home.
- **The real arm lags the MuJoCo replay by ~395 ms** (transport and queueing;
  three recordings gave 400, 405 and 400 ms on a 2.5 ms grid). Log a tail after
  the last setpoint.
- **Servo `kv` goes in the joint's `damping`**, not the actuator: an actuator `kv`
  integrates explicitly and rings at 250 Hz at a 2 ms step.
- **The `home` keyframe uses `act = 1.5693`, not 1.57**, so the tendon equality
  holds exactly.
- **Initialise from the servoed equilibrium** (`warmup_to_rest`): `link2_acc_x`
  at rest is 9.810 warmed vs 4.144 from `home` with `act = 0` (real IMU ~9.65), a
  114-σ bias. It does not survive the run (the tendon recovers in ~2 steps).
- **The floor sits inside `<body name="scenery">`**, so it takes the last geom id
  and the arm's mesh ids stay `[0, 1, 2, 10, 18]` with `geom_dataid [0, 1, 2, 3,
  4]` (in `<worldbody>` they become `[1, 2, 3, 11, 19]`). `test_plant.py` pins it.
  The floor collides (`contype=1`/`conaffinity=2`) but the golden trajectory never
  touches it.
- **Tool contact is the `tool` class in `mechanical/mujoco_assets/contact.xml`**:
  `priority="1" solref="-1.5e5 -542" solimp="0.95 0.99 0.001 0.5 2"`, on
  `ee_collider`, `fsr_cyl` and `fsr_tip`; solids stay passive. Chosen by
  `scripts/sweep_contact.py`: dome-on-floor penetration 0.96 → 0.44 mm.
  - **Damping sets the stability edge**: `k·dt² + 2·b·dt < ~4`; this is 2.77.
  - It is not the stiffest the plant tolerates on purpose: stiffer settings gave
    the filter `|eig F|` 3.5 through contact (NIS 5456) when the filter's model
    has solids.
  - A timestep change invalidates it; re-run the sweep. Contact is simulation
    config, not a script option.
  - `contact.xml` and the arm XMLs carry no comments; this bullet is the record.
- **`MyPalletizer260_fsr.xml` is a full copy of `MyPalletizer260.xml`**, not a
  wrapper (an `<include>` cannot add geoms inside an included body). Repeat any
  change to the base by hand; `test_plant.py` catches a desync.
- **The FSR bench** (`electronics/FSR/`, `notebooks/fsr_bench_cell1kg.ipynb`):
  `Silicone_fsr.xml`'s sphere has its own contact fitted to it — do not copy it to
  the arm (it depends on an assumed density). `erp.calibration.fsr.FSRModel` maps
  penetration to mV (`docs/fsr_model.md`); on the arm it reads 0, unused.
- **J3's range depends on J2** (the parallelogram). The measured envelope is
  `data/processed/j2j3_envelope.csv`, fitted in `notebooks/Palletizer.ipynb`.
  Hand recordings came out with max/min **inverted** (the side that feels "up" is
  negative J3), and the fit cell refuses to export in that case.
  `erp.robot.palletizer` is the one definition of the arm's joint map, and
  `MyPalletizerArm` attaches the envelope to any map and refuses to start without
  it. The MuJoCo models only have per-joint boxes.
- **Firmware** (`firmware/ErisMPUFSR`, PlatformIO): streams IMU + `FSR.v_mv` at
  ~100 Hz in ASCII (`-DERIS_ASCII_PERIOD_MS=10`). `platformio.ini` documents two
  local patches to `lib/eriscommon` (`eris_rtos.h`, and `eris_streaming.h`, which
  drains to the newest sample — before it every line was ~216 ms old). Re-apply
  them on update. The firmware sends **no timestamp**, so `SerialIMUSensor` uses
  arrival stamping.

## Measured results worth knowing

- **M1 numbers** (`scripts/demo_three_way.py`, simulated): NIS median **9.59**
  (mean 11.12) against ADR-0002's 11–13 band, effector NEES median **1.79**
  against 1.8–2.2. Falsifications: `R` 100× too small → 65 530; one-sided wiring
  swap → 74 725. Real golden log: NIS median **29**. **Do not move the band to
  fit the number**; it is an open decision (ADR-0002 § 6).
- **Teleop and real-arm results** (degrade modes, the firmware latency fix,
  Huber, the gravity `h` + mounting replay: joint RMS 0.56 / 0.90 / 0.70°) are in
  `docs/demo_teleop.md`.
- **A rest-window `R` is 3–8× tighter than nominal** (the noise floor at rest says
  nothing about motion or model error). `rest_bias` returns it and nothing uses
  it; do not wire it up. `sig_acc`/`sig_gyro` in the config are nominal.
- **The trajectory's sample spacing is `period_s/(n-1)`, not `dt`** (2.0013 ms vs
  2.0000): carried deliberately; "fixing" it moves the fixture.

## Directory map

| Path | Contents | Import boundary |
|---|---|---|
| `software/src/erp/core/` | `types`, `linalg`, `clock` (`Clock`, `WallClock`, `VirtualClock`, `RateLoop`) | numpy only, no mujoco |
| `.../models/` | `base` (protocols), `linear` | numpy only, no mujoco |
| `.../sim/` | `mujoco`, `plant`, `dynamics` | mujoco yes, `sensors` never |
| `.../estimators/` | `ekf`, `ekf_fsr` | `models` + `core` |
| `.../sensors/` | `base`, `stream`, `imu_serial`, `replay`, `sim`, `live`, `clock`, `mujoco` | `core` + `calibration` |
| `.../robot/` | `base` (`ArmInterface`, `JointMap`, `CoupledLimit`), `dry_run`, `mypalletizer`, `palletizer` — a command sink; every `send` runs `check_setpoint` first | `core` + `io.paths`; nothing in estimation imports it |
| `.../trajectory.py` | `sine_sweep`, `resample`, `slew_limit`, `clamped_cubic_spline` | numpy only |
| `.../fusion/` | `runner` (`FilterRunner`, `History`) — decides *when* the filter steps | `core` + `models`; never `sensors`, `robot` or a wall clock |
| `.../calibration/` | `rest`, `fsr`, `mounting` | `core` + numpy only |
| `.../analysis/` | `lag`, `site`, `consistency`, `penetration`, `metrics` (`joint_nees` uses the full position block of `P`) | `core` + `sim` |
| `.../viz/` | `geometry`, `theme`, `figures` ([viz]); `strips`, `ghost`, `live` ([live]) | `__init__` re-exports only `geometry` |
| `.../io/` | `log`, `paths` (`repo_root` searches up for `pyproject.toml`), `config` | `config` not re-exported |
| `software/tests/` | the suite; `conftest` (fake serial port, IMU layout) | — |
| `scripts/` | `make_golden_run.py`, `demo_three_way.py`, `demo_teleop.py`, `demo_teleop_real.py`, `teleop_window.py`, `teleop_log.py`, `teleop_log_real.py`, `analyze_real_session.py`, `calibrate_imu_mounting.py`, `calibrate_stairs.py`, `plan_stairs.py`, `mirror_arm.py` (releases the servos by default), `measure_penetration.py`, `sweep_contact.py`, `fit_fsr.py`, `serial_plotter.py` (bench tool, not a `Sensor`), `migrate_sessions.py` | not linted or type-checked by CI |
| `notebooks/` | `mypalletizer260EKF.ipynb` (the application), `Palletizer.ipynb` (envelope + stair poses), `viewer.ipynb`, `fsr_bench_cell1kg.ipynb` | may import anything |
| `mechanical/mujoco_assets/` | `MyPalletizer260/` (arm, `_fsr`, `_box`, `_stair(s)`, `_fsr_stairs` wrappers), `contact.xml`, `scene.xml`, props, `Silicone_fsr.xml`. **Git tracks `MyPalletizer260` with a capital P and CI is case-sensitive**; check new paths with `git ls-files`, not Explorer | — |
| `config/estimation.yaml` | IMU layout, axis maps, rates — read by `erp.io.config` | — |
| `data/raw/` | `imu_trajectory_raw.csv` (the golden log), `palletizer_traj.npz`, J2/J3 envelope recordings, `stair_poses_{raw,mean}_<date>.csv` (scripts read the newest) | — |
| `data/processed/` | `golden_ekf_run.npz`, `j2j3_envelope.csv`, `imu_mounting.json`, `stair_plan.csv` (Git LFS) | — |
| `data/sessions/` | recorded teleop sessions, git-ignored (§ Current state) | — |
| `docs/` | `adr/0002-notebook-to-package.md`, `demo_teleop.md`, `fsr_model.md` | — |
| `.claude/skills/goal/` | the `/goal` skill: the teleop demo guide, `references/teleop.md`, `references/invariants.md` | — |

`software/src/erp/__init__.py` is empty by design; import from the subpackages.
The `__all__` lists are the inventory of what is public.

## Conventions

- **Everything is English**: code, identifiers, comments, docs, notebooks, file
  names, and the session-log format.
- **Type hints on all public signatures**; mypy runs strict.
- **Docstrings state units and reference frames** for every physical quantity, and
  record *why* a choice is load-bearing and what failure looks like otherwise.
- **Tests target the ABC.** A new `Sensor` joins `FACTORIES` in
  `test_sensor_contract.py`; `test_robot.py` does the same for `ArmInterface`.
- **Tests need no hardware, and most need no mujoco.** Tests needing mujoco and the
  Git-LFS assets carry `@pytest.mark.mujoco`. Default to the fast side.
- **Inject the clock**: anything that waits or timestamps takes a `Clock` or a
  `Callable[[], float]`. `core.clock` (when should the next thing happen) is not
  `sensors.clock` (when was this sample taken).
- **Pair every diagnostic with a deliberately broken variant that fails it**, and
  be precise about how it fails. NEES/NIS judge a filter, never a trajectory plot.
- **When asserting against a MuJoCo-owned convention, let MuJoCo state it** (e.g.
  `test_viz_live.py` uses `mjv_updateScene` as the oracle for the ghost's
  `dataid`, which is `2 * geom_dataid`).
- **A PSD is not a per-step sigma.** `make_Q` builds a DWNA `Q` from per-step
  sigmas at a fixed 2 ms; converting a continuous-time PSD is a re-derivation.
- **Log raw device values** (`MeasurementLog.save_csv(..., transform=
  decoder.to_raw)`), so a log can be re-decoded after the layout or bias changes.
- **Conventional commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
  `chore:`), even though older history does not follow them.

## Current state and open items

`git log` and `git status` are the authority. As of 2026-12-15 the work is on
branch `chore/cleanup-english` (the English translation and cleanup); `main` is
at `680d3cf`.

- **ADR-0002**: P0–P8 done; **P7.5** (`erp.runtime.session`, the driver-name and
  wall-clock CI greps, M2 fault injection, `build_sensor`, `MeasurementLog`
  carrying `R`) is the one unbuilt phase. M1 is structurally closed; its numeric
  band is an open decision.
- **Session logs are format 2 (English).** Format-1 (Spanish) sessions are
  converted by `python scripts/migrate_sessions.py` (`--dry-run` first). It copies
  `data/sessions/` to `data/sessions_backup_format1/` before touching anything
  (git-ignored; on machine A it holds the pre-migration sessions, 357 MB), renames
  files, columns, keys and values, and leaves numeric cells byte-identical.
  Migrated sessions replay bit for bit. It removes each session's `analysis/`
  folder; regenerate with `analyze_real_session.py`.
- **Saved sessions are logged tick by tick** (`teleop_log_real.py`): filter
  state, every update and FSR reading, every send with `send_ms`, and the arm's
  `get_angles` read back in a thread — the bench's reference.
  `analyze_real_session.py` replays a session bit for bit through `build_filter`
  (the same function the live loop uses) and scores variants against the readback.
  Sessions before 2026-12-14 have no readback and undercount updates.
- **`notebooks/Palletizer.ipynb`'s envelope fit/export cell was lost in merge
  `83ebff5` and has been restored** (it regenerates `j2j3_envelope.csv`
  identically).
- **The notebooks' saved outputs** were regenerated offline, except the
  hardware cells (EKF notebook 14–15, whose figures still carry Spanish labels from
  the 2026-09-21 arm run) and the interactive viewer cell.
- `sig_acc`/`sig_gyro` are nominal; `SerialIMUSensor.calibrate()` has not been
  adopted (see the rest-window `R` above). The IMU rate is now ~100 Hz; the
  filter's behaviour at that rate on the arm is only partly measured.
- The `[dev]` PyQt6 vs `[live]` PyQt5 question (§ Dependencies) is unresolved.
- Not built: `runtime/`, ROS 2, any UKF.

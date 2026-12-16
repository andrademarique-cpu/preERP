# ERP — state estimation for the MyPalletizer260

`erp` is a Python package for state estimation on an **Elephant Robotics
MyPalletizer260**, a 4-DOF arm. It runs an extended Kalman filter over MuJoCo
dynamics, fed by two MPU-style IMUs and a fingertip FSR streamed from a
Teensy 3.6 over USB serial.

Nobody writes down `A`, `B`, `h` or a Jacobian: MuJoCo holds the dynamics and the
sensor definitions, and the filter asks it. The filter is **blind to the command
by construction**. It never sees the setpoint; it estimates the servo
activations from the IMUs alone.

## Quick start

From the repository root (the only `pyproject.toml` is here):

```bash
git lfs install && git lfs pull          # data, meshes and CSVs live in Git LFS
conda env create -f environment.yml      # Python 3.11 + pip install -e ".[dev,viz]"
conda activate erp
pip install -e ".[live,app]"             # optional: the live demo and real hardware

python scripts/demo_teleop.py            # drive the simulated arm, watch the EKF follow
python scripts/demo_three_way.py         # plant truth vs noisy sensor vs estimate
```

| Extra | Pulls in | For |
|---|---|---|
| *(core)* | numpy, mujoco, pyyaml | importing `erp`; MuJoCo *is* the model |
| `dev` | pytest, mypy, ruff | the checks below |
| `viz` | matplotlib | figures and notebooks |
| `live` | pyqtgraph, PyQt5 | the interactive teleop demos |
| `app` | pyserial, pymycobot | the Teensy and the real arm |

## Usage

A technical guide to what the code does and how each script is run. Every
command is run from the repository root. Each script's docstring is the full
reference (`python scripts/<name>.py --help` lists its options).

### What the code contributes

The package is a **blind extended Kalman filter whose model is a MuJoCo
simulation**, plus the plumbing to run that same filter in simulation, on
recorded logs and live on the real arm.

1. **MuJoCo is the model.** `erp.sim.mujoco` loads the state
   `x = [qpos, qvel, act]` into MuJoCo and gets the prediction `f(x)` from
   `mj_step`, the measurement `h(x)` from `mj_forward`'s `sensordata`, and both
   Jacobians `F`, `H` by finite differences (`mjd_transitionFD`). Nobody writes
   down equations of motion.
2. **The filter is blind to the command.** `blind_variant` recompiles the arm
   with integrator actuators, so the three servo activations become states the
   filter estimates (`nx` 8 → 11). `EKF` has no input `u`: it infers what the
   servos were told to do from the two IMUs alone.
3. **A measurement is a set of row indices.** A device produces a
   `Measurement(z, timestamp, rows, R, source)`, where `rows` index MuJoCo's
   `sensordata`. Simulated IMUs, a replayed CSV and the real Teensy all reach
   the filter through the same `Sensor` interface. That is why one filter runs
   in a notebook, in CI and on hardware.
4. **Contact is a measurement, not dynamics.** `EKFFSR` reads the fingertip
   FSR as an ON/OFF event. ON pins the tool to the surface of a *map* model
   (floor, stairs); OFF pulls an estimate out of a solid it sank into. The
   filter's dynamics stay contact-free.
5. **Timing.** `FilterRunner` decides when the filter steps and holds samples
   until they can be applied in time order (`buffer_horizon`). All times are
   one absolute host clock (`time.perf_counter()`); each sample carries the
   instant it was taken, not the instant it arrived.
6. **Verification.** The filter is judged by NIS and NEES (consistency), never by
   how well a plot follows a line, and every demo has a `--degrade` or `--no-*`
   mode that is supposed to fail. `make_golden_run.py` freezes one end-to-end run
   so a refactor that changes any number is caught.

Three MuJoCo models take part:

| Model | Role |
|---|---|
| **plant** | the unedited arm. In simulation it generates the truth; on the real arm it is only a model of the command sent |
| **blind** | `blind_variant(plant)`: the filter's dynamics, with the activations as states |
| **map** | the arm plus solids (floor, stairs), used only to compute the tool-to-solid distance for `EKFFSR` |

### Typical session on the bench

```bash
python scripts/serial_plotter.py                       # 1. the IMUs and FSR are streaming
python scripts/demo_teleop.py --prop fsr               # 2. the filter in simulation
python scripts/demo_teleop_real.py --imu real --prop fsr    # 3. real IMUs, simulated (dry-run) arm
python scripts/demo_teleop_real.py --arm real --arm-port COM6 --imu real --prop fsr   # 4. the real arm
python scripts/analyze_real_session.py data/sessions/<date>     # 5. replay and score it
```

Close the serial plotter before step 3: only one program can open the Teensy's
port at a time.

### Teleop demos

Both demos open **one window** (`teleop_window.py`): the MuJoCo scene in the
centre, live pyqtgraph plots and a control panel in dockable panes (the "View"
menu restores closed ones). The filter's estimate is drawn as a translucent
**ghost** over the arm. They need the `[live]` extra.

**Keys** (both demos):

| Key | Action |
|---|---|
| `Q` / `A` | J1, the base (`rot_servo`) + / − |
| `E` / `D` | J2 (`link1_servo`) + / − |
| `U` / `J` | J3 (`link2_servo`) + / − |
| `1` … `5` | speed level: 0.6, 0.3, 0.1, 0.03, 0.01 rad/s |
| `M` | step mode: one fixed step per key press (5° at level 1 down to 0.1° at level 5) |
| `O` | back to home |
| `X` | stop moving (and abort a bench trajectory) |
| `P` | ghost on/off |
| `ESC` | quit |

Joint keys move only **while held**, and stop on release or when the window
loses focus. Keys and panel move a *target*; the setpoint ramps towards it at a
capped speed, so a typed angle or `O` is never a step. Camera: left drag
rotates, right drag pans, wheel zooms, double click resets.

#### `demo_teleop.py`: simulated arm

Everything is simulated. You drive the plant from the keyboard, a virtual IMU
(`LiveSimSensor`) samples it at ~20 Hz with noise and latency, and the blind EKF
follows. The plots show three signals:

| Signal | Source |
|---|---|
| truth | the plant integrated under your setpoint (exists only in simulation) |
| measured | `LiveSimSensor`: the plant's sensors plus N(0, R) noise, ~20 Hz, 5 ms latency |
| estimate | `h(x̂)` of the blind EKF |

When you move a joint the ghost lags and then catches up: the filter inferring a
command it never received.

```bash
python scripts/demo_teleop.py                      # the bare arm
python scripts/demo_teleop.py --prop box           # a box to bump into
python scripts/demo_teleop.py --prop stair         # a three-step staircase (stairs: the two real bench ones)
python scripts/demo_teleop.py --prop fsr           # FSR adapter + floor as a map: EKFFSR
python scripts/demo_teleop.py --prop fsr_stairs    # the same, with the real stairs
python scripts/demo_teleop.py --prop fsr --no-fsr  # map loaded, FSR ignored: the estimate sinks into solids
python scripts/demo_teleop.py --no-plots --no-panel     # the scene only
```

`--degrade` breaks the run on purpose, so you can see the filter fail:

| Mode | What it breaks |
|---|---|
| `swap` | link1's and link2's IMU rows swapped in the measurement: the ghost detaches |
| `overconfident` | the filter is told `R / 100` |
| `zeros` | the filter starts at home with zero activations instead of the warmed-up rest state |

With an FSR prop a fourth plot window shows the contact force and the signed
dome-to-solid distance (plant vs estimate, each contact correction marked), and
the ghost's dome turns green (ON), orange (OFF) or red (inside a solid, no
correction).

**Sessions and replay.** Every run is recorded to
`data/sessions/teleop-sim/<date>/` (git-ignored; `--no-save` to skip) by
`teleop_log.py`: the setpoint at full precision, the estimate, the truth and
every filter update with its innovation and NIS. The simulation is
deterministic, so the setpoints alone reproduce the run:

```bash
python scripts/demo_teleop.py --replay data/sessions/teleop-sim/<date>             # replay in the window
python scripts/demo_teleop.py --replay data/sessions/teleop-sim/<date> --headless  # compare tick by tick
```

`--headless` reports the first tick where the estimate differs from the
recording, which tells you the code or configuration changed since then.

**Limitation.** The virtual sensor draws its noise from the same `R` the filter
uses, and the plant is the filter's model. This checks the plumbing
(timestamps, row indices, axis maps, the loop), not the estimator's quality: the
same filter gives a median NIS of ~9.6 here and 29 on the real arm.

#### `demo_teleop_real.py`: real arm

The same window and keys, with each signal coming from somewhere else:

| Signal | Source |
|---|---|
| plant | the arm model integrated under the setpoint **sent** to the arm. A model of the command, not truth. `--plant-delay` delays it by the measured 0.395 s arm lag |
| measured | the real IMUs (and FSR) from the Teensy via `SerialIMUSensor`, decoded to the model's site frames, rest bias subtracted: exactly what the filter receives |
| estimate | the blind EKF: the notebook's filter, with the gravity-only accelerometer model, a Huber gate of 3σ and, with the real IMU, the mounting rotations from `data/processed/imu_mounting.json` |

Without `--plant-delay` the ghost runs ~0.4 s behind the plant while moving,
even with a perfect filter: that is the arm's own transport lag.

**Hardware modes.** Nothing touches hardware unless asked:

| Command | Arm | IMU |
|---|---|---|
| `python scripts/demo_teleop_real.py` | dry run (`DryRunArm`, measured lag) | simulated |
| `... --imu real` | dry run | Teensy (`--imu-port`, default COM7 from `config/estimation.yaml`) |
| `... --arm real --arm-port COM6 --imu real` | real (pymycobot); you must type `yes` | Teensy |

**Start-up sequence** (blocking, before the window responds):

1. Wait for the first IMU sample (aborts after a timeout if nothing arrives).
2. Home the arm to [0, 0, 0] and verify arrival by reading the angles back
   (within 2° per joint, 3 reads in a row; otherwise abort).
3. Read the rest pose and warm the filter's initial state up at it
   (`--init-zero` starts at home instead).
4. Keep the arm still for ~1 s and estimate the IMU (and FSR) rest bias. If the
   gyros show motion, abort.
5. Open the loop: keys or a bench trajectory drive the arm; the filter runs live.

**Safety.** Setpoints ramp at `--slew` (0.5 rad/s by default) and are capped at
25 Hz. Each is clipped to the model's `ctrlrange` and to the measured J3(J2)
envelope (`data/processed/j2j3_envelope.csv`, required with the real arm), and
`check_setpoint` runs before every send. The estimate never feeds a setpoint.
Stopping takes ~0.4 s (the firmware queue). Servos are **not** released on exit,
because the arm would drop. **The emergency stop is the power switch, not this
script.** The floor is not in the joint limits: with the FSR adapter the dome
can be driven into the table, so approach surfaces at a fine level.

**The FSR** (`--prop fsr` / `fsr_stairs`). The FSR reading travels as one more
row of the same measurement as the IMUs, and `EKFFSR` turns it into ON/OFF
contact.

- With `--imu sim` the row is the simulated touch force (N, threshold 1 N).
- With `--imu real` the row is the firmware's `FSR.v_mv` (millivolts above
  rest, threshold `--fsr-threshold-mv`, 50 by default). The firmware must be
  streaming `IMU_0 IMU_1 FSR` in ASCII. `serial_plotter.py` configures that on
  connect, or type `S_OFF`, `S_F IMU_0 IMU_1 FSR`, `S_ON` on the serial
  console. If `FSR.v_mv` is missing, every line is rejected and the IMU wait
  aborts.
- `--no-fsr` keeps the map but never applies the FSR (the control case).

**Bench trajectories** replace the keyboard with a repeatable plan. The plan
is checked before you are asked `yes`, slowed down if it would exceed the slew
cap, and passed through the same ramp and guards as the keys. `X` or `O` abort
it, and the window closes itself at the end.

```bash
python scripts/demo_teleop_real.py ... --prop fsr --trajectory sweep            # T0: a sine sweep, no contact
python scripts/demo_teleop_real.py ... --prop fsr_stairs \
    --trajectory data/processed/stair_plan.csv --repetitions 3                    # T1: tour the six steps
python scripts/demo_teleop_real.py ... --prop fsr_stairs \
    --trajectory data/processed/stair_plan.csv --contact                          # each stop pressed 5 mm lower
```

`--contact [MM]` re-aims every stop of a CSV plan MM below the step's surface
(by inverse kinematics, blended in and out), so the dome presses and the FSR
fires.

**Sessions.** Any run that uses hardware (`--arm real` or `--imu real`) is saved
to `data/sessions/<date>/` (git-ignored; `--no-save` to skip). A fully simulated
run is saved only with `--save`.
`teleop_log_real.py` writes `meta.json` and these files:

| File | Contents |
|---|---|
| `ticks.csv` | filter state and σ per tick, trajectory pass/state |
| `samples.csv` | every measurement as it entered the filter, with its tick |
| `updates.csv` | every applied update: innovation and NIS |
| `contacts.csv` | every FSR reading as `EKFFSR` used it |
| `setpoints.csv` | every setpoint with its send time and `send_ms` |
| `arm.csv` | the arm's `get_angles` readback, read in a thread at `--read-hz` (12.5 by default), the reference for scoring |
| `imu_raw.csv`, `commands.npz`, `summary.txt` | raw IMU values (rest block at negative times), commands, a summary |

`--no-readback` skips the arm reads (the session then cannot be scored).

#### Supporting modules

These are imported by the demos, not run directly:

- `teleop_window.py`: the Qt main window. It renders the scene off-screen with
  `mujoco.Renderer` (~1 ms per frame at 960×540) and paints it into a widget,
  which is what lets key *releases* be seen and the plots share one window.
- `teleop_log.py`: the session writer for the simulated demo (crash-safe:
  `meta.json` at start and close, CSVs flushed periodically, errors in the tick
  recorded with their traceback).
- `teleop_log_real.py`: the session writer for the real demo, and `ArmReader`,
  the thread that polls `get_angles`. It holds each read until a few
  milliseconds after the last send, because a read right after a send fails and
  stalls the serial link for ~0.2 s.

### Analysing real sessions

**`analyze_real_session.py`** replays a recorded real-arm session through the
same `build_filter` the live loop used and scores it against the arm's
readback.

```bash
python scripts/analyze_real_session.py data/sessions/<date>
python scripts/analyze_real_session.py data/sessions/A data/sessions/B          # joint table
python scripts/analyze_real_session.py <dir> --vary threshold=30,50,100 map_mm=-6,-3
python scripts/analyze_real_session.py <dir> --vary acc=full,gravity
python scripts/analyze_real_session.py <dir> --export-trajectory floor.csv      # setpoints as a t,j1..j4 plan
```

1. **Replay gate.** The replay must reproduce the recorded estimate bit for bit.
   If it does not, the script stops and names the tick where they split.
2. **Variants on the same data:** `no_fsr` (plain EKF), `with_fsr`, and
   `--vary key=v1,v2` (`threshold`, `pen_on`, `map_mm`, `huber`, `acc`), one key
   at a time.
3. **Reference:** each `get_angles` reading, put through the map model for the
   dome-to-solid distance. Not truth: servo potentiometers with an unknown
   latency, so errors are also reported at the best time offset.
   `--ref-std-deg` adds the reference's uncertainty to the NEES.
4. **Metrics:** joint and effector error, estimate penetration, NIS
   (median/mean/p95), joint NEES with the full `P` block and its coverage, the
   FSR's confusion matrix and onset latency, and session health.
5. **Falsification:** if no FSR reading changed anything, `no_fsr` and
   `with_fsr` must be identical; if they are not, the numbers are void.
6. **Per-cycle benchmark:** for each pass of a `--trajectory`, RMSE, bias and
   maximum error per joint, NEES against the 95 % χ² bounds, NIS and innovation
   whiteness. Each cycle is exported as `analysis/runs/cycle_NN.npz`
   (`t`, `q_ref`, `q_est`, `P`, `nu`, `S`, …).

It writes `<session>/analysis/` (`report.txt`, `metrics.json`, `runs/`, and
figures unless `--no-figures`). Sessions recorded before 2026-12-14 have no
tick log and cannot be analysed. Older Spanish-format sessions must first be
converted with `migrate_sessions.py`.

**`compare_fsr.py`** compares a session with the FSR against runs without it.
It uses `analyze_real_session`'s functions, so its numbers match that report.

```bash
python scripts/compare_fsr.py --fsr data/sessions/<fsr-session> \
    --no-fsr data/sessions/<no-fsr-session> --out data/results/fsr_vs_no_fsr
```

It compares three runs: the FSR session as it ran, the *same* session replayed
without the FSR (the fair comparison), and the separate no-FSR session. It
writes per-cycle RMSE, bias and consistency figures, plus `per_cycle.csv`,
`summary.csv`, `summary.md` and `metrics.json`.

### Calibration and bench setup

| Script | Hardware | Purpose |
|---|---|---|
| `serial_plotter.py` | Teensy | live plot of the raw stream |
| `calibrate_imu_mounting.py` | none (uses sessions) | fits each IMU's mounting rotation |
| `calibrate_stairs.py` | arm, servos released | measures where the bench steps are |
| `plan_stairs.py` | none | plans the collision-free stair tour |
| `mirror_arm.py` | arm, servos released | the model copies the arm as you move it by hand |
| `notebooks/Palletizer.ipynb` | recordings | fits the J3(J2) envelope |

**`serial_plotter.py`** is a monitor for the ErisMPUFSR firmware. It is not a
`Sensor` and feeds nothing to the filter.

```bash
python scripts/serial_plotter.py                            # autodetects the Teensy (PJRC VID 0x16C0)
python scripts/serial_plotter.py --port COM6 --window 20
python scripts/serial_plotter.py --features IMU_0 IMU_1     # firmware without the FSR feature
```

On connect it sends `S_OFF`, `S_MODE ASCII`, `S_F <features>`, `S_ON`
(`--no-configure` only listens). It plots one column per device, with rows for
acceleration (m/s², chip axes, gravity included), angular rate (rad/s) and
voltage (`FSR.v_mv`, mV). New firmware features appear without code changes.
The x axis is the arrival time, so it is a monitor, not a logger. A firmware
without `FSR` rejects the whole feature list (`<<ERROR>>COMMAND`); use
`--features IMU_0 IMU_1` with it.

**`calibrate_imu_mounting.py`** fits each IMU's mounting rotation. Each chip
sits a few degrees off its model site. The rest bias hides that at home, but
the error grows with pose and shifts J2/J3.

```bash
python scripts/calibrate_imu_mounting.py data/sessions/A [data/sessions/B ...]
python scripts/calibrate_imu_mounting.py data/sessions/A --test data/sessions/C   # held-out test
python scripts/calibrate_imu_mounting.py data/sessions/A --no-write
```

It finds still windows in real-IMU sessions (arm readback steady, gyros
quiet). It compares each window's mean accelerometer with the model's gravity
prediction at the read-back pose, and solves Wahba's problem per IMU. The fit
is tested on held-out data: `--test`, or leave-one-session-out. After
confirmation it writes `data/processed/imu_mounting.json`, which
`demo_teleop_real.py` loads with the real IMU and warns about if the rest tilt
left over exceeds 2° (a sign the IMUs were re-mounted).

**`calibrate_stairs.py`** measures where the six bench steps are, using the
arm as a probe.

```bash
python scripts/calibrate_stairs.py                       # all 6 steps, 3 takes each, COM7
python scripts/calibrate_stairs.py --port COM6 --takes 5
python scripts/calibrate_stairs.py --steps A2,B3         # only those; the rest kept
python scripts/calibrate_stairs.py --from-csv data/raw/stair_poses_mean_<date>.csv   # no arm
python scripts/calibrate_stairs.py --no-write
```

It releases the servos (only `get_angles`, `release_all_servos` and
`focus_servo` are sent; no motion command). You rest the FSR dome on the centre
of each step and press Enter. A take is rejected if the arm moved during the
read. Forward kinematics on the `_fsr` model gives each tip position, and the
takes' mean (x, y) becomes the block's centre. Height identifies the step: a
step touched under the wrong name is renamed, and a block that fits no known
height gets a new height (`--no-rename` disables the renaming). One run updates
`mechanical/mujoco_assets/prop_real_stairs.xml` and writes new dated
`data/raw/stair_poses_{raw,mean}_<date>.csv` files (the newest is what the other
scripts read), so the two cannot disagree. Re-running it overwrites any hand
tuning of the blocks' (x, y).

**`plan_stairs.py`** plans the stair tour that `demo_teleop_real.py
--trajectory` runs: home → A1 → A2 → A3 → B1 → B2 → B3 → home.

```bash
python scripts/plan_stairs.py                       # plan, check, write data/processed/stair_plan.csv
python scripts/plan_stairs.py --show --pace 0.3     # watch it in MuJoCo, slow motion
python scripts/plan_stairs.py --show --close        # camera close to the dome
python scripts/plan_stairs.py --press 2             # tip 2 mm below each step's top
python scripts/plan_stairs.py --measured-angles     # targets = hand-measured angles
python scripts/plan_stairs.py --no-avoid            # falsification: no lift, must fail
```

Each target is the tip at the centre of a block's top face in
`prop_real_stairs.xml`, solved by inverse kinematics. You fine-tune the real
contact by editing the XML blocks. Each move is a clamped cubic spline in joint
space: up to a safe height (`--height`, 12 cm), across, and down. The plan is
checked against the board and blocks (`--margin`, 10 mm), the joint boxes and
the envelope. Output: `t, J1..J4` in API degrees at 25 Hz.

**`mirror_arm.py`** shows the real arm's pose in MuJoCo as you move it by hand.

```bash
python scripts/mirror_arm.py                 # live on COM7, servos released
python scripts/mirror_arm.py --no-release    # read only, the arm stays stiff
python scripts/mirror_arm.py --no-arm        # no hardware: tours the recorded stair poses
python scripts/mirror_arm.py --no-stairs     # the arm alone
python scripts/mirror_arm.py --tip bare      # without the FSR adapter
```

It reads `get_angles` at ~15 Hz and sets the model's pose with `mj_forward`
only, with no physics. Green spheres mark where the model puts the tip for
each recorded stair pose. Blocks turn yellow when the dome presses a step from
above, and red on a collision (the cylinder enters, a side entry, or too deep a
press). It sends no motion command.

**The J3(J2) envelope.** J3's range depends on J2 (the parallelogram). Record
both sides by hand and fit them in `notebooks/Palletizer.ipynb`, which exports
`data/processed/j2j3_envelope.csv`. The real demo refuses to start without it.

### Simulation studies

**`demo_three_way.py`** is the headless version of the simulated demo on a
scripted trajectory: plant truth, noisy virtual sensor and EKF estimate, with
an NIS/NEES consistency report.

```bash
python scripts/demo_three_way.py                    # writes figures to data/processed/figures/
python scripts/demo_three_way.py --live             # also opens the MuJoCo viewer
python scripts/demo_three_way.py --degrade swap     # the same run, broken on purpose
python scripts/demo_three_way.py --no-figures       # report only
```

**`measure_penetration.py`** counts how far the estimate sinks into solids the
filter does not model. No viewer.

```bash
python scripts/measure_penetration.py --scenario free       # control: 0 mm
python scripts/measure_penetration.py --scenario floor      # floor not in the filter's model
python scripts/measure_penetration.py --scenario floor --filter-models none floor   # A/B
python scripts/measure_penetration.py --scenario stairs     # the stair plan
python scripts/measure_penetration.py --scenario all        # the whole table
python scripts/measure_penetration.py --scenario floor --filter-models none floor --fsr --plot
```

It runs the same `Teleop` as the demo with a scripted target sequence. The
filter is charged only the penetration in excess of the plant's own soft
contact. `--filter-models` chooses what the filter knows: `none`, `floor`, or
`all` (a bound only). `--fsr` adds an `EKFFSR` column; `--degrade swap` must
clip.

**`sweep_contact.py`** (no options) sweeps the tool's contact parameters
(`solref`/`solimp`) on the plant. It reports penetration, force flicker,
chatter and solver warnings, and names the stiffest setting whose next-stiffer
neighbour is also stable. A known-bad setting is included and must fail. The
winner is copied by hand into `mechanical/mujoco_assets/contact.xml`. Re-run it
if the timestep changes.

**`fit_fsr.py`** fits the simulated FSR (`erp.calibration.fsr.FSRModel`:
penetration → force → mV) on the odd load cycles of the bench run. It tests the
fit on the even cycles in `Silicone_fsr.xml`, compares it against broken
variants, and prints the constants to paste into `calibration/fsr.py`. It edits
no file. See `docs/fsr_model.md`.

```bash
python scripts/fit_fsr.py --plot
python scripts/fit_fsr.py --dead-zone 0.60 --jump 2.5 --origin 0.52
```

### Maintenance

- **`make_golden_run.py`** runs the full estimation pipeline over
  `data/raw/imu_trajectory_raw.csv`. With `--check` it compares the result
  against `data/processed/golden_ekf_run.npz` at `rtol=1e-12` and writes
  nothing. Without `--check` it rewrites the fixture; only do that
  deliberately, together with a change to the log.
- **`migrate_sessions.py`** converts sessions from the old Spanish log format to
  the English one. Run `--dry-run` first. It backs up `data/sessions/` to
  `data/sessions_backup_format1/` before changing anything, and migrated
  sessions still replay bit for bit.

## Checks

These are what CI runs, in this order:

```bash
ruff check software/src software/tests
mypy software/src
grep -rEl "^\s*(from|import)\s+erp\.(sensors)" software/src/erp/estimators software/src/erp/models   # must print nothing
pytest -q
python scripts/make_golden_run.py --check    # must print: OK ... at rtol=1e-12
```

`pytest -q -m "not mujoco"` is the fast loop. The golden check re-runs the whole
filter over the committed IMU log and diffs it against a frozen fixture. Never
regenerate the fixture to make it pass.

## Layout

| Path | Contents |
|---|---|
| `software/src/erp/` | the package: `core`, `models`, `sim`, `estimators`, `sensors`, `robot`, `fusion`, `calibration`, `analysis`, `viz`, `io`, `trajectory.py` |
| `software/tests/` | the test suite |
| `scripts/` | demos, the golden-run check, bench and calibration tools |
| `notebooks/` | `mypalletizer260EKF.ipynb` (the end-to-end application), `Palletizer.ipynb` (J3(J2) envelope, stair poses), `viewer.ipynb`, `fsr_bench_cell1kg.ipynb` |
| `config/estimation.yaml` | the IMU wiring, axis maps and rates — the single definition |
| `mechanical/mujoco_assets/` | the arm, FSR adapter, props and bench models |
| `data/` | raw logs, processed fixtures and calibrations; `data/sessions/` holds recorded teleop sessions (git-ignored) |
| `electronics/FSR/` | the FSR bench run and its plots |
| `docs/` | `adr/0002-notebook-to-package.md` (architecture and roadmap), `demo_teleop.md` (the teleop pipeline and real-arm findings), `fsr_model.md` |

**The one rule:** hardware enters through `Sensor`, and nowhere else. `core`,
`models`, `estimators` and `sim` never import `sensors`, so every estimator runs
in a notebook, in CI and against recorded data with no hardware attached.

**Hardware safety:** `notebooks/mypalletizer260EKF.ipynb` cells 14–15 have
`SEND_TO_ROBOT = True` and `RUN_ROBOT_WITH_IMU = True`: running them drives the
real arm. `scripts/demo_teleop_real.py` defaults to a dry-run arm and a simulated
IMU; `--arm real` asks for confirmation.

Contributors and coding agents: read [`CLAUDE.md`](./CLAUDE.md) first.

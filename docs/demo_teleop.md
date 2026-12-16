# The teleop demos — pipeline and findings

How `scripts/demo_teleop.py` (simulation) and `scripts/demo_teleop_real.py` (the
real arm) work, in what order, on which clocks, and why each number is what it
is. The mechanics and traps for changing them are in
`.claude/skills/goal/references/teleop.md`.

## 1. The thesis

**The EKF is blind to the command by construction.** `EKF` has nowhere to put a
`u`: `self.u_blind` is a zeros vector allocated once, and neither `predict` nor
`update` takes a control. A test asserts it by signature.

So when you jog a joint, the filter does not see the key. It estimates the three
servo activations from two noisy IMUs alone. The ghost lags, then catches up:
that is the filter *inferring* a command it never received.

## 2. The three signals

| Signal | Source | Note |
|---|---|---|
| **truth** | the un-edited plant (`load_model`), integrated under your command | `na = 0`; `test_plant.py` asserts it *fails* the filter's `na == 3` contract |
| **measured** | `LiveSimSensor` sampling that plant at ~20 Hz, `N(0, R)` noise, 5 ms latency | `rows` index `data.sensordata` |
| **estimated** | `h(x̂)` of the blind EKF on `blind_variant` | `na = 3`; never sees `ctrl` |

On the real arm there is no truth: the "plant" is the model integrated under the
setpoint sent to the arm, and the reference is the arm's own `get_angles` (§ 10).

## 3. Pipeline (simulation)

```
  keyboard (Qt, press + release)
      |  held{idx: sign}
      v
  Teleop.jog()                         once per render tick (60 Hz)
      |  target += sign * rate / RENDER_HZ;  ctrl -> target at <= SLEW_RAD_S
      v
  Teleop.step(n_steps = 8)             8 physics steps per tick (dt = 2 ms)
      +--> per physics step:  data.ctrl = ctrl; mj_step; t += dt; sensor.poll(t, sensordata)
      +--> once per tick:     for m in sensor.drain(): runner.ingest(m)
                              runner.advance_to_safe(t)
      v
  ghost + plots:  x̂ -> data_b, mj_forward, draw_ghost(append=True), LivePlots at 30 Hz
```

## 4. Start-up: `Teleop.__init__`

**Two models.** `load_model(xml)` is the plant (`na = 0`, `nx = 8`);
`blind_variant(xml)` compiles the same XML through `MjSpec` with every actuator's
`dyntype = mjDYN_INTEGRATOR` (`na = 3`, `nx = 11`). With the original `<position>`
servos and `ctrl = 0` the filter would "know" the arm returns home; with
integrators each servo gains an **activation** state that `Q` turns into a random
walk. That activation is what the filter estimates in place of the command.

**State.** `x = [qpos[:nv] | qvel[:nv] | act[:na]]`, 4 + 4 + 3. `nv`, not `nq`:
positions live in the tangent space, which is what makes `mjd_transitionFD`'s
Jacobian valid.

**Rows and R.** The wiring comes from `config/estimation.yaml` (IMU_0 → link1,
IMU_1 → link2). The 12 rows are `link1_acc`, `link2_acc`, `link1_gyro`,
`link2_gyro`; `effector_pos` (rows 12–14) is simulation truth, never measured.

**Initial state: the servoed equilibrium, not zeros.** `warmup_to_rest` runs 100
steps under the command. With `q = 0` and activation 0, `h(x0)` gives
`link2_acc_x` = 4.144 m/s² against 9.810 at equilibrium (~9.65 on the real IMU):
a 114-σ bias on a channel with σ 0.05. It does not survive the run — the tendon
pulls the state back in ~2 steps — so `--degrade zeros` gives NIS 5.70,
bit-identical to healthy. Zeroing the *whole* state gives 345 m/s², a different
and louder failure.

**Q, P0, dynamics.**

| Constant | Value | Meaning |
|---|---|---|
| `SIG_ALPHA` | 12.0 rad/s² | 1-σ acceleration per step (DWNA) |
| `SIG_ACT_BLIND` | 5e-3 rad | activation random walk per step |
| `SIG_CM` | 1e-4 rad | per step along the common mode |

Identical to `make_golden_run.py` and `demo_three_way.py` on purpose, so the runs
stay comparable. `make_Q` builds a DWNA `Q` at a fixed 2 ms; it is not
schedule-invariant.

## 5. The scheduler

**One Qt window** (`scripts/teleop_window.py`): the scene renders off-screen
through `mujoco.Renderer` into a Qt widget; `LivePlots` (`show=False`) and the
control panel dock beside it. Measured on machine A: 1.36 ms/frame at 1280x720
with the ghost (headless), 62 Hz tick in the real window, 0 discarded.

| Quantity | Value |
|---|---|
| Physics step | 2 ms (500 Hz) |
| Render tick (`RENDER_HZ`) | 60 Hz |
| Physics steps per tick | 8 |
| Strip redraw (`PLOT_HZ`) | 30 Hz |
| IMU | 20 Hz → ~25 predicts between updates |
| IMU latency | 5 ms |

**~25 predicts per update is the current accuracy limit**, not the filter.

**One time base, `self.t`**, advanced `dt` per physics step. The sensor stamps
with it, the filter advances on it, latency is released against it; no
`perf_counter()` in the sim loop. `SimClock` hands it to the runner.

**Order inside a tick:** jog → step (physics + sensor + filter) → ghost → panel →
plots. **Drain/ingest once per tick, not once per physics step**: per step,
`advance_to_safe` would run 8 times a tick and beat its own measurement to the
punch. Ingest first (each update advances to its own stamp), then catch up to the
present.

## 6. `LiveSimSensor`

`SimSensor` cannot do this job: it replays a precomputed array whose noise was
drawn once. Teleoperation produces truth as keys are pressed.

- **Absolute sampling grid**: due at `t0 + k / rate_hz`, never a cumulative
  `t + 1/rate_hz`, which drifts.
- **Noise and delivery**: `z = clean + L @ n`, `L = sqrt_psd(R)`. `rows` and `R`
  are one shared, read-only array per sensor; a test asserts a write raises.
  A sample taken at `t` is held until simulation time reaches `t + 5 ms`.
- **`Measurement.timestamp` is the sample instant, not the arrival.** That is the
  whole reason § 8 exists.

## 7. The EKF

`erp.estimators.ekf.EKF` holds a `DiscreteDynamics`, not an `MjModel`, and does
not import mujoco. `LinearDynamics` lets it be compared against a closed-form
Kalman filter.

- `predict()`: `x, F = dyn.step(x, u_blind)`; `P = make_spd(F P Fᵀ + Q)`. `F` comes
  from the same linearisation point as `x_next`.
- `update(z, rows, R)`: Joseph form, `np.linalg.solve`, `make_spd` after every
  touch of `P`; returns the innovation and NIS. Joseph vs `(I-KH)P` on an extreme
  case: min eigenvalue +5.0e-19 vs −3.6e-17.
- One 12-channel update, not four 3-channel ones: ~360 µs vs ~1.4 ms.
- `observe` runs a second `mj_forward`, and it is not redundant:
  `mjd_transitionFD` leaves `sensordata` at its last perturbation (a `z` wrong by
  4.3e-4).
- Cost: paired predict+update ~131.5 µs (unpaired ~143.5); 500 × 131.5 µs ≈ 66 ms
  per second, ~7% duty.
- `EKF.huber` (optional, `None` by default): a channel more than `k` σ out of its
  own `S` enters with `R` inflated to exactly `k` σ. The real demo uses 3 (§ 10.3).

## 8. `FilterRunner` and `buffer_horizon`

`erp.fusion.runner` is the only module that turns timestamps into filter steps.

- `_step_of(t) = round((t - t0) / dt)` — nearest step, not floor (≤ 1 ms
  misalignment against a 50 ms gap, unbiased). The filter exists only on step
  boundaries.
- `ingest(m)`: with horizon 0 it applies directly; otherwise it queues, raises the
  watermark to `max(newest stamp, clock.now())` and releases everything at or
  before `watermark - horizon`.
- A measurement that rounds to a step already passed is **discarded and counted**,
  never raised and never applied backwards. The criterion is the step, not the
  stamp, so sub-step jitter is not disorder. **Look at `discarded` first**: a
  healthy-looking NIS over samples that never reached the filter is exactly what
  it exists to expose.

**`buffer_horizon` answers one question: how far behind real time the estimate
runs.** It governs both release and how far the filter dares step.
`advance_to_safe(t)` advances to `min(t - horizon, oldest pending stamp)`.

| Configuration | Result |
|---|---|
| `horizon = 0.0` | `advance_to_safe` *is* `advance_to(now)`; the filter runs ahead of the sensor. **0 of 58 updates applied**, no error raised |
| `horizon = 0.005` (the exact latency) | 2.5 steps; the watermark lands on a rounding tie and Python's `round` goes to even. **41 of 58 discarded**, NIS median 6242 |
| `ceil(0.005 / 0.002) * 0.002 = 0.006` | watermark on a step boundary. **0 discarded, NIS median 5.70, terminal error 0.003 rad** |

The three ingredients, each of which looked like success alone: horizon > 0;
rounded **up** to whole physics steps; drain/ingest once per render tick. And give
the runner a `Clock` whenever the horizon is > 0, or each sample waits for its
successor (50 ms of lag instead of 5).

## 9. Ghost, keyboard, strips, degrade

**Ghost.** `x̂` goes into the blind model's `MjData`, `mj_forward` (mandatory: the
ghost reads `geom_xpos`/`geom_xmat`), and `draw_ghost` appends the movable geoms
(`body_weldid != 0`). The two `dataid` traps are in the skill reference. At start
`_check_ghost_starts_on_the_arm` aborts if plant and ghost separate (measured
8.1e-08 m); it checks poses, not meshes — `test_viz_live.py` covers those.

**Keyboard.** `Q/A` rot, `E/D` link1, `U/J` link2 move while held and stop on
release or focus loss. `1..5` set the level: (0.6, 0.3, 0.1, 0.03, 0.01) rad/s of
jog and (5, 2, 0.5, 0.2, 0.1) degrees per step in step mode (`M`). `P` ghost, `O`
home, `X` stop (it also pins the target to the setpoint). Keys and panel move the
**target**; `ctrl` follows at most `SLEW_RAD_S` = 1 rad/s
(`erp.trajectory.slew_limit`), below the ~2 rad/s where the servos saturate. The
panel's slider and number box set an exact angle (0.1° resolution). `act` is
tendon-coupled with range `[0, 0]`: three commandable joints, not four. Verified
headless: 1 s of jog at level 5 moves 0.573°; a target of 2 rad on `rot` arrives
at ≤ 1.0000 rad/s and ends at exactly 2.0.

**Strips.** One window per link with one plot per acceleration axis (plant, the
applied measurement as dots, `h(x̂)` dashed), and one for joints (one colour per
joint, plant solid, estimate dashed) over the NIS. `acc_cols` is looked up by
name within `imu_rows`, never `0:6`. Fixed axes, ±20 m/s² and −3..3 rad: with
autoscale the 0.05 m/s² rest noise fills the plot and the arm looks like it
shakes. `nis_target` = 12 = measured channels.

**`--degrade`**, so the demo can fail (3 s scripted jog, 1437 predicts, 56
updates):

| Mode | Breaks | NIS median | Joint error |
|---|---|---|---|
| none | — | **5.70** | 0.003 rad |
| `swap` | link2's reading in link1's slot, `rows` still saying link1 (one side only) | **16 007** | 0.944 rad |
| `overconfident` | `R_declared = R / 100` | **589** | 0.007 rad |
| `zeros` | start from the keyframe, not the servoed equilibrium | **5.70** | — |

`overconfident` is the instructive one: it tracks while claiming a precision it
does not have, which is why NIS and not the error is the diagnostic.

**On exit** the demo prints a `consistency_report` and, on purpose, the caveat:
the virtual sensor draws its noise from the same `R` the filter is given and the
plant *is* the model, so this verifies the plumbing, not the estimator. On the
real arm the same filter gives NIS median 29 against a target of 12.

| Run | Predicts | Updates | Discarded | NIS median |
|---|---|---|---|---|
| scripted jog, 3 s | 1437 | 56 | 0 | 5.70 |
| interactive session, ~40 s | 19 933 | 743 | **0** | 6.29 (mean 15.75) |
| three-way demo (sine sweep) | — | — | 0 | 9.59 (mean 11.12) |

The median/mean gap is a keyboard jog being a step command: each press makes a
burst of large innovations while the blind filter infers it. Read the median for
consistency and the gap for how hard it was being driven. Headless the demo runs
at ~18× real time.

**Sessions.** Every run is recorded (`--no-save` to skip) to
`data/sessions/teleop-sim/<date>/`; `--replay DIR --headless` re-runs it and must
print `REPRODUCED EXACTLY`.

## 10. The real arm: `scripts/demo_teleop_real.py`

Same structure — session, Qt tick, window with ghost, `LivePlots`, panel — with
other sources:

| View | Simulation | Real |
|---|---|---|
| plant | the plant model, truth | the same model under the **setpoint** sent to the arm; `--plant-delay` delays it by `arm_lag_s` = 0.395 s |
| ghost | EKF on the simulated IMU | EKF on the real IMUs |
| measured | `LiveSimSensor` | `SerialIMUSensor`, every sample, rest bias subtracted |
| plots | acc | acc **and gyro** per link, ±20 m/s² and ±1.5 rad/s |

The filter is built by `build_filter` — the same function the live loop and the
offline analysis use — with `P0` of 1/5/0.5° and the rest warmed in the plant
model. The bias is estimated live with `rest_bias(expected_rest = h(x_rest))`
over a still window after homing. `apply_calibration` is not used: it would
install the rest-window `R` that was rejected (3–8× too tight). An invalid
calibration aborts, because it comes back with a zero bias that looks like
success. Time base: absolute `perf_counter`, because that is what
`SerialIMUSensor` stamps. With `--imu real` the horizon is one physics step (the
IMU stamps arrival, so nothing arrives after its stamp); with `--imu sim` it is
the config's 50 ms rounded up to whole steps (`ceil(H/dt - 1e-9)`).

### 10.1 Safety

Default `--arm dry --imu sim`, no hardware. The real arm needs `--arm real
--arm-port` and typing `yes`.
- **Homing** to [0,0,0] at speed 30, with arrival **verified by reading angles**:
  all three joints within 2°, 3 consecutive reads 0.2 s apart, abort at 20 s.
  `sync_send_angles` alone is not enough: in pymycobot 4.0.7 it returns 1 always,
  even on timeout, and its first `is_moving()` can come before the arm starts.
- If the gyros see motion in the rest window the bias is invalid and it aborts.
- Setpoint slew 0.5 rad/s (max 1.0), `ctrlrange` checked inside the API limits at
  start, ~25 Hz of setpoints on average and only when they change. Stop, close,
  Ctrl-C or a dead IMU cut the setpoints; the servos are **not** released. The
  emergency stop is the switch.
- **The J3(J2) envelope** (`data/processed/j2j3_envelope.csv`, `CoupledLimit`)
  clips twice: the target, and the setpoint after `slew_limit` (which moves joints
  independently, so the path between two envelope points can leave it). Each arm's
  `send` also runs `JointMap.check_setpoint`. With `--arm real` the envelope is
  mandatory and needs two recordings per side. Verified headless: holding link2 up
  while link1 goes 0 → 90°, 134 setpoints all inside, final J2 89.95 / J3 14.97 on
  the stop; without the demo's clip, the arm's `send` rejects at J2 = 43.9.
- **Neither `ctrlrange` nor the envelope knows about the floor.** With the FSR
  adapter the real arm can push the table; the checklist says so.

### 10.2 The FSR

`--prop fsr | fsr_stairs`, `--no-fsr`, `--fsr-threshold-mv`: `EKFFSR` on the
adapter model, the prop XML as the contact map, and the FSR row in the same
`Measurement` as the IMUs.
- `--imu sim`: the row is the plant's `<touch>` in N, threshold 1 N.
- `--imu real`: the row is `FSR.v_mv` from the same serial line (firmware
  ErisMPUFSR), in **mV above the rest level** measured in the bias window.
  Threshold 50 mV by default, **not measured on the arm**. A rest sample over the
  threshold aborts.
- A false ON in the air (a finger, a cable tug) pulls the ghost onto the nearest
  surface: in a test, 186 → 90 mm above the floor.
- A firmware without `FSR.v_mv` gets every line rejected; the IMU wait aborts and
  says how to request it (`S_F IMU_0 IMU_1 FSR`).

### 10.3 Findings on the arm (2026-12-14)

**The estimate ran ~300 ms behind the arm, and most of it was the firmware.** The
measured gyros against those predicted from the read pose correlate at 0.99, gain
1.00, **235 ms late**. In ASCII mode the firmware's streaming took the 10 *oldest*
of 12.5 samples per 50 ms tick, so its 64-slot buffer stayed full and every line
(IMU and FSR) was ~216 ms old. Patched to drain to the newest sample and flashed:
the gyro is now **10 ms** behind the read pose and the estimate ~35 ms
(`20261214-163650`). What is left is the arm itself (~172 ms from setpoint to
pose at `speed=100`).

**The IMU and FSR at ~100 Hz** (`-DERIS_ASCII_PERIOD_MS=10`, flashed): 1001
complete lines in 10 s, interval 9.5–10.5 ms (p1–p99). Rest noise: acc
0.011–0.019 m/s² (nominal 0.05), gyro 0.0013–0.0023 rad/s (nominal 0.005) — the
floor at rest, not model error, so not adopted. At 100 Hz the rest calibration
often failed because the servos keep correcting for 2–3 s after homing; `prepare`
now takes consecutive 1 s windows until one is still (`REST_TIMEOUT_S` = 10 s)
and records each attempt in `meta.json` (`calibration.attempts`).

**Reading the arm stalled the loop.** `get_error_information` never answers on the
260 (~203 ms each with the lock held), so it is not offered; `is_moving` is
opt-in (`--read-is-moving`). And a `get_angles` sent within 3 ms of a `send`
fails almost always (45 of 46; 0 of 521 from 5 ms on), so `ArmReader` waits
`SEND_GUARD_S` = 10 ms after each send. Verified on the arm: 0 failed reads, send
p99 7 ms.

**One gyro spike lost the filter for good** (`20261214-163650`). Off-plane gyros
of IMU_1 spiked to 0.61 and −1.54 rad/s — 300 σ at the nominal 0.005 — and two
updates threw link1 +21° and −18°. It never came back: with the activation
uncertain, `S` on the accelerometers is so large that gravity anchors nothing.
Fix: `EKF.huber`, `HUBER_K = 3`. Replayed: joints 7.85 → 2.82°, effector 54.6 →
17.1 mm, NEES median 5.72 → 3.20; no worse on a session without the spike
(1.40 → 1.28°). Inflating `sig_gyro` ×4 also works but drops NIS to 4.8 (the
filter would claim more noise than it has).

### 10.4 J2/J3 drift: the accelerometer model and the IMU mounting (2026-12-15)

**Symptom** (`20261215-184753`): still at J2 14.76 / J3 −0.08° by `get_angles`,
the estimate sat for 9 s at 10.8 / −3.9 with NIS ~7, so nothing warned. FSR ON
pulled it closer; releasing let it drift back. A least-squares fit of the still
accelerometers gives J2 14.66 / J3 −0.03, so the IMUs were right.

**Two causes that compound:**
1. **The accelerometer prediction.** The default `h` reads `mj_forward`'s
   instantaneous `qacc`, which on this arm is ~100× more sensitive to a small state
   offset than gravity is to the pose (servo kp/M ≈ 9000 s⁻², and the
   parallelogram tendon, `solref` 0.004, on the near-massless `act`). The filter
   explains any still residual with a phantom acceleration. Whitened singular value
   along "J2 and J3 together + activations": **9.7 against 62 715**. Started at the
   truth with +0.05 m/s² on `link1_acc` y, it walks to J2 −3.7 / J3 −3.2° in ~1 s.
2. **The mounting.** IMU_0 is rotated 4.4° from its site and IMU_1 5.9°. The rest
   bias hides that at home only: 0.15 m/s² remains on `link1_acc` at J2 = 15° and
   0.87 on `link2_acc` z at J2 = 61°. Cause 1 turns that into degrees.

**Fixes.**
- `ACC_MODEL = "gravity"` (`MujocoDynamics(accelerometer="gravity")`,
  `qacc := 0`): the same 1 σ now moves 0.07°. ~280 µs per update vs ~80. The
  default stays `"full"`, so the golden run is untouched; old sessions replay with
  their own `meta.constants.ACC_MODEL`.
- Mounting rotations: `scripts/calibrate_imu_mounting.py <sessions>` fits one `R`
  per IMU (Wahba, `erp.calibration.mounting`) on still windows, tests on held-out
  ones and writes `data/processed/imu_mounting.json` (link1 4.76°, link2 5.96°).
  The demo composes it into the real IMU's axis maps and warns if the rest tilt
  left against the read home pose exceeds 2°.

Replaying `20261215-184753` (RMS error vs `get_angles`, J1 / J2 / J3):

| Filter | Error (°) | NIS median (mean) |
|---|---|---|
| the session | 2.02 / 3.13 / 3.38 | 12.3 (59) |
| gravity only | 1.11 / 2.14 / 1.14 | 26.5 (39) |
| rotation only | 0.59 / 1.28 / 1.40 | 2.3 |
| both | **0.56 / 0.90 / 0.70** | **11.0 (14.9)** |

Out of sample, the rotation applied untouched to `183744` and `183545` (J3 ±35°,
never in the fit) brings the error from 3.4–4.6 to 0.6–1.05° RMS.

**Still open.**
- With the gravity `h`, real tangential acceleration during motion is unmodelled:
  NIS median ~44 in the J3 ±35° sessions.
- `link2_acc` x keeps 0.3–0.6 m/s² at large J2 + J3 with or without rotation —
  looks like scale/offset on IMU_1's x axis.
- NIS ~1000 during any constant-speed motion: between updates the model's servo
  brakes the link toward the old activation. That is the blindness by design; a
  higher IMU rate shrinks it.
- `20261215-182614` has a 30–40° excursion neither fix touches.

## 11. Session logs and analysis

**What is saved** (`data/sessions/<date>/`, created at start, robust to a crash;
log format 2): `meta.json` (args, constants, git, versions, bias, FSR rest,
trajectory, reader, mounting), `ticks.csv` (instant, setpoint, `x` via `repr`, σ,
plant and estimate distances, counters), `samples.csv` (each measurement as it
entered the filter), `updates.csv`, `contacts.csv` (every `Contact`, OFF
included), `setpoints.csv` (with `send_ms`) and `arm.csv` (the `get_angles`
readback, 12.5 Hz by default, `--read-hz`, `--no-readback`). Format-1 (Spanish)
sessions are converted by `scripts/migrate_sessions.py`, which backs up first.

**Bench trajectories** (`--trajectory`, `--repetitions`): `sweep` (`sine_sweep`
30/10/10° over 10 s, no contact) or a `t,j1..j4` CSV in API degrees, e.g.
`data/processed/stair_plan.csv`. They are checked before asking `yes`, slowed if
needed (`PACE_MARGIN`), and pass through the same slew, envelope and guards as
the keys. `analyze_real_session.py --export-trajectory` turns a hand-driven
session into a plan.

**Analysis**, `python scripts/analyze_real_session.py <dir> [--vary ...]`:
1. Rebuilds the filter with `build_filter` and requires the session to replay
   `x` **bit for bit**; otherwise it stops and names the tick where it diverged.
2. Replays with and without the FSR (the FSR row removed — left in with
   `fsr_row=None`, `EKF.update` would treat mV as innovation), and with
   `--vary threshold=,pen_on=,map_mm=,huber=,acc=`. Same data, only the filter
   changes.
3. Scores against the readback: joint and effector error (also at the best time
   offset; negative = the estimate is behind), estimate penetration vs the read
   pose's, NIS near and far from contacts, joint NEES with the full position block
   of `P` (`erp.analysis.metrics`), FSR confusion against `d_ref`, onset latency,
   and health (ticks, IMU, reads, `send_ms`).
4. Falsification on every run: with no contact correction, with and without FSR
   must be bit-identical.

Verified headless: replay `max |dx| = 0.0`; stairs with `--prop fsr_stairs`,
36.5 s, 730 updates, 0 discarded, 48 ON, estimate penetration 0.5 mm with FSR vs
1.8 mm without; `--vary threshold=0.5` (false ONs in the air) gives 36° of joint
error with NIS median 6.05 against 5.18 — the NIS alone does not see it, which is
why the bench scores against the arm's readback.

**Earlier real sessions** (2026-12-09/10) gave NIS medians of 5.35–84.8 without
the FSR and up to 5392 with it. They undercount (only the last update per
`ingest` was counted until `wrap_update`) and carry no readback, so they cannot be
scored.

## 12. Running and verifying

```bash
python scripts/demo_teleop.py
python scripts/demo_teleop.py --degrade swap          # the ghost detaches
python scripts/demo_teleop.py --prop fsr_stairs
python scripts/demo_teleop_real.py                    # dry arm + simulated IMU
python scripts/demo_teleop_real.py --arm real --arm-port COM6 --imu real --prop fsr_stairs --trajectory data/processed/stair_plan.csv
python scripts/analyze_real_session.py data/sessions/<date>
```

The loop has no tests (it needs a display); the arithmetic under it does:
`test_live_sensor.py`, `test_fusion_runner.py`, `test_viz_live.py`,
`test_sensor_contract.py`, `test_ekf_linear.py`, `test_plant.py`. Before and after
touching the estimation path, `python scripts/make_golden_run.py --check` must
print `OK ... at rtol=1e-12`; never regenerate the fixture to make it pass.

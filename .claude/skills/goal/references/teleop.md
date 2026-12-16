# The interactive estimator demo — mechanics

Checked on this machine (mujoco 3.11.0, pyqtgraph 0.14.0, PyQt5, Python
3.11.15). Numbers were measured, not recalled.

## The three signals

Confusing these produces a demo that looks convincing and means nothing.

| Trace | Source | Note |
|---|---|---|
| **Truth** | the **un-edited plant** (`erp.sim.plant.load_model`), stepped under the keyboard's `ctrl` | Never `blind_variant`. `test_plant.py` asserts the plant *fails* the filter's `na == 3` contract. |
| **Measured** | `LiveSimSensor` over that plant: `N(0, R)` noise, ~20 Hz, 5 ms latency | MuJoCo sensordata layout, addressed by `rows`. |
| **Estimated** | the blind EKF on `blind_variant`, pushed back through `h(x̂)[rows]`, or `propagate_to_site` for the effector | Never sees `ctrl`. |

**Say what it does not show.** The virtual IMU draws its noise from the same `R`
the filter is given, and the plant *is* the model. On the three-way demo that
lands at NIS median **9.59**; the same filter on the real arm gives **29**. The
simulated demo is a plumbing check (timestamps, rows, axis maps, loop), not
evidence the estimator is good. The demo prints that sentence itself.

## The model

```
PLANT   nq 4  nv 4  nu 3  na 0   nsensordata 15   dt 0.002
BLIND   nq 4  nv 4  nu 3  na 3   nx = 4+4+3 = 11
joints      rot, link1, link2, act
actuators   rot_servo, link1_servo, link2_servo
sensors     link1_acc, link2_acc, link1_gyro, link2_gyro, effector_pos (+ fsr_force in the _fsr models)
```

**"All joints" is three, not four.** `act` is tendon-coupled with range `[0, 0]`
and follows; the on-screen help says so.

**The ranges are asymmetric** (`rot_servo` ±2.79, `link1_servo` 0…1.57,
`link2_servo` −1.6055…1.04 rad). Clamp every jog to `model.actuator_ctrlrange`,
read from the model. On the **real** arm the box is not enough: J3's reachable
range depends on J2, so `demo_teleop_real.py` also clamps to the measured
envelope (`JointMap.clamp_rad`, `data/processed/j2j3_envelope.csv`).

## The scene, and why the floor is inside a body

`mechanical/mujoco_assets/scene.xml` holds the sky, the checkered ground and the
offscreen framebuffer size, included last by the arm XML. The floor collides
(`contype=1`/`conaffinity=2`), but the golden trajectory never touches it, so the
golden run is unmoved.

**The floor lives in its own `<body name="scenery">`, and that is load-bearing.**
MuJoCo numbers geoms by body and the world is body 0, so a geom hung straight off
`<worldbody>` takes id 0 and renumbers the arm — which moves the mesh ids the
ghost resolves. In its own body, created after the arm, meshes stay at
`[0, 1, 2, 10, 18]` with `geom_dataid [0, 1, 2, 3, 4]`. `test_plant.py` pins it;
lifting the geom into `<worldbody>` gives `[1, 2, 3, 11, 19]`.

**`mujoco.Renderer` gotchas:** the offscreen framebuffer defaults to 640x480 and
the renderer refuses anything larger (`scene.xml` sets 1280x720), and a second
`Renderer` in the same process renders black unless the first is `.close()`d.

## The ghost overlay, and the trap in it

`draw_ghost` runs `mj_forward` on a second `MjData` holding x̂ and appends one
translucent geom per movable model geom to the renderer's scene
(`append=True`). For meshes it sets `dataid`, and there are **two** traps in
that one field:

1. **`mjv_initGeom` leaves `dataid = -1`.** Forget it and the spheres and
   cylinders still draw, so the ghost half-appears.
2. **The value is `2 * geom_dataid`, not `geom_dataid`.** The render context
   holds two entries per mesh; `mjv_updateScene` writes the doubled index
   (`[0, 2, 4, 6, 8]` against `geom_dataid` `[0, 1, 2, 3, 4]`). The undoubled
   value draws a *different link's* mesh, and since each mesh's compiled frame is
   ~120° off identity, that **reads as a rotation bug** — `geom_xmat` is fine.

**Test against MuJoCo, not a hand-written value.** `test_viz_live.py` builds a
real scene with `mjv_updateScene` at the same `qpos`, indexes it by `objid`, and
asserts type, pos, mat and dataid agree. The earlier test asserted
`dataid == geom_dataid` and pinned the bug for two commits.

**Draw only what can move.** `ghost_geom_ids` keeps geoms with
`body_weldid != 0`; it drops the ground plane (which would z-fight the floor) and
`base_link`. Scene slot is therefore not model geom id. Alpha ~0.35.

## The window and the keyboard

- One Qt main window (`scripts/teleop_window.py`): the scene widget in the centre,
  the `LivePlots` strips and the control panel as docks.
- Qt delivers key **release**, so joints move only while held, and stop when the
  window loses focus. Step mode (`M`) makes each press one fixed step.
- The setpoint is slew-limited (1 rad/s in sim). Above ~2 rad/s the servos
  saturate, which looks like a filter problem and is not.
- The old passive viewer could not be used: every letter A–Z is a viewer
  shortcut, and its render flags (`W`, `S`, `R`, `G`, `K`, `L`) are unreachable
  from Python. The keymap still avoids those letters.

## Timing

| Quantity | Value |
|---|---|
| Physics step | 2 ms (500 Hz) |
| IMU | ~20 Hz, 5 ms latency |
| Render / tick | ~60 Hz (8 physics steps per tick) |
| Paired EKF predict+update | ~131.5 µs |
| Filter cost per wall-clock second | 500 × 131.5 µs ≈ 66 ms, ~7% duty |

- **Pace on absolute deadlines** (`core.clock.RateLoop` or a Qt timer), never a
  cumulative `sleep(1/rate)`: over 76 ticks at 25 Hz the cumulative loop ends
  +65.4 ms late, absolute deadlines +0.0 ms.
- **Advance with `advance_to_safe(t)`, not `advance_to(now)`.** A sensor stamps
  the sample instant and hands it over later, so a filter advanced to now drops
  it — intermittently, which is what lets it survive a demo.
- **`buffer_horizon` must be > 0 and a whole number of physics steps**:
  `ceil(latency/dt)*dt` = 6 ms. 0 applies 0 of 58 updates; 5 ms (2.5 steps)
  lands on a rounding tie and drops 41 of 58. Drain/ingest once per render tick,
  not once per physics step.
- **~25 predicts per update** is the accuracy limit; the strips mark update
  instants.

## Traps carried over from the three-way demo

- **Initialise from the servoed equilibrium** (`erp.sim.plant.warmup_to_rest`),
  not the keyframe: `link2_acc_x` at rest is 9.810 warmed vs 4.144 from `home`
  with `act = 0`. It does not survive the run (the tendon recovers in ~2 steps),
  so do not claim it wrecks the filter.
- **Never hardcode sensordata slices.** Use `erp.sim.plant.sensor_layout` or
  `erp.sensors.mujoco.rows_of`.
- **Take the wiring from `config/estimation.yaml`** via `erp.io.config`.
  IMU_0 → link1, IMU_1 → link2.
- **Plot the full covariance block, not `sqrt(diag(P))`.** The effector
  ellipsoid's major axis sits a median 24.9° off the nearest world axis.
- **One 12-channel update, not four 3-channel ones** — ~360 µs against ~1.4 ms.

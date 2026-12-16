---
name: goal
description: Build and run the interactive estimator demo for this repo — a live MuJoCo scene you fly the MyPalletizer260 around in from the keyboard, with the blind EKF's estimate drawn over it as a translucent ghost, beside real-time pyqtgraph strips of the noisy IMU measurements, the estimated state and the true state. Use this whenever the user asks to see, watch, drive, jog, teleoperate or "play with" the arm, to see the filter against truth, to see the estimate diverge, or for "the demo". Also use it for any change to that demo's plotting, keyboard control, ghost overlay or live sensor. Prefer it over ad-hoc implementation, because the golden-run, import-direction and mujoco-boundary guarantees this repo depends on are silent when broken.
---

# /goal — the interactive estimator demo

One window you drive the arm in, and live strips that show whether the filter is
keeping up.

The thesis: **the EKF is blind to the control by construction.** It never sees
your keypress; it estimates the servo activations from two noisy IMUs alone. When
you jog a joint and the ghost lags, then catches up, you are watching the filter
*infer* a command it was never given — the one claim a plot of a sine sweep
cannot show.

## Arguments

| Invocation | Does |
|---|---|
| `/goal` | Run the simulated demo (`scripts/demo_teleop.py`) |
| `/goal degrade <mode>` | Run the falsification (`swap`, `overconfident`, `zeros`) |
| `/goal real` | The hardware sibling, `scripts/demo_teleop_real.py` — **ask first** (§ 6) |
| `/goal check` | The verification commands of § 4, nothing else |

## 1. Orient

Read before touching anything:

1. `references/teleop.md` — the verified MuJoCo / Qt / pyqtgraph mechanics and
   the traps. Everything in it was checked on this machine.
2. `references/invariants.md` — what a change here must not break.
3. `docs/demo_teleop.md` — the pipeline end to end, and the real-arm findings.
4. `CLAUDE.md` — conventions and the current state.

**Confirm the tree is green before you start** (§ 4). A red golden check usually
means the data moved, not the code.

## 2. What exists

```
   keyboard ──► ctrl setpoints ──► PLANT model (un-edited)  ──► truth
                                        │                        │
                                        ▼  live sampling         │  solid
                                   LiveSimSensor ──► Measurement │  render
                                        │  @20 Hz + N(0,R)       ▼
                                   FilterRunner ──► blind EKF ──► GHOST render
                                   (advance_to_safe)  (never sees ctrl)
```

| Piece | Where |
|---|---|
| Live virtual IMU | `erp/sensors/live.py` (`LiveSimSensor`, in the `Sensor` contract suite) |
| Live strips | `erp/viz/live.py` (`LivePlots`, `[live]` extra) and `erp/viz/strips.py` |
| Ghost geoms | `erp/viz/ghost.py` (`draw_ghost`, render-only mujoco caller) |
| The window | `scripts/teleop_window.py` |
| Session logging | `scripts/teleop_log.py`, `scripts/teleop_log_real.py` |
| Sim demo | `scripts/demo_teleop.py` |
| Real-arm demo | `scripts/demo_teleop_real.py` |

Settled decisions — if one turns out wrong, say so and why; do not quietly
change it:

- **One Qt window.** The scene renders off-screen with `mujoco.Renderer` into a
  Qt widget; the `LivePlots` strips (`show=False`) and the control panel dock
  beside it. The passive viewer is gone: it is a GLFW window Qt cannot hold. The
  ghost goes into the renderer's scene with `draw_ghost(..., append=True)`.
  Measured: 1.36 ms/frame at 1280x720 with the ghost, 62 Hz tick, 0 discarded.
- **Qt owns the main loop.** A `QTimer` at ~60 Hz steps physics, ingests
  measurements and redraws.
- **The keyboard jogs `ctrl`, never `qpos`.** Writing `qpos` breaks the tendon
  equality; the resulting state reads 345 m/s² on `link2_acc_x` against ~9.8.
- **Keys move while held** (Qt reports release): `Q/A` rot, `E/D` link1, `U/J`
  link2, `1..5` speed level, `M` step mode, `P` ghost, `O` home, `X` stop.
- **pyqtgraph, not matplotlib.** matplotlib cannot hold 30 Hz on a growing strip.
- **Sessions are recorded** by default (`--no-save` to skip) under
  `data/sessions/`, in log format 2. `--replay DIR --headless` re-runs a sim
  session and must print `REPRODUCED EXACTLY`; `scripts/analyze_real_session.py`
  does the same for a real one ("replayed bit for bit").
- **Props are wrapper models** (`--prop box|stair|stairs|fsr|fsr_stairs`). The
  plant compiles from the wrapper, the blind model always from the bare arm XML,
  so a prop is unmodelled dynamics and a bump spikes the NIS. With `fsr*` the
  filter is an `EKFFSR`; `--no-fsr` is its falsification.

## 3. Make it able to fail

| `--degrade` | Effect | Measured (3 s scripted jog) |
|---|---|---|
| `swap` | link2's reading into link1's slot, `rows` unchanged | NIS 16 007, ghost detaches |
| `overconfident` | declared `R` 100× tight, noise still honest | NIS 589, tracks but over-claims |
| `zeros` | start from the keyframe, not the servoed equilibrium | **NIS unchanged** (5.70) |

**Be precise about `zeros`.** Its 113-σ bias in `h(x₀)` does not survive: the
tendon equality pulls the state back in ~2 physics steps, before the first
measurement. The two that genuinely degrade are `swap` and `overconfident`.

## 4. Verify

```bash
ruff check software/src software/tests
mypy software/src
grep -rEl "^\s*(from|import)\s+erp\.(sensors)" software/src/erp/estimators software/src/erp/models
pytest -q
python scripts/make_golden_run.py --check
git status --short data/processed/ data/raw/
```

Run them from the project env (`erp` on the anaconda3 machine, `EKF` on the
miniconda3 one; see CLAUDE.md). The grep must print nothing; the golden check must
print `OK: reproduces golden_ekf_run.npz at rtol=1e-12`; the `git status` must be
empty — a green golden check against a regenerated fixture proves nothing. This
work should not move a digit of the golden run; if it does, you touched the
estimation path. Do not regenerate the fixture.

`scripts/` is not linted or type-checked by CI: run `ruff` over a changed script
by hand. The live loop has no tests (it needs a display); the sensor, strips and
ghost do, and `--replay --headless` is the loop's regression check.

## 5. Record it

- Docstrings state units and reference frames, and *why* a choice is
  load-bearing.
- Measured numbers go in a docstring or `docs/demo_teleop.md`, never only in a
  commit message.
- Update `CLAUDE.md` if a module, extra or mujoco caller is added.
- Commit as `feat:` / `fix:` with the repo's attribution line.

## 6. Stop and ask

- **Never run `notebooks/mypalletizer260EKF.ipynb` cells 14–15.**
  `SEND_TO_ROBOT = True` and `RUN_ROBOT_WITH_IMU = True` are committed: they open
  the serial ports and drive real hardware.
- **`demo_teleop_real.py --arm real` moves the real arm.** Its default
  (`--arm dry --imu sim`) touches no hardware; anything else needs the user's go.
- The golden run moves and you believe it should.
- The work drifts toward a non-goal: grasp planning, manipulation policy,
  learning-based control, or hard real-time guarantees in Python.

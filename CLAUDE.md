# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Read this file before `README.md`. The README,
`docs/adr/0001-multi-rate-fusion.md` and `docs/theory/finger_imu_ekf.md`
describe the **previous** design (a 2-link finger with a hand-written LTI
model and a `FusionEngine`), which was deleted in `1987f00`/`3ada284`.
See "Documentation that no longer matches the code" at the bottom for
what in them is still true.

`AGENTS.md` was **deleted** (2026-09-22), not superseded. It was a
shorter restatement of these rules with nothing keeping the two in sync,
and it had drifted into being wrong rather than merely stale: it named
an `erp` environment (true on one of the two machines, see Commands),
told agents four ABCs in
`models/base.py` and `estimators/base.py` were the frozen contract
(`estimators/base.py` was deleted in `1987f00`; `models/base.py` is now
a numpy `DiscreteDynamics` protocol), and directed new estimators to be
registered in `config/` YAML, which holds the IMU wiring and nothing
else. This file is the only agent guide. If you re-add a second one,
you are re-adding that drift.

## Commands

**Commands shown to the user are written short.** The user always runs
them from the repo root (`...\preERP>`), so write `python scripts/x.py`
with repo-relative paths: no `cd`, no absolute paths, no full
interpreter path. The full-path rule below is for commands the agent
runs itself through its own shell tools.

**This checkout is worked on from TWO machines, and the project env is
named differently on each.** Find out which one you are on before you
run anything:

| Machine | conda root | Project env | `conda env list` shows |
|---|---|---|---|
| A | `C:\Users\nicoa\anaconda3` | **`erp`** | `erp`, `ML`, `esp`, `loco-mujoco`, `nemotron`, `wearable`, ... |
| B | `C:\Users\nicoa\miniconda3` | **`EKF`** | `base`, `EKF`, `MATH` |

Call the interpreter by full path
(`C:\Users\nicoa\anaconda3\envs\erp\python.exe` or
`C:\Users\nicoa\miniconda3\envs\EKF\python.exe`). Never install into
`base` on either machine. On A, spyder needs `base`'s PyQt5.

Both envs are Python 3.11.15 with numpy 2.4.6, mujoco 3.11.0, mypy
2.3.1, pytest 9.1.1, matplotlib 3.11.1, pyyaml 6.0.3, pyserial 3.5,
pyqtgraph 0.14.0, PyQt5 5.15.11, pymycobot 4.0.7, and `erp` installed
editable. They differ in one way: ruff is 0.16.3 in `erp` against 0.16.4
in `EKF`. **`erp` had no `pymycobot` until 2026-12-09.** Running
`demo_teleop_real.py --arm real` failed with `ModuleNotFoundError` in
`MyPalletizerArm.__init__`, before any port opened. 4.0.7 was then
installed to match `EKF`; it pulled in `bleak` and `winrt-*`. Machine A
verified 2026-12-09; machine B verified 2026-09-23.

**Earlier versions of this paragraph flipped twice** (2026-09-22,
2026-09-23). Each author "corrected" the other with a `conda env list`
run on their own machine. Both runs were right and both conclusions were
wrong. Re-run a fact before you re-state it, and say which machine you
ran it on.

**On machine A, Windows Smart App Control blocked MuJoCo on 2026-11-09.
It was then turned off, and `import mujoco` works again** (re-verified
2026-11-15: mujoco 3.11.0 imports, full suite and golden check green).
Keep the diagnosis, because SAC can come back on, for example after a
Windows reset. The symptom is `import mujoco` failing with `ImportError:
initialization failed`. Underneath it is "An Application Control policy
has blocked this file" on `mujoco\_enums.cp311-win_amd64.pyd`, in any
terminal.
- `HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState`
  read `1` (enforcing).
- CodeIntegrity/Operational logged events 3033 and 3077 for the file.

While it is blocked, every `mujoco`-marked test, the golden check and
every script fail to run, and that is an environment failure, not a
regression. ruff, mypy and the fast tests still work. Three test modules
(`test_analysis`, `test_dynamics`, `test_plant`) import mujoco at module
scope, so they error at collection even under `-m "not mujoco"`.
**Run `python -c "import mujoco"` before trusting any red mujoco test on
A.**

`EKF` also still carries `scipy` 1.17.1. Nothing imports it; that is left
over from an install older than P0's dependency change. Re-run
`pip install -e ".[dev]"` if you want the metadata to match
`pyproject.toml`.

```bash
# Setup (either path) -- from the REPO ROOT, note the "."
git lfs install
pip install -e ".[dev]"                 # add [app] for real hardware, [viz] for matplotlib
conda env create -f environment.yml     # installs -e .[dev,viz]; creates `erp` (machine B uses `EKF`)

# The checks CI runs, in the order ci.yml runs them.
# Re-run 2026-12-09 on machine A (`erp`) at 383a62f (main; only untracked
# files dirty), and every figure below still held, golden check included.
# The earlier runs were 2026-11-30 at f29962c and 2026-11-15 at a4cd8cb:
ruff check software/src software/tests  # clean (A, 2026-12-14, after deleting test_EKF.py -- see below)
mypy software/src                       # strict; clean (54 files, A, 2026-12-15)
grep -rEl ...                           # import-direction, the 3rd step -- BEFORE pytest; prints nothing
pytest -q                               # 457 passed, 1 skipped, ~5 s (A, 2026-12-15, after the gravity-accelerometer + mounting tests)

# software/tests/test_EKF.py (added in e9bfb13) was a scratch file: three
# unused imports and `print("Todo good")`, no tests. Its 5 ruff errors
# (I001 + 4x F401) were the only thing keeping CI red. Deleted 2026-12-14
# (working tree; not yet committed).

# The earlier red test is FIXED. f0a8e49 had made test_the_scenery_is_index_safe
# assert that the plant's floor does not collide. That assertion now lives in
# test_blind_floor_does_not_collide, and it checks the BLIND model. The plant's
# floor is solid on purpose; the filter's model never collides.

# The fast loop while working. `mujoco` marks the tests that need mujoco AND
# the Git-LFS model assets -- that shared requirement, not what they assert.
pytest -q -m "not mujoco"               # 341 passed, 1 skipped, 72 deselected, ~3 s (A, 2026-11-15)
                                        # (+3 collection errors when mujoco cannot import)

# The golden check. Not a separate CI step: `test_golden_run.py` imports
# `run_pipeline` from this script, so `pytest` covers it. Run it directly
# anyway -- it prints the per-key diffs and the summary scalars.
python scripts/make_golden_run.py --check   # must print: OK ... a rtol=1e-12

# Single test file / single case
pytest software/tests/test_sensor_contract.py -q
pytest software/tests/test_clock.py::test_micros_wraparound_does_not_jump_back -q

# Import-direction check (what CI greps; run manually before pushing)
grep -rEl "^\s*(from|import)\s+erp\.(sensors)" software/src/erp/estimators software/src/erp/models
# any match is a violation -- the command should print nothing
```

### If the golden check goes red, suspect the log before the code

**It was red from `677540e` until `60e2d07` (2026-09-22), and the code
was never why.** That episode is worth keeping, because the shape of it
will recur: `677540e` committed a 2026-09-21 *re-recording* of
`data/raw/imu_trajectory_raw.csv` (73 measurements / 1872 steps / 3.60 s
against the fixture's 72 / 1848 / 3.55 s) **without** regenerating
`data/processed/golden_ekf_run.npz`. `pytest -q` failed 12 tests, all in
`test_golden_run.py`, `--check` reported shape mismatches plus large
rtol misses on `imu_bias` and the NIS scalars, and CI on `main` was red
on a **clean tree** — so the advice this section used to give, "check
`git status` on `data/raw/`", pointed at nothing.

The diagnosis that worked, and the one to repeat: `run_pipeline(root_dir=...)`
pointed at a shadow root holding the *previously committed* CSV
(recovered from `.git/lfs/objects/12/0a/120a1573…`, or just
`git show <rev>:<path>` plus the LFS object) reproduced the fixture at
worst rtol **0.000e+00**, every key, on unchanged sources. That isolates
data from code in about a minute and is worth doing before reading a
single line of the estimator.

`60e2d07` restored the log. The options, in order of preference:

1. `git checkout <rev> -- data/raw/imu_trajectory_raw.csv` if the new
   recording was incidental — the fixture goes green immediately. Note
   the `<rev>`: once the recording is committed, a bare
   `git checkout --` restores the *failing* file.
2. Keep the new recording *and* regenerate the fixture
   (`python scripts/make_golden_run.py`, no `--check`) — but that is the
   deliberate act described below, and it must be committed together
   with the CSV in one commit that says so. A regenerated fixture
   defends nothing unless the log it was generated from is the log in
   the tree. Costed: it moves `nis_median_moving` 29.10 → 42.4 and every
   figure quoted from the fixture in this file and in ADR-0002 with it.

Do **not** loosen `--rtol` to paper over this; the failure is in the
shapes, which no tolerance reaches.

That re-recording is also why the notebook changed, and **those changes
are committed**: cell 14 has `SEND_TO_ROBOT = True` and cell 15
`RUN_ROBOT_WITH_IMU = True`, with `ROBOT_PORT = "COM6"` and
`IMU_PORT = "COM7"` hard-coded. Running
`notebooks/mypalletizer260EKF.ipynb` top to bottom **opens both serial
ports and drives the arm** — that is the state of `main`, not a dirty
working tree, so it is what a fresh clone gets. ADR-0002 § 3.1 is still
accurate about this.

**Run the golden check before and after any change to the estimation
path.** `data/processed/golden_ekf_run.npz` is a frozen end-to-end run of
the filter over the committed IMU log, and `--check` re-runs the pipeline
and diffs it at `rtol=1e-12`. Ten phases of refactoring have moved code
under it — the trajectory generator, the blind-model build, the rest
state, the whole EKF, at P5 the filter loop, at P6 the rest-window
calibration, at P7 the wiring definition and at P8 the lag estimator and
the site propagation — without moving one digit, and that is the only reason any
of it can be believed. If it fails after a refactor, the
refactor changed the numbers; do not regenerate the fixture to make it
pass. Regenerating is a deliberate act that needs saying out loud.

Two known soft spots in it: `rtol=1e-12` has only ever been checked on
Windows, and CI runs ubuntu on 3.10 and 3.11, so a cross-platform failure
is plausible and the honest fix is loosening to ~1e-9, not regenerating
per platform. The fixture's own metadata confirms how narrow the evidence
is — `meta_platform` is `Windows-10-10.0.26200-SP0`, `meta_python`
3.11.15, `meta_numpy` 2.4.6, `meta_mujoco` 3.11.0, i.e. exactly the `EKF`
env on this one machine. And the lag it reports is 400 ms against the
~395 ms quoted below — a 2.5 ms search grid makes those adjacent points,
but the two figures may simply come from different recordings. Three
recordings have now reported **400, 405 and 400 ms**, which settles it:
the spread is recording-to-recording, not a bug.

**`mujoco` is a core dependency, not an extra.** ADR-0002 phase P0 moved
it into `dependencies` and dropped `scipy`, which nothing had imported
since `models/discretize.py` was deleted. `erp.sim`, `erp.sensors.mujoco`
and `erp.estimators` import mujoco at module scope, because MuJoCo *is*
the model — so it was never optional, and while it sat in `[app]` CI
installed `.[dev]` and type-checked a tree missing its central
dependency. The `[app]` extra is now device access only: `pyserial` for
the Teensy, `pymycobot` for the arm, both imported lazily.

**Both `[app]` packages are installed in both envs** (pyserial 3.5,
pymycobot 4.0.7; `EKF` verified 2026-09-23, `erp` since 2026-12-09). As a result, a local `pytest`
**never** tests either lazy-import boundary: `erp.robot` -> `pymycobot`
and `sensors/imu_serial.py` -> `pyserial`. The only check on them is CI,
which installs `.[dev]` alone. A green local run says nothing about how
the tree behaves without those packages.

Since ADR-0002 phase P4 the estimator no longer imports mujoco at all:
`estimators/ekf.py` holds a `DiscreteDynamics` (a numpy-only protocol in
`models/base.py`), and `sim/dynamics.MujocoDynamics` is what satisfies it
with physics. `erp.sim` and `erp.sensors.mujoco` still import mujoco at
module scope. The tests split accordingly — most run without mujoco, and
the ones that need it carry the `mujoco` marker.

**Always install from the repo root, with the `.`.** There is no
`pyproject.toml` or `setup.py` under `software/`; the single packaging
file is at the root and already points at the nested sources
(`packages.find` → `software/src`, `testpaths` → `software/tests`). The
`pip install -e "./software[dev]"` form is not a typo but an
impossibility.

**`pyyaml` is also core, since P7**, on the same test: `erp.io.config`
imports it at module scope to turn `config/estimation.yaml` into the
typed dataclasses that are now the single definition of the IMU wiring,
and a config file is not device access. It is pure Python and installs
everywhere, so none of the reasons that keep `pyserial` and `pymycobot`
in `[app]` apply to it.

**`pyqtgraph` + `PyQt5` are the `[live]` extra, added for the teleop demo.**
Not folded into `[viz]`: that is matplotlib, and this is a different
backend for a different job. matplotlib redraws a whole figure and
cannot hold a 30 Hz strip, which makes the viewer stutter in a way that
reads as a physics problem. Both are already installed in `EKF`
(pyqtgraph 0.14.0, PyQt5 5.15.11), and
`pyproject.toml` has carried a comment since P0 about pyqtgraph having
been a dependency here once. Nothing in `erp/` imports either at package
scope — `erp/viz/__init__.py` withholds `erp.viz.live` — so a tree
without them imports and tests clean.

**`632d1b0` (2026-09-24, "Fixed some missing dependencies") broke two
halves of the paragraph above, and it is unresolved.** It added
`pyqtgraph` and **`PyQt6`** to `[dev]`, while `[live]` still says `PyQt5`.
1. CI installs `.[dev]`, so CI now **has** pyqtgraph and a Qt binding. It
   no longer tests the "imports clean without them" property, and nothing
   else does either, because `EKF` has them too.
2. `EKF` has PyQt5 5.15.11 and **no PyQt6**, and `viz/live.py`'s
   docstring reasons about PyQt5's `.pyi` stubs. Re-running
   `pip install -e ".[dev]"` there puts both bindings in one env, and then
   pyqtgraph's import order decides which one the demo runs on, not this
   repo. Verified 2026-10-21 by reading `pyproject.toml` and `pip list`;
   CI's actual behaviour after the change has not been checked.
Decide which binding is intended, and whether Qt belongs in `[dev]` at
all, before relying on either extra.

**Dependencies are declared once, in `pyproject.toml`.**
`environment.yml` supplies only the interpreter and pip, then installs
`-e .[dev,viz]`. Do not re-add package lists to `environment.yml`: the
two lists drifted last time and disagreed about what an environment
should contain.

**The ruff rule set is pinned by `[tool.ruff.lint] select`, not left to
the default** (`E,F,I,UP,B,RUF`). ruff's *default* set went from 59
rules in 0.12 to 413 in 0.16, so with no `select` the answer to "does
this tree lint clean?" depended on which ruff the developer happened to
have. If lint fails, fix the code — do not edit `select` to make it pass.

Python 3.10 is the floor (`requires-python`, `[tool.mypy]
python_version`, `[tool.ruff] target-version`, and the lower leg of the
CI matrix). The conda env is 3.11, so it will happily run 3.11-only
syntax that CI rejects; mypy and ruff catch it locally.

## What this project is

`erp` supports state estimation on an **Elephant Robotics MyPalletizer260**
4-DOF arm: an EKF over MuJoCo dynamics, fed by two MPU-style IMUs
streamed from a Teensy 3.6 over USB serial. It is one of three coupled
tracks (software / mechanical / electronics & firmware); this repo's
code work is almost entirely in `software/` and `notebooks/`.

The earlier target — a 2-link robotic finger with contact-force sensing —
is where the design precedent comes from, but none of its code survives
in the package. The arm is real hardware that exists; the finger was
simulation plus a plan.

**`notebooks/mypalletizer260EKF.ipynb` is the application.** The `erp`
package is the library it pulls from, and the package grew by extracting
pieces of it — ADR-0002 is the plan for that, and phases P0 through P4
are done. What the notebook still owns: the `run_trajectory` loop
(P5's), the EKF driver `run_imu_ekf` (P5's, and currently living in
`scripts/make_golden_run.py`), the configuration values, the plots, and
the narrative. What it no longer owns, despite older text saying so: the
trajectory generator, the blind-model compilation, the arm classes, the
range guard and the root finder.

When deciding where new code goes: if it would work unchanged against a
different arm or a recorded log, it belongs in `erp`; if it knows about
*this* trajectory, *this* API's degree conventions or *this* plot, it
stays in the notebook. Measured constants are the exception — they move
with the code that they annotate, or into ADR-0002. They are not deleted.

**Non-goals — do not add these:** grasp planning, manipulation policy,
learning-based control, or hard real-time guarantees in the Python layer
(<1 kHz timing is firmware's job). If a task drifts toward these, flag
it instead of implementing it.

## The one rule that overrides everything else

> Hardware access enters the stack through `Sensor`, and nowhere else.

`software/src/erp/core/`, `models/`, `estimators/` and `sim/` must
**never** import from `software/src/erp/sensors/`, `firmware/`, or any
ROS 2 package (`ros2_ws/`). CI greps for it, and it is enforced in
review regardless of whether the code works.

Why this matters concretely: every estimator must be runnable in a
notebook, in CI, and against recorded data with zero hardware attached.
The moment `estimators/` reaches into `sensors/`, that stops being true.

If you need a new measurement backend, add it as a `Sensor` subclass —
`SerialIMUSensor` for a live device, `ReplaySensor` for a log,
`SimSensor` for recorded MuJoCo output, or a new `StreamSensor`
subclass for another live link. Never route device access through the
core.

**MuJoCo is the deliberate exception, and it is a real change of
position.** MuJoCo is treated as *the model*, not as hardware: it is
deterministic, installs everywhere, and needs no device attached, so the
property the import rule protects still holds. ADR-0001 § D5 ("MuJoCo
stays behind `SimulatedSensor`, never as a `ProcessModel`") was overruled
by the rewrite and ADR-0001 was not updated. Do not cite D5 as current
policy, and do not use this exception to justify another one.

Since P4 the exception is **narrower than it was**, and worth knowing
precisely: `estimators/ekf.py` no longer imports mujoco. It holds a
`DiscreteDynamics` — a numpy-only protocol — so the filter runs against
`LinearDynamics` with mujoco absent from `sys.modules` entirely, which is
how it gets compared to a closed-form Kalman filter. `models/` and
`core/` are mujoco-free and must stay that way. **Four** modules touch the
mujoco API today -- it was three until the teleop demo:

```
software/src/erp/sim/mujoco.py       f/F/h/H, the paired forms, make_Q
software/src/erp/sim/plant.py        load_model, blind_variant, sensor_layout, and since
                                     c29e5b7 the contact geometry: geoms_por_clase,
                                     distancias, distancia_con_jacobiana (mj_geomDistance
                                     + mj_jac) -- a MEASUREMENT map, not dynamics
software/src/erp/sensors/mujoco.py   rows_of, make_R
software/src/erp/viz/ghost.py        draw_ghost -- RENDERING ONLY, see below
```

**`viz/ghost.py` is the fourth and it is a narrow, deliberate opening.** The
rule's stated purpose is that no `Any` escapes into the estimator under strict
mypy, because mujoco ships no `py.typed`. `draw_ghost` returns an `int` and
writes into an `MjvScene`; nothing it produces reaches a filter, and it wraps
every value it reads the way `erp.sim.mujoco` does. It draws the EKF's estimate
over the plant as a translucent overlay, which is a picture, not physics. **Do
not read this as licence to put dynamics anywhere but `erp.sim.mujoco`** -- that
part of the rule is unchanged.

**`erp.sim.mujoco` is the only module allowed to call `mj.*` for the
dynamics**, and every function there wraps its result in
`np.asarray(..., dtype=np.float64)` or `int(...)` before returning, so no
`Any` escapes the untyped boundary. When adding physics, add it there and
wrap it in a class elsewhere — that is why `MujocoDynamics` lives in
`sim/dynamics.py` but calls into `sim/mujoco.py` rather than mujoco.

**Do not treat a green pipeline as proof you honored the rule.** The
check is a single grep for `^\s*(from|import)\s+erp\.(sensors)` over
`estimators/` and `models/` only, so it does not catch:

- relative imports — `from ..sensors import SerialIMUSensor` passes CI;
- `erp.sim/`, `erp.core/`, `erp.io/` — not scanned at all;
- `firmware/` or ROS 2 imports (`import rclpy`), despite the rule text;
- indirect reach-through, e.g. importing a `calibration/` module that
  itself imports `sensors/`. **That example stopped being hypothetical at
  P6**: `erp/calibration/` exists, and it imports `erp.core.types` and
  numpy and nothing else in `erp`. The dependency runs
  `sensors/` → `calibration/`, one way. Keep it that way — reversing it
  would put a hardware import one hop from anything that calibrates.

The rule is broader than its enforcement. Verify by reading the import
block. The tree is currently clean under the broader reading.

## Architecture: MuJoCo is the model, and the measurement is a row index

The single idea that explains the package: **nobody writes down `A`,
`B`, `h` or a Jacobian.** MuJoCo holds the dynamics and the sensor
definitions, and the filter asks it. Seven pieces implement that, and
they only make sense together.

1. **`sim/mujoco.py` — `f_dyn` / `F_dyn` / `h_dyn` / `H_dyn`.** Each one
   loads the filter state into an `MjData` (`mj_resetData` first, so no
   residual state leaks between calls), runs `mj_step` or `mj_forward`,
   and reads back. `F` and `H` are the `A` and `C` blocks of
   `mjd_transitionFD`. The state vector is `[qpos[:nv], qvel[:nv],
   act[:na]]` — note `nv`, not `nq`: positions live in the **tangent**
   space, which is what makes the finite-difference Jacobian valid.
   `state_dim` is the only correct source for `nx`.

   Since P4 these have **paired forms**, `step_with_jacobian` and
   `observe_with_jacobian`, which return `(x_next, F)` and `(z, H)` from
   one `MjData` load. They are what `MujocoDynamics` calls, and they are
   bit-identical to calling the four separately. **`observe_with_jacobian`
   runs a second `mj_forward` and it is not redundant**:
   `mjd_transitionFD` restores `qpos`/`qvel`/`act` but leaves
   `sensordata` at its last finite-difference perturbation, so reading it
   directly gives a `z` wrong by 4.3e-4 — about 1% of one `sig_acc`,
   small enough to look like a tolerance problem. Do not "simplify" it
   away.

2. **`models/base.py` — `DiscreteDynamics`.** A protocol with `nx`,
   `nz`, `nu`, `dt`, `step(x, u) -> (x_next, F)` and
   `observe(x, u) -> (z, H)`. Pure numpy; this is the seam that keeps an
   `MjModel` out of the filter. Two implementations:
   `sim/dynamics.MujocoDynamics` (physics) and
   `models/linear.LinearDynamics` (constant Jacobians, no mujoco).
   Returning pairs rather than four separate methods guarantees the value
   and its Jacobian come from the *same* linearisation point. It also
   halves the `MjData` loads, but that is worth about 8%, not the 50% the
   count suggests — `mjd_transitionFD` runs `nx+1` internal evaluations
   and is the actual cost.

3. **`estimators/ekf.py` — `EKF`.** Joseph-form update, `np.linalg.solve`
   throughout, `make_spd` after every touch of `P`. It holds a
   `DiscreteDynamics`, **not** an `MjModel`. It is **blind to the control
   by construction, permanently — a project decision, not a transitional
   state**: `self.u_blind` is a zeros vector allocated once, and neither
   `predict` nor `update` takes a `u` parameter. The guarantee is that
   there is nowhere to put a control, not that callers refrain from
   passing one, and a test asserts it by signature. Do not add a `u`.
   Whether blindness is *sound* depends entirely on the model handed to
   it — see the next point.

   **`EKF.huber` (2026-12-14) is an opt-in per-channel Huber inflation**,
   `None` by default, so the golden run is untouched. With a `k`, a channel
   more than `k` sigma out of its own `S` (not of `R`) enters with `R`
   inflated to exactly `k` sigma. `demo_teleop_real.py` sets 3. It exists
   because one off-axis gyro spike (300 sigma against a nominal, unmeasured
   `sig_gyro` 0.005) threw link1 20 degrees on the arm, and the filter never
   came back: with the activation uncertain, `S` on the accelerometers is so
   large that gravity anchors nothing. `docs/demo_teleop.md` section 14c has
   the replay numbers.

   **The accelerometer prediction is the trap behind "J2/J3 jump to a wrong
   pose" (2026-12-15, `docs/demo_teleop.md` § 14d).** The default `h` reads
   `mj_forward`'s instantaneous `qacc`. On this arm that `qacc` is ~100× more
   sensitive to a tiny state offset than gravity is to the pose: servo kp/M ≈
   9000 s⁻², plus the parallelogram tendon (`solref 0.004`) on the
   near-massless `act` joint. So the filter explains any static residual with a
   phantom acceleration. Whitened singular value 9.7 against 62 715; a 1σ
   residual parks J2/J3 at −3.7/−3.2°, and FSR contact only holds it while ON.
   `MujocoDynamics(acelerometro="gravedad")`
   (`erp.sim.mujoco.observe_gravedad_with_jacobian`, `qacc := 0`, FD Jacobian,
   ~280 µs vs ~80) fixes it. `demo_teleop_real.py` uses it (`ACC_MODELO`); the
   default stays `"completo"`, so the golden run is untouched. Old sessions
   replay with `"completo"`, read from `meta.constantes.ACC_MODELO`, absent
   meaning completo. `test_dynamics.py` carries the fixed-point falsification.

   `update(z, rows, R=None)` accepts a per-measurement `R` and otherwise
   falls back to `self.R[ix_(rows, rows)]`. Both give the same answer
   today because the sensor's `R` is built as that same block; they
   diverge once `calibrate()` runs on the arm.

4. **The blind model.** `erp.sim.plant.blind_variant` loads the arm XML
   through `MjSpec` and sets every actuator's
   `dyntype` to `mjDYN_INTEGRATOR`, which turns the three position
   servos into activation states (`na` 0 → 3, `nx` 8 → 11). Those
   activations are what the filter estimates in place of the command it
   never receives. Compiling through `MjSpec` rather than editing XML
   text is not cosmetic: the XML has an `<include>` and relative mesh
   paths that `from_xml_string` cannot resolve. The un-edited plant model
   is the one used to *generate* truth, never the one the filter runs on;
   `test_plant.py` asserts the plant *fails* the `na == 3` contract.

   **`blind_variant(joint_limits=False)` drops the joint stops from the
   filter's model, and both teleop demos use it (2026-12-14).** link1's
   rest pose *is* its lower stop (`range="0 1.57"`, home 0), so the
   estimate, which jitters by tenths of a degree, sat below 0 in 69% of a
   53 s session, and the stop kept switching on and off inside the filter.
   One predict with link1 at −7.3e-7 rad (inside the finite-difference
   step) moving at −1 rad/s gave `|eig F|` **464.6**. The filter then held a
   9° wrong activation against the stop and was lost 26 s later (52° error,
   NIS 79 000). Without the stops: radius 1.000, NIS mean 767 → 22. It is
   the same reason contact stays out of the dynamics (item 7).
   - **The default stays `True` because the golden run touches the same
     stop**: `False` moves `XH_ekf` beyond `rtol=1e-12`, though
     `nis_median_moving` stays 29.1. Flipping the default means
     regenerating the fixture.
   - Softer stops (`solref` 0.1–1 s) measured the same as none, but keep
     the switch; that is why they were not chosen.
   - Commands are still limited (`ctrlrange`, `check_setpoint`, the J3(J2)
     envelope), and the plant keeps its stops.
   - `test_plant.py` pins the exact state that broke, with and without
     stops.
   - `medir_penetracion.py` builds `Teleop` with the old default (stops on),
     so its quoted numbers still reproduce.

5. **`core/types.py` — `Measurement`.** A reading is `(z, timestamp,
   rows, R, source)`, where `rows` are **indices into
   `data.sensordata`**. That is the whole coupling between a physical
   device and the filter: the EKF does `z[rows] - observe(x)[0][rows]`
   and never learns which chip produced it. `rows` and `R` are one shared,
   **read-only** array per sensor, not copied per sample — see
   `shared_rows_R`; a caller mutating `m.R` in place would otherwise
   silently rewrite the noise of every past and future sample, and a
   test asserts the write raises.

6. **`sensors/clock.py` — `ClockSync`.** Device time → host time by a
   sliding-window minimum of `arrival - device_time`, because latency is
   never negative, so the least-delayed sample in the window is the best
   offset estimate. Device ticks are unwrapped first: 32-bit `micros()`
   wraps every ~71.6 min, and a wrap read as a 71-minute jump backwards
   stamps every later sample in the past. `test_clock.py` pairs the
   passing test with a falsification — arrival stamping, even with the
   mean latency subtracted, misses the same 1 ms bound.

7. **Contact enters through the MEASUREMENT, never the dynamics
   (`c29e5b7`, branch `feat/ekf-fsr`).** `models/base.ContactGeometry` is
   a second numpy-only protocol, `distance(x) -> (d, D)`. It returns the
   signed distance in m (negative inside a solid) and its Jacobian, as a
   pair, like `DiscreteDynamics`. `sim/dynamics.MujocoContactGeometry`
   implements it over a **map** model: the *plant* XML with its solids
   (`conaffinity = 2`), loaded with its own `MjData`. The filter's
   dynamics stay the contact-free blind model. So an `EKFFSR` needs
   **three** models: the plant that generates truth, the blind model for
   the dynamics, and the plant-with-solids for the map. The blind model
   and the map must share `nv` and joint order, because `x[:nv]` indexes
   both.

   `estimators/ekf_fsr.EKFFSR(EKF)` adds `update_contacto(bool)`, which
   reads the fingertip FSR as a binary signal. **ON** is an equality:
   `d(x) = -pen_on`. **OFF** is an *inequality*, `d >= 0`. It is applied
   only when the estimate is inside a solid. Otherwise it returns `None`
   and leaves `x` and `P` bit-identical. Never turn OFF into an equality:
   a light touch below the threshold also reads OFF. `test_ekf_fsr.py`
   carries the falsification. It reuses the base Joseph arithmetic
   through `EKF._corregir`, which was extracted from `update` with the
   golden check still green at 1e-12. Add any new measurement type the
   same way, never as a copy of that arithmetic. It is still blind, so
   do not give it a `u` parameter.

   **The FSR reaches it as a row of the `Measurement`** (2026-11-15,
   committed 2026-11-17). The row is `fsr_force`, the
   `<touch>`, in **newtons**: row 15 of `MyPalletizer260_fsr.xml`, the
   same in the plant and the blind model. It rides in the same sample as
   the IMUs. With `fila_fsr` set, `EKFFSR.update` splits it off. The other
   rows go to `EKF.update`, and the FSR row goes to
   `update_contacto(F > umbral_n)`, which returns the IMUs' `(y, NIS)`.
   So `FilterRunner`, `Measurement` and the `Sensor` ABC are unchanged,
   and the contact is applied at its own sample step.
   - **Never let that row reach plain `EKF.update`.** The blind model's
     touch reads 0 always, so the whole force becomes innovation;
     `test_ekf_fsr.py` carries the falsification.
   - Each reading is recorded as a `Contacto` (`paso`, force, ON, `d`
     before, innovation, NIS); `tomar_contactos()` drains them.
   - `demo_teleop.py --prop fsr|fsr_escaleras` uses this. Before, that
     flag loaded the dome into the plant and built a plain `EKF`, so the
     FSR reached nothing. The flag now adds a fourth `LivePlots` window
     (`contact=`, buffers in `viz.strips.ContactTrace`) and a coloured
     dome on the ghost; `--sin-fsr` is the falsification.
   - **The FSR's rate is the whole story, not its noise.** Measured in
     `medir_penetracion.py`'s `correr` docstring: 20 Hz in the IMU line
     leaves 10.97 mm of estimate penetration against 22.27 mm with no
     FSR; 60 Hz gives 0.80 mm. That 60 Hz run raised the IMU rate too,
     so it does not isolate the contact rate alone. Noise σ 0.2 N vs 0
     is bit-identical.
   - **The real FSR was characterised in
     `electronics/FSR/ensayo-fsr-20261109-1931.csv`** (Git LFS; 50 load
     cycles, two load cells, divider mV, R). Read it before trusting the
     1 N threshold: the real sensor turns on at ~0.6 N, at 1 N its median
     reading is barely above rest (p10 at rest), and it flattens near 2 V
     around 15 N, below the plant's 24–32 N.
     **`383a62f` removed that file** and added a *different* recording,
     `ensayo-fsr-20261109-1931_celda1kg.csv`, with the same columns and 51
     cycles but **F max 10.6 N and V max 1.53 V**, against the old file's
     17.2 N and 2.08 V (measured 2026-12-09). So "flattens near 2 V around
     15 N" cannot be checked against `HEAD`; the old file is still
     `git show 383a62f~1:<path>`. Its analysis is
     `notebooks/ensayo_fsr_celda1kg.ipynb`.
   - **A simulated FSR output now exists, and nothing uses it yet**
     (2026-12-09). `erp.calibration.fsr.FSRModel` maps geometric
     penetration to the FSR's mV, with a dead zone measured from h1, not
     from geometric contact. `docs/fsr_model.md` has the fit, the rig check
     and its limits. On the arm as configured it reads 0 always: `fsr_tip`
     never sinks past h1. The `fsr_force` row above is still the touch force
     in N.

   Why the dynamics stay contact-free, measured with
   `scripts/medir_penetracion.py`: with the solid floor in the blind
   model and the soft default contact, the estimate stuck **5.97 mm**
   inside the floor (69.5 σ) after lifting, and J1 stayed 6.6° off. With
   the adapter's stiff contact that sticking disappears, and modelling
   the floor gives 0.36 mm against 15.25 mm unmodelled and 4.11 mm with
   the FSR. **That makes "floor in the dynamics" a live option again, not
   a settled no.** The module docstrings still give only the first
   result. `erp.analysis.penetracion` holds the metrics:
   `penetracion` and `resumen_penetracion`, episodes plus mm·s
   integrals.

Two rules follow, and any change touching sensors or the loop must
preserve both:

- **One monotonic host time base, `time.perf_counter()`, absolute.** No
  sensor subtracts its own `t0`: two sensors that each rebased to their
  own start would disagree about "now" by however far apart they were
  started. `Measurement.timestamp` is the **sample** instant, not the
  arrival instant — transport latency is removed by the sensor.
- **Device-clock conversion is a `Sensor` responsibility and must not
  leak upward.** The consumer sees host seconds and nothing else.

### How the loop actually runs

`run_trajectory` (notebook) ticks at the setpoint rate over a
`core.clock.RateLoop`, and after each `send` calls `drain()` on every
sensor and appends to a `MeasurementLog`. It never blocks on a port —
each live sensor has its own reader thread (`StreamSensor`), so the
setpoint rate is independent of the IMU rate.

**Since P5 that `drain` hook is connected.** Pass `runner=` a
`FilterRunner` and the filter runs *inside* the loop; leave it out and
the loop behaves exactly as before. The same object replays a log
offline via `run()`, which is how the golden run is produced — one
implementation, two entry points, so M1 and M2 cannot drift apart in
their arithmetic. `run_imu_ekf` is gone from both the notebook and
`scripts/make_golden_run.py`.

Three things about that loop that are easy to get wrong:

- **Advance with `advance_to_safe(tick.t_actual)`, not
  `advance_to(now)`.** A sensor stamps the *sample* instant and hands it
  over later, so a filter advanced to now is ahead of whatever arrives
  next and drops it. The loss is intermittent and phase-dependent, not
  total — the dry run loses 1 of 61 at a 5 ms latency, and a phase sweep
  finds cases losing 10 of 40 — which is exactly what makes it survive a
  demo.
- **`buffer_horizon` answers one question, not two:** how far behind real
  time the estimate runs. It governs both when a held measurement is
  released and how far the filter dares step. `0.0` is correct for a
  replayed log and for a single sensor; it earns its keep when a second
  stream with a different latency appears.
- **Give the runner a `Clock` whenever `buffer_horizon > 0`.** Without
  one the release watermark is the newest timestamp *ingested*, so each
  sample waits for its successor — 50 ms of lag instead of 5.

There is still no event-timeline machinery and no `InputHistory`. Do not
assume the deleted `FusionEngine` design is the plan without asking.

### Numerical choices that are load-bearing

- **`core/linalg.make_spd` after every operation on `P`.** Symmetrise
  and floor the eigenvalues. Without it NEES comes out *negative* and
  the consistency diagnostic fails silently.
- **Joseph form** for the covariance update, which survives round-off
  that plain `(I - KH) P` does not.
- **`np.linalg.solve`, never an explicit inverse.** Innovation
  covariances become badly conditioned as the arm stretches out.
- **Propagate the full covariance block, never `sqrt(diag(P))`.** The
  end-effector depends on all three joints at once; dropping the
  cross-terms barely moves the error-ellipse *area* while rotating it
  and inflating the worst-direction sigma. See `site_position_cov` in
  the palletizer notebook.
- **One 12-channel update, not four 3-channel ones.** Measured on this
  model: ~360 µs against ~1.4 ms, while parsing a line costs 3–10 µs.
  That is why one serial line becomes exactly one `Measurement`.

## Hardware facts encoded in the tree

These were measured, not assumed, and re-deriving them is expensive:

- **Wiring and axes.** IMU_0 → `link1`, IMU_1 → `link2`, each rotated
  Rz(∓90°) from chip axes to MuJoCo site axes. Fitted against a MuJoCo
  replay of the same trajectory over all 48 signed permutations and both
  chip assignments, reproduced on two recordings. The layout lives in
  `IMUDecoder`'s `layout`/`axis_maps` and in `config/estimation.yaml`,
  not in code. The config carries the fitted residuals (gyro rms
  0.06–0.10 rad/s vs 0.34 for the swapped wiring) and is the definition;
  `conftest.LAYOUT` agrees with it since P7 (re-read 2026-10-21 — this
  bullet said they disagreed for a while after that stopped being true).
- **The real arm lags the MuJoCo replay by ~395 ms** (arm transport and
  queueing, not the IMUs). Log for a tail after the last setpoint or the
  motion gets cut.
- **Servo `kv` goes in the joint's `damping`, not the actuator.** With
  the default Euler integrator an actuator `kv` integrates explicitly
  and at a 2 ms timestep the sim rings at 250 Hz (Nyquist) on startup —
  the "double bands" in the sensor log. Joint damping is integrated
  implicitly: same `-kv*qdot` force, no ringing, no integrator change.
- **The `home` keyframe uses `act = 1.5693`, not 1.57**, so the tendon
  equality is satisfied exactly and the solver does not shove the arm on
  the first step.
- **The scenery's floor is inside `<body name="scenery">`, and that is
  the whole trick, not tidiness.** MuJoCo numbers geoms by body and the
  world is body 0, so a geom hung straight off `<worldbody>` takes id 0
  and renumbers the arm *wherever it sits in the file* — which moves the
  mesh ids `erp.viz.ghost` resolves through `geom_dataid`. In its own
  static body, created after the arm, it takes the last id instead:
  meshes stay `[0, 1, 2, 10, 18]`, `geom_dataid` stays `[0, 1, 2, 3, 4]`.
  Verified both ways — lifting it into `<worldbody>` gives
  `[1, 2, 3, 11, 19]`. `test_plant.py` pins it. **That invariant is the
  point and it still holds; the id it used to quote does not.** Measured
  2026-09-23 (now committed): `ngeom` is **28**, `ee_collider` is geom
  **26** and `floor` is geom **27** — this file said "floor is geom 26"
  and that was true only before the collider landed. Quote the mesh ids
  and `geom_dataid`, which are what `erp.viz.ghost` actually resolves
  through; they have not moved and they are what the guard defends.
- **The floor is no longer visual-only, and "physics-free" now needs
  splitting in two.** `scene.xml` (committed in `f0a8e49`) gives it
  `contype=1`/`conaffinity=2` so the new `ee_collider` rests on it instead
  of sinking — the effector's reachable set goes down to z = −0.038 m,
  below the floor plane. What is still exactly true: the scenery does not
  move *the golden run*, 1848 steps against a scenery-deleted build giving
  `max |sensordata diff| = 0.000e+00`, and the falsification test
  `test_the_scenery_does_not_move_the_physics` still passes — because the
  golden trajectory never touches
  the floor (`ncon = 0` across its states). What is no longer true is the
  general claim: a run that *does* reach the floor now gets a contact
  force, and the golden fixture is silent about that case because it never
  enters it. `make_golden_run.py --check` re-verified green at `rtol=1e-12`
  with the collider and solid floor in place.
- **Tool contact is one MJCF class, `herramienta`, in
  `mechanical/mujoco_assets/contacto.xml`** (2026-11-09). It sets
  `priority="1" solref="-1.5e5 -542" solimp="0.95 0.99 0.001 0.5 2"`.
  - It is included in the top-level `<default>` of both arm XMLs and set on
    `ee_collider`, `fsr_cyl` and `fsr_tip`. Solids stay passive: with
    `priority`, the tool's parameters win every contact, and the wrappers
    inherit the class.
  - It was chosen by `scripts/barrer_contacto.py`, then checked through the
    filter. The penetration it measured: FSR dome on the floor 0.96 →
    **0.44 mm**, `ee_collider` on the floor 2.57 → 0.08 mm, stairs 0.64 →
    0.32 mm.
  - **It is not the stiffest the plant tolerates, on purpose.**
    `solimp 0.995 0.9995` with `-1.5e5 -658` held the dome to 0.08 mm with a
    stable plant. But it broke the filter whenever the filter's model has
    solids (the `piso`/`todo` columns): the finite-difference `F` through
    that contact hit spectral radius 3.5 for ~260 steps, giving NIS 5456 and
    55° of error, and `LinAlgError` on the lateral push.
  - Every stiff contact gives the filter an occasional `|eig F| > 1`. The
    old one reached NIS 4550 on the lateral push. Those columns are fragile
    by construction.
  - **Damping, not stiffness, sets the stability edge:**
    `k·dt² + 2·b·dt < ~4`; this setting is at 2.77. The old inline
    `-1e5 -1e3` was at 4.4, on the edge. It held only while `ee_collider`
    was soft; with `ee_collider` stiff it bounced in a lateral push.
  - **A timestep change invalidates it.** Re-run the sweep first.
  - Do not give a script its own `solref`. Contact is simulation config,
    not a run option. `PEN_ON_M` in `medir_penetracion.py` follows it
    (0.4 mm).
  - **`383a62f` deleted every comment in `contacto.xml` and
    `MyPalletizer260_fsr.xml`, and changed no values.** `git diff -w`
    shows only removed comments and blank lines. This section is now the
    only record in the tree of why the class has these values. The full
    comments are in `git show 383a62f~1:<path>`. One fact lived **only** in
    the FSR XML's header: `MyPalletizer260_fsr.xml` is a full **copy** of
    `MyPalletizer260.xml`, not a wrapper, because an `<include>` cannot add
    geoms inside an included body. Any change to the base (limits, damping,
    keyframe) has to be repeated in it by hand. `test_plant.py` steps both
    and catches a desync.
  - **`Silicone_fsr.xml` (`383a62f`) is a bench model, not the arm.** It
    drops a free sphere on the floor, with its own `solref`/`solimp`
    fitted to the 1 kg-cell bench run: 0.25 N load error, against 1.04 N
    for plain `herramienta`. Its own comment says **not to copy them to
    the arm**: the fit depends on an assumed density, and `fsr_tip` feels
    the arm's effective mass.
- **Initialise from the servoed equilibrium, not zeros.**
  `erp.sim.plant.warmup_to_rest` warms up 100 steps under the command.
  Measured `link2_acc_x` at rest: **9.810** from the warmed equilibrium,
  **4.144** from the `home` keyframe with `act = 0` and no warmup,
  against ~9.65 on the real IMU. That 5.7 m/s² offset on a channel whose
  sigma is 0.05 is a **114-sigma** bias — no `Q` or `R` tuning repairs
  it. Careful with the counterfactual: zeroing the *whole* state instead
  gives 345 m/s², because that also breaks the tendon equality. It is a
  different and much louder failure, and quoting it would overstate this
  one.

### Numbers measured during the migration

These were produced by the phase work and are cheaper to read than to
re-derive. Each has a test that would fail if it stopped being true.

- **Absolute deadlines vs cumulative sleeps**, 76 ticks at 25 Hz on this
  machine: a cumulative `sleep(1/rate)` loop finishes **+65.4 ms** late
  and its error grows monotonically; absolute deadlines finish **+0.0
  ms** with a worst per-tick error of 0.7 ms. `sleep(2 ms)` measures 2.49
  ms here (viewer.ipynb recorded 2.86 ms under different load). This is
  why `RateLoop` exists and why it never sleeps a period.
- **Joseph vs `(I-KH)P`**, on two states observed through their sum with
  a posterior spanning 8 orders of magnitude and `sigma_R = 1e-9`: the
  plain form gives a minimum eigenvalue of **−3.6e-17** — not a
  covariance — and Joseph gives **+5.0e-19**. Precisely: that is one
  update at an extreme `R`, *not* a filter visibly diverging. The
  consequence that matters is that `nees_of` on such a `P` returns a
  negative NEES, so the diagnostic reports something impossible rather
  than raising.
- **The effector error ellipsoid is not axis-aligned.** Over the golden
  run its major axis sits a median **24.9°** (max 45.0°) off the nearest
  world axis, so per-axis sigmas understate the worst direction by a
  median 9.6% and up to **39.7%**. ~~The fixture currently stores only
  `sqrt(diag(C))`; the full 3×3 `C_ef` is computed and discarded. Keep it
  when `propagate_to_site` lands at P8.~~ Half-resolved at P8:
  `propagate_to_site` returns the full block and `demo_three_way.py` uses
  it, so it is no longer discarded in the package — but **the fixture
  still stores only `sqrt(diag(C))`**, deliberately. Adding the key would
  leave every existing array bit-identical and is therefore safe, and it
  remains available; P8 skipped it because regenerating a Git-LFS binary
  is a deliberate act and that phase had no need of one.
- **Pairing the MuJoCo calls saves ~8%, not 50%.** 143.5 µs → 131.5 µs
  per predict+update. Loads halve, but `mjd_transitionFD` runs `nx+1`
  internal evaluations and is the real cost.
- **The trajectory's sample spacing is not `dt`.** `int(period_s/dt)`
  points over `[0, period_s]` inclusive are spaced `period_s/(n-1)`:
  2.0013 ms against a 2.0000 ms physics step, so the commanded profile
  runs 0.067% slow. Carried over deliberately — the golden run was
  generated with it, so "fixing" it moves the fixture.
- **Advancing the filter to `now` loses samples, intermittently.** At the
  `SimSensor`'s 5 ms latency the notebook's own dry run lost **1 of 61**;
  a sweep over four phases loses **0, 10, 0, 0 of 40**, and at 20 ms
  every phase loses between a third and a half. The loss is
  phase-dependent because 25 Hz commands and 20 Hz samples are not
  integer multiples, so the phase drifts through a run. It is not a
  filter that stops working — the loop runs and the plots are drawn, the
  estimate is merely worse — and *that* is what makes it survive a demo.
  `advance_to_safe` loses none, at every phase, with and without a clock.
- **Those drop counts are ULP-fragile above 5 ms, so only the 5 ms row is
  pinned.** Whether a sample is lost turns on whether a command tick
  falls inside the latency window after its timestamp, so a sample within
  one ULP of that boundary flips with the arithmetic used to *build the
  fixture*: writing the sample instants `i / 20.0` instead of `i * 0.05`
  moves the 20 ms counts by three. `test_fusion_runner.py` asserts the
  monotonicity (more latency never loses fewer) instead, because that is
  a property of the runner rather than of the test.
- **A live source needs `buffer_horizon > 0`, and the value has to be a
  whole number of physics steps.** Both halves were found by building the
  teleop demo, and each looked like success first. With `buffer_horizon
  = 0.0`, `advance_to_safe(t)` *is* `advance_to(t)`, so the filter runs
  ahead of a sensor that stamps the sample instant and delivers it 5 ms
  later: **0 of 58 updates applied**, no error raised, viewer and plots
  running. Setting it to the latency, 5 ms, fixes that and exposes the
  second half: 5 ms is **2.5** steps of 2 ms, so the release watermark
  `t - horizon` lands exactly on a rounding tie, and `_step_of` uses
  `round`, which in Python breaks ties to even. Half the samples are then
  discarded as out-of-order — **41 of 58 dropped, NIS median 6242**
  against a target of 12, with the estimate not tracking at all.
  Rounding the horizon up to `ceil(latency/dt)*dt` = 6 ms puts the
  watermark on a step boundary: **0 discarded, NIS median 5.70, terminal
  joint error 0.003 rad**. The third ingredient is calling drain/ingest
  once per render tick rather than once per physics step — per step,
  `advance_to_safe` runs 8 times a tick and beats its own measurement to
  the punch.
- **The teleop demo's degrade toggles, measured on a 3 s scripted jog**
  (link1 to 0.906 rad, 1437 predicts, 56 updates): healthy **NIS 5.70**
  and 0.003 rad of joint error; `swap` **16 007** and 0.944 rad, i.e. the
  ghost fully detached; `overconfident` **589** and 0.007 rad — it tracks
  but claims a precision it does not have, which is why NIS and not the
  error is the diagnostic. `zeros` gives **5.70**, bit-identical to
  healthy, confirming on a second run what P8 found: the 113-σ keyframe
  bias does not survive the tendon equality's ~2-step recovery. Headless
  it runs at ~18× real time, so the real-time duty is roughly 6%.
- **The first real interactive session: 19 933 predicts, 743 updates, 0
  discarded**, NIS median **6.29**, mean **15.75** (n = 372, second
  half). The zero is the number that matters — it is the horizon fix
  holding under live jogging for ~40 s rather than over a 3 s script.
  The median/mean split is the interesting part and it is **not** in the
  three-way demo, which reports 9.59/11.12: a keyboard jog is a *step*
  command where the sine sweep is smooth, so each press produces a burst
  of large innovations while a filter that cannot see the command infers
  it from the IMUs alone. That heavy tail is the demo's thesis showing up
  as arithmetic. Read the median for consistency and the gap between the
  two for how hard the operator was driving it.
- **The rest calibration, packaged (P6).** The accelerometer channels of
  the cell's formula and `calibration_from_samples` were **already
  identical** (`0.000e+00`); the gyro channels differ by exactly
  `h_rest[gyro]`, max **2.352e-4 rad/s** — 4.7% of `sig_gyro`. That is
  residual velocity `warmup_to_rest` leaves, i.e. a *model* artifact
  folded into a *sensor* bias. Expecting 0 is the better physics and was
  **not** adopted, because it moves the frozen run; zero the gyro
  entries of `expected_rest` whenever someone decides to.
- **A rest-window `R` is 3–8× tighter than nominal** (σ ratios 0.13–0.39
  on the committed log). It is the noise floor *at rest* and says
  nothing about motion or model error, so adopting it would sharpen an
  already over-confident filter. Computed by `rest_bias`, used nowhere.
- **The offline rest window holds 8 samples** (0.4 s at ~20 Hz) against
  a live `min_samples` default of 20 — and a rejection returns
  `valid=False` *together with a zero bias*, which looks exactly like
  success to any caller that skips the flag. `rest_bias` defaults to 3.
- **The online dry run** (P5's new notebook cell, `DryRunArm` +
  `SimSensor`, no hardware): 1500 predicts and 61 updates over 3 s, NIS
  median **9.6** against a target of 12, nothing discarded. Unlike every
  other number here this one has **no test pinning it** — it lives in a
  notebook cell — and it is a plumbing check, not evidence about the
  estimator: the simulated IMU draws noise from the same `R` the filter
  is given and the plant *is* the model. The figure that matters is the
  one on real data, NIS median 29.

## Directory map / where things go

| Path | Contents | Import boundary |
|---|---|---|
| `software/src/erp/core/` | `types` (`Measurement`, `CalibrationResult`, `Array`), `linalg` (`make_spd`, `nees_of`), `clock` (`Clock`, `WallClock`, `VirtualClock`, `RateLoop`) | numpy only; no hardware, **no mujoco** |
| `software/src/erp/models/` | `base` (`DiscreteDynamics` and `ContactGeometry` protocols), `linear` (`LinearDynamics`, `affine_predict`), `finger_config` (legacy finger dataclasses, dead) | numpy only; **no mujoco** — that is what makes the no-mujoco EKF test possible |
| `software/src/erp/sim/` | `mujoco` (`f_dyn`/`F_dyn`/`h_dyn`/`H_dyn`, the paired forms, `linearize`, `make_Q`, `state_dim`), `plant` (`load_model`, `blind_variant`, `warmup_to_rest`, `sensor_layout`, and the contact helpers `geoms_por_clase` / `distancias` / `distancia_con_jacobiana`, which classify geoms by `contype`/`conaffinity`, not by name), `dynamics` (`MujocoDynamics`, `MujocoContactGeometry`) | mujoco yes, `erp.sensors` never |
| `software/src/erp/estimators/` | `ekf` — `EKF` over a `DiscreteDynamics`; no `MjModel`, no mujoco import. `ekf_fsr` — `EKFFSR(EKF)`, plus a `ContactGeometry` and `update_contacto(bool)` (architecture item 7) | builds on `models/` + `core/` |
| `software/src/erp/robot/` | `base` (`ArmInterface`, `JointMap`, `CoupledLimit`), `dry_run` (`DryRunArm`), `mypalletizer` (`MyPalletizerArm`) — **command sink, never a measurement source**. **Each arm's `send` runs `JointMap.check_setpoint` before touching its transport** (API box + the measured J3(J2) envelope when `JointMap.coupled` is set), so an out-of-range setpoint raises and nothing is queued or written; one contract test over both arms pins it. `MyPalletizerArm` refuses an envelope with < 2 recordings per side before opening the port. The envelope is `data/processed/j2j3_envelope.csv`. **Since 2026-12-14 it always applies on the real arm**: `palletizer` (`palletizer_joint_map`, `load_envelope`, the API boxes) is the one definition of the arm's map, replacing four hand copies (both notebooks, `demo_teleop_real.py`, `test_robot.py`), and `MyPalletizerArm` attaches the measured envelope to any map given without one, refusing to start if the file is missing. The MuJoCo models still have per-joint boxes only, so a sim plant driven outside the command path can reach poses the arm cannot | may depend on `core/` and `io.paths`; nothing in the estimation stack may import it |
| `software/src/erp/trajectory.py` | `sine_sweep`, `resample` — the setpoint profile | numpy only |
| `software/src/erp/sensors/` | `base` (`Sensor` ABC), `stream` (threaded base), `imu_serial` (`IMUDecoder`, `SerialIMUSensor`), `replay`, `sim`, `clock` (`ClockSync` — device→host, *not* `core.clock`), `mujoco` (`rows_of`, `make_R`), `live` (`LiveSimSensor`, a `Sensor` over a *running* plant — added with the teleop demo, not an ADR-0002 phase). `calibration_from_samples` is **re-exported, not defined here** — it moved to `calibration/` at P6 | may depend on `core/` and `calibration/` |
| `software/src/erp/io/` | `log` (`MeasurementLog`), `paths` (`repo_root`, `resolve_repo_path`, `resolve_model_path`), `config` (P7 — `load_config`, `build_decoder`, the frozen config dataclasses, `ConfigError`). **English** | `core/` only for `log`/`paths`. `config` imports `sensors.IMUDecoder`, so it is deliberately **not** re-exported from `io/__init__.py` — `import erp.io` must stay core-only, because `fusion/` may import `erp.io` and may never reach `sensors/`. A subprocess test pins it |
| `software/src/erp/fusion/` | `runner` — `FilterRunner` (timestamps → filter steps), `History`, `Estimator` protocol. **English**, beside `core/`/`io/`, not beside `estimators/`: it decides *when* the filter steps, never what it computes. Landed at P5; the old `FusionEngine` it replaces was deleted and shares no design with it | builds on `core/` + `models/`; **never** `sensors/`, `robot/` or a wall clock |
| `software/src/erp/calibration/` | `rest` — `calibration_from_samples` (moved here from `sensors/imu_serial.py` at P6, still re-exported there), `rest_bias` (the offline counterpart of `SerialIMUSensor.calibrate`). `fsr` (2026-12-09) — `FSRModel`, `fit_fsr_model`, `FSR402_SILICONE`: the FSR402 under the silicone dome, geometric penetration → mV → ohm, fitted to the 1 kg-cell bench run; see `docs/fsr_model.md`. `mounting` (2026-12-15) — `mounting_rotation` (Wahba/SVD) and `MountingFit`: the IMU-to-site rotation from static poses. It refuses a single pitch, where the rotation about gravity is invisible. On the arm IMU_0 is 4.76° and IMU_1 5.96° off. The rest bias absorbs that only at home, and the residual it leaves grows with pose. **English** | `core/` + numpy **only**; `sensors/` imports this, never the reverse |
| `software/src/erp/analysis/` | `lag` (`estimate_lag`), `site` (`propagate_to_site`), `consistency` (`ConsistencyReport`, `consistency_report`). Landed at P8. `penetracion` (`penetracion`, `resumen_penetracion`, numpy only), since `e9bfb13`. `metricas` (2026-12-14, numpy only): the estimate against a reference read from the arm. It provides `error_juntas`, `mejor_desfase`, `nees_juntas`, `confusion_contacto`, `episodios`, `latencias_inicio` and `nis_por_ventana`. `nees_juntas` takes the full position block of P, and its test shows why: a diagonal-only NEES has the right mean and hides a 5 σ error along the ellipse's thin axis (NEES 0.41 against 25). **Spanish** — forced: § 5.3 required moving the first two with their Spanish docstrings intact | `core/` + `sim/`; imports mujoco (via `h`/`H`), so a test that exercises it end to end carries the `mujoco` marker |
| `software/src/erp/viz/` | `geometry` (`sigma_per_axis`, `ellipsoid_axes`, `principal_tilt_deg` — pure numpy), `theme`, `figures` (`three_way`, `sensor_compare`, `effector_band`); and, from the teleop demo, `strips` (`RingBuffer`), `ghost` (`draw_ghost` — the fourth mujoco caller) and `live` (`LivePlots`, the pyqtgraph strips, `[live]` extra; `show=False` builds them hidden for a caller to dock, which is how the teleop demos use them since 2026-12-09. Same date: the NIS target line was drawn at 1e12, not 12, because a log-mode `InfiniteLine` takes log10 -- fixed, so earlier screenshots of that strip mislead). Landed at P8; the old "geometry only, no backend imports" rule was overturned by ADR-0002 § 4.2. **English** | matplotlib allowed, gated behind `[viz]`. `__init__.py` re-exports **only** `geometry` and nothing else -- not `strips`, `ghost` or `live` -- so `import erp.viz` stays numpy-only and CI (which installs `.[dev]`) can import it |
| `software/tests/` | 414 tests (A, 2026-11-15) (the per-file counts below are older; re-count rather than quote them). `conftest` (fake serial port + IMU layout), `test_sensor_contract` (one suite over all three `Sensor`s), `test_imu_serial`, `test_clock`, `test_replay_log`, `test_paths`, `test_plant` (10, incl. the scenery guards), `test_golden_run`, `test_robot` (incl. the J3(J2) envelope guard, run over both arms), `test_trajectory` (incl. `slew_limit`, each case paired with a broken variant), `test_core_clock`, `test_dynamics`, `test_ekf_linear`, `test_fusion_runner` (47, no mujoco — carries a verbatim copy of the old `run_imu_ekf` as a bit-identity oracle), `test_calibration` (11, 9 of them fast — same oracle trick against notebook cell 19's block), `test_config` (24, 21 of them fast — every malformed-config case paired with the good file it mutates), `test_analysis` (20 — verbatim oracles for the two moved functions, plus a broken variant per metric), `test_viz` (13 — the ellipse arithmetic runs always, the figures skip without `[viz]`), `test_live_sensor` (12, all fast — the live sampler's grid and latency), `test_viz_live` (14, 9 fast — the ring buffer always, the ghost geoms behind the `mujoco` marker; the ghost half uses `mjv_updateScene` as its oracle, never a hand-written `dataid`) | — |
| `scripts/` | `make_golden_run.py` — generates and re-checks the golden fixture. **Emptied at P8**: it now holds `run_pipeline`, `_metadata` and `main` and nothing else, i.e. configuration and a call. `demo_three_way.py` — the live three-way demo (plant truth vs noisy virtual sensor vs EKF estimate), P8's acceptance artifact. `demo_teleop.py` — the interactive teleop demo, outside the roadmap; `efc8df7`'s render bugs were fixed on 2026-09-22 and `/goal` is its guide. `demo_teleop_real.py` — its hardware sibling (2026-09-23): the same loop driving the real arm through `MyPalletizerArm` with the notebook's cells 18–19 EKF on the real IMUs; defaults to `--arm dry --imu sim`. ~~not yet run on hardware~~ **It has run on the arm**: `data/sessions/20261209-*` and `20261210-*` used `MyPalletizerArm` (found 2026-12-14). See `docs/demo_teleop.md` § 14b and § 14c. **Since 2026-12-14 every saved session is logged tick by tick** by `registro_teleop_real.py` (**Spanish**): filter state, each update and FSR reading, each send with its `send_ms`, and the arm's own `get_angles` read back in a thread (`LectorBrazo`, `--lectura-hz`, `--sin-lectura`). That readback is the bench's reference. `--trayectoria barrido|<csv>` plays a repeatable plan through the same slew and guards; `--guardar` saves a dry run too. `analizar_sesion_real.py <dir> [--variar umbral=,pen_on=,mapa_mm=]` (**Spanish**) replays the session **bit for bit** through `construir_filtro` (the same function the live loop uses), refuses to continue if the replay differs, then replays it with and without the FSR on the same data and scores both against the readback. It imports `demo_teleop` for the keymap and panel and carries a third copy of the notebook's `JMAP`. Since 2026-12-09 it takes `--prop fsr|fsr_escaleras` (+ `--sin-fsr`), mirroring `demo_teleop.py`: `EKFFSR`, contact window, painted dome. With `--imu real` the FSR row is the firmware's `FSR.v_mv` from the same serial line, in **mV above the rest level**, not N; the 50 mV threshold (`--fsr-umbral-mv`) is not measured on the arm. See `docs/demo_teleop.md` § 14b **Since 2026-12-09 both teleop demos open ONE window** (`ventana_teleop.py`, also **Spanish**): no passive viewer -- the scene renders off-screen through `mujoco.Renderer` into a Qt widget, with the strips and the panel docked beside it. Keys are Qt's, with release, so joints move only while held, on the real arm too. See `docs/demo_teleop.md` § 5.1. All of them **Spanish** | not linted by CI, and not type-checked either (`mypy software/src` does not reach them) |
| `data/processed/` | `imu_montaje.json` (2026-12-15, Git-LFS like the rest of the folder): the IMU mounting rotations written by `scripts/calibrar_montaje_imu.py`. `demo_teleop_real.py` composes them into the decoder's axis maps for the REAL IMU only, records them in `meta.json`, and warns if the rest tilt left after rotation, against the arm's read-back home pose, exceeds 2° (IMUs re-mounted; the fit itself leaves up to ~1.4°). Missing file = identity plus a warning. `golden_ekf_run.npz`, the frozen run (Git-LFS). `j2j3_envelope.csv`, the fitted J3(J2) envelope that `CoupledLimit` reads; regenerated by the fit cell in `Palletizer.ipynb`, history in `docs/j2j3_envelope_handoff.md`. `plan_escaleras.csv`, the stair tour written by `planear_escaleras.py` | — |
| `scripts/` (after `07f7ce8`) | Three new **Spanish** scripts. `espejo_brazo.py` mirrors the real arm into MuJoCo, reading joint angles over serial; by default **it releases the servos** (`--no-soltar` to keep them; `--sin-brazo` for no hardware). `planear_escaleras.py` builds a collision-free cubic-spline tour over the six measured stair poses; `--sin-evitar` is its falsification. **Since 2026-12-15 each block's top-face centre in the XML is the target by default** (IK in the model; tip exactly on the top, geometric contact, unless `--apriete` mm presses it in), which is how the stairs are fine-tuned by hand. `--angulos-medidos` restores the old targets, the measured angles, with the XML feeding only the collision check. The real-bench / 3D-model mismatch is corrected by hand in the XML and the script does not second-guess it: targets more than 5 mm below the hand-measured touch only print a warning, and `--max-bajo <mm>` makes that a refusal. `calibrar_escaleras.py` (2026-12-14, **Spanish**) re-measures the stairs after they move: servos released, the dome rested on each stair top a few times, the tip's (x, y) from the FSR model's kinematics. It writes a new `stair_poses_{raw,promedio}_<date>.csv` (the newest, so `planear_escaleras.py` uses it) and, after confirmation, only the x/y of each `esc_*` in `prop_escaleras_reales.xml`; z and block height stay ruler values, because the model's adapter is ~4 mm long. `--desde-csv` runs it with no arm. Each measured stair is assigned by HEIGHT to the block of its staircase whose top is nearest the tip: on 2026-12-14 the first real run had B1 and B3 touched in reverse (+57.9 / -60.6 mm from their tops), and renaming put all six at -0.3 to -2.1 mm and moved them 12-21 mm. Only a stair that fits no block gets a new height (`--sin-renombrar` forces that, as the falsification). The XML and `stair_poses_*_20261214_204627.csv` from that run are applied, uncommitted. Checked offline on the 2026-10-28 poses: blocks move 2.8-10 mm, each pose lands on its block, and the old XML fails that same check by 1.2-8.3 mm. `medir_penetracion.py` counts how far the blind estimate passes into solids, per scenario and per filter model (`--fsr` for `EKFFSR`). `demo_teleop.py` gained `--prop fsr` and `Teleop(geometria_xml=, pen_on=)`. `serial_plotter.py` (2026-12-07, **Spanish**) is a bench tool: a pyqtgraph live plot of the Eris firmware's ASCII stream (`IMU_0.ax:…`, and `FSR.v_mv`, the FSR402 divider voltage in mV on pin 14 -- raw, 10 kΩ to GND, the same divider as the bench CSV), finding the Teensy by VID. It opens the port with pyserial directly and feeds nothing into `erp`. It is not a `Sensor` and must not become the estimator's input path. The firmware it reads, ErisMPUFSR, is a PlatformIO project **outside this repo** (`Documents/PlatformIO/Projects/ErisMPUFSR` on machine A), built from `firmware/ErisMPU/` plus `eriscommon` from github.com/JonathanCamargo/ArduinoLibraries. `calibrar_montaje_imu.py <sesiones> [--probar <dir>] [--sin-escribir]` (2026-12-15, **Spanish**) fits the IMU mounting rotations from still windows of logged real-IMU sessions (`get_angles` steady, gyros quiet). It undoes any rotation a session ran with, tests on held-out windows or sessions, and writes `data/processed/imu_montaje.json` after confirmation; see `docs/demo_teleop.md` § 14d. `ajustar_fsr.py` (2026-12-09, **Spanish**) fits `erp.calibration.fsr` on the odd bench cycles, replays the even ones through `Silicone_fsr.xml`, and prints the falsifications plus a paste-ready `FSR402_SILICONE`. It edits no file | not linted or type-checked by CI |
| `.claude/skills/goal/` | `SKILL.md` + `references/teleop.md` (verified MuJoCo/pyqtgraph mechanics and traps) + `references/invariants.md` (what a change must not break) — the guide to `scripts/demo_teleop.py`, invoked as `/goal`. The only project-local skill | — |
| `notebooks/` | `mypalletizer260EKF.ipynb` — **the driver application**; `viewer.ipynb` (MuJoCo viewer + `SimLog`); `finger_imu_toolkit.ipynb` (finger EKF rebuilt on `erp`); `finger_imu_practice.ipynb` (reference); `Palletizer.ipynb` (reference, plus the live J2 → J3 envelope study since `07f7ce8`) | may import anything |
| `mechanical/mujoco_assets/` | `<dir>/MyPalletizer260.xml` + STL meshes, `axis_xyz.xml`, `scene.xml` (sky + checkered ground + offscreen framebuffer, one `<include/>` — **no longer visual only**, the floor collides), `prop_box.xml`, `prop_stair.xml`, and the two wrapper models that include them (`MyPalletizer260/MyPalletizer260_{box,stair}.xml`). **Git tracks the directory with a capital `P`, and CI is case-sensitive.** All the XML comments here are **Spanish**. **`link2`'s `range` and `ctrlrange` reach negative J3 since 2026-10-21** (−1.6057 / −1.6055 rad, just inside the API's −92°; were `0 …`), because the measured lower stop is negative. `make_golden_run.py --check` stayed green at `rtol=1e-12`: the old 0 limit was never active in the golden run. The J3(J2) coupling is **not** in the XML — a `range` is a per-joint box; `JointMap.coupled` enforces it on commands | — |
| `config/` | `estimation.yaml` — the fitted IMU layout, axis maps, rates. **Read by `erp.io.config` since P7**, and now the definition rather than documentation; the notebook still mirrors the values by hand. The finger sections moved to ADR-0001 appendix A | — |
| `data/raw/` | three short IMU logs (raw device columns, calibrated columns, and a layout-named variant) + `palletizer_traj.npz` + two `j2j3_envelope_raw*.csv` (hand-moved joint sweeps, `07f7ce8`) + `stair_poses_*.csv` (hand-measured stair-touch angles; scripts read the **newest** `stair_poses_promedio*.csv`. The 2026-10-21 set was measured **without** the FSR adapter, so its tip sits 36.5 mm too high) | — |
| `mechanical/mujoco_assets/` (after `07f7ce8`) | New wrappers: `MyPalletizer260_fsr.xml` (the FSR adapter: cylinder plus a `fsr_tip` dome over a `<touch>` pad; the `efector` site is at the dome. Its inline `solref -1e5 -1e3` was replaced in `a4cd8cb` by the `herramienta` class from `contacto.xml`, see "Tool contact" under Hardware facts), `MyPalletizer260_escaleras.xml`, `MyPalletizer260_fsr_escaleras.xml`, and `prop_escaleras_reales.xml` (the measured real stairs). Contact classes are **`contype`/`conaffinity` bits** that `geoms_por_clase` reads: solids carry `conaffinity = 2`. Keep that convention in any new prop | — |
| `ros2_ws/src/erp_ros/`, `docs/hardware/`, `electronics/` | **empty** (`.gitkeep` only) | — |
| `firmware/` | Tracked: `potentiometer_logger/potentiometer_logger.ino` only. **On disk (machine A, 2026-12-09) there is also an untracked `firmware/ErisMPUFSR/`**, the PlatformIO IMU + FSR firmware that `serial_plotter.py` reads. The `scripts/` row above and that script's docstring still say it lives outside the repo. Its own `.gitignore` covers `.pio/` (9.9 MB of the 11 MB). Its README says it streams at **250 Hz**. That is the sampling rate; ASCII mode printed at 20 Hz until 2026-12-14, when `-DERIS_ASCII_PERIOD_MS=10` in `platformio.ini` made it ~100 Hz (flashed; 1001 complete lines in 10 s on COM6). The ~20 Hz that "Known open items" assumes is now historical; the filter's behaviour at 100 Hz has not been measured on the arm. Its `platformio.ini` carries a **local patch** to `lib/eriscommon/eris_rtos.h` that must be re-applied on update, and since 2026-12-14 a second one to `eris_streaming.h`: in ASCII mode it fetched only 10 of the 12.5 samples per 50 ms tick, so the 64-slot buffer stayed full and every line (IMU **and** FSR) was ~216 ms old. On the arm that measured as the gyro 235 ms behind `get_angles`, most of the teleop estimate's lag. Patched to drain to the newest sample; it compiles, and has not been flashed or re-measured (`docs/demo_teleop.md` § 14c). Decide whether to commit it before you treat it as part of the tree | out of scope for Python changes |
| `docs/theory/`, `docs/adr/` | derivations and decision records — both describe the finger stack | — |
| `docs/demo_teleop.md` | the teleop demo's pipeline end to end: the two models, the scheduler, `LiveSimSensor`, the EKF's predict/update, `FilterRunner`, **`buffer_horizon`** and the ghost. **Spanish** — it documents `scripts/demo_teleop.py` and the `estimators/`/`sim/` side. Current, not historical | — |

`software/src/erp/__init__.py` is empty by design — import from the
subpackages. The `__all__` lists in `core`, `models`, `estimators`, `io`,
`sensors` and `robot` are the accurate inventory of what is public.
(`erp/models/__init__.py` used to re-export nothing, with its import
block commented out "pending migration"; P4 gave it real contents. Let
that be the warning against adding a type nothing reads yet.)

`io/paths` was reconciled in P1. `repo_root()` searches upward for
`pyproject.toml` **from the module**, not from `Path.cwd()` and not by
looking for a directory *named* `preERP` (which broke when the clone was
renamed), so the answer no longer depends on where the kernel started.
`resolve_repo_path` reaches anywhere in the repo; `resolve_model_path`
still means `notebooks/<subfolder>/` on purpose, for its one caller.
There were three copies of the root finder in three notebooks; there is
one now. `get_project_root` is kept as an alias.

## Conventions to follow when writing code here

- **Type hints on all public signatures.** mypy runs `strict`.
- **Docstrings state units and reference frames** for any physical
  quantity ("linear acceleration, m/s², sensor site frame"). This is not
  optional boilerplate — silent unit/frame mismatches are the main
  correctness risk here. The existing docstrings in `core/`, `io/` and
  `sensors/` also record *why* a choice is load-bearing and what the
  failure looks like when it is not honored; match that, not bare
  descriptions.
- **Language follows the module, not your preference.** English:
  `core/`, `io/`, `sensors/`, `robot/`, `fusion/`, `calibration/`,
  `trajectory.py`, all tests, and `docs/adr/`. Spanish: `sim/`,
  `estimators/`, `models/`, the notebooks, `docs/theory/` and
  `docs/demo_teleop.md`. A document follows the thing it documents, not
  the mix of packages it happens to mention: `docs/demo_teleop.md`
  covers `fusion/` and `sensors/` at length and is still Spanish,
  because its subject is a Spanish script. The split is roughly hardware-and-plumbing versus
  physics-and-filtering; new modules on the command path (`robot/`,
  `trajectory.py`) follow `sensors/` into English. Match the file you are
  editing, and if you add a package, say in this list which side it is on.
- **Tests target the ABC, not the implementation.**
  `test_sensor_contract.py` runs one parametrised suite against
  `ReplaySensor`, `SimSensor` and `SerialIMUSensor` (over a fake port) —
  a new `Sensor` should be added to `FACTORIES` there, not given its own
  bespoke tests. `test_robot.py` does the same for `ArmInterface` over
  `DryRunArm` and `MyPalletizerArm`.
- **Tests must not need hardware. Most must not need mujoco.** This
  replaces an earlier flat "no mujoco" rule, which P0.5 broke on purpose:
  M1's acceptance test *is* the model, so it cannot be written without
  it. Tests needing mujoco **and** the Git-LFS assets carry
  `@pytest.mark.mujoco`; everything else stays in `pytest -m "not
  mujoco"`, which runs in ~2.4 s. Default to the fast side. Most
  tests are there (see the Commands block for the current count), including the whole EKF-versus-Kalman
  comparison. (Measured 2026-09-22. This line has now been stale twice —
  it read "150 of 196", then "258 of 311" — so trust the Commands block
  above, which is what gets re-measured, and re-run the two `pytest`
  lines rather than quoting this one.)
- **Inject the clock; do not read one.** Anything that waits or
  timestamps takes a `Clock` (`core/clock.py`) or a
  `Callable[[], float]`, so it can be driven by `VirtualClock` in a test.
  A 3 s trajectory then runs in under 50 ms and scheduling becomes
  deterministic. Note `core.clock` (what time is it, when should the next
  thing happen) is a different job from `sensors.clock` (when was this
  sample taken) — do not use one where the other is meant.
- **Pair a diagnostic test with a deliberately-broken variant that
  fails it.** `test_clock.py` is the model: the sync passes a 1 ms
  bound and arrival stamping is asserted to miss it. A test that cannot
  fail is not evidence of anything. The same applies to NEES/NIS work —
  filter correctness is judged by those, never by eyeballing a
  trajectory.
- **Be precise about how a broken variant fails.** Overstating a mild
  failure is the easiest way to get the reasoning quietly disbelieved
  later.
- **A PSD is not a per-step sigma.** `make_Q` in `sim/mujoco.py` builds
  a **DWNA** `Q` from per-step sigmas at a fixed 2 ms tick — it is not
  schedule-invariant, so it is only valid at the model's timestep. The
  `psd_*` values in `config/estimation.yaml` are continuous-time PSDs in
  rad²/s³ and rad²/s from the old design; converting between the two is
  a re-derivation, not a unit change.
- **Log raw device values, not calibrated ones**, via
  `MeasurementLog.save_csv(..., transform=decoder.to_raw)`. A raw log can
  be re-decoded after the layout, axis maps or bias are corrected; a log
  of `z` has the configuration of the day it was recorded baked in.
  `test_replay_log.py` demonstrates exactly this repair.
- Conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`.
  Recent history does not follow this ("Refactor", "NA", "working on
  it") — follow the convention anyway.
- Respect module ownership when suggesting reviewers — see `CODEOWNERS`
  (handles are still placeholders, and it has no entry for `core/`,
  `sim/`, `analysis/`, `robot/`, `trajectory.py` or `scripts/`). Two of
  its notes are now historical: the `fusion/` entry no longer points at
  an empty package (P5 filled it), and its closing comment names
  `estimators/base.py` as one of "the four ABCs", which `1987f00`
  deleted — there are three, and `models/base.py` is a protocol, not an
  ABC.

## Current repo state

`git log --oneline -5` and `git status` are the authority; this section
goes stale on its own. **The ADR-0002 work is now committed.**

**On 2026-11-17 `main` was fast-forwarded to `feat/ekf-fsr`**, after the
FSR-measurement-row work was committed on top of `a4cd8cb`. It was then
merged with `origin/main` (`2478c52`, picking up PR #7's merge commit
`0ec8ca8`) and pushed. On 2026-12-09 local `main` and `origin/main` both
sit at `383a62f`. `docs/cambios-fsr-2026-11.md` (**Spanish**) records that work:
- the FSR as a `Measurement` row;
- the contact window in the teleop demo;
- the half-built `scripts/ajustar_cupula.py`;
- the bench-test findings.

**`f29962c` (2026-11-18, `Flexing Geometry`) committed only four media
files under a new top-level `outputs/`**: `probe_flex_{default,hard}.mp4`
and `sheet_{default,hard}.png`, about 190 KB in all. They are **not** in
Git LFS, and **no script in the tree writes them**. Nothing under
`scripts/`, `software/` or `notebooks/` mentions `probe_flex`, `sheet_` or
`outputs/` (grepped 2026-11-30). The script that made them was never
committed. Ask before you regenerate, delete or cite them. If more
renders land there, decide on LFS first.

**`383a62f` (2026-12-01, `FSR silicone Solref/Solimp Tuned`)** added the
1 kg-cell bench run: `notebooks/ensayo_fsr_celda1kg.ipynb`,
`electronics/FSR/*celda1kg*` (CSVs + four PNGs) and
`mechanical/mujoco_assets/Silicone_fsr.xml`. It also replaced the old
bench CSV and stripped the XML comments; see "Tool contact" and the FSR
bullet in architecture item 7. **It left `scripts/ajustar_cupula.py`
broken by default**: `CSV_DEFECTO` and its docstring still name
`ensayo-fsr-20261109-1931.csv`, which no longer exists, and so does
`docs/cambios-fsr-2026-11.md`. Pass the CSV explicitly. Before you
"fix" the default, decide which recording the script is meant to fit.

These commits landed after `07f7ce8`:

- `a2ac051` (2026-10-21, `Fixed J3(J2) Limits`): `CoupledLimit` and
  `JointMap.check_setpoint` in `robot/base.py` (+342 lines), and the
  envelope CSV. Before trusting the envelope, read
  `docs/j2j3_envelope_handoff.md` (**Spanish**). All four hand recordings
  came out with the max/min label **inverted**, because the side of the
  arm that feels "up" is negative J3 in the API. The fit cell now refuses
  to export in that case.
- `67e9ca6`, `72e5815`, `ec101f0` (Lina's `escaleras-espejo` branch, PRs
  #5 and #6, 2026-10-28): stair-pose measurement, `espejo_brazo.py`,
  solid real stairs, the FSR adapter XML, `planear_escaleras.py` and
  `trajectory.clamped_cubic_spline`.
- `e9bfb13` (`clip measurements`): `analysis.penetracion`,
  `medir_penetracion.py`, the contact-distance helpers in `sim/plant.py`.
  It also **fixed the red test** (see the collision section) and added
  the stray `test_EKF.py`, which kept ruff red until it was deleted
  on 2026-12-14.
- `c29e5b7`: `EKFFSR` and `ContactGeometry` (architecture item 7). Its
  message carries the penetration measurements quoted there.
- `a4cd8cb` (`Fixes for penetration measurements`, 2026-11-09):
  `mechanical/mujoco_assets/contacto.xml` (the `herramienta` contact
  class) and `scripts/barrer_contacto.py`, the sweep that chose it (see
  "Tool contact" under Hardware facts). It also touched both arm XMLs,
  `ekf_fsr.py`, `medir_penetracion.py`, `demo_teleop.py` and
  `test_plant.py`. The golden check stayed green across it.

The paragraphs below were written at `07f7ce8` and earlier. Three
commits had landed after an earlier version of this section, and it
did not account for them:

- `cd2a533` (`Finished real demo / EKF getting lost bug is still
  there`) — `scripts/demo_teleop_real.py` (+849 lines), plus changes to
  `demo_teleop.py`, `viz/live.py`, `trajectory.py` and the arm XML.
  **The commit message reports an open bug, "EKF getting lost", that is
  recorded nowhere in the tree.** `docs/demo_teleop.md` § 14b does not
  mention it. The message also suggests the real demo has run on the arm,
  which contradicted "not yet run on hardware" below. **It had**: the
  2026-12-09/10 sessions under `data/sessions/` used `MyPalletizerArm` (found
  2026-12-14, and that line is corrected). The "getting lost" bug is still
  unrecorded; `analizar_sesion_real.py` is the tool built to find it.
- `632d1b0` — Qt in `[dev]`, see the `[live]` paragraph under Commands.
- `07f7ce8` (`measuring j3 angles in funciton of j2`) — a **J2 → J3
  envelope** study in `notebooks/Palletizer.ipynb`. The parallelogram
  makes J3's reachable range depend on J2, and the repo otherwise knows
  only fixed boxes. The recording cell is gated by `MEDIR` and needs the
  arm released and held by hand. The fit cell runs offline from
  `data/raw/j2j3_envelope_raw*.csv` (Git-LFS; columns `t,j1..j4`, API
  degrees). The commit also deleted `notebooks/mjmodel.mjb` (18 MB) and
  `notebooks/imu_trajectory_log.csv`.

Before those, the tip was `f0a8e49` (`added prop rendering`). It carries the render fix and the collision work described below,
on top of `efc8df7` (`added demo_teleop but it still has a bug`),
`129834c`, P8 (`erp.analysis` + `erp.viz` + the three-way demo),
`d1c7c38` (the `/goal` skill), `0b53942` (P7, `erp.io.config`),
`60e2d07` (the golden-log restore) and `677540e` (`added calibration
package`). `587162f`, `677540e`, `efc8df7`, `f0a8e49`, `cd2a533`,
`632d1b0` and `07f7ce8` do not follow
the conventional-commit rule this file states; follow the convention
anyway.

**`efc8df7`'s bug was found and fixed on 2026-09-22, and the fix was
committed in `f0a8e49`.** It
was two independent things wearing one symptom:

1. **`viz/ghost.py` wrote `dataid = geom_dataid`.** The render context
   holds **two** entries per mesh, so a scene geom's index is
   `2 * geom_dataid` — that is what `mjv_updateScene` writes. Measured:
   `geom_dataid` over the five mesh geoms `[0, 1, 2, 10, 18]` is
   `[0, 1, 2, 3, 4]` and the renderer's own scene gives `[0, 2, 4, 6, 8]`.
   The undoubled value draws a *different link's* mesh on every link but
   the base, and since each mesh's compiled frame is ~120° off identity,
   that reads as a rotation bug. `mat` was never wrong — the abandoned
   `g.mat[:] = ...` edit was chasing the right symptom in the wrong field.
2. **All six jog keys were also viewer shortcuts.** Every letter A–Z is
   bound by `mjVISSTRING`/`mjRNDSTRING`, so no keymap escapes; what can
   be chosen is which class. `W`/`S`/`G`/`R` were *render* flags living
   on the internal `mjvScene`, which the passive `Handle` does not expose
   — unreachable from Python — so jogging link1 turned on wireframe and
   killed the shadows. The keymap moved to `Q/A`, `E/D`, `U/J` plus
   `P`/`O`/`X`, all `mjvOption` flags, which the tick loop re-asserts
   from a snapshot under `viewer.lock()`.

**`test_viz_live.py` pinned the first one.** It asserted
`dataid == geom_dataid`, which proved the field had been *set* and never
that it was set to what the renderer reads — a test that could not fail
in the direction that mattered. It now uses `mjv_updateScene` as the
oracle and carries the falsification (verified: the old value gives
`[0, 1, 2, 3, 4]` against the renderer's `[0, 2, 4, 6, 8]`, so the test
fails on the old code and passes on the new). Prefer that shape whenever
you assert against a MuJoCo-owned convention: let MuJoCo state it.

The 2026-09-21 hardware run (`data/raw/imu_trajectory_raw.csv`,
`data/raw/palletizer_traj.npz`, `notebooks/mypalletizer260EKF.ipynb`)
was committed in `677540e`, and the CSV part of it was reverted in
`60e2d07` because it had been committed without regenerating the golden
fixture — see the top of this file. The notebook and `palletizer_traj.npz`
were left as they are.

Working: the `Sensor` stack (`SerialIMUSensor` + `IMUDecoder` over a
Teensy, `ReplaySensor` with CSV loaders and paced release, `SimSensor`
over recorded MuJoCo output, `ClockSync`), `MeasurementLog`, the MuJoCo
`f/F/h/H` helpers and their paired forms, `erp.sim.plant`,
`erp.robot`, `erp.trajectory`, `erp.core.clock`, the
`DiscreteDynamics` seam, the blind EKF, `erp.fusion.FilterRunner`,
`erp.calibration`, `erp.io.config`, `erp.analysis`, `erp.viz`, the
three-way demo (`scripts/demo_three_way.py`), the **interactive teleop
demo** (`scripts/demo_teleop.py` — keyboard jogging, the estimate drawn
as a ghost over the plant, live pyqtgraph strips), and the palletizer
notebook end to end (trajectory → real arm + MuJoCo replay → IMU log →
EKF → end-effector covariance). At `07f7ce8` (2026-10-21, `EKF`): 372
tests, 370 pass, 1 failed (the scenery test, fixed since), 1 skipped. At
`a4cd8cb` (machine A, 2026-11-15): 403 passed, 1 skipped, mypy clean,
golden check `OK ... a rtol=1e-12`. Ruff was red on `test_EKF.py` alone until it was deleted on 2026-12-14.

### The half-landed collision work (committed in `f0a8e49`, 2026-09-23)

A workstream **after** the `efc8df7` bugfix that gives the arm contact:
an `ee_collider` on `act`, a solid floor, and two optional props. It is
real and mostly good. It was committed with its red test, which kept
**`main` red** until `e9bfb13`. Each loose end below looks like
something else when you hit it cold.

- **Resolved in `e9bfb13`, in favour of the solid floor.** The
  `contype == 0` assertion moved to the *blind* model, in
  `test_blind_floor_does_not_collide`: the plant's floor collides and the
  filter's never does. The original record follows. ~~**It is red, and
  the two halves disagree.**~~ `scene.xml` makes the
  floor collide on purpose; the same batch's new
  `test_the_scenery_is_index_safe` asserts `geom_contype[floor] == 0`
  under a comment reading "Visual only: no state, no sensor channels, no
  contacts." Both were written deliberately, so **decide which one is
  right rather than silencing the test**: if the floor should be solid,
  the assertion is stale and the comment with it; if the golden run's
  inertness is the invariant being defended, note that
  `test_the_scenery_does_not_move_the_physics` already defends exactly
  that, still passes, and is the stronger of the two.
- ~~**`--prop` does not exist.**~~ **Wired on 2026-09-23.**
  `scripts/demo_teleop.py` now has `--prop {none,box,stair}`, default
  `none`, backed by a `PROP_MODELS` dict; `argparse` enforces one prop at
  a time. The load path is deliberately **two files, not one**:
  `Teleop.__init__` gained a `blind_xml` parameter (defaulting to
  `xml_path`, so old callers are unchanged), the plant compiles from the
  wrapper and the blind model **always** from `XML_RELATIVE`. That split
  is the whole point — compiling the blind model from the wrapper would
  put the prop inside the filter, a bump would stop being unmodelled
  dynamics, and the demo would keep running while no longer showing what
  it claims. Verified per choice: blind `ngeom` stays 28 while the plant
  goes 28 → 29 → 31.

  Checked before wiring, because it would have been silent breakage: a
  wrapper does not move anything the script indexes. With either prop
  `nsensordata` stays 15, the IMU rows are the same 12, `ctrlrange` is
  unchanged and the five meshes keep their `geom_dataid` — the prop's
  geoms append at the end.

- **The staircase was occluding itself, and is fixed.** Worth keeping
  because the failure was invisible from the XML. The original steps
  climbed *away* from the base (0.030/0.060/0.090 m at radial
  0.125/0.160/0.195), and across 1001 setpoints **only `stair_3` was
  ever touched** — the other two missed by **24.77 mm** and **2.44 mm**.
  Not a reach problem: all three sit inside the envelope, and with the
  floor removed the tool tip drops to z = −0.072 m inside any of their
  footprints. It is occlusion — the tall outer step intercepts the tool
  before it can descend on the short inner ones. The falsification that
  proves it: delete `stair_3`, re-sweep, and `stair_2` goes from 0 to
  **6282** contacts. A second and independent defect: the treads were
  35 mm deep against a **36 mm** tool diameter, so the cylinder could
  never seat on one without fouling its neighbour.

  Both are fixed by one change — a single radius (0.160 m) with the
  steps spread in **azimuth** instead of depth, on a 60 mm square
  footprint. `rot` is the spare degree of freedom that reaches them.
  Measured after: **3122 / 3636 / 4296** contacts on `stair_1/2/3`,
  `ncon = 0` at the keyframe, and the eligible-pair set unchanged. Driven
  through the demo over a three-step tour, NIS median moves only
  5.42 → 5.69 while the **max goes 30.1 → 156.9** — the filter is fine
  except at the moments of contact, which is the signature to expect from
  unmodelled dynamics and the reason the staircase earns its place over
  the box.
- ~~**The directory was renamed to `Mypalletizer260` and git has not
  noticed.**~~ **Resolved in `f0a8e49`.** Checked 2026-09-23: disk,
  `git ls-files` and `XML_RELATIVE` all read `MyPalletizer260/` with a
  capital `P`, and both wrappers are tracked there. The trap is still
  there, though. `core.ignorecase` is `true` on this machine, so a
  casing split cannot be seen from Windows, and **CI is ubuntu**, where
  it breaks every `<include>`. Before you commit a new asset, check its
  path in `git ls-files`, not in Explorer.

What the work does **not** break, all re-verified 2026-09-23: the golden
fixture (`--check` green at `rtol=1e-12`), `ruff`, `mypy --strict`, and
`pytest -m "not mujoco"`. The contact geometry is deliberately kept out
of the filter's model — `blind_variant` still compiles the bare
`MyPalletizer260.xml`, so a prop is **unmodelled dynamics** and a bump
is supposed to spike the NIS. That is the demo working, not failing, and
it is the reason the props live in wrapper models instead of in the arm.

One smaller inconsistency inside the same batch: `viz/ghost.py`'s
docstring says "25 of 27 geoms on this model" and "27 geoms of which 5
are meshes, the other 22". Measured after the collider landed:
`ghost_geom_ids` returns **26 of 28**. The *rule* it states — skip
anything with `body_weldid == 0` — is right and is written against the
model rather than a name list, so only the counts are stale.

**The teleop demo is not an ADR-0002 phase.** It was built on 2026-09-22
outside the roadmap, on top of P8, and it neither closes nor advances a
milestone — M1's open numeric question is unchanged by it. What it adds
to the package is `erp.sensors.LiveSimSensor` (a `Sensor` over a
*running* plant, which `SimSensor` structurally cannot be),
`erp.viz.strips.RingBuffer`, `erp.viz.ghost` and `erp.viz.live`.

**Its "working" was qualified until 2026-09-22** — see the two bugs
under "Current repo state" above. Its *packaged* parts are covered by
tests (`test_live_sensor.py`, `test_viz_live.py` — 25 cases, 21 fast);
the assembled loop still has none, because it opens a window. What it
has instead is a startup assertion: `_check_ghost_starts_on_the_arm`
fails the run if plant and ghost do not begin in the same pose. Measured
separation **8.1e-08 m** — they always did, which is how the ghost's
*pose* was cleared as a cause and the *mesh* found as the real one. Note
what that check does not cover: a wrong `dataid` leaves poses untouched.

The measured teleop numbers quoted further up (NIS 5.70 healthy, the
41-of-58 tie-breaking drop, the live session's 19 933/743/0) were
recorded before either bug was known. They are still evidence about the
horizon arithmetic, which is package code and untouched by this fix —
neither bug could move a NIS, since both are render-side.

**`.claude/skills/goal/` is the guide to this demo, and it is not
optional reading if you touch it.** `d1c7c38` added it: `SKILL.md` plus
`references/teleop.md` (the verified MuJoCo/pyqtgraph API mechanics and
the traps, 198 lines) and `references/invariants.md` (what a change there
must not break, 316 lines). Invoke it as `/goal`. It is the only
project-local skill.

**ADR-0002 phases P0 through P8 are done — every phase except P7.5.** Read
`docs/adr/0002-notebook-to-package.md` before starting any of the rest:
each finished phase carries a *What landed* record, including where the
plan turned out to be wrong and was changed on purpose (P3 was reshaped
before it was built; P4 corrected a performance claim in § 4.4).

Two things to preserve from the finished phases:

- **`erp.sim.mujoco` is the only module that may call the mujoco API for
  the dynamics, and every function there wraps its result in
  `np.asarray(..., dtype=np.float64)` or `int(...)` before returning**,
  so no `Any` leaks into the estimator under strict mypy.
- **Every phase so far has left `make_golden_run.py --check` green at
  `rtol=1e-12`**, including P4, which rewrote the EKF. That is the
  standard: a refactor that moves the numbers is not a refactor. Still
  true as of 2026-09-21 — re-verified by running `run_pipeline` against
  the committed log on the current sources.

**M1 is structurally closed and numerically is not — do not collapse
those into "M1 done".** ~~M1 is still not achieved, and P5 did not close
it; M1 now closes at P8 alone.~~ P8 landed in `129834c` and that much is
settled: `scripts/make_golden_run.py` holds `run_pipeline`, `_metadata`
and `main` and nothing else, every piece of the estimation path is in the
package, and `ConsistencyReport` exists with falsifications that fail it
(a declared `R` 100× too small gives NIS 65 530 against 9.59; a one-sided
wiring swap gives 74 725). ADR-0002 § 6 marks every phase but P7.5
**done**.

**What is not met is the band.** § 5.1's milestone table asks for NIS
11–13 against a target of 12 and effector NEES 1.8–2.2 against 3.
Measured by `scripts/demo_three_way.py` on simulated data: **NIS median
9.59** (mean 11.12, n = 31 over the second half) and **effector NEES
median 1.79**, 2σ coverage 1.00 / 1.00 / 0.97. Both sit just below their
bands. The NIS figure agrees exactly with the notebook's own dry run
(9.6), so the run reproduces; what does not agree is the band, which
ADR-0002 § 2 attributes to a `sig_act` sweep — a different experiment.
Either the band was recorded from that sweep and never described this
configuration, or the two differ in a way nobody wrote down.

**Resolve that before declaring M1, and do not move the band to fit the
number.** A filter slightly *under* its NIS target is claiming more noise
than it has, which is the safe direction and is why this is a decision
rather than a bug — but deciding it by editing the table is how the
project loses the one number that would have caught a real
overconfidence. The full record is ADR-0002's P8 entry.

Not built: `runtime/`, `ros2_ws/`, and any UKF.
Online fusion exists
(`erp.fusion.FilterRunner`) but has only been run against `DryRunArm` +
`SimSensor`, never against the Teensy. ~~`scripts/demo_teleop_real.py` was verified headless
only.~~ **Corrected 2026-12-14: it has run on the arm and the Teensy.** The 2026-12-09/10
sessions under `data/sessions/` used `MyPalletizerArm`. Without the FSR they gave NIS medians
5.35, 29.7, 84.8 and 8.41; with the FSR prop, from 32.9 to **5392** (`20261210-010429`, 212
ON corrections). Two caveats on those numbers:
- **They undercount.** Until 2026-12-14 `TeleopReal.step` counted `FilterRunner.ingest`'s
  return value, which is only the LAST update released per call (8% lost in the sim demo).
  `envolver_update` fixes it.
- **They cannot be explained from what was saved**: no per-tick state and no measure of where
  the arm was. Sessions from 2026-12-14 on can be, with `analizar_sesion_real.py`; see
  `docs/demo_teleop.md` § 14c for the protocol and what was verified without hardware.

Known open items:

- ~~`run_trajectory` still has its own absolute-deadline loop.~~
  **Closed at P5.** It runs on `RateLoop` now and the achieved-rate and
  jitter arithmetic went with it. The policy question P3.5 left open was
  decided in favour of `RateLoop`'s nominal period (`t0 + i / rate_hz`)
  over `resample`'s endpoint-preserving axis: ADR-0002 § 4.7 makes the
  command period a *scheduling parameter*, and pacing off the
  trajectory's axis couples the scheduler to the trajectory. `resample`
  still supplies the setpoint values, endpoint included, so only the
  *timing* changes, and only when `span * rate_hz` is fractional — at the
  notebook's 3 s and 25 Hz the two are bit-identical.
- ~~**A fourth copy of the IMU wiring** lives in `sensors/imu_serial.py`.~~
  **Closed at P7.** The split was 2–2 and is now 4–0 on **IMU_0 → link1,
  IMU_1 → link2**, the assignment the fit chose and the one the golden
  fixture was generated from. `config/estimation.yaml` is the definition,
  loaded by `erp.io.config`; `conftest.py` and the `IMUDecoder` docstring
  were corrected to match it, and `test_config.py` asserts that
  `scripts/make_golden_run.py`'s dict still agrees, so editing the YAML
  alone now fails. The swapped form survives in exactly one place,
  `test_golden_run.SWAPPED_LAYOUT`, as the falsification.

  Worth knowing why it went undetected: the tests read the assignment
  back out of `conftest.LAYOUT`, so they passed under either wiring while
  serving the rejected one as the worked example. The corrected tests
  derive block order from `LAYOUT` and assert the decoder's contract,
  which holds whichever way the arm is wired.
- ~~The `Measurement` → filter path is only half connected.~~ **Closed
  at P5**: `FilterRunner.ingest` takes a `Measurement` and passes `m.R`
  into `EKF.update`. One piece is deliberately left — `MeasurementLog`
  stores `(t, Z, rows)` and drops `R`, so a run driven from a logged
  session rebuilds the measurements with the decoder's `R`. Teaching the
  log to carry `R` is P7's, with the config loader.

- `sig_acc` / `sig_gyro` in the config are nominal, not measured;
  `SerialIMUSensor.calibrate()` exists to replace them with a real `R`
  and has not been run on the arm. **P6 measured what would happen if it
  were**: an `R` from the static rest window is 3–8× tighter than
  nominal, because it is the noise floor at rest and says nothing about
  motion or model error. Adopting it would make an already
  over-confident filter worse, so `rest_bias` returns it and nothing
  uses it. Do not wire it up without re-reading that test.
- The firmware sends no timestamp, so `SerialIMUSensor` defaults to
  `ArrivalClock(0.0)` — bias and jitter both present. `ClockSync` is
  written, tested, and unused until the Teensy sends `micros()`.
  Switching the firmware to the `csv` line format at the same time
  halves the bytes and drops the regex.
- IMU rate is ~20 Hz (50 ± 1 ms) against a 2 ms physics step, so there
  are ~25 predicts between updates. That ratio, not the filter, is the
  current accuracy limit.
- ~~The chip→link assignment disagrees between `config/estimation.yaml`
  and `software/tests/conftest.py`.~~ **Closed at P7** (see above).
- ~~`config/estimation.yaml` still carries the whole finger section.~~
  **Closed at P7.** `joints`, `finger_ekf`, `finger_ekf_blind`,
  `imu_proximal`, `imu_distal`, `gyro_proximal` and `encoders` moved to
  **ADR-0001 appendix A verbatim** rather than being deleted — their
  comments are the only record of why those numbers were what they were,
  and `psd_act`'s note ("at 1.0e-6 the filter is 959× overconfident") is
  a result, not a setting. Do not copy a value out of that appendix into
  the arm's config: they are continuous-time PSDs and `make_Q` takes
  per-step DWNA sigmas.
- `inputs.rate_hz` in the config was `200` and is now `25` — a wrong
  value corrected at P7, not a finger leftover stripped. No arm run ever
  used 200; the notebook streams at 25 (`STREAM_RATE_HZ`) and the golden
  run was generated at 25. Before P7 nothing read the key.

## Documentation that no longer matches the code

Assume these are historical unless you have checked against the source:

- **`README.md` § 4 (repository structure)** lists directories that do
  not exist and omits `sim/`. **§ 5 (class hierarchy)** describes four
  ABCs — `ProcessModel`, `MeasurementModel`, `StateEstimator`, `Sensor`,
  plus `GaussianState`/`ControlInput` — of which **only `Sensor` and a
  reshaped `Measurement` survive**; the rest were deleted in `1987f00`.
  The "Concrete implementations" table is almost entirely fictional. § 6
  describes the `FusionEngine` that no longer exists.
- **`docs/adr/0001-multi-rate-fusion.md`** is the authoritative record of
  the *finger* design. Its reasoning on schedule-invariant `Q` (§ 2.1),
  actuator lag as state (§ 2.3) and late measurements (§ D6) is still
  worth reading before making the same mistakes; its decisions D1 and D5
  have been overruled by the rewrite, and § 8's open items refer to
  deleted code.
- **`docs/theory/finger_imu_ekf.md`** and
  `notebooks/finger_imu_practice.ipynb` are the validated precedent the
  whole approach came from — matched vs mismatched models, why the
  activation must be a state, why `R` inflation does not fix a bias.
  Read § 6 before tuning anything. They describe the finger, not the arm.
- `docs/adr/0002-notebook-to-package.md` is the **current** plan, and
  now also the record of what has been built against it —
  P0 → P8 are marked done with per-phase notes. It is the first thing to
  read before touching the estimation path. Its remaining content: the
  pipeline as it exists, what blocks packaging it, the target module
  layout and a phased roadmap. It frames the work as three capability
  milestones — **M1** simulated estimation (in the package since P8,
  structurally; see the numeric caveat under "Current repo state"),
  **M2** real-time simulated operation with decoupled command and sensor
  clocks, **M3** the same code on physical hardware (the objective).
  Each phase is tagged with the milestone it serves.

  **Read § 5.1's graph and § 6's table, not the header.** The header has
  gone stale three times while those two stayed correct — on 2026-09-22
  it still read "P7 onward are not started", two commits after P8
  shipped. It now carries a correction saying so.

  **One phase remains: P7.5** (`erp.runtime.session`: `Mode`, `Session`,
  `build_session`, the two CI greps of § 4.8, M2 fault injection — plus
  `build_sensor()`, moved out of P7 because only that module may name a
  driver class, and `MeasurementLog` carrying `R`, deferred twice
  because it changes the CSV format the golden run reads). It is the
  last phase before hardware, and it serves M2/M3 — **nothing in it is
  M1's.** ~~P8 is what closes M1, and is startable now.~~ P8 landed in
  `129834c`.

  Unlike the documents above it, this one is **not** historical, and it
  is kept current as phases land rather than rewritten — a finished phase
  keeps its original text, struck through where the plan was changed, so
  the disagreement stays readable.

If you update one of these documents, say plainly in the text which
parts are historical rather than silently rewriting history — the
measured numbers in them are the main reason they are still worth
keeping.

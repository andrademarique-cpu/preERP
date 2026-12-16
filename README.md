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

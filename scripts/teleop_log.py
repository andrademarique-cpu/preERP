"""Session log for ``demo_teleop.py``, to reproduce bugs by hand.

WHY THIS IS ENOUGH. The simulated demo is DETERMINISTIC: the physics has no
randomness, the virtual sensor draws its noise from a fixed seed and the filter
is arithmetic. The only thing that changes between runs is the SETPOINT the
keyboard and panel produce tick by tick. So the log stores that setpoint at full
precision (float64 ``repr``, exact round trip), and ``--replay`` redoes the whole
session bit for bit.

The rest is not needed to reproduce, but to FIND the bug and check the replay:

  - the full estimate ``x`` (also ``repr``): the first differing tick on replay
    says the code or configuration changed since the session;
  - sigma of ``P``, plant truth, keys, level and runner counters, per tick;
  - EVERY applied update, with z, innovation and NIS, taken from the EKF itself
    (``FilterRunner.ingest`` returns only the LAST update it releases per call;
    the demo lost 47 of 576 updates (8%) that way);
  - wall time and tick duration;
  - git (commit, dirty files, diff hash), versions and constants.

WHERE. ``data/sessions/teleop-sim/<date>/`` (git-ignored). Never ``data/raw/`` or
``data/processed/``, which feed the golden run.

CRASH-SAFE. ``meta.json`` is written at start and rewritten at close; CSVs are
flushed every ``FLUSH_EVERY`` ticks, and an error inside the Qt tick is recorded
in ``meta.json`` with its traceback. ~25 KB/s at 60 Hz.

Session format 2 (English names). Format-1 sessions (Spanish names) are
converted by ``scripts/migrate_sessions.py``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = 2
FLUSH_EVERY = 60            # ticks: one second at 60 Hz
SUBDIR = Path("data") / "sessions" / "teleop-sim"


def git_info(root: Path) -> dict[str, Any]:
    """Commit, dirty files and sha256 of ``git diff HEAD``. ``{"error": ...}`` without git."""
    # BYTES, not `text=True`: on Windows that decodes as cp1252, and a UTF-8 diff
    # killed the reader thread with UnicodeDecodeError (stdout came back None).
    def run(*a: str) -> bytes:
        return subprocess.run(["git", *a], cwd=root, capture_output=True,
                              check=True, timeout=10).stdout

    def text(*a: str) -> str:
        return run(*a).decode("utf-8", errors="replace")
    try:
        dirty = [ln[3:] for ln in text("status", "--porcelain").splitlines() if ln]
        return {
            "commit": text("rev-parse", "HEAD").strip(),
            "dirty": dirty,
            "diff_sha256": hashlib.sha256(run("diff", "HEAD")).hexdigest(),
        }
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": repr(e)}


def _f(v: float) -> str:
    """Float with an EXACT round trip (float64 repr)."""
    return repr(float(v))


def _g(v: float) -> str:
    """Float for reading, not for reproducing."""
    return f"{float(v):.7g}"


class SessionLog:
    """Records a session. ``tick(teleop, ms)`` once per tick, ``close()`` at the end."""

    def __init__(self, root: Path, teleop: Any, args: dict[str, Any],
                 constants: dict[str, Any], argv: list[str]) -> None:
        self.dir = root / SUBDIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        self.n_ticks = 0
        self.errors: list[str] = []
        self.meta: dict[str, Any] = {
            "format": FORMAT,
            "date": datetime.now().isoformat(timespec="seconds"),
            "argv": argv,
            "args": args,
            "constants": constants,
            "git": git_info(root),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "mujoco": mujoco_version(),
                "platform": platform.platform(),
            },
            "nx": int(teleop.nx),
            "nv": int(teleop.model_b.nv),
            "sensor_rows": [int(r) for r in teleop.sensor.rows],
            "end": None,
            "errors": self.errors,
        }
        self._write_meta()

        nx, nz = int(teleop.nx), int(teleop.sensor.rows.size)
        self._f_ticks = open(self.dir / "ticks.csv", "w", newline="", encoding="utf-8")
        self._w_ticks = csv.writer(self._f_ticks)
        self._w_ticks.writerow(
            ["tick", "t", "wall_s", "ms_tick"]
            + [f"ctrl_{i}" for i in range(3)] + [f"target_{i}" for i in range(3)]
            + ["keys", "level", "step_mode"]
            + [f"q_plant_{i}" for i in range(int(teleop.model.nq))]
            + [f"x_{i}" for i in range(nx)] + [f"sig_{i}" for i in range(nx)]
            + ["steps", "applied", "discarded", "pending"]
        )
        self._f_upd = open(self.dir / "updates.csv", "w", newline="", encoding="utf-8")
        self._w_upd = csv.writer(self._f_upd)
        ny = int(teleop.imu_rows.size)
        self._w_upd.writerow(["tick", "step", "t_sample", "nis"]
                             + [f"z_{i}" for i in range(nz)] + [f"y_{i}" for i in range(ny)])

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def tick(self, teleop: Any, ms_tick: float) -> None:
        """One row of ``ticks.csv`` plus the updates applied in this tick."""
        k = self.n_ticks
        x = np.asarray(teleop.ekf.x, dtype=np.float64)
        sig = np.sqrt(np.clip(np.diag(np.asarray(teleop.ekf.P, dtype=np.float64)), 0.0, None))
        keys = ";".join(f"{j}{'+' if s > 0 else '-'}" for j, s in sorted(teleop.held.items()))
        r = teleop.runner
        self._w_ticks.writerow(
            [k, _f(teleop.t), _g(time.perf_counter() - self._t0), _g(ms_tick)]
            + [_f(v) for v in teleop.ctrl] + [_f(v) for v in teleop.target]
            + [keys, teleop.level + 1, int(teleop.step_mode)]
            + [_g(v) for v in np.asarray(teleop.data.qpos, dtype=np.float64)]
            + [_f(v) for v in x] + [_g(v) for v in sig]
            + [r.steps, teleop.applied, r.discarded, r.pending]
        )
        for step, t_m, z, y, nis in teleop.tick_updates:
            self._w_upd.writerow([k, step, _f(t_m), _f(nis)]
                                 + [_f(v) for v in z] + [_f(v) for v in y])
        self.n_ticks += 1
        if self.n_ticks % FLUSH_EVERY == 0:
            self._f_ticks.flush()
            self._f_upd.flush()

    def error(self, text: str) -> None:
        """An error inside the tick, with its traceback. Written immediately."""
        self.errors.append(f"tick {self.n_ticks}: {text}")
        self._f_ticks.flush()
        self._f_upd.flush()
        self._write_meta()

    def close(self, teleop: Any, reason: str) -> Path:
        """Flush the CSVs and complete ``meta.json`` with the session summary."""
        self._f_ticks.close()
        self._f_upd.close()
        nis = np.asarray(teleop.nis, dtype=np.float64)
        self.meta["end"] = {
            "reason": reason,
            "ticks": self.n_ticks,
            "sim_duration_s": float(teleop.t),
            "wall_duration_s": time.perf_counter() - self._t0,
            "predicts": int(teleop.runner.steps),
            "applied": int(teleop.applied),
            "discarded": int(teleop.runner.discarded),
            "nis_median": float(np.median(nis)) if nis.size else None,
            "nis_mean": float(nis.mean()) if nis.size else None,
        }
        self._write_meta()
        return self.dir


def mujoco_version() -> str:
    import mujoco

    return str(mujoco.__version__)


def load(session_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """-> (meta, the ``ticks.csv`` columns needed to reproduce).

    ``ctrl`` (ticks, 3) and ``x`` (ticks, nx) as exact float64: written with
    ``repr``, so ``float()`` returns the same bits.
    """
    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise SystemExit(
            f"session format {meta.get('format', meta.get('formato'))}, this code reads "
            f"{FORMAT}; run `python scripts/migrate_sessions.py` to convert old sessions")
    with open(session_dir / "ticks.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{session_dir / 'ticks.csv'} has no ticks")
    nx = int(meta["nx"])
    cols = {
        "ctrl": np.array([[float(r[f"ctrl_{i}"]) for i in range(3)] for r in rows]),
        "x": np.array([[float(r[f"x_{i}"]) for i in range(nx)] for r in rows]),
        "applied": np.array([int(r["applied"]) for r in rows]),
    }
    return meta, cols

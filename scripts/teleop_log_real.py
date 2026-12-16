"""Session log for ``demo_teleop_real.py``, and the thread that reads the arm.

On hardware there is no truth: the demo's "plant" is a model of the SETPOINT.
This log keeps what is needed to explain a session afterwards:

  - THE ARM'S REAL POSE: ``ArmReader`` asks ``get_angles`` in a thread, and each
    reading goes to ``arm.csv`` with request and response timestamps. It is the
    bench reference (``analyze_real_session.py``): with the MuJoCo map it gives
    the dome-solid distance of the READ pose. Approximate: servo
    potentiometers, unknown read latency;
  - filter state per tick (``ticks.csv``), every applied update with NIS and
    innovation (``updates.csv``), every FSR reading as ``EKFFSR`` used it
    (``contacts.csv``) and every setpoint with its ``send`` time
    (``setpoints.csv``);
  - WHAT IS NEEDED TO REPLAY IT: each tick's instant (``ticks.csv``, ``t``) and
    each measurement as it entered the filter, with its tick (``samples.csv``),
    both as float64 ``repr``. With these ``analyze_real_session.py`` replays the
    session BIT FOR BIT, then with and without the FSR on the SAME data.

ALL TIMES ARE ABSOLUTE ``perf_counter`` seconds; ``meta.json`` carries ``t0``.

Learned from pymycobot 4.0.7 (``common.read``, ``MyPalletizer260``):

  - each message takes ``self.lock``, but ``TeleopReal``'s lock is used anyway,
    because ``DryRunArm.read`` mutates state and has none;
  - ``read`` waits up to 0.15 s ON WINDOWS and reads ONE frame, returning -1 if
    it is not the requested type (a stale reply). Hence the thread, the failure
    count, and ``send_ms`` in ``setpoints.csv`` (a ``send`` waiting on the lock
    is the cost of reading);
  - ``MyPalletizer260`` has no ``get_servo_currents``/``get_servo_speeds``; it
    inherits ``is_moving`` and ``get_error_information``.

SLOW QUERIES STALL THE LOOP, SO THEY ARE OFF (measured 2026-12-14, firmware 1.3).
``get_error_information`` NEVER answers on the 260: each waited ~203 ms holding
the lock and often broke the next ``get_angles``, stalling the Qt tick ~0.4 s
every 2 s. It is not offered; ``is_moving`` must be asked for explicitly.

A ``get_angles`` RIGHT AFTER A ``send`` FAILS AND STALLS (measured 2026-12-14). By
time since the last send: 0-3 ms, 45 of 46 reads failed; 3-5 ms, 6 of 18; from
5 ms on, 0 of 521. Each failure waits ~205 ms holding the lock. So
``TeleopReal`` records when each send FINISHED, and ``_acquire`` holds a request
until ``SEND_GUARD_S`` after it, checked WITH the lock held.

WHERE. The session folder, ``data/sessions/<date>/``, next to ``imu_raw.csv``,
``commands.npz`` and ``summary.txt``. Crash-safe like ``teleop_log.py``.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from teleop_log import _f, _g, git_info

FORMAT = 2
FLUSH_EVERY = 60            # ticks: one second at 60 Hz
SLOW_EVERY_S = 1.0          # is_moving, if requested
# The only slow queries accepted. Not `get_error_information` (see the docstring).
SLOW_ALLOWED = ("is_moving",)
# Minimum gap between the end of a `send` and a read request. Failures stop at
# ~4 ms; 10 ms leaves margin (a good read takes ~9 ms p50, the send period is 40 ms).
SEND_GUARD_S = 0.010
MAX_GUARD_TRIES = 4         # with a VirtualClock that never advances, do not hang
MAX_ERRORS = 50             # reader exceptions kept as text

Reading = tuple[float, float, str, bool, tuple[float, ...]]
"""(t_request, t_response, kind, ok, values). Kind ``angles`` (4 API degrees),
``is_moving`` or ``get_error_information`` (one value)."""

TABLES = ("ticks", "samples", "updates", "contacts", "setpoints", "arm")


class ArmReader(threading.Thread):
    """Reads the arm in a thread, between setpoints. ``drain()`` from the tick.

    Reads every ``send_period * n`` (the integer fraction of the setpoint rate
    closest to ``hz``), in the MIDDLE of the send grid's gaps
    (``t0 + (k + 1/2) * send_period``), as far from a ``send`` as possible. No
    request goes out before ``SEND_GUARD_S`` after the last send ended
    (``last_send``, on ``clock``'s base); ``t_request`` is taken after that wait,
    with the lock held. A turn that is missed is SKIPPED, not caught up.
    """

    def __init__(self, arm: Any, lock: Any, *, hz: float, send_period: float,
                 t0: float, clock: Callable[[], float] = time.perf_counter,
                 slow: tuple[str, ...] = (),
                 last_send: Callable[[], float] = lambda: -math.inf) -> None:
        super().__init__(name="ArmReader", daemon=True)
        if hz <= 0.0:
            raise ValueError(f"hz must be > 0, got {hz}")
        self.arm = arm
        self.lock = lock
        self.n = max(1, round(1.0 / (hz * send_period)))
        self.period = self.n * send_period
        self.hz = 1.0 / self.period
        self._phase = t0 + 0.5 * send_period
        self._clock = clock
        self._last_send = last_send
        self._queue: deque[Reading] = deque()       # append/popleft are atomic
        self._halt = threading.Event()
        bad = [n for n in slow if n not in SLOW_ALLOWED]
        if bad:
            raise ValueError(f"slow queries {bad} not allowed; allowed: {SLOW_ALLOWED}")
        mc = getattr(arm, "mc", None)
        self.slow = [n for n in slow if callable(getattr(mc, n, None))]
        self.n_ok = 0
        self.n_failures = 0        # reply None / -1 / short
        self.n_exceptions = 0
        self.n_guard_waits = 0     # requests delayed by the guard
        self.errors: list[str] = []

    def run(self) -> None:
        k = 0
        next_slow = self._clock() + SLOW_EVERY_S
        i_slow = 0
        while not self._halt.is_set():
            wait = self._phase + k * self.period - self._clock()
            if wait > 0.0 and self._halt.wait(wait):
                break
            self._angles()
            # The next turn that has NOT passed yet: a slow read skips.
            k = max(k + 1, math.ceil((self._clock() - self._phase) / self.period))
            if self.slow and self._clock() >= next_slow:
                self._slow(self.slow[i_slow % len(self.slow)])
                i_slow += 1
                next_slow += SLOW_EVERY_S

    def _acquire(self) -> bool:
        """Take the lock away from a ``send``. False if stopping (lock not held).

        Checked with the lock HELD, or a send could slip in between the check and
        the request. If too early, release (so the next send is not blocked),
        wait and check again.
        """
        for _ in range(MAX_GUARD_TRIES):
            self.lock.acquire()
            missing = self._last_send() + SEND_GUARD_S - self._clock()
            if missing <= 0.0:
                return True
            self.lock.release()
            self.n_guard_waits += 1
            if self._halt.wait(missing):
                return False
        self.lock.acquire()
        return True

    def _angles(self) -> None:
        if not self._acquire():
            return
        t_p = self._clock()
        try:
            a = self.arm.read()
        except Exception as e:
            self.lock.release()
            self._exception("angles", t_p, e)
            return
        t_r = self._clock()
        self.lock.release()
        if a is None:
            self.n_failures += 1
            self._queue.append((t_p, t_r, "angles", False, ()))
            return
        self.n_ok += 1
        self._queue.append((t_p, t_r, "angles", True,
                            tuple(float(v) for v in np.asarray(a, dtype=np.float64)[:4])))

    def _slow(self, name: str) -> None:
        if not self._acquire():
            return
        t_p = self._clock()
        try:
            v = getattr(self.arm.mc, name)()
        except Exception as e:
            self.lock.release()
            self._exception(name, t_p, e)
            return
        t_r = self._clock()
        self.lock.release()
        ok = isinstance(v, int | float) and v != -1
        self._queue.append((t_p, t_r, name, ok, (float(v),) if ok else ()))

    def _exception(self, kind: str, t_p: float, e: Exception) -> None:
        self.n_exceptions += 1
        if len(self.errors) < MAX_ERRORS:
            self.errors.append(f"{kind} @ {t_p!r}: {type(e).__name__}: {e}")
        self._queue.append((t_p, self._clock(), kind, False, ()))

    def drain(self) -> list[Reading]:
        out: list[Reading] = []
        while self._queue:
            out.append(self._queue.popleft())
        return out

    def stop(self) -> None:
        """Stop the thread and wait for it to release the lock. Before closing the port."""
        self._halt.set()
        if self.is_alive():
            self.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        return {"hz": self.hz, "period_s": self.period, "slow": self.slow,
                "ok": self.n_ok, "failures": self.n_failures,
                "exceptions": self.n_exceptions, "guard_waits": self.n_guard_waits,
                "send_guard_s": SEND_GUARD_S, "errors": self.errors}


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def firmware_version(teleop: Any) -> dict[str, Any]:
    """Arm firmware version, if the transport provides it. Before the reader starts."""
    mc = getattr(teleop.arm, "mc", None)
    out: dict[str, Any] = {}
    for name in ("get_system_version", "get_basic_version"):
        fn = getattr(mc, name, None)
        if not callable(fn):
            continue
        try:
            with teleop.arm_lock:
                out[name] = repr(fn())
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    return out


class RealSessionLog:
    """Records a real-arm session. ``tick(teleop, ms)`` once per tick,
    ``close(teleop, reason)`` at the end; ``error(text)`` if the tick blew up."""

    def __init__(self, folder: Path, teleop: Any, *, args: dict[str, Any],
                 argv: list[str], constants: dict[str, Any], root: Path) -> None:
        self.dir = folder
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t_wall = time.perf_counter()
        self.n_ticks = 0
        self.errors: list[str] = []
        tr = teleop.traj
        cal = teleop.cal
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
                "mujoco": _version("mujoco"),
                "pymycobot": _version("pymycobot"),
                "platform": platform.platform(),
            },
            "arm": {"name": teleop.arm.name, "real": bool(teleop.real_arm),
                    "firmware": firmware_version(teleop) if teleop.real_arm else {},
                    "home_reading_deg": None if teleop.home_reading is None
                    else [float(v) for v in teleop.home_reading]},
            # The filter's rest pose (`_start_at_read_pose`), model rad as repr so
            # the replay starts from the same bits; None = home [0, 0, 0].
            "rest_q_rad": None if getattr(teleop, "rest_q", None) is None
            else [repr(float(v)) for v in teleop.rest_q],
            "rest_api_deg": None if getattr(teleop, "rest_api_deg", None) is None
            else [float(v) for v in teleop.rest_api_deg],
            "imu": teleop.imu_kind,
            "prop": teleop.prop,
            "fsr": teleop.fsr_row is not None,
            "fsr_row": teleop.fsr_row,
            "fsr_threshold": teleop.fsr_threshold,
            "fsr_unit": teleop.fsr_unit,
            "fsr_rest": teleop.fsr_rest,
            "pen_on_m": teleop.pen_on,
            "horizon_s": teleop.horizon,
            "dt": teleop.dt,
            "t0": repr(teleop.t0),
            "nx": int(teleop.nx),
            "nv": int(teleop.model_b.nv),
            "sensor_rows": [int(r) for r in teleop.sensor_rows],
            "imu_rows": [int(r) for r in teleop.imu_rows],
            "c_tendon": teleop.c_tendon,
            "plant_delay_s": teleop.plant_delay_s,
            "slew_rad_s": teleop.slew_rad_s,
            "bias": [repr(float(b)) for b in teleop.bias],
            "mounting": getattr(teleop, "mounting_info", None),
            "rest_tilt_deg": getattr(teleop, "rest_tilt_deg", None),
            "calibration": None if cal is None else {"valid": bool(cal.valid),
                                                     "note": str(cal.note),
                                                     "attempts": list(getattr(
                                                         teleop, "rest_attempts", []))},
            "trajectory": None if tr is None else {
                "name": tr.name, "sha256": tr.sha256, "pace": tr.pace,
                "repetitions": tr.repetitions, "plan_duration_s": tr.duration,
                "contact_mm": getattr(tr, "contact_mm", 0.0),
            },
            "reader": None if teleop.reader is None else teleop.reader.summary(),
            "end": None,
            "errors": self.errors,
        }
        self._write_meta()

        nq, nx = int(teleop.model.nq), int(teleop.nx)
        nz, ny = int(teleop.sensor_rows.size), int(teleop.imu_rows.size)
        self._files: list[Any] = []
        self._w_ticks = self._csv("ticks.csv",
            ["tick", "t", "wall_s", "ms_compute"]
            + [f"ctrl_{i}" for i in range(3)] + [f"target_{i}" for i in range(3)]
            + ["keys", "level", "step_mode", "traj_state", "traj_pass"]
            + [f"q_plant_{i}" for i in range(nq)]
            + [f"x_{i}" for i in range(nx)] + [f"sig_{i}" for i in range(nx)]
            + ["d_plant", "d_est", "fsr_last",
               "steps", "applied", "discarded", "pending"])
        self._w_samples = self._csv("samples.csv",
            ["tick", "t_sample"] + [f"z_{i}" for i in range(nz)])
        self._w_upd = self._csv("updates.csv",
            ["tick", "step", "t", "nis"] + [f"z_{i}" for i in range(nz)]
            + [f"y_{i}" for i in range(ny)])
        self._w_cont = self._csv("contacts.csv",
            ["tick", "step", "t", "reading", "on", "d_before", "innovation", "nis"])
        self._w_setp = self._csv("setpoints.csv",
            ["tick", "t"] + [f"q_{i}" for i in range(3)]
            + [f"api_{i}" for i in range(4)] + ["send_ms"])
        self._w_arm = self._csv("arm.csv",
            ["tick", "t_request", "t_response", "kind", "ok"]
            + [f"v_{i}" for i in range(4)])

    def _csv(self, name: str, header: list[str]) -> Any:
        f = open(self.dir / name, "w", newline="", encoding="utf-8")
        self._files.append(f)
        w = csv.writer(f)
        w.writerow(header)
        return w

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")

    def _flush(self) -> None:
        for f in self._files:
            f.flush()

    def tick(self, teleop: Any, ms_compute: float) -> None:
        """One row of ``ticks.csv`` and whatever happened this tick in the others."""
        k = self.n_ticks
        x = np.asarray(teleop.ekf.x, dtype=np.float64)
        sig = np.sqrt(np.clip(np.diag(np.asarray(teleop.ekf.P, dtype=np.float64)), 0.0, None))
        keys = ";".join(f"{j}{'+' if s > 0 else '-'}" for j, s in sorted(teleop.held.items()))
        r = teleop.runner
        self._w_ticks.writerow(
            [k, _f(teleop.t), _g(time.perf_counter() - self._t_wall), _g(ms_compute)]
            + [_f(v) for v in teleop.ctrl] + [_f(v) for v in teleop.target]
            + [keys, teleop.level + 1, int(teleop.step_mode),
               teleop.traj_state, teleop.traj_pass]
            + [_g(v) for v in np.asarray(teleop.data.qpos, dtype=np.float64)]
            + [_f(v) for v in x] + [_g(v) for v in sig]
            + [_g(teleop.d_plant), _g(teleop.d_est), _g(teleop.fsr_last),
               r.steps, teleop.applied, r.discarded, r.pending]
        )
        for t_m, z in teleop.meas_new:
            self._w_samples.writerow([k, _f(t_m)] + [_f(v) for v in z])
        for step, t_m, z, y, nis in teleop.tick_updates:
            self._w_upd.writerow([k, step, _f(t_m), _f(nis)]
                                 + [_g(v) for v in z] + [_g(v) for v in y])
        for t_c, c in teleop.tick_contacts:
            self._w_cont.writerow([
                k, c.step, _f(t_c), _f(c.force_n), int(c.in_contact), _f(c.d_before),
                "" if c.innovation is None else _f(c.innovation),
                "" if c.nis is None else _f(c.nis),
            ])
        for t_s, q, ms in teleop.tick_sends:
            api = teleop.jmap.to_api_deg(q)[0]
            self._w_setp.writerow([k, _f(t_s)] + [_f(v) for v in q]
                                  + [_g(v) for v in api] + [_g(ms)])
        for t_p, t_r, kind, ok, vals in teleop.tick_reads:
            self._w_arm.writerow([k, _f(t_p), _f(t_r), kind, int(ok)]
                                 + [_g(v) for v in vals] + [""] * (4 - len(vals)))
        self.n_ticks += 1
        if self.n_ticks % FLUSH_EVERY == 0:
            self._flush()

    def error(self, text: str) -> None:
        """An error inside the tick, with its traceback. Written immediately."""
        self.errors.append(f"tick {self.n_ticks}: {text}")
        self._flush()
        self._write_meta()

    def close(self, teleop: Any, reason: str | None) -> Path:
        """Flush and close the CSVs and complete ``meta.json`` with the summary."""
        for f in self._files:
            f.close()
        nis = np.asarray(teleop.nis, dtype=np.float64)
        r = teleop.runner
        self.meta["reader"] = None if teleop.reader is None else teleop.reader.summary()
        self.meta["end"] = {
            "reason": reason,
            "ticks": self.n_ticks,
            "wall_duration_s": time.perf_counter() - self._t_wall,
            "predicts": int(r.steps) if r is not None else 0,
            "applied": int(teleop.applied),
            "discarded": int(r.discarded) if r is not None else 0,
            "robust_channels": int(getattr(teleop.ekf, "n_robust", 0)),
            "setpoints": len(teleop.sent),
            "contact_on": int(teleop.n_on),
            "contact_off": int(teleop.n_off),
            "nis_median": float(np.median(nis)) if nis.size else None,
            "nis_mean": float(nis.mean()) if nis.size else None,
            "traj_state": teleop.traj_state,
            "traj_pass": teleop.traj_pass,
            "passes": list(getattr(teleop, "passes", [])),
            "traj_clips": teleop.traj_clips,
            "traj_holds": teleop.traj_holds,
        }
        self._write_meta()
        return self.dir


def load_csv(path: Path) -> dict[str, np.ndarray]:
    """Columns of a session CSV. Numeric ones as float64 (``repr`` round-trips to
    the same bits); text ones (``keys``, ``traj_state``, ``kind``) as str. An
    empty cell is NaN."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    out: dict[str, np.ndarray] = {}
    for j, name in enumerate(header):
        col = [r[j] if j < len(r) else "" for r in data]
        try:
            out[name] = np.array([float(v) if v != "" else np.nan for v in col],
                                 dtype=np.float64)
        except ValueError:
            out[name] = np.array(col, dtype=str)
    return out


def load_session(folder: Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """-> (meta, {CSV name without extension: columns})."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise SystemExit(
            f"session format {meta.get('format', meta.get('formato'))}, this code reads "
            f"{FORMAT}; run `python scripts/migrate_sessions.py` to convert old sessions")
    tables = {n: load_csv(folder / f"{n}.csv") for n in TABLES}
    return meta, tables

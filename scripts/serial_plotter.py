"""Live serial plotter for the ErisMPUFSR firmware (Teensy 3.6).

The firmware is a PlatformIO project (``firmware/ErisMPUFSR/`` on machine A,
untracked), built from the ``ErisMPU`` flavour of
https://github.com/JonathanCamargo/Eris. This script is a bench tool for looking
at the IMUs; it does not go through ``erp.sensors`` and feeds nothing to the
filter.

It reads the firmware's ASCII mode -- comma-separated ``FEATURE.signal:value``
lines, e.g.::

    IMU_0.ax:0.123,IMU_0.ay:-0.045,IMU_0.az:9.791,IMU_0.wx:0.001,...,IMU_1.wz:0.002

and plots them in sliding windows, one column per device (``IMU_0``, ``IMU_1``,
...):

* row "accel": signals starting with ``a`` -- linear acceleration, m/s^2, chip
  axes (MPU9250), gravity included (at rest one component reads ~+-9.81);
* row "gyro": signals starting with ``w`` -- angular velocity, rad/s, chip axes;
* row "voltage": signals ending in ``_mv`` -- mV; today ``FSR.v_mv``, the FSR402
  divider voltage (3V3 -- FSR -- pin 14 -- 10 kohm -- GND). ~0 mV with no force,
  rising under load. ``R_FSR = 10000 * (3300 - V) / V`` if needed;
* row "other": everything else.

Signals are discovered from the lines themselves: a feature the firmware adds to
the stream appears without touching this script.

**A monitor, not a logger.** The x axis is the host *arrival* time
(``time.perf_counter``), not the sample instant.

Usage, from the repo root::

    python scripts/serial_plotter.py                 # autodetects the Teensy
    python scripts/serial_plotter.py --port COM6 --window 20
    python scripts/serial_plotter.py --features IMU_0 IMU_1   # without the FSR

The default asks for ``IMU_0 IMU_1 FSR``. A firmware without the ``FSR`` feature
(the original ErisMPU) rejects the **whole** list and sends nothing -- the console
shows ``<<ERROR>>COMMAND``; use ``--features IMU_0 IMU_1`` with it.

Autodetection looks for PJRC's VID (0x16C0), so it does not open the arm's port
by mistake (the COM assignment depends on plug order).

On connecting it sends ``S_OFF``, ``S_MODE ASCII``, ``S_F <features>``, ``S_ON``,
so it works even if the board was left in binary mode (``--no-configure`` skips
it). The port cannot be open in another program (PlatformIO / Arduino serial
monitor): Windows says "Access is denied".

Keys: ``Space`` pause/resume, ``R`` reset the Y autoscale.
"""

from __future__ import annotations

import argparse
import queue
import re
import sys
import threading
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
import serial
from pyqtgraph.Qt import QtCore, QtWidgets
from serial.tools import list_ports

TEENSY_VID = 0x16C0

# FEATURE.signal:value. The value may be "nan"/"inf"/"ovf" (Arduino's
# Print::print for unrepresentable floats).
_FIELD = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*):"
    r"(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|-?nan|-?inf|ovf)"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

COLORS = {"x": "#e6194b", "y": "#3cb44b", "z": "#4363d8"}
EXTRA_PALETTE = ["#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#9a6324"]
GROUPS = [
    ("accel", "acceleration [m/s²]"),
    ("gyro", "angular velocity [rad/s]"),
    ("voltage", "voltage [mV]"),
    ("other", "value"),
]


def parse_line(line: str) -> dict[tuple[str, str], float]:
    """Extract ``{(feature, signal): value}`` from one firmware ASCII line.

    Tolerates surrounding garbage (text-packet framing bytes); a line with no
    fields returns ``{}``.
    """
    out: dict[tuple[str, str], float] = {}
    for feat, sig, val in _FIELD.findall(line):
        try:
            out[(feat, sig)] = float(val)
        except ValueError:          # "ovf" and similar
            out[(feat, sig)] = float("nan")
    return out


def group_of(signal: str) -> str:
    if signal.startswith("a") and len(signal) == 2:
        return "accel"
    if signal.startswith("w") and len(signal) == 2:
        return "gyro"
    if signal.lower().endswith("_mv"):
        return "voltage"
    return "other"


def autodetect_port() -> str | None:
    teensys = [p.device for p in list_ports.comports() if p.vid == TEENSY_VID]
    return teensys[0] if teensys else None


class Reader(threading.Thread):
    """Thread that reads the port and queues ``(t_arrival_s, {(feat, signal): value})``.

    Lines with no data (firmware messages) go to the console.
    """

    def __init__(
        self, port: serial.Serial, q: queue.SimpleQueue, configure: list[str] | None
    ):
        super().__init__(daemon=True)
        self.port = port
        self.queue = q
        self.configure = configure
        self.alive = True

    def run(self) -> None:
        if self.configure is not None:
            time.sleep(0.3)
            for cmd in ["S_OFF", "S_MODE ASCII", "S_F " + " ".join(self.configure), "S_ON"]:
                self.port.write((cmd + "\n").encode("ascii"))
                time.sleep(0.15)
        while self.alive:
            try:
                raw = self.port.readline()
            except serial.SerialException as e:
                print(f"[serial] {e}", file=sys.stderr)
                self.queue.put(None)
                return
            if not raw:
                continue
            t = time.perf_counter()
            line = raw.decode("ascii", "replace")
            values = parse_line(line)
            if values:
                self.queue.put((t, values))
            else:
                text = _CONTROL.sub(" ", line).strip()
                if text:
                    print(f"[eris] {text}")


class Plotter(QtWidgets.QMainWindow):
    def __init__(self, window_s: float, title: str):
        super().__init__()
        self.window_s = window_s
        self.setWindowTitle(title)
        self.resize(1300, 800)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        self.status = QtWidgets.QLabel("waiting for data...")
        self.status.setStyleSheet("font-family: Consolas, monospace; padding: 4px;")
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.status)
        lay.addWidget(self.glw)
        self.setCentralWidget(central)

        self.columns: list[str] = []                       # features, in arrival order
        self.plots: dict[tuple[str, str], pg.PlotItem] = {}  # (feature, group) -> plot
        self.curves: dict[tuple[str, str], pg.PlotDataItem] = {}
        self.t: dict[tuple[str, str], deque] = {}
        self.y: dict[tuple[str, str], deque] = {}
        self.arrivals: dict[str, deque] = {}                # feature -> times, for the rate
        self.last: dict[tuple[str, str], float] = {}
        self.plot_ref: pg.PlotItem | None = None
        self.paused = False
        self.t_zero = time.perf_counter()

    # -------------------------------------------------------------- layout
    def _plot(self, feat: str, group: str) -> pg.PlotItem:
        key = (feat, group)
        if key in self.plots:
            return self.plots[key]
        if feat not in self.columns:
            self.columns.append(feat)
        col = self.columns.index(feat)
        row = [g for g, _ in GROUPS].index(group)
        p = self.glw.addPlot(row=row, col=col, title=f"{feat} — {group}")
        p.showGrid(x=True, y=True, alpha=0.3)
        p.setLabel("left", dict(GROUPS)[group])
        p.setLabel("bottom", "t [s] (0 = now)")
        p.addLegend(offset=(5, 5))
        p.setXRange(-self.window_s, 0, padding=0)
        p.setMouseEnabled(x=False, y=True)
        if self.plot_ref is None:
            self.plot_ref = p
        else:
            p.setXLink(self.plot_ref)
        self.plots[key] = p
        return p

    def _curve(self, feat: str, signal: str) -> pg.PlotDataItem:
        key = (feat, signal)
        if key not in self.curves:
            p = self._plot(feat, group_of(signal))
            axis = signal[-1]
            if group_of(signal) != "other" and axis in COLORS:
                color = COLORS[axis]
            else:
                color = EXTRA_PALETTE[len(p.listDataItems()) % len(EXTRA_PALETTE)]
            self.curves[key] = p.plot(name=signal, pen=pg.mkPen(color, width=2))
            self.t[key] = deque()
            self.y[key] = deque()
        return self.curves[key]

    # -------------------------------------------------------------- data
    def add(self, t: float, values: dict[tuple[str, str], float]) -> None:
        for (feat, signal), v in values.items():
            self._curve(feat, signal)
            self.t[(feat, signal)].append(t)
            self.y[(feat, signal)].append(v)
            self.last[(feat, signal)] = v
        for feat in {f for f, _ in values}:
            self.arrivals.setdefault(feat, deque()).append(t)

    def refresh(self) -> None:
        now = time.perf_counter()
        limit = now - self.window_s - 1.0
        for key, curve in self.curves.items():
            ts, ys = self.t[key], self.y[key]
            while ts and ts[0] < limit:
                ts.popleft()
                ys.popleft()
            if not self.paused and ts:
                curve.setData(np.fromiter(ts, float, len(ts)) - now,
                              np.fromiter(ys, float, len(ys)))
        parts = []
        for feat in self.columns:
            ll = self.arrivals.get(feat, deque())
            while ll and ll[0] < now - 2.0:
                ll.popleft()
            rate = len(ll) / 2.0
            silence = now - ll[-1] if ll else float("inf")
            warn = "  NO DATA" if silence > 1.0 else ""
            parts.append(f"{feat}: {rate:5.1f} Hz{warn}")
        if parts:
            pause = "   [PAUSED]" if self.paused else ""
            self.status.setText("   |   ".join(parts) + pause)

    def keyPressEvent(self, ev) -> None:  # name fixed by Qt's API
        if ev.key() == QtCore.Qt.Key_Space:
            self.paused = not self.paused
        elif ev.key() == QtCore.Qt.Key_R:
            for p in self.plots.values():
                p.enableAutoRange(axis="y")
        else:
            super().keyPressEvent(ev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="e.g. COM6 (default: the first Teensy connected)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--window", type=float, default=10.0, help="seconds shown (10)")
    ap.add_argument("--features", nargs="+", default=["IMU_0", "IMU_1", "FSR"],
                    help="features to request with S_F (IMU_0 IMU_1 FSR)")
    ap.add_argument("--no-configure", action="store_true",
                    help="do not send S_MODE/S_F/S_ON; only listen")
    args = ap.parse_args(argv)

    port_name = args.port or autodetect_port()
    if port_name is None:
        print("No Teensy found (VID 0x16C0). Pass --port COMx.", file=sys.stderr)
        return 1
    try:
        port = serial.Serial(port_name, args.baud, timeout=0.2)
    except serial.SerialException as e:
        print(f"Could not open {port_name}: {e}\n"
              "Is it open in another serial monitor? Close it and retry.", file=sys.stderr)
        return 1

    app = pg.mkQApp("ErisMPUFSR plotter")
    pg.setConfigOptions(antialias=True)
    window = Plotter(args.window, f"ErisMPUFSR — {port_name}")
    q: queue.SimpleQueue = queue.SimpleQueue()
    reader = Reader(port, q, None if args.no_configure else args.features)

    def drain() -> None:
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                window.status.setText(f"Lost port {port_name}")
                timer.stop()
                return
            window.add(*item)
        window.refresh()

    timer = QtCore.QTimer()
    timer.timeout.connect(drain)
    timer.start(33)                 # ~30 fps

    reader.start()
    window.show()
    try:
        return app.exec_()
    finally:
        reader.vivo = False
        reader.join(timeout=1.0)
        port.close()


if __name__ == "__main__":
    sys.exit(main())

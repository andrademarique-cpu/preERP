"""Serial plotter en vivo para el firmware ErisMPUFSR (Teensy 3.6).

El firmware vive fuera de este repo, en un proyecto PlatformIO
(``Documents/PlatformIO/Projects/ErisMPUFSR``), y parte de la flavor
``ErisMPU`` de https://github.com/JonathanCamargo/Eris (la copia de
``firmware/ErisMPU/`` es idéntica). Este script es una herramienta de banco
para ver las IMUs; no pasa por ``erp.sensors`` y no alimenta al filtro.

Lee el modo ASCII del firmware -- líneas ``FEATURE.señal:valor`` separadas por
comas, p. ej.::

    IMU_0.ax:0.123,IMU_0.ay:-0.045,IMU_0.az:9.791,IMU_0.wx:0.001,...,IMU_1.wz:0.002

y las grafica en ventanas deslizantes, una columna por dispositivo
(``IMU_0``, ``IMU_1``, ...):

* fila "acel": señales que empiezan con ``a`` -- aceleración lineal, m/s²,
  ejes del chip (MPU9250), con gravedad incluida (en reposo una componente
  marca ~±9.81);
* fila "gyro": señales que empiezan con ``w`` -- velocidad angular, rad/s,
  ejes del chip;
* fila "voltaje": señales que terminan en ``_mv`` -- mV; hoy ``FSR.v_mv``, el
  voltaje del divisor del FSR402 (3V3 -- FSR -- pin 14 -- 10 kΩ -- GND).
  Sin fuerza ~0 mV, sube al presionar. El firmware manda solo el voltaje;
  ``R_FSR = 10000 * (3300 - V) / V`` se calcula aquí si hace falta;
* fila "otras": todo lo demás.

Las señales se descubren de las líneas mismas: si el firmware agrega una
feature al stream, aparece sin tocar este script.

**Es un monitor, no un registro.** En modo ASCII el firmware imprime solo la
muestra más nueva de cada feature a 20 Hz (ERIS_ASCII_PERIOD_MS = 50 ms) aunque
muestree a 250 Hz. El tiempo del eje x es la hora de *llegada* al PC
(``time.perf_counter``), no el instante de muestreo.

Uso, desde la raíz del repo (entorno ``erp`` en la máquina A, ``EKF`` en la
B; ambos tienen pyserial + pyqtgraph + PyQt5)::

    python scripts/serial_plotter.py                 # autodetecta el Teensy
    python scripts/serial_plotter.py --port COM6 --ventana 20
    python scripts/serial_plotter.py --features IMU_0 IMU_1   # sin el FSR

Por defecto pide ``IMU_0 IMU_1 FSR``. Un firmware sin la feature ``FSR`` (el
ErisMPU original) rechaza la lista **entera** y no manda nada -- en la consola
aparece ``<<ERROR>>COMMAND``; usa ``--features IMU_0 IMU_1`` con él.

La autodetección busca el VID de PJRC (0x16C0), así que no abre por error el
puerto del brazo (el notebook usa COM6/COM7 fijos, y la asignación cambia
según el orden en que se conectan).

Al conectar manda ``S_OFF``, ``S_MODE ASCII``, ``S_F <features>``, ``S_ON``,
así funciona aunque la placa haya quedado en modo binario
(``--no-configurar`` lo evita). El puerto no puede estar abierto en otro
programa (monitor serie de PlatformIO / Arduino): Windows da "Access is
denied".

Teclas: ``Espacio`` pausa/reanuda, ``R`` reinicia el autoescalado en Y.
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

# FEATURE.señal:valor. El valor puede ser "nan"/"inf"/"ovf" (Print::print de
# Arduino para floats no representables).
_CAMPO = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*):"
    r"(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|-?nan|-?inf|ovf)"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

COLORES = {"x": "#e6194b", "y": "#3cb44b", "z": "#4363d8"}
PALETA_EXTRA = ["#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#9a6324"]
GRUPOS = [
    ("acel", "aceleración [m/s²]"),
    ("gyro", "vel. angular [rad/s]"),
    ("voltaje", "voltaje [mV]"),
    ("otras", "valor"),
]


def parse_linea(linea: str) -> dict[tuple[str, str], float]:
    """Extrae ``{(feature, señal): valor}`` de una línea ASCII del firmware.

    Tolera basura alrededor (bytes de framing de los paquetes de texto); una
    línea sin campos devuelve ``{}``.
    """
    out: dict[tuple[str, str], float] = {}
    for feat, sen, val in _CAMPO.findall(linea):
        try:
            out[(feat, sen)] = float(val)
        except ValueError:          # "ovf" y similares
            out[(feat, sen)] = float("nan")
    return out


def grupo_de(senal: str) -> str:
    if senal.startswith("a") and len(senal) == 2:
        return "acel"
    if senal.startswith("w") and len(senal) == 2:
        return "gyro"
    if senal.lower().endswith("_mv"):
        return "voltaje"
    return "otras"


def autodetectar_puerto() -> str | None:
    teensys = [p.device for p in list_ports.comports() if p.vid == TEENSY_VID]
    return teensys[0] if teensys else None


class Lector(threading.Thread):
    """Hilo que lee el puerto y encola ``(t_llegada_s, {(feat, señal): valor})``.

    Las líneas sin datos (mensajes del firmware) van a la consola.
    """

    def __init__(
        self, puerto: serial.Serial, cola: queue.SimpleQueue, configurar: list[str] | None
    ):
        super().__init__(daemon=True)
        self.puerto = puerto
        self.cola = cola
        self.configurar = configurar
        self.vivo = True

    def run(self) -> None:
        if self.configurar is not None:
            time.sleep(0.3)
            for cmd in ["S_OFF", "S_MODE ASCII", "S_F " + " ".join(self.configurar), "S_ON"]:
                self.puerto.write((cmd + "\n").encode("ascii"))
                time.sleep(0.15)
        while self.vivo:
            try:
                crudo = self.puerto.readline()
            except serial.SerialException as e:
                print(f"[serial] {e}", file=sys.stderr)
                self.cola.put(None)
                return
            if not crudo:
                continue
            t = time.perf_counter()
            linea = crudo.decode("ascii", "replace")
            valores = parse_linea(linea)
            if valores:
                self.cola.put((t, valores))
            else:
                texto = _CONTROL.sub(" ", linea).strip()
                if texto:
                    print(f"[eris] {texto}")


class Plotter(QtWidgets.QMainWindow):
    def __init__(self, ventana_s: float, titulo: str):
        super().__init__()
        self.ventana_s = ventana_s
        self.setWindowTitle(titulo)
        self.resize(1300, 800)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        self.estado = QtWidgets.QLabel("esperando datos...")
        self.estado.setStyleSheet("font-family: Consolas, monospace; padding: 4px;")
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.estado)
        lay.addWidget(self.glw)
        self.setCentralWidget(central)

        self.columnas: list[str] = []                       # features, en orden de llegada
        self.plots: dict[tuple[str, str], pg.PlotItem] = {}  # (feature, grupo) -> plot
        self.curvas: dict[tuple[str, str], pg.PlotDataItem] = {}
        self.t: dict[tuple[str, str], deque] = {}
        self.y: dict[tuple[str, str], deque] = {}
        self.llegadas: dict[str, deque] = {}                # feature -> tiempos, para la tasa
        self.ultimo: dict[tuple[str, str], float] = {}
        self.plot_ref: pg.PlotItem | None = None
        self.pausado = False
        self.t_cero = time.perf_counter()

    # -------------------------------------------------------------- estructura
    def _plot(self, feat: str, grupo: str) -> pg.PlotItem:
        clave = (feat, grupo)
        if clave in self.plots:
            return self.plots[clave]
        if feat not in self.columnas:
            self.columnas.append(feat)
        col = self.columnas.index(feat)
        fila = [g for g, _ in GRUPOS].index(grupo)
        p = self.glw.addPlot(row=fila, col=col, title=f"{feat} — {grupo}")
        p.showGrid(x=True, y=True, alpha=0.3)
        p.setLabel("left", dict(GRUPOS)[grupo])
        p.setLabel("bottom", "t [s] (0 = ahora)")
        p.addLegend(offset=(5, 5))
        p.setXRange(-self.ventana_s, 0, padding=0)
        p.setMouseEnabled(x=False, y=True)
        if self.plot_ref is None:
            self.plot_ref = p
        else:
            p.setXLink(self.plot_ref)
        self.plots[clave] = p
        return p

    def _curva(self, feat: str, senal: str) -> pg.PlotDataItem:
        clave = (feat, senal)
        if clave not in self.curvas:
            p = self._plot(feat, grupo_de(senal))
            eje = senal[-1]
            if grupo_de(senal) != "otras" and eje in COLORES:
                color = COLORES[eje]
            else:
                color = PALETA_EXTRA[len(p.listDataItems()) % len(PALETA_EXTRA)]
            self.curvas[clave] = p.plot(name=senal, pen=pg.mkPen(color, width=2))
            self.t[clave] = deque()
            self.y[clave] = deque()
        return self.curvas[clave]

    # -------------------------------------------------------------- datos
    def agregar(self, t: float, valores: dict[tuple[str, str], float]) -> None:
        for (feat, senal), v in valores.items():
            self._curva(feat, senal)
            self.t[(feat, senal)].append(t)
            self.y[(feat, senal)].append(v)
            self.ultimo[(feat, senal)] = v
        for feat in {f for f, _ in valores}:
            self.llegadas.setdefault(feat, deque()).append(t)

    def refrescar(self) -> None:
        ahora = time.perf_counter()
        limite = ahora - self.ventana_s - 1.0
        for clave, curva in self.curvas.items():
            ts, ys = self.t[clave], self.y[clave]
            while ts and ts[0] < limite:
                ts.popleft()
                ys.popleft()
            if not self.pausado and ts:
                curva.setData(np.fromiter(ts, float, len(ts)) - ahora,
                              np.fromiter(ys, float, len(ys)))
        partes = []
        for feat in self.columnas:
            ll = self.llegadas.get(feat, deque())
            while ll and ll[0] < ahora - 2.0:
                ll.popleft()
            tasa = len(ll) / 2.0
            silencio = ahora - ll[-1] if ll else float("inf")
            aviso = "  SIN DATOS" if silencio > 1.0 else ""
            partes.append(f"{feat}: {tasa:5.1f} Hz{aviso}")
        if partes:
            pausa = "   [PAUSA]" if self.pausado else ""
            self.estado.setText("   |   ".join(partes) + pausa)

    def keyPressEvent(self, ev) -> None:  # nombre fijado por la API de Qt
        if ev.key() == QtCore.Qt.Key_Space:
            self.pausado = not self.pausado
        elif ev.key() == QtCore.Qt.Key_R:
            for p in self.plots.values():
                p.enableAutoRange(axis="y")
        else:
            super().keyPressEvent(ev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="p. ej. COM6 (por defecto: el primer Teensy conectado)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--ventana", type=float, default=10.0, help="segundos visibles (10)")
    ap.add_argument("--features", nargs="+", default=["IMU_0", "IMU_1", "FSR"],
                    help="features a pedir con S_F (IMU_0 IMU_1 FSR)")
    ap.add_argument("--no-configurar", action="store_true",
                    help="no mandar S_MODE/S_F/S_ON; solo escuchar")
    args = ap.parse_args(argv)

    puerto_nombre = args.port or autodetectar_puerto()
    if puerto_nombre is None:
        print("No encontré un Teensy (VID 0x16C0). Pasa --port COMx.", file=sys.stderr)
        return 1
    try:
        puerto = serial.Serial(puerto_nombre, args.baud, timeout=0.2)
    except serial.SerialException as e:
        print(f"No pude abrir {puerto_nombre}: {e}\n"
              "¿Está abierto en otro monitor serie? Ciérralo y reintenta.", file=sys.stderr)
        return 1

    app = pg.mkQApp("ErisMPUFSR plotter")
    pg.setConfigOptions(antialias=True)
    ventana = Plotter(args.ventana, f"ErisMPUFSR — {puerto_nombre}")
    cola: queue.SimpleQueue = queue.SimpleQueue()
    lector = Lector(puerto, cola, None if args.no_configurar else args.features)

    def drenar() -> None:
        while True:
            try:
                item = cola.get_nowait()
            except queue.Empty:
                break
            if item is None:
                ventana.estado.setText(f"Se perdió el puerto {puerto_nombre}")
                timer.stop()
                return
            ventana.agregar(*item)
        ventana.refrescar()

    timer = QtCore.QTimer()
    timer.timeout.connect(drenar)
    timer.start(33)                 # ~30 fps

    lector.start()
    ventana.show()
    try:
        return app.exec_()
    finally:
        lector.vivo = False
        lector.join(timeout=1.0)
        puerto.close()


if __name__ == "__main__":
    sys.exit(main())

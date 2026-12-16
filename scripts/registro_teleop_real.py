"""El registro de una sesion de `demo_teleop_real.py`, y el hilo que lee el brazo.

PARA QUE. En hardware no hay verdad: la "planta" de la demo es un modelo de la
CONSIGNA. Hasta 2026-12-14 una sesion guardaba al SALIR el CSV crudo de la IMU,
las consignas y un resumen, y con eso no se podia saber por que una sesion con
FSR daba NIS mediana 5392 (`data/sessions/20261210-010429`): si el mapa esta
corrido, si el FSR dispara de mas, o si la correccion de contacto tira el
estimado. Este registro guarda lo que hace falta para contestarlo:

  - LA POSE REAL DEL BRAZO: `LectorBrazo` pide `get_angles` en un hilo, y cada
    lectura va a `brazo.csv` con su sello de pedido y de respuesta. Es la
    referencia del banco (`analizar_sesion_real.py`): con el mapa de MuJoCo da
    la distancia cupula-solido de la pose LEIDA. Aproximada: potenciometros de
    los servos y una latencia de lectura que no se conoce;
  - el estado del filtro por tick (`ticks.csv`), cada actualizacion aplicada
    con su NIS e innovacion (`actualizaciones.csv`), cada lectura del FSR tal
    como la uso `EKFFSR` (`contactos.csv`) y cada consigna con lo que tardo
    `send` (`consignas.csv`);
  - LO NECESARIO PARA REHACERLA: el instante de cada tick (`ticks.csv`, `t`) y
    cada medicion tal como entro al filtro, con su tick (`muestras.csv`), los
    dos con `repr` de float64. El filtro es aritmetica y su reloj es el del
    tick (`TeleopReal.prepare`), asi que con eso `analizar_sesion_real.py`
    rehace la sesion BIT A BIT -- y despues la rehace con y sin FSR sobre los
    MISMOS datos, que es la comparacion que importa.

TODOS LOS TIEMPOS SON ABSOLUTOS, s de `perf_counter`, la base de la demo.
`meta.json` lleva `t0` para restarlo.

LO QUE SE SUPO LEYENDO pymycobot 4.0.7 (`common.read`, `MyPalletizer260`):

  - cada mensaje toma `self.lock`, asi que un `send_radians` en el hilo de Qt y
    un `get_angles` aca se serializan solos. Igual se usa el candado de
    `TeleopReal`, porque `DryRunArm.read` muta estado y no tiene uno propio;
  - `read` espera hasta 0.15 s EN WINDOWS y lee UN cuadro; si el cuadro no es
    del tipo pedido (una respuesta vieja en el buffer) devuelve -1. Por eso la
    lectura va en un hilo y no en el tick, por eso se cuentan las fallas, y
    por eso `consignas.csv` lleva `send_ms`: un `send` esperando el candado es
    el costo de leer, y se mide;
  - `MyPalletizer260` NO tiene `get_servo_currents` ni `get_servo_speeds`. Si
    tiene, heredados, `is_moving` y `get_error_information`.

LOS "LENTOS" TRABAN EL LAZO, Y POR ESO VIENEN APAGADOS (medido 2026-12-14 en el
brazo, firmware 1.3, sesion `20261214-144513`). `get_error_information` no
contesta NUNCA en el 260: 28 de 28 esperaron ~203 ms con el candado tomado, y
en 16 de 28 la `get_angles` siguiente tambien fallo a ~203 ms (una respuesta
tardia o ajena deja basura en el buffer). Cada 2 s el tick de Qt quedaba ~0.4 s
esperando en `send`: los 48 ticks de mas de 50 ms de esa sesion coinciden, los
48, con un `send` de 160-200 ms. Eso es el "anda a los saltos" -- en la ventana
y en el brazo, que se queda sin consignas ese rato. `is_moving` contesta, pero
5 de 28 fallaron igual, con el mismo costo. Ahora solo se piden los que se
nombran (`lentos=`, `--leer-is-moving` en la demo); `get_error_information`
no se ofrece.

UN `get_angles` PEGADO A UN `send` FALLA, Y TRABA IGUAL (medido 2026-12-14,
sesion `20261214-145402`, ya sin lentos). Por tiempo desde el ultimo envio:
0-3 ms, 45 de 46 lecturas fallaron; 3-5 ms, 6 de 18; de 5 ms en adelante, 0 de
521. Cada falla espera ~205 ms con el candado tomado, y los 51 ticks lentos de
la sesion fueron 51 `send` esperando detras de una de ellas. El firmware
todavia esta con el SEND_ANGLES cuando llega el pedido, y la respuesta no llega
o no es la pedida. El fasaje de la grilla (`t0 + (k + 1/2) * periodo_envio`)
no alcanza, porque los envios caen en ticks de 60 Hz y no en la grilla. Por eso
`TeleopReal` anota cuando TERMINO cada envio, y `_tomar` no deja salir un
pedido hasta `GUARDA_ENVIO_S` despues, controlado CON el candado tomado para
que no se cuele un envio entre el control y el pedido.

DONDE. En la carpeta de la sesion, `data/sessions/<fecha>/`, junto a
`imu_raw.csv`, `commands.npz` y `summary.txt`. Robusto a una caida como
`registro_teleop.py`: `meta.json` al arrancar y al cerrar, los CSV vaciados a
disco cada `VACIAR_CADA` ticks.

Castellano, como los scripts que lo usan. No pasa por CI: correr `ruff` a mano.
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
from registro_teleop import _f, _g, _git

FORMATO = 1
VACIAR_CADA = 60            # ticks: un segundo a 60 Hz
LENTOS_CADA_S = 1.0         # is_moving, si se pide
# Los unicos lentos que se aceptan. `get_error_information` NO: no contesta en
# el 260 y cada pedido traba el lazo ~0.2-0.4 s (ver el docstring del modulo).
LENTOS_PERMITIDOS = ("is_moving",)
# Separacion minima entre el fin de un `send` y un pedido de lectura. La falla
# corta en ~4 ms (ver el docstring del modulo); 10 ms deja margen y cuesta
# poco: una lectura buena tarda ~9 ms (p50) y el periodo de envio es 40 ms.
GUARDA_ENVIO_S = 0.010
MAX_INTENTOS_GUARDA = 4     # con un VirtualClock que no avanza, no colgarse
MAX_ERRORES = 50            # excepciones del lector que se guardan con texto

Lectura = tuple[float, float, str, bool, tuple[float, ...]]
"""(t_pedido, t_respuesta, tipo, ok, valores). Tipo `angulos` (4 grados API),
`is_moving` o `get_error_information` (un valor)."""


class LectorBrazo(threading.Thread):
    """Lee el brazo en un hilo, entre dos consignas. `drenar()` desde el tick.

    Lee a `periodo_envio * n`, la fraccion entera de la tasa de consignas mas
    cercana a `hz`, en la MITAD de los huecos de la grilla de envios (`t0 +
    (k + 1/2) * periodo_envio`): un `get_angles` empieza lo mas lejos posible
    de un `send`. Los envios caen en ticks de 60 Hz, no exactamente en la
    grilla, asi que la separacion es aproximada; `send_ms` mide lo que queda.

    Ademas ningun pedido sale antes de `GUARDA_ENVIO_S` despues del fin del
    ultimo `send` (`ultimo_envio`, en la base de `reloj`): ver el docstring del
    modulo. `t_pedido` es el instante en que sale el pedido, DESPUES de esa
    espera y con el candado tomado -- antes de 2026-12-14 incluia la espera del
    candado, que corria el punto medio que usa la referencia.

    Un turno que se pasa (una lectura que tardo) se SALTEA, no se recupera con
    una rafaga, como los envios.
    """

    def __init__(self, arm: Any, candado: Any, *, hz: float, periodo_envio: float,
                 t0: float, reloj: Callable[[], float] = time.perf_counter,
                 lentos: tuple[str, ...] = (),
                 ultimo_envio: Callable[[], float] = lambda: -math.inf) -> None:
        super().__init__(name="LectorBrazo", daemon=True)
        if hz <= 0.0:
            raise ValueError(f"hz tiene que ser > 0, es {hz}")
        self.arm = arm
        self.candado = candado
        self.n = max(1, round(1.0 / (hz * periodo_envio)))
        self.periodo = self.n * periodo_envio
        self.hz = 1.0 / self.periodo
        self._fase = t0 + 0.5 * periodo_envio
        self._reloj = reloj
        self._ultimo_envio = ultimo_envio
        self._cola: deque[Lectura] = deque()       # append/popleft son atomicos
        self._parar = threading.Event()
        malos = [n for n in lentos if n not in LENTOS_PERMITIDOS]
        if malos:
            raise ValueError(f"lentos {malos} no permitidos; hay {LENTOS_PERMITIDOS}")
        mc = getattr(arm, "mc", None)
        self.lentos = [n for n in lentos if callable(getattr(mc, n, None))]
        self.n_ok = 0
        self.n_fallas = 0          # respuesta None / -1 / corta
        self.n_excepciones = 0
        self.n_esperas = 0         # pedidos demorados por la guarda
        self.errores: list[str] = []

    def run(self) -> None:
        k = 0
        prox_lento = self._reloj() + LENTOS_CADA_S
        i_lento = 0
        while not self._parar.is_set():
            espera = self._fase + k * self.periodo - self._reloj()
            if espera > 0.0 and self._parar.wait(espera):
                break
            self._angulos()
            # El proximo turno que TODAVIA no paso: una lectura lenta saltea.
            k = max(k + 1, math.ceil((self._reloj() - self._fase) / self.periodo))
            if self.lentos and self._reloj() >= prox_lento:
                self._lento(self.lentos[i_lento % len(self.lentos)])
                i_lento += 1
                prox_lento += LENTOS_CADA_S

    def _tomar(self) -> bool:
        """Toma el candado lejos de un `send`. False si hay que parar (sin candado).

        Se controla con el candado TOMADO: soltado, un envio podria entrar entre
        el control y el pedido. Si falta, se suelta (para no trabar el envio
        siguiente), se espera y se vuelve a controlar.
        """
        for _ in range(MAX_INTENTOS_GUARDA):
            self.candado.acquire()
            falta = self._ultimo_envio() + GUARDA_ENVIO_S - self._reloj()
            if falta <= 0.0:
                return True
            self.candado.release()
            self.n_esperas += 1
            if self._parar.wait(falta):
                return False
        self.candado.acquire()
        return True

    def _angulos(self) -> None:
        if not self._tomar():
            return
        t_p = self._reloj()
        try:
            a = self.arm.read()
        except Exception as e:
            self.candado.release()
            self._excepcion("angulos", t_p, e)
            return
        t_r = self._reloj()
        self.candado.release()
        if a is None:
            self.n_fallas += 1
            self._cola.append((t_p, t_r, "angulos", False, ()))
            return
        self.n_ok += 1
        self._cola.append((t_p, t_r, "angulos", True,
                           tuple(float(v) for v in np.asarray(a, dtype=np.float64)[:4])))

    def _lento(self, nombre: str) -> None:
        if not self._tomar():
            return
        t_p = self._reloj()
        try:
            v = getattr(self.arm.mc, nombre)()
        except Exception as e:
            self.candado.release()
            self._excepcion(nombre, t_p, e)
            return
        t_r = self._reloj()
        self.candado.release()
        ok = isinstance(v, int | float) and v != -1
        self._cola.append((t_p, t_r, nombre, ok, (float(v),) if ok else ()))

    def _excepcion(self, tipo: str, t_p: float, e: Exception) -> None:
        self.n_excepciones += 1
        if len(self.errores) < MAX_ERRORES:
            self.errores.append(f"{tipo} @ {t_p!r}: {type(e).__name__}: {e}")
        self._cola.append((t_p, self._reloj(), tipo, False, ()))

    def drenar(self) -> list[Lectura]:
        out: list[Lectura] = []
        while self._cola:
            out.append(self._cola.popleft())
        return out

    def parar(self) -> None:
        """Para el hilo y espera que suelte el candado. Antes de cerrar el puerto."""
        self._parar.set()
        if self.is_alive():
            self.join(timeout=2.0)

    def resumen(self) -> dict[str, Any]:
        return {"hz": self.hz, "periodo_s": self.periodo, "lentos": self.lentos,
                "ok": self.n_ok, "fallas": self.n_fallas,
                "excepciones": self.n_excepciones, "esperas_guarda": self.n_esperas,
                "guarda_envio_s": GUARDA_ENVIO_S, "errores": self.errores}


def _version(paquete: str) -> str | None:
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def version_firmware(teleop: Any) -> dict[str, Any]:
    """Version del firmware del brazo, si el transporte la da. Antes del lector."""
    mc = getattr(teleop.arm, "mc", None)
    out: dict[str, Any] = {}
    for nombre in ("get_system_version", "get_basic_version"):
        fn = getattr(mc, nombre, None)
        if not callable(fn):
            continue
        try:
            with teleop.arm_lock:
                out[nombre] = repr(fn())
        except Exception as e:
            out[nombre] = f"{type(e).__name__}: {e}"
    return out


class RegistroReal:
    """Graba una sesion del brazo real. `tick(teleop, ms)` una vez por tick,
    `cerrar(teleop, motivo)` al final; `error(texto)` si el tick revento."""

    def __init__(self, carpeta: Path, teleop: Any, *, args: dict[str, Any],
                 argv: list[str], constantes: dict[str, Any], raiz: Path) -> None:
        self.dir = carpeta
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t_pared = time.perf_counter()
        self.n_ticks = 0
        self.errores: list[str] = []
        tr = teleop.tray
        cal = teleop.cal
        self.meta: dict[str, Any] = {
            "formato": FORMATO,
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "argv": argv,
            "args": args,
            "constantes": constantes,
            "git": _git(raiz),
            "versiones": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "mujoco": _version("mujoco"),
                "pymycobot": _version("pymycobot"),
                "plataforma": platform.platform(),
            },
            "brazo": {"nombre": teleop.arm.name, "real": bool(teleop.real_arm),
                      "firmware": version_firmware(teleop) if teleop.real_arm else {},
                      "lectura_home_deg": None if teleop.lectura_home is None
                      else [float(v) for v in teleop.lectura_home]},
            "imu": teleop.imu_kind,
            "prop": teleop.prop,
            "fsr": teleop.fila_fsr is not None,
            "fila_fsr": teleop.fila_fsr,
            "umbral_fsr": teleop.umbral_fsr,
            "unidad_fsr": teleop.unidad_fsr,
            "fsr_reposo": teleop.fsr_reposo,
            "pen_on_m": teleop.pen_on,
            "horizonte_s": teleop.horizon,
            "dt": teleop.dt,
            "t0": repr(teleop.t0),
            "nx": int(teleop.nx),
            "nv": int(teleop.model_b.nv),
            "filas_sensor": [int(r) for r in teleop.sensor_rows],
            "filas_imu": [int(r) for r in teleop.imu_rows],
            "c_tendon": teleop.c_tendon,
            "plant_delay_s": teleop.plant_delay_s,
            "slew_rad_s": teleop.slew_rad_s,
            "sesgo": [repr(float(b)) for b in teleop.bias],
            "montaje": getattr(teleop, "montaje_info", None),
            "inclinacion_reposo_deg": getattr(teleop, "inclinacion_reposo_deg", None),
            "calibracion": None if cal is None else {"valida": bool(cal.valid),
                                                     "nota": str(cal.note),
                                                     "intentos": list(getattr(
                                                         teleop, "intentos_reposo", []))},
            "trayectoria": None if tr is None else {
                "nombre": tr.nombre, "sha256": tr.sha256, "ritmo": tr.ritmo,
                "repeticiones": tr.repeticiones, "duracion_plan_s": tr.duracion,
            },
            "lector": None if teleop.lector is None else teleop.lector.resumen(),
            "fin": None,
            "errores": self.errores,
        }
        self._escribir_meta()

        nq, nx = int(teleop.model.nq), int(teleop.nx)
        nz, ny = int(teleop.sensor_rows.size), int(teleop.imu_rows.size)
        self._archivos: list[Any] = []
        self._w_ticks = self._csv("ticks.csv",
            ["tick", "t", "pared_s", "ms_calculo"]
            + [f"ctrl_{i}" for i in range(3)] + [f"objetivo_{i}" for i in range(3)]
            + ["teclas", "nivel", "paso_a_paso", "tray_estado", "tray_pase"]
            + [f"q_planta_{i}" for i in range(nq)]
            + [f"x_{i}" for i in range(nx)] + [f"sig_{i}" for i in range(nx)]
            + ["d_planta", "d_est", "fsr_ultimo",
               "pasos", "aplicadas", "descartadas", "pendientes"])
        self._w_muestras = self._csv("muestras.csv",
            ["tick", "t_muestra"] + [f"z_{i}" for i in range(nz)])
        self._w_upd = self._csv("actualizaciones.csv",
            ["tick", "paso", "t", "nis"] + [f"z_{i}" for i in range(nz)]
            + [f"y_{i}" for i in range(ny)])
        self._w_cont = self._csv("contactos.csv",
            ["tick", "paso", "t", "lectura", "on", "d_antes", "innovacion", "nis"])
        self._w_cons = self._csv("consignas.csv",
            ["tick", "t"] + [f"q_{i}" for i in range(3)]
            + [f"api_{i}" for i in range(4)] + ["send_ms"])
        self._w_brazo = self._csv("brazo.csv",
            ["tick", "t_pedido", "t_respuesta", "tipo", "ok"]
            + [f"v_{i}" for i in range(4)])

    def _csv(self, nombre: str, cabecera: list[str]) -> Any:
        f = open(self.dir / nombre, "w", newline="", encoding="utf-8")
        self._archivos.append(f)
        w = csv.writer(f)
        w.writerow(cabecera)
        return w

    def _escribir_meta(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")

    def _vaciar(self) -> None:
        for f in self._archivos:
            f.flush()

    def tick(self, teleop: Any, ms_calculo: float) -> None:
        """Una fila de `ticks.csv` y lo que paso en el tick en los demas."""
        k = self.n_ticks
        x = np.asarray(teleop.ekf.x, dtype=np.float64)
        sig = np.sqrt(np.clip(np.diag(np.asarray(teleop.ekf.P, dtype=np.float64)), 0.0, None))
        teclas = ";".join(f"{j}{'+' if s > 0 else '-'}" for j, s in sorted(teleop.held.items()))
        r = teleop.runner
        self._w_ticks.writerow(
            [k, _f(teleop.t), _g(time.perf_counter() - self._t_pared), _g(ms_calculo)]
            + [_f(v) for v in teleop.ctrl] + [_f(v) for v in teleop.target]
            + [teclas, teleop.level + 1, int(teleop.step_mode),
               teleop.tray_estado, teleop.tray_pase]
            + [_g(v) for v in np.asarray(teleop.data.qpos, dtype=np.float64)]
            + [_f(v) for v in x] + [_g(v) for v in sig]
            + [_g(teleop.d_planta), _g(teleop.d_est), _g(teleop.fsr_ultimo),
               r.steps, teleop.applied, r.discarded, r.pending]
        )
        for t_m, z in teleop.meas_new:
            self._w_muestras.writerow([k, _f(t_m)] + [_f(v) for v in z])
        for paso, t_m, z, y, nis in teleop.actualizaciones_tick:
            self._w_upd.writerow([k, paso, _f(t_m), _f(nis)]
                                 + [_g(v) for v in z] + [_g(v) for v in y])
        for t_c, c in teleop.contactos_tick:
            self._w_cont.writerow([
                k, c.paso, _f(t_c), _f(c.fuerza_n), int(c.en_contacto), _f(c.d_antes),
                "" if c.innovacion is None else _f(c.innovacion),
                "" if c.nis is None else _f(c.nis),
            ])
        for t_s, q, ms in teleop.envios_tick:
            api = teleop.jmap.to_api_deg(q)[0]
            self._w_cons.writerow([k, _f(t_s)] + [_f(v) for v in q]
                                  + [_g(v) for v in api] + [_g(ms)])
        for t_p, t_r, tipo, ok, vals in teleop.lecturas_tick:
            self._w_brazo.writerow([k, _f(t_p), _f(t_r), tipo, int(ok)]
                                   + [_g(v) for v in vals] + [""] * (4 - len(vals)))
        self.n_ticks += 1
        if self.n_ticks % VACIAR_CADA == 0:
            self._vaciar()

    def error(self, texto: str) -> None:
        """Un error dentro del tick, con su traceback. Se escribe ya."""
        self.errores.append(f"tick {self.n_ticks}: {texto}")
        self._vaciar()
        self._escribir_meta()

    def cerrar(self, teleop: Any, motivo: str | None) -> Path:
        """Vacia y cierra los CSV y completa `meta.json` con el resumen."""
        for f in self._archivos:
            f.close()
        nis = np.asarray(teleop.nis, dtype=np.float64)
        r = teleop.runner
        self.meta["lector"] = None if teleop.lector is None else teleop.lector.resumen()
        self.meta["fin"] = {
            "motivo": motivo,
            "ticks": self.n_ticks,
            "duracion_pared_s": time.perf_counter() - self._t_pared,
            "predicts": int(r.steps) if r is not None else 0,
            "aplicadas": int(teleop.applied),
            "descartadas": int(r.discarded) if r is not None else 0,
            "canales_robustos": int(getattr(teleop.ekf, "n_robustos", 0)),
            "consignas": len(teleop.sent),
            "contacto_on": int(teleop.n_on),
            "contacto_off": int(teleop.n_off),
            "nis_mediana": float(np.median(nis)) if nis.size else None,
            "nis_media": float(nis.mean()) if nis.size else None,
            "tray_estado": teleop.tray_estado,
            "tray_pase": teleop.tray_pase,
            "tray_recortes": teleop.tray_recortes,
            "tray_frenados": teleop.tray_frenados,
        }
        self._escribir_meta()
        return self.dir


def cargar_csv(ruta: Path) -> dict[str, np.ndarray]:
    """Columnas de un CSV del registro. Numericas en float64 (los `repr` vuelven
    al mismo bit); las de texto (`teclas`, `tray_estado`, `tipo`) como str.
    Una celda vacia es NaN."""
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    cab, datos = filas[0], filas[1:]
    out: dict[str, np.ndarray] = {}
    for j, nombre in enumerate(cab):
        col = [fl[j] if j < len(fl) else "" for fl in datos]
        try:
            out[nombre] = np.array([float(v) if v != "" else np.nan for v in col],
                                   dtype=np.float64)
        except ValueError:
            out[nombre] = np.array(col, dtype=str)
    return out


def cargar_sesion(carpeta: Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """-> (meta, {nombre del CSV sin extension: columnas})."""
    meta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))
    if meta.get("formato") != FORMATO:
        raise SystemExit(f"formato de registro {meta.get('formato')}, este codigo lee {FORMATO}")
    tablas = {n: cargar_csv(carpeta / f"{n}.csv")
              for n in ("ticks", "muestras", "actualizaciones", "contactos",
                        "consignas", "brazo")}
    return meta, tablas

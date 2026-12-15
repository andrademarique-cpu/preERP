"""Demo interactivo: manejas la planta con el teclado y ves al EKF ciego seguirla.

    python scripts/demo_teleop.py
    python scripts/demo_teleop.py --degrade swap          # el fantasma se despega
    python scripts/demo_teleop.py --degrade overconfident
    python scripts/demo_teleop.py --no-plots --no-panel   # solo la escena 3D
    python scripts/demo_teleop.py --prop box              # una caja que golpear
    python scripts/demo_teleop.py --prop stair            # una escalera de 3 peldanos
    python scripts/demo_teleop.py --prop fsr              # la punta del FSR + ventana de contacto
    python scripts/demo_teleop.py --prop fsr_escaleras    # lo mismo, con las escaleras reales
    python scripts/demo_teleop.py --prop fsr --sin-fsr    # falsificacion: mapa sin FSR

    python scripts/demo_teleop.py --no-guardar            # sin grabar la sesion
    python scripts/demo_teleop.py --reproducir data/sessions/teleop-sim/<fecha>
    python scripts/demo_teleop.py --reproducir <dir> --sin-ventana   # compara bit a bit

CADA SESION SE GRABA (2026-12-14) en `data/sessions/teleop-sim/<fecha>/`, para
reproducir un bug a mano: `meta.json` (banderas, constantes, git, versiones,
errores del tick), `ticks.csv` (consigna exacta, teclas, verdad, estimado, sigma
de P y contadores, por tick) y `actualizaciones.csv` (z, innovacion y NIS de cada
una). La demo es determinista, asi que la consigna grabada alcanza para rehacer
la sesion entera: `--reproducir` la vuelve a correr con ventana, y con
`--sin-ventana` compara el estimado tick a tick y dice el primero que difiere.
Medido: una sesion de 241 ticks se reproduce EXACTA; con `SIG_ACT_BLIND`
cambiado diverge en el tick 0. Ver `registro_teleop.py`.

EL FSR (`--prop fsr`, `fsr_escaleras`). La fila `fsr_force` (el `<touch>` de
la cupula, N) viaja en la MISMA muestra que las IMUs, por `LiveSimSensor` y
`FilterRunner`, y `EKFFSR.update` la desvia a `update_contacto(F > 1 N)`: ON
pone la cupula sobre la superficie, OFF saca un estimado que quedo adentro. Lo
que se ve: una cuarta ventana (fuerza del FSR; distancia con signo de la cupula
al solido, planta contra estimado, con cada correccion marcada), la cupula del
fantasma pintada (verde ON, naranja OFF, rojo adentro sin correccion) y el
estado en la esquina del visor. Hasta 2026-11-15 `--prop fsr` cargaba la punta
en la planta y nada mas: el filtro era un `EKF` comun y el FSR no llegaba a
ningun lado.

UNA SOLA VENTANA (`ventana_teleop.py`, 2026-12-09): la escena 3D, los graficos
y el panel, en vez de cinco ventanas sueltas. La escena se dibuja fuera de
pantalla con `mujoco.Renderer`; ya no es el visor pasivo de MuJoCo.

MANDO FINO. Tres piezas, cada una util sola:
  - teclas 1..5: cinco finuras, de 0.6 rad/s (la de siempre) a 0.01 rad/s, y
    M para modo paso a paso (un paso fijo por tecla, 5 a 0.1 grados segun la
    finura);
  - las teclas de junta mueven MIENTRAS se mantienen, en toda la ventana: Qt
    avisa la suelta, que el visor pasivo no avisaba. El panel de control
    (`build_panel`) suma botones -/+ y un angulo exacto, en grados con 0.1 de
    resolucion;
  - la rampa: teclas y panel mueven un OBJETIVO, y la consigna va hacia el a
    lo sumo SLEW_RAD_S (`erp.trajectory.slew_limit`). Un angulo escrito lejos
    no es un escalon, y `O` (reposo) tampoco lo es mas.

LA TESIS. El EKF es ciego a la consigna **por construccion**: `EKF` no tiene
donde meter una `u`, y un test lo afirma por firma. Nunca ve la tecla que
apretas. Estima las activaciones de los tres servos a partir de dos IMUs
ruidosas y nada mas. Por eso esta demo muestra algo que un barrido sinusoidal
graficado despues no puede: cuando movés una junta, el fantasma se atrasa y
despues alcanza a la verdad, y eso es el filtro *infiriendo* un comando que no
recibio.

LAS TRES SENALES, que son de la MISMA magnitud y no son intercambiables:

  verdad     el modelo de planta SIN editar, integrado bajo tu consigna. Solo
             existe en simulacion. No es el modelo sobre el que corre el filtro.
  medido     `LiveSimSensor` muestreando esa planta a ~20 Hz, con ruido de
             N(0, R) y latencia de transporte.
  estimado   `h(x_hat)` del EKF ciego, que corre sobre `blind_variant`.

Y LO INCOMODO, que el script tambien imprime al salir: el sensor virtual saca
su ruido de LA MISMA `R` que se le da al filtro, y la planta ES el modelo. Al
filtro se le entrega exactamente el mundo que supone. Sobre el brazo real el
mismo filtro da NIS mediana 29 contra ~9.6 aca. Esto es un chequeo de PLOMERIA
-- sellos de tiempo, indices de fila, mapas de ejes y lazo -- y no evidencia de
que el estimador sea bueno.

`--degrade` existe para que la demo PUEDA fallar. Una demo que solo se ve bien
no distingue un stack que anda de uno que anda de casualidad.

EL LAZO NO TIENE TESTS, y es deliberado: necesita pantalla y bloquea. Lo que si
esta cubierto en la suite rapida es la aritmetica de abajo -- `test_live_sensor.py`
para el muestreo y la latencia, `test_viz_live.py` para el buffer circular y
para la construccion de los geoms del fantasma (incluida la trampa del
`dataid`), `test_sensor_contract.py` para el contrato del sensor nuevo.

Castellano, como su unico hermano en `scripts/`. Las etiquetas salen de
`erp.viz`, que es ingles: el mismo corte que el resto del repo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from erp.analysis import consistency_report
from erp.estimators import EKF, EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import build_decoder, load_config
from erp.io.paths import repo_root, resolve_repo_path
from erp.sensors import LiveSimSensor
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoContactGeometry, MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q, state_dim
from erp.sim.plant import blind_variant, load_model, warmup_to_rest
from erp.trajectory import slew_limit

# El brazo pelado. Es SIEMPRE el modelo del FILTRO, lleve prop la planta o no.
XML_RELATIVE = Path("mechanical/mujoco_assets/MyPalletizer260/MyPalletizer260.xml")

# `--prop` -> modelo de PLANTA. `<include>` es estatico: no hay forma de elegir
# un prop con un atributo, asi que "un prop por vez" se implementa como "un
# archivo por prop", y estos envoltorios no son mas que el brazo mas un
# <include>. De ahi que `none` apunte al XML del brazo y no a un envoltorio
# vacio: no cargar ningun prop es exactamente la escena de antes.
#
# EL FILTRO NO LOS VE, y esa es la razon de que existan. `Teleop` compila
# `blind_variant` desde XML_RELATIVE y nunca desde el envoltorio, asi que el
# modelo ciego no tiene la caja adentro: un golpe le llega como DINAMICA NO
# MODELADA y el NIS pega un salto. Eso es la demo funcionando, no fallando.
#
# VERIFICADO que el envoltorio no corre nada de lo que el resto del script
# indexa -- con caja y con escalera `nsensordata` sigue en 15, las filas de las
# IMUs son las mismas 12, `ctrlrange` no se mueve y las cinco mallas conservan
# su `geom_dataid`, que es lo que el fantasma resuelve. Los geoms del prop se
# agregan AL FINAL, que es por lo que nada de eso se corre.
PROP_MODELS = {
    "none": XML_RELATIVE,
    "box": XML_RELATIVE.with_name("MyPalletizer260_box.xml"),
    "stair": XML_RELATIVE.with_name("MyPalletizer260_stair.xml"),
    # Las dos escaleras REALES del banco, medidas (prop_escaleras_reales.xml).
    "escaleras": XML_RELATIVE.with_name("MyPalletizer260_escaleras.xml"),
    # El brazo con el adaptador del FSR (cupula + <touch> fsr_force), sin props.
    "fsr": XML_RELATIVE.with_name("MyPalletizer260_fsr.xml"),
    # El adaptador + las escaleras reales del banco.
    "fsr_escaleras": XML_RELATIVE.with_name("MyPalletizer260_fsr_escaleras.xml"),
}
# Las plantas con FSR. Con ellas el FILTRO corre sobre el brazo CON adaptador
# (que no tiene masa: `test_plant.py` verifica paso a paso que su dinamica es la
# del brazo pelado) porque solo ese modelo tiene la fila `fsr_force`, y el MAPA
# de solidos es la planta misma. Ver `main`.
FSR_PROPS = ("fsr", "fsr_escaleras")

# El FSR como lectura de contacto (`erp.estimators.EKFFSR`).
# ON = la fuerza pasa este umbral. Medido en la planta: 0 N a 16 mm del piso y
# 24-32 N apoyado, asi que 1 N separa limpio. El FSR de la tesis de Nipote es
# ruidoso y con umbral por debajo de ~2 N: en el banco real hay que volver a
# medirlo. `scripts/medir_penetracion.py` lee estos mismos valores.
FSR_UMBRAL_N = 1.0
# Lo que la cupula se hunde apoyada con el contacto de la clase "herramienta"
# (mechanical/mujoco_assets/contacto.xml): mediana 0.44 mm contra el piso y
# 0.32 mm en las escaleras (scripts/barrer_contacto.py).
PEN_ON_M = 0.0004
# Ruido del FSR VIRTUAL, N. Nominal, NO medido. Chico a proposito: con 1 N de
# umbral, 0.2 N deja la lectura libre (0 N) a 5 sigma del ON, o sea que el
# sensor virtual no inventa toques. Uno de 0.5 N daria un ON falso en ~2% de
# las muestras sin tocar nada, y cada uno tira el estimado libre contra la
# superficie mas cercana.
SIG_FSR_N = 0.2
# Cuanto queda pintada la cupula del fantasma despues de una correccion, s. Las
# correcciones son de a una muestra (50 ms); sin esto el destello dura un tick.
DESTELLO_S = 0.3

# Identicos a los de `make_golden_run.py` y `demo_three_way.py`: las tres corridas
# tienen que ser comparables, y tres juegos de constantes serian tres experimentos.
WARMUP_STEPS = 100
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) por paso: DWNA a dt = 2 ms
SIG_ACT_BLIND = 5e-3/3    # rad por paso: random walk de la activacion
SIG_CM = 1e-4           # rad por paso a lo largo del modo comun
IMU_RATE_HZ = 20.0
IMU_LATENCY_S = 0.005
# Topes de junta en el modelo del FILTRO. No, desde 2026-12-14: ver `_construir`.
# Va al `meta.json` de cada sesion, asi que reproducir una sesion vieja avisa.
LIMITES_FILTRO = False

RENDER_HZ = 60.0        # el tick de Qt; ~8 pasos de fisica por tick a dt = 2 ms
PLOT_HZ = 30.0          # redibujar la mitad de los ticks: el resto es presupuesto
DEGRADATIONS = ("none", "swap", "overconfident", "zeros")

# Niveles de finura, teclas 1..5: (velocidad de jog en rad/s, paso en grados).
# El nivel 1 es la velocidad de siempre (0.6 rad/s). En el 5 una junta avanza
# 0.01 rad/s -- ~0.6 grados por segundo -- y un paso es 0.1 grado.
NIVELES = (
    (0.6, 5.0),
    (0.3, 2.0),
    (0.1, 0.5),
    (0.03, 0.2),
    (0.01, 0.1),
)
# Tope de velocidad de la CONSIGNA, no del objetivo. Un objetivo escrito en el
# panel es un escalon; esto lo convierte en una rampa. 1 rad/s queda por debajo
# de los ~2 rad/s donde los servos saturan -- y saturados se ven como un
# problema del filtro sin serlo -- y por encima del nivel 1, asi que jogueando
# la consigna sigue al objetivo sin atraso.
SLEW_RAD_S = 1.0

# Teclas -> (indice de actuador, signo), como ord(MAYUSCULA): el codigo de GLFW
# y el de `Qt.Key_*` para letras y digitos.
#
# HISTORICO desde 2026-12-09: la escena ya no es el visor pasivo sino un render
# fuera de pantalla dentro de una ventana de Qt (`ventana_teleop.py`), asi que
# ningun atajo del visor se come una tecla. Lo de abajo explica por que el mapa
# es este y se deja tal cual: es lo que hay que saber si se vuelve al visor.
#
# LAS 26 LETRAS YA ESTAN TOMADAS por el visor. `mjVISSTRING` y `mjRNDSTRING`
# le asignan un atajo a cada bandera de visualizacion y no queda ni una libre,
# asi que no existe un juego de teclas que el visor ignore. Lo que si se puede
# elegir es CUAL colision, y hay dos clases muy distintas:
#
#   banderas de mjvOption  (Q camara, A auto connect, E igualdad, D cuerpo
#                           estatico, U actuador, J junta, O objeto de perturb.,
#                           P contacto partido, X textura, ...)
#       viven en `viewer.opt`, que el handle pasivo SI expone -> se pueden
#       volver a poner en su lugar en cada tick y el toggle no dura ni un cuadro.
#
#   banderas de render     (W wireframe, S sombra, R reflejo, G niebla,
#                           K skybox, L aditivo)
#       viven en la `mjvScene` interna, que el handle NO expone (tiene cam, opt,
#       perturb, user_scn, m, d y nada mas) -> desde Python no hay forma de
#       deshacerlas.
#
# El mapa de abajo usa SOLO teclas de la primera clase. Antes usaba W/S para
# link1 y G/R para fantasma/reposo, o sea que mover una junta apagaba las
# sombras y prendia el wireframe, y eso se lee como un problema de render del
# fantasma cuando es el visor haciendo su trabajo.
KEYMAP = {
    ord("Q"): (0, +1.0), ord("A"): (0, -1.0),
    ord("E"): (1, +1.0), ord("D"): (1, -1.0),
    ord("U"): (2, +1.0), ord("J"): (2, -1.0),
}
KEY_GHOST = ord("P")
KEY_HOME = ord("O")
KEY_STOP = ord("X")
# `M` es "centro de masa" en el visor: bandera de mjvOption, o sea de la clase
# que el tick restaura. Los digitos no estan en mjVISSTRING ni en mjRNDSTRING
# (verificado); la UI del visor los usa para los grupos de geoms, que viven en
# `opt.geomgroup` y tambien se restauran.
KEY_STEP_MODE = ord("M")
KEYS_LEVEL = {ord(str(i + 1)): i for i in range(len(NIVELES))}
AYUDA = """
  Q / A   rot_servo    +/-        P     fantasma on/off
  E / D   link1_servo  +/-        O     volver al reposo
  U / J   link2_servo  +/-        X     frenar el movimiento
  1 .. 5  finura (1 rapido, 5 fino)   M   modo paso a paso on/off
                                  ESC   salir  (o cerra la ventana)

  UNA SOLA VENTANA: escena 3D al centro, graficos a la derecha y panel abajo.
  Los graficos y el panel se pueden mover, apilar o sacar aparte; el menu
  "Ver" los vuelve a mostrar. En TODA la ventana las teclas de junta mueven
  MIENTRAS se mantienen y frenan al soltarlas o al pasar a otra ventana. En
  modo paso a paso (M) cada tecla mueve un paso fijo. Los botones -/+ del
  panel hacen lo mismo, y el slider o la caja numerica fijan un angulo exacto
  (grados, 0.1 de resolucion); la consigna va hacia el en rampa, a lo sumo
  1 rad/s.

  CAMARA: boton izquierdo gira, derecho traslada, rueda acerca; Shift cambia
  el eje. Doble clic vuelve a la camara inicial.

  La 4a junta (`act`) esta acoplada por tendon, rango [0, 0]: sigue, no se
  comanda.
"""


class SimClock:
    """El reloj de la simulacion, como `Clock`. No es un reloj de pared.

    El lazo avanza la fisica en pasos de `dt`, asi que el tiempo de la corrida
    es `t` y no `perf_counter()`. Darle ESTE reloj al runner es lo que hace que
    una muestra retenida se libere cuando el tiempo de la SIMULACION la alcanza;
    con un reloj de pared, una demo que corre mas lento o mas rapido que el
    tiempo real liberaria las muestras en el momento equivocado.
    """

    def __init__(self, owner: Teleop) -> None:
        self._owner = owner

    def now(self) -> float:
        return self._owner.t

    def sleep_until(self, t: float) -> None:
        """No-op: el que avanza el tiempo es el lazo de fisica, no este reloj."""


class Teleop:
    """Estado de una sesion interactiva. Un tick = varios pasos de fisica.

    El tiempo de esta demo es `self.t`, que avanza `dt` por paso de fisica y es
    la base de tiempo **unica**: el sensor sella con ella, el filtro avanza con
    ella y la latencia se libera con ella. Usar `perf_counter()` para una parte
    y el reloj de simulacion para otra pone cada muestra en el pasado o en el
    futuro por la diferencia entre las dos bases, que es constante y silenciosa.
    """

    def __init__(
        self, xml_path: Path, degrade: str, blind_xml: Path | None = None,
        floor_collides: bool = False, geometria_xml: Path | None = None,
        pen_on: float = 0.0, fsr: bool = False, umbral_n: float = FSR_UMBRAL_N,
        limites_filtro: bool = True,
    ) -> None:
        """`fsr`: la fila `fsr_force` entra al sensor y de ahi a `EKFFSR.update`.
        Necesita `geometria_xml` y un modelo ciego que tenga esa fila (el brazo
        con adaptador). Con `geometria_xml` y `fsr=False` el filtro tiene mapa
        pero nadie le da el FSR: es la falsificacion de `--sin-fsr`.

        `limites_filtro`: si el modelo del FILTRO tiene topes de junta (ver
        `blind_variant(joint_limits=)`). La demo pasa `False` (`_construir`);
        el defecto `True` es el comportamiento de antes, para que
        `medir_penetracion.py`, que tambien arma un `Teleop`, siga midiendo lo
        mismo que midio."""
        self.degrade = degrade
        self.pen_on = float(pen_on)
        if fsr and geometria_xml is None:
            raise ValueError("fsr=True necesita geometria_xml (el mapa de solidos)")
        cfg = load_config()
        build_decoder(cfg.imu)      # valida el cableado del config antes de arrancar

        # DOS ARCHIVOS, no uno. `xml_path` es la PLANTA y puede traer un prop;
        # `blind_xml` es el modelo del FILTRO y es siempre el brazo pelado.
        # Compilar el modelo ciego desde el envoltorio le meteria la caja
        # adentro al filtro, y entonces un golpe dejaria de ser dinamica no
        # modelada: la demo seguiria corriendo igual y ya no mostraria lo que
        # dice mostrar. Por defecto son el mismo archivo, que es el caso sin
        # prop y el que usa cualquier llamador viejo.
        self.model, self.data = load_model(xml_path)
        self.dt = float(self.model.opt.timestep)
        # `floor_collides`: si el piso del FILTRO es solido. Por defecto no (ver
        # `blind_variant`): tocar el piso es dinamica no modelada, como un prop.
        # `scripts/medir_penetracion.py` lo prende para la comparacion A/B.
        self.model_b, self.data_b = blind_variant(
            blind_xml or xml_path, floor_collides=floor_collides,
            joint_limits=limites_filtro,
        )
        self.nx = state_dim(self.model_b)

        self.imu_rows = rows_of(self.model_b, *cfg.imu.layout)
        self.imu_rows_plant = rows_of(self.model, *cfg.imu.layout)
        # Columnas de aceleracion dentro del vector de 12 de la IMU, [link1 xyz,
        # link2 xyz], buscadas por NOMBRE y no escritas como 0:6: dependen del
        # orden de `layout` en el config, y un orden distinto graficaria el
        # giroscopo con unidades de m/s^2 sin dar ningun error.
        self.acc_cols = np.array([
            int(np.flatnonzero(self.imu_rows == r)[0])
            for name in ("link1_acc", "link2_acc")
            for r in rows_of(self.model_b, name)
        ])
        R_full = make_R(self.model_b, cfg.imu.sig_acc, cfg.imu.sig_gyro)
        self.R = R_full[np.ix_(self.imu_rows, self.imu_rows)]

        # Consigna inicial: el keyframe `home`, que usa act = 1.5693 y no 1.57
        # para que la igualdad del tendon se cumpla exacto y el solver no
        # empuje el brazo en el primer paso.
        self.ctrl = np.asarray(self.data.ctrl[:3], dtype=np.float64).copy()
        self.ctrl_range = np.asarray(self.model.actuator_ctrlrange, dtype=np.float64)
        self.q0 = self.ctrl.copy()
        for _ in range(WARMUP_STEPS):
            self.data.ctrl[:3] = self.ctrl
            mj.mj_step(self.model, self.data)

        # `swap`: la lectura de link2 entregada en la ranura de link1, con `rows`
        # diciendo todavia link1. Nada cambia de forma ni de unidades -- es el
        # modo de falla silencioso de ADR-0002 3.3. Un solo lado: permutar los
        # dos lados es consistente y no degrada nada.
        self.swap_pairs: list[tuple[Any, Any]] = []
        if degrade == "swap":
            self.swap_pairs = [
                (rows_of(self.model, a), rows_of(self.model, b))
                for a, b in (("link1_acc", "link2_acc"), ("link1_gyro", "link2_gyro"))
            ]

        R_declared = self.R / 100.0 if degrade == "overconfident" else self.R
        self.t = 0.0

        # EL FSR ES UNA FILA MAS DE LA MISMA MUESTRA, al final: las 12 de las
        # IMUs quedan en las posiciones 0-11 de `m.z`, asi que `acc_cols` sigue
        # valiendo. La fila es la del modelo ciego y tiene que ser la misma en
        # la planta -- el sensor lee `sensordata` de la PLANTA con indices del
        # FILTRO, como siempre (`fsr_force` va AL FINAL del <sensor> justamente
        # para eso, y es la 15 en los dos).
        self.fila_fsr: int | None = None
        sensor_rows, sensor_R = self.imu_rows, R_declared
        if fsr:
            fila_b, fila_p = rows_of(self.model_b, "fsr_force"), rows_of(self.model, "fsr_force")
            if not np.array_equal(fila_b, fila_p):
                raise SystemExit(
                    f"fsr_force es la fila {fila_b} en el filtro y {fila_p} en la planta"
                )
            self.fila_fsr = int(fila_b[0])
            self.fila_fsr_planta = int(fila_p[0])
            sensor_rows = np.r_[self.imu_rows, self.fila_fsr]
            n = self.imu_rows.size
            sensor_R = np.zeros((n + 1, n + 1))
            sensor_R[:n, :n] = R_declared
            sensor_R[n, n] = SIG_FSR_N**2
        self.sensor = LiveSimSensor(
            rows=sensor_rows, R=sensor_R, rate_hz=IMU_RATE_HZ,
            latency_s=IMU_LATENCY_S, seed=0, clock=lambda: self.t, keep_truth=False,
        )

        # `zeros`: arrancar del keyframe en vez del equilibrio servoado. Es un
        # sesgo de 113 sigma en h(x0) que NO sobrevive la corrida -- el tendon
        # devuelve el estado en ~2 pasos, antes de la primera medicion a 5 ms.
        x_raw = np.zeros(self.nx)
        x_raw[: self.model_b.nv] = self.data_b.qpos[: self.model_b.nv]
        x_warm = np.r_[warmup_to_rest(self.model_b, self.data_b, self.q0), self.q0]
        x0 = x_raw if degrade == "zeros" else x_warm

        Q = make_Q(self.model_b, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
        P0 = np.diag([np.deg2rad(1.0) ** 2] * self.nx)
        dyn = MujocoDynamics(self.model_b, self.data_b)
        # `geometria_xml`: el MAPA de solidos para el FSR (ver erp.estimators.EKFFSR).
        # Es el XML de la PLANTA, cargado aparte: la dinamica del filtro sigue
        # sin contacto, el contacto entra solo como medicion ON/OFF.
        self.geo: MujocoContactGeometry | None = None
        if geometria_xml is None:
            self.ekf: EKF = EKF(x0.copy(), P0, Q, R_declared, dyn)
        else:
            mapa, mapa_data = load_model(geometria_xml)
            self.geo = MujocoContactGeometry(mapa, mapa_data, nx=self.nx)
            self.ekf = EKFFSR(x0.copy(), P0, Q, R_declared, dyn, self.geo, pen_on=pen_on,
                              fila_fsr=self.fila_fsr, umbral_n=umbral_n)
        # `buffer_horizon` = la latencia del sensor, y NO 0.0. Es el unico valor
        # que funciona con una fuente viva, y descubrirlo costo una corrida:
        # `advance_to_safe(t)` con horizonte 0 ES `advance_to(t)`, asi que el
        # filtro se adelanta hasta ahora y cada muestra llega sellada 5 ms en su
        # pasado -> descartada. Medido: 0 de 60 actualizaciones aplicadas, sin
        # un solo error, con el visor andando y los graficos dibujando.
        # El `clock` acompana por obligacion: con horizonte > 0 y sin reloj, la
        # marca de agua es el sello mas nuevo INGERIDO, o sea que cada muestra
        # espera a su sucesora -- 50 ms de atraso en vez de 5.
        #
        # Y el horizonte se redondea ARRIBA a un numero entero de pasos de
        # fisica, que es la segunda mitad del mismo descubrimiento.
        # `_step_of` usa `round`, y 5 ms son 2.5 pasos de 2 ms: la marca de
        # agua `t - horizonte` cae SIEMPRE exactamente en un empate de
        # redondeo, y `round` en Python desempata al par. O sea que la mitad
        # de las veces el filtro se pasa un paso de la muestra que estaba por
        # llegar y la descarta. Medido con horizonte = 5 ms: 41 descartadas de
        # 58, NIS mediana 6242 contra 12, y el estimado sin seguir nada --
        # con el visor andando y los graficos dibujando, que es lo que hace
        # que esto sobreviva a una demo.
        horizon = np.ceil(IMU_LATENCY_S / self.dt) * self.dt
        self.runner = FilterRunner(
            self.ekf, t0=0.0, buffer_horizon=float(horizon),
            clock=SimClock(self), record=False,
        )
        # CADA actualizacion se toma del EKF mismo, no de `runner.ingest`.
        # `ingest` devuelve solo la ULTIMA de las que libera en una llamada, y
        # con horizonte > 0 una llamada libera a veces dos (la retenida y la
        # nueva). Medido 2026-12-14, 28.8 s quieto: el filtro aplico 576 y la
        # demo conto 529 -- el 8% faltaba en la NIS graficada, en el contador
        # y en el resumen. El envoltorio ve las que el filtro aplica, que es
        # la definicion. `EKFFSR.update` llama a `super().update`, no a
        # `self.update`, asi que cada una pasa por aca UNA vez.
        # (paso del filtro, z[filas], innovacion, NIS), vaciado en `step`.
        self._aplicadas: list[tuple[int, Any, Any, float]] = []
        update_original = self.ekf.update

        def update_registrado(z: Any, rows: Any, R: Any = None) -> tuple[Any, float]:
            y, nis = update_original(z, rows, R)
            self._aplicadas.append((self.runner.steps, np.asarray(z)[rows].copy(),
                                    np.asarray(y).copy(), float(nis)))
            return y, nis

        self.ekf.update = update_registrado  # type: ignore[method-assign]

        # OBJETIVO y CONSIGNA son dos cosas. El teclado y el panel mueven
        # `target`; lo que llega a los servos es `ctrl`, que va hacia `target`
        # a lo sumo SLEW_RAD_S. Jogueando a <= 0.6 rad/s son iguales; un angulo
        # escrito en el panel es donde se separan.
        self.target = self.ctrl.copy()
        self.level = 0                  # indice en NIVELES; el 0 es la tecla 1
        self.step_mode = False
        self.held: dict[int, float] = {}
        self.show_ghost = True
        self.nis: list[float] = []
        self.applied = 0
        # Las actualizaciones aplicadas en el ULTIMO tick: (sello de muestra,
        # z de 12, NIS). Para los graficos; `step` la vacia al empezar.
        self.updates: list[tuple[float, Any, float]] = []
        # Lo mismo con todo, para `registro_teleop`: (paso, sello, z, y, NIS).
        self.actualizaciones_tick: list[tuple[int, float, Any, Any, float]] = []

        # Contacto, en el ULTIMO tick (solo con mapa). Lo leen los graficos y
        # el visor; `step` lo llena. Distancias en m, negativas adentro.
        self.fsr_medido: list[tuple[float, float]] = []      # (sello, N)
        self.correcciones: list[tuple[float, bool, float]] = []   # (t, ON?, d antes)
        self.fuerza_planta = float("nan")
        self.fsr_ultimo = float("nan")
        self.d_planta = float("nan")
        self.d_est = float("nan")
        self.n_on = 0
        self.n_off = 0
        self.t_ultima: tuple[float, bool] | None = None      # para el destello

    # -- teclado ------------------------------------------------------------

    def on_key(self, code: int) -> None:
        """Una tecla que NO es de junta (finura, M, X, P, O), o una de junta
        que llega sin suelta. Codigos como ord(MAYUSCULA), los de `Qt.Key_*`.

        Las teclas de junta de la ventana van por `presionar`/`soltar`, con
        suelta; esta rama de `KEYMAP` -- trabar hasta la X -- era la del visor
        pasivo, que no avisaba la suelta, y queda para quien llame sin ella.
        """
        if code in KEYMAP:
            idx, sign = KEYMAP[code]
            if self.step_mode:
                self.nudge(idx, sign)
            else:
                self.held[idx] = sign
        elif code in KEYS_LEVEL:
            self.level = KEYS_LEVEL[code]
        elif code == KEY_STEP_MODE:
            self.step_mode = not self.step_mode
            # Entrar en modo paso con una junta trabada la dejaria andando sin
            # tecla que la frene en ese modo.
            self.held.clear()
        elif code == KEY_STOP:
            self.stop()
        elif code == KEY_GHOST:
            self.show_ghost = not self.show_ghost
        elif code == KEY_HOME:
            self.home()

    # -- objetivo -----------------------------------------------------------

    @property
    def jog_rad_s(self) -> float:
        return NIVELES[self.level][0]

    @property
    def step_deg(self) -> float:
        return NIVELES[self.level][1]

    def set_target(self, idx: int, value_rad: float) -> None:
        """Objetivo absoluto de una junta (rad), recortado a `ctrlrange`.

        Recorta contra `actuator_ctrlrange` y no contra +-algo simetrico: los
        rangos de este brazo son asimetricos (rot +-2.79, link1 0..1.57, link2
        -1.6055..1.04), asi que un paso simetrico desde cero se sale del rango
        en link1 en el primer tick.
        """
        lo, hi = self.ctrl_range[idx]
        self.target[idx] = float(np.clip(value_rad, lo, hi))

    def nudge(self, idx: int, sign: float) -> None:
        """Un paso de `step_deg` grados sobre el objetivo, y nada mas."""
        self.set_target(idx, self.target[idx] + sign * np.deg2rad(self.step_deg))

    def stop(self) -> None:
        """Frena DONDE ESTA LA CONSIGNA, no donde iba el objetivo.

        Soltar las teclas solo no alcanza: si habia un angulo escrito lejos,
        la rampa seguiria hacia el. Por eso el objetivo se pisa con `ctrl`.
        """
        self.held.clear()
        self.target[:] = self.ctrl

    def home(self) -> None:
        """Vuelve al reposo, EN RAMPA. Antes era un escalon de consigna.

        Frena tambien: si no, vuelve al reposo y se va de nuevo sola en el
        mismo tick, que parece que la tecla no hizo nada.
        """
        self.held.clear()
        self.target[:] = self.q0

    def jog(self) -> None:
        """Un tick de mando: mueve el objetivo con las teclas activas, y la
        consigna hacia el objetivo a lo sumo SLEW_RAD_S.

        `held` NO se limpia aca: lo vacian `soltar` (al soltar la tecla o el
        boton), la ventana al perder el foco, KEY_STOP, o el tope de
        `ctrlrange`. Con el visor pasivo no habia suelta y la tecla quedaba
        trabada hasta la X; desde 2026-12-09 la ventana es de Qt y si la hay.
        """
        tick_s = 1.0 / RENDER_HZ
        for idx, sign in self.held.items():
            self.set_target(idx, self.target[idx] + sign * self.jog_rad_s * tick_s)
        self.ctrl[:] = slew_limit(self.ctrl, self.target, SLEW_RAD_S * tick_s)

    # -- un tick ------------------------------------------------------------

    def step(self, n_steps: int) -> tuple[Any, Any]:
        """Avanza `n_steps` de fisica, muestrea, filtra. -> (lectura, h(x_hat))."""
        self.updates = []
        for _ in range(n_steps):
            self.data.ctrl[:3] = self.ctrl
            mj.mj_step(self.model, self.data)
            self.t += self.dt

            reading = np.asarray(self.data.sensordata, dtype=np.float64).copy()
            if self.swap_pairs:
                for ra, rb in self.swap_pairs:
                    reading[ra], reading[rb] = (
                        np.array(reading[rb]), np.array(reading[ra]),
                    )
            self.sensor.poll(self.t, reading)

        # Drenar y filtrar UNA vez por tick, no una vez por paso de fisica.
        # Por paso, `advance_to_safe` corre 8 veces por tick y cada vez empuja
        # el filtro hasta `t - horizonte`, que es justo el instante de la
        # muestra que el sensor esta por liberar: el filtro le gana la carrera
        # a su propia medicion. El orden tambien importa -- primero ingerir
        # (cada `_apply` avanza hasta SU sello) y despues alcanzar el presente.
        self.fsr_medido = []
        for m in self.sensor.drain():
            if self.fila_fsr is not None:
                self.fsr_medido.append((float(m.timestamp), float(m.z[-1])))
                self.fsr_ultimo = float(m.z[-1])
            # El valor de vuelta NO se usa: ver `update_registrado`.
            self.runner.ingest(m)
        # `advance_to_safe`, no `advance_to(now)`: el sensor sella el instante
        # de MUESTRA y la entrega despues, asi que un filtro avanzado hasta
        # ahora esta adelante de lo que llega y lo descarta.
        self.runner.advance_to_safe(self.t)
        # El sello es el del PASO del filtro en que se aplico, que es el de la
        # muestra: `_apply` avanza hasta `round(sello/dt)` antes de corregir.
        self.actualizaciones_tick = [
            (paso, self.runner.t0 + paso * self.dt, z, y, nis)
            for paso, z, y, nis in self._aplicadas
        ]
        self._aplicadas.clear()
        for _, t_m, z, _, nis in self.actualizaciones_tick:
            self.nis.append(nis)
            self.applied += 1
            self.updates.append((t_m, z, nis))
        if self.geo is not None:
            self._contacto()

        y_plant = np.asarray(self.data.sensordata, dtype=np.float64)[self.imu_rows_plant]
        u0 = np.zeros(self.model_b.nu)
        y_est = h_dyn(self.ekf.x, u0, self.model_b, self.data_b)[self.imu_rows]
        return y_plant, y_est

    def _contacto(self) -> None:
        """Llena el estado de contacto del tick: fuerza y d de la planta, d del
        estimado y las correcciones que `EKFFSR` aplico.

        `d` sale del MISMO `ContactGeometry` que usa el filtro, para la verdad
        con la `qpos` de la planta en `x[:nv]`: mapa y planta comparten `nv` y
        orden de juntas. Una correccion se sella con su paso (`Contacto.paso`),
        no con el tick: el runner avanza hasta el paso de la muestra ANTES de
        corregir, asi que `t0 + paso * dt` es el instante en que ocurrio.
        """
        assert self.geo is not None
        nv = int(self.model_b.nv)
        x_planta = np.zeros(self.nx)
        x_planta[:nv] = np.asarray(self.data.qpos[:nv], dtype=np.float64)
        self.d_planta = self.geo.distance(x_planta)[0]
        self.d_est = self.geo.distance(self.ekf.x)[0]
        if self.fila_fsr is not None:
            self.fuerza_planta = float(self.data.sensordata[self.fila_fsr_planta])
        self.correcciones = []
        if isinstance(self.ekf, EKFFSR):
            for c in self.ekf.tomar_contactos():
                if c.innovacion is None:
                    continue          # OFF con el estimado afuera: no se toco nada
                t_c = self.runner.t0 + c.paso * self.dt
                self.correcciones.append((t_c, c.en_contacto, c.d_antes))
                self.n_on += c.en_contacto
                self.n_off += not c.en_contacto
                self.t_ultima = (t_c, c.en_contacto)

    @property
    def q_true(self) -> Any:
        return np.asarray(self.data.qpos[:3], dtype=np.float64)

    @property
    def q_est(self) -> Any:
        return np.asarray(self.ekf.x[:3], dtype=np.float64)

    def ghost_data(self) -> Any:
        """Pone x_hat en un MjData y corre mj_forward, para dibujar el fantasma."""
        self.data_b.qpos[: self.model_b.nv] = self.ekf.x[: self.model_b.nv]
        self.data_b.qvel[: self.model_b.nv] = self.ekf.x[self.model_b.nv : 2 * self.model_b.nv]
        if self.model_b.na:
            self.data_b.act[:] = self.ekf.x[2 * self.model_b.nv :]
        mj.mj_forward(self.model_b, self.data_b)
        return self.data_b


def _check_ghost_starts_on_the_arm(teleop: Teleop, tol: float = 1e-5) -> float:
    """Verifica que planta y fantasma arrancan en la MISMA pose. -> error en m.

    Medido en esta maquina: 8.1e-08 m. Las dos arrancan del mismo equilibrio
    servoado (`warmup_to_rest` bajo `q0`), asi que al abrir la ventana el
    fantasma tiene que estar exactamente encima del brazo y el error visible
    tiene que ser cero. Si esto se va, el estado inicial del filtro dejo de
    coincidir con el de la planta y todo lo que se vea despues arranca torcido.

    OJO con lo que NO prueba: compara POSES, no que cada geom dibuje su malla.
    Un `dataid` equivocado deja las poses intactas y igual rinde el brazo mal
    -- eso lo cubre `test_viz_live.py` contra `mjv_updateScene`.

    Se comparan BODIES emparejados por NOMBRE, no geoms por indice. Con
    `--prop box/stair` los geoms del prop se agregan al final y el indice
    alcanzaba; con `--prop fsr` no: ese modelo es una copia que mete
    `fsr_cyl`/`fsr_tip` ADENTRO de `act`, corre todos los ids de despues, y la
    comparacion por indice restaba geoms distintos (0.2 m de "error" con las
    poses identicas, 6e-8 m emparejando por nombre). Los bodies del fantasma
    existen todos en la planta con el mismo nombre; los que solo tiene la
    planta (el prop, el `fsr`) no tienen contraparte y se saltean.
    """
    db = teleop.ghost_data()
    mb, mp = teleop.model_b, teleop.model
    pares = [
        (mj.mj_name2id(mp, mj.mjtObj.mjOBJ_BODY, nombre), i)
        for i in range(1, int(mb.nbody))
        if (nombre := mj.mj_id2name(mb, mj.mjtObj.mjOBJ_BODY, i))
    ]
    faltan = [i for p, i in pares if p < 0]
    if faltan:
        raise SystemExit(f"bodies del fantasma sin par en la planta: {faltan}")
    ip, ib = (np.array(c) for c in zip(*pares, strict=True))
    err = float(np.abs(np.asarray(teleop.data.xpos)[ip] - np.asarray(db.xpos)[ib]).max())
    if err > tol:
        raise SystemExit(
            f"planta y fantasma arrancan en poses distintas: {err:.3e} m"
            f" > {tol:.1e}. El estado inicial del EKF dejo de coincidir"
            " con el de la planta."
        )
    return err


JOINT_NAMES = ("rot", "link1", "link2")


def _mode_text(teleop: Teleop) -> str:
    speed, step = NIVELES[teleop.level]
    modo = "paso a paso" if teleop.step_mode else "continuo"
    return (f"finura {teleop.level + 1}/{len(NIVELES)}: {speed:g} rad/s, "
            f"paso {step:g} grados  |  modo {modo} (M)")


def _texto_contacto(teleop: Any, umbral: float = FSR_UMBRAL_N, unidad: str = "N") -> str:
    """El estado del FSR para la esquina de la escena. Distancias en mm, < 0 adentro.

    `umbral` y `unidad` son los de la lectura: N en simulacion (el `<touch>`),
    mV sobre el reposo con el FSR real (`demo_teleop_real.py`)."""
    if teleop.fila_fsr is None:
        fsr = "FSR   sin lectura (--sin-fsr): nadie corrige"
    elif np.isnan(teleop.fsr_ultimo):
        fsr = "FSR   esperando la primera muestra"
    else:
        on = "ON " if teleop.fsr_ultimo > umbral else "OFF"
        fsr = f"FSR   {teleop.fsr_ultimo:5.1f} {unidad}  {on}  (umbral {umbral:g} {unidad})"
    return "\n".join([
        fsr,
        f"d planta    {1e3 * teleop.d_planta:+6.1f} mm",
        f"d estimado  {1e3 * teleop.d_est:+6.1f} mm",
        f"correcciones  ON {teleop.n_on}   OFF {teleop.n_off}",
    ])


def _pintar_cupula(scn: Any, teleop: Any) -> None:
    """Pinta la cupula del FANTASMA segun lo que hizo el FSR. Va despues de `draw_ghost`.

    El fantasma ya dibuja la cupula (el modelo ciego es el brazo con
    adaptador); esto le superpone una esfera apenas mas grande, de color:
    verde una correccion ON reciente, naranja una OFF que lo saco del solido
    (los dos durante `DESTELLO_S`), rojo si el estimado esta ADENTRO de un
    solido y nadie lo corrigio. Nada si esta afuera y quieto: el fantasma solo.
    Los colores son los de los marcadores de la ventana de contacto.
    """
    from erp.viz.live import CONTACT_OFF, CONTACT_ON

    g = mj.mj_name2id(teleop.model_b, mj.mjtObj.mjOBJ_GEOM, "fsr_tip")
    if g < 0 or scn.ngeom >= scn.maxgeom:
        return
    reciente = teleop.t_ultima is not None and teleop.t - teleop.t_ultima[0] < DESTELLO_S
    if reciente:
        assert teleop.t_ultima is not None
        rgb = np.array(CONTACT_ON if teleop.t_ultima[1] else CONTACT_OFF) / 255.0
        rgba = np.r_[rgb, 0.85]
    elif teleop.d_est < 0.0:
        rgba = np.array([0.90, 0.10, 0.10, 0.75])
    else:
        return
    db = teleop.data_b          # `ghost_data()` ya corrio mj_forward con x_hat
    r = 1.06 * float(teleop.model_b.geom_size[g][0])
    mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([r, 0.0, 0.0]), np.asarray(db.geom_xpos[g], dtype=np.float64),
                    np.asarray(db.geom_xmat[g], dtype=np.float64),
                    rgba.astype(np.float32))
    scn.ngeom += 1


def presionar(teleop: Any, j: int, sign: float) -> None:
    """Tecla o boton de junta APRETADO: un paso en modo paso a paso, si no la
    junta queda andando hasta `soltar`. Lo usan la ventana y el panel."""
    if teleop.step_mode:
        teleop.nudge(j, sign)
    else:
        teleop.held[j] = sign


def soltar(teleop: Any, j: int, sign: float) -> None:
    """Tecla o boton de junta SOLTADO. Frena solo si sigue siendo ESTA
    direccion: la tecla opuesta pudo haberla pisado mientras tanto, y soltar la
    vieja no debe frenar la nueva."""
    if teleop.held.get(j) == sign:
        del teleop.held[j]


def abrir_ventana(teleop: Any, *, titulo: str, plots: Any, panel: Any) -> Any:
    """La ventana unica (`ventana_teleop.VentanaTeleop`): escena, graficos y panel.

    La comparten las dos demos. `teleop` es un `Teleop` o un `TeleopReal`: de
    los dos se usan `model`/`data` (la PLANTA, lo que se dibuja solido),
    `held`, `step_mode`, `nudge` y `on_key`. Las teclas de junta van por
    `presionar`/`soltar` -- se mueven mientras se mantienen --, y el resto por
    `teleop.on_key`, con los mismos codigos de siempre: los `Qt.Key_*` de letras
    y digitos son su ASCII en mayuscula, igual que los de GLFW.
    """
    from ventana_teleop import VentanaTeleop, Vista3D

    vista = Vista3D(teleop.model, teleop.data)
    ventana = VentanaTeleop(
        vista,
        titulo=titulo,
        keymap=KEYMAP,
        otras=(KEY_STEP_MODE, KEY_STOP, KEY_HOME, KEY_GHOST),
        digitos=tuple(KEYS_LEVEL),
        presionar=lambda j, s: presionar(teleop, j, s),
        soltar=lambda j, s: soltar(teleop, j, s),
        soltar_todo=teleop.held.clear,
        on_key=teleop.on_key,
        graficos=() if plots is None else plots.windows,
        panel=panel,
    )
    ventana.resize(1600, 950)
    ventana.showMaximized()
    return ventana


def build_panel(teleop: Teleop) -> Any:
    """El panel de control fino: una fila por junta, en GRADOS.

    Nacio por lo que el visor pasivo no podia dar: `key_callback` solo avisaba
    la tecla apretada, asi que en el visor las teclas quedaban trabadas, y Qt
    si entrega la suelta. Desde que todo vive en una ventana de Qt
    (`ventana_teleop.py`) el teclado es de la ventana entera y ya no del
    panel; el panel queda para los botones -/+ (la junta se mueve MIENTRAS se
    mantienen) y para escribir un angulo exacto.

    Devuelve el widget SIN mostrar: lo acopla `abrir_ventana`.

    Por fila: boton -, slider (0.1 grado de resolucion), caja numerica en
    grados, boton +, y la lectura objetivo / consigna / planta / estimado. El
    slider y la caja fijan el OBJETIVO; la consigna va hacia el en rampa
    (SLEW_RAD_S), asi que un angulo escrito lejos no es un escalon.

    Vive en el script y no en `erp.viz`: subclasea Qt, y `erp.viz.live`
    evita eso a proposito por mypy estricto (ver su docstring). Los scripts no
    pasan por mypy.

    Solo toca `teleop.target`, `teleop.held`, `level` y `step_mode` -- NUNCA
    `qpos`, que rompe la igualdad del tendon (345 m/s^2 en `link2_acc_x`), y
    nunca el EKF, que sigue sin ver la consigna.
    """
    from pyqtgraph.Qt import QtCore, QtWidgets

    Qt = QtCore.Qt

    class Panel(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("control fino -- consigna de la planta")
            self._syncing = False
            lay = QtWidgets.QVBoxLayout(self)

            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("finura"))
            self.level_box = QtWidgets.QComboBox()
            for i, (speed, step) in enumerate(NIVELES):
                self.level_box.addItem(f"{i + 1}: {speed:g} rad/s, paso {step:g} grados")
            self.level_box.currentIndexChanged.connect(self._on_level)
            top.addWidget(self.level_box)
            self.step_box = QtWidgets.QCheckBox("paso a paso (M)")
            self.step_box.toggled.connect(self._on_step_mode)
            top.addWidget(self.step_box)
            top.addStretch(1)
            lay.addLayout(top)

            grid = QtWidgets.QGridLayout()
            self.sliders: list[Any] = []
            self.spins: list[Any] = []
            self.readouts: list[Any] = []
            for j, name in enumerate(JOINT_NAMES):
                lo, hi = np.rad2deg(teleop.ctrl_range[j])
                minus = QtWidgets.QPushButton("-")
                plus = QtWidgets.QPushButton("+")
                slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
                slider.setRange(int(np.ceil(lo * 10)), int(np.floor(hi * 10)))
                slider.setMinimumWidth(260)
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(float(lo), float(hi))
                spin.setDecimals(1)
                spin.setSingleStep(0.1)
                spin.setSuffix(" grados")
                spin.setKeyboardTracking(False)   # aplica al Enter, no por digito
                readout = QtWidgets.QLabel()
                readout.setMinimumWidth(330)
                # Sin foco de teclado salvo la caja: asi las letras llegan al
                # panel y no las traga un boton o el slider.
                for w in (minus, plus, slider):
                    w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                minus.pressed.connect(lambda j=j: self._press(j, -1.0))
                minus.released.connect(lambda j=j: self._release(j, -1.0))
                plus.pressed.connect(lambda j=j: self._press(j, +1.0))
                plus.released.connect(lambda j=j: self._release(j, +1.0))
                slider.valueChanged.connect(lambda v, j=j: self._set_deg(j, v / 10.0))
                spin.valueChanged.connect(lambda v, j=j: self._set_deg(j, v))
                spin.editingFinished.connect(self.setFocus)

                grid.addWidget(QtWidgets.QLabel(f"<b>{name}</b>"), j, 0)
                grid.addWidget(minus, j, 1)
                grid.addWidget(slider, j, 2)
                grid.addWidget(spin, j, 3)
                grid.addWidget(plus, j, 4)
                grid.addWidget(readout, j, 5)
                self.sliders.append(slider)
                self.spins.append(spin)
                self.readouts.append(readout)
            lay.addLayout(grid)

            bottom = QtWidgets.QHBoxLayout()
            for text, fn in (("reposo (O)", teleop.home), ("frenar (X)", teleop.stop)):
                b = QtWidgets.QPushButton(text)
                b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                b.clicked.connect(fn)
                bottom.addWidget(b)
            bottom.addStretch(1)
            lay.addLayout(bottom)
            lay.addWidget(QtWidgets.QLabel(
                "En toda la ventana: Q/A, E/D, U/J mueven MIENTRAS se mantienen. "
                "1..5 finura, M paso a paso, X frenar, O reposo, P fantasma, ESC salir."
            ))
            self.refresh()

        # -- entrada ------------------------------------------------------

        def _press(self, j: int, sign: float) -> None:
            presionar(teleop, j, sign)

        def _release(self, j: int, sign: float) -> None:
            soltar(teleop, j, sign)

        def _set_deg(self, j: int, deg: float) -> None:
            if self._syncing:
                return
            teleop.held.pop(j, None)
            teleop.set_target(j, float(np.deg2rad(deg)))

        def _on_level(self, i: int) -> None:
            if not self._syncing:
                teleop.level = int(i)

        def _on_step_mode(self, on: bool) -> None:
            if not self._syncing and bool(on) != teleop.step_mode:
                teleop.on_key(KEY_STEP_MODE)

        # El teclado NO esta aca: es de la ventana entera
        # (`VentanaTeleop.eventFilter`), incluida la suelta y el freno al
        # perder el foco que antes hacian `keyReleaseEvent` y `focusOutEvent`.

        # -- salida -------------------------------------------------------

        def refresh(self) -> None:
            """Lecturas y controles al dia con `teleop`. Una vez por tick.

            No pisa un control que el usuario esta usando: slider agarrado o
            caja con foco. `_syncing` evita que escribir el control dispare su
            propia senal y la tome como una orden."""
            self._syncing = True
            try:
                if self.level_box.currentIndex() != teleop.level:
                    self.level_box.setCurrentIndex(teleop.level)
                if self.step_box.isChecked() != teleop.step_mode:
                    self.step_box.setChecked(teleop.step_mode)
                q_p = np.rad2deg(teleop.q_true)
                q_e = np.rad2deg(teleop.q_est)
                for j in range(len(JOINT_NAMES)):
                    tgt = float(np.rad2deg(teleop.target[j]))
                    if not self.sliders[j].isSliderDown():
                        self.sliders[j].setValue(round(tgt * 10))
                    if not self.spins[j].hasFocus():
                        self.spins[j].setValue(tgt)
                    self.readouts[j].setText(
                        f"objetivo {tgt:7.1f}  consigna "
                        f"{np.rad2deg(teleop.ctrl[j]):7.1f}  planta {q_p[j]:7.1f}  "
                        f"estimado {q_e[j]:7.1f}"
                    )
            finally:
                self._syncing = False

    return Panel()


def run(teleop: Teleop, with_plots: bool, with_panel: bool = True,
        registro: Any = None, guion: Any = None) -> None:
    """El lazo. Qt es el dueno del loop principal, y todo vive en UNA ventana.

    Escena 3D, graficos y panel en `abrir_ventana` (ver `ventana_teleop.py`).
    La escena se dibuja fuera de pantalla en cada tick, despues de la fisica:
    ya no hay un visor con su propio hilo que sincronizar.

    `registro`: un `registro_teleop.Registro`, que graba cada tick.
    `guion`: (ticks, 3) consignas grabadas, en rad. Con guion el teclado NO
    mueve las juntas -- la consigna de cada tick sale de la sesion grabada -- y
    la ventana se cierra al terminarlo. Es `--reproducir` con ventana.
    """
    import time
    import traceback

    from pyqtgraph.Qt import QtCore, QtWidgets

    from erp.viz.ghost import draw_ghost

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    plots = None
    if with_plots:
        from erp.viz.live import LivePlots

        # Tres ventanas: aceleracion de link1 (x, y, z), de link2, y las juntas
        # de la planta con un color cada una sobre el NIS. Un grafico por
        # variable -- en uno compartido las curvas no se distinguian. Los ejes
        # y son FIJOS (ver `erp.viz.live`): con autoescala el ruido de 0.05
        # m/s^2 en reposo llena el grafico y parece que el brazo tiembla.
        # Una cuarta ventana con mapa de solidos: fuerza del FSR sobre la
        # distancia con signo de la cupula, verdad contra estimado, con cada
        # correccion de contacto marcada. Tambien con `--sin-fsr`: ahi es donde
        # se ve el estimado adentro del solido sin que nadie lo saque.
        plots = LivePlots(
            links=["link1", "link2"],
            joint_labels=["rot", "link1", "link2"],
            nis_target=float(teleop.imu_rows.size),
            title=f"EKF ciego vs planta (degrade = {teleop.degrade})",
            contact=None if teleop.geo is None else (FSR_UMBRAL_N, teleop.pen_on),
            show=False,
        )

    panel = build_panel(teleop) if with_panel else None

    n_steps = max(1, round((1.0 / RENDER_HZ) / teleop.dt))
    acc = teleop.acc_cols
    state: dict[str, Any] = {"frame": 0}
    err0 = _check_ghost_starts_on_the_arm(teleop)
    print(f"fantasma sobre la planta al arrancar: {err0:.1e} m de separacion")
    print(AYUDA)

    ventana = abrir_ventana(
        teleop, titulo=f"teleop -- EKF ciego vs planta (degrade = {teleop.degrade})",
        plots=plots, panel=panel,
    )
    vista = ventana.vista

    def fantasma(scn: Any) -> None:
        # Sobre la escena de la PLANTA, ya armada por `update_scene`: `append`.
        if teleop.show_ghost:
            draw_ghost(scn, teleop.model_b, teleop.ghost_data(), append=True)
            if teleop.geo is not None:
                _pintar_cupula(scn, teleop)

    def tick() -> None:
        # Qt NO deja subir una excepcion del tick: la imprime y sigue con el
        # proximo. Por eso se anota aca, con su traceback, antes de soltarla.
        t_ini = time.perf_counter()
        try:
            _tick()
        except Exception:
            if registro is not None:
                registro.error(traceback.format_exc())
            raise
        if registro is not None and not ventana.cerrada:
            registro.tick(teleop, 1e3 * (time.perf_counter() - t_ini))

    def _tick() -> None:
        if ventana.cerrada:
            app.quit()
            return
        if guion is None:
            teleop.jog()
        elif state["frame"] < len(guion):
            # La consigna GRABADA, bit a bit. `target` la acompana solo para
            # que el panel muestre donde va; no entra en la fisica.
            teleop.ctrl[:] = guion[state["frame"]]
            teleop.target[:] = teleop.ctrl
        else:
            print(f"fin del guion: {len(guion)} ticks reproducidos")
            ventana.close()
            return
        y_plant, y_est = teleop.step(n_steps)

        # La finura y el modo, sobre la escena: sin esto no hay forma de
        # saber en cual se esta. Con mapa se suma el texto del contacto,
        # que cambia cada tick: va con el redibujo de los graficos.
        vista.textos["abajo_izq"] = _mode_text(teleop)
        if teleop.geo is not None and state["frame"] % max(1, round(RENDER_HZ / PLOT_HZ)) == 0:
            vista.textos["arriba_der"] = _texto_contacto(teleop)
        vista.render(fantasma)
        if panel is not None:
            panel.refresh()

        if plots is not None:
            plots.push_plant(teleop.t, y_plant[acc], teleop.q_true)
            plots.push_estimate(teleop.t, y_est[acc], teleop.q_est)
            # Sellada en el instante de MUESTRA, no en el de llegada: el
            # marcador cae ~5 ms antes del tick que lo aplico, donde
            # corresponde.
            for t_m, z, nis in teleop.updates:
                plots.push_measurement(t_m, z[acc])
                plots.push_nis(t_m, nis)
            if plots.contact is not None:
                plots.contact.push_state(teleop.t, teleop.fuerza_planta,
                                         teleop.d_planta, teleop.d_est)
                for t_m, f in teleop.fsr_medido:
                    plots.contact.push_measurement(t_m, f)
                for t_c, on, d in teleop.correcciones:
                    plots.contact.push_correction(t_c, on, d)
        # El contador corre con o sin graficos: tambien marca el ritmo del
        # texto de contacto sobre la escena.
        state["frame"] += 1
        if plots is not None and state["frame"] % max(1, round(RENDER_HZ / PLOT_HZ)) == 0:
            plots.redraw()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(int(1000.0 / RENDER_HZ))
    app.exec() if hasattr(app, "exec") else app.exec_()
    timer.stop()

    # Los graficos y el panel estan ADENTRO de la ventana: cerrarla los cierra.
    if not ventana.cerrada:
        ventana.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--degrade", choices=DEGRADATIONS, default="none",
                    help="rompe la corrida a proposito, para que la demo pueda fallar")
    ap.add_argument("--no-plots", action="store_true", help="sin los graficos en vivo")
    ap.add_argument("--no-panel", action="store_true", help="sin el panel de control fino")
    ap.add_argument("--prop", choices=tuple(PROP_MODELS), default="none",
                    help="objeto del entorno contra el cual chocar. UNO POR VEZ:"
                         " son archivos distintos, no banderas acumulables")
    ap.add_argument("--sin-fsr", action="store_true",
                    help=f"con --prop {'/'.join(FSR_PROPS)}: el filtro tiene el mapa pero"
                         " NO recibe el FSR. La falsificacion: el estimado entra al"
                         " solido y nadie lo saca")
    ap.add_argument("--no-guardar", action="store_true",
                    help="no grabar la sesion (por defecto se graba en"
                         " data/sessions/teleop-sim/<fecha>/, ver registro_teleop.py)")
    ap.add_argument("--reproducir", type=Path, default=None, metavar="DIR",
                    help="rehace una sesion grabada con sus mismas consignas; degrade,"
                         " prop y FSR salen de su meta.json")
    ap.add_argument("--sin-ventana", action="store_true",
                    help="con --reproducir: sin ventana, y compara el estimado tick a"
                         " tick contra el grabado")
    args = ap.parse_args(argv)
    if args.sin_ventana and args.reproducir is None:
        ap.error("--sin-ventana solo tiene sentido con --reproducir")

    guion = None
    if args.reproducir is not None:
        from registro_teleop import cargar

        meta, grabado = cargar(args.reproducir)
        for k in ("degrade", "prop", "sin_fsr"):
            setattr(args, k, meta["args"][k])
        _avisar_diferencias(meta)
        guion = grabado["ctrl"]
        print(f"reproduciendo {args.reproducir}: {len(guion)} ticks, degrade = {args.degrade},"
              f" prop = {args.prop}{', sin FSR' if args.sin_fsr else ''}")

    con_fsr = args.prop in FSR_PROPS
    if args.sin_fsr and not con_fsr:
        ap.error(f"--sin-fsr solo tiene sentido con --prop {' / '.join(FSR_PROPS)}")
    teleop = _construir(args.degrade, args.prop, args.sin_fsr)

    if args.reproducir is not None and args.sin_ventana:
        return _reproducir_sin_ventana(teleop, grabado)

    registro = None
    if guion is None and not args.no_guardar:
        from registro_teleop import Registro

        registro = Registro(
            repo_root(), teleop,
            args={"degrade": args.degrade, "prop": args.prop, "sin_fsr": args.sin_fsr},
            constantes=_constantes(teleop),
            argv=sys.argv if argv is None else ["demo_teleop.py", *argv],
        )
        print(f"grabando la sesion en {registro.dir}")
    motivo = "ventana cerrada"
    try:
        run(teleop, with_plots=not args.no_plots, with_panel=not args.no_panel,
            registro=registro, guion=guion)
    except BaseException as e:
        motivo = f"excepcion: {e!r}"
        raise
    finally:
        if registro is not None:
            print(f"sesion guardada en {registro.cerrar(teleop, motivo)}")
    _resumen(teleop, args)
    return 0


def _constantes(teleop: Teleop) -> dict[str, Any]:
    """Todo lo que cambia la corrida y no es una consigna. Va a `meta.json`."""
    return {
        "dt": teleop.dt,
        "pasos_por_tick": max(1, round((1.0 / RENDER_HZ) / teleop.dt)),
        **_constantes_sin_teleop(),
        "semilla_sensor": 0,
    }


def _avisar_diferencias(meta: dict[str, Any]) -> None:
    """Avisa ANTES de reproducir si las constantes o el codigo ya no son los de
    la sesion. No frena: reproducir con un arreglo puesto es justo lo que se
    quiere, y entonces el estimado DEBE divergir de lo grabado."""
    viejas = meta["constantes"]
    for k, v in _constantes_sin_teleop().items():
        if k not in viejas:
            print(f"  OJO: {k} = {v} ahora; la sesion es anterior a esa constante")
        elif viejas[k] != v:
            print(f"  OJO: {k} = {v} ahora, {viejas[k]} en la sesion")
    git = meta.get("git", {})
    from registro_teleop import _git

    hoy = _git(repo_root())
    if git.get("commit") != hoy.get("commit") or git.get("diff_sha256") != hoy.get("diff_sha256"):
        print(f"  OJO: el codigo no es el de la sesion (commit {str(git.get('commit'))[:7]}"
              f" -> {str(hoy.get('commit'))[:7]}, o el diff sin commitear cambio)."
              " Una divergencia puede ser eso.")


def _constantes_sin_teleop() -> dict[str, Any]:
    return {
        "RENDER_HZ": RENDER_HZ, "IMU_RATE_HZ": IMU_RATE_HZ, "IMU_LATENCY_S": IMU_LATENCY_S,
        "SIG_ALPHA": SIG_ALPHA, "SIG_ACT_BLIND": SIG_ACT_BLIND, "SIG_CM": SIG_CM,
        "WARMUP_STEPS": WARMUP_STEPS, "SLEW_RAD_S": SLEW_RAD_S, "PEN_ON_M": PEN_ON_M,
        "FSR_UMBRAL_N": FSR_UMBRAL_N, "SIG_FSR_N": SIG_FSR_N,
        "LIMITES_FILTRO": LIMITES_FILTRO,
    }


def _reproducir_sin_ventana(teleop: Teleop, grabado: dict[str, Any]) -> int:
    """Rehace la sesion sin ventana y compara el estimado tick a tick.

    Bit a bit, sin tolerancia: con el mismo codigo la corrida es determinista,
    asi que CUALQUIER diferencia es un cambio de codigo o de constantes, o un
    lazo que dejo de ser determinista -- las tres cosas que hay que saber.
    -> 0 si reprodujo exacto, 1 si no.
    """
    n_steps = max(1, round((1.0 / RENDER_HZ) / teleop.dt))
    ctrl, x_grab, apl_grab = grabado["ctrl"], grabado["x"], grabado["aplicadas"]
    primera: int | None = None
    peor = 0.0
    for k, c in enumerate(ctrl):
        teleop.ctrl[:] = c
        teleop.target[:] = c
        teleop.step(n_steps)
        dx = float(np.abs(np.asarray(teleop.ekf.x) - x_grab[k]).max())
        peor = max(peor, dx)
        if primera is None and (dx > 0.0 or teleop.applied != apl_grab[k]):
            primera = k
            print(f"  primera diferencia en el tick {k} (t = {teleop.t:.3f} s):"
                  f" max |dx| = {dx:.3e}, aplicadas {teleop.applied} vs {apl_grab[k]}")
    print(f"{len(ctrl)} ticks, {teleop.runner.steps} predicts, {teleop.applied} actualizaciones,"
          f" {teleop.runner.discarded} descartadas")
    if primera is None:
        print("REPRODUCIDA EXACTA: el estimado es bit a bit el grabado en todos los ticks.")
        return 0
    print(f"NO reproduce: max |x - x_grabado| = {peor:.3e} en toda la sesion.")
    return 1


def _construir(degrade: str, prop: str, sin_fsr: bool) -> Teleop:
    """El `Teleop` de una combinacion de banderas. Lo usan la sesion en vivo y
    `--reproducir`, para que las dos elijan los modelos de la MISMA forma."""
    con_fsr = prop in FSR_PROPS
    # La PLANTA lleva el prop; el FILTRO corre siempre sin el (piso apagado
    # por `blind_variant`, sin props). Las rutas se eligen aca y no adentro de
    # `Teleop`, para que el unico lugar del script donde se decide que modelo
    # se carga sea este.
    #
    # Con FSR, el filtro corre sobre el brazo CON adaptador y no sobre el
    # pelado: es el unico que tiene la fila `fsr_force` (la 15), el adaptador
    # no tiene masa y `test_plant.py` verifica que la dinamica es identica. El
    # MAPA de solidos para el contacto es la planta misma -- es el unico modelo
    # que sabe donde estan el piso y las escaleras -- y entra solo como
    # medicion, nunca en la dinamica.
    plant_xml = resolve_repo_path(*PROP_MODELS[prop].parts)
    blind_xml = resolve_repo_path(*(PROP_MODELS["fsr"] if con_fsr else XML_RELATIVE).parts)
    if prop != "none":
        print(f"prop: {prop} ({PROP_MODELS[prop].name})."
              " El filtro NO lo tiene en su dinamica.")
    if con_fsr:
        print("FSR: " + ("NO se le da al filtro (--sin-fsr)." if sin_fsr else
                         f"entra al EKFFSR como ON/OFF, umbral {FSR_UMBRAL_N:g} N."))
    # SIN topes de junta en el modelo del filtro (2026-12-14): el reposo de
    # link1 es su tope inferior, y el `F` a traves de ese borde hizo perder al
    # filtro en la sesion 20261214-133721. Ver `blind_variant(joint_limits=)`.
    return Teleop(plant_xml, degrade, blind_xml=blind_xml,
                  geometria_xml=plant_xml if con_fsr else None,
                  pen_on=PEN_ON_M, fsr=con_fsr and not sin_fsr,
                  limites_filtro=LIMITES_FILTRO)


def _resumen(teleop: Teleop, args: argparse.Namespace) -> None:
    """Lo que la demo imprime al salir."""
    con_fsr = args.prop in FSR_PROPS
    print(f"\n=== teleop (degrade = {args.degrade}, prop = {args.prop}"
          f"{', sin FSR' if args.sin_fsr else ''}) ===")
    print(f"{teleop.runner.steps} predicts, {teleop.applied} actualizaciones aplicadas, "
          f"{teleop.runner.discarded} descartadas")
    if con_fsr:
        print(f"contacto: {teleop.n_on} correcciones ON, {teleop.n_off} OFF")
    if teleop.nis:
        rep = consistency_report(np.asarray(teleop.nis), nz=int(teleop.imu_rows.size),
                                 warmup_fraction=0.5)
        print(rep.summary())
    else:
        print("sin actualizaciones: no se movio nada o se cerro muy rapido")
    print(
        "\nQue significa: el sensor virtual saca su ruido de la MISMA R que se le\n"
        "da al filtro y la planta ES el modelo, asi que esto verifica la plomeria\n"
        "(sellos de tiempo, filas, ejes, lazo), no la calidad del estimador. Sobre\n"
        "el brazo real el mismo filtro da NIS mediana 29 contra el objetivo 12.\n"
        "Para ver la demo fallar: --degrade swap | overconfident."
    )
    if args.prop != "none":
        print(
            "\nCon un prop cargado hay UNA salvedad sobre lo de arriba: el prop esta\n"
            "en la PLANTA y no en el modelo del filtro. Mientras no lo toques la NIS\n"
            "se lee igual que siempre; en el momento del golpe salta, porque el\n"
            "filtro no tiene con que explicar la fuerza de contacto. Ese salto es\n"
            "DINAMICA NO MODELADA, y es lo unico de esta demo que no es plomeria."
        )


if __name__ == "__main__":
    raise SystemExit(main())

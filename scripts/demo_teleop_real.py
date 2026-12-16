"""Teleop del MyPalletizer260 REAL: manejas el brazo y ves al EKF ciego seguirlo.

    python scripts/demo_teleop_real.py                              # ensayo: sin hardware
    python scripts/demo_teleop_real.py --imu real                   # solo las IMUs (COM7)
    python scripts/demo_teleop_real.py --arm real --arm-port COM6 --imu real
    python scripts/demo_teleop_real.py ... --plant-delay            # planta atrasada 0.395 s
    python scripts/demo_teleop_real.py --prop fsr                   # + el FSR (ensayo: el <touch>)
    python scripts/demo_teleop_real.py --prop fsr --imu real        # + el FSR real (FSR.v_mv)
    python scripts/demo_teleop_real.py --prop fsr_escaleras ...     # mapa con las escaleras reales
    python scripts/demo_teleop_real.py --prop fsr --sin-fsr ...     # falsificacion: mapa sin FSR
    python scripts/demo_teleop_real.py ... --trayectoria barrido --prop fsr  # T0, sin contacto
    python scripts/demo_teleop_real.py ... --prop fsr_escaleras \
        --trayectoria data/processed/plan_escaleras.csv --repeticiones 3      # banco T1, escaleras

ES EL HERMANO DE `demo_teleop.py`, con la misma estructura -- un objeto de
sesion, un tick de Qt a 60 Hz y UNA ventana (`demo_teleop.abrir_ventana`,
`ventana_teleop.py`) con la escena 3D y el fantasma, `LivePlots` y el panel de
control -- y otras fuentes para cada senal:

  planta     el modelo de planta SIN editar, integrado en tiempo real bajo la
             CONSIGNA que se le manda al brazo. Es un MODELO DE LA CONSIGNA, no
             la verdad: en hardware no hay verdad. Con `--plant-delay` la
             consigna le llega atrasada `arm_lag_s` (0.395 s, medido).
  medido     las IMUs reales (Teensy, `SerialIMUSensor`), decodificadas al marco
             del sitio y con el sesgo de reposo restado: exactamente lo que
             recibe el filtro. TODAS las muestras, no solo las aplicadas.
  estimado   el EKF ciego del notebook (celdas 18-19), en vivo. El fantasma.

SIN `--plant-delay` EL FANTASMA VA ~0.4 s ATRAS DE LA PLANTA durante el
movimiento, aunque el filtro ande perfecto: es el atraso de transporte del
brazo (cola de consignas del firmware, sin `set_fresh_mode`). No es un error del
filtro. Con `--plant-delay` los dos deberian superponerse cuando el filtro sigue.

EL FILTRO ES EL DEL NOTEBOOK, no el de `demo_teleop.py`, que difiere en dos
cosas: aca `P0` es el de la celda 18 (1/5/0.5 grados) y el reposo se calienta en
el modelo de PLANTA. `Q`, `R`, las sigmas y el cableado son los mismos que en
`make_golden_run.py`; el cableado sale de `config/estimation.yaml`. El sesgo se
estima como en la celda 19 (`rest_bias` con `expected_rest = h(x_rest)`), pero
en vivo, de ~1 s quieto despues del homing, y se resta a cada `z` -- la misma
aritmetica que `z - imu_bias` de la celda 19. `apply_calibration` NO se usa:
ademas del sesgo instalaria la `R` de reposo, 3-8x mas angosta que la nominal,
que P6 midio y rechazo.

EL FSR (`--prop fsr`, `fsr_escaleras`), como en `demo_teleop.py`: el filtro pasa
a ser `EKFFSR` sobre el brazo CON adaptador (el unico modelo con la fila
`fsr_force`, la 15), el MAPA de solidos es el XML del prop, y la lectura del FSR
viaja como una fila mas de la MISMA `Measurement` que las IMUs; `EKFFSR.update`
la desvia a `update_contacto(lectura > umbral)`. Se suman la ventana de contacto,
la cupula pintada del fantasma y el estado en la esquina de la escena. Lo que
cambia con la fuente:

  --imu sim    la fila es el `<touch>` de la planta, en N, umbral 1 N y ruido
               0.2 N: exactamente lo de `demo_teleop.py`.
  --imu real   la fila es `FSR.v_mv`, el voltaje del divisor del FSR402 que el
               firmware ErisMPUFSR manda EN LA MISMA LINEA que las IMUs (arranca
               transmitiendo `IMU_0 IMU_1 FSR`). Va en mV, NO en N: en el brazo
               no hay calibracion de fuerza, y la del banco (`FSR402_SILICONE`)
               es de otro registrador con otro piso de reposo. Al nivel de
               reposo, medido en la misma ventana que el sesgo de las IMUs, se
               lo resta como un sesgo mas, asi que lo que ve el filtro es "mV
               sobre el reposo" y el umbral (`--fsr-umbral-mv`, 50 por defecto)
               esta en esas unidades. 50 mV no esta medido en el brazo: cae
               entre el ruido del ADC (12 bits, 0.8 mV por cuenta, 16 lecturas
               promediadas) y el primer valor que el FSR del banco da al
               dispararse (128 mV sobre el reposo; `FSR402_SILICONE`).
               Un firmware que no manda `FSR.v_mv` hace que TODAS las lineas se
               rechacen y la espera de la IMU aborta.

En los dos modos la PLANTA es el modelo de la consigna con el adaptador y el
prop: su `d` va a la ventana como "command model". Con `--imu real` su fuerza no
se grafica (NaN): son N de un modelo contra mV de un sensor, y en hardware no
hay verdad. La dinamica del filtro sigue SIN contacto; el piso y las escaleras
entran solo como medicion ON/OFF.

NI `ctrlrange` NI LA ENVOLVENTE SABEN DEL PISO. Con el adaptador montado la
cupula llega por debajo del piso, y con el brazo real eso es un servo empujando
contra la mesa. En reposo la cupula esta a 186 mm del piso (130 mm de las
escaleras con `fsr_escaleras`), medido en el modelo; para tocar, bajar a finura
baja.

ES LA PRIMERA VEZ QUE ESTE FILTRO CORRE EN VIVO SOBRE HARDWARE. El notebook lo
corrio fuera de linea (celda 19) o en vivo contra `DryRunArm` + `SimSensor`
(celda 21). Sobre datos reales dio NIS mediana 29 contra el objetivo 12; en
vivo, con sellos de LLEGADA (el firmware no manda tiempo), esperalo peor.

SEGURIDAD -- lo que hace el script y lo que NO:

  - Por defecto NO toca hardware: `--arm dry` (`DryRunArm` con el atraso medido)
    y `--imu sim` (`LiveSimSensor` sobre la planta). El brazo real pide
    `--arm real --arm-port COMx` Y escribir `si` en la consola.
  - Antes de moverse: homing a [0, 0, 0] a velocidad 30, como el notebook, y
    la LLEGADA se verifica leyendo los angulos (2 grados por junta, 3 lecturas
    seguidas; si no, aborta). `sync_send_angles` solo no alcanza: en pymycobot
    4.0.7 puede volver antes de que el brazo arranque y devuelve 1 siempre.
    El estado inicial del filtro supone esa pose. Segunda red: si el brazo
    todavia se mueve en la ventana de reposo, el giroscopo invalida el sesgo
    y tambien aborta.
  - Las teclas mueven un OBJETIVO; la consigna va hacia el a lo sumo `--slew`
    (0.5 rad/s por defecto, ~29 grados/s, contra 120 grados/s de spec) y las
    velocidades de jog tambien se recortan a ese tope. Cada consigna se recorta
    a `ctrlrange` del XML, que se verifica al arrancar que cae DENTRO de los
    limites de la API, y despues a la ENVOLVENTE J3(J2) medida
    (`data/processed/j2j3_envelope.csv`): con J2 alto, J3 no llega a 60 grados.
    pymycobot no revisa NADA. `send` de cada brazo corre `check_setpoint` y
    levanta si algo se escapa. Con el brazo real la envolvente es obligatoria y
    tiene que tener dos grabaciones por lado; si no, no arranca.
  - A lo sumo 25 Hz de consignas (el techo medido; lo que sobra se encola en el
    firmware y ese es el atraso), solo si la consigna cambio, sin rafagas de
    recuperacion. Antes de cada envio una ultima guarda de rango y de paso.
  - Las teclas de junta y los botones -/+ mueven SOLO mientras se mantienen;
    al soltar, al pasar a otra aplicacion o con X, frena. Nada queda trabado.
    Hasta 2026-12-09 eso valia solo en el panel: el visor pasivo de MuJoCo no
    avisaba la suelta, y con el brazo real sus teclas daban un paso fijo. Desde
    entonces todo es una ventana de Qt, que si la avisa (`ventana_teleop.py`).
  - Frenar (X), cerrar la ventana, ESC, Ctrl-C o una IMU muerta dejan de mandar
    consignas. Los servos NO se liberan al salir: `release_all_servos` dejaria
    caer el brazo con la gravedad. El brazo se queda en la ultima consigna.
  - El freno tarda lo que la cola del firmware: ~0.4 s. **El freno de
    emergencia es el interruptor de alimentacion, no este script.** Que hace
    `mc.stop()` en el firmware del 260 no esta verificado, y nada depende de el.
  - El EKF NUNCA alimenta una consigna: el filtro solo se dibuja. Un estimado
    que diverge no puede mover el brazo. Y sigue ciego a `u` por construccion.

LA PRIMERA VEZ, en este orden y con la mano en el interruptor:
  1. `--imu real` solo (brazo desconectado o en ensayo): ~20 Hz, sesgo valido,
     `descartadas` en 0, NIS finita.
  2. `--arm real --imu real`: una junta, finura 5 en pasos, despues mantener
     en el panel a finura baja.

CADA SESION SE GUARDA en `data/sessions/<fecha>/` (nunca en `data/raw/` ni
`data/processed/`, donde vive el golden), creada al ARRANCAR: el CSV CRUDO de la
IMU -- con el bloque de reposo en tiempos negativos --, `commands.npz` con cada
consigna mandada y `summary.txt`, al salir; y desde 2026-12-14 el REGISTRO de
`registro_teleop_real.py`, tick a tick y robusto a una caida: el estado del
filtro, cada actualizacion y cada lectura del FSR, cada consigna con lo que
tardo `send`, y la POSE LEIDA del brazo (`get_angles` en un hilo, `--lectura-hz`,
`--sin-lectura`), que es la referencia del banco. Con eso
`analizar_sesion_real.py` rehace la sesion bit a bit y la compara con y sin FSR.
Crudo, para poder re-decodificarlo si cambia la config. `--guardar` guarda
tambien un ensayo sin hardware. `data/sessions/` esta en `.gitignore`: una
sesion que valga se promueve a mano.

TRAYECTORIAS DE BANCO (`--trayectoria`): un plan repetible en lugar de las
teclas -- `barrido` (T0, `sine_sweep`, lejos de todo solido: el control sin
contacto) o un CSV `t,j1..j4` en grados API como `plan_escaleras.csv`. Se
revisa antes de pedir 'si' (home, cajas, envolvente, `ctrlrange`, distancia
minima en el modelo), se reproduce mas lento si hace falta para no pasar
`RITMO_MARGEN` del tope de la consigna, y pasa por la MISMA rampa y guardas que
las teclas. X o home lo abortan; al terminar (`COLA_S` despues) la ventana se
cierra sola.

EL LAZO NO TIENE TESTS: necesita pantalla y hardware. Lo que si se verifico sin
hardware esta anotado en `docs/demo_teleop.md`. Los scripts no pasan por CI:
correr `ruff` a mano.

Castellano, como sus hermanos en `scripts/`. Reusa de `demo_teleop.py` el mapa
de teclas, los niveles de finura, el panel, la ventana unica y el chequeo del
fantasma -- importados, no copiados.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import signal
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import demo_teleop as base
import mujoco as mj
import numpy as np

from erp.analysis import consistency_report
from erp.calibration import rest_bias
from erp.core.types import Measurement
from erp.estimators import EKF, EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import ImuConfig, build_decoder, load_config
from erp.io.log import MeasurementLog
from erp.io.paths import repo_root, resolve_repo_path
from erp.robot import ArmInterface, CoupledLimit, DryRunArm, JointMap, MyPalletizerArm
from erp.robot.palletizer import ENVELOPE_RELATIVE, palletizer_joint_map
from erp.sensors import IMUDecoder, LiveSimSensor, SerialIMUSensor
from erp.sensors.clock import ArrivalClock
from erp.sensors.mujoco import make_R, rows_of
from erp.sim.dynamics import MujocoContactGeometry, MujocoDynamics
from erp.sim.mujoco import h_dyn, make_Q, state_dim
from erp.sim.plant import blind_variant, load_model, warmup_to_rest
from erp.trajectory import sine_sweep, slew_limit

# -- el filtro: notebook celda 18, identico a make_golden_run.py -------------
SIG_ALPHA = 12.0        # rad/s^2 (1 sigma) por paso: DWNA a dt = 2 ms
SIG_ACT_BLIND = 5e-3    # rad por paso: random walk de la activacion
SIG_CM = 1e-4           # rad por paso a lo largo del modo comun
# Huber por canal en cada update (`EKF.huber`): un canal a mas de 3 desvios de
# su propia S entra con la R inflada hasta 3. Sin esto, un pico del gyro fuera
# del plano (-1.54 rad/s, 300 sigmas) corrio link1 20 grados de un update y el
# filtro no volvio (`20261214-163650`; rehecho: 7.85 -> 2.74 deg RMS). Ver el
# docstring de `EKF`.
HUBER_K = 3.0
# Que lee el acelerometro del filtro (`MujocoDynamics(acelerometro=)`):
# "gravedad" = sin el qacc instantaneo de `mj_forward`. Con "completo" el filtro
# se quedaba en un punto fijo equivocado: en `20261215-184753`, quieto en J2
# 14.76 / J3 -0.08 grados, el estimado se sento en 10.8 / -3.9 con NIS ~7; el
# contacto del FSR lo acercaba y al soltar volvia solo. Rehecho: J2/J3 RMS 3.13 /
# 3.38 -> 2.14 / 1.14 grados (con la rotacion de montaje, 0.90 / 0.70). Ver
# `erp.sim.mujoco.observe_gravedad_with_jacobian`. Las sesiones de antes no lo
# graban y se rehacen con "completo".
ACC_MODELO = "gravedad"
P0_DIAG = np.array(
    [np.deg2rad(1.0) ** 2] * 4 + [np.deg2rad(5.0) ** 2] * 4 + [np.deg2rad(0.5) ** 2] * 3
)
REST_GYRO_MAX = 0.05    # rad/s: la norma de giro por encima de la cual "no estaba quieto"

# -- el brazo: notebook celdas 7, 12, 14 y 15 ---------------------------------
# El mapa del brazo es el del paquete (`erp.robot.palletizer`, desde
# 2026-12-14); antes era una de cuatro copias a mano. Aca sin la envolvente:
# `cargar_envolvente` se la agrega, con los avisos de la demo. Igual
# `MyPalletizerArm` la aplica siempre, se la pasen o no.
JMAP = palletizer_joint_map(envelope=None)
# La envolvente J3(J2) medida a mano (notebooks/Palletizer.ipynb, registro en
# docs/j2j3_envelope_handoff.md). La caja de arriba deja J3 hasta 60 grados con
# cualquier J2; el tope real cae a ~14 grados en J2 = 91.
STREAM_RATE_HZ = 25.0   # techo medido de send (+ get_angles) en un puerto
STREAM_SPEED = 100      # escala de firmware 1..100, NO grados/s; la del notebook
HOMING_SPEED = 30
# Llegada a home, verificada leyendo angulos: 2 grados por junta, 3 lecturas
# seguidas cada 0.2 s. 20 s alcanzan para cruzar el rango entero a velocidad 30
# (el notebook no lo midio; la cota es generosa a proposito).
HOME_TOL_DEG = 2.0
HOME_STABLE_READS = 3
HOME_POLL_S = 0.2
HOME_TIMEOUT_S = 20.0
IMU_WAIT_S = 15.0
SETTLE_S = 0.5          # despues del homing, antes de la ventana de reposo
REST_WINDOW_S = 1.0     # ~100 muestras a 100 Hz; el offline usa 0.4 s porque no tiene mas
MIN_REST_SAMPLES = 10
# Ventanas de reposo seguidas hasta que una este quieta, con este tope en s.
# Por que REINTENTAR y no alargar la ventana: despues de que `get_angles` da el
# homing por estable, los servos siguen corrigiendo 2-3 s. En 20261214-171028
# (100 Hz), entre -3.0 y -1.0 s antes de t0, hubo cuatro correcciones reales,
# no picos de una muestra: rampas de 50-200 ms en el eje z, a 0.076, 0.080,
# 0.25 (solo IMU_1, es J3) y 0.084 rad/s (las dos IMUs, es J1). El ultimo
# segundo quedo en 0.0078. A 20 Hz se veia 1 de cada 5 muestras y casi nunca
# caian adentro; a 100 Hz caen, y la ventana unica fallaba seguido. Una
# ventana mas LARGA falla MAS (mas tiempo para atrapar una correccion); la
# guarda de 0.05 tiene razon en rechazarlas, asi que se espera a que paren.
REST_TIMEOUT_S = 10.0

# Tope de la consigna. 0.5 rad/s elegido para las primeras sesiones; el sim usa
# 1.0. Mas de 1.0 no se acepta con el brazo real.
SLEW_RAD_S = 0.5
SLEW_MAX_REAL = 1.0
MAX_PLANT_STEPS = 20    # por tick: una traba de la UI no se convierte en espiral
SIM_IMU_LATENCY_S = 0.005
# Rango fijo del giroscopo. Medido con el ensayo al tope de 0.5 rad/s: ver
# `docs/demo_teleop.md`. El acelerometro usa el +-20 del demo simulado.
GYRO_RANGE = (-1.5, 1.5)
LINKS = ("link1", "link2")
KINDS = ("acc", "gyro")

# -- el FSR (`--prop fsr`, `fsr_escaleras`) -----------------------------------
# Los props que este script acepta: el brazo pelado o el adaptador del FSR, con
# o sin las escaleras REALES medidas. No la caja ni la escalera inventada de
# `demo_teleop.py`: con el brazo real son solidos que no existen, y el mapa le
# diria al filtro que la cupula toca algo que no esta.
PROPS = ("none", *base.FSR_PROPS)
# La clave del firmware ErisMPUFSR: el voltaje del divisor del FSR402, mV
# (3V3 -- FSR -- pin 14 -- 10 kOhm -- GND; ~0 sin fuerza, sube al apretar).
FSR_KEY = "FSR.v_mv"
# Umbral ON del FSR REAL, mV SOBRE EL NIVEL DE REPOSO. NO medido en el brazo:
# entre el ruido del ADC (0.8 mV por cuenta, 16 lecturas promediadas) y los
# 128 mV sobre el reposo con que el FSR del banco se dispara (`FSR402_SILICONE`,
# primera entrada de su tabla). Con el banco ese salto es de golpe, asi que
# cualquier umbral en ese hueco da el mismo instante de ON.
FSR_UMBRAL_MV = 50.0
# Desvio de la fila del FSR real en `R`, mV. `EKFFSR` la saca de `R` antes de
# `EKF.update` y solo usa el cruce del umbral: este valor no entra a ninguna
# cuenta, existe porque `Measurement` lleva una `R` por fila.
SIG_FSR_MV = 5.0
# Eje fijo de la ventana de contacto con el FSR real, mV. El banco (celda de
# 1 kg) aplana cerca de 1.3-1.5 V sobre el reposo a ~10 N; el ADC llega a 3.3 V.
FSR_RANGO_MV = (-100.0, 2500.0)

# -- trayectorias de banco (`--trayectoria`) ----------------------------------
# El plan se reproduce mas lento si hace falta, para que su junta mas rapida vaya
# a lo sumo a esta fraccion del tope de la consigna: con el plan justo en el
# tope, la interpolacion y el tick irregular lo harian recortar de a ratos.
RITMO_MARGEN = 0.9
ESPERA_INICIO_S = 2.0   # en home, despues de abrir la ventana, antes del primer pase
PAUSA_PASES_S = 1.5     # en home entre dos pases
COLA_S = 2.0            # registrando despues del ultimo punto: el brazo llega ~0.4 s tarde
# T0, el barrido SIN contacto (`--trayectoria barrido`): `sine_sweep`, un ciclo
# por junta, 0 -> 2A -> 0. Pico de velocidad A*2*pi/T = 0.33 rad/s en rot. La
# cupula queda lejos de todo solido; `revisar_trayectoria` lo mide y aborta si no.
BARRIDO_AMP_DEG = (30.0, 10.0, 10.0)
BARRIDO_PERIODO_S = 10.0
BARRIDO_D_MIN_M = 0.03

# -- lectura del brazo (`LectorBrazo`, en registro_teleop_real.py) ------------
# `get_angles` en un hilo, a una fraccion entera de la tasa de consignas y a
# mitad de camino entre dos envios: 25 / 2 = 12.5 Hz por defecto.
LECTURA_HZ = 12.5

# -- montaje de las IMUs (`scripts/calibrar_montaje_imu.py`) ------------------
# La rotacion de cada chip respecto del sitio del modelo, ajustada una vez sobre
# poses quietas de sesiones grabadas. Va COMPUESTA con el mapa de ejes del
# config, solo con la IMU real. Sin el archivo, identidad y un aviso: el sesgo
# de reposo se come la inclinacion en home y nada mas, y el estimado se corre
# con la pose (ver `erp.calibration.mounting`).
MONTAJE_RELATIVE = Path("data/processed/imu_montaje.json")
# Inclinacion que el reposo puede dejar DESPUES de la rotacion, contra la pose
# leida del brazo, grados. Mas que esto: el archivo no describe a estas IMUs (se
# re-montaron?). 2 y no 1: el ajuste mismo deja hasta 0.24 m/s^2 (~1.4 grados)
# en link1, y en 20261215-193031 el reposo dio 1.35 / 0.46 con el montaje al dia.
# Un montaje viejo se ve como 4.8 / 6 grados.
MONTAJE_AVISO_DEG = 2.0


def cargar_montaje(imu_kind: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """-> ({link: R (3, 3)}, lo que va a `meta.json`). Vacio con la IMU simulada.

    `R` lleva un vector del marco del chip (con el mapa de ejes del config ya
    aplicado) al del sitio: `v_sitio = R @ v`. Vale para acelerometro y giroscopo
    del mismo chip.
    """
    if imu_kind != "real":
        return {}, None
    ruta = repo_root() / MONTAJE_RELATIVE
    if not ruta.is_file():
        print(f"AVISO: no hay {MONTAJE_RELATIVE.as_posix()}: IMUs sin rotacion de montaje."
              " El estimado se corre ~4 grados con la pose (scripts/calibrar_montaje_imu.py).")
        return {}, {"archivo": None}
    crudo = ruta.read_bytes()
    datos = json.loads(crudo.decode("utf-8"))
    R = {link: np.asarray(v["R"], dtype=np.float64) for link, v in datos["links"].items()}
    for link, M in R.items():
        if M.shape != (3, 3) or not np.allclose(M @ M.T, np.eye(3), atol=1e-9) \
                or not np.isclose(np.linalg.det(M), 1.0):
            raise SystemExit(f"{MONTAJE_RELATIVE.as_posix()}: R de {link} no es una rotacion")
    info = {"archivo": MONTAJE_RELATIVE.as_posix(),
            "sha256": hashlib.sha256(crudo).hexdigest(),
            "R": {link: M.tolist() for link, M in R.items()}}
    angulos = ", ".join(f"{k} {v['angulo_deg']:.2f} deg" for k, v in datos["links"].items())
    print(f"montaje de las IMUs: {angulos} ({MONTAJE_RELATIVE.as_posix()})")
    return R, info


def mapas_con_montaje(axis_maps: dict[str, Any], montaje: dict[str, Any]) -> dict[str, Any]:
    """`axis_maps` del config con la rotacion de montaje de cada link delante."""
    out = dict(axis_maps)
    for sensor, M in axis_maps.items():
        link = sensor.rsplit("_", 1)[0]
        if link in montaje:
            out[sensor] = montaje[link] @ np.asarray(M, dtype=np.float64)
    return out


def decoder_con_fsr(imu: ImuConfig, montaje: dict[str, Any] | None = None) -> IMUDecoder:
    """El decodificador del config MAS la fila del FSR, al final.

    `fsr_force` es el nombre del `<touch>` en el modelo con adaptador, asi que
    `rows_of(modelo, *layout)` da las 12 filas de las IMUs y despues la 15, en
    el mismo orden que `z`. El mapa de ejes de la fila es la identidad (un solo
    canal). Las IMUs quedan igual que en `build_decoder`: mismas claves, mismo
    cableado, mismas matrices -- el config sigue siendo la definicion --, con la
    rotacion de `montaje` (`cargar_montaje`) delante si la hay.
    """
    return IMUDecoder(
        (*imu.keys, FSR_KEY),
        {**imu.layout, "fsr_force": (FSR_KEY,)},
        {**mapas_con_montaje(dict(imu.axis_maps), montaje or {}), "fsr_force": np.eye(1)},
    )


def decoder_imu(imu: ImuConfig, montaje: dict[str, Any] | None = None) -> IMUDecoder:
    """`build_decoder` con la rotacion de `montaje` delante (sin FSR)."""
    if not montaje:
        return build_decoder(imu)
    return IMUDecoder(imu.keys, imu.layout, mapas_con_montaje(dict(imu.axis_maps), montaje))


class _FnClock:
    """Un `Clock` sobre una funcion de tiempo. `FilterRunner` solo lee `now`."""

    def __init__(self, fn: Callable[[], float]) -> None:
        self._fn = fn

    def now(self) -> float:
        return float(self._fn())

    def sleep_until(self, t: float) -> None:
        """No se usa: el lazo lo marca el QTimer, no el runner."""


# -- el filtro de una sesion: el lazo en vivo y el rehecho lo arman IGUAL ------


@dataclasses.dataclass
class Filtro:
    """El filtro de una sesion y los modelos que lo sostienen.

    Lo arman con la MISMA funcion (`construir_filtro`) el lazo en vivo y
    `analizar_sesion_real.py` al rehacer una sesion grabada: dos copias de esta
    aritmetica derivarian, y el rehecho dejaria de probar algo sobre el vivo.

    Distancias en m, filas en indices de `sensordata` del modelo ciego.
    """

    model: Any          # PLANTA: el brazo (con adaptador y prop si hay)
    data: Any           # su MjData, dejado en el equilibrio de reposo
    model_b: Any        # el modelo CIEGO del filtro
    data_b: Any
    dt: float           # s, paso de fisica
    nx: int
    imu_rows: Any       # las 12 filas de las IMUs
    imu_rows_plant: Any
    R: Any              # (12, 12): el bloque de las IMUs
    fila_fsr: int | None
    fila_fsr_planta: int
    sensor_rows: Any    # imu_rows, y la fila del FSR AL FINAL si el FSR entra
    sensor_R: Any
    x_rest: Any         # estado inicial: el reposo calentado en la planta
    h_rest: Any         # h(x_rest) en las filas de las IMUs
    geo: MujocoContactGeometry | None
    ekf: EKF
    pen_on: float       # m; 0 sin mapa
    umbral: float       # umbral ON, en las unidades de la fila del FSR
    unidad: str         # "N" (FSR virtual) o "mV" (FSR real)
    horizon: float      # s, buffer_horizon redondeado a pasos enteros


def cargar_mapa(plant_xml: Path, desplazar_m: float = 0.0) -> tuple[Any, Any]:
    """El MAPA de solidos: el XML de la planta, con su propio MjData.

    `desplazar_m` sube (o baja, negativo) en z TODO cuerpo fijo que lleve un
    solido (`conaffinity & 2`): el piso y las escaleras juntos. Es la perilla
    del rehecho para probar "la mesa no esta donde el modelo cree" sin tocar
    el XML. Se mueve `body_pos` del cuerpo, no `geom_pos`: un cuerpo girado
    sobre z llevaria un `geom_pos` desplazado en otra direccion. Falla si un
    solido cuelga directo de `<worldbody>` (cuerpo 0, que no se puede mover):
    hoy ninguno lo hace (ver la nota del piso en CLAUDE.md).
    """
    mapa, mapa_data = load_model(plant_xml)
    if desplazar_m != 0.0:
        cuerpos = {int(mapa.geom_bodyid[g]) for g in range(int(mapa.ngeom))
                   if int(mapa.geom_conaffinity[g]) & 2}
        if 0 in cuerpos:
            raise SystemExit("un solido del mapa cuelga de <worldbody>: no se puede desplazar")
        moviles = [b for b in cuerpos if int(mapa.body_weldid[b]) != 0]
        if moviles:
            raise SystemExit(f"cuerpos con solidos que no son fijos: {moviles}")
        for b in sorted(cuerpos):
            mapa.body_pos[b, 2] += float(desplazar_m)
    return mapa, mapa_data


def construir_filtro(
    cfg: Any,
    *,
    prop: str,
    fsr: bool,
    imu_kind: str,
    fsr_umbral_mv: float = FSR_UMBRAL_MV,
    umbral: float | None = None,
    pen_on: float | None = None,
    desplazar_mapa_m: float = 0.0,
    horizonte_s: float | None = None,
    huber: float | None = HUBER_K,
    acelerometro: str = ACC_MODELO,
) -> Filtro:
    """Modelos, filas, `R`, reposo y el EKF (o `EKFFSR`) de una sesion.

    `prop`: uno de `PROPS`. Con uno del FSR, la planta y el mapa son ese XML y
    el filtro corre sobre el brazo con adaptador. `fsr`: la lectura del FSR
    entra a `EKFFSR.update`; con un prop del FSR y `fsr=False` el filtro tiene
    mapa pero nadie le da el FSR (`--sin-fsr`): `fila_fsr` es None, la medicion
    no lleva esa fila y `update` es exactamente el de `EKF`. `imu_kind` fija la
    unidad de la fila: "sim" = N del `<touch>`, "real" = mV de `FSR.v_mv`.

    `umbral` (en la unidad de la fila, pisa a `fsr_umbral_mv` y al 1 N del
    ensayo), `pen_on` (m) y `desplazar_mapa_m` son perillas del rehecho; el lazo
    en vivo usa los valores por defecto.

    `horizonte_s` (`buffer_horizon`, redondeado a pasos enteros): None elige
    por la IMU. "sim": el de `config/estimation.yaml` (50 ms), porque
    `LiveSimSensor` sella el instante de la muestra y la entrega 5 ms despues.
    "real": UN paso (2 ms). `SerialIMUSensor` sella la LLEGADA
    (`ArrivalClock(0.0)`), asi que ninguna muestra llega despues de su sello y
    el horizonte solo atrasaba el estimado. Medido 2026-12-14 rehaciendo
    `20261214-161250`: el estimado, como se ve, iba 300 ms detras del brazo con
    50 ms de horizonte y 252.5 ms con 2 ms, con 0 descartadas, NIS mediana
    13.64 contra 13.68 y error 2.95 deg contra 3.34 deg. El rehecho pasa el de
    la sesion (`meta.json`), asi que las sesiones viejas siguen bit a bit.

    `huber`: `EKF.huber` (None = el update sin robustecer). El rehecho pasa el
    de la sesion: las de antes del 2026-12-14 no lo tienen y se rehacen sin el.

    `acelerometro`: `MujocoDynamics(acelerometro=)`, "gravedad" o "completo"
    (ver `ACC_MODELO`). El rehecho pasa el de la sesion; las de antes del
    2026-12-15 no lo graban y eran "completo".
    """
    if prop not in PROPS:
        raise ValueError(f"prop debe ser uno de {PROPS}, no {prop!r}")
    if fsr and prop not in base.FSR_PROPS:
        raise ValueError(f"fsr=True necesita un prop con FSR {base.FSR_PROPS}")
    if imu_kind not in ("sim", "real"):
        raise ValueError(f"imu debe ser 'sim' o 'real', no {imu_kind!r}")
    con_mapa = prop in base.FSR_PROPS
    # La PLANTA lleva el adaptador y el prop; el FILTRO, el brazo con
    # adaptador (sin masa: `test_plant.py` verifica que la dinamica es la
    # del pelado) solo porque es el unico con la fila `fsr_force`. Sin prop,
    # los dos son el brazo pelado, como siempre. Mismo criterio que
    # `demo_teleop.main`, con sus mismas rutas.
    plant_xml = resolve_repo_path(*base.PROP_MODELS[prop].parts)
    blind_xml = resolve_repo_path(
        *(base.PROP_MODELS["fsr"] if con_mapa else base.XML_RELATIVE).parts
    )
    model, data = load_model(plant_xml)
    # Sin topes de junta en el modelo del FILTRO, como `demo_teleop`
    # (`base.LIMITES_FILTRO`, ver `blind_variant(joint_limits=)`). El brazo
    # real descansa en el mismo reposo, link1 = 0 = su tope inferior. Las
    # consignas siguen limitadas por `JointMap.check_setpoint`.
    model_b, data_b = blind_variant(blind_xml, joint_limits=base.LIMITES_FILTRO)
    dt = float(model.opt.timestep)
    nx = state_dim(model_b)

    imu_rows = rows_of(model_b, *cfg.imu.layout)
    imu_rows_plant = rows_of(model, *cfg.imu.layout)
    R_full = make_R(model_b, cfg.imu.sig_acc, cfg.imu.sig_gyro)
    R = R_full[np.ix_(imu_rows, imu_rows)]

    # EL FSR ES UNA FILA MAS DE LA MISMA MUESTRA, al final: las 12 de las
    # IMUs quedan en las posiciones 0-11 de `z`, asi que `plot_cols` y los
    # indices del sesgo siguen valiendo. La fila tiene que ser la misma en
    # la planta y en el filtro: `LiveSimSensor` lee `sensordata` de la
    # PLANTA con indices del FILTRO.
    unidad = "N" if imu_kind == "sim" else "mV"
    if umbral is None:
        umbral = base.FSR_UMBRAL_N if imu_kind == "sim" else float(fsr_umbral_mv)
    fila_fsr: int | None = None
    fila_fsr_planta = -1
    sensor_rows, sensor_R = imu_rows, R
    if fsr:
        fila_b, fila_p = rows_of(model_b, "fsr_force"), rows_of(model, "fsr_force")
        if not np.array_equal(fila_b, fila_p):
            raise SystemExit(f"fsr_force es la fila {fila_b} en el filtro y {fila_p} en la planta")
        fila_fsr = int(fila_b[0])
        fila_fsr_planta = int(fila_p[0])
        sensor_rows = np.r_[imu_rows, fila_fsr]
        n = imu_rows.size
        sensor_R = np.zeros((n + 1, n + 1))
        sensor_R[:n, :n] = R
        sig = base.SIG_FSR_N if imu_kind == "sim" else SIG_FSR_MV
        sensor_R[n, n] = sig**2

    # Reposo en [0, 0, 0], calentado en el modelo de PLANTA (celda 18). Deja
    # tambien a `data` en ese equilibrio: la planta arranca ahi.
    q0 = np.zeros(3)
    x_rest = np.r_[warmup_to_rest(model, data, q0), q0]
    Q = make_Q(model_b, SIG_ALPHA, SIG_ACT_BLIND, SIG_CM)
    dyn = MujocoDynamics(model_b, data_b, acelerometro=acelerometro)
    # El reposo esperado con la MISMA h del filtro: el sesgo se mide contra lo
    # que el filtro va a predecir. Con "completo" es exactamente `h_dyn`.
    h_rest = (h_dyn(x_rest, np.zeros(model_b.nu), model_b, data_b)
              if acelerometro == "completo"
              else dyn.observe(x_rest, np.zeros(model_b.nu))[0])[imu_rows]
    # El MAPA de solidos: el XML del prop, cargado aparte con su MjData. La
    # dinamica del filtro sigue sin contacto; el contacto entra solo como
    # medicion ON/OFF. `umbral_n` es el umbral EN LAS UNIDADES DE LA FILA:
    # `EKFFSR` solo compara `z[fila] > umbral_n`, y con el FSR real va en mV.
    geo: MujocoContactGeometry | None = None
    pen = 0.0
    if con_mapa:
        pen = base.PEN_ON_M if pen_on is None else float(pen_on)
        mapa, mapa_data = cargar_mapa(plant_xml, desplazar_mapa_m)
        geo = MujocoContactGeometry(mapa, mapa_data, nx=nx)
        ekf: EKF = EKFFSR(x_rest.copy(), np.diag(P0_DIAG), Q, R_full, dyn, geo,
                          pen_on=pen, fila_fsr=fila_fsr, umbral_n=umbral)
    else:
        ekf = EKF(x_rest.copy(), np.diag(P0_DIAG), Q, R_full, dyn)
    ekf.huber = huber
    if horizonte_s is not None:
        H = float(horizonte_s)
    elif imu_kind == "real":
        H = dt
    else:
        H = float(cfg.time.buffer_horizon_s)
    # Entero de pasos de 2 ms: con un horizonte en un empate de redondeo la
    # mitad de las muestras se descarta (demo_teleop, 41 de 58). El epsilon
    # evita que 0.050/0.002 = 25.000...04 se vuelva 26 pasos.
    horizon = float(np.ceil(H / dt - 1e-9) * dt)
    return Filtro(
        model=model, data=data, model_b=model_b, data_b=data_b, dt=dt, nx=nx,
        imu_rows=imu_rows, imu_rows_plant=imu_rows_plant, R=R,
        fila_fsr=fila_fsr, fila_fsr_planta=fila_fsr_planta,
        sensor_rows=sensor_rows, sensor_R=sensor_R, x_rest=x_rest, h_rest=h_rest,
        geo=geo, ekf=ekf, pen_on=pen, umbral=umbral, unidad=unidad, horizon=horizon,
    )


Aplicada = tuple[int, Any, Any, float]
"""Una actualizacion aplicada: (paso del filtro, z[filas], innovacion, NIS)."""


def envolver_update(ekf: EKF, pasos: Callable[[], int]) -> list[Aplicada]:
    """Anota CADA actualizacion que el filtro aplica. -> la lista; el llamador la vacia.

    `FilterRunner.ingest` devuelve solo la ULTIMA de las que libera en una
    llamada, y hasta 2026-12-14 este script contaba eso: `aplicadas` y el NIS
    perdian las demas (en `demo_teleop.py` eran 47 de 576, 8%). El runner
    llama a `ekf.update` una vez por medicion aplicada, asi que envolverlo ve
    todas. `pasos` da los predicts del runner en ese momento: el runner avanza
    hasta el paso de la muestra ANTES de corregir, asi que es el de la muestra.
    El rehecho de `analizar_sesion_real.py` usa la misma envoltura.
    """
    aplicadas: list[Aplicada] = []
    original = ekf.update

    def update_registrado(z: Any, rows: Any, R: Any = None) -> tuple[Any, float]:
        y, nis = original(z, rows, R)
        filas = np.asarray(rows, dtype=np.intp)
        aplicadas.append((int(pasos()), np.asarray(z, dtype=np.float64)[filas].copy(),
                          np.asarray(y, dtype=np.float64).copy(), float(nis)))
        return y, nis

    ekf.update = update_registrado  # type: ignore[method-assign]
    return aplicadas


def qpos_de_juntas(q: Any, c_tendon: float) -> Any:
    """(N, 3) juntas [rot, link1, link2] en rad -> (N, 4) qpos con `act`.

    `act` no se comanda ni se lee: lo fija la igualdad del paralelogramo,
    link1 + link2 + act = c. `c_tendon` se toma del REPOSO calentado de la
    planta (`x_rest[1] + x_rest[2] + x_rest[3]`), no del `polycoef` del XML:
    la igualdad es blanda y bajo gravedad asienta un poco corrida, y la
    distancia de la cupula tiene que salir de la pose que el modelo realmente
    tiene.
    """
    qa = np.atleast_2d(np.asarray(q, dtype=np.float64))
    return np.column_stack([qa, c_tendon - qa[:, 1] - qa[:, 2]])


@dataclasses.dataclass(frozen=True)
class Trayectoria:
    """Un plan de consignas para el banco. `t` es tiempo del PLAN (s, desde 0);
    en el reloj se recorre a `ritmo` (0.5 = el doble de lento). `q` (N, 3) en
    rad del modelo."""

    nombre: str
    t: Any
    q: Any
    ritmo: float
    repeticiones: int
    sha256: str | None

    @property
    def duracion(self) -> float:
        """Duracion del plan, s de PLAN (en el reloj: `duracion / ritmo`)."""
        return float(self.t[-1])

    def muestra(self, t_plan: float) -> Any:
        return np.array([np.interp(t_plan, self.t, self.q[:, k]) for k in range(3)])


def cargar_trayectoria(arg: str, jmap: JointMap, slew_rad_s: float,
                       repeticiones: int) -> Trayectoria:
    """`barrido` (T0, sin contacto) o un CSV `t,j1,j2,j3,j4` en grados de la API.

    El formato es el de `data/processed/plan_escaleras.csv`. Revisa ANTES de
    pedir 'si': el primer punto en home (HOME_TOL_DEG), cada punto por
    `check_setpoint` (cajas de la API y envolvente J3(J2)), y con repeticiones
    que el plan termine donde empieza. Fija el ritmo para que la junta mas
    rapida vaya a `RITMO_MARGEN` del tope de la consigna.
    """
    if repeticiones < 1:
        raise SystemExit(f"--repeticiones tiene que ser >= 1, es {repeticiones}")
    if arg == "barrido":
        t, q, _ = sine_sweep(np.asarray(BARRIDO_AMP_DEG), BARRIDO_PERIODO_S,
                             1.0 / STREAM_RATE_HZ)
        nombre, sha = "barrido", None
    else:
        path = Path(arg)
        if not path.exists():
            path = repo_root() / arg
        if not path.exists():
            raise SystemExit(f"no existe la trayectoria {arg}")
        raw = path.read_bytes()
        cabeza = raw.decode("utf-8").splitlines()[0].replace(" ", "")
        if not cabeza.startswith("t,j1,j2,j3"):
            raise SystemExit(f"{path.name}: la cabecera es {cabeza!r}, se espera t,j1,j2,j3,j4")
        a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        t = a[:, 0] - a[0, 0]
        q = jmap.to_model_rad(a[:, 1:5] if a.shape[1] >= 5 else
                              np.column_stack([a[:, 1:4], np.zeros(len(a))]))
        nombre, sha = str(path), hashlib.sha256(raw).hexdigest()
    if len(t) < 2 or np.any(np.diff(t) <= 0.0):
        raise SystemExit(f"{nombre}: los tiempos tienen que crecer estrictamente")
    api = jmap.to_api_deg(q)[:, :3]
    home = jmap.to_api_deg(np.zeros(3))[0, :3]
    if np.max(np.abs(api[0] - home)) > HOME_TOL_DEG:
        raise SystemExit(f"{nombre}: arranca en {np.round(api[0], 2).tolist()} grados, no en"
                         f" home (tolerancia {HOME_TOL_DEG}): el lazo arranca en home.")
    if repeticiones > 1 and np.max(np.abs(api[-1] - api[0])) > HOME_TOL_DEG:
        raise SystemExit(f"{nombre}: termina en {np.round(api[-1], 2).tolist()} grados, lejos"
                         " de donde empieza; no se puede repetir.")
    for i, qi in enumerate(q):
        try:
            jmap.check_setpoint(qi)
        except ValueError as e:
            raise SystemExit(f"{nombre}: el punto {i} (t = {t[i]:.2f} s) no pasa: {e}") from e
    v_pico = float(np.max(np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]))
    ritmo = min(1.0, RITMO_MARGEN * slew_rad_s / v_pico) if v_pico > 0 else 1.0
    return Trayectoria(nombre=nombre, t=t, q=q, ritmo=ritmo, repeticiones=int(repeticiones),
                       sha256=sha)


def revisar_trayectoria(tray: Trayectoria, prop: str) -> float:
    """Cada punto dentro de `ctrlrange` (si no, el lazo lo recortaria callado),
    y la distancia minima cupula-solido del plan, m (NaN sin mapa).

    Sin prop del FSR no hay cupula ni mapa; ahi `ctrlrange` es lo unico. Con el
    barrido (T0) una distancia menor que `BARRIDO_D_MIN_M` aborta: el control
    sin contacto no puede rozar nada.
    """
    plant_xml = resolve_repo_path(*base.PROP_MODELS[prop].parts)
    model, data = load_model(plant_xml)
    rng = np.asarray(model.actuator_ctrlrange[:3], dtype=np.float64)
    fuera = (tray.q < rng[:, 0] - 1e-9) | (tray.q > rng[:, 1] + 1e-9)
    if fuera.any():
        i = int(np.flatnonzero(fuera.any(axis=1))[0])
        raise SystemExit(f"{tray.nombre}: el punto {i} sale de ctrlrange del XML")
    if prop not in base.FSR_PROPS:
        return float("nan")
    q0 = np.zeros(3)
    x_rest = warmup_to_rest(model, data, q0)
    nv = int(model.nv)
    c = float(x_rest[1] + x_rest[2] + x_rest[3])
    mapa, mapa_data = load_model(plant_xml)
    geo = MujocoContactGeometry(mapa, mapa_data, nx=2 * nv)
    qpos = qpos_de_juntas(tray.q, c)
    d = np.array([geo.distance(np.r_[qp, np.zeros(nv)])[0] for qp in qpos])
    d_min = float(d.min())
    if tray.nombre == "barrido" and d_min < BARRIDO_D_MIN_M:
        raise SystemExit(f"el barrido pasa a {d_min * 1e3:.1f} mm de un solido (minimo"
                         f" {BARRIDO_D_MIN_M * 1e3:.0f} mm): no es un control sin contacto")
    return d_min


def check_ctrlrange_inside_api(jmap: JointMap, ctrl_range: Any) -> None:
    """Falla si algun extremo de `ctrlrange` (rad) cae fuera de la API (grados).

    `ctrlrange` es la caja que recorta las teclas (la envolvente J3(J2) va
    despues), asi que tiene que caer dentro de la API. Hoy: rot +-159.9 dentro
    de +-162, link1 0..90 dentro de -2..90, link2 -91.99..59.6 dentro de
    -92..60 -- el piso de link2 esta a 0.01 grados del de la API a proposito.
    """
    for j, api_id in enumerate(jmap.api_ids):
        lo, hi = jmap.api_limits_deg[api_id]
        for v in ctrl_range[j]:
            deg = float(np.rad2deg(v) * jmap.signs[j] + jmap.offsets_deg[j])
            if not lo - 1e-9 <= deg <= hi + 1e-9:
                raise SystemExit(
                    f"ctrlrange de {jmap.names[j]} llega a {deg:.2f} grados, fuera de"
                    f" la API [{lo}, {hi}]. Nada se manda."
                )


def jmap_with_envelope(real_arm: bool) -> JointMap:
    """`JMAP` con la envolvente J3(J2) medida, o sin ella si no hay archivo.

    Con el brazo real la envolvente es OBLIGATORIA y tiene que estar lista (dos
    grabaciones por lado: el margen es la dispersion entre ellas). Se revisa
    ACA, antes de la lista de chequeo, para no pedir 'si' y fallar despues;
    `MyPalletizerArm` lo vuelve a revisar antes de abrir el puerto. En el
    ensayo se usa aunque no este lista, y sin archivo se sigue solo con las
    cajas de la API, avisando.
    """
    path = resolve_repo_path(*ENVELOPE_RELATIVE, must_exist=False)
    if not path.exists():
        if real_arm:
            raise SystemExit(f"falta {path}: con el brazo real la envolvente J3(J2) es"
                             " obligatoria. Correr el ajuste de notebooks/Palletizer.ipynb.")
        print(f"AVISO: no esta {path.name}; el ensayo usa solo las cajas de la API.")
        return JMAP
    env = CoupledLimit.from_csv(path)
    if not env.ready:
        if real_arm:
            raise SystemExit(f"la envolvente J3(J2) no esta lista para el brazo real:"
                             f" {env.not_ready_reason}. Repetir las grabaciones"
                             " (docs/j2j3_envelope_handoff.md). Nada se movio.")
        print(f"AVISO: envolvente no lista para el brazo real ({env.not_ready_reason});"
              " el ensayo la usa igual.")
    lo, hi = env.driver_span_deg
    print(f"envolvente J3(J2) de {path.name}: J2 medido en [{lo:.1f}, {hi:.1f}] grados")
    return dataclasses.replace(JMAP, coupled=env)


class TeleopReal:
    """Estado de una sesion sobre el brazo real. La misma forma que `Teleop`.

    Expone lo que `demo_teleop.build_panel` lee -- `target`, `ctrl`,
    `ctrl_range`, `held`, `level`, `step_mode`, `q_true`, `q_est`, `nudge`,
    `set_target`, `stop`, `home`, `on_key` -- asi el panel anda sin cambios.

    UNA base de tiempo, `clock()` en segundos absolutos de `perf_counter`,
    porque eso es lo que sella `SerialIMUSensor`. El demo simulado usa el
    tiempo de la simulacion; aca eso pondria cada muestra real en el pasado o
    en el futuro por la diferencia entre las dos bases.

    `clock` y `sleep` se inyectan para poder ensayar sin pantalla ni hardware.
    """

    def __init__(
        self,
        *,
        arm: ArmInterface,
        real_arm: bool,
        imu: str = "sim",
        imu_port: str | None = None,
        imu_transport: Any = None,
        plant_delay_s: float = 0.0,
        slew_rad_s: float = SLEW_RAD_S,
        prop: str = "none",
        fsr: bool = False,
        fsr_umbral_mv: float = FSR_UMBRAL_MV,
        trayectoria: Trayectoria | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """`prop`, `fsr`, `imu`, `fsr_umbral_mv`: los de `construir_filtro`.
        `trayectoria`: un plan de banco; con el, las teclas de junta no mueven
        nada y X / home lo abortan (ver `_seguir_trayectoria`)."""
        if real_arm and slew_rad_s > SLEW_MAX_REAL:
            raise SystemExit(f"--slew {slew_rad_s} > {SLEW_MAX_REAL} rad/s con el brazo real")
        self.arm = arm
        # El mapa del BRAZO, no el `JMAP` del modulo: es el que lleva la
        # envolvente (si se cargo) y el que `send` revisa de verdad.
        self.jmap = arm.jmap
        self.real_arm = bool(real_arm)
        self.clock = clock
        self._sleep = sleep
        self.slew_rad_s = float(slew_rad_s)
        self.plant_delay_s = float(plant_delay_s)

        cfg = load_config()
        self.cfg = cfg
        self.prop = prop
        # Sesgo en CERO: se resta aparte. Con el FSR real el decodificador lee
        # tambien `FSR.v_mv`; en el ensayo la fila sale de la planta, pero se
        # usa el mismo para que el CSV de la sesion tenga sus nombres.
        # El montaje solo con la IMU real: la simulada sale de la planta, ya en
        # el marco del sitio.
        self.montaje, self.montaje_info = cargar_montaje(imu)
        self.decoder = (decoder_con_fsr(cfg.imu, self.montaje) if fsr
                        else decoder_imu(cfg.imu, self.montaje))
        # Modelos, filas, R, reposo y filtro: `construir_filtro`, la MISMA
        # funcion con que `analizar_sesion_real.py` rehace la sesion.
        f = construir_filtro(cfg, prop=prop, fsr=fsr, imu_kind=imu,
                             fsr_umbral_mv=fsr_umbral_mv)
        self.filtro = f
        self.model, self.data = f.model, f.data
        self.model_b, self.data_b = f.model_b, f.data_b
        self.dt = f.dt
        self.nx = f.nx
        self.imu_rows = f.imu_rows
        self.imu_rows_plant = f.imu_rows_plant
        self.R = f.R
        self.fila_fsr = f.fila_fsr
        self.fila_fsr_planta = f.fila_fsr_planta
        self.unidad_fsr = f.unidad
        self.umbral_fsr = f.umbral
        sensor_rows, sensor_R = f.sensor_rows, f.sensor_R
        if self.fila_fsr is not None:
            bloques = [s for s, _ in self.decoder.blocks]
            if not np.array_equal(sensor_rows, rows_of(self.model_b, *bloques)):
                raise SystemExit("el decodificador con FSR no sigue el orden de las filas")
        self.sensor_rows = sensor_rows
        # Columnas a graficar dentro del vector de 12, en el orden que espera
        # `LivePlots` (link, despues tipo, despues eje), buscadas por NOMBRE.
        self.plot_cols = np.array([
            int(np.flatnonzero(self.imu_rows == r)[0])
            for link in LINKS for kind in KINDS
            for r in rows_of(self.model_b, f"{link}_{kind}")
        ])
        self.gyro_idx = self.decoder.indices_of(["link1_gyro", "link2_gyro"])
        self.acc_idx = self.decoder.indices_of(["link1_acc", "link2_acc"])

        self.q0 = np.zeros(3)
        self.x_rest = f.x_rest
        self.h_rest = f.h_rest
        # link1 + link2 + act en el reposo: la igualdad del paralelogramo tal
        # como asienta (`qpos_de_juntas`). Para la distancia de una pose leida.
        self.c_tendon = float(self.x_rest[1] + self.x_rest[2] + self.x_rest[3])
        self.geo = f.geo
        self.ekf = f.ekf
        self.pen_on = f.pen_on
        self.horizon = f.horizon
        self.runner: FilterRunner | None = None
        # Cada actualizacion aplicada, de `envolver_update`; `step` la vacia.
        self._aplicadas = envolver_update(
            self.ekf, lambda: self.runner.steps if self.runner is not None else 0)

        self.ctrl_range = np.asarray(self.model.actuator_ctrlrange[:3], dtype=np.float64)
        check_ctrlrange_inside_api(self.jmap, self.ctrl_range)
        self.ctrl = self.q0.copy()
        self.target = self.q0.copy()
        # Con el brazo real se arranca en finura 3 (0.1 rad/s, pasos de 0.5 grados).
        self.level = 2 if self.real_arm else 0
        self.step_mode = False
        self.held: dict[int, float] = {}
        self.show_ghost = True

        self.imu_kind = imu
        if imu == "sim":
            self.sensor: Any = LiveSimSensor(
                rows=sensor_rows, R=sensor_R, rate_hz=cfg.imu.rate_hz,
                latency_s=SIM_IMU_LATENCY_S, seed=0, clock=self.clock, keep_truth=False,
            )
        elif imu == "real":
            # Como la celda 9: sellos de LLEGADA, el firmware no manda tiempo.
            # Con FSR, `FSR.v_mv` sale de la MISMA linea y con el mismo sello.
            self.sensor = SerialIMUSensor(
                imu_port, self.decoder, sensor_rows, sensor_R, fmt=cfg.imu.fmt,
                clock=ArrivalClock(0.0), transport=imu_transport,
                on_text=lambda s: print(f"[IMU] {s}"),
            )
        else:
            raise ValueError(f"imu debe ser 'sim' o 'real', no {imu!r}")

        # Con FSR, el ultimo elemento es el nivel de reposo del FSR (ver `prepare`).
        self.bias = np.zeros(sensor_rows.size)
        self.fsr_reposo = float("nan")
        self.cal: Any = None
        self.intentos_reposo: list[str] = []   # la nota de cada ventana de reposo
        self.log = MeasurementLog()
        self.t0 = float("nan")
        self.t_plant = float(self.clock())
        self._ctrl_hist: deque[tuple[float, Any]] = deque([(-np.inf, self.q0.copy())])
        self._t_jog = float("nan")
        self._next_send = float("inf")
        self._last_sent = self.q0.copy()
        self._t_last_sent = float("nan")
        self.sent: list[tuple[float, Any]] = []
        self.faulted: str | None = None
        self.nis: list[float] = []
        self.applied = 0
        self.updates: list[tuple[float, Any, float]] = []
        self.meas_new: list[tuple[float, Any]] = []
        # Lo del ULTIMO tick, para `registro_teleop_real.RegistroReal`:
        # (paso, sello del paso, z, innovacion, NIS) por actualizacion aplicada,
        # (sello, Contacto) por lectura del FSR que paso por `EKFFSR.update`,
        # (t, q rad, ms que tardo `send`) por consigna y las lecturas del brazo.
        self.actualizaciones_tick: list[tuple[int, float, Any, Any, float]] = []
        self.contactos_tick: list[tuple[float, Any]] = []
        self.envios_tick: list[tuple[float, Any, float]] = []
        self.lecturas_tick: list[Any] = []

        # UN candado para el brazo: `send` (hilo de Qt) y `read` (el hilo de
        # `LectorBrazo`). pymycobot ya serializa sus mensajes con el suyo, pero
        # `DryRunArm.read` muta su estado y no tiene candado.
        self.arm_lock = threading.Lock()
        self.t_fin_envio = -float("inf")     # base de self.clock; ver send_if_due
        self.lector: Any = None      # un `LectorBrazo`, si se lee el brazo
        self.lectura_home: Any = None    # la ultima lectura del homing, grados API

        # Trayectoria de banco. Estados: espera -> pase -> (pausa -> pase)* ->
        # cola -> fin; `abortada` si X, home o una falla la cortan.
        self.tray = trayectoria
        self.tray_estado = "ninguna" if trayectoria is None else "espera"
        self.tray_pase = 0
        self._t_estado = float("nan")
        self.tray_recortes = 0       # ticks en que el plan cayo fuera y se recorto
        self.tray_frenados = 0       # ticks en que la rampa no alcanzo al plan
        # El instante del ultimo tick, s absolutos. `demo_teleop._pintar_cupula`
        # lo compara con `t_ultima`, que esta en la misma base.
        self.t = float("nan")

        # Contacto, en el ULTIMO tick (solo con mapa). Los mismos nombres que
        # `demo_teleop.Teleop`, porque `_texto_contacto` y `_pintar_cupula` se
        # importan de ahi. Distancias en m, negativas adentro; la lectura del
        # FSR en `unidad_fsr`, ya sin el nivel de reposo.
        self.fsr_medido: list[tuple[float, float]] = []      # (sello, lectura)
        self.correcciones: list[tuple[float, bool, float]] = []   # (t, ON?, d antes)
        self.fuerza_planta = float("nan")
        self.fsr_ultimo = float("nan")
        self.d_planta = float("nan")
        self.d_est = float("nan")
        self.n_on = 0
        self.n_off = 0
        self.t_ultima: tuple[float, bool] | None = None

    # -- arranque -----------------------------------------------------------

    def prepare(self) -> None:
        """IMU -> homing -> reposo -> sesgo -> t0. Bloquea; corre antes del lazo.

        Aborta (SystemExit) si la IMU no manda nada o si la ventana de reposo no
        es valida: una calibracion invalida viene con sesgo CERO y parece exito.
        """
        if self.imu_kind == "real":
            self.sensor.start()
            if not self.sensor.wait_first(IMU_WAIT_S):
                pista = ""
                if self.fila_fsr is not None and self.sensor.rejected:
                    pista = (f" ({self.sensor.rejected} lineas rechazadas: el firmware no"
                             f" esta mandando {FSR_KEY}? En la consola serie: S_OFF,"
                             " S_F IMU_0 IMU_1 FSR, S_ON. Sin FSR: --sin-fsr)")
                raise SystemExit(f"la IMU no mando nada en {IMU_WAIT_S:.0f} s{pista}")
        self._home_arm()
        self._collect(SETTLE_S)           # lo del homing se descarta

        n_imu = self.imu_rows.size
        t_limite = float(self.clock()) + REST_TIMEOUT_S
        self.intentos_reposo = []
        while True:
            t, Z = self._collect(REST_WINDOW_S)
            if len(t) < MIN_REST_SAMPLES:
                raise SystemExit(f"reposo: {len(t)} muestras en {REST_WINDOW_S} s, hacen"
                                 f" falta {MIN_REST_SAMPLES}. La IMU no esta mandando.")
            cal = rest_bias(
                t - t[0], Z[:, :n_imu], expected_rest=self.h_rest, gyro_idx=self.gyro_idx,
                acc_idx=self.acc_idx, rest_s=np.inf, max_gyro_norm=REST_GYRO_MAX,
                min_samples=MIN_REST_SAMPLES,
            )
            # El consejo de `rest_bias` ("Shorten rest_s.") es para una ventana al
            # principio de un log; aca la ventana es toda la coleccion.
            nota = str(cal.note).removesuffix(" Shorten rest_s.").rstrip(".")
            self.intentos_reposo.append(nota)
            if cal.valid:
                break
            if float(self.clock()) + REST_WINDOW_S > t_limite:
                raise SystemExit(
                    f"calibracion de reposo INVALIDA en {len(self.intentos_reposo)} ventanas"
                    f" de {REST_WINDOW_S:g} s ({REST_TIMEOUT_S:g} s); la ultima: {nota}."
                    " No se sigue: el sesgo seria cero. El brazo no se queda quieto o la"
                    " IMU esta mal.")
            print(f"reposo: ventana {len(self.intentos_reposo)} no quieta"
                  f" ({nota.split(': ', 1)[-1].split(' (')[0]}); se reintenta")
        self.cal = cal
        self.bias = np.asarray(cal.bias, dtype=np.float64)
        self.inclinacion_reposo_deg = self._inclinacion_reposo(Z[:, :n_imu])
        if self.fila_fsr is not None:
            self.bias = np.r_[self.bias, self._fsr_rest(Z[:, n_imu])]

        self.sensor.drain()
        self.t0 = float(self.clock())
        # El reloj del runner es el instante del TICK (`self.t`), congelado
        # durante el tick, y no el de pared leido en cada `ingest`. La
        # diferencia son microsegundos en la marca de liberacion, y es lo que
        # hace la sesion REHACIBLE bit a bit: dados los instantes de los ticks
        # y las muestras de cada uno (`ticks.csv`, `muestras.csv`), el filtro
        # es aritmetica. Hasta 2026-12-14 leia la pared, y esa lectura no se
        # guardaba.
        self.t = self.t0
        self.runner = FilterRunner(self.ekf, t0=self.t0, buffer_horizon=self.horizon,
                                   clock=_FnClock(lambda: self.t), record=False)
        self._t_jog = self.t0
        self._next_send = self.t0
        self._t_last_sent = self.t0
        self._t_estado = self.t0

    def _inclinacion_reposo(self, Z: Any) -> dict[str, float]:
        """Angulo entre la gravedad leida en el reposo y la del modelo, por link, grados.

        Es lo que el sesgo aditivo va a tapar: bien solo en home, y cada vez peor
        con la pose. Con la rotacion de montaje al dia queda < `MONTAJE_AVISO_DEG`
        (en `20261215-184753`, sin rotacion: 4.3 grados en IMU_0). Con la IMU
        simulada es ~0 y no se imprime.
        """
        # Contra la pose LEIDA del brazo, no contra [0, 0, 0]: el homing acepta
        # hasta `HOME_TOL_DEG` de error, y en 20261215-193031 quedo J2 en -1.4
        # grados. Medido contra el home del modelo, eso solo ya daba 0.83 / 1.63
        # grados y disparaba el aviso con el montaje al dia.
        esperado = self.h_rest
        if self.lectura_home is not None:
            q = JMAP.to_model_rad(self.lectura_home)
            nv = int(self.model_b.nv)
            x = np.zeros(self.nx)
            x[:nv] = qpos_de_juntas(q, self.c_tendon)[0]
            x[2 * nv:] = q[0]
            esperado = self.ekf.dyn.observe(x, np.zeros(self.model_b.nu))[0][self.imu_rows]
        out: dict[str, float] = {}
        zm = np.mean(np.asarray(Z, dtype=np.float64), axis=0)
        for link in LINKS:
            i = self.decoder.indices_of([f"{link}_acc"])
            a, e = zm[i], esperado[i]
            c = float(a @ e / (np.linalg.norm(a) * np.linalg.norm(e)))
            out[link] = float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))
        if self.imu_kind == "real":
            txt = ", ".join(f"{k} {v:.2f}" for k, v in out.items())
            donde = "la pose leida del brazo" if self.lectura_home is not None else "home"
            print(f"inclinacion de las IMUs en reposo, despues del montaje y contra {donde}:"
                  f" {txt} grados")
            if max(out.values()) > MONTAJE_AVISO_DEG:
                print(f"AVISO: mas de {MONTAJE_AVISO_DEG:g} grados. Si las IMUs se movieron,"
                      " re-ajustar con scripts/calibrar_montaje_imu.py: el sesgo de reposo"
                      " lo tapa en home y el estimado se corre con la pose.")
        return out

    def _fsr_rest(self, v: Any) -> float:
        """Nivel de reposo del FSR (mediana de la ventana), en `unidad_fsr`.

        Se resta a cada lectura como el sesgo de las IMUs, asi que el umbral es
        "por encima del reposo": el FSR real lee ~0 mV sin fuerza segun el
        firmware, pero el banco mostro un piso que depende del registrador
        (142 mV), y un umbral absoluto lo heredaria. En el ensayo la mediana es
        ruido (~0 N) y restarla no cambia nada.

        Aborta si alguna muestra del reposo, ya sin ese nivel, pasa el umbral:
        el FSR estaba siendo apretado o el nivel salta, y en los dos casos el
        filtro leeria ON con el brazo en el aire.
        """
        level = float(np.median(v))
        worst = float(np.max(np.abs(v - level)))
        if worst > self.umbral_fsr:
            raise SystemExit(
                f"el FSR no estuvo quieto en el reposo: se aparto {worst:.1f}"
                f" {self.unidad_fsr} de su mediana {level:.1f}, umbral"
                f" {self.umbral_fsr:g}. No se sigue: leeria ON sin tocar nada."
            )
        self.fsr_reposo = level
        print(f"FSR en reposo: {level:.1f} {self.unidad_fsr} (se resta; mayor desvio"
              f" {worst:.1f}, umbral ON {self.umbral_fsr:g} {self.unidad_fsr} sobre el reposo)")
        return level

    def _home_arm(self) -> None:
        """Homing a [0, 0, 0] a velocidad 30, y NO se sigue hasta VERLO llegar.

        El primer movimiento puede ser el mas grande de la sesion: el brazo
        arranca donde este. Se manda como el notebook -- `sync_send_angles` si
        el transporte lo tiene, un `send` comun si no (`DryRunArm`, pruebas) --
        pero **esa llamada no alcanza como confirmacion**. En pymycobot 4.0.7,
        `MyPalletizer260.sync_send_angles` manda y sale del bucle en cuanto
        `is_moving()` da 0, y devuelve 1 SIEMPRE, incluso por timeout. Con
        ~0.4 s de cola en el firmware, el primer `is_moving()` puede llegar
        antes de que el brazo arranque y volver al instante. Por eso la llegada
        se verifica aparte, leyendo los angulos (`_wait_home`).
        """
        # `check_setpoint` y no `to_api_deg`: `sync_send_angles` va directo al
        # transporte, sin pasar por `send`, asi que la guarda se corre aca.
        api = self.jmap.check_setpoint(self.q0)
        print(f"homing a {api[:3].tolist()} grados, velocidad {HOMING_SPEED} ...")
        mc = getattr(self.arm, "mc", None)
        if mc is not None and hasattr(mc, "sync_send_angles"):
            mc.sync_send_angles([float(d) for d in api], HOMING_SPEED)
        else:
            self.arm.send(self.q0, speed=HOMING_SPEED)
        self._wait_home(api)

    def _wait_home(self, api: Any) -> None:
        """Lee los angulos hasta que las tres juntas esten a HOME_TOL_DEG de
        `api`, HOME_STABLE_READS lecturas seguidas. Si no pasa en HOME_TIMEOUT_S,
        aborta: el filtro arranca suponiendo esa pose, y un lazo que empieza con
        el brazo en otro lado manda consignas desde un lugar equivocado.

        Varias lecturas seguidas, no una: cubre los ~0.4 s en que el brazo
        todavia no arranco (si arranca lejos, el error es grande y se espera) y
        una lectura suelta buena en medio del movimiento. Una respuesta mala de
        `get_angles` (`-1`, corta) cuenta como "sin lectura", nunca como llegada.
        Abortar no deja nada raro en el brazo: ya tiene mandado ir a home.
        """
        t_end = float(self.clock()) + HOME_TIMEOUT_S
        good = 0
        last: Any = None
        while good < HOME_STABLE_READS:
            if float(self.clock()) > t_end:
                seen = ("sin lectura valida de get_angles" if last is None else
                        f"ultimo error {np.max(np.abs(last[:3] - api[:3])):.1f} grados,"
                        f" angulos {np.round(last[:3], 1).tolist()}")
                raise SystemExit(
                    f"el brazo NO llego a home en {HOME_TIMEOUT_S:.0f} s ({seen}). No se"
                    f" sigue. Tolerancia {HOME_TOL_DEG} grados por junta."
                )
            self._sleep(HOME_POLL_S)
            with self.arm_lock:
                a = self.arm.read()
            self.lectura_home = None if a is None else np.asarray(a, dtype=np.float64)
            if a is None:
                good = 0
                continue
            last = np.asarray(a, dtype=np.float64)
            err = float(np.max(np.abs(last[:3] - api[:3])))
            good = good + 1 if err <= HOME_TOL_DEG else 0
        print(f"en home: {np.round(last[:3], 2).tolist()} grados"
              f" (error {np.max(np.abs(last[:3] - api[:3])):.2f})")

    def _collect(self, seconds: float) -> tuple[Any, Any]:
        """Junta `seconds` de muestras crudas. -> (t absolutos, Z sin sesgo restado)."""
        t_end = float(self.clock()) + seconds
        ts: list[float] = []
        zs: list[Any] = []
        while float(self.clock()) < t_end:
            self._advance_plant(float(self.clock()))
            batch = self.sensor.drain()
            self.log.extend(batch)
            for m in batch:
                ts.append(float(m.timestamp))
                zs.append(np.asarray(m.z, dtype=np.float64))
            self._sleep(0.02)
        Z = np.array(zs) if zs else np.empty((0, self.sensor_rows.size))
        return np.array(ts), Z

    # -- teclado (la misma interfaz que Teleop) -----------------------------

    def on_key(self, code: int) -> None:
        """Una tecla que no es de junta (finura, M, X, P, O). Las de junta de la
        ventana van por `demo_teleop.presionar`/`soltar`, con suelta. La rama de
        `KEYMAP` de aca es para quien llame SIN suelta (lo era el visor pasivo):
        con el brazo real da UN PASO y nunca deja la junta trabada."""
        if code in base.KEYMAP:
            idx, sign = base.KEYMAP[code]
            if self.step_mode or self.real_arm:
                self.nudge(idx, sign)
            else:
                self.held[idx] = sign
        elif code in base.KEYS_LEVEL:
            self.level = base.KEYS_LEVEL[code]
        elif code == base.KEY_STEP_MODE:
            self.step_mode = not self.step_mode
            self.held.clear()
        elif code == base.KEY_STOP:
            self.stop()
        elif code == base.KEY_GHOST:
            self.show_ghost = not self.show_ghost
        elif code == base.KEY_HOME:
            self.home()

    @property
    def jog_rad_s(self) -> float:
        """La velocidad del nivel, recortada al tope: el objetivo nunca se le
        adelanta a la consigna, asi que al soltar el brazo frena donde iba."""
        return min(base.NIVELES[self.level][0], self.slew_rad_s)

    @property
    def step_deg(self) -> float:
        return base.NIVELES[self.level][1]

    def set_target(self, idx: int, value_rad: float) -> None:
        """Objetivo de una junta, recortado a `ctrlrange` y despues a la
        envolvente J3(J2). Subir link1 con link2 arriba BAJA el objetivo de
        link2: lo que se mueve es el vector entero, no solo la junta `idx`."""
        lo, hi = self.ctrl_range[idx]
        self.target[idx] = float(np.clip(value_rad, lo, hi))
        self.target[:] = self.jmap.clamp_rad(self.target)

    def nudge(self, idx: int, sign: float) -> None:
        self.set_target(idx, self.target[idx] + sign * np.deg2rad(self.step_deg))

    def stop(self) -> None:
        """Frena donde esta la CONSIGNA. El brazo llega ahi ~0.4 s despues.
        Una trayectoria en curso queda abortada: despues se maneja a mano."""
        self._abortar_trayectoria()
        self.held.clear()
        self.target[:] = self.ctrl

    def home(self) -> None:
        self._abortar_trayectoria()
        self.held.clear()
        self.target[:] = self.q0

    @property
    def tray_activa(self) -> bool:
        return self.tray_estado in ("espera", "pase", "pausa", "cola")

    @property
    def tray_terminada(self) -> bool:
        """El plan termino entero, cola incluida: el lazo puede cerrar."""
        return self.tray_estado == "fin"

    def _abortar_trayectoria(self) -> None:
        if self.tray_activa:
            print(f"\ntrayectoria ABORTADA en el pase {self.tray_pase} ({self.tray_estado})")
            self.tray_estado = "abortada"

    def _seguir_trayectoria(self, now: float) -> None:
        """El objetivo sale del plan; las teclas de junta no cuentan.

        La consigna sigue pasando por la rampa, la envolvente y la guarda de
        siempre: el plan propone, no manda. Con el ritmo de `cargar_trayectoria`
        la rampa no deberia frenarlo nunca; `tray_frenados` cuenta los ticks en
        que lo hizo, y `tray_recortes` los puntos que cayeron fuera y se
        recortaron. Los dos van al registro: un plan distorsionado no es el
        plan, y dos pases distorsionados distinto no son comparables.
        """
        tr = self.tray
        assert tr is not None
        if self.tray_estado == "espera" and now - self._t_estado >= ESPERA_INICIO_S:
            self.tray_estado, self._t_estado, self.tray_pase = "pase", now, 1
            print(f"trayectoria: pase 1 de {tr.repeticiones}")
        elif self.tray_estado == "pausa" and now - self._t_estado >= PAUSA_PASES_S:
            self.tray_estado, self._t_estado = "pase", now
            self.tray_pase += 1
            print(f"trayectoria: pase {self.tray_pase} de {tr.repeticiones}")
        elif self.tray_estado == "cola" and now - self._t_estado >= COLA_S:
            self.tray_estado = "fin"
            print("trayectoria: terminada")
        if self.tray_estado != "pase":
            return
        t_plan = (now - self._t_estado) * tr.ritmo
        q = tr.muestra(t_plan)
        legal = self.jmap.clamp_rad(np.clip(q, self.ctrl_range[:, 0], self.ctrl_range[:, 1]))
        if np.max(np.abs(legal - q)) > 1e-9:
            self.tray_recortes += 1
        self.target[:] = legal
        if t_plan >= tr.duracion:
            fin = self.tray_pase >= tr.repeticiones
            self.tray_estado, self._t_estado = ("cola" if fin else "pausa"), now

    def fault(self, why: str) -> None:
        """Deja de mandar consignas para siempre en esta sesion."""
        self.faulted = why
        self.stop()

    # -- un tick ------------------------------------------------------------

    def jog(self, now: float) -> None:
        """Objetivo con las teclas activas, consigna hacia el objetivo en rampa.

        Con el tiempo REAL transcurrido, no con 1/60: el QTimer no es exacto y
        las velocidades tienen que ser rad/s de verdad. Recortado a 0.1 s por si
        la UI se traba, para que un tick largo no sea un salto."""
        el = min(max(0.0, now - self._t_jog), 0.1)
        self._t_jog = now
        if self.tray_activa:
            self._seguir_trayectoria(now)
        else:
            for idx, sign in self.held.items():
                self.set_target(idx, self.target[idx] + sign * self.jog_rad_s * el)
        step = self.slew_rad_s * el
        nxt = slew_limit(self.ctrl, self.target, step)
        self.ctrl[:] = self._inside_envelope(self.ctrl, nxt, step)
        if self.tray_estado == "pase" and np.max(np.abs(self.ctrl - self.target)) > 1e-9:
            self.tray_frenados += 1
        self._ctrl_hist.append((now, self.ctrl.copy()))

    def _inside_envelope(self, prev: Any, nxt: Any, step: float) -> Any:
        """`nxt` dentro de la envolvente, sin pasar el tope de `step` por junta.

        Hace falta aunque el objetivo ya este adentro: `slew_limit` mueve cada
        junta por su cuenta, y el camino entre dos puntos de la envolvente
        puede salirse (link1 llega antes y link2 todavia esta alto). Recortar
        `nxt` lo arregla casi siempre, pero la tabla tiene pendientes locales
        mayores que 1 (1.76 entre J2 = 56 y 59 grados), y ahi el recorte podria
        mover link2 mas que `step` y hacer saltar `_guard`. En ese caso link1 se
        queda donde estaba y solo se recorta link2: como `prev` ya esta adentro
        y `nxt` esta a `step` de el, recortar hacia el intervalo de `prev` lo
        acerca a `prev`. Ese paso siempre es posible.
        """
        c = self.jmap.clamp_rad(nxt)
        env = self.jmap.coupled
        if env is None or np.max(np.abs(c - prev)) <= step + 1e-12:
            return c
        held = np.array(nxt, dtype=np.float64)
        kd = self.jmap.api_ids.index(env.driver_api_id)
        held[kd] = prev[kd]
        return self.jmap.clamp_rad(held)

    def send_if_due(self, now: float) -> None:
        """A lo sumo STREAM_RATE_HZ, solo si la consigna cambio, sin rafagas."""
        if self.faulted is not None or now < self._next_send:
            return
        period = 1.0 / STREAM_RATE_HZ
        self._next_send += period
        if self._next_send <= now:
            self._next_send = now + period       # un atraso se saltea, no se paga
        if np.array_equal(self.ctrl, self._last_sent):
            return
        q = self.ctrl.copy()
        self._guard(q, now)
        # Lo que tarda `send` es lo que espera el tick de Qt: con `LectorBrazo`
        # andando, un `get_angles` sin respuesta tiene el candado hasta 0.15 s
        # (el `read` de pymycobot en Windows). Se mide en tiempo de PARED.
        t_a = time.perf_counter()
        with self.arm_lock:
            self.arm.send(q, speed=STREAM_SPEED)
            # Con el candado tomado: `LectorBrazo` no pide hasta GUARDA_ENVIO_S
            # despues de esto (un `get_angles` pegado a un envio falla y traba).
            self.t_fin_envio = float(self.clock())
        send_ms = 1e3 * (time.perf_counter() - t_a)
        self._last_sent = q
        self._t_last_sent = now
        self.sent.append((now, q))
        self.envios_tick.append((now, q, send_ms))

    def _guard(self, q: Any, now: float) -> None:
        """La ultima guarda antes del puerto. Si salta, el codigo de arriba esta
        roto: se levanta y el lazo deja de mandar."""
        lo, hi = self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        if np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9):
            raise RuntimeError(f"consigna fuera de ctrlrange: {q}")
        allowed = self.slew_rad_s * max(now - self._t_last_sent, 1.0 / STREAM_RATE_HZ)
        if np.max(np.abs(q - self._last_sent)) > allowed * 1.05 + 1e-9:
            raise RuntimeError(
                f"paso de consigna {np.max(np.abs(q - self._last_sent)):.4f} rad >"
                f" {allowed:.4f} permitido por el tope de {self.slew_rad_s} rad/s"
            )

    def _plant_ctrl(self, t: float) -> Any:
        """La consigna que ve la planta en `t - plant_delay_s`, INTERPOLADA.

        La historia tiene un punto por tick (60 Hz) y la planta pide uno por
        paso (500 Hz). Sostener el ultimo punto sumaba hasta un tick de atraso:
        medido en el ensayo, `--plant-delay` agregaba 411 ms en vez de 395. Sin
        atraso pasaba lo contrario -- la planta veia la consigna del tick entero
        desde el primer paso, medio tick ADELANTADA. Interpolando, los dos
        modos ven la misma rampa y el atraso agregado es `plant_delay_s`.
        """
        t_seen = t - self.plant_delay_s
        hist = self._ctrl_hist
        # Tras podar, hist[0] es el ultimo punto <= t_seen (el tiempo de la
        # planta solo avanza) y hist[1], si existe, el primero posterior.
        while len(hist) >= 2 and hist[1][0] <= t_seen:
            hist.popleft()
        ta, qa = hist[0]
        if len(hist) == 1 or not np.isfinite(ta):
            return qa          # despues del ultimo punto, o antes del primero real
        tb, qb = hist[1]
        return qa + (t_seen - ta) / (tb - ta) * (qb - qa)

    def _advance_plant(self, now: float) -> None:
        """Integra la planta hasta `now`. En modo `sim` la IMU la muestrea."""
        n = int((now - self.t_plant) / self.dt)
        if n > MAX_PLANT_STEPS:
            self.t_plant += (n - MAX_PLANT_STEPS) * self.dt   # tiempo salteado, no fisica
            n = MAX_PLANT_STEPS
        for _ in range(max(n, 0)):
            self.data.ctrl[:3] = self._plant_ctrl(self.t_plant + self.dt)
            mj.mj_step(self.model, self.data)
            self.t_plant += self.dt
            if self.imu_kind == "sim":
                self.sensor.poll(self.t_plant, self.data.sensordata)

    def step(self, now: float) -> tuple[Any, Any]:
        """Planta hasta `now`, drenar, restar el sesgo, filtrar. -> (planta, h(x_hat)).

        Mismo orden que el demo simulado: drenar e ingerir UNA vez por tick,
        despues `advance_to_safe`. `SensorError` (lector muerto) sube tal cual:
        el lazo la convierte en `fault`."""
        assert self.runner is not None, "prepare() antes del lazo"
        self.updates = []
        self.meas_new = []
        self.fsr_medido = []
        self.t = now
        self._advance_plant(now)
        batch = self.sensor.drain()
        self.log.extend(batch)
        for m in batch:
            z = np.asarray(m.z, dtype=np.float64) - self.bias
            self.meas_new.append((float(m.timestamp), z))
            if self.fila_fsr is not None:
                self.fsr_medido.append((float(m.timestamp), float(z[-1])))
                self.fsr_ultimo = float(z[-1])
            mc = Measurement(z=z, timestamp=m.timestamp, rows=m.rows, R=m.R, source=m.source)
            # El valor de vuelta NO se usa: es solo la ULTIMA actualizacion
            # que libera esta llamada. Las cuenta `envolver_update`, todas.
            self.runner.ingest(mc)
        self.runner.advance_to_safe(now)
        # Sello = el del PASO del filtro en que se aplico, que es el de la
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
        y_est = h_dyn(self.ekf.x, np.zeros(self.model_b.nu), self.model_b, self.data_b)
        return y_plant, y_est[self.imu_rows]

    def _contacto(self) -> None:
        """El estado de contacto del tick, como `demo_teleop.Teleop._contacto`.

        `d` de la planta y del estimado salen del MISMO `ContactGeometry` que
        usa el filtro (mapa y planta comparten `nv` y orden de juntas). Aca la
        planta es el modelo de la CONSIGNA: su `d` dice donde la consigna puso
        la cupula, no donde esta. Su fuerza se grafica solo en el ensayo, que
        es lo que mide el FSR virtual; con el real seria N contra mV, y queda
        NaN -- un hueco en la curva, no un cero que parezca "libre".

        Una correccion se sella con su paso (`Contacto.paso`): el runner avanza
        hasta el paso de la muestra ANTES de corregir, asi que `t0 + paso * dt`
        es el instante en que ocurrio, en la misma base absoluta que `t`.
        """
        assert self.geo is not None and self.runner is not None
        nv = int(self.model_b.nv)
        x_planta = np.zeros(self.nx)
        x_planta[:nv] = np.asarray(self.data.qpos[:nv], dtype=np.float64)
        self.d_planta = self.geo.distance(x_planta)[0]
        self.d_est = self.geo.distance(self.ekf.x)[0]
        if self.fila_fsr is not None and self.imu_kind == "sim":
            self.fuerza_planta = float(self.data.sensordata[self.fila_fsr_planta])
        self.correcciones = []
        self.contactos_tick = []
        if isinstance(self.ekf, EKFFSR):
            for c in self.ekf.tomar_contactos():
                # TODAS al registro, tambien las OFF sin correccion: son las
                # que dicen que el FSR leyo y el filtro no hizo nada.
                self.contactos_tick.append((self.runner.t0 + c.paso * self.dt, c))
                if c.innovacion is None:
                    continue          # OFF con el estimado afuera: no se toco nada
                t_c = self.runner.t0 + c.paso * self.dt
                self.correcciones.append((t_c, c.en_contacto, c.d_antes))
                self.n_on += c.en_contacto
                self.n_off += not c.en_contacto
                self.t_ultima = (t_c, c.en_contacto)

    def tick(self, now: float) -> tuple[Any, Any]:
        self.envios_tick = []
        self.lecturas_tick = self.lector.drenar() if self.lector is not None else []
        self.jog(now)
        self.send_if_due(now)
        return self.step(now)

    @property
    def q_true(self) -> Any:
        """Juntas del MODELO DE LA CONSIGNA (rad). El panel lo rotula 'planta'."""
        return np.asarray(self.data.qpos[:3], dtype=np.float64)

    @property
    def q_est(self) -> Any:
        return np.asarray(self.ekf.x[:3], dtype=np.float64)

    def ghost_data(self) -> Any:
        """x_hat en un MjData, con mj_forward, para dibujar el fantasma."""
        nv = self.model_b.nv
        self.data_b.qpos[:nv] = self.ekf.x[:nv]
        self.data_b.qvel[:nv] = self.ekf.x[nv : 2 * nv]
        if self.model_b.na:
            self.data_b.act[:] = self.ekf.x[2 * nv :]
        mj.mj_forward(self.model_b, self.data_b)
        return self.data_b

    # -- salida ---------------------------------------------------------------

    def save(self, out: Path) -> Path:
        """CSV crudo de la IMU, consignas y resumen en `out`, la carpeta de la
        sesion (creada al ARRANCAR, la misma del registro)."""
        out.mkdir(parents=True, exist_ok=True)
        src = self.sensor.name
        if self.imu_kind == "real":
            # `decoder.b` quedo en cero toda la sesion (el sesgo se resta
            # aparte), asi que `to_raw` reconstruye exacto TODAS las muestras,
            # incluidas las del reposo. Con FSR, `keys` termina en `FSR.v_mv`:
            # el CSV lleva el voltaje crudo, sin el nivel de reposo restado.
            self.log.save_csv(out / "imu_raw.csv", src, t_ref=self.t0,
                              column_names=list(self.decoder.keys),
                              transform=self.decoder.to_raw)
        else:
            self.log.save_csv(out / "imu_sim.csv", src, t_ref=self.t0,
                              column_names=self.decoder.column_names())
        t_s = np.array([t for t, _ in self.sent]) - self.t0
        q_s = np.array([q for _, q in self.sent]).reshape(-1, 3)
        np.savez(out / "commands.npz", t=t_s, q_rad=q_s,
                 api_deg=self.jmap.to_api_deg(q_s) if len(q_s) else np.empty((0, 4)))
        lines = [
            f"arm: {self.arm.name}",
            f"imu: {self.imu_kind}  plant_delay_s: {self.plant_delay_s}"
            f"  slew_rad_s: {self.slew_rad_s}  horizon_s: {self.horizon}",
            f"bias ({'valido' if self.cal is not None and self.cal.valid else 'SIN'}): "
            f"{np.array2string(self.bias, precision=5)}",
            f"steps {self.runner.steps if self.runner else 0}  applied {self.applied}"
            f"  discarded {self.runner.discarded if self.runner else 0}"
            f"  sends {len(self.sent)}",
            f"fault: {self.faulted}",
            f"prop: {self.prop}  fsr: {'si' if self.fila_fsr is not None else 'no'}",
        ]
        if self.fila_fsr is not None:
            lines.append(f"fsr rest level {self.fsr_reposo:.2f} {self.unidad_fsr}"
                         f"  threshold {self.umbral_fsr:g} {self.unidad_fsr} above rest")
        if self.geo is not None:
            lines.append(f"contact corrections ON {self.n_on}  OFF {self.n_off}")
        if self.tray is not None:
            lines.append(f"trajectory {self.tray.nombre}  ritmo {self.tray.ritmo:.3f}"
                         f"  pass {self.tray_pase}/{self.tray.repeticiones}"
                         f"  state {self.tray_estado}  clipped {self.tray_recortes}"
                         f"  slew-limited {self.tray_frenados}")
        if self.nis:
            lines.append(f"NIS median {np.median(self.nis):.2f}  mean {np.mean(self.nis):.2f}"
                         f"  (n = {len(self.nis)}, objetivo {self.imu_rows.size})")
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def run(teleop: TeleopReal, with_plots: bool, with_panel: bool,
        registro: Any = None) -> None:
    """El lazo: el de `demo_teleop.run`, sobre el reloj de pared, en la misma
    ventana unica (`demo_teleop.abrir_ventana`).

    `registro`: un `registro_teleop_real.RegistroReal`, que graba cada tick.
    Cualquier excepcion del tick -- no solo las de sensor y guarda -- corta las
    consignas y cierra el lazo por el camino normal: PyQt5 ABORTA el proceso
    ante una excepcion que sale de un slot, y entonces no corre el `finally`
    que guarda la sesion. Con registro, el traceback queda en `meta.json`."""
    from pyqtgraph.Qt import QtCore, QtWidgets

    from erp.viz.ghost import draw_ghost

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    # Ctrl-C: Qt se traga el KeyboardInterrupt. El tick vuelve a Python 60
    # veces por segundo, asi que el handler corre.
    signal.signal(signal.SIGINT, lambda *_: app.quit())

    plots = None
    if with_plots:
        from erp.viz.live import LivePlots

        plots = LivePlots(
            links=list(LINKS),
            joint_labels=list(base.JOINT_NAMES),
            nis_target=float(teleop.imu_rows.size),
            kinds=[("acc", "m/s^2", (-20.0, 20.0)), ("gyro", "rad/s", GYRO_RANGE)],
            truth_label="command model",
            title=f"EKF ciego vs consigna ({teleop.arm.name}, imu {teleop.imu_kind})",
            # Con mapa, la cuarta ventana: lectura del FSR sobre la distancia
            # con signo de la cupula, consigna contra estimado. Tambien con
            # `--sin-fsr`: ahi se ve el estimado adentro sin que nadie lo saque.
            contact=None if teleop.geo is None else (teleop.umbral_fsr, teleop.pen_on),
            contact_units=teleop.unidad_fsr,
            # En N, el eje por defecto de `LivePlots` (el del demo simulado).
            **({} if teleop.unidad_fsr == "N" else {"contact_range": FSR_RANGO_MV}),
            show=False,
        )
    panel = base.build_panel(teleop) if with_panel else None

    cols = teleop.plot_cols
    state: dict[str, Any] = {"frame": 0}
    err0 = base._check_ghost_starts_on_the_arm(teleop)
    print(f"fantasma sobre la planta al arrancar: {err0:.1e} m de separacion")
    print(base.AYUDA)
    if teleop.real_arm:
        print("  BRAZO REAL: las teclas de junta mueven SOLO mientras se mantienen;\n"
              "  al soltar, al pasar a otra ventana o con X, frena. El brazo llega\n"
              "  ~0.4 s despues. El freno de emergencia es el interruptor.\n")

    ventana = base.abrir_ventana(
        teleop,
        titulo=f"teleop REAL -- EKF ciego vs consigna ({teleop.arm.name}, imu {teleop.imu_kind})",
        plots=plots, panel=panel,
    )
    vista = ventana.vista

    def fantasma(scn: Any) -> None:
        if teleop.show_ghost:
            draw_ghost(scn, teleop.model_b, teleop.ghost_data(), append=True)
            if teleop.geo is not None:
                base._pintar_cupula(scn, teleop)

    def tick() -> None:
        # Despues de una falla Qt todavia puede disparar el timer antes de
        # salir: ni un tick mas, ni una consigna mas.
        if ventana.cerrada or teleop.faulted is not None:
            app.quit()
            return
        try:
            _tick()
        except Exception as e:
            # SensorError (lector muerto), RuntimeError (la guarda) o un bug:
            # en los tres casos no sale ni una consigna mas.
            teleop.fault(f"{type(e).__name__}: {e}")
            print(f"\nFALLA, no se mandan mas consignas: {teleop.faulted}")
            if registro is not None:
                registro.error(traceback.format_exc())
            app.quit()

    def _tick() -> None:
        t_ini = time.perf_counter()
        now = float(teleop.clock())
        y_plant, y_est = teleop.tick(now)
        if registro is not None:
            registro.tick(teleop, 1e3 * (time.perf_counter() - t_ini))
        if teleop.tray_terminada:
            app.quit()
            return

        runner = teleop.runner
        vista.textos["abajo_izq"] = (
            f"{base._mode_text(teleop)}\n"
            f"IMU aplicadas {teleop.applied}  descartadas "
            f"{runner.discarded if runner else 0}  consignas {len(teleop.sent)}"
            + _texto_trayectoria(teleop)
        )
        cada = max(1, round(base.RENDER_HZ / base.PLOT_HZ))
        if teleop.geo is not None and state["frame"] % cada == 0:
            vista.textos["arriba_der"] = base._texto_contacto(
                teleop, umbral=teleop.umbral_fsr, unidad=teleop.unidad_fsr
            )
        vista.render(fantasma)
        if panel is not None:
            panel.refresh()

        if plots is not None:
            t_rel = now - teleop.t0
            plots.push_plant(t_rel, y_plant[cols], teleop.q_true)
            plots.push_estimate(t_rel, y_est[cols], teleop.q_est)
            for t_m, z in teleop.meas_new:
                plots.push_measurement(t_m - teleop.t0, z[cols])
            for t_m, _, nis in teleop.updates:
                plots.push_nis(t_m - teleop.t0, nis)
            if plots.contact is not None:
                plots.contact.push_state(t_rel, teleop.fuerza_planta,
                                         teleop.d_planta, teleop.d_est)
                for t_m, f in teleop.fsr_medido:
                    plots.contact.push_measurement(t_m - teleop.t0, f)
                for t_c, on, d in teleop.correcciones:
                    plots.contact.push_correction(t_c - teleop.t0, on, d)
        # El contador corre con o sin graficos: tambien marca el ritmo del
        # texto de contacto sobre la escena.
        state["frame"] += 1
        if plots is not None and state["frame"] % cada == 0:
            plots.redraw()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(int(1000.0 / base.RENDER_HZ))
    try:
        app.exec() if hasattr(app, "exec") else app.exec_()
    finally:
        timer.stop()
        # Cerrar la ventana tambien es frenar: nada mas sale al puerto.
        if teleop.faulted is None:
            teleop.fault("fin de la sesion")
        # Los graficos y el panel estan ADENTRO de la ventana: cerrarla los cierra.
        if not ventana.cerrada:
            ventana.close()


def _texto_trayectoria(teleop: TeleopReal) -> str:
    """Una linea con el estado del plan de banco, o nada sin plan."""
    tr = teleop.tray
    if tr is None:
        return ""
    return (f"\ntrayectoria {Path(tr.nombre).name}: {teleop.tray_estado}, pase"
            f" {teleop.tray_pase}/{tr.repeticiones}, ritmo {tr.ritmo:.2f}  (X aborta)")


CHECKLIST = """
  BRAZO REAL. Antes de seguir:
    - la calibracion de ceros esta hecha (los ceros del robot y del modelo coinciden);
    - no hay nada ni nadie en el alcance del brazo;
    - una mano en el interruptor de alimentacion: es el freno de emergencia;
    - el brazo va a hacer HOMING a [0, 0, 0] a velocidad 30, desde donde este.
"""
CHECKLIST_FSR = """\
    - el adaptador del FSR esta montado. NI ctrlrange NI la envolvente saben del
      piso ni de las escaleras: la cupula puede bajar por debajo de la mesa.
      Para tocar, acercarse a finura baja (teclas 3-5) o en modo paso (M).
"""


def constantes() -> dict[str, Any]:
    """Las constantes de este modulo que definen la sesion, para `meta.json`."""
    return {
        "SIG_ALPHA": SIG_ALPHA, "SIG_ACT_BLIND": SIG_ACT_BLIND, "SIG_CM": SIG_CM,
        "HUBER_K": HUBER_K, "ACC_MODELO": ACC_MODELO,
        "P0_DIAG": [float(v) for v in P0_DIAG], "REST_GYRO_MAX": REST_GYRO_MAX,
        "STREAM_RATE_HZ": STREAM_RATE_HZ, "STREAM_SPEED": STREAM_SPEED,
        "HOMING_SPEED": HOMING_SPEED, "SETTLE_S": SETTLE_S, "REST_WINDOW_S": REST_WINDOW_S,
        "REST_TIMEOUT_S": REST_TIMEOUT_S,
        "SLEW_RAD_S": SLEW_RAD_S, "SIM_IMU_LATENCY_S": SIM_IMU_LATENCY_S,
        "PEN_ON_M": base.PEN_ON_M, "FSR_UMBRAL_N": base.FSR_UMBRAL_N,
        "SIG_FSR_N": base.SIG_FSR_N, "SIG_FSR_MV": SIG_FSR_MV,
        "LIMITES_FILTRO": base.LIMITES_FILTRO, "RENDER_HZ": base.RENDER_HZ,
        "RITMO_MARGEN": RITMO_MARGEN, "ESPERA_INICIO_S": ESPERA_INICIO_S,
        "PAUSA_PASES_S": PAUSA_PASES_S, "COLA_S": COLA_S,
        "BARRIDO_AMP_DEG": list(BARRIDO_AMP_DEG), "BARRIDO_PERIODO_S": BARRIDO_PERIODO_S,
    }


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--arm", choices=("dry", "real"), default="dry",
                    help="dry = DryRunArm con el atraso medido (defecto); real = pymycobot")
    ap.add_argument("--arm-port", default=None, help="p.ej. COM6; obligatorio con --arm real")
    ap.add_argument("--imu", choices=("sim", "real"), default="sim",
                    help="sim = LiveSimSensor sobre la planta (defecto); real = Teensy")
    ap.add_argument("--imu-port", default=cfg.imu.port, help=f"defecto {cfg.imu.port}")
    ap.add_argument("--plant-delay", action="store_true",
                    help=f"la planta ve la consigna atrasada {cfg.imu.arm_lag_s} s (arm_lag_s)")
    ap.add_argument("--slew", type=float, default=SLEW_RAD_S,
                    help=f"tope de la consigna en rad/s (defecto {SLEW_RAD_S};"
                         f" maximo {SLEW_MAX_REAL} con el brazo real)")
    ap.add_argument("--prop", choices=PROPS, default="none",
                    help="fsr = el adaptador del FSR y el piso como mapa; fsr_escaleras ="
                         " lo mismo con las escaleras reales medidas. El FSR entra al"
                         " filtro (EKFFSR) como ON/OFF")
    ap.add_argument("--sin-fsr", action="store_true",
                    help="con --prop fsr/fsr_escaleras: el filtro tiene el mapa pero NO"
                         " recibe el FSR. La falsificacion: el estimado entra al solido y"
                         " nadie lo saca")
    ap.add_argument("--fsr-umbral-mv", type=float, default=FSR_UMBRAL_MV,
                    help=f"con --imu real: umbral ON del FSR en mV sobre el reposo"
                         f" (defecto {FSR_UMBRAL_MV:g}, NO medido en el brazo). En el"
                         f" ensayo el umbral es {base.FSR_UMBRAL_N:g} N")
    ap.add_argument("--no-plots", action="store_true", help="sin los graficos en vivo")
    ap.add_argument("--no-panel", action="store_true", help="sin el panel de control")
    ap.add_argument("--no-save", action="store_true", help="no guardar la sesion")
    ap.add_argument("--guardar", action="store_true",
                    help="guardar tambien un ensayo sin hardware (--arm dry --imu sim)")
    ap.add_argument("--trayectoria", default=None,
                    help="plan de banco: 'barrido' (T0, sin contacto) o un CSV t,j1..j4 en"
                         " grados API, p.ej. data/processed/plan_escaleras.csv. Las teclas"
                         " de junta no mueven; X o home lo abortan")
    ap.add_argument("--repeticiones", type=int, default=1,
                    help="pases del plan, volviendo a home entre pases (defecto 1)")
    ap.add_argument("--lectura-hz", type=float, default=LECTURA_HZ,
                    help=f"get_angles en un hilo, redondeado a 25/n Hz (defecto {LECTURA_HZ:g})")
    ap.add_argument("--sin-lectura", action="store_true",
                    help="no leer el brazo durante el lazo (la sesion no se puede evaluar)")
    ap.add_argument("--leer-is-moving", action="store_true",
                    help="pedir tambien is_moving cada 1 s. Apagado por defecto: un pedido"
                         " que falla traba el lazo ~0.2 s (registro_teleop_real.py)")
    args = ap.parse_args(argv)

    con_fsr = args.prop in base.FSR_PROPS
    if args.sin_fsr and not con_fsr:
        ap.error(f"--sin-fsr solo tiene sentido con --prop {' / '.join(base.FSR_PROPS)}")
    if args.fsr_umbral_mv <= 0.0:
        ap.error("--fsr-umbral-mv tiene que ser > 0")
    real_arm = args.arm == "real"
    if real_arm and not args.arm_port:
        ap.error("--arm real necesita --arm-port (p.ej. COM6)")
    if con_fsr:
        print(f"prop: {args.prop} ({base.PROP_MODELS[args.prop].name}). Es el MAPA del"
              " filtro; su dinamica sigue sin contacto.")
        fuente = "el <touch> de la planta" if args.imu == "sim" else FSR_KEY
        umbral = (f"{base.FSR_UMBRAL_N:g} N" if args.imu == "sim"
                  else f"{args.fsr_umbral_mv:g} mV")
        print("FSR: " + ("NO se le da al filtro (--sin-fsr)." if args.sin_fsr else
                         f"entra al EKFFSR como ON/OFF ({fuente}), umbral {umbral}"
                         " sobre el reposo."))
    jmap = jmap_with_envelope(real_arm)     # con el brazo real, antes de pedir 'si'
    tray = None
    if args.trayectoria is not None:
        # Antes de pedir 'si', como la envolvente: un plan que no pasa no
        # tiene que llegar a abrir el puerto.
        tray = cargar_trayectoria(args.trayectoria, jmap, args.slew, args.repeticiones)
        d_min = revisar_trayectoria(tray, args.prop)
        print(f"trayectoria {tray.nombre}: {len(tray.t)} puntos, {tray.duracion:.1f} s de"
              f" plan, ritmo {tray.ritmo:.3f} ({tray.duracion / tray.ritmo:.1f} s por pase),"
              f" {tray.repeticiones} pase(s)"
              + ("" if np.isnan(d_min) else
                 f"; distancia minima cupula-solido en el MODELO {d_min * 1e3:.1f} mm"))
    elif args.repeticiones != 1:
        ap.error("--repeticiones solo tiene sentido con --trayectoria")
    hardware = real_arm or args.imu == "real"
    guardar = (hardware or args.guardar) and not args.no_save
    carpeta = (repo_root() / "data" / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S")
               if guardar else None)
    if real_arm:
        print(CHECKLIST + (CHECKLIST_FSR if con_fsr else ""))
        if input("  Escribi 'si' para seguir: ").strip().lower() != "si":
            print("cancelado, nada se movio")
            return 1
        arm: ArmInterface = MyPalletizerArm(args.arm_port, jmap, speed=STREAM_SPEED,
                                            blocking_send=False)
    else:
        arm = DryRunArm(jmap, latency_s=cfg.imu.arm_lag_s)

    with arm:
        teleop = TeleopReal(
            arm=arm, real_arm=real_arm, imu=args.imu, imu_port=args.imu_port,
            plant_delay_s=cfg.imu.arm_lag_s if args.plant_delay else 0.0,
            slew_rad_s=args.slew, prop=args.prop, fsr=con_fsr and not args.sin_fsr,
            fsr_umbral_mv=args.fsr_umbral_mv, trayectoria=tray,
        )
        registro = None
        try:
            teleop.prepare()
            print(f"sesgo de reposo valido ({teleop.cal.note}); t0 fijado, arranca el lazo")
            # El lector se crea ANTES del registro (que guarda su tasa) pero
            # arranca DESPUES: `RegistroReal` pide la version del firmware por
            # el mismo puerto, y el homing ya leyo sin el.
            if not args.sin_lectura:
                from registro_teleop_real import LectorBrazo

                teleop.lector = LectorBrazo(arm, teleop.arm_lock, hz=args.lectura_hz,
                                            periodo_envio=1.0 / STREAM_RATE_HZ,
                                            t0=teleop.t0, reloj=teleop.clock,
                                            lentos=("is_moving",) if args.leer_is_moving
                                            else (),
                                            ultimo_envio=lambda: teleop.t_fin_envio)
            if carpeta is not None:
                from registro_teleop_real import RegistroReal

                registro = RegistroReal(carpeta, teleop, args=vars(args), argv=sys.argv,
                                        constantes=constantes(), raiz=repo_root())
                print(f"grabando la sesion en {carpeta}")
            if teleop.lector is not None:
                teleop.lector.start()
                print(f"leyendo el brazo a {teleop.lector.hz:.2f} Hz"
                      f" (lentos: {', '.join(teleop.lector.lentos) or 'ninguno'})")
            run(teleop, with_plots=not args.no_plots, with_panel=not args.no_panel,
                registro=registro)
        finally:
            # Primero el lector: tiene que soltar el candado antes de que el
            # `with arm` cierre el puerto.
            if teleop.lector is not None:
                teleop.lector.parar()
            if teleop.faulted is None:
                teleop.fault("salida")
            if teleop.imu_kind == "real":
                teleop.sensor.stop()
            if carpeta is not None and teleop.runner is not None:
                where = teleop.save(carpeta)
                if registro is not None:
                    registro.cerrar(teleop, teleop.faulted)
                print(f"sesion guardada en {where}")

    runner = teleop.runner
    print(f"\n=== teleop real (arm = {args.arm}, imu = {args.imu},"
          f" plant_delay = {teleop.plant_delay_s} s, prop = {args.prop}"
          f"{', sin FSR' if args.sin_fsr else ''}) ===")
    print(f"{runner.steps if runner else 0} predicts, {teleop.applied} actualizaciones,"
          f" {runner.discarded if runner else 0} descartadas, {len(teleop.sent)} consignas."
          f" Motivo de fin: {teleop.faulted}")
    if con_fsr:
        print(f"contacto: {teleop.n_on} correcciones ON, {teleop.n_off} OFF")
    if teleop.lector is not None:
        lr = teleop.lector.resumen()
        print(f"lecturas del brazo: {lr['ok']} buenas, {lr['fallas']} fallas,"
              f" {lr['excepciones']} excepciones")
    if tray is not None:
        print(f"trayectoria: {teleop.tray_estado}, pase {teleop.tray_pase}/{tray.repeticiones},"
              f" {teleop.tray_recortes} ticks recortados, {teleop.tray_frenados} frenados"
              " por la rampa")
    if teleop.nis:
        rep = consistency_report(np.asarray(teleop.nis), nz=int(teleop.imu_rows.size),
                                 warmup_fraction=0.5)
        print(rep.summary())
    print(
        "\nQue significa: la PLANTA es un modelo de la CONSIGNA, no la verdad -- en\n"
        "hardware no hay verdad. Sin --plant-delay el fantasma va ~0.4 s atras de\n"
        "ella en movimiento por el atraso de transporte del brazo, no por el filtro.\n"
        "Sobre datos reales fuera de linea este filtro dio NIS mediana 29 contra el\n"
        "objetivo 12; en vivo, con sellos de llegada, esperalo peor. `descartadas`\n"
        "distinto de 0 es lo primero que hay que mirar."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

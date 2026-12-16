"""El banco del FSR: rehace una sesion grabada con y sin FSR y la mide contra el brazo.

    python scripts/analizar_sesion_real.py data/sessions/<fecha>
    python scripts/analizar_sesion_real.py data/sessions/A data/sessions/B   # tabla conjunta
    python scripts/analizar_sesion_real.py <dir> --variar umbral=30,50,100 mapa_mm=-6,-3
    python scripts/analizar_sesion_real.py <dir> --variar acc=completo,gravedad
    python scripts/analizar_sesion_real.py <dir> --exportar-trayectoria piso.csv

LEE la carpeta de una sesion de `demo_teleop_real.py` grabada con
`registro_teleop_real.py` (formato 1: `meta.json` + CSVs). Las sesiones
anteriores al 2026-12-14 no tienen registro y no se pueden analizar.

1. REHACE el filtro. Con `demo_teleop_real.construir_filtro` -- la MISMA funcion
   del lazo en vivo -- y, tick por tick, las mediciones que entraron en ese tick
   (`muestras.csv`) y su instante (`ticks.csv`). El reloj del runner es el del
   tick, asi que es aritmetica: la configuracion de la sesion tiene que dar el
   `x` grabado BIT A BIT. Si no, el analisis para y dice en que tick se separo
   (cambio el codigo o la configuracion desde la sesion). Solo despues de pasar
   esa compuerta se rehace con las otras configuraciones:

     sin_fsr   EKFFSR con `fila_fsr=None` y la medicion SIN la fila del FSR:
               exactamente `EKF`. (No basta `fila_fsr=None`: con la fila
               adentro, `EKF.update` tomaria los mV como innovacion.)
     con_fsr   la de la sesion, si la sesion tenia el FSR.
     variantes `--variar clave=v1,v2`, una clave por vez sobre `con_fsr`:
               `umbral` (en la unidad de la fila), `pen_on` (m) y `mapa_mm`
               (sube o baja todos los solidos del mapa, mm). Tambien, sin
               FSR, `huber` y `acc` (`acc=completo,gravedad`: el acelerometro
               del filtro, ver `demo_teleop_real.ACC_MODELO`).

   Las dos corren sobre los MISMOS datos: la diferencia es el FSR y nada mas.
   Dos sesiones en vivo diferirian tambien en el ruido y en el tiempo.

2. LA REFERENCIA es el brazo: cada `get_angles` bueno de `brazo.csv`, sellado
   en el punto medio entre pedido y respuesta. Con el mapa de MuJoCo da la
   distancia con signo cupula-solido de la pose LEIDA (`d_ref`) y la posicion
   del efector. NO es verdad: son los potenciometros de los servos, con una
   latencia que no se conoce (por eso el error se informa tambien al mejor
   desfase). `act` sale de la igualdad del paralelogramo
   (`demo_teleop_real.qpos_de_juntas`).

3. MIDE, por configuracion: error de juntas y del efector contra la lectura
   (libre y cerca del contacto), penetracion del estimado (`d_est`) contra la
   de la lectura, NIS (mediana, media, p95; cerca y lejos de los contactos),
   NEES de juntas con el bloque ENTERO de P y su cobertura 2 sigma, y las
   correcciones de contacto. Y, sin depender de la configuracion: el FSR
   contra `d_ref` (matriz de confusion fuera de una banda, latencia de inicio,
   `d_ref` en cada inicio -- su mediana estima cuanto esta corrido el mapa) y
   la salud de la sesion (ticks, IMU, lecturas, `send_ms`).

4. FALSIFICACION, en cada corrida: si en `con_fsr` ninguna lectura del FSR
   corrigio nada (ni ON, ni OFF con el estimado adentro), `sin_fsr` y `con_fsr`
   tienen que ser bit a bit iguales. Si difieren igual, la comparacion esta
   inventando una diferencia y los numeros de abajo no valen.

Escribe `<dir>/analisis/`: `reporte.txt`, `metricas.json` y, con matplotlib,
tres PNG. Castellano, como los scripts. No pasa por CI: correr `ruff` a mano.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import demo_teleop_real as dr
import mujoco as mj
import numpy as np
from registro_teleop_real import cargar_sesion

from erp.analysis import (
    confusion_contacto,
    episodios,
    error_juntas,
    interpolar,
    latencias_inicio,
    mejor_desfase,
    nees_juntas,
    nis_por_ventana,
    resumen_penetracion,
)
from erp.core.types import Measurement
from erp.estimators import EKFFSR
from erp.fusion import FilterRunner
from erp.io.config import load_config
from erp.sim.dynamics import MujocoContactGeometry

BANDA_M = 2e-3           # frontera no puntuada de la matriz de confusion
CERCA_M = 5e-3           # "cerca del contacto": d_ref por debajo de esto
VENTANA_NIS_S = 0.5      # NIS "cerca" de un inicio de contacto
VENTANA_INICIO_S = 1.0   # inicios del FSR y de la referencia que se emparejan
MAX_DESFASE_S = 0.5


@dataclass
class Config:
    """Una configuracion del filtro para rehacer la sesion."""

    nombre: str
    fsr: bool
    umbral: float | None = None
    pen_on: float | None = None
    mapa_m: float = 0.0
    # Huber del update (`EKF.huber`). "sesion" = el que grabo la sesion (None en
    # las anteriores al 2026-12-14); 0 en `--variar huber=0` = sin Huber.
    huber: float | str | None = "sesion"
    # Acelerometro del filtro (`MujocoDynamics(acelerometro=)`). "sesion" = el que
    # grabo la sesion ("completo" en las anteriores al 2026-12-15).
    acc: str = "sesion"


@dataclass
class Rehecho:
    """Lo que produjo una configuracion. Tiempos absolutos, s."""

    config: Config
    t_x: Any                 # (n_ticks,) instante que DESCRIBE x: t0 + pasos * dt
    x: Any                   # (n_ticks, nx)
    Pqq: Any                 # (n_ticks, 3, 3) bloque de posicion de juntas
    d_est: Any               # (n_ticks,) m, NaN sin mapa
    t_nis: Any
    nis: Any
    contactos: list[tuple[float, Any]] = field(default_factory=list)
    descartadas: int = 0
    geo: Any = None


def rehacer(meta: dict[str, Any], tablas: dict[str, Any], c: Config) -> Rehecho:
    """Corre el filtro de `c` sobre las mediciones grabadas, tick por tick."""
    cfg = load_config()
    f = dr.construir_filtro(cfg, prop=meta["prop"], fsr=c.fsr, imu_kind=meta["imu"],
                            umbral=c.umbral if c.umbral is not None else meta["umbral_fsr"],
                            pen_on=c.pen_on, desplazar_mapa_m=c.mapa_m,
                            horizonte_s=float(meta["horizonte_s"]),
                            huber=((meta.get("constantes") or {}).get("HUBER_K")
                                   if c.huber == "sesion" else c.huber),
                            acelerometro=(acc_de_sesion(meta) if c.acc == "sesion" else c.acc))
    ticks, mu = tablas["ticks"], tablas["muestras"]
    t0 = float(meta["t0"])
    if not np.isclose(f.horizon, meta["horizonte_s"]):
        raise SystemExit(f"horizonte {f.horizon} != {meta['horizonte_s']} de la sesion")
    reloj = {"t": t0}
    runner = FilterRunner(f.ekf, t0=t0, buffer_horizon=f.horizon,
                          clock=dr._FnClock(lambda: reloj["t"]), record=False)
    aplicadas = dr.envolver_update(f.ekf, lambda: runner.steps)
    n = int(f.sensor_rows.size)
    zcols = [f"z_{i}" for i in range(n)]
    if any(k not in mu for k in zcols):
        raise SystemExit(f"{c.nombre}: la sesion no tiene {n} columnas de medicion")
    Z = np.column_stack([mu[k] for k in zcols]) if len(mu["tick"]) else np.zeros((0, n))
    tick_m = mu["tick"].astype(int)
    t_m = mu["t_muestra"]
    t_ticks = ticks["t"]
    nt = t_ticks.size
    lo = np.searchsorted(tick_m, np.arange(nt), side="left")
    hi = np.searchsorted(tick_m, np.arange(nt), side="right")
    x = np.empty((nt, f.nx))
    Pqq = np.empty((nt, 3, 3))
    d_est = np.full(nt, np.nan)
    t_x = np.empty(nt)
    t_nis: list[float] = []
    nis: list[float] = []
    contactos: list[tuple[float, Any]] = []
    for k in range(nt):
        reloj["t"] = float(t_ticks[k])
        for i in range(lo[k], hi[k]):
            runner.ingest(Measurement(z=Z[i], timestamp=float(t_m[i]), rows=f.sensor_rows,
                                      R=f.sensor_R, source="rehecho"))
        runner.advance_to_safe(reloj["t"])
        for paso, _, _, v in aplicadas:
            t_nis.append(t0 + paso * f.dt)
            nis.append(v)
        aplicadas.clear()
        x[k] = f.ekf.x
        Pqq[k] = f.ekf.P[:3, :3]
        t_x[k] = t0 + runner.steps * f.dt
        if f.geo is not None:
            d_est[k] = f.geo.distance(f.ekf.x)[0]
        if isinstance(f.ekf, EKFFSR):
            contactos.extend((t0 + ct.paso * f.dt, ct) for ct in f.ekf.tomar_contactos())
    return Rehecho(config=c, t_x=t_x, x=x, Pqq=Pqq, d_est=d_est, t_nis=np.array(t_nis),
                   nis=np.array(nis), contactos=contactos, descartadas=runner.discarded,
                   geo=f.geo)


def acc_de_sesion(meta: dict[str, Any]) -> str:
    """El acelerometro con que corrio la sesion: "completo" si no lo grabo."""
    return str((meta.get("constantes") or {}).get("ACC_MODELO", "completo"))


def compuerta(meta: dict[str, Any], tablas: dict[str, Any], r: Rehecho) -> float:
    """max |x rehecho - x grabado|. Tiene que ser 0.0 exacto."""
    ticks = tablas["ticks"]
    xg = np.column_stack([ticks[f"x_{i}"] for i in range(int(meta["nx"]))])
    dif = np.abs(r.x - xg)
    peor = float(dif.max()) if dif.size else 0.0
    if peor != 0.0:
        k = int(np.flatnonzero(dif.max(axis=1) > 0.0)[0])
        raise SystemExit(
            f"el rehecho NO reproduce la sesion: max |dx| = {peor:.3e}, primer tick distinto"
            f" {k} de {len(dif)}. Cambio el codigo o la configuracion desde que se grabo"
            f" (git de la sesion: {meta['git'].get('commit', '?')[:8]}, diff"
            f" {meta['git'].get('diff_sha256', '?')[:8]}). Nada de lo que sigue valdria."
        )
    return peor


@dataclass
class Referencia:
    """La pose leida del brazo y lo que el mapa dice de ella."""

    t: Any          # (m,) s, punto medio pedido-respuesta
    q: Any          # (m, 3) rad del modelo
    qpos: Any       # (m, nv)
    n_fallas: int
    ida_vuelta: Any  # (m_todas,) s, respuesta - pedido


def referencia(meta: dict[str, Any], tablas: dict[str, Any]) -> Referencia:
    b = tablas["brazo"]
    es_ang = b["tipo"] == "angulos" if b["tipo"].dtype.kind == "U" else np.ones(0, bool)
    ok = es_ang & (b["ok"] == 1)
    api = np.column_stack([b[f"v_{i}"][ok] for i in range(4)])
    q = dr.JMAP.to_model_rad(api) if ok.any() else np.zeros((0, 3))
    t = 0.5 * (b["t_pedido"][ok] + b["t_respuesta"][ok])
    rt = (b["t_respuesta"] - b["t_pedido"])[es_ang]
    return Referencia(t=t, q=q, qpos=dr.qpos_de_juntas(q, float(meta["c_tendon"])),
                      n_fallas=int(np.sum(es_ang & (b["ok"] != 1))), ida_vuelta=rt)


class Mapa:
    """El mapa de una configuracion, para evaluar poses: distancia y efector."""

    def __init__(self, meta: dict[str, Any], mapa_m: float, nx: int) -> None:
        plant_xml = dr.resolve_repo_path(*dr.base.PROP_MODELS[meta["prop"]].parts)
        self.model, self.data = dr.cargar_mapa(plant_xml, mapa_m)
        self.nv = int(self.model.nv)
        self.nx = nx
        self.geo = (MujocoContactGeometry(self.model, self.data, nx=nx)
                    if meta["prop"] in dr.base.FSR_PROPS else None)
        self.sitio = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "efector")

    def distancia(self, qpos: Any) -> Any:
        if self.geo is None:
            return np.full(len(qpos), np.nan)
        x = np.zeros(self.nx)
        out = np.empty(len(qpos))
        for i, qp in enumerate(qpos):
            x[: self.nv] = qp
            out[i] = self.geo.distance(x)[0]
        return out

    def efector(self, qpos: Any) -> Any:
        """(m, 3) m, posicion mundo del sitio `efector` (la cupula con FSR)."""
        if self.sitio < 0:
            return np.full((len(qpos), 3), np.nan)
        out = np.empty((len(qpos), 3))
        for i, qp in enumerate(qpos):
            self.data.qpos[: self.nv] = qp
            mj.mj_kinematics(self.model, self.data)
            out[i] = self.data.site_xpos[self.sitio]
        return out


def _p(v: Any, q: float) -> float:
    a = np.asarray(v, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def fsr_leido(meta: dict[str, Any], tablas: dict[str, Any]) -> tuple[Any, Any] | None:
    """(t, lectura sin el reposo) de cada muestra, o None si la sesion no tenia FSR."""
    if not meta["fsr"]:
        return None
    mu = tablas["muestras"]
    col = f"z_{len(meta['filas_sensor']) - 1}"
    return mu["t_muestra"], mu[col]


def medir(meta: dict[str, Any], tablas: dict[str, Any], r: Rehecho, ref: Referencia,
          mapa: Mapa, fsr: tuple[Any, Any] | None, desfase: float) -> dict[str, Any]:
    """Las metricas de una configuracion contra la referencia."""
    m: dict[str, Any] = {"config": r.config.__dict__, "descartadas": r.descartadas}
    nv = int(meta["nv"])
    d_ref = mapa.distancia(ref.qpos)
    # El estimado en los sellos de la referencia, corrido `desfase`.
    for nombre, dsf in (("cero", 0.0), ("mejor", desfase)):
        e = error_juntas(ref.t, ref.q, r.t_x, r.x[:, :3], desfase=dsf)
        m[f"error_juntas_{nombre}"] = {
            "desfase_s": dsf, "n": int(e.err.shape[0]),
            "rms_grados": np.rad2deg(e.rms).tolist(),
            "max_grados": np.rad2deg(e.max_abs).tolist(),
            "rms_total_grados": float(np.rad2deg(e.rms_total)),
        }
    xi = interpolar(ref.t - desfase, r.t_x, r.x[:, :nv])
    ok = np.all(np.isfinite(xi), axis=1)
    err = xi[ok, :3] - ref.q[ok]
    zonas = {"libre": d_ref[ok] > CERCA_M, "cerca": d_ref[ok] <= CERCA_M}
    if not np.isfinite(d_ref).any():
        zonas = {"todo": np.ones(int(ok.sum()), bool)}
    m["error_por_zona_grados"] = {
        z: {"n": int(s.sum()),
            "rms": np.rad2deg(np.sqrt(np.mean(err[s] ** 2, axis=0))).tolist() if s.any() else None}
        for z, s in zonas.items()
    }
    p_est, p_ref = mapa.efector(xi[ok]), mapa.efector(ref.qpos[ok])
    de = (p_est - p_ref) * 1e3
    m["efector_mm"] = {"rms": float(np.sqrt(np.mean(np.sum(de**2, axis=1)))) if len(de) else None,
                       "p95": _p(np.linalg.norm(de, axis=1), 95),
                       "rms_vertical": float(np.sqrt(np.mean(de[:, 2] ** 2))) if len(de) else None}
    # NEES de juntas con el bloque entero de P, en el tick mas cercano.
    k = np.clip(np.searchsorted(r.t_x, ref.t[ok] - desfase), 0, len(r.t_x) - 1)
    nees, cob = nees_juntas(err, r.Pqq[k])
    m["nees_juntas"] = {"mediana": _p(nees, 50),
                        "media": float(np.mean(nees)) if nees.size else None,
                        "objetivo_mediana": 2.37, "cobertura_2sigma": cob.tolist()}
    # NIS.
    m["nis"] = {"n": int(r.nis.size), "mediana": _p(r.nis, 50), "p95": _p(r.nis, 95),
                "media": float(np.mean(r.nis)) if r.nis.size else None,
                "objetivo": len(meta["filas_imu"])}
    if fsr is not None:
        t_f, v_f = fsr
        umbral = r.config.umbral if r.config.umbral is not None else float(meta["umbral_fsr"])
        inicios = [a for a, _ in episodios(t_f, v_f > umbral)]
        cerca, lejos = nis_por_ventana(r.t_nis, r.nis, inicios, VENTANA_NIS_S)
        m["nis"]["cerca_contacto_mediana"] = _p(cerca, 50)
        m["nis"]["lejos_contacto_mediana"] = _p(lejos, 50)
    # Penetracion: del estimado contra la de la pose leida, en los sellos leidos.
    if mapa.geo is not None and ok.any():
        d_est_ref = mapa.distancia(xi[ok])
        rp = resumen_penetracion(ref.t[ok], d_est_ref, d_ref[ok])
        m["penetracion"] = {k2: float(v) if isinstance(v, float) else v
                            for k2, v in rp.__dict__.items()}
        m["penetracion"]["max_d_est_ticks_mm"] = float(-np.nanmin(np.r_[r.d_est, 0.0]) * 1e3)
    # Correcciones de contacto que aplico este filtro.
    on = [c for _, c in r.contactos if c.en_contacto and c.innovacion is not None]
    off = [c for _, c in r.contactos if not c.en_contacto and c.innovacion is not None]
    m["correcciones"] = {
        "on": len(on), "off": len(off),
        "innovacion_on_mm_mediana": _p([c.innovacion * 1e3 for c in on], 50),
        "d_antes_on_mm_mediana": _p([c.d_antes * 1e3 for c in on], 50),
        "nis_on_mediana": _p([c.nis for c in on], 50),
    }
    return m


def medir_fsr(meta: dict[str, Any], ref: Referencia, mapa: Mapa,
              fsr: tuple[Any, Any] | None) -> dict[str, Any] | None:
    """El FSR contra la pose leida. No depende del filtro."""
    if fsr is None or mapa.geo is None or ref.t.size == 0:
        return None
    t_f, v_f = fsr
    umbral = float(meta["umbral_fsr"])
    d_ref = mapa.distancia(ref.qpos)
    # La lectura del FSR MAS CERCANA a cada lectura del brazo (20 contra 12.5 Hz).
    j = np.clip(np.searchsorted(t_f, ref.t), 1, len(t_f) - 1)
    j = np.where(np.abs(t_f[j - 1] - ref.t) < np.abs(t_f[j] - ref.t), j - 1, j)
    cerca = np.abs(t_f[j] - ref.t) <= 0.05
    on_ref = v_f[j] > umbral
    cm = confusion_contacto(on_ref[cerca], d_ref[cerca], banda=BANDA_M)
    inicios_f = np.array([a for a, _ in episodios(t_f, v_f > umbral)])
    inicios_r = np.array([a for a, _ in episodios(ref.t, d_ref <= 0.0)])
    lat = latencias_inicio(inicios_f, inicios_r, VENTANA_INICIO_S)
    # d_ref en cada inicio del FSR: la lectura del brazo mas cercana.
    d_on = (np.array([d_ref[int(np.argmin(np.abs(ref.t - t)))] for t in inicios_f])
            if inicios_f.size else np.zeros(0))
    return {
        "umbral": umbral, "unidad": meta["unidad_fsr"], "banda_mm": BANDA_M * 1e3,
        "confusion": {"vp": cm.vp, "fp": cm.fp, "vn": cm.vn, "fn": cm.fn,
                      "frontera": cm.frontera, "sin_ref": cm.sin_ref,
                      "precision": cm.precision, "sensibilidad": cm.sensibilidad},
        "inicios_fsr": int(inicios_f.size), "inicios_ref": int(inicios_r.size),
        "latencia_inicio_s_mediana": _p(lat, 50),
        "d_ref_en_inicio_mm": {"mediana": _p(d_on * 1e3, 50), "p10": _p(d_on * 1e3, 10),
                               "p90": _p(d_on * 1e3, 90)},
        "d_ref_min_mm": float(np.nanmin(d_ref) * 1e3),
    }


def salud(meta: dict[str, Any], tablas: dict[str, Any], ref: Referencia) -> dict[str, Any]:
    ticks, mu, cons = tablas["ticks"], tablas["muestras"], tablas["consignas"]
    dt_tick = np.diff(ticks["t"]) * 1e3
    dt_imu = np.diff(mu["t_muestra"]) * 1e3 if mu["t_muestra"].size > 1 else np.zeros(0)
    dur = float(ticks["t"][-1] - ticks["t"][0]) if ticks["t"].size > 1 else float("nan")
    lect = meta.get("lector") or {}
    return {
        "duracion_s": dur,
        "tick_ms": {"p50": _p(dt_tick, 50), "p99": _p(dt_tick, 99), "max": _p(dt_tick, 100)},
        "calculo_ms": {"p50": _p(ticks["ms_calculo"], 50), "p99": _p(ticks["ms_calculo"], 99)},
        "imu": {"hz": mu["t_muestra"].size / dur if dur > 0 else None,
                "hueco_max_ms": _p(dt_imu, 100), "descartadas": int(ticks["descartadas"][-1])},
        "lectura": {"buenas": int(ref.t.size), "fallas": ref.n_fallas,
                    "hz": ref.t.size / dur if dur > 0 else None,
                    "ida_vuelta_ms": {"p50": _p(ref.ida_vuelta * 1e3, 50),
                                      "p99": _p(ref.ida_vuelta * 1e3, 99)},
                    "excepciones": lect.get("excepciones"), "errores": lect.get("errores")},
        "consignas": {"n": int(cons["t"].size),
                      "hz": cons["t"].size / dur if dur > 0 else None,
                      "send_ms": {"p50": _p(cons["send_ms"], 50), "p99": _p(cons["send_ms"], 99),
                                  "max": _p(cons["send_ms"], 100)}},
        "lentos": _lentos(tablas["brazo"]),
        "trabas": _trabas(tablas),
    }


def _trabas(tablas: dict[str, Any], umbral_ms: float = 50.0) -> dict[str, Any]:
    """Los `send` lentos y la lectura del brazo detras de la que esperaron.

    Un `send` espera el candado del brazo mientras `LectorBrazo` tiene una
    lectura en curso; una lectura sin respuesta lo tiene ~0.2 s, y ese rato el
    tick de Qt no avanza: el lazo "anda a los saltos". Por cada `send` de mas
    de `umbral_ms`, la lectura que se superpone con el y tardo mas, por tipo y
    si contesto. Tambien cuantos ticks lentos tuvieron un `send` lento: si son
    todos, la traba es el puerto y no el calculo ni el dibujo. Asi se encontro
    `get_error_information` en `20261214-144513`.
    """
    c, b, tk = tablas["consignas"], tablas["brazo"], tablas["ticks"]
    sm = c["send_ms"]
    lentos = np.flatnonzero(sm > umbral_ms)
    causa: dict[str, int] = {}
    rt = b["t_respuesta"] - b["t_pedido"]
    for i in lentos:
        t_a, t_b = c["t"][i], c["t"][i] + sm[i] * 1e-3
        sobre = np.flatnonzero((b["t_pedido"] <= t_b) & (b["t_respuesta"] >= t_a))
        if sobre.size == 0:
            clave = "ninguna lectura"
        else:
            k = sobre[int(np.argmax(rt[sobre]))]
            clave = f"{b['tipo'][k]} {'ok' if b['ok'][k] == 1 else 'FALLO'}"
        causa[clave] = causa.get(clave, 0) + 1
    ticks_lentos = set(np.flatnonzero(tk["ms_calculo"] > umbral_ms))
    con_send = ticks_lentos & set(c["tick"][lentos].astype(int))
    return {"umbral_ms": umbral_ms, "sends_lentos": int(lentos.size), "detras_de": causa,
            "ticks_lentos": len(ticks_lentos), "ticks_lentos_con_send_lento": len(con_send)}


def _lentos(b: dict[str, Any]) -> dict[str, Any]:
    """`is_moving` / `get_error_information`: cuantas lecturas y que valores."""
    if b["tipo"].dtype.kind != "U":
        return {}
    out: dict[str, Any] = {}
    for tipo in ("is_moving", "get_error_information"):
        s = (b["tipo"] == tipo) & (b["ok"] == 1)
        if s.any():
            vals, cuenta = np.unique(b["v_0"][s], return_counts=True)
            out[tipo] = {str(int(v)): int(c) for v, c in zip(vals, cuenta, strict=True)}
    return out


def _fila(nombre: str, m: dict[str, Any]) -> str:
    ej = m["error_juntas_mejor"]
    pen = m.get("penetracion", {})
    co = m["correcciones"]
    ef = m["efector_mm"]
    rms = float("nan") if ef["rms"] is None else ef["rms"]
    rz = float("nan") if ef["rms_vertical"] is None else ef["rms_vertical"]
    return (f"  {nombre:<22} err {ej['rms_total_grados']:6.2f} deg  efector"
            f" {rms:6.1f} mm (z {rz:5.1f})"
            f"  pen max {pen.get('max_pen_est_mm', float('nan')):5.1f} mm exceso"
            f" {pen.get('max_exceso_mm', float('nan')):5.1f} mm  NIS med {m['nis']['mediana']:8.2f}"
            f"  NEES med {m['nees_juntas']['mediana']:8.2f}  ON {co['on']:3d} OFF {co['off']:3d}")


def reporte(carpeta: Path, meta: dict[str, Any], res: dict[str, Any]) -> str:
    L = [f"sesion {carpeta.name}  ({meta['fecha']}, git {meta['git'].get('commit', '?')[:8]})",
         f"  brazo {meta['brazo']['nombre']}  imu {meta['imu']}  prop {meta['prop']}"
         f"  fsr {'si' if meta['fsr'] else 'no'}",
         f"  trayectoria {(meta['trayectoria'] or {}).get('nombre', 'teleop a mano')}",
         f"  compuerta: rehecho bit a bit, max |dx| = {res['compuerta']:.1e}",
         f"  desfase (mejor, con la config de la sesion): {res['desfase_s'] * 1e3:.0f} ms"
         + ("  (el ESTIMADO va detras del brazo)" if res["desfase_s"] < 0
            else "  (la lectura llega tarde)"),
         "", "POR CONFIGURACION (error al mejor desfase; contra la LECTURA del brazo):"]
    for nombre, m in res["configs"].items():
        L.append(_fila(nombre, m))
    if res.get("falsificacion"):
        L += ["", f"FALSIFICACION: {res['falsificacion']}"]
    if res.get("fsr"):
        f = res["fsr"]
        c = f["confusion"]
        di = f["d_ref_en_inicio_mm"]
        L += ["", f"FSR contra la pose leida (umbral {f['umbral']:g} {f['unidad']}, banda"
                  f" {f['banda_mm']:g} mm):",
              f"  VP {c['vp']}  FP {c['fp']}  VN {c['vn']}  FN {c['fn']}  frontera {c['frontera']}"
              f"  precision {c['precision']:.2f}  sensibilidad {c['sensibilidad']:.2f}",
              f"  inicios: FSR {f['inicios_fsr']}, referencia {f['inicios_ref']}; latencia"
              f" mediana {f['latencia_inicio_s_mediana'] * 1e3:.0f} ms",
              f"  d_ref en cada inicio del FSR: mediana {di['mediana']:.1f} mm"
              f" (p10 {di['p10']:.1f}, p90 {di['p90']:.1f})"
              "  -- lejos de 0 = el mapa esta corrido; probar --variar mapa_mm=<-mediana>"]
    s = res["salud"]
    sm = s["consignas"]["send_ms"]
    L += ["", "SALUD:",
          f"  {s['duracion_s']:.1f} s; tick p50 {s['tick_ms']['p50']:.1f}"
          f" p99 {s['tick_ms']['p99']:.1f}"
          f" max {s['tick_ms']['max']:.1f} ms; calculo p99 {s['calculo_ms']['p99']:.1f} ms",
          f"  IMU {s['imu']['hz'] or 0:.1f} Hz, hueco max {s['imu']['hueco_max_ms']:.0f} ms,"
          f" descartadas {s['imu']['descartadas']}",
          f"  lectura del brazo {s['lectura']['hz'] or 0:.1f} Hz, {s['lectura']['fallas']} fallas,"
          f" ida y vuelta p50 {s['lectura']['ida_vuelta_ms']['p50']:.1f} p99"
          f" {s['lectura']['ida_vuelta_ms']['p99']:.1f} ms",
          f"  consignas {s['consignas']['hz'] or 0:.1f} Hz, send p50 {sm['p50']:.2f}"
          f" p99 {sm['p99']:.2f} max {sm['max']:.2f} ms",
          f"  lentos {s['lentos'] or '-'}",
          f"  trabas: {s['trabas']['ticks_lentos']} ticks de calculo > 50 ms,"
          f" {s['trabas']['ticks_lentos_con_send_lento']} con un send lento;"
          f" {s['trabas']['sends_lentos']} sends > 50 ms detras de"
          f" {s['trabas']['detras_de'] or '-'}"]
    return "\n".join(L)


def figuras(carpeta: Path, meta: dict[str, Any], reh: dict[str, Rehecho], ref: Referencia,
            mapa: Mapa, fsr: tuple[Any, Any] | None, desfase: float) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    t0 = float(meta["t0"])
    sombras: list[tuple[float, float]] = []
    if fsr is not None:
        sombras = episodios(fsr[0] - t0, fsr[1] > float(meta["umbral_fsr"]))
    out: list[Path] = []

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 7))
    for nombre, r in reh.items():
        e = error_juntas(ref.t, ref.q, r.t_x, r.x[:, :3], desfase=desfase)
        for j in range(3):
            ax[j].plot(e.t - t0, np.rad2deg(e.err[:, j]), lw=0.8, label=nombre)
    for j, nom in enumerate(dr.base.JOINT_NAMES[:3]):
        ax[j].set_ylabel(f"{nom} [deg]")
        for a, b in sombras:
            ax[j].axvspan(a, b, color="0.85", lw=0)
    ax[0].legend(fontsize=8)
    ax[-1].set_xlabel("t [s]  (sombreado: FSR ON)")
    fig.suptitle(f"error de juntas contra la lectura del brazo (desfase {desfase * 1e3:.0f} ms)")
    out.append(carpeta / "error_juntas.png")
    fig.savefig(out[-1], dpi=120)
    plt.close(fig)

    if mapa.geo is not None:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(ref.t - t0, mapa.distancia(ref.qpos) * 1e3, "k.", ms=3, label="lectura del brazo")
        for nombre, r in reh.items():
            ax.plot(r.t_x - t0, r.d_est * 1e3, lw=0.8, label=nombre)
        for a, b in sombras:
            ax.axvspan(a, b, color="0.85", lw=0)
        ax.axhline(0.0, color="0.5", lw=0.5)
        ax.set_ylabel("d cupula-solido [mm]")
        ax.set_xlabel("t [s]")
        ax.legend(fontsize=8)
        out.append(carpeta / "distancia.png")
        fig.savefig(out[-1], dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    for nombre, r in reh.items():
        ax.semilogy(r.t_nis - t0, r.nis, lw=0.6, label=nombre)
    ax.axhline(len(meta["filas_imu"]), color="k", ls="--", lw=0.8)
    for a, b in sombras:
        ax.axvspan(a, b, color="0.85", lw=0)
    ax.set_ylabel("NIS")
    ax.set_xlabel("t [s]")
    ax.legend(fontsize=8)
    out.append(carpeta / "nis.png")
    fig.savefig(out[-1], dpi=120)
    plt.close(fig)
    return out


def configuraciones(meta: dict[str, Any], variar: list[str]) -> list[Config]:
    """La de la sesion primero (la compuerta), despues sin_fsr y las variantes."""
    vivo = Config("sesion", fsr=bool(meta["fsr"]), umbral=float(meta["umbral_fsr"]),
                  pen_on=float(meta["pen_on_m"]) if meta["pen_on_m"] else None)
    out = [vivo]
    if meta["fsr"]:
        out.append(Config("sin_fsr", fsr=False))
    elif meta["prop"] in dr.base.FSR_PROPS:
        print("la sesion no tenia el FSR (--sin-fsr): no hay con_fsr que comparar")
    for v in variar:
        clave, _, vals = v.partition("=")
        if not meta["fsr"] and clave not in ("huber", "acc"):
            raise SystemExit("--variar necesita una sesion con FSR (salvo huber y acc)")
        for s in vals.split(","):
            c = Config(f"{clave}={s}", fsr=bool(meta["fsr"]), umbral=vivo.umbral,
                       pen_on=vivo.pen_on)
            if clave == "acc":
                if s not in dr.MujocoDynamics.ACELEROMETROS:
                    raise SystemExit(f"--variar acc: {s!r}; hay"
                                     f" {', '.join(dr.MujocoDynamics.ACELEROMETROS)}")
                c.acc = s
                out.append(c)
                continue
            val = float(s)
            if clave == "huber":
                c.huber = val if val > 0.0 else None
            elif clave == "umbral":
                c.umbral = val
            elif clave == "pen_on":
                c.pen_on = val
            elif clave == "mapa_mm":
                c.mapa_m = val * 1e-3
            else:
                raise SystemExit(f"--variar: clave {clave!r}; hay umbral, pen_on, mapa_mm,"
                                 " huber, acc")
            out.append(c)
    return out


def analizar(carpeta: Path, variar: list[str], con_figuras: bool) -> dict[str, Any]:
    meta, tablas = cargar_sesion(carpeta)
    configs = configuraciones(meta, variar)
    reh: dict[str, Rehecho] = {}
    res: dict[str, Any] = {"sesion": carpeta.name, "configs": {}}
    for c in configs:
        print(f"  rehaciendo {c.nombre} ...", flush=True)
        reh[c.nombre] = rehacer(meta, tablas, c)
        if c.nombre == "sesion":
            res["compuerta"] = compuerta(meta, tablas, reh[c.nombre])
    # Nombre de la de la sesion en la tabla: con_fsr si tenia FSR.
    if meta["fsr"]:
        reh = {("con_fsr" if k == "sesion" else k): v for k, v in reh.items()}
    ref = referencia(meta, tablas)
    if ref.t.size < 4:
        raise SystemExit(f"{carpeta.name}: {ref.t.size} lecturas buenas del brazo; se grabo con"
                         " --sin-lectura? Sin referencia no hay banco.")
    fsr = fsr_leido(meta, tablas)
    primero = next(iter(reh.values()))
    desfase = mejor_desfase(ref.t, ref.q, primero.t_x, primero.x[:, :3], max_s=MAX_DESFASE_S)
    desfase = 0.0 if not np.isfinite(desfase) else desfase
    res["desfase_s"] = desfase
    mapas: dict[float, Mapa] = {}
    for nombre, r in reh.items():
        mm = r.config.mapa_m
        if mm not in mapas:
            mapas[mm] = Mapa(meta, mm, int(meta["nx"]))
        res["configs"][nombre] = medir(meta, tablas, r, ref, mapas[mm], fsr, desfase)
    if "con_fsr" in reh and "sin_fsr" in reh:
        corrigio = any(c.innovacion is not None for _, c in reh["con_fsr"].contactos)
        iguales = np.array_equal(reh["con_fsr"].x, reh["sin_fsr"].x)
        if not corrigio:
            res["falsificacion"] = ("OK: ninguna correccion de contacto y con/sin FSR bit a bit"
                                    " iguales" if iguales else
                                    "FALLA: sin ninguna correccion, con y sin FSR DIFIEREN."
                                    " La comparacion inventa diferencias; no usar estos numeros.")
        else:
            res["falsificacion"] = (f"no aplica: el FSR corrigio"
                                    f" ({res['configs']['con_fsr']['correcciones']['on']} ON);"
                                    f" con y sin FSR {'iguales (!)' if iguales else 'difieren'}")
    res["fsr"] = medir_fsr(meta, ref, mapas[0.0], fsr)
    res["salud"] = salud(meta, tablas, ref)
    destino = carpeta / "analisis"
    destino.mkdir(exist_ok=True)
    texto = reporte(carpeta, meta, res)
    (destino / "reporte.txt").write_text(texto + "\n", encoding="utf-8")
    (destino / "metricas.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    if con_figuras:
        res["figuras"] = [str(p) for p in figuras(destino, meta, reh, ref, mapas[0.0], fsr,
                                                  desfase)]
    print(texto)
    res["trayectoria"] = (meta["trayectoria"] or {}).get("nombre", "teleop")
    return res


def exportar_trayectoria(carpeta: Path, salida: Path) -> None:
    """`consignas.csv` de una sesion -> `t,j1,j2,j3,j4` en grados API.

    Para convertir una sesion manejada a mano (p.ej. toques al piso) en un plan
    de banco repetible (`--trayectoria`). Las consignas solo se mandan si
    cambian, asi que se antepone home un periodo antes de la primera.
    """
    _, tablas = cargar_sesion(carpeta)
    c = tablas["consignas"]
    if c["t"].size == 0:
        raise SystemExit("la sesion no mando ninguna consigna")
    api = np.column_stack([c[f"api_{i}"] for i in range(4)])
    t = c["t"] - c["t"][0] + 1.0 / dr.STREAM_RATE_HZ
    t = np.r_[0.0, t]
    api = np.vstack([dr.JMAP.to_api_deg(np.zeros(3))[0], api])
    np.savetxt(salida, np.column_stack([t, api]), delimiter=",", fmt="%.4f",
               header="t,j1,j2,j3,j4", comments="")
    print(f"{len(t)} puntos, {t[-1]:.1f} s -> {salida}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("sesiones", nargs="+", type=Path)
    ap.add_argument("--variar", nargs="*", default=[],
                    help="clave=v1,v2 sobre con_fsr; claves umbral, pen_on (m), mapa_mm")
    ap.add_argument("--sin-figuras", action="store_true")
    ap.add_argument("--exportar-trayectoria", type=Path, default=None,
                    help="escribir las consignas de UNA sesion como plan t,j1..j4 y salir")
    args = ap.parse_args(argv)
    if args.exportar_trayectoria is not None:
        if len(args.sesiones) != 1:
            ap.error("--exportar-trayectoria lee una sola sesion")
        exportar_trayectoria(args.sesiones[0], args.exportar_trayectoria)
        return 0
    todos = []
    for s in args.sesiones:
        print(f"\n== {s}")
        todos.append(analizar(s, args.variar, not args.sin_figuras))
    if len(todos) > 1:
        print("\nTABLA CONJUNTA (por trayectoria):")
        for tr in sorted({r["trayectoria"] for r in todos}):
            print(f" {tr}")
            for r in (r for r in todos if r["trayectoria"] == tr):
                for nombre, m in r["configs"].items():
                    print(_fila(f"{r['sesion']}/{nombre}", m))
    return 0


if __name__ == "__main__":
    sys.exit(main())

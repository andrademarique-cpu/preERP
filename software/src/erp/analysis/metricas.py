"""Metricas del banco del brazo real: el estimado contra una referencia LEIDA.

En hardware no hay verdad. Lo mas cerca es la pose que el brazo reporta
(`get_angles`, potenciometros de los servos), leida unas 10 veces por segundo y
con una latencia que no se conoce. Estas funciones comparan el estimado del
filtro contra esa referencia y resumen el contacto del FSR contra la distancia
que da la pose leida. Las usa `scripts/analizar_sesion_real.py`; solo numpy.

Dos cosas que una metrica de aca nunca hace, a proposito:

- **No interpola la referencia.** Se interpola el ESTIMADO (denso, un punto por
  tick) sobre los sellos de la referencia (rala). Al reves se inventarian
  puntos de una serie que tiene 10 por segundo.
- **No puntua la frontera.** Con la referencia a menos de `banda` de la
  superficie, "toca" o "no toca" depende de milimetros que ni el mapa ni los
  potenciometros resuelven; esas muestras se cuentan aparte, no como aciertos
  ni como errores.

Unidades: tiempos en s (base absoluta del host), angulos en rad, distancias
con signo en m (negativa = adentro del solido).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from erp.analysis.lag import estimate_lag
from erp.core.types import Array

__all__ = [
    "ConfusionContacto",
    "ErrorJuntas",
    "confusion_contacto",
    "episodios",
    "error_juntas",
    "interpolar",
    "latencias_inicio",
    "mejor_desfase",
    "nees_juntas",
    "nis_por_ventana",
]


def interpolar(t_dst: npt.ArrayLike, t_src: npt.ArrayLike, v_src: npt.ArrayLike) -> Array:
    """(n,) o (n, k) valores de `v_src` interpolados linealmente en `t_dst`.

    NaN fuera de `[t_src[0], t_src[-1]]`: `np.interp` repetiria el extremo, y
    un estimado "congelado" antes de empezar se compararia como si existiera.
    """
    td = np.asarray(t_dst, dtype=np.float64)
    ts = np.asarray(t_src, dtype=np.float64)
    vs = np.asarray(v_src, dtype=np.float64)
    if vs.shape[0] != ts.size:
        raise ValueError(f"t_src tiene {ts.size} puntos y v_src {vs.shape[0]}")
    v2 = vs.reshape(ts.size, -1)
    out = np.column_stack([np.interp(td, ts, v2[:, j]) for j in range(v2.shape[1])])
    out[(td < ts[0]) | (td > ts[-1])] = np.nan
    return np.asarray(out.reshape((td.size, *vs.shape[1:])), dtype=np.float64)


@dataclass(frozen=True)
class ErrorJuntas:
    """`q_est(t - desfase) - q_ref(t)` en los sellos validos de la referencia.

    err: (n, k) rad, una fila por sello de la referencia dentro del estimado.
    t: (n,) s, esos sellos.
    rms, max_abs: (k,) rad por junta.
    rms_total: rad, sobre todas las juntas y muestras.
    """

    t: Array
    err: Array
    rms: Array
    max_abs: Array
    rms_total: float
    desfase: float


def error_juntas(
    t_ref: npt.ArrayLike,
    q_ref: npt.ArrayLike,
    t_est: npt.ArrayLike,
    q_est: npt.ArrayLike,
    desfase: float = 0.0,
) -> ErrorJuntas:
    """Error del estimado contra la referencia, (n, k) rad.

    `desfase` (s, >= 0 tipicamente) es cuanto llega TARDE la referencia: la
    lectura del brazo en `t` describe la pose de `t - desfase`. El estimado se
    evalua entonces en `t - desfase`. `t_est` tiene que ser el instante que el
    estimado DESCRIBE (el del filtro, `t0 + pasos * dt`), no el del tick que
    lo produjo: el filtro corre `buffer_horizon` atras del tick.
    """
    tr = np.asarray(t_ref, dtype=np.float64)
    qr = np.atleast_2d(np.asarray(q_ref, dtype=np.float64))
    if qr.shape[0] != tr.size:
        qr = qr.T
    qe = interpolar(tr - float(desfase), t_est, q_est).reshape(tr.size, -1)
    ok = np.all(np.isfinite(qe), axis=1) & np.all(np.isfinite(qr), axis=1)
    err = qe[ok] - qr[ok]
    if err.shape[0] == 0:
        nan = np.full(qr.shape[1], np.nan)
        return ErrorJuntas(tr[ok], err, nan, nan, float("nan"), float(desfase))
    return ErrorJuntas(
        t=tr[ok],
        err=np.asarray(err, dtype=np.float64),
        rms=np.asarray(np.sqrt(np.mean(err**2, axis=0)), dtype=np.float64),
        max_abs=np.asarray(np.max(np.abs(err), axis=0), dtype=np.float64),
        rms_total=float(np.sqrt(np.mean(err**2))),
        desfase=float(desfase),
    )


def mejor_desfase(
    t_ref: npt.ArrayLike,
    q_ref: npt.ArrayLike,
    t_est: npt.ArrayLike,
    q_est: npt.ArrayLike,
    max_s: float = 0.5,
    n: int = 201,
) -> float:
    """El `desfase` (s, en [-max_s, max_s]) que minimiza el RMS de `error_juntas`.

    Separa un retardo de un sesgo: un estimado que sigue bien pero corrido en
    el tiempo da un error que crece con la velocidad, y que desaparece al
    correrlo. Positivo = la LECTURA llega tarde (describe `t - desfase`);
    NEGATIVO = el ESTIMADO va detras de la lectura. Es
    `erp.analysis.estimate_lag` en los dos sentidos, y gana el de menor RMS
    (NaN si ninguno alcanza).

    Hasta 2026-12-14 se buscaba solo en [0, max_s], y un estimado atrasado
    daba 0: `analizar_sesion_real.py` reporto "0 ms" en `20261214-161250`,
    donde el estimado iba ~250 ms detras del brazo.
    """
    te = np.asarray(t_est, dtype=np.float64)
    qe = np.asarray(q_est, dtype=np.float64).reshape(te.size, -1)
    tr = np.asarray(t_ref, dtype=np.float64)
    qr = np.asarray(q_ref, dtype=np.float64).reshape(tr.size, -1)
    candidatos = [float(estimate_lag(te, qe, tr, qr, max_lag_s=max_s, n=n)),
                  -float(estimate_lag(tr, qr, te, qe, max_lag_s=max_s, n=n))]
    mejor, mejor_rms = float("nan"), np.inf
    for d in candidatos:
        if not np.isfinite(d):
            continue
        rms = error_juntas(tr, qr, te, qe, desfase=d).rms_total
        if np.isfinite(rms) and rms < mejor_rms:
            mejor, mejor_rms = d, rms
    return mejor


def nees_juntas(err: npt.ArrayLike, P: npt.ArrayLike) -> tuple[Array, Array]:
    """-> (NEES (n,), cobertura 2 sigma por junta (k,)).

    `err` (n, k) y `P` (n, k, k): el bloque de posicion ENTERO de la covarianza
    del filtro en cada muestra, no su diagonal. Las juntas del brazo estan
    correlacionadas en P (el paralelogramo acopla link1 y link2), y un NEES
    con la diagonal sola mide otra cosa. El objetivo es k (la media) o la
    mediana de chi2_k (2.37 para k = 3).

    Es aproximado contra la lectura del brazo: la referencia tiene su propio
    error (potenciometros, latencia), que aca se le cobra al filtro.
    """
    e = np.asarray(err, dtype=np.float64)
    Pa = np.asarray(P, dtype=np.float64)
    if e.ndim != 2 or Pa.shape != (*e.shape, e.shape[1]):
        raise ValueError(f"err (n, k) y P (n, k, k): {e.shape}, {Pa.shape}")
    nees = np.einsum("ni,ni->n", e, np.linalg.solve(Pa, e[..., None])[..., 0])
    sig = np.sqrt(np.einsum("nii->ni", Pa))
    cob = np.mean(np.abs(e) <= 2.0 * sig, axis=0) if e.shape[0] else np.full(e.shape[1], np.nan)
    return np.asarray(nees, dtype=np.float64), np.asarray(cob, dtype=np.float64)


def episodios(t: npt.ArrayLike, activo: npt.ArrayLike) -> list[tuple[float, float]]:
    """[(t_inicio, t_fin)] de cada tramo contiguo en True.

    `t_fin` es el sello de la primera muestra DESPUES del tramo (la ultima del
    tramo si llega al final): el tramo dura lo que dura, no una muestra menos.
    """
    tt = np.asarray(t, dtype=np.float64)
    a = np.asarray(activo, dtype=bool)
    if a.shape != tt.shape:
        raise ValueError(f"t {tt.shape} y activo {a.shape}")
    c = np.r_[False, a, False].astype(np.int8)
    bordes = np.flatnonzero(np.diff(c))
    out: list[tuple[float, float]] = []
    for i0, i1 in zip(bordes[::2], bordes[1::2], strict=True):
        out.append((float(tt[i0]), float(tt[min(i1, tt.size - 1)])))
    return out


def latencias_inicio(
    inicios: npt.ArrayLike,
    inicios_ref: npt.ArrayLike,
    ventana: float = 1.0,
) -> Array:
    """Por cada inicio de contacto del FSR, `t_on - t_ref` del inicio de
    referencia MAS CERCANO a menos de `ventana` s; NaN si no hay ninguno.

    Positiva: el FSR dispara despues de que la pose leida entra al solido.
    Negativa: dispara ANTES -- en un banco sin latencia eso es el mapa (el
    solido esta mas abajo que en el modelo) o la lectura atrasada.
    """
    on = np.asarray(inicios, dtype=np.float64)
    ref = np.asarray(inicios_ref, dtype=np.float64)
    out = np.full(on.size, np.nan)
    if ref.size == 0:
        return out
    for i, t in enumerate(on):
        j = int(np.argmin(np.abs(ref - t)))
        if abs(ref[j] - t) <= ventana:
            out[i] = t - ref[j]
    return out


@dataclass(frozen=True)
class ConfusionContacto:
    """Lectura ON/OFF del FSR contra la distancia de referencia, por muestra.

    vp: ON con la referencia adentro (d < -banda). fp: ON con la referencia
    afuera (d > banda). vn, fn: lo mismo para OFF. frontera: |d| <= banda, no
    puntuadas. sin_ref: muestras sin referencia (NaN).
    """

    vp: int
    fp: int
    vn: int
    fn: int
    frontera: int
    sin_ref: int
    banda: float

    @property
    def precision(self) -> float:
        """vp / (vp + fp): de los ON, cuantos con la pose adentro. NaN sin ON."""
        n = self.vp + self.fp
        return self.vp / n if n else float("nan")

    @property
    def sensibilidad(self) -> float:
        """vp / (vp + fn): de las poses adentro, cuantas leyeron ON."""
        n = self.vp + self.fn
        return self.vp / n if n else float("nan")


def confusion_contacto(on: npt.ArrayLike, d_ref: npt.ArrayLike,
                       banda: float = 2e-3) -> ConfusionContacto:
    """Cuenta aciertos y errores del FSR contra `d_ref` (m), fuera de la banda."""
    o = np.asarray(on, dtype=bool)
    d = np.asarray(d_ref, dtype=np.float64)
    if o.shape != d.shape:
        raise ValueError(f"on {o.shape} y d_ref {d.shape}")
    if banda < 0.0:
        raise ValueError(f"banda >= 0, es {banda}")
    ok = np.isfinite(d)
    adentro = ok & (d < -banda)
    afuera = ok & (d > banda)
    return ConfusionContacto(
        vp=int(np.sum(o & adentro)), fp=int(np.sum(o & afuera)),
        vn=int(np.sum(~o & afuera)), fn=int(np.sum(~o & adentro)),
        frontera=int(np.sum(ok & ~adentro & ~afuera)), sin_ref=int(np.sum(~ok)),
        banda=float(banda),
    )


def nis_por_ventana(
    t_nis: npt.ArrayLike,
    nis: npt.ArrayLike,
    t_eventos: npt.ArrayLike,
    ancho: float = 0.5,
) -> tuple[Array, Array]:
    """-> (NIS a menos de `ancho` s de algun evento, NIS del resto).

    Para ver si el NIS alto vive en los contactos: si la mediana de `cerca`
    es la que esta lejos del objetivo, el problema es el contacto y no las
    IMUs.
    """
    tn = np.asarray(t_nis, dtype=np.float64)
    v = np.asarray(nis, dtype=np.float64)
    ev = np.sort(np.asarray(t_eventos, dtype=np.float64))
    if tn.shape != v.shape:
        raise ValueError(f"t_nis {tn.shape} y nis {v.shape}")
    if ev.size == 0:
        return np.zeros(0), v.copy()
    i = np.clip(np.searchsorted(ev, tn), 1, ev.size) - 1
    j = np.clip(i + 1, 0, ev.size - 1)
    dist = np.minimum(np.abs(tn - ev[i]), np.abs(tn - ev[j]))
    cerca = dist <= ancho
    return np.asarray(v[cerca], dtype=np.float64), np.asarray(v[~cerca], dtype=np.float64)

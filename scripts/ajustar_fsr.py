"""Ajuste y prueba del FSR simulado dentro de la cupula de silicona.

    python scripts/ajustar_fsr.py                       # ajusta, prueba en MuJoCo, compara
    python scripts/ajustar_fsr.py --graficar            # + figuras (matplotlib, extra [viz])
    python scripts/ajustar_fsr.py --zona-muerta 0.60 --salto 2.5 --origen 0.52   # afinar

QUE HACE. `erp.calibration.fsr.FSRModel` convierte la penetracion GEOMETRICA de
la cupula (m; 0 en el contacto de MuJoCo) en lo que lee el FSR: fuerza (N),
milivoltios sobre el reposo y ohm. Este script:

  1. Ajusta la curva F(delta) y la tabla V(F) con la rama de CARGA (fase 1) de
     los ciclos IMPARES del ensayo de banco, con delta = z - h1 de cada ciclo.
     El origen (h1), la zona muerta y el salto NO se ajustan: se eligen
     (2026-12-09) y entran por las opciones.
  2. Repite los ciclos PARES en `Silicone_fsr.xml` (repeticion cinematica, como
     la seccion 8 de `notebooks/ensayo_fsr_celda1kg.ipynb`): impone z, llama
     mj_forward y lee la penetracion del modelo. El FSR simulado se compara con
     la V del banco menos 142 mV.
  3. Hace lo mismo con tres variantes rotas (falsaciones), que tienen que salir
     peor: origen geometrico (delta = p), sin zona muerta, y sin salto.
  4. Imprime el `FSR402_SILICONE` listo para pegar en
     `software/src/erp/calibration/fsr.py`. NO edita ningun archivo.

LAS DOS COORDENADAS. p es la penetracion geometrica: la del modelo de MuJoCo y,
en el banco, la carrera z (la esfera se ajusto con el contacto en z = 0).
delta = p - h1 es la indentacion desde donde la celda paso 0.1 N; la zona
muerta (0.553 mm, media de h2 - h1) y el salto (2.3 N, media de la fuerza en
h2) se midieron desde h1. Ver `docs/fsr_model.md`.

El ensayo y el resumen van por Git LFS: sin `git lfs pull` son punteros.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

from erp.calibration.fsr import FSR402_SILICONE, FSRModel, fit_fsr_model
from erp.io.paths import resolve_repo_path

CSV_DEFECTO = resolve_repo_path("electronics", "FSR", "ensayo-fsr-20261109-1931_celda1kg.csv")
H1H2_DEFECTO = resolve_repo_path("electronics", "FSR", "h1-h2-celda1kg.csv")
SILICONA_XML = resolve_repo_path("mechanical", "mujoco_assets", "Silicone_fsr.xml")

# Elegidos, no ajustados (2026-12-09). Medias de los 50 ciclos de h1-h2-celda1kg.csv.
ORIGEN_MM = 0.519      # h1: la celda pasa 0.1 N
ZONA_MUERTA_MM = 0.553  # h2 - h1: el FSR pasa 100 mV
SALTO_N = 2.3          # fuerza de la celda en h2
V_REPOSO_MV = 142.0    # piso del registrador: todas las muestras en reposo

CARGA, SOSTENIDO, DESCARGA, REPOSO = 1, 2, 3, 4


def cargar_csv(path: Path) -> np.ndarray:
    # Sin `git lfs pull` el archivo es un puntero de tres lineas, y genfromtxt
    # fallaria con un error que no dice por que.
    with open(path, encoding="utf-8") as fh:
        if fh.readline().startswith("version https://git-lfs"):
            raise SystemExit(f"{path.name} es un puntero de Git LFS: correr `git lfs pull`")
    return np.genfromtxt(path, delimiter=",", names=True)


@dataclasses.dataclass
class Banco:
    """El ensayo por muestra, ya en las unidades del modelo."""

    z_m: np.ndarray       # carrera = penetracion geometrica (m)
    delta_m: np.ndarray   # z - h1 del ciclo (m)
    F_n: np.ndarray       # fuerza de las celdas menos la base del ciclo (N)
    mv: np.ndarray        # V del FSR menos el reposo (mV)
    fase: np.ndarray
    ciclo: np.ndarray
    h1_m: dict[int, float]
    h2_m: dict[int, float]


def leer_banco(csv: Path, h1h2: Path) -> Banco:
    ens, hh = cargar_csv(csv), cargar_csv(h1h2)
    z = ens["z_mm"]
    fase = ens["fase"].astype(int)
    ciclo = ens["ciclo"].astype(int)
    h1 = {int(c): float(v) / 1e3 for c, v in zip(hh["ciclo"], hh["h1_mm"], strict=True)}
    h2 = {int(c): float(v) / 1e3 for c, v in zip(hh["ciclo"], hh["h2_mm"], strict=True)}
    F = np.full_like(z, np.nan)
    delta = np.full_like(z, np.nan)
    for k in h1:
        s = ciclo == k
        # Base: la mediana de la carga antes de tocar (z < 0), la definicion de
        # la seccion 7 del notebook.
        F[s] = ens["F_N"][s] - np.median(ens["F_N"][s & (fase == CARGA) & (z < 0.0)])
        delta[s] = z[s] * 1e-3 - h1[k]
    return Banco(z * 1e-3, delta, F, ens["V_mV"] - V_REPOSO_MV, fase, ciclo, h1, h2)


def ajustar(b: Banco, origen_m: float, zona_m: float, salto_n: float) -> FSRModel:
    m = (b.ciclo >= 1) & (b.ciclo % 2 == 1) & (b.fase == CARGA)
    return fit_fsr_model(
        b.delta_m[m], b.F_n[m], b.mv[m],
        contact_origin_m=origen_m, dead_zone_m=zona_m, jump_force_n=salto_n,
    )


def penetracion_mujoco(z_m: np.ndarray) -> np.ndarray:
    """Penetracion geometrica (m) de la esfera con la carrera z impuesta."""
    import mujoco as mj

    from erp.sim.plant import sensor_layout

    modelo = mj.MjModel.from_xml_path(str(SILICONA_XML))
    datos = mj.MjData(modelo)
    fila = sensor_layout(modelo)["pos_centro"]
    r = float(modelo.geom_size[modelo.geom("esfera").id][0])
    mj.mj_resetDataKeyframe(modelo, datos, modelo.key("apoyada").id)
    q0 = float(datos.qpos[0])
    p = np.empty_like(z_m)
    for i, zi in enumerate(z_m):
        datos.qpos[0] = q0 - zi
        mj.mj_forward(modelo, datos)
        p[i] = r - float(datos.sensordata[fila][2])
    return p


def informe(
    nombre: str, modelo: FSRModel, b: Banco, p: np.ndarray, pares: np.ndarray
) -> dict[str, float]:
    sim = modelo.millivolts(p)
    err = sim - b.mv
    out: dict[str, float] = {}
    fases = [(CARGA, "carga"), (SOSTENIDO, "sostenido"), (DESCARGA, "descarga"), (REPOSO, "reposo")]
    for f, etiqueta in fases:
        m = pares & (b.fase == f)
        out[etiqueta] = float(np.sqrt(np.mean(err[m] ** 2)))
    # Antes de que el banco encienda (z < h2 en la carga): el banco lee ~0.
    pre = np.zeros_like(pares)
    arranques = []
    for k in np.unique(b.ciclo[pares]):
        s = (b.ciclo == k) & (b.fase == CARGA)
        pre |= s & (b.z_m < b.h2_m[int(k)])
        on = np.flatnonzero(s & (sim > 0.0))
        z_on = b.z_m[on[0]] if on.size else np.nan
        arranques.append(z_on - b.h2_m[int(k)])
    a = np.array(arranques) * 1e3
    out["pre_rms"] = float(np.sqrt(np.mean(err[pre] ** 2)))
    out["arranque_media_mm"] = float(np.nanmean(a))
    out["arranque_desv_mm"] = float(np.nanstd(a, ddof=1))
    out["arranque_max_mm"] = float(np.nanmax(np.abs(a)))
    print(
        f"  {nombre:<22} rms mV: carga {out['carga']:6.1f}  sostenido {out['sostenido']:6.1f}  "
        f"descarga {out['descarga']:6.1f}  reposo {out['reposo']:5.1f}  "
        f"antes-de-h2 {out['pre_rms']:6.1f}"
        f"   arranque - h2: {out['arranque_media_mm']:+.3f} +- {out['arranque_desv_mm']:.3f} mm"
        f" (peor {out['arranque_max_mm']:.3f})"
    )
    return out


def como_codigo(m: FSRModel) -> str:
    f = ", ".join(repr(float(x)) for x in m.force_table_n)
    v = ", ".join(repr(float(x)) for x in m.mv_table)
    return (
        "FSR402_SILICONE = FSRModel(\n"
        f"    contact_origin_m={m.contact_origin_m!r},\n"
        f"    dead_zone_m={m.dead_zone_m!r},\n"
        f"    jump_force_n={m.jump_force_n!r},\n"
        f"    gain_n={m.gain_n!r},\n"
        f"    exponent={m.exponent!r},\n"
        f"    force_table_n=np.array(({f})),\n"
        f"    mv_table=np.array(({v})),\n"
        ")"
    )


def graficar(modelo: FSRModel, b: Banco, p: np.ndarray, pares: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    car = pares & (b.fase == CARGA)
    ax[0].plot(b.delta_m[car] * 1e3, b.F_n[car], ".", ms=2, alpha=0.3, label="banco (pares, carga)")
    d = np.linspace(-0.5, 2.0, 400) * 1e-3
    ax[0].plot(d * 1e3, modelo.force(d + modelo.contact_origin_m), "k", label="modelo")
    ax[0].set(xlabel="delta = z - h1 (mm)", ylabel="F (N)", title="Fuerza contra indentacion")
    ax[0].legend()
    ax[1].plot(b.F_n[car], b.mv[car], ".", ms=2, alpha=0.3)
    ax[1].plot(modelo.force_table_n, modelo.mv_table, "ko-", ms=3)
    ax[1].set(xlabel="F (N)", ylabel="V - 142 (mV)", title="Tabla V(F)")
    k = int(np.unique(b.ciclo[pares])[0])
    s = b.ciclo == k
    t = np.arange(np.count_nonzero(s)) / 50.0
    ax[2].plot(t, b.mv[s], label="banco")
    ax[2].plot(t, modelo.millivolts(p[s]), label="modelo en MuJoCo")
    ax[2].set(xlabel="t (s)", ylabel="V - 142 (mV)", title=f"Ciclo {k}")
    ax[2].legend()
    fig.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", type=Path, default=CSV_DEFECTO)
    ap.add_argument("--h1h2", type=Path, default=H1H2_DEFECTO)
    ap.add_argument(
        "--origen", type=float, default=ORIGEN_MM, help="h1, mm de penetracion geometrica"
    )
    ap.add_argument("--zona-muerta", type=float, default=ZONA_MUERTA_MM, help="mm pasado h1")
    ap.add_argument("--salto", type=float, default=SALTO_N, help="N al encender")
    ap.add_argument("--graficar", action="store_true")
    a = ap.parse_args(argv)

    b = leer_banco(a.csv, a.h1h2)
    origen, zona = a.origen / 1e3, a.zona_muerta / 1e3
    modelo = ajustar(b, origen, zona, a.salto)
    print(
        f"Ajuste (ciclos impares, carga): exponente {modelo.exponent:.2f}, "
        f"ganancia {modelo.gain_n:.3f} N/mm^n, "
        f"umbral {modelo.threshold_m * 1e3:.3f} mm geometricos"
    )

    m_par = (b.ciclo >= 1) & (b.ciclo % 2 == 0)
    car = m_par & (b.fase == CARGA) & (b.delta_m >= zona)
    rms_F = np.sqrt(np.mean((modelo.force(b.delta_m[car] + origen) - b.F_n[car]) ** 2))
    print(f"F(delta) en los pares, carga, pasado el umbral: rms {rms_F:.3f} N")

    p = np.full_like(b.z_m, np.nan)
    p[m_par] = penetracion_mujoco(b.z_m[m_par])
    print(f"MuJoCo: max |p - z| = {np.nanmax(np.abs(p[m_par] - b.z_m[m_par])):.2e} m "
          "(la penetracion del modelo ES la carrera del banco)")

    print("\nCiclos pares en Silicone_fsr.xml, FSR simulado contra el banco:")
    informe("modelo", modelo, b, p, m_par)
    print("Falsaciones (tienen que salir peor):")
    informe("origen geometrico", dataclasses.replace(modelo, contact_origin_m=0.0), b, p, m_par)
    informe("sin zona muerta", ajustar(b, origen, 0.0, 0.0), b, p, m_par)

    # No es una falsacion: es el costo de la decision del salto. Sube continuo
    # desde 0 mV en el umbral (la tabla arranca en (0 N, 0 mV)).
    print("Comparacion, no falsacion:")
    continuo = ajustar(b, origen, zona, 0.0)
    continuo = dataclasses.replace(
        continuo,
        force_table_n=np.r_[0.0, continuo.force_table_n],
        mv_table=np.r_[0.0, continuo.mv_table],
    )
    informe("sin salto (continuo)", continuo, b, p, m_par)

    print("\nPara pegar en software/src/erp/calibration/fsr.py:\n")
    print(como_codigo(modelo))
    igual = all(
        np.array_equal(
            np.asarray(getattr(modelo, f.name)), np.asarray(getattr(FSR402_SILICONE, f.name))
        )
        for f in dataclasses.fields(FSRModel)
    )
    print(f"\nIgual al FSR402_SILICONE del paquete: {'si' if igual else 'NO'}")

    if a.graficar:
        graficar(modelo, b, p, m_par)
    return 0


if __name__ == "__main__":
    sys.exit(main())

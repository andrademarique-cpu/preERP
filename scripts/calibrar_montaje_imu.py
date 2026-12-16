"""Ajusta la rotacion de montaje de cada IMU con poses quietas de sesiones grabadas.

    python scripts/calibrar_montaje_imu.py data/sessions/A [data/sessions/B ...]
    python scripts/calibrar_montaje_imu.py data/sessions/A --probar data/sessions/C
    python scripts/calibrar_montaje_imu.py data/sessions/A --sin-escribir

PARA QUE. Cada chip esta montado girado unos grados respecto del sitio del
modelo. El sesgo de reposo de `demo_teleop_real.py` lo tapa como un vector
aditivo, y eso vale en home y nada mas: el residuo crece con la pose y el
filtro corre J2/J3. En `20261215-184753` IMU_0 estaba girada 4.4 grados (los
0.73 m/s^2 de "sesgo" en home) e IMU_1 5.9, casi toda alrededor de su eje de
gravedad en home, que el reposo no ve y que el filtro leia como J1 moviendose.
`erp.calibration.mounting` explica el ajuste y sus limites.

COMO. Por cada sesion (formato 1 de `registro_teleop_real.py`, IMU real):
  - VENTANAS QUIETAS: `get_angles` (`brazo.csv`) sin moverse mas de
    `TOL_QUIETO_DEG` durante al menos `MIN_QUIETO_S`, sin los primeros
    `MARGEN_S`, y con los giroscopos por debajo de `GYRO_MAX`.
  - MEDIDO: la media del acelerometro en la ventana ANTES del sesgo, en el
    marco del chip con el mapa de ejes del config: `muestras + sesgo`, y si la
    sesion ya corria con una rotacion de montaje, `R^T` de eso (`meta.montaje`).
  - ESPERADO: la `h` de GRAVEDAD del filtro (`acelerometro="gravedad"`) en la
    pose leida del brazo, con `act` del paralelogramo (`qpos_de_juntas`).
  - AJUSTE: `mounting_rotation` (Wahba) por IMU, con todas las ventanas.

Y lo PRUEBA, porque un ajuste que solo se mide contra sus datos no dice nada:
con `--probar`, en las ventanas de esas sesiones; sin, dejando afuera de a una
sesion (con una sola, ventanas pares contra impares). Para cada ventana
probada imprime lo que queda despues de restar el sesgo de reposo de su
sesion (la primera ventana, en home), sin rotacion y con ella. Es el residuo
que el filtro veria.

ESCRIBE `data/processed/imu_montaje.json` (R por link, angulo, eje, residuos,
sesiones), previa confirmacion. `demo_teleop_real.py` lo lee al arrancar con la
IMU real y graba en `meta.json` que matrices uso. Las sesiones viejas se rehacen
igual: `muestras.csv` ya esta decodificado.

Castellano, como los scripts. No pasa por CI: correr `ruff` a mano.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import demo_teleop_real as dr
import numpy as np
from registro_teleop_real import cargar_sesion

from erp.calibration import MountingFit, mounting_rotation
from erp.io.config import load_config
from erp.io.paths import repo_root

TOL_QUIETO_DEG = 0.25
MIN_QUIETO_S = 1.0
MARGEN_S = 0.3
GYRO_MAX = 0.05          # rad/s, norma por IMU: la de `REST_GYRO_MAX`
MIN_MUESTRAS = 10
FORMATO = 1


class SesionNoSirve(Exception):
    """La sesion no tiene lo que el ajuste necesita (IMU simulada, formato viejo)."""


@dataclass
class Ventana:
    sesion: str
    t: tuple[float, float]   # s desde t0
    q_deg: Any               # (3,) pose leida
    medido: dict[str, Any]   # link -> (3,) m/s^2, marco del chip
    esperado: dict[str, Any]  # link -> (3,) m/s^2, marco del sitio


class Gravedad:
    """La `h` de gravedad del filtro, en una pose leida del brazo."""

    def __init__(self, prop: str) -> None:
        f = dr.construir_filtro(load_config(), prop=prop, fsr=False, imu_kind="real",
                                horizonte_s=0.002, acelerometro="gravedad")
        self.dyn = f.ekf.dyn
        self.nx = f.nx
        self.nv = int(f.model_b.nv)
        self.nu = int(f.model_b.nu)
        self.filas = {link: dr.rows_of(f.model_b, f"{link}_acc") for link in dr.LINKS}

    def __call__(self, q: Any, c_tendon: float) -> dict[str, Any]:
        x = np.zeros(self.nx)
        x[: self.nv] = dr.qpos_de_juntas(q, c_tendon)[0]
        x[2 * self.nv:] = q
        z = self.dyn.observe(x, np.zeros(self.nu))[0]
        return {link: z[f] for link, f in self.filas.items()}


def ventanas(carpeta: Path, grav: dict[str, Gravedad]) -> list[Ventana]:
    if not (carpeta / "meta.json").is_file():
        raise SesionNoSirve("sin meta.json (anterior al registro del 2026-12-14)")
    meta, T = cargar_sesion(carpeta)
    if meta.get("formato") != FORMATO or meta.get("imu") != "real":
        raise SesionNoSirve("IMU simulada")
    if meta["prop"] not in grav:
        grav[meta["prop"]] = Gravedad(meta["prop"])
    g = grav[meta["prop"]]
    t0 = float(meta["t0"])
    c = float(meta["c_tendon"])
    b = T["brazo"]
    ok = (b["tipo"] == "angulos") & (b["ok"] == 1)
    tb = 0.5 * (b["t_pedido"][ok] + b["t_respuesta"][ok]) - t0
    qb = dr.JMAP.to_model_rad(np.column_stack([b[f"v_{i}"][ok] for i in range(4)]))
    mu = T["muestras"]
    tm = mu["t_muestra"] - t0
    n = len(meta["filas_imu"])
    Z = np.column_stack([mu[f"z_{i}"] for i in range(n)])
    sesgo = np.array([float(v) for v in meta["sesgo"]])[:n]
    crudo = Z + sesgo
    # Columnas por link, del decodificador del config (el mismo orden que `z`).
    dec = dr.build_decoder(load_config().imu)
    col_acc = {link: dec.indices_of([f"{link}_acc"]) for link in dr.LINKS}
    col_gyr = {link: dec.indices_of([f"{link}_gyro"]) for link in dr.LINKS}
    montaje = (meta.get("montaje") or {}).get("R") or {}
    for link, M in montaje.items():   # deshacer la rotacion con que corrio la sesion
        Rt = np.asarray(M, dtype=np.float64)
        crudo[:, col_acc[link]] = crudo[:, col_acc[link]] @ Rt
        crudo[:, col_gyr[link]] = crudo[:, col_gyr[link]] @ Rt
    out: list[Ventana] = []
    i = 0
    while i < len(tb):
        j = i
        while j + 1 < len(tb) and np.abs(np.rad2deg(qb[j + 1] - qb[i])).max() < TOL_QUIETO_DEG:
            j += 1
        a, z = tb[i] + MARGEN_S, tb[j]
        i = j + 1
        if z - a < MIN_QUIETO_S - MARGEN_S:
            continue
        m = (tm >= a) & (tm <= z)
        m &= np.all([np.linalg.norm(crudo[:, col_gyr[k]], axis=1) < GYRO_MAX
                     for k in dr.LINKS], axis=0)
        if m.sum() < MIN_MUESTRAS:
            continue
        q = qb[(tb >= a - MARGEN_S) & (tb <= z)].mean(axis=0)
        out.append(Ventana(carpeta.name, (float(a), float(z)), np.rad2deg(q),
                           {k: crudo[m][:, col_acc[k]].mean(axis=0) for k in dr.LINKS},
                           g(q[None], c)))
    return out


def ajustar(vs: list[Ventana]) -> dict[str, MountingFit]:
    return {link: mounting_rotation(np.array([v.medido[link] for v in vs]),
                                    np.array([v.esperado[link] for v in vs]))
            for link in dr.LINKS}


def probar(vs: list[Ventana], fits: dict[str, MountingFit]) -> None:
    """Residuo, m/s^2, despues del sesgo de reposo de cada sesion: sin y con R."""
    print("  ventana                       J2     J3   | sin rotacion (link1 | link2)"
          "              | con rotacion")
    for ses in sorted({v.sesion for v in vs}):
        ss = [v for v in vs if v.sesion == ses]
        home = ss[0]
        for v in ss[1:]:
            fila = f"  {ses} {v.t[0]:5.1f}-{v.t[1]:5.1f}  {v.q_deg[1]:6.1f} {v.q_deg[2]:6.1f} |"
            for R in (None, "fit"):
                partes = []
                for link in dr.LINKS:
                    M = np.eye(3) if R is None else fits[link].R
                    sesgo = M @ home.medido[link] - home.esperado[link]
                    r = M @ v.medido[link] - sesgo - v.esperado[link]
                    partes.append(np.array2string(r, precision=2, suppress_small=True))
                fila += " " + " ".join(partes) + " |"
            print(fila)


def resumen(fits: dict[str, MountingFit], vs: list[Ventana]) -> None:
    for link, f in fits.items():
        print(f"  {link}: {f.angle_deg:.2f} grados alrededor de {np.round(f.axis, 3)};"
              f" abanico {f.spread_deg:.1f} grados; residuo mediano"
              f" {np.median(f.residuals):.3f}, max {f.residuals.max():.3f} m/s^2"
              f" ({len(vs)} ventanas)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sesiones", nargs="+", type=Path)
    ap.add_argument("--probar", nargs="*", type=Path, default=[],
                    help="sesiones que NO entran al ajuste y en las que se mide")
    ap.add_argument("--sin-escribir", action="store_true")
    args = ap.parse_args(argv)
    grav: dict[str, Gravedad] = {}
    por_sesion: dict[str, list[Ventana]] = {}
    for c in args.sesiones:
        try:
            por_sesion[c.name] = ventanas(c, grav)
        except SesionNoSirve as exc:
            print(f"{c.name}: {exc}, no entra")
    for s in [k for k, vs in por_sesion.items() if not vs]:
        print(f"{s}: ninguna ventana quieta, no entra")
        del por_sesion[s]
    if not por_sesion:
        raise SystemExit("ninguna sesion tiene ventanas quietas")
    for s, vs in por_sesion.items():
        print(f"{s}: {len(vs)} ventanas quietas, J2 {min(v.q_deg[1] for v in vs):.0f}.."
              f"{max(v.q_deg[1] for v in vs):.0f}, J3 {min(v.q_deg[2] for v in vs):.0f}.."
              f"{max(v.q_deg[2] for v in vs):.0f} grados")
    todas = [v for vs in por_sesion.values() for v in vs]
    try:
        fits = ajustar(todas)
    except ValueError as exc:
        raise SystemExit(f"no se puede ajustar: {exc}") from None
    print("\nAJUSTE (todas las ventanas de las sesiones dadas):")
    resumen(fits, todas)

    print("\nPRUEBA (lo que el filtro veria; las ventanas probadas no entraron al ajuste):")
    if args.probar:
        try:
            prueba = [v for c in args.probar for v in ventanas(c, grav)]
        except SesionNoSirve as exc:
            raise SystemExit(f"--probar: {exc}") from None
        probar(prueba, fits)
    elif len(por_sesion) > 1:
        for s in por_sesion:
            if len(por_sesion[s]) < 2:
                continue    # solo home: no hay nada que probar
            resto = [v for k, vs in por_sesion.items() if k != s for v in vs]
            try:
                probar(por_sesion[s], ajustar(resto))
            except ValueError as exc:
                print(f"  {s}: sin ella no se puede ajustar ({exc})")
    else:
        vs = todas
        try:
            probar(vs[:1] + vs[1::2], ajustar(vs[0::2]))
        except ValueError as exc:
            print(f"  con la mitad de las ventanas no se puede ajustar ({exc})")

    if args.sin_escribir:
        return 0
    ruta = repo_root() / dr.MONTAJE_RELATIVE
    r = input(f"\nEscribir {dr.MONTAJE_RELATIVE.as_posix()}"
              f"{' (reemplaza el actual)' if ruta.is_file() else ''}? [s/N] ").strip().lower()
    if r != "s":
        print("no se escribio nada")
        return 0
    datos = {
        "formato": 1,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "sesiones": sorted(por_sesion),
        "nota": "R lleva el marco del chip (mapa de ejes del config aplicado) al del sitio:"
                " v_sitio = R @ v. Acelerometro y giroscopo del mismo chip.",
        "links": {link: {"R": f.R.tolist(), "angulo_deg": f.angle_deg,
                         "eje": f.axis.tolist(), "abanico_deg": f.spread_deg,
                         "residuos_m_s2": f.residuals.tolist()}
                  for link, f in fits.items()},
    }
    ruta.write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8")
    print(f"escrito {dr.MONTAJE_RELATIVE.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

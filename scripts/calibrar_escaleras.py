"""Calibra el (x, y) de los 6 peldanos del banco apoyando el brazo real en cada uno.

    python scripts/calibrar_escaleras.py                      # mide los 6, 3 tomas c/u, COM7
    python scripts/calibrar_escaleras.py --puerto COM6 --tomas 5
    python scripts/calibrar_escaleras.py --peldanos A2,B3      # solo esos; el resto se conserva
    python scripts/calibrar_escaleras.py --desde-csv data/raw/stair_poses_promedio_X.csv
                                                              # sin brazo: rehace desde un CSV
    python scripts/calibrar_escaleras.py --no-escribir        # mide y muestra, no toca el XML

PARA QUE. `planear_escaleras.py` usa dos cosas que tienen que coincidir con el
banco:
  - los ANGULOS de cada peldano (`data/raw/stair_poses_promedio*.csv`, el mas
    reciente): son las metas del recorrido;
  - los BLOQUES de `mechanical/mujoco_assets/prop_escaleras_reales.xml`: contra
    ellos se revisan los choques del recorrido.
Si las escaleras se movieron, hay que rehacer las dos. Este script mide una vez
y actualiza las dos, para que no puedan quedar desparejas.

COMO. Suelta los servos (como `espejo_brazo.py` y la celda de las escaleras de
`Palletizer.ipynb`: por el puerto solo viajan `get_angles()`,
`release_all_servos()` y `focus_servo()`, NINGUN comando de movimiento). Para
cada peldano pide apoyar la cupula del FSR en el CENTRO del techo, quieta, y
Enter. Lee `N_LECTURAS` veces y rechaza la toma si algun eje se movio mas de
`TOL_DEG`. Entre tomas hay que levantar y volver a apoyar: el desvio entre
tomas es el error de colocacion a mano, y es lo que se reporta en mm.

Cada toma pasa por el modelo CON el adaptador (`MyPalletizer260_fsr.xml`,
cinematica pura, `mj_forward`, la misma `poner_pose` del espejo) y da la
posicion del sitio `efector`, la punta de la cupula. El centro del bloque es el
(x, y) medio de las tomas.

LA ALTURA IDENTIFICA AL PELDANO. Cada escalera tiene un bloque de 3, uno de 6 y
uno de 9 cm (de regla, en el XML). La punta del modelo, bien apoyada, queda
-0.3 a -4.8 mm del techo (el adaptador del modelo es ~4 mm mas largo que el
real, ver `planear_escaleras.py`). Asi que cada peldano medido se asigna al
bloque de SU escalera cuyo techo queda mas cerca de la punta:
  - si es otro nombre y cae dentro de `Z_AVISO_MM`, se RENOMBRA: se apoyo en
    otro peldano del pedido. Pasa: el 2026-12-14 "B1" y "B3" se tocaron al
    reves; el "B1" dio la punta +57.9 mm sobre el techo de 3 cm (88 mm: el de
    9 cm, a -2.1 de su techo) y el "B3" -60.6 bajo el de 9 (29 mm: el de 3, a
    -0.6). Renombrados, los dos se mueven 12 y 17 mm como los otros cuatro.
    El renombre se aplica a los CSV tambien, que es lo que usa el plan;
  - si NINGUN bloque de la escalera queda dentro, la altura CAMBIO de verdad:
    el techo nuevo es la punta menos el desvio mediano de los que si calzaron
    (el largo de mas de la punta del modelo), redondeado a 0.5 mm; el bloque
    sigue apoyado en el tablero (z = alto / 2).
`--sin-renombrar` apaga lo primero: todo lo que no calce con su propio bloque
cambia de altura. Es la falsacion: con los datos del 2026-12-14 da un B1 de
8.90 cm y un B3 de 3.05, geometria correcta con los nombres al reves.
El (x, y) no depende del largo de la punta: `act` queda vertical por el
paralelogramo, y con o sin adaptador la punta cae en el mismo (x, y) al 0.1 mm.

LO QUE ESCRIBE.
  - `data/raw/stair_poses_raw_<fecha>.csv` (cada toma) y
    `data/raw/stair_poses_promedio_<fecha>.csv` (una fila por peldano), con las
    columnas de la celda del notebook. Con `--peldanos`, el promedio copia los
    peldanos no medidos del CSV anterior, porque `planear_escaleras.py` exige
    los 6 en el mas reciente.
  - `prop_escaleras_reales.xml`: el `pos` (x, y) de cada `esc_*` medido, y z y
    alto solo si la altura cambio, previa confirmacion, y una linea de
    comentario con la fecha y el CSV. El resto del archivo queda igual. Git es
    el respaldo (`git diff` lo muestra).
  - Con `--desde-csv` y algun renombre, un par de CSV corregidos con fecha
    nueva (el original no se toca; con `--no-escribir`, nada).
Despues verifica: recompila `MyPalletizer260_fsr_escaleras.xml`, y con cada
pose medida la punta tiene que caer sobre el centro de SU bloque.

LO QUE NO HACE. No mide la orientacion de los bloques (van alineados con x/y
del mundo; base 3 x 3 cm contra una cupula de 3.6 cm, casi no cambia el
contacto). No planea: al final dice el comando de
`planear_escaleras.py`, que revisa choques y limites con los bloques nuevos.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from espejo_brazo import XML_FSR, XML_FSR_ESCALERAS, leer, poner_pose, suma_tendon, ultimo_csv

from erp.io.paths import resolve_repo_path
from erp.sim.plant import load_model

ORDEN = ("A1", "A2", "A3", "B1", "B2", "B3")   # el mismo de planear_escaleras.py
PROP_XML = Path("mechanical/mujoco_assets/prop_escaleras_reales.xml")
N_LECTURAS = 10          # lecturas por toma (las de la celda del notebook)
RATE_HZ = 15.0           # a la que se leen
TOL_DEG = 1.0            # movimiento pico a pico tolerado durante una toma
DISPERSION_AVISO_MM = 5.0   # tomas de un peldano mas separadas que esto: avisar
Z_AVISO_MM = (-15.0, 5.0)   # punta del modelo respecto del techo; fuera: avisar
MUEVE_AVISO_MM = 40.0    # un bloque que salta mas que esto: avisar (A/B cambiadas?)
LADO_M = 0.030           # base de cada bloque
MARCA = "calibrar_escaleras.py"


# -- modelo ------------------------------------------------------------------

class Cinematica:
    """El brazo con el adaptador del FSR, solo para pasar angulos a la punta."""

    def __init__(self) -> None:
        self.model, self.data = load_model(resolve_repo_path(*XML_FSR.parts))
        self.l0 = suma_tendon(self.model)

    def punta(self, api_deg: np.ndarray) -> np.ndarray:
        """(3,) sitio `efector` (punta de la cupula) en m, marco mundo, para (>=3,) grados API."""
        q = np.zeros(4)
        q[:3] = np.asarray(api_deg, dtype=np.float64)[:3]
        poner_pose(self.model, self.data, q, self.l0)
        return np.asarray(self.data.site("efector").xpos, dtype=np.float64).copy()


# -- el XML de los bloques ---------------------------------------------------

_GEOM = re.compile(r'(<geom\s+name="esc_(?P<n>[AB]\d)"[^>]*?\bpos=")(?P<pos>[^"]*)(")')
_SIZE = re.compile(r'<geom\s+name="esc_(?P<n>[AB]\d)"[^>]*?\bsize="(?P<size>[^"]*)"')
_SIZE_SUB = re.compile(r'(<geom\s+name="esc_(?P<n>[AB]\d)"[^>]*?\bsize=")(?P<size>[^"]*)(")')


def bloques_xml(texto: str) -> dict[str, tuple[np.ndarray, float]]:
    """{peldano: ((x, y, z) del centro en m, z del techo en m)} leidos del XML."""
    sizes = {m["n"]: [float(v) for v in m["size"].split()] for m in _SIZE.finditer(texto)}
    out = {}
    for m in _GEOM.finditer(texto):
        pos = np.array([float(v) for v in m["pos"].split()])
        out[m["n"]] = (pos, float(pos[2] + sizes[m["n"]][2]))
    if set(out) != set(ORDEN):
        raise SystemExit(f"{PROP_XML.name} no trae los 6 bloques esc_A1..esc_B3: {sorted(out)}")
    return out


def reescribir_xml(texto: str, centros: dict[str, np.ndarray], nota: str,
                   techos: dict[str, float] | None = None) -> str:
    """El XML con el (x, y) de cada bloque de `centros` cambiado, y z y alto de los de `techos`.

    `techos` da el techo nuevo en m: el bloque queda apoyado en el tablero, con
    `pos` z y `size` z iguales a la mitad. Lo demas queda intacto.

    La nota va en un comentario marcado justo despues de `<body name="escaleras_reales">`;
    si ya habia uno de una calibracion anterior, se reemplaza.
    """
    techos = techos or {}

    def cambiar(m: re.Match[str]) -> str:
        n = m["n"]
        if n not in centros and n not in techos:
            return m.group(0)
        x, y, z = m["pos"].split()
        if n in centros:
            x, y = (f"{v:.4f}" for v in centros[n][:2])
        if n in techos:
            z = f"{techos[n] / 2:.4f}"
        return f"{m.group(1)}{x} {y} {z}{m.group(4)}"

    def alto(m: re.Match[str]) -> str:
        n = m["n"]
        if n not in techos:
            return m.group(0)
        sx, sy, _ = m["size"].split()
        return f"{m.group(1)}{sx} {sy} {techos[n] / 2:.4f}{m.group(4)}"

    nuevo, k = _GEOM.subn(cambiar, texto)
    if k != len(ORDEN):
        raise RuntimeError(f"se esperaban {len(ORDEN)} geoms esc_*, hay {k}")
    nuevo = _SIZE_SUB.sub(alto, nuevo)
    comentario = f"<!-- {MARCA}: {nota} -->"
    viejo = re.compile(rf"<!-- {re.escape(MARCA)}:.*?-->")
    if viejo.search(nuevo):
        return viejo.sub(lambda _: comentario, nuevo, count=1)
    cuerpo = re.search(r'([ \t]*)<body name="escaleras_reales">\n', nuevo)
    if cuerpo is None:
        raise RuntimeError('no esta <body name="escaleras_reales"> en el XML')
    sangria = cuerpo.group(1) + "  "
    return nuevo[:cuerpo.end()] + f"{sangria}{comentario}\n" + nuevo[cuerpo.end():]


# -- captura con el brazo ----------------------------------------------------

def tomar(mc: Any, *, reloj: Callable[[], float] = time.perf_counter,
          dormir: Callable[[float], None] = time.sleep) -> tuple[np.ndarray, np.ndarray] | str:
    """(media, desvio) de `N_LECTURAS` lecturas en grados API, o un motivo de rechazo."""
    lect, periodo, t0 = [], 1.0 / RATE_HZ, reloj()
    for i in range(N_LECTURAS):
        espera = t0 + i * periodo - reloj()
        if espera > 0:
            dormir(espera)
        q = leer(mc)
        if q is not None:
            lect.append(q)
    if len(lect) < max(3, N_LECTURAS // 2):
        return f"solo {len(lect)} de {N_LECTURAS} lecturas validas"
    d = np.array(lect)
    mov = float(np.nanmax(np.ptp(d, axis=0)))
    if mov > TOL_DEG:
        return f"el brazo se movio {mov:.2f} grados durante la lectura (tol {TOL_DEG})"
    return np.nanmean(d, axis=0), np.nanstd(d, axis=0)


def capturar(mc: Any, peldanos: list[str], tomas: int, kin: Cinematica,
             viejos: dict[str, tuple[np.ndarray, float]],
             confirmar: Callable[[str], str] = input) -> list[dict[str, Any]]:
    """Una fila por toma aceptada: escalera, peldano, rep, t, j1..j4, s1..s4.

    Los servos se sueltan al empezar y se reactivan SIEMPRE al final.
    """
    filas: list[dict[str, Any]] = []
    confirmar("Los servos se van a SOLTAR y el brazo queda flojo. Sostenelo y apreta Enter... ")
    mc.release_all_servos()
    try:
        for p in peldanos:
            centro_viejo, techo = viejos[p]
            rep = 1
            while rep <= tomas:
                accion = "LEVANTA y volve a apoyar" if rep > 1 else "apoya"
                r = confirmar(f"[{p} toma {rep}/{tomas}] {accion} la cupula en el CENTRO del"
                              " techo, quieta, y Enter (s=saltar peldano, q=terminar) ")
                r = (r or "").strip().lower()
                if r == "q":
                    print("Terminado antes: se usa lo capturado hasta aca.")
                    return filas
                if r == "s":
                    break
                res = tomar(mc)
                if isinstance(res, str):
                    print(f"  {res}: se repite.")
                    continue
                m, s = res
                x = kin.punta(m)
                dxy = (x[:2] - centro_viejo[:2]) * 1000.0
                print(f"  OK  J1 {m[0]:7.2f}  J2 {m[1]:7.2f}  J3 {m[2]:7.2f}   punta x"
                      f" {x[0] * 100:6.2f} y {x[1] * 100:6.2f} cm; respecto del bloque"
                      f" actual dx {dxy[0]:+5.1f} dy {dxy[1]:+5.1f} mm,"
                      f" z {(x[2] - techo) * 1000:+5.1f} mm del techo")
                filas.append({"escalera": p[0], "peldano": int(p[1:]), "rep": rep,
                              "t": time.perf_counter(),
                              **{f"j{j + 1}": float(m[j]) for j in range(4)},
                              **{f"s{j + 1}": float(s[j]) for j in range(4)}})
                rep += 1
    except KeyboardInterrupt:
        print("Interrumpido: se usa lo capturado hasta aca.")
    finally:
        confirmar("SOSTENE el brazo: Enter para reactivar los servos... ")
        for sid in (1, 2, 3, 4):
            mc.focus_servo(sid)
        print("servos activos.")
    return filas


# -- CSVs --------------------------------------------------------------------

COLS_RAW = ["escalera", "peldano", "rep", "t", "j1", "j2", "j3", "j4", "s1", "s2", "s3", "s4"]
COLS_PROM = ["escalera", "peldano", "n", "j1", "j2", "j3", "j4", "d1", "d2", "d3", "d4"]


def leer_csv(path: Path) -> list[dict[str, Any]]:
    """Filas de un CSV de poses (crudo o de promedios) como dicts."""
    filas = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                                        encoding="utf-8"))
    return [{k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in filas.dtype.names}
            for r in filas]


def escribir_csv(path: Path, cols: list[str], filas: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in filas:
            f.write(",".join(str(r[c]) if c in ("escalera", "peldano", "rep", "n")
                             else f"{float(r[c]):.6f}" for c in cols) + "\n")


def promediar(filas: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{peldano: fila de promedios} con media y desvio ENTRE tomas, grados API."""
    grupos: dict[str, list[list[float]]] = {}
    for r in filas:
        grupos.setdefault(f"{r['escalera']}{r['peldano']}", []).append(
            [float(r[f"j{j}"]) for j in range(1, 5)])
    out = {}
    for p, qs in grupos.items():
        q = np.array(qs)
        out[p] = {"escalera": p[0], "peldano": int(p[1:]), "n": len(q),
                  **{f"j{j + 1}": q[:, j].mean() for j in range(4)},
                  **{f"d{j + 1}": q[:, j].std() for j in range(4)}}
    return out


# -- de tomas a centros ------------------------------------------------------

def centros(filas: list[dict[str, Any]],
            kin: Cinematica) -> dict[str, tuple[np.ndarray, float, int]]:
    """{peldano: ((x, y, z) medio de la punta en m, dispersion xy max en mm, n tomas)}.

    Una fila de un CSV de PROMEDIOS cuenta sus `n` tomas, pero su dispersion es 0:
    las tomas individuales no estan.
    """
    puntas: dict[str, list[np.ndarray]] = {}
    n_tomas: dict[str, int] = {}
    for r in filas:
        p = f"{r['escalera']}{r['peldano']}"
        puntas.setdefault(p, []).append(
            kin.punta(np.array([r["j1"], r["j2"], r["j3"]], dtype=np.float64)))
        n_tomas[p] = n_tomas.get(p, 0) + int(r.get("n", 1))
    out = {}
    for p, xs in puntas.items():
        a = np.array(xs)
        c = a.mean(axis=0)
        disp = float(np.max(np.linalg.norm(a[:, :2] - c[:2], axis=1))) * 1000.0
        out[p] = (c, disp, n_tomas[p])
    return out


def identificar(medidos: dict[str, tuple[np.ndarray, float, int]],
                viejos: dict[str, tuple[np.ndarray, float]],
                renombrar: bool = True) -> tuple[dict[str, str], dict[str, float]]:
    """({medido: bloque}, {bloque: techo nuevo en m}) por la ALTURA de la punta.

    Regla del docstring del modulo. Sale con SystemExit si dos peldanos medidos
    caen en el mismo bloque: eso no se puede arreglar renombrando.
    """
    lo, hi = (v / 1000.0 for v in Z_AVISO_MM)
    destino: dict[str, str] = {}
    desvios: list[float] = []
    for p, (c, _, _) in medidos.items():
        propios = [b for b in ORDEN if b[0] == p[0]] if renombrar else [p]
        b = min(propios, key=lambda b: abs(c[2] - viejos[b][1]))
        dz = c[2] - viejos[b][1]
        if lo <= dz <= hi:
            destino[p] = b
            desvios.append(dz)
        else:
            destino[p] = p      # ningun bloque calza: la altura cambio
    usados = list(destino.values())
    dobles = sorted({b for b in usados if usados.count(b) > 1})
    if dobles:
        raise SystemExit(f"dos peldanos medidos caen en el mismo bloque {dobles}"
                         f" ({destino}): repetir la medicion de esos")
    desvio = float(np.median(desvios)) if desvios else 0.0
    techos = {destino[p]: round((c[2] - desvio) * 2000.0) / 2000.0
              for p, (c, _, _) in medidos.items()
              if not lo <= c[2] - viejos[destino[p]][1] <= hi}
    return destino, techos


def avisos(nuevos: dict[str, np.ndarray], todos: dict[str, np.ndarray]) -> list[str]:
    """Lo que no tiene sentido fisico: dos bloques de 3 cm encimados."""
    out = []
    nombres = sorted(todos)
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            if a not in nuevos and b not in nuevos:
                continue
            d = np.abs(todos[a][:2] - todos[b][:2])
            if d[0] < LADO_M and d[1] < LADO_M:
                out.append(f"{a} y {b} se ENCIMAN (centros a {d[0] * 1000:.0f} x"
                           f" {d[1] * 1000:.0f} mm, base {LADO_M * 1000:.0f} mm): un peldano"
                           " mal nombrado o mal apoyado")
    return out


def verificar(medidos: dict[str, dict[str, Any]]) -> list[str]:
    """Recompila el modelo con los bloques nuevos y mira donde cae cada pose medida.

    Devuelve problemas (vacio = bien): la punta de cada pose tiene que quedar
    sobre la huella de SU bloque y a `Z_AVISO_MM` de su techo, y el brazo en
    home no puede tocar ninguno.
    """
    from espejo_brazo import clasificar, poner_q

    model, data = load_model(resolve_repo_path(*XML_FSR_ESCALERAS.parts))
    l0 = suma_tendon(model)
    out = []
    for p, r in medidos.items():
        poner_pose(model, data, np.array([r["j1"], r["j2"], r["j3"], 0.0]), l0)
        punta = np.asarray(data.site("efector").xpos)
        g = model.geom(f"esc_{p}")
        d = np.abs(punta[:2] - np.asarray(model.geom_pos[g.id][:2])) * 1000.0
        if np.max(d) > 1.0:
            out.append(f"{p}: la pose media cae a {d[0]:.1f} x {d[1]:.1f} mm del centro")
        techo = float(model.geom_pos[g.id][2] + model.geom_size[g.id][2])
        dz = (float(punta[2]) - techo) * 1000.0
        if not Z_AVISO_MM[0] <= dz <= Z_AVISO_MM[1]:
            out.append(f"{p}: la punta queda a {dz:+.1f} mm de su techo")
    poner_q(model, data, np.zeros(3), l0)
    choca = {k: v for k, v in clasificar(model, data).items() if k.startswith("esc_")}
    if choca:
        out.append(f"en home la herramienta toca {sorted(choca)}")
    return out


# -- main --------------------------------------------------------------------

def abrir_brazo(puerto: str) -> Any:
    from pymycobot import MyPalletizer260

    try:
        mc = MyPalletizer260(puerto)
    except Exception as err:   # serial.SerialException; pyserial no se importa aca
        if "denied" in str(err).lower() or "denegado" in str(err).lower():
            raise SystemExit(f"{puerto} esta OCUPADO por otro programa (acceso denegado): un"
                             " notebook o una demo con el brazo abierto. Cerralo y reintenta."
                             ) from err
        raise
    time.sleep(0.5)   # que el puerto abra antes de la primera lectura
    q0 = leer(mc)
    if q0 is None:
        raise SystemExit(f"get_angles() no devolvio angulos por {puerto}: brazo apagado,"
                         " puerto equivocado u otro programa usandolo.")
    print("pose actual (grados API): " + ", ".join(f"J{k + 1}={v:.1f}" for k, v in enumerate(q0)))
    return mc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--puerto", default="COM7", help="puerto serie del brazo")
    ap.add_argument("--tomas", type=int, default=3, help="tomas por peldano (el notebook usaba 5)")
    ap.add_argument("--peldanos", default=",".join(ORDEN),
                    help="cuales medir, separados por coma (default: los 6)")
    ap.add_argument("--desde-csv", type=Path, default=None,
                    help="sin brazo: tomar los angulos de este CSV (crudo o de promedios)")
    ap.add_argument("--no-escribir", action="store_true",
                    help="solo mostrar: no escribir el XML ni CSV corregidos")
    ap.add_argument("--si", action="store_true", help="escribir el XML sin preguntar")
    ap.add_argument("--sin-renombrar", action="store_true",
                    help="no reasignar peldanos por altura: lo que no calce cambia de alto")
    args = ap.parse_args()

    peldanos = [p.strip().upper() for p in args.peldanos.split(",") if p.strip()]
    if not peldanos or any(p not in ORDEN for p in peldanos):
        raise SystemExit(f"--peldanos: cada uno de {ORDEN}, recibido {args.peldanos!r}")
    if args.tomas < 1:
        raise SystemExit("--tomas >= 1")

    kin = Cinematica()
    xml_path = resolve_repo_path(*PROP_XML.parts)
    texto = xml_path.read_text(encoding="utf-8")
    viejos = bloques_xml(texto)
    anterior = ultimo_csv()
    fecha = time.strftime("%Y%m%d_%H%M%S")
    raw_dir = resolve_repo_path("data", "raw", must_exist=False)

    if args.desde_csv is not None:
        filas = [r for r in leer_csv(args.desde_csv)
                 if f"{r['escalera']}{r['peldano']}" in peldanos]
        origen = args.desde_csv.name
        print(f"angulos de {args.desde_csv} ({len(filas)} filas); no se abre ningun puerto")
    else:
        mc = abrir_brazo(args.puerto)
        filas = capturar(mc, peldanos, args.tomas, kin, viejos)
        if not filas:
            print("nada capturado: no se escribe nada.")
            return 1
        origen = ""

    medidos = centros(filas, kin)
    if not medidos:
        raise SystemExit("ningun peldano pedido esta en los datos")

    # Por la altura: renombres primero (cambian a que bloque va cada toma, y
    # por eso van ANTES de escribir los CSV), alturas nuevas despues.
    destino, techos = identificar(medidos, viejos, renombrar=not args.sin_renombrar)
    renombres = {p: b for p, b in destino.items() if p != b}
    for p, b in renombres.items():
        z = medidos[p][0][2]
        print(f"RENOMBRADO: lo medido como {p} es {b} por la altura: punta a"
              f" {z * 1000:.1f} mm, techo de {b} {viejos[b][1] * 1000:.0f} mm"
              f" ({(z - viejos[b][1]) * 1000:+.1f}), de {p} {viejos[p][1] * 1000:.0f} mm")
    if renombres:
        for r in filas:
            b = destino.get(f"{r['escalera']}{r['peldano']}")
            if b is not None:
                r["peldano"] = int(b[1:])
        medidos = centros(filas, kin)
    for b, techo in techos.items():
        print(f"ALTURA NUEVA: {b} de {viejos[b][1] * 1000:.0f} a {techo * 1000:.1f} mm"
              " (ningun bloque de su escalera calza con la punta)")

    if args.desde_csv is None or (renombres and not args.no_escribir):
        prom = promediar(filas)
        # Los no medidos, del CSV anterior: planear_escaleras.py exige los 6.
        faltan = [p for p in ORDEN if p not in prom]
        if faltan and anterior is not None:
            for r in leer_csv(anterior):
                p = f"{r['escalera']}{r['peldano']}"
                if p in faltan:
                    prom[p] = r
            print(f"peldanos {faltan} copiados de {anterior.name}")
        raw_csv = raw_dir / f"stair_poses_raw_{fecha}.csv"
        prom_csv = raw_dir / f"stair_poses_promedio_{fecha}.csv"
        if "rep" in filas[0]:
            escribir_csv(raw_csv, COLS_RAW, filas)
        escribir_csv(prom_csv, COLS_PROM, [prom[p] for p in ORDEN if p in prom])
        print(f"guardado {prom_csv.name}{' y ' + raw_csv.name if 'rep' in filas[0] else ''}"
              f"{' (nombres corregidos)' if renombres else ''}; planear_escaleras.py lo"
              " toma por ser el mas reciente")
        origen = f"{origen} -> {prom_csv.name}" if origen else prom_csv.name

    print(f"\n{'peldano':<8}{'n':>3}{'x cm':>9}{'y cm':>9}{'antes x':>10}{'antes y':>9}"
          f"{'mueve mm':>10}{'disp mm':>9}{'techo mm':>10}{'z vs techo':>12}")
    nuevos: dict[str, np.ndarray] = {}
    alertas: list[str] = []
    for p in ORDEN:
        if p not in medidos:
            continue
        c, disp, n = medidos[p]
        viejo, techo_viejo = viejos[p]
        techo = techos.get(p, techo_viejo)
        mueve = float(np.linalg.norm(c[:2] - viejo[:2])) * 1000.0
        dz = (c[2] - techo) * 1000.0
        marca = "*" if p in techos else " "
        print(f"{p:<8}{n:>3}{c[0] * 100:9.2f}{c[1] * 100:9.2f}{viejo[0] * 100:10.2f}"
              f"{viejo[1] * 100:9.2f}{mueve:10.1f}{disp:9.1f}{techo * 1000:9.1f}{marca}"
              f"{dz:+11.1f}")
        nuevos[p] = c
        if disp > DISPERSION_AVISO_MM:
            alertas.append(f"{p}: tomas separadas hasta {disp:.1f} mm (aviso desde"
                           f" {DISPERSION_AVISO_MM:g}): apoyo a mano poco repetible")
        if mueve > MUEVE_AVISO_MM:
            alertas.append(f"{p}: el bloque se mueve {mueve:.0f} mm. Si las escaleras no se"
                           " movieron tanto, revisar los nombres: A es J1 POSITIVO (x < 0)")
    if techos:
        alertas.append("techo con * = altura nueva; medir el bloque con regla para confirmarla")
    todos = {p: (nuevos[p] if p in nuevos else viejos[p][0]) for p in ORDEN}
    alertas += avisos(nuevos, todos)
    for a in alertas:
        print(f"AVISO: {a}")

    if args.no_escribir:
        print(f"\n--no-escribir: {PROP_XML.name} no se toca.")
        return 0
    if not args.si:
        r = input(f"\nEscribir estos bloques en {PROP_XML.name}? [s/N] ").strip().lower()
        if r not in ("s", "si", "y"):
            print("no se escribio el XML.")
            return 0
    f = f"{fecha[:4]}-{fecha[4:6]}-{fecha[6:8]}"
    nota = f"(x, y) de {', '.join(p for p in ORDEN if p in nuevos)} medidos el {f} desde {origen}"
    nota += ("; alto nuevo de " + ", ".join(sorted(techos)) + ", el resto de regla" if techos
             else "; z y alto de regla")
    xml_path.write_text(reescribir_xml(texto, nuevos, nota, techos), encoding="utf-8")
    print(f"escrito {xml_path} (git diff lo muestra)")

    problemas = verificar(promediar(filas))
    for pr in problemas:
        print(f"VERIFICACION: {pr}")
    if not problemas:
        print("verificado: el modelo compila, cada pose cae sobre su bloque y home no toca nada.")
    print("\nsiguiente: python scripts/planear_escaleras.py --ver   (revisa choques y limites"
          " con los bloques nuevos y rehace data/processed/plan_escaleras.csv)")
    return 1 if problemas else 0

if __name__ == "__main__":
    sys.exit(main())

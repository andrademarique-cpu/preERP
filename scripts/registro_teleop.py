"""El registro de una sesion de `demo_teleop.py`, para reproducir bugs a mano.

QUE SE GUARDA Y POR QUE ALCANZA. La demo simulada es DETERMINISTA: la fisica no
tiene azar, el sensor virtual saca su ruido de una semilla fija (`seed=0`) y el
filtro es aritmetica. Lo unico que cambia de una corrida a otra es la CONSIGNA
que el teclado y el panel producen tick a tick. Asi que el registro guarda esa
consigna con precision completa (`repr` de float64, ida y vuelta exacta), y con
eso `--reproducir` rehace la sesion entera, bit a bit, sin tocar una tecla.

Lo demas que se guarda NO hace falta para reproducir; sirve para ENCONTRAR el
bug y para comprobar la reproduccion:

  - el estimado `x` completo, tambien con `repr`: al reproducir se compara
    contra el, y el primer tick distinto dice que el codigo o la configuracion
    cambiaron desde la sesion (que es justo lo que se quiere ver despues de un
    arreglo);
  - sigma de `P`, la verdad de la planta, las teclas, la finura y los
    contadores del runner, por tick;
  - CADA actualizacion aplicada, con su z, su innovacion y su NIS. Se toman
    del EKF mismo y no de lo que devuelve `FilterRunner.ingest`, que devuelve
    solo la ULTIMA de las que libera en una llamada: medido 2026-12-14, la
    demo perdia asi 47 de 576 actualizaciones (8%) en su NIS y su contador;
  - el tiempo de pared y lo que tardo cada tick (un cuadro lento es un bug de
    otra clase, que la simulacion no ve: su tiempo es el de los pasos);
  - git (commit, archivos sucios, hash del diff), versiones y constantes, para
    saber CON QUE codigo se grabo. Gran parte del arbol vive sin commitear, y
    sin el hash del diff "mismo commit" no garantiza "mismo codigo".

DONDE. `data/sessions/teleop-sim/<fecha>/`, al lado de las sesiones del brazo
real y en el mismo `.gitignore`. Nunca en `data/raw/` ni `data/processed/`,
que alimentan el golden. Una sesion que valga se promueve a mano.

ROBUSTO A UNA CAIDA. `meta.json` se escribe al ARRANCAR y se reescribe al
cerrar; los CSV se vacian a disco cada `VACIAR_CADA` ticks. Si la demo se cae,
lo grabado hasta el ultimo segundo queda, y un error dentro del tick de Qt
(que Qt no deja subir) se anota en `meta.json` con su traceback.

TAMANO: ~25 KB/s a 60 Hz, ~1.5 MB por minuto de sesion.

Castellano, como los scripts que lo usan. No pasa por CI: correr `ruff` a mano.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

FORMATO = 1
VACIAR_CADA = 60            # ticks: un segundo a 60 Hz
SUBDIR = Path("data") / "sessions" / "teleop-sim"


def _git(raiz: Path) -> dict[str, Any]:
    """Commit, archivos sucios y sha256 de `git diff HEAD`. Vacio si no hay git."""
    # BYTES, no `text=True`: en Windows eso decodifica con cp1252, y un diff con
    # UTF-8 (un "⁻" lleva el byte 0x81) mataba el hilo lector con
    # UnicodeDecodeError y `stdout` volvia None (sesion 20261215-193031, que se
    # cayo al arrancar). El sha se toma de los bytes crudos del diff.
    def correr(*a: str) -> bytes:
        return subprocess.run(["git", *a], cwd=raiz, capture_output=True,
                              check=True, timeout=10).stdout

    def texto(*a: str) -> str:
        return correr(*a).decode("utf-8", errors="replace")
    try:
        sucios = [ln[3:] for ln in texto("status", "--porcelain").splitlines() if ln]
        return {
            "commit": texto("rev-parse", "HEAD").strip(),
            "sucios": sucios,
            "diff_sha256": hashlib.sha256(correr("diff", "HEAD")).hexdigest(),
        }
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": repr(e)}


def _f(v: float) -> str:
    """Float con ida y vuelta EXACTA (repr de float64)."""
    return repr(float(v))


def _g(v: float) -> str:
    """Float para leer, no para reproducir."""
    return f"{float(v):.7g}"


class Registro:
    """Graba una sesion. `tick(teleop, ms)` una vez por tick, `cerrar()` al final."""

    def __init__(self, raiz: Path, teleop: Any, args: dict[str, Any],
                 constantes: dict[str, Any], argv: list[str]) -> None:
        self.dir = raiz / SUBDIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        self.n_ticks = 0
        self.errores: list[str] = []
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
                "mujoco": _version_mujoco(),
                "plataforma": platform.platform(),
            },
            "nx": int(teleop.nx),
            "nv": int(teleop.model_b.nv),
            "filas_sensor": [int(r) for r in teleop.sensor.rows],
            "fin": None,
            "errores": self.errores,
        }
        self._escribir_meta()

        nx, nz = int(teleop.nx), int(teleop.sensor.rows.size)
        self._f_ticks = open(self.dir / "ticks.csv", "w", newline="", encoding="utf-8")
        self._w_ticks = csv.writer(self._f_ticks)
        self._w_ticks.writerow(
            ["tick", "t", "pared_s", "ms_tick"]
            + [f"ctrl_{i}" for i in range(3)] + [f"objetivo_{i}" for i in range(3)]
            + ["teclas", "nivel", "paso_a_paso"]
            + [f"q_planta_{i}" for i in range(int(teleop.model.nq))]
            + [f"x_{i}" for i in range(nx)] + [f"sig_{i}" for i in range(nx)]
            + ["pasos", "aplicadas", "descartadas", "pendientes"]
        )
        self._f_upd = open(self.dir / "actualizaciones.csv", "w", newline="", encoding="utf-8")
        self._w_upd = csv.writer(self._f_upd)
        ny = int(teleop.imu_rows.size)
        self._w_upd.writerow(["tick", "paso", "t_muestra", "nis"]
                             + [f"z_{i}" for i in range(nz)] + [f"y_{i}" for i in range(ny)])

    def _escribir_meta(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def tick(self, teleop: Any, ms_tick: float) -> None:
        """Una fila de `ticks.csv` y las actualizaciones aplicadas en este tick."""
        k = self.n_ticks
        x = np.asarray(teleop.ekf.x, dtype=np.float64)
        sig = np.sqrt(np.clip(np.diag(np.asarray(teleop.ekf.P, dtype=np.float64)), 0.0, None))
        teclas = ";".join(f"{j}{'+' if s > 0 else '-'}" for j, s in sorted(teleop.held.items()))
        r = teleop.runner
        self._w_ticks.writerow(
            [k, _f(teleop.t), _g(time.perf_counter() - self._t0), _g(ms_tick)]
            + [_f(v) for v in teleop.ctrl] + [_f(v) for v in teleop.target]
            + [teclas, teleop.level + 1, int(teleop.step_mode)]
            + [_g(v) for v in np.asarray(teleop.data.qpos, dtype=np.float64)]
            + [_f(v) for v in x] + [_g(v) for v in sig]
            + [r.steps, teleop.applied, r.discarded, r.pending]
        )
        for paso, t_m, z, y, nis in teleop.actualizaciones_tick:
            self._w_upd.writerow([k, paso, _f(t_m), _f(nis)]
                                 + [_f(v) for v in z] + [_f(v) for v in y])
        self.n_ticks += 1
        if self.n_ticks % VACIAR_CADA == 0:
            self._f_ticks.flush()
            self._f_upd.flush()

    def error(self, texto: str) -> None:
        """Un error dentro del tick, con su traceback. Se escribe ya."""
        self.errores.append(f"tick {self.n_ticks}: {texto}")
        self._f_ticks.flush()
        self._f_upd.flush()
        self._escribir_meta()

    def cerrar(self, teleop: Any, motivo: str) -> Path:
        """Vacia los CSV y completa `meta.json` con el resumen de la sesion."""
        self._f_ticks.close()
        self._f_upd.close()
        nis = np.asarray(teleop.nis, dtype=np.float64)
        self.meta["fin"] = {
            "motivo": motivo,
            "ticks": self.n_ticks,
            "duracion_sim_s": float(teleop.t),
            "duracion_pared_s": time.perf_counter() - self._t0,
            "predicts": int(teleop.runner.steps),
            "aplicadas": int(teleop.applied),
            "descartadas": int(teleop.runner.discarded),
            "nis_mediana": float(np.median(nis)) if nis.size else None,
            "nis_media": float(nis.mean()) if nis.size else None,
        }
        self._escribir_meta()
        return self.dir


def _version_mujoco() -> str:
    import mujoco

    return str(mujoco.__version__)


def cargar(dir_sesion: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """-> (meta, columnas de `ticks.csv` que hacen falta para reproducir).

    `ctrl` (ticks, 3) y `x` (ticks, nx) en float64 exacto: se escribieron con
    `repr`, asi que `float()` devuelve el mismo bit.
    """
    meta = json.loads((dir_sesion / "meta.json").read_text(encoding="utf-8"))
    if meta.get("formato") != FORMATO:
        raise SystemExit(f"formato de registro {meta.get('formato')}, este codigo lee {FORMATO}")
    with open(dir_sesion / "ticks.csv", newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        raise SystemExit(f"{dir_sesion / 'ticks.csv'} no tiene ticks")
    nx = int(meta["nx"])
    cols = {
        "ctrl": np.array([[float(fl[f"ctrl_{i}"]) for i in range(3)] for fl in filas]),
        "x": np.array([[float(fl[f"x_{i}"]) for i in range(nx)] for fl in filas]),
        "aplicadas": np.array([int(fl["aplicadas"]) for fl in filas]),
    }
    return meta, cols

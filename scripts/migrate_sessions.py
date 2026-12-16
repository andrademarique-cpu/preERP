"""Convert saved teleop sessions from log format 1 (Spanish) to format 2 (English).

    python scripts/migrate_sessions.py --dry-run     # list what would change
    python scripts/migrate_sessions.py               # back up, then migrate in place

Format 1 was written by ``registro_teleop.py`` / ``registro_teleop_real.py`` until
2026-12-15. Format 2 (``teleop_log.py``, ``teleop_log_real.py``) has the same data
and the same numbers under English file names, CSV columns, meta keys and the few
string values that were Spanish. Numeric cells are copied as text, never parsed,
so every number keeps its exact digits and a migrated session still replays bit
for bit (``analyze_real_session.py`` and ``demo_teleop.py --replay --headless``
refuse to continue if it does not).

Before touching anything the whole ``data/sessions`` tree is copied to
``--backup`` (default ``data/sessions_backup_format1/``, git-ignored). The copy is
refused if that folder already exists, so a second run cannot overwrite the only
original. A session already in format 2 is left alone, so the script can be
re-run with ``--no-backup`` after a partial run.

Three kinds of session folder are handled:
  * real-arm sessions with ``meta.json`` (format 1): every file;
  * simulated sessions under ``teleop-sim/`` (format 1): ``meta.json``, ``ticks.csv``,
    ``actualizaciones.csv``;
  * the older real-arm sessions with no ``meta.json``: only ``summary.txt``.

An ``analisis/`` folder is removed from the migrated session: it is output of the
old analysis script (Spanish names inside), it is in the backup, and
``python scripts/analyze_real_session.py <session>`` regenerates it as ``analysis/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from erp.io.paths import repo_root

NEW_FORMAT = 2

# ---------------------------------------------------------------- file names

REAL_FILES = {
    "muestras.csv": "samples.csv",
    "actualizaciones.csv": "updates.csv",
    "contactos.csv": "contacts.csv",
    "consignas.csv": "setpoints.csv",
    "brazo.csv": "arm.csv",
}

# ---------------------------------------------------------------- CSV columns
# Indexed columns (``objetivo_0``...) are renamed by prefix, see ``_column``.

COLUMNS = {
    "pared_s": "wall_s",
    "ms_calculo": "ms_compute",
    "teclas": "keys",
    "nivel": "level",
    "paso_a_paso": "step_mode",
    "tray_estado": "traj_state",
    "tray_pase": "traj_pass",
    "d_planta": "d_plant",
    "fsr_ultimo": "fsr_last",
    "pasos": "steps",
    "aplicadas": "applied",
    "descartadas": "discarded",
    "pendientes": "pending",
    "t_muestra": "t_sample",
    "paso": "step",
    "lectura": "reading",
    "d_antes": "d_before",
    "innovacion": "innovation",
    "t_pedido": "t_request",
    "t_respuesta": "t_response",
    "tipo": "kind",
}
PREFIXES = {"objetivo_": "target_", "q_planta_": "q_plant_"}

# Values of the string columns.
TRAJ_STATES = {
    "ninguna": "none", "espera": "wait", "pase": "pass", "pausa": "pause",
    "cola": "tail", "fin": "done", "abortada": "aborted",
}
READ_KINDS = {"angulos": "angles"}
VALUE_COLUMNS = {"traj_state": TRAJ_STATES, "kind": READ_KINDS}

# ---------------------------------------------------------------- meta.json
# One map per level of the document; a nested dict is renamed with the map of
# its (already renamed) parent key.

META_TOP = {
    "formato": "format", "fecha": "date", "constantes": "constants",
    "versiones": "versions", "brazo": "arm", "fila_fsr": "fsr_row",
    "umbral_fsr": "fsr_threshold", "unidad_fsr": "fsr_unit", "fsr_reposo": "fsr_rest",
    "horizonte_s": "horizon_s", "filas_sensor": "sensor_rows", "filas_imu": "imu_rows",
    "sesgo": "bias", "montaje": "mounting", "inclinacion_reposo_deg": "rest_tilt_deg",
    "calibracion": "calibration", "trayectoria": "trajectory", "lector": "reader",
    "fin": "end", "errores": "errors",
}
META_NESTED = {
    "versions": {"plataforma": "platform"},
    "git": {"sucios": "dirty"},
    "arm": {"nombre": "name", "lectura_home_deg": "home_reading_deg"},
    "mounting": {"archivo": "file"},
    "calibration": {"valida": "valid", "nota": "note", "intentos": "attempts"},
    "trajectory": {"nombre": "name", "ritmo": "pace", "repeticiones": "repetitions",
                   "duracion_plan_s": "plan_duration_s"},
    "reader": {"periodo_s": "period_s", "lentos": "slow", "fallas": "failures",
               "excepciones": "exceptions", "esperas_guarda": "guard_waits",
               "guarda_envio_s": "send_guard_s", "errores": "errors"},
    "end": {"motivo": "reason", "duracion_pared_s": "wall_duration_s",
            "duracion_sim_s": "sim_duration_s", "aplicadas": "applied",
            "descartadas": "discarded", "canales_robustos": "robust_channels",
            "consignas": "setpoints", "contacto_on": "contact_on",
            "contacto_off": "contact_off", "nis_mediana": "nis_median",
            "nis_media": "nis_mean", "tray_estado": "traj_state", "tray_pase": "traj_pass",
            "tray_recortes": "traj_clips", "tray_frenados": "traj_holds"},
    "constants": {"ACC_MODELO": "ACC_MODEL", "FSR_UMBRAL_N": "FSR_THRESHOLD_N",
                  "LIMITES_FILTRO": "FILTER_LIMITS", "RITMO_MARGEN": "PACE_MARGIN",
                  "ESPERA_INICIO_S": "START_WAIT_S", "PAUSA_PASES_S": "PASS_PAUSE_S",
                  "COLA_S": "TAIL_S", "BARRIDO_AMP_DEG": "SWEEP_AMP_DEG",
                  "BARRIDO_PERIODO_S": "SWEEP_PERIOD_S", "pasos_por_tick": "steps_per_tick",
                  "semilla_sensor": "sensor_seed"},
    "args": {"sin_fsr": "no_fsr", "fsr_umbral_mv": "fsr_threshold_mv", "guardar": "save",
             "no_guardar": "no_save", "trayectoria": "trajectory",
             "repeticiones": "repetitions", "lectura_hz": "read_hz",
             "sin_lectura": "no_readback", "leer_is_moving": "read_is_moving",
             "reproducir": "replay", "sin_ventana": "headless"},
}
PROPS = {"escaleras": "stairs", "fsr_escaleras": "fsr_stairs"}
ACC_MODELS = {"gravedad": "gravity", "completo": "full"}
REASONS = {"fin de la sesion": "end of session", "salida": "exit",
           "ventana cerrada": "window closed"}
# A trajectory a session recorded: the built-in name, and a plan file renamed since.
TRAJECTORY_NAMES = {"barrido": "sweep"}
RENAMED_FILES = {"plan_escaleras.csv": "stair_plan.csv"}

# ---------------------------------------------------------------- summary.txt

SUMMARY = [
    ("bias (valido)", "bias (valid)"),
    ("bias (SIN)", "bias (NONE)"),
    ("fsr: si", "fsr: yes"),
    ("  ritmo ", "  pace "),
    (", objetivo ", ", target "),
    ("fault: fin de la sesion", "fault: end of session"),
    ("fault: salida", "fault: exit"),
    ("plan_escaleras.csv", "stair_plan.csv"),
    ("trajectory barrido ", "trajectory sweep "),
    *[(f"  state {es}  ", f"  state {en}  ") for es, en in TRAJ_STATES.items()],
]


def _column(name: str) -> str:
    if name in COLUMNS:
        return COLUMNS[name]
    for old, new in PREFIXES.items():
        if name.startswith(old):
            return new + name[len(old):]
    return name


def _trajectory(v: Any) -> Any:
    if not isinstance(v, str):
        return v
    v = TRAJECTORY_NAMES.get(v, v)
    for old, new in RENAMED_FILES.items():
        v = v.replace(old, new)
    return v


def migrate_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Format-1 ``meta.json`` -> format 2. Pure: returns a new dict."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        k2 = META_TOP.get(k, k)
        sub = META_NESTED.get(k2)
        if sub is not None and isinstance(v, dict):
            v = {sub.get(kk, kk): vv for kk, vv in v.items()}
        out[k2] = v
    out["format"] = NEW_FORMAT
    if out.get("prop") in PROPS:
        out["prop"] = PROPS[out["prop"]]
    args = out.get("args")
    if isinstance(args, dict):
        if args.get("prop") in PROPS:
            args["prop"] = PROPS[args["prop"]]
        if "trajectory" in args:
            args["trajectory"] = _trajectory(args["trajectory"])
    const = out.get("constants")
    if isinstance(const, dict) and const.get("ACC_MODEL") in ACC_MODELS:
        const["ACC_MODEL"] = ACC_MODELS[const["ACC_MODEL"]]
    traj = out.get("trajectory")
    if isinstance(traj, dict) and "name" in traj:
        traj["name"] = _trajectory(traj["name"])
    end = out.get("end")
    if isinstance(end, dict):
        if end.get("reason") in REASONS:
            end["reason"] = REASONS[end["reason"]]
        if end.get("traj_state") in TRAJ_STATES:
            end["traj_state"] = TRAJ_STATES[end["traj_state"]]
    return out


def migrate_csv(src: Path, dst: Path) -> int:
    """Rename the columns and translate the string cells. Streams; -> rows written.

    ``src`` may equal ``dst``: the output goes to a temporary file first."""
    tmp = dst.with_name(dst.name + ".tmp")
    n = 0
    with open(src, newline="", encoding="utf-8") as fi, \
            open(tmp, "w", newline="", encoding="utf-8") as fo:
        r, w = csv.reader(fi), csv.writer(fo)
        header = next(r, None)
        if header is not None:
            header = [_column(c) for c in header]
            w.writerow(header)
            fix = [(j, VALUE_COLUMNS[c]) for j, c in enumerate(header) if c in VALUE_COLUMNS]
            for row in r:
                for j, table in fix:
                    if j < len(row):
                        row[j] = table.get(row[j], row[j])
                w.writerow(row)
                n += 1
    tmp.replace(dst)
    if src != dst:
        src.unlink()
    return n


def migrate_summary(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    new = text
    for old, rep in SUMMARY:
        new = new.replace(old, rep)
    if new != text:
        path.write_text(new, encoding="utf-8")
    return new != text


def plan(folder: Path) -> list[str]:
    """What ``migrate`` would do to one session folder, as lines. Empty: nothing."""
    out: list[str] = []
    meta = folder / "meta.json"
    if meta.is_file():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("format") != NEW_FORMAT and m.get("formato") != 1:
            return [f"UNKNOWN format {m.get('formato', m.get('format'))!r}: skipped"]
        if m.get("formato") == 1:
            out.append("meta.json")
            for f in sorted(folder.glob("*.csv")):
                if f.name in REAL_FILES or f.name == "ticks.csv":
                    out.append(f"{f.name} -> {REAL_FILES.get(f.name, f.name)}")
            if (folder / "analisis").is_dir():
                out.append("analisis/ removed (in the backup; re-run analyze_real_session.py)")
    s = folder / "summary.txt"
    if s.is_file():
        text = s.read_text(encoding="utf-8")
        if any(old in text for old, _ in SUMMARY):
            out.append("summary.txt")
    return out


def migrate(folder: Path) -> None:
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("formato") == 1:
            for f in sorted(folder.glob("*.csv")):
                if f.name in REAL_FILES or f.name == "ticks.csv":
                    migrate_csv(f, folder / REAL_FILES.get(f.name, f.name))
            if (folder / "analisis").is_dir():
                shutil.rmtree(folder / "analisis")
            # Last: a session whose meta says 2 is never touched again.
            meta_path.write_text(json.dumps(migrate_meta(m), indent=2, ensure_ascii=False,
                                            default=str), encoding="utf-8")
    if (folder / "summary.txt").is_file():
        migrate_summary(folder / "summary.txt")


def session_folders(root: Path) -> list[Path]:
    """Every folder holding a ``meta.json`` or a ``summary.txt``, sorted."""
    found = {p.parent for pat in ("meta.json", "summary.txt") for p in root.rglob(pat)}
    return sorted(f for f in found if "analisis" not in f.parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    root0 = repo_root()
    ap.add_argument("--sessions", type=Path, default=root0 / "data" / "sessions")
    ap.add_argument("--backup", type=Path, default=root0 / "data" / "sessions_backup_format1")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the copy (only after a backup was already made)")
    ap.add_argument("--dry-run", action="store_true", help="list, change nothing")
    a = ap.parse_args(argv)

    root = a.sessions.resolve()
    if not root.is_dir():
        print(f"no sessions folder at {root}", file=sys.stderr)
        return 1
    todo = [(f, plan(f)) for f in session_folders(root)]
    todo = [(f, p) for f, p in todo if p]
    for f, p in todo:
        print(f"{f.relative_to(root)}: " + "; ".join(p))
    if not todo:
        print("nothing to migrate")
        return 0
    if any(p[0].startswith("UNKNOWN") for _, p in todo):
        print("some sessions have an unknown format; they are skipped", file=sys.stderr)
    if a.dry_run:
        print(f"\n{len(todo)} session folders would change (--dry-run: nothing written)")
        return 0

    if not a.no_backup:
        backup = a.backup.resolve()
        if backup.exists():
            print(f"{backup} already exists: refusing to overwrite a backup. Move it, or"
                  " pass --no-backup if it is the copy of these sessions.", file=sys.stderr)
            return 1
        print(f"\nbacking up {root} -> {backup} ...")
        shutil.copytree(root, backup)
        print("backup done")

    for f, p in todo:
        if p[0].startswith("UNKNOWN"):
            continue
        migrate(f)
    print(f"\nmigrated {len(todo)} session folders to format {NEW_FORMAT}")
    left = [f for f, p in ((f, plan(f)) for f in session_folders(root))
            if p and not p[0].startswith("UNKNOWN")]
    if left:
        print("STILL format 1 after migrating:", *left, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


"""Procedencia y trazabilidad de la corrida (modulo unico, sin redundancia).

Responsabilidad unica: registrar QUE se ejecuto, CON QUE entradas/entorno y
CON QUE resultado, y hacer cumplir el contrato agnostico entre revisiones.

Agnostico por diseno:
- Manifiesto y log viven en output/logs/ -> clean_review() los borra entre
  revisiones (procedencia de ESTA revision, no input portable; tampoco es
  output/inductive/, que si se preserva).
- La huella del guard vive en data/review_fingerprint.json -> clean_review()
  la borra -> tras --new-review no hay falso positivo.
- El hash del protocolo se obtiene SIEMPRE via load_protocol().context_hash(),
  que sigue exactamente la misma resolucion de archivo que Fase 7/8
  (env REVIEW_PROTOCOL_PATH -> archivosIniciales/propuestaRevision.txt -> ...),
  asi el guard nunca hashea un archivo distinto al que usa el pipeline.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config import DATA_DIR, KNOWLEDGE_MAP_DIR, LOGS_DIR
from src.utils import load_json, save_json

logger = logging.getLogger("bibliometrico.provenance")

# data/ -> lo borra clean_review()/clean_dirs() (sin punto inicial a
# proposito: rglob("*") lo recoge sin ambiguedad en cualquier plataforma).
FINGERPRINT_PATH = DATA_DIR / "review_fingerprint.json"


def sha256_file(path: Path) -> Optional[str]:
    """SHA-256 de un archivo (integridad/citabilidad de la entrada).

    sha256 (no md5): la huella de procedencia es para reproducibilidad
    publicable; el md5 de DiskCache es para claves de cache (otro proposito,
    no es contradiccion).
    """
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _pip_freeze() -> list:
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze",
             "--disable-pip-version-check"],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0:
            return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except (subprocess.SubprocessError, OSError) as e:
        logger.debug("pip freeze fallo: %s", e)
    return []


def environment_snapshot() -> dict:
    """Entorno exacto (R1): el caveat sentence-transformers se DECLARA aqui
    sin importar la dependencia pesada (solo find_spec)."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "sentence_transformers_available":
            importlib.util.find_spec("sentence_transformers") is not None,
        "packages": _pip_freeze(),
    }


def _protocol_info() -> dict:
    """(path, context_hash) via el loader real -> mismo archivo que Fase 7/8.
    Nunca tumba la procedencia."""
    try:
        from src.review_protocol import load_protocol
        proto = load_protocol()
        return {
            "protocol_path": str(proto.path) if proto.path else None,
            "protocol_format": proto.fmt,
            "protocol_context_hash": proto.context_hash(),
            "protocol_available": proto.available,
        }
    except Exception as e:  # pragma: no cover - defensivo
        logger.debug("No se pudo cargar el protocolo para procedencia: %s", e)
        return {"protocol_path": None, "protocol_format": "none",
                "protocol_context_hash": "", "protocol_available": False}


def current_fingerprint(csv_path: Path) -> dict:
    info = _protocol_info()
    return {
        "protocol_context_hash": info["protocol_context_hash"],
        "protocol_path": info["protocol_path"],
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(Path(csv_path)),
    }


def write_fingerprint(csv_path: Path) -> None:
    """Liga el estado derivado actual a (protocolo, corpus) de ESTA revision.
    Se llama tras Fase 0 (cuando el estado queda ligado a esas entradas)."""
    fp = current_fingerprint(Path(csv_path))
    fp["written_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        save_json(fp, FINGERPRINT_PATH)
    except OSError as e:
        logger.warning("No se pudo escribir la huella de revision: %s", e)


def verify_fingerprint(csv_path: Path) -> tuple:
    """Compara la huella guardada vs. la actual (protocolo + corpus).

    Returns (status, detail):
      - "absent":   sin huella (checkpoint legacy / primera vez) -> avisar
      - "match":    misma revision -> continuar
      - "mismatch": OTRA revision -> abortar y pedir --new-review
    """
    saved = load_json(FINGERPRINT_PATH)
    if not isinstance(saved, dict) or not saved:
        return "absent", "sin huella previa"
    cur = current_fingerprint(Path(csv_path))
    diffs = []
    if saved.get("protocol_context_hash") != cur["protocol_context_hash"]:
        diffs.append(
            f"protocolo {saved.get('protocol_context_hash') or '0'} -> "
            f"{cur['protocol_context_hash'] or '0'}"
        )
    if saved.get("csv_sha256") != cur["csv_sha256"]:
        diffs.append("corpus consolidado.csv cambio")
    if diffs:
        return "mismatch", "; ".join(diffs)
    return "match", "misma revision"


def _read_semantic_backend() -> Optional[str]:
    """Relee el backend semantico EFECTIVO del artefacto que ya lo registra
    (no re-instrumenta fases): knowledge_map_data.json ->
    stats.triangulation_method."""
    data = load_json(KNOWLEDGE_MAP_DIR / "knowledge_map_data.json")
    if not isinstance(data, dict):
        return None
    tm = data.get("stats", {}).get("triangulation_method")
    if isinstance(tm, dict):
        return (tm.get("semantic_backend") or tm.get("backend")
                or json.dumps(tm, ensure_ascii=False)[:120])
    return tm if isinstance(tm, str) else None


class RunRecorder:
    """Acumula procedencia y escribe output/logs/run_manifest_<ts>.json.

    Reemplaza el patron try/except ImportError / except Exception repetido
    ~40 veces en main.py por un context manager unico (menos codigo, no mas).
    """

    def __init__(self, args: Any):
        self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.t_start = datetime.now()
        try:
            self.args = dict(vars(args))
        except TypeError:
            self.args = {}
        self.phases_requested = list(self.args.get("phases", []) or [])
        self.phase_status: dict = {}
        self._order: list = []

    def _set(self, name: str, status: str, detail: str = "") -> None:
        if name not in self.phase_status:
            self._order.append(name)
        self.phase_status[name] = {"status": status, "detail": detail}

    @contextlib.contextmanager
    def phase(self, name: str, swallow: bool = True):
        """Envuelve una fase.

        swallow=True  -> replica el try/except actual: ImportError => skipped
                         (+warning), Exception => failed (+error), continua.
        swallow=False -> registra y RE-LANZA (fases criticas que hoy abortan
                         via sys.exit / propagacion). No altera ese flujo.
        """
        self._set(name, "running")
        try:
            yield
        except ImportError as e:
            self._set(name, "skipped", f"ImportError: {e}")
            logger.warning("%s omitida (dependencia ausente): %s", name, e)
            if not swallow:
                raise
        except SystemExit:
            self._set(name, "exit", "sys.exit")
            raise
        except Exception as e:
            self._set(name, "failed", f"{type(e).__name__}: {e}")
            logger.error("%s fallo: %s", name, e, exc_info=True)
            if not swallow:
                raise
        else:
            self._set(name, "ok", "")

    def finalize(self, articles: Any, csv_path: Path,
                 extra: Optional[dict] = None) -> Optional[Path]:
        t_end = datetime.now()
        fp = current_fingerprint(Path(csv_path))
        manifest = {
            "run_id": self.ts,
            "timestamp_start": self.t_start.isoformat(timespec="seconds"),
            "timestamp_end": t_end.isoformat(timespec="seconds"),
            "duration_s": round((t_end - self.t_start).total_seconds(), 1),
            "args": self.args,
            "phases_requested": self.phases_requested,
            "phases_executed": [n for n in self._order
                                if self.phase_status[n]["status"] == "ok"],
            "phase_status": {n: self.phase_status[n] for n in self._order},
            "inputs": {
                "csv_path": fp["csv_path"],
                "csv_sha256": fp["csv_sha256"],
                "protocol_path": fp["protocol_path"],
                "protocol_context_hash": fp["protocol_context_hash"],
                "n_articles": (len(articles)
                               if isinstance(articles, list) else None),
            },
            "environment": environment_snapshot(),
            "llm": {"resolved_semantic_backend": _read_semantic_backend()},
        }
        if extra:
            manifest.update(extra)
        path = LOGS_DIR / f"run_manifest_{self.ts}.json"
        try:
            save_json(manifest, path)
            logger.info("Manifiesto de corrida: %s", path)
        except OSError as e:
            logger.warning("No se pudo escribir el manifiesto: %s", e)
            return None
        return path

"""Utilidades compartidas: rate limiter, cache en disco, logging, helpers."""
from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from filelock import FileLock

logger = logging.getLogger("bibliometrico")


_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO") -> None:
    """Configura logging global (solo consola)."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=_LOG_FORMAT,
        datefmt=_LOG_DATEFMT,
    )


def add_file_logging(log_file: Path, level: str = "INFO") -> Optional[Path]:
    """Adjunta un FileHandler al root logger (procedencia: log por corrida).

    Se llama DESPUES de setup_logging y DESPUES de las ramas de
    limpieza/reset de main.py: si se abriera el archivo antes, el unlink
    de clean_dirs()/clean_review() fallaria en Windows (archivo en uso).
    Idempotente: no duplica handlers para el mismo destino.

    Devuelve la ruta efectiva, o None si no se pudo crear (el pipeline no
    debe abortar por un fallo de logging).
    """
    try:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        target = str(log_file.resolve())
        for h in root.handlers:
            if isinstance(h, logging.FileHandler) and \
                    getattr(h, "_bibliometrico_target", None) == target:
                return log_file
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(getattr(logging, level.upper(), logging.INFO))
        fh.setFormatter(logging.Formatter(_LOG_FORMAT, _LOG_DATEFMT))
        fh._bibliometrico_target = target  # type: ignore[attr-defined]
        root.addHandler(fh)
        return log_file
    except OSError as e:
        logger.warning("No se pudo crear el log de corrida %s: %s", log_file, e)
        return None


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, calls_per_second: float):
        self.min_interval = 1.0 / calls_per_second
        self._last_call = 0.0

    def wait(self) -> None:
        now = time.time()
        elapsed = now - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()


class DiskCache:
    """Cache JSON en disco, keyed por string."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_to_path(self, key: str) -> Path:
        safe = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{safe}.json"

    def _lock_path(self, path: Path) -> Path:
        return path.with_suffix(path.suffix + ".lock")

    def get(self, key: str) -> Optional[Any]:
        path = self._key_to_path(key)
        if path.exists():
            lock = FileLock(str(self._lock_path(path)))
            try:
                with lock.acquire(timeout=10):
                    return json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None
            except Exception:
                # Si no se puede adquirir el lock a tiempo, intentar lectura directa
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    return None
        return None

    def set(self, key: str, value: Any) -> None:
        path = self._key_to_path(key)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        lock = FileLock(str(self._lock_path(path)))
        data = json.dumps(value, ensure_ascii=False, indent=2)
        try:
            with lock.acquire(timeout=10):
                tmp_path.write_text(data, encoding="utf-8")
                os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def has(self, key: str) -> bool:
        return self._key_to_path(key).exists()


def create_session(retries: int = 3, backoff: float = 0.5) -> requests.Session:
    """Crea una sesion requests con reintentos y backoff exponencial."""
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def safe_request(
    url: str,
    session: Optional[requests.Session] = None,
    rate_limiter: Optional[RateLimiter] = None,
    params: Optional[dict] = None,
    timeout: int = 30,
    headers: Optional[dict] = None,
    quiet_statuses: tuple = (),
) -> Optional[dict]:
    """GET request seguro con rate limiting y manejo de errores.

    quiet_statuses: codigos HTTP esperados/benignos (p.ej. ``(404,)`` cuando
    un recurso "no encontrado" es normal). Se registran a DEBUG en vez de
    WARNING para no inundar la consola. El default ``()`` no cambia el
    comportamiento de los demas llamadores.
    """
    if rate_limiter:
        rate_limiter.wait()
    sess = session or create_session()
    try:
        resp = sess.get(url, params=params, timeout=timeout, headers=headers)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in quiet_statuses:
            logger.debug(f"Request {status} (esperado) for {url}")
        else:
            logger.warning(f"Request failed for {url}: {e}")
        return None
    except json.JSONDecodeError:
        logger.warning(f"Invalid JSON from {url}")
        return None


def normalize_doi(doi: str) -> str:
    """Normaliza un DOI eliminando prefijos URL."""
    if not doi:
        return ""
    doi = doi.strip()
    for prefix in ["https://doi.org/", "http://doi.org/", "http://dx.doi.org/",
                    "https://dx.doi.org/", "doi:"]:
        if doi.lower().startswith(prefix.lower()):
            doi = doi[len(prefix):]
    return doi.strip().lower()


def normalize_author_name(name: str) -> str:
    """Normaliza nombre de autor: 'Apellido, I.' format."""
    name = name.strip()
    if not name:
        return ""
    # Remove extra spaces
    name = re.sub(r"\s+", " ", name)
    return name


def parse_author_string(author_str: str) -> list[str]:
    """Parsea string de autores del formato Zotero CSV.
    Formato: 'Apellido1, N1.; Apellido2, N2.'
    """
    if not author_str:
        return []
    # Split by '; ' (semicolon + space) which separates authors in Zotero
    authors = []
    for author in author_str.split("; "):
        author = author.strip().strip('"')
        if author:
            authors.append(normalize_author_name(author))
    return authors


def extract_year(date_str: str) -> Optional[int]:
    """Extrae año de un string de fecha."""
    if not date_str:
        return None
    match = re.search(r"\b(19|20)\d{2}\b", str(date_str))
    return int(match.group()) if match else None


def save_json(data: Any, path: Path) -> None:
    """Guarda datos como JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info(f"Saved: {path}")


def load_json(path: Path) -> Optional[Any]:
    """Carga datos desde JSON."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"Error loading {path}: {e}")
        return None


# ======================================================================
# OpenAlex label resolver (centralizado)
# ======================================================================

_label_cache: dict[str, str] = {}


def resolve_openalex_label(
    node_id: str,
    articles: Optional[list[dict]] = None,
    cache: Optional["DiskCache"] = None,
) -> str:
    """Resolve an OpenAlex work ID or opaque reference label to 'Author (Year) — Title'.

    Resolution chain:
    1. Match OpenAlex ID against articles in corpus (openalex_id field)
    2. Extract DOI from composite labels and match against articles
    3. Match DOI against referenced_works_detailed in articles
    4. Read from OpenAlex disk cache
    5. Return cleaned-up fallback (DOI or OA:Wxxxx, never a raw URL)
    """
    if not node_id:
        return node_id

    # Extract OpenAlex ID and DOI from composite labels
    oa_id = ""
    doi = ""
    if "openalex.org/" in node_id:
        oa_id = node_id.strip().rstrip("/")
    elif "openalex:" in node_id.lower():
        oa_match = re.search(r'openalex[:/]+(W\d+)', node_id, re.IGNORECASE)
        if oa_match:
            oa_id = f"https://openalex.org/{oa_match.group(1)}"
        doi_match = re.search(r'(10\.\d{4,}/[^\s]+)', node_id)
        if doi_match:
            doi = doi_match.group(1).rstrip("}")
    elif node_id.startswith("10."):
        doi = node_id.strip()

    # Try matching against corpus articles
    if articles:
        for a in articles:
            a_oa = a.get("openalex_id", "") or a.get("openalex", {}).get("id", "")
            a_doi = a.get("doi", "")

            if oa_id and a_oa and oa_id.lower().rstrip("/") == a_oa.lower().rstrip("/"):
                first_author = (a.get("authors", ["Unknown"])[0] if isinstance(a.get("authors"), list)
                                else str(a.get("authors", "Unknown")).split(",")[0].split(" and ")[0])
                year = a.get("year", a.get("publication_year", "n.d."))
                title = (a.get("title", "") or "")[:80]
                return f"{first_author} ({year}) — {title}"

            if doi and a_doi and doi.lower() == a_doi.lower():
                first_author = (a.get("authors", ["Unknown"])[0] if isinstance(a.get("authors"), list)
                                else str(a.get("authors", "Unknown")).split(",")[0].split(" and ")[0])
                year = a.get("year", a.get("publication_year", "n.d."))
                title = (a.get("title", "") or "")[:80]
                return f"{first_author} ({year}) — {title}"

    # Try referenced_works_detailed (Crossref refs)
    if articles and doi:
        for a in articles:
            for ref in a.get("referenced_works_detailed", []):
                if ref.get("doi", "").lower() == doi.lower():
                    author = ref.get("author", "Unknown")
                    if " and " in str(author):
                        author = str(author).split(" and ")[0]
                    year = ref.get("year", "n.d.")
                    title = ref.get("article_title", "") or ref.get("title", "")
                    if author or title:
                        return f"{author} ({year}) — {title[:80]}"

    # Try OpenAlex disk cache as last resort
    try:
        if cache is None:
            from config import OPENALEX_CACHE_DIR
            cache = DiskCache(OPENALEX_CACHE_DIR)
        cache_key = oa_id.split("/")[-1] if oa_id else ""
        if cache_key:
            for prefix in ("work:", ""):
                cached = cache.get(f"{prefix}{cache_key}")
                if cached and isinstance(cached, dict):
                    author = (cached.get("authorships", [{}])[0]
                              .get("author", {}).get("display_name", "Unknown")
                              if cached.get("authorships") else "Unknown")
                    year = cached.get("publication_year", "n.d.")
                    title = (cached.get("title", "") or "")[:80]
                    if title:
                        return f"{author} ({year}) — {title}"
    except Exception:
        pass

    # Fallback: clean up the label (remove URLs, keep DOI if available)
    if doi:
        return f"[DOI: {doi}]"
    cleaned = node_id.replace("https://openalex.org/", "OA:")
    if "omid:" in cleaned:
        doi_match = re.search(r'(10\.\d{4,}/[^\s]+)', cleaned)
        if doi_match:
            return f"[DOI: {doi_match.group(1)}]"
    return cleaned


def resolve_openalex_label_cached(
    node_id: str,
    articles: Optional[list[dict]] = None,
    cache: Optional["DiskCache"] = None,
) -> str:
    """Wrapper con cache en memoria para resolve_openalex_label."""
    if node_id in _label_cache:
        return _label_cache[node_id]
    resolved = resolve_openalex_label(node_id, articles, cache)
    _label_cache[node_id] = resolved
    return resolved

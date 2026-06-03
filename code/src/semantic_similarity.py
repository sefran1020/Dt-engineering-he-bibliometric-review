"""Backend hibrido de similitud textual para triangulacion cross-fase (Fase 8).

Cierra el gap #1 de la evaluacion biblio1403Rev: la triangulacion de la Fase 8
corroboraba hallazgos solo por solape lexico (rapidfuzz ratio > 80), por lo que
hallazgos sinonimos provenientes de fases distintas no se corroboraban entre si.
Este modulo aporta similitud *semantica* con degradacion controlada:

Orden de preferencia (auto-deteccion):
  1. sentence-transformers  -> embeddings densos (mejor captura de sinonimia)
  2. TF-IDF + cosine        -> scikit-learn (siempre disponible en requirements)
  3. rapidfuzz token_set    -> fallback lexico
  4. difflib SequenceMatcher-> ultimo recurso (stdlib)

El backend efectivo se reporta para auditoria/reproducibilidad. Todos los
backends son deterministas: los embeddings se calculan en modo evaluacion
(sin dropout) y TF-IDF/rapidfuzz lo son por construccion.

API publica:
  - get_backend_name() -> str
  - pairwise_similarity_matrix(texts) -> (matrix [n,n] en [0,1], backend_name)
  - similarity(a, b) -> float
"""
from __future__ import annotations

import logging
import os
from typing import List, Tuple

logger = logging.getLogger("bibliometrico.semantic_similarity")

# Modelo de embeddings por defecto: pequeno, rapido y solido para textos cortos
# (titulos/tags de findings). Override con env KMAP_ST_MODEL.
_DEFAULT_ST_MODEL = os.environ.get("KMAP_ST_MODEL", "all-MiniLM-L6-v2")

# Cache de instancias costosas a nivel de modulo
_ST_MODEL = None          # sentence-transformers model (o False si no disponible)
_RESOLVED_BACKEND = None  # str: "sentence-transformers" | "tfidf" | "rapidfuzz" | "difflib"


def _try_load_sentence_transformers():
    """Carga perezosa del modelo ST. Devuelve el modelo o False si no se puede."""
    global _ST_MODEL
    if _ST_MODEL is not None:
        return _ST_MODEL
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        logger.info("semantic_similarity: cargando sentence-transformers '%s'", _DEFAULT_ST_MODEL)
        _ST_MODEL = SentenceTransformer(_DEFAULT_ST_MODEL)
        _ST_MODEL.eval()  # determinismo: sin dropout
        return _ST_MODEL
    except ImportError:
        logger.info("semantic_similarity: sentence-transformers no instalado")
    except Exception as e:  # modelo no descargable / error de runtime
        logger.warning("semantic_similarity: ST no utilizable (%s)", e)
    _ST_MODEL = False
    return False


def _detect_backend() -> str:
    """Resuelve (una sola vez) el mejor backend disponible."""
    global _RESOLVED_BACKEND
    if _RESOLVED_BACKEND is not None:
        return _RESOLVED_BACKEND

    if _try_load_sentence_transformers():
        _RESOLVED_BACKEND = "sentence-transformers"
        return _RESOLVED_BACKEND

    try:
        import sklearn  # noqa: F401
        _RESOLVED_BACKEND = "tfidf"
        return _RESOLVED_BACKEND
    except ImportError:
        pass

    try:
        import rapidfuzz  # noqa: F401
        _RESOLVED_BACKEND = "rapidfuzz"
        return _RESOLVED_BACKEND
    except ImportError:
        pass

    _RESOLVED_BACKEND = "difflib"
    return _RESOLVED_BACKEND


def get_backend_name() -> str:
    """Nombre del backend semantico efectivo (para logging/auditoria)."""
    return _detect_backend()


def _empty_or_trivial(n: int):
    """Matriz identidad para n<=1 (sin pares que comparar)."""
    try:
        import numpy as np
        return np.eye(max(n, 0), dtype=float)
    except ImportError:
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _matrix_sentence_transformers(texts: List[str]):
    import numpy as np
    model = _try_load_sentence_transformers()
    emb = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sim = emb @ emb.T  # cosine (embeddings ya normalizados)
    return np.clip(sim, 0.0, 1.0)


def _matrix_tfidf(texts: List[str]):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    # Textos vacios romperian el vectorizer; sustituir por placeholder unico
    safe = [t if (t and t.strip()) else f"__empty_{i}__" for i, t in enumerate(texts)]
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            stop_words="english",
            lowercase=True,
        )
        tfidf = vec.fit_transform(safe)
    except ValueError:
        # vocabulario vacio (p.ej. solo stop-words) -> sin stop-words
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)
        tfidf = vec.fit_transform(safe)
    sim = cosine_similarity(tfidf)
    return np.clip(sim, 0.0, 1.0)


def _matrix_rapidfuzz(texts: List[str]):
    from rapidfuzz import fuzz
    n = len(texts)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            s = fuzz.token_set_ratio(texts[i], texts[j]) / 100.0
            mat[i][j] = mat[j][i] = s
    try:
        import numpy as np
        return np.array(mat, dtype=float)
    except ImportError:
        return mat


def _matrix_difflib(texts: List[str]):
    from difflib import SequenceMatcher
    n = len(texts)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            s = SequenceMatcher(None, texts[i], texts[j]).ratio()
            mat[i][j] = mat[j][i] = s
    try:
        import numpy as np
        return np.array(mat, dtype=float)
    except ImportError:
        return mat


def pairwise_similarity_matrix(texts: List[str]) -> Tuple[object, str]:
    """Matriz [n,n] de similitud en [0,1] mas el nombre del backend usado.

    Args:
        texts: lista de documentos (un string por finding).

    Returns:
        (matrix, backend_name). matrix es np.ndarray si numpy esta disponible,
        de lo contrario list[list[float]]. La diagonal es 1.0.
    """
    n = len(texts)
    if n <= 1:
        return _empty_or_trivial(n), _detect_backend()

    backend = _detect_backend()
    try:
        if backend == "sentence-transformers":
            return _matrix_sentence_transformers(texts), backend
        if backend == "tfidf":
            return _matrix_tfidf(texts), backend
        if backend == "rapidfuzz":
            return _matrix_rapidfuzz(texts), backend
        return _matrix_difflib(texts), backend
    except Exception as e:
        # Cualquier fallo en el backend preferido -> degradar a difflib
        logger.warning(
            "semantic_similarity: backend '%s' fallo (%s); usando difflib", backend, e
        )
        return _matrix_difflib(texts), "difflib"


def similarity(a: str, b: str) -> float:
    """Similitud puntual entre dos textos (conveniencia, usa el mismo backend)."""
    if not a or not b:
        return 0.0
    mat, _ = pairwise_similarity_matrix([a, b])
    try:
        return float(mat[0][1])
    except Exception:
        return 0.0

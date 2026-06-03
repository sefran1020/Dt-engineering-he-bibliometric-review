"""Loader/parser AGNOSTICO del protocolo de revision (fuente unica de verdad).

El sistema depende UNICAMENTE de la propuesta de revision activa en formato
v2 (`archivosIniciales/propuestaRevision.txt`). No hay rutas alternativas ni
formatos legacy: si el archivo no esta o no esta en formato v2, el contexto
de investigacion queda vacio (modo generico) en lugar de usar otra fuente.

Caracteristicas:
- NO hardcodea dominio: el archivo de protocolo lo aporta.
- Formato unico: v2 estructurado (=== REVIEW PROTOCOL v2 ===, lineas
  `CLAVE: valor` o `CLAVE:`+bloque, `#`=guia ignorada).
- Resolucion de ruta: `archivosIniciales/` antes que la raiz (organizacion
  canonica). Override total por env `REVIEW_PROTOCOL_PATH`.

Consumidores: src/knowledge_map.py (Fase 8) y src/population_*.py (Fase 7).
Para los consumidores de poblacion, `as_legacy_pico_text()` sintetiza un
texto con forma PICO a partir de los campos v2 (incluido un Outcome
enumerado `(a)...(b)...` derivado de INCLUSION_CRITERIA/SCOPE) para que sus
regex existentes sigan extrayendo info del dominio correcto sin hardcodear.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import ARCHIVOS_INICIALES_DIR, BASE_DIR

logger = logging.getLogger("bibliometrico.review_protocol")

# Nombre canonico de la propuesta de revision v2: `propuestaRevision.txt`.
# Se mantiene `propuestaRevisionNuevo.txt` como alias de compatibilidad.
# Dentro de cada nombre, archivosIniciales/ tiene precedencia sobre la raiz.
_CANDIDATE_NAMES = ("propuestaRevision.txt", "propuestaRevisionNuevo.txt")
_SEARCH_DIRS = (ARCHIVOS_INICIALES_DIR, BASE_DIR)

# Clave v2: UPPER_SNAKE al inicio de linea seguido de ':'. Las lineas de
# continuacion / anclas ("INCLUDE || ...") no llevan ':' y no disparan clave.
_KEY_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,}):[ \t]*(.*)$")

# Dimensiones EXTENDIDAS opcionales del esquema de extraccion de Fase 7a.
# Cada una se ACTIVA solo si el protocolo de ESTA revision la trata en su
# alcance semantico. Por defecto OFF: para un protocolo que no menciona el
# concepto, la dimension desaparece del prompt, del esquema, del analisis y
# del grafico (agnostico; mismo principio que _load_domain_focus_patterns,
# que deriva de PICO-O y queda vacio si no hay PICO-O).
#
# Las "cues" son un lexico-semilla MINIMO y especifico del CONCEPTO (no del
# dominio de ninguna revision), bilingue EN/ES. Deliberadamente NO incluye
# terminos genericos de aprendizaje (engagement, motivation, satisfaction,
# usage): el PICO-O de revisiones tecnicas suele citarlos sin que exista una
# dimension de bienestar psicologico ni de poblacion vulnerable.
_OPTIONAL_DIMENSION_CUES = {
    "wellbeing_constructs": (
        r"well[\s\-]?being", r"wellness", r"psycholog", r"mental\s+health",
        r"burnout", r"anxiet", r"depress", r"\bstress\b", r"resilien",
        r"self[\s\-]?efficacy", r"affective\b", r"emotion",
        r"bienestar", r"salud\s+mental", r"psicolog", r"emocional",
    ),
    "vulnerability_conditions": (
        r"vulnerab", r"at[\s\-]?risk", r"disadvantaged", r"marginali[sz]",
        r"under[\s\-]?represented", r"under[\s\-]?served",
        r"low[\s\-]?(ses|socio)", r"special\s+needs", r"disabilit",
        r"first[\s\-]?generation", r"dropout", r"educational\s+equity",
        r"vulnerable\s+(population|group)", r"riesgo\s+de",
        r"discapacidad", r"desfavorecid",
    ),
}


def find_protocol_file() -> Optional[Path]:
    """Resuelve la ruta del protocolo v2 (o env override)."""
    env = os.environ.get("REVIEW_PROTOCOL_PATH")
    if env:
        p = Path(env)
        if p.exists():
            return p
        logger.warning(
            "REVIEW_PROTOCOL_PATH=%s no existe; usando autodeteccion", env
        )
    for name in _CANDIDATE_NAMES:
        for d in _SEARCH_DIRS:
            p = d / name
            if p.exists():
                return p
    return None


@dataclass
class ReviewProtocol:
    path: Optional[Path] = None
    fmt: str = "none"  # "v2" | "none"
    raw_text: str = ""
    fields: dict = field(default_factory=dict)
    title: str = ""
    domain: str = ""
    topic_statement: str = ""
    research_question: str = ""
    search_string: str = ""
    scope: str = ""
    inclusion: str = ""
    exclusion: str = ""
    objective: str = ""
    calibration_anchors: str = ""

    @property
    def available(self) -> bool:
        return self.fmt != "none"

    # Alias de claves QUESTION_FRAMEWORK por tipo de framework (PICO/PCC/
    # PECO/PEO/SPIDER): cada ranura PICO-like puede llamarse distinto. Se
    # mapea de forma agnostica para que los parsers de poblacion (Fase 7)
    # reciban siempre P/I/C/O sin hardcodear el dominio ni el framework.
    _QF_ALIASES = {
        "P": ("POPULATION", "SAMPLE", "PARTICIPANTS"),
        "I": ("CONCEPT", "INTERVENTION", "EXPOSURE", "INTEREST",
              "PHENOMENON_OF_INTEREST", "PHENOMENON"),
        "C": ("CONTEXT", "COMPARISON", "COMPARATOR"),
        "O": ("OUTCOME", "EVALUATION", "OUTCOMES"),
    }

    def _qf(self, slot: str) -> str:
        for k in self._QF_ALIASES.get(slot, ()):  # primer alias presente
            v = self.fields.get(k, "").strip()
            if v:
                return v
        return ""

    def pico_components(self) -> dict:
        """P/I/C/O del dominio derivados de QUESTION_FRAMEWORK (agnostico).

        Mapea cualquier framework v2 a las cuatro ranuras que esperan los
        parsers de poblacion. Si QUESTION_FRAMEWORK no aporta una ranura,
        recurre a SCOPE / TOPIC_STATEMENT / REVIEW_QUESTION. {} si no v2.
        """
        if self.fmt != "v2":
            return {}
        comp: dict[str, str] = {}
        p = self._qf("P") or self.scope
        i = self._qf("I") or self.topic_statement
        c = self._qf("C")
        o = self._qf("O") or self.research_question
        if p:
            comp["P"] = p.strip()
        if i:
            comp["I"] = i.strip()
        if c:
            comp["C"] = c.strip()
        if o:
            comp["O"] = o.strip()
        return comp

    def few_shot_examples(self, max_n: int = 3) -> list:
        """Ejemplos INCLUDE de CALIBRATION_ANCHORS -> [{title, abstract}].

        Formato de ancla v2: ``DECISION || title || abstract || rationale``.
        Solo filas INCLUDE; abstract truncado a 300 chars. [] si no hay.
        """
        if not self.calibration_anchors:
            return []
        out: list = []
        for line in self.calibration_anchors.splitlines():
            line = line.strip()
            if not line or not line.upper().startswith("INCLUDE"):
                continue
            parts = [p.strip() for p in line.split("||")]
            if len(parts) >= 3 and parts[1] and parts[2]:
                out.append({"title": parts[1], "abstract": parts[2][:300]})
            if len(out) >= max_n:
                break
        return out

    def domain_summary(self) -> str:
        """Resumen de dominio: 1a oracion de TOPIC_STATEMENT (o SCOPE/TITLE)."""
        src = self.topic_statement or self.scope or self.title
        if not src:
            return ""
        src = " ".join(src.split())
        dot = src.find(". ")
        return src[:dot + 1] if dot > 0 else src[:300]

    def context_hash(self) -> str:
        """Hash estable del protocolo activo (8 hex).

        Cambia si cambia la propuesta -> invalida caches por-articulo que lo
        incluyan en su clave (p.ej. Fase 7a), garantizando que una propuesta
        nueva no reutilice extracciones de otra revision.
        """
        basis = (self.raw_text or "").strip()
        if not basis:
            return ""
        return hashlib.md5(basis.encode("utf-8", "replace")).hexdigest()[:8]

    def scope_relevance_text(self) -> str:
        """Texto SEMANTICO del alcance (sin lineas-guia ni nombres de clave),
        para decidir agnosticamente que dimensiones opcionales aplican.

        Usa solo campos que describen DE QUE TRATA la revision (no la
        exclusion: 'excluimos estudios de X' no pone a X en alcance).
        """
        pc = self.pico_components()
        parts = [
            self.topic_statement, self.research_question, self.objective,
            self.scope, self.inclusion, pc.get("P", ""), pc.get("O", ""),
        ]
        return " \n ".join(p for p in parts if p).lower()

    def optional_dimensions(self) -> set:
        """Subconjunto de dimensiones extendidas opcionales EN ALCANCE para
        esta revision (derivado del protocolo; conjunto vacio si el protocolo
        no las menciona).

        Fuente UNICA para Fase 7a (extractor: que pedir al LLM) y Fase 7
        (analisis: que graficar). Garantiza que una dimension fuera de tema
        no se solicite ni se grafique -> agnosticismo entre revisiones.
        """
        text = self.scope_relevance_text()
        if not text:
            return set()
        out = set()
        for dim, cues in _OPTIONAL_DIMENSION_CUES.items():
            if any(re.search(c, text) for c in cues):
                out.add(dim)
        return out

    def outcome_items(self) -> list:
        """Items tematicos del OUTCOME del protocolo (slot O de PICO/PCC/...),
        AGNOSTICO — fuente unica para derivar categorias de foco (Fase 7) sin
        leer el archivo ni asumir dominio.

        v2: usa el slot O de QUESTION_FRAMEWORK (`pico_components()['O']`); si
        no hay O, cae a TOPIC_STATEMENT/OBJECTIVE. Separa la frase en items
        (comas, '/', ';', ' or ', ' and ', marcadores '(a)(b)') y limpia
        prefijos de encuadre genericos. Devuelve [(label, raw_text)]; [] si
        no hay base. Sustituye al parser legacy `(a)(b)` que NO matcheaba v2.
        """
        o = ""
        if self.fmt == "v2":
            o = (self.pico_components().get("O", "") or "").strip()
        if not o:
            o = (self.topic_statement or self.objective or "").strip()
        if not o:
            return []
        # Quitar prefijos de encuadre genericos (no son tema en si).
        o = re.sub(
            r"(?i)^\s*(reported\s+)?(evidence\s+of|measures?\s+of|"
            r"assessment\s+of|impact\s+on|effects?\s+on)\s+", "", o,
        )
        # Marcadores enumerados -> separadores.
        o = re.sub(r"\([a-z]\)", ",", o)
        parts = re.split(r"\s*(?:,|/|;|\bor\b|\band\b)\s*", o)
        items, seen = [], set()
        for raw in parts:
            raw = raw.strip().rstrip(".").strip()
            if len(raw) < 3:
                continue
            key = raw.lower()
            if key in seen:
                continue
            seen.add(key)
            words = raw.split()
            label = " ".join(
                "&" if w == "and"
                else (w if (w.isupper() and len(w) >= 2) else w.title())
                for w in words
            )
            items.append((label, raw))
        return items

    def research_context(self, max_chars: int = 0) -> str:
        """Contexto narrativo limpio para los prompts de Fase 8.

        Compone los campos v2 relevantes en orden de relevancia de dominio
        (lo decisivo primero, asi un slice corto sigue siendo informativo) e
        incluye un bloque ``` con SEARCH_STRING (lo extrae el regex de
        generate_methodology_proposal).
        """
        if self.fmt != "v2":
            return ""
        parts = []
        if self.title:
            parts.append(f"Title: {self.title}")
        if self.domain:
            parts.append(f"Domain: {self.domain}")
        if self.topic_statement:
            parts.append(f"Topic statement: {self.topic_statement}")
        if self.research_question:
            parts.append(f"Review question: {self.research_question}")
        if self.search_string:
            parts.append("Search string:\n```\n" + self.search_string + "\n```")
        if self.scope:
            parts.append(f"Scope of review: {self.scope}")
        if self.inclusion:
            parts.append(f"Inclusion criteria:\n{self.inclusion}")
        if self.exclusion:
            parts.append(f"Exclusion criteria:\n{self.exclusion}")
        txt = "\n\n".join(parts).strip()
        return txt[:max_chars] if (max_chars and max_chars > 0) else txt

    # Cues que introducen una enumeracion tematica en una frase v2
    # ("...covering A, B and C", "...such as X, Y", "...: a, b, c").
    _ENUM_CUE_RE = re.compile(
        r"\b(?:covering|including|address(?:ing|es)?|"
        r"focus(?:ing|ed)?\s+on|such\s+as|namely|in\s+terms\s+of|"
        r"with\s+respect\s+to|comprising|encompassing)\b\s*[:,]?\s*",
        re.IGNORECASE,
    )

    def _split_thematic(self, text: str) -> list[str]:
        """Extrae items tematicos de un texto v2 (vinetas o enumeracion).

        - Vinetas (- / * / •): un item por linea.
        - Frase con cue de enumeracion ("covering A, B and C", ": a, b"):
          trocea la cola por `,` / ` and ` / `;`.
        Devuelve [] si no hay una enumeracion clara (para no fragmentar
        prosa arbitraria en ruido).
        """
        if not text:
            return []

        bullets: list[str] = []
        for line in text.splitlines():
            m = re.match(r"^\s*[-*•]\s+(.*)$", line)
            if m and m.group(1).strip():
                bullets.append(m.group(1).strip())
        if bullets:
            return bullets

        flat = re.sub(r"\s+", " ", text).strip()
        cue = self._ENUM_CUE_RE.search(flat)
        tail = flat[cue.end():] if cue else None
        if tail is None:
            return []
        tail = re.split(r"(?<=[a-z])\.\s+(?=[A-Z])", tail)[0]  # 1a oracion
        parts = re.split(r"\s*;\s*|\s*,\s*|\s+and\s+|\s+or\s+", tail)
        return [p for p in parts if p.strip()]

    def _enumerate_outcomes(self) -> str:
        """Sintetiza un Outcome enumerado `(a) ... (b) ...` desde el v2.

        Prefiere la enumeracion tematica (TOPIC_STATEMENT / SCOPE), que es
        donde el protocolo describe los focos del estudio; recurre a las
        vinetas de INCLUSION_CRITERIA si las anteriores no enumeran. Esto
        permite que los parsers PICO-O de los modulos de poblacion deriven
        categorias de focus del dominio. Devuelve "" si no hay material.
        """
        items: list[str] = []
        for source in (self.topic_statement, self.scope, self.inclusion):
            items = self._split_thematic(source)
            if len(items) >= 2:
                break

        # Limpieza + dedupe (case-insensitive), conservando orden
        seen: set[str] = set()
        clean: list[str] = []
        for it in items:
            it = re.sub(r"\s+", " ", it).strip().strip("()").strip(",.;").strip()
            if len(it) < 4:
                continue
            low = it.lower()
            if low in seen:
                continue
            seen.add(low)
            clean.append(it)

        if not clean:
            return ""

        clean = clean[:26]  # un marcador (a)-(z) por item
        return " ".join(
            f"({chr(ord('a') + i)}) {txt}" for i, txt in enumerate(clean)
        )

    def as_legacy_pico_text(self) -> str:
        """Texto con forma PICO para los parsers de los modulos population.

        Sintetiza un bloque "Contexto / PICO / formulada / ```search```" a
        partir de los campos v2, sin hardcodear nada. El componente O se
        emite enumerado `(a)...(b)...` (derivado de INCLUSION_CRITERIA/SCOPE)
        para los parsers PICO de poblacion. (Las categorias de focus de
        Fase 7 ahora se derivan de `outcome_items()`, v2-native.)
        Devuelve "" si el protocolo no esta disponible.
        """
        if self.fmt != "v2":
            return ""
        ctx = self.topic_statement or self.title
        rq = self.research_question
        comp = self.pico_components()
        p = comp.get("P") or self.scope or "(see scope of review)"
        i = comp.get("I") or self.topic_statement or self.title
        c = comp.get("C") or "Not applicable as a conventional comparator"
        o = (comp.get("O") or self._enumerate_outcomes() or rq
             or "(see review question)")
        return "\n".join([
            "Contexto", "", ctx, "",
            "Pregunta de investigacion (PICO)", "",
            f"- P (Population): {p}",
            f"- I (Intervention / Interest): {i}",
            f"- C (Comparison): {c}",
            f"- O (Outcome): {o}", "",
            "Pregunta de investigacion formulada", "", rq, "",
            "Objetivo", "", (self.objective or self.topic_statement or rq), "",
            "Cadena de busqueda", "", "```", self.search_string or "", "```", "",
        ])


def _parse_v2(text: str) -> dict:
    """Parsea `CLAVE: valor` / `CLAVE:`+bloque. Ignora `#` y `=== ... ===`."""
    fields: dict = {}
    current: Optional[str] = None
    buf: list[str] = []

    def _flush():
        nonlocal current, buf
        if current is not None:
            fields[current] = "\n".join(buf).strip()
        current, buf = None, []

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith("===") and stripped.endswith("==="):
            continue
        m = _KEY_RE.match(line)
        if m:
            _flush()
            current = m.group(1)
            rest = m.group(2).strip()
            buf = [rest] if rest else []
        elif current is not None:
            buf.append(line)
    _flush()
    return fields


def load_protocol() -> ReviewProtocol:
    """Carga y parsea la propuesta de revision v2 activa (agnostico).

    Si el archivo no existe o no esta en formato v2, devuelve un protocolo
    vacio (modo generico): el sistema NO recurre a ninguna otra fuente.
    """
    path = find_protocol_file()
    if not path:
        logger.warning(
            "No se encontro la propuesta de revision "
            "(archivosIniciales/propuestaRevision.txt)"
        )
        return ReviewProtocol()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.warning("No se pudo leer %s: %s", path, e)
        return ReviewProtocol()

    is_v2 = ("REVIEW PROTOCOL v2" in text) or bool(
        re.search(r"^\s*(TOPIC_STATEMENT|REVIEW_QUESTION|SEARCH_STRING)\s*:",
                  text, re.M)
    )
    if not is_v2:
        logger.warning(
            "%s no esta en formato v2 (=== REVIEW PROTOCOL v2 ===); "
            "contexto de investigacion vacio (modo generico)", path.name
        )
        return ReviewProtocol(path=path)

    f = _parse_v2(text)
    proto = ReviewProtocol(
        path=path, fmt="v2", raw_text=text.strip(), fields=f,
        title=f.get("TITLE", ""),
        domain=f.get("DOMAIN", ""),
        topic_statement=f.get("TOPIC_STATEMENT", ""),
        research_question=f.get("REVIEW_QUESTION", ""),
        search_string=f.get("SEARCH_STRING", ""),
        scope=f.get("SCOPE_OF_REVIEW", ""),
        inclusion=f.get("INCLUSION_CRITERIA", ""),
        exclusion=f.get("EXCLUSION_CRITERIA", ""),
        objective=f.get("OBJECTIVE", ""),
        calibration_anchors=f.get("CALIBRATION_ANCHORS", ""),
    )
    logger.info(
        "Protocolo v2: %s -> %s",
        path.name, (proto.domain or proto.title[:50] or "?"),
    )
    return proto


def load_research_context(max_chars: int = 0) -> str:
    """Atajo: contexto de investigacion del protocolo v2 activo (o "")."""
    return load_protocol().research_context(max_chars=max_chars)

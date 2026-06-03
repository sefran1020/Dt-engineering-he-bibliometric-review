"""Fase 4a: Extraccion de texto de PDFs, segmentacion IMRaD, extraccion de citas."""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional
import subprocess
import shutil

from config import (
    PDF_TEXTS_DIR, IMRAD_PATTERNS,
    FUTURE_RESEARCH_CUES, LIMITATION_CUES,
)
from src.utils import DiskCache

logger = logging.getLogger("bibliometrico.pdf")

# Pre-compile IMRaD section patterns once at module load (avoid per-line recompilation)
_COMPILED_IMRAD_PATTERNS = {}
for _section, _patterns in IMRAD_PATTERNS.items():
    _COMPILED_IMRAD_PATTERNS[_section] = [re.compile(p) for p in _patterns]

# Pre-compile citation context patterns
_RE_NUMERIC_CITE = re.compile(r"\[(\d+(?:[,\s-]+\d+)*)\]")
_RE_AUTHOR_YEAR_CITE = re.compile(
    r"\(([A-Z][a-z]+(?:\s+(?:et\s+al\.|and\s+[A-Z][a-z]+))?),?\s*((?:19|20)\d{2}[a-z]?)\)"
)
_RE_DIGITS = re.compile(r"\d+")
_RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _normalize_text(text: str) -> str:
    """Normaliza texto PDF: Unicode (NFKC), remueve soft hyphens, corrige guiones.
    - Convierte ligaduras y símbolos a formas canónicas (NFKC)
    - Elimina soft hyphen (\u00AD) y NO-BREAK SPACE (\u00A0)
    - Une palabras divididas por salto de línea con guion: 'algo-\nritmo' -> 'algoritmo'
    - Colapsa espacios múltiples
    """
    if not text:
        return text
    # Unicode normalization
    t = unicodedata.normalize("NFKC", text)
    # Remove soft hyphen and NBSP
    t = t.replace("\u00AD", "").replace("\u00A0", " ")
    # Join hyphenated line breaks
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)
    # Normalize newlines
    t = t.replace("\r\n", "\n")
    # Collapse multiple spaces
    t = re.sub(r"[ \t]+", " ", t)
    return t


def extract_text_pdfplumber(pdf_path: str) -> Optional[str]:
    """Extrae texto de PDF con pdfplumber."""
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts) if text_parts else None
    except Exception as e:
        logger.warning(f"pdfplumber failed for {pdf_path}: {e}")
        return None


def extract_text_pypdf2(pdf_path: str) -> Optional[str]:
    """Extrae texto de PDF con PyPDF2 (fallback)."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(pdf_path)
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts) if text_parts else None
    except Exception as e:
        logger.warning(f"PyPDF2 failed for {pdf_path}: {e}")
        return None

def extract_text_pdftotext(pdf_path: str) -> Optional[str]:
    """Extrae texto con pdftotext si esta disponible en el sistema."""
    exe = shutil.which("pdftotext")
    if not exe:
        return None
    try:
        # pdftotext -layout input.pdf -
        result = subprocess.run([exe, "-layout", pdf_path, "-"], capture_output=True, text=True, timeout=60)
        if result.returncode == 0 and result.stdout:
            return result.stdout
        else:
            logger.warning(f"pdftotext returned code {result.returncode}: {result.stderr[:120]}")
            return None
    except Exception as e:
        logger.warning(f"pdftotext failed for {pdf_path}: {e}")
        return None


def extract_text(pdf_path: str) -> Optional[str]:
    """Extrae texto de PDF con fallback."""
    path = Path(pdf_path)
    if not path.exists():
        logger.warning(f"PDF not found: {pdf_path}")
        return None

    text = extract_text_pdfplumber(pdf_path)
    if not text:
        logger.info(f"Falling back to PyPDF2: {pdf_path}")
        text = extract_text_pypdf2(pdf_path)
    if not text:
        alt = extract_text_pdftotext(pdf_path)
        if alt:
            logger.info("Using pdftotext fallback")
            text = alt

    if text:
        text = _normalize_text(text)
        logger.info(f"Extracted {len(text)} chars from {path.name}")
    else:
        logger.warning(f"No text extracted from {pdf_path}")

    return text


def segment_imrad(text: str) -> dict[str, str]:
    """Segmenta texto en secciones IMRaD por deteccion de encabezados."""
    if not text:
        return {"unclassified": ""}

    lines = text.split("\n")
    sections = {}
    current_section = "unclassified"
    current_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            current_lines.append(line)
            continue

        # Detectar encabezado de seccion
        matched_section = None
        for section_name, compiled_patterns in _COMPILED_IMRAD_PATTERNS.items():
            for cpat in compiled_patterns:
                if cpat.match(stripped):
                    matched_section = section_name
                    break
            if matched_section:
                break

        if matched_section:
            # Guardar seccion anterior
            if current_lines:
                text_block = "\n".join(current_lines).strip()
                if text_block:
                    if current_section in sections:
                        sections[current_section] += "\n\n" + text_block
                    else:
                        sections[current_section] = text_block
            current_section = matched_section
            current_lines = [line]
        else:
            current_lines.append(line)

    # Guardar ultima seccion
    if current_lines:
        text_block = "\n".join(current_lines).strip()
        if text_block:
            if current_section in sections:
                sections[current_section] += "\n\n" + text_block
            else:
                sections[current_section] = text_block

    logger.info(f"IMRaD sections found: {list(sections.keys())}")
    return sections


def extract_citation_contexts(text: str, window: int = 300) -> list[dict]:
    """Extrae contextos de citas in-text.
    Busca patrones como [1], [1,2], [1-3], (Author, 2020), (Author et al., 2020).
    """
    if not text:
        return []

    contexts = []

    # Patron numerico: [1], [1,2,3], [1-5]
    for match in _RE_NUMERIC_CITE.finditer(text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        context_text = text[start:end].strip()
        ref_nums = _RE_DIGITS.findall(match.group(1))
        contexts.append({
            "type": "numeric",
            "ref_markers": ref_nums,
            "context": context_text,
            "position": match.start(),
        })

    # Patron autor-año: (Author, 2020), (Author et al., 2020)
    for match in _RE_AUTHOR_YEAR_CITE.finditer(text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        context_text = text[start:end].strip()
        contexts.append({
            "type": "author_year",
            "author": match.group(1),
            "year": match.group(2),
            "context": context_text,
            "position": match.start(),
        })

    logger.info(f"Citation contexts found: {len(contexts)}")
    return contexts


def count_recitations(citation_contexts: list[dict]) -> dict:
    """Cuenta cuantas veces se cita la misma referencia en un articulo."""
    ref_counts = {}

    for ctx in citation_contexts:
        if ctx["type"] == "numeric":
            for num in ctx["ref_markers"]:
                key = f"ref_{num}"
                ref_counts[key] = ref_counts.get(key, 0) + 1
        elif ctx["type"] == "author_year":
            key = f"{ctx['author']}_{ctx['year']}"
            ref_counts[key] = ref_counts.get(key, 0) + 1

    return ref_counts


def extract_cue_sentences(text: str, cue_words: list[str]) -> list[str]:
    """Extrae oraciones que contienen cue words."""
    if not text:
        return []

    # Dividir en oraciones (aproximado)
    sentences = _RE_SENTENCE_SPLIT.split(text)
    matches = []
    seen = set()
    cue_words_lower = [c.lower() for c in cue_words]

    for sentence in sentences:
        sentence_lower = sentence.lower()
        for cue in cue_words_lower:
            if cue in sentence_lower:
                clean = sentence.strip()
                if len(clean) > 20 and clean not in seen:
                    seen.add(clean)
                    matches.append(clean)
                break

    return matches


def process_article_pdf(article: dict, cache: DiskCache = None) -> dict:
    """Procesa el PDF de un articulo individual."""
    key = article["key"]
    pdf_path = article.get("pdf_path")
    if cache is None:
        cache = DiskCache(PDF_TEXTS_DIR)

    # Extraer texto (con cache)
    cached_text = cache.get(key)
    if cached_text:
        text = cached_text.get("text", "")
        logger.info(f"[{key}] PDF text from cache ({len(text)} chars)")
    else:
        if not pdf_path:
            logger.warning(f"[{key}] No PDF path")
            return article
        text = extract_text(pdf_path)
        if text:
            cache.set(key, {"text": text, "pdf_path": pdf_path})
        else:
            logger.warning(f"[{key}] Could not extract text")
            return article

    article["pdf_text"] = text

    # Segmentacion IMRaD
    sections = segment_imrad(text)
    article["imrad_sections"] = {k: v[:500] + "..." if len(v) > 500 else v
                                  for k, v in sections.items()}

    # Contextos de citas
    citation_contexts = extract_citation_contexts(text)
    article["citation_contexts"] = citation_contexts[:100]  # Limitar para JSON

    # Recitaciones
    article["recitation_counts"] = count_recitations(citation_contexts)

    # Future research sentences
    future_text = sections.get("conclusion", "") + " " + sections.get("discussion", "")
    article["future_research_sentences"] = extract_cue_sentences(
        future_text, FUTURE_RESEARCH_CUES
    )

    # Limitation sentences
    full_text = " ".join(sections.values())
    article["limitation_sentences"] = extract_cue_sentences(
        full_text, LIMITATION_CUES
    )

    logger.info(
        f"[{key}] Sections: {len(sections)}, Citations: {len(citation_contexts)}, "
        f"Future: {len(article['future_research_sentences'])}, "
        f"Limitations: {len(article['limitation_sentences'])}"
    )

    return article


def run_phase4a(articles: list[dict], article_key: str = None) -> list[dict]:
    """Ejecuta Fase 4a: procesamiento de PDFs."""
    logger.info("=== FASE 4a: Procesamiento de PDFs ===")

    from tqdm import tqdm

    if article_key:
        targets = [a for a in articles if a["key"] == article_key]
        if not targets:
            logger.error(f"Article key not found: {article_key}")
            return articles
    else:
        targets = articles

    cache = DiskCache(PDF_TEXTS_DIR)
    for article in tqdm(targets, desc="Processing PDFs"):
        process_article_pdf(article, cache=cache)

    processed = sum(1 for a in targets if a.get("pdf_text"))
    logger.info(f"PDFs processed: {processed}/{len(targets)}")

    return articles

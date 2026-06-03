"""Fase 0b: Cribado semantico automatizado de articulos.

Usa LLM para clasificar la relevancia de cada articulo respecto
a una pregunta de investigacion. Clasifica en 4 niveles:
highly_relevant, relevant, marginal, irrelevant + score 0-100.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from config import DATA_DIR, OUTPUT_DIR
from src.llm_client import LLMClient

logger = logging.getLogger("bibliometrico.screening")

SCREENING_CACHE_DIR = DATA_DIR / "screening_cache"
SCREENING_DIR = OUTPUT_DIR / "screening"

# Batch size for LLM calls (articles per call)
BATCH_SIZE = 5


def _cache_key(article_key: str, research_question: str) -> str:
    """Genera clave de cache: article_key + hash de pregunta."""
    q_hash = hashlib.md5(research_question.encode()).hexdigest()[:12]
    safe_key = re.sub(r'[^\w\-]', '_', article_key)
    return f"{safe_key}_{q_hash}"


def _build_screening_prompt_batch(
    articles_batch: list[dict],
    research_question: str,
) -> list[dict]:
    """Construye mensajes para clasificar un batch de articulos.

    Returns:
        Lista de mensajes OpenAI-compatible.
    """
    system_msg = (
        "You are a systematic review screening expert. "
        "For each article below, assess its relevance to the research question. "
        "Return a JSON array where each element has:\n"
        '  "idx": article index (0-based),\n'
        '  "relevance": one of "highly_relevant", "relevant", "marginal", "irrelevant",\n'
        '  "score": integer 0-100 (100 = most relevant),\n'
        '  "reasoning": 1-2 sentence explanation.\n'
        "Be conservative: only mark as highly_relevant if the article directly addresses the question. "
        "Return ONLY the JSON array, no other text."
    )

    articles_text = []
    for i, a in enumerate(articles_batch):
        title = a.get("title", "N/A")
        abstract = (a.get("abstract") or "")[:500]
        articles_text.append(f"[{i}] Title: {title}\nAbstract: {abstract}")

    user_msg = (
        f"Research Question: {research_question}\n\n"
        "Articles to screen:\n\n"
        + "\n\n".join(articles_text)
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _parse_screening_response(content: str, batch_size: int) -> list[dict]:
    """Parsea la respuesta JSON del LLM.

    Returns:
        Lista de dicts con idx, relevance, score, reasoning.
    """
    # Try to extract JSON array from response
    content = content.strip()
    # Remove markdown code fences if present
    if content.startswith("```"):
        content = re.sub(r'^```(?:json)?\s*', '', content)
        content = re.sub(r'\s*```$', '', content)

    try:
        results = json.loads(content)
        if isinstance(results, list):
            return results
    except json.JSONDecodeError:
        pass

    # Fallback: try to find JSON array in content
    match = re.search(r'\[.*\]', content, re.DOTALL)
    if match:
        try:
            results = json.loads(match.group())
            if isinstance(results, list):
                return results
        except json.JSONDecodeError:
            pass

    logger.warning("Could not parse screening response, returning defaults")
    return [
        {"idx": i, "relevance": "marginal", "score": 50, "reasoning": "Parse error"}
        for i in range(batch_size)
    ]


def screen_article(
    article: dict,
    research_question: str,
    client: LLMClient,
    model: str,
    cache_dir: Path,
) -> dict:
    """Clasifica un articulo individual (usado para articulos sueltos).

    Returns:
        Dict con relevance, score, reasoning.
    """
    key = _cache_key(article.get("key", "unknown"), research_question)
    cache_path = cache_dir / f"{key}.json"

    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    messages = _build_screening_prompt_batch([article], research_question)
    resp = client.chat(model=model, messages=messages, max_tokens=512, temperature=0.1)

    if resp and resp.content:
        results = _parse_screening_response(resp.content, 1)
        if results:
            result = results[0]
            result.pop("idx", None)
        else:
            result = {"relevance": "marginal", "score": 50, "reasoning": "No response"}
    else:
        result = {"relevance": "marginal", "score": 50, "reasoning": "LLM error"}

    try:
        cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    return result


def _screen_batch(
    batch: list[dict],
    research_question: str,
    client: LLMClient,
    model: str,
    cache_dir: Path,
) -> list[dict]:
    """Clasifica un batch de articulos. Usa cache por articulo.

    Returns:
        Lista de resultados de screening.
    """
    results = [None] * len(batch)
    uncached_indices = []

    # Check cache first
    for i, a in enumerate(batch):
        key = _cache_key(a.get("key", f"article_{i}"), research_question)
        cache_path = cache_dir / f"{key}.json"
        if cache_path.exists():
            try:
                results[i] = json.loads(cache_path.read_text(encoding="utf-8"))
                continue
            except Exception:
                pass
        uncached_indices.append(i)

    if not uncached_indices:
        return results

    # Call LLM for uncached articles
    uncached_articles = [batch[i] for i in uncached_indices]
    messages = _build_screening_prompt_batch(uncached_articles, research_question)

    resp = client.chat(
        model=model,
        messages=messages,
        max_tokens=256 * len(uncached_articles),
        temperature=0.1,
    )

    if resp and resp.content:
        parsed = _parse_screening_response(resp.content, len(uncached_articles))
    else:
        parsed = [
            {"idx": j, "relevance": "marginal", "score": 50, "reasoning": "LLM error"}
            for j in range(len(uncached_articles))
        ]

    # Map results back and cache
    for j, idx in enumerate(uncached_indices):
        if j < len(parsed):
            result = parsed[j]
            result.pop("idx", None)
        else:
            result = {"relevance": "marginal", "score": 50, "reasoning": "Missing from response"}

        results[idx] = result

        # Cache individual result
        key = _cache_key(batch[idx].get("key", f"article_{idx}"), research_question)
        cache_path = cache_dir / f"{key}.json"
        try:
            cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return results


def generate_screening_report(
    articles: list[dict], output_dir: Path = SCREENING_DIR
) -> dict:
    """Genera reporte de screening con distribucion y articulos flaggeados.

    Returns:
        Dict con estadisticas de screening.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Count by relevance class
    dist = {"highly_relevant": 0, "relevant": 0, "marginal": 0, "irrelevant": 0}
    scores = []
    flagged = []

    for a in articles:
        screening = a.get("screening", {})
        rel = screening.get("relevance", "")
        if rel in dist:
            dist[rel] += 1
        score = screening.get("score", 0)
        scores.append(score)

        if rel == "irrelevant" or score < 20:
            flagged.append({
                "key": a.get("key", ""),
                "title": a.get("title", "")[:100],
                "relevance": rel,
                "score": score,
                "reasoning": screening.get("reasoning", ""),
            })

    report = {
        "total_screened": len(articles),
        "distribution": dist,
        "mean_score": sum(scores) / len(scores) if scores else 0,
        "n_flagged": len(flagged),
        "flagged_articles": flagged[:50],
    }

    # Save report
    report_path = output_dir / "screening_report.json"
    try:
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(f"Screening report: {report_path}")
    except Exception as e:
        logger.warning(f"Could not save screening report: {e}")

    # Summary text
    summary_path = output_dir / "screening_summary.md"
    lines = [
        "# Semantic Screening Report",
        f"\n**Total articles screened:** {report['total_screened']}",
        f"**Mean relevance score:** {report['mean_score']:.1f}/100",
        "",
        "## Distribution",
        f"- Highly relevant: {dist['highly_relevant']}",
        f"- Relevant: {dist['relevant']}",
        f"- Marginal: {dist['marginal']}",
        f"- Irrelevant: {dist['irrelevant']}",
        "",
    ]
    if flagged:
        lines.append(f"## Flagged Articles ({len(flagged)})")
        for f in flagged[:20]:
            lines.append(f"- [{f['key']}] score={f['score']}: {f['title']}")
            lines.append(f"  *{f['reasoning']}*")

    try:
        summary_path.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass

    return report


def run_phase0b(
    articles: list[dict],
    research_question: str,
    provider: str = "deepseek",
    model: str | None = None,
) -> tuple[list[dict], dict]:
    """Ejecuta Fase 0b: Cribado semantico automatizado.

    Args:
        articles: Lista de articulos cargados.
        research_question: Pregunta de investigacion para evaluar relevancia.
        provider: Proveedor LLM.
        model: Modelo LLM (None = default del proveedor).

    Returns:
        (articles_with_screening, report)
    """
    logger.info("=== FASE 0b: Cribado Semantico Automatizado ===")
    logger.info(f"  Pregunta: {research_question[:100]}")

    SCREENING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SCREENING_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize LLM client
    client = LLMClient(provider=provider)
    if not client.client:
        logger.error("LLM client not available, skipping screening")
        return articles, {"error": "LLM client not available"}

    if model is None:
        from config import DEEPSEEK_MODEL
        model = DEEPSEEK_MODEL

    # Process in batches
    n_cached = 0
    n_screened = 0

    for i in tqdm(range(0, len(articles), BATCH_SIZE), desc="Screening"):
        batch = articles[i:i + BATCH_SIZE]
        results = _screen_batch(batch, research_question, client, model, SCREENING_CACHE_DIR)

        for j, result in enumerate(results):
            if result:
                articles[i + j]["screening"] = result
                n_screened += 1

    # Count cached
    for a in articles:
        screening = a.get("screening", {})
        if screening.get("reasoning", "") not in ("LLM error", "Parse error", ""):
            n_cached += 1

    logger.info(f"  Screened: {n_screened}/{len(articles)} articles")

    # Generate report
    report = generate_screening_report(articles)
    report["n_cached"] = n_cached

    logger.info(
        f"  Distribution: HR={report['distribution']['highly_relevant']}, "
        f"R={report['distribution']['relevant']}, "
        f"M={report['distribution']['marginal']}, "
        f"I={report['distribution']['irrelevant']}"
    )
    logger.info("Fase 0b completada.")

    return articles, report

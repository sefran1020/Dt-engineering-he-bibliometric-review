"""Knowledge Map — Mapa Global de Resultados de Alto Impacto.

Recolecta hallazgos de TODAS las fases del pipeline, detecta convergencias
entre analisis independientes (triangulacion cruzada) y genera una estructura
lista para redactar resultados de impacto.

Layer A (algoritmico): recolecta, normaliza, puntua y detecta triangulacion.
Layer B (LLM, razonador): sintetiza temas transversales y redacta borrador.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    BASE_DIR,
    BIB_ALT_TRI_DIR,
    CITESPACE_DIR,
    FIGURES_DIR,
    IMPACT_EVOLUTION_DIR,
    LEIDEN_DIR,
    OUTPUT_DIR,
    PLOTLY_DIR,
    POPULATION_ANALYSIS_DIR,
    NETWORKS_DIR,
    RDM_DIR,
    REPORTS_DIR,
    SCREENING_DIR,
    SOTA_DIR,
    SPECTROSCOPY_DIR,
    TRIANGULATION_DIR,
    VOSVIEWER_DIR,
)
from src.utils import load_json, save_json

logger = logging.getLogger("bibliometrico.knowledge_map")

KNOWLEDGE_MAP_DIR = OUTPUT_DIR / "knowledge_map"

# ---------------------------------------------------------------------------
# Two-layer prompt system: maestro (system) + user templates
# ---------------------------------------------------------------------------

PROMPT_MAESTRO_FILES = {
    "results": "promptMaestroResultados.txt",
    "introduction": "promptMaestroIntroduccion.txt",
    "methodology": "promptMaestroMetodologia.txt",
    "discussion": "promptMaestroDiscusion.txt",
}

PROMPT_USER_FILES = {
    "results": "promptUserResultados.txt",
    "introduction": "promptUserIntroduccion.txt",
    "methodology": "promptUserMetodologia.txt",
    "discussion": "promptUserDiscusion.txt",
}

# Default target lengths per section type
_DEFAULT_TARGET_LENGTHS = {
    "results": "400-500",
    "introduction": "1200-1500",
    "methodology": "1000-1400",
    "discussion": "1000-1500",
}


def _load_prompt_file(filename: str, fallback: str = "") -> str:
    """Load a prompt file from BASE_DIR.

    Returns file content or fallback if not found.
    """
    path = BASE_DIR / filename
    if not path.exists():
        if fallback:
            logger.debug("Prompt file %s not found, using fallback", filename)
        return fallback
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        logger.debug("Loaded prompt: %s (%d chars)", filename, len(text))
        return text
    except Exception as e:
        logger.warning("Failed to load prompt %s: %s", filename, e)
        return fallback


def _render_user_template(
    filename: str,
    fallback_template: str,
    **kwargs: Any,
) -> str:
    """Load a user prompt template and fill $placeholders via string.Template.

    Uses safe_substitute to tolerate missing keys.
    Falls back to hardcoded template if file not found.
    """
    from string import Template

    raw = _load_prompt_file(filename, fallback=fallback_template)
    try:
        return Template(raw).safe_substitute(**kwargs)
    except Exception as e:
        logger.warning("Template rendering failed for %s: %s", filename, e)
        return Template(fallback_template).safe_substitute(**kwargs)


# Path al protocolo editorial de Phase 8 (single source of truth para vetos,
# frases prohibidas, indicadores obligatorios con IC, etc.). Persistente en
# raiz del repo para que el usuario lo edite entre revisiones acumulando
# aprendizajes auditoriales.
_PHASE8_PROTOCOL_PATH = BASE_DIR / "phase8_protocol.txt"
_PHASE8_PROTOCOL_CACHE: Optional[str] = None


def _load_phase8_protocol() -> str:
    """Carga el protocolo Phase 8 (phase8_protocol.txt) una sola vez por proceso.

    Devuelve el texto crudo; el contenido se inyecta como prefijo del system
    prompt en cada llamada Layer B. Esto convierte el protocolo en la fuente
    unica de verdad para reglas editoriales (DO_NOT_INVENT, FORBIDDEN_PHRASES,
    MUST_REPORT_WITH_CI, etc.) sin requerir cambios de codigo entre revisiones.
    """
    global _PHASE8_PROTOCOL_CACHE
    if _PHASE8_PROTOCOL_CACHE is not None:
        return _PHASE8_PROTOCOL_CACHE
    try:
        if _PHASE8_PROTOCOL_PATH.exists():
            txt = _PHASE8_PROTOCOL_PATH.read_text(encoding="utf-8")
            _PHASE8_PROTOCOL_CACHE = txt
            logger.info(
                "Phase 8 protocol loaded: %d chars from %s",
                len(txt), _PHASE8_PROTOCOL_PATH.name,
            )
            return txt
    except Exception as e:
        logger.warning("Failed to load phase8 protocol: %s", e)
    _PHASE8_PROTOCOL_CACHE = ""
    return ""


def _build_two_layer_messages(
    section_type: str,
    user_content: str,
    language: str = "en",
    target_length: Optional[str] = None,
) -> list:
    """Build [system, user] messages for two-layer prompt architecture.

    Args:
        section_type: One of 'results', 'introduction', 'methodology', 'discussion'.
        user_content: The rendered user template content.
        language: Output language ('en' or 'es').
        target_length: Override target length (or use per-section default).

    Returns:
        List of message dicts ready for LLM client.chat().
    """
    maestro_file = PROMPT_MAESTRO_FILES.get(section_type, "")
    system_prompt = _load_prompt_file(maestro_file) if maestro_file else ""

    if system_prompt:
        # Inject runtime parameters + editorial protocol at the top.
        tl = target_length or _DEFAULT_TARGET_LENGTHS.get(section_type, "400-500")
        params_header = (
            f"[Runtime parameters]\n"
            f"Language: {language}\n"
            f"Target length: {tl} words\n\n"
        )
        protocol = _load_phase8_protocol()
        protocol_block = ""
        if protocol:
            protocol_block = (
                "[Editorial protocol — apply strictly to every paragraph]\n"
                "The following constraints come from the Phase 8 protocol file "
                "(phase8_protocol.txt). They override any conflicting habits "
                "from your training distribution. Violating them produces "
                "rejection of the output.\n\n"
                f"{protocol}\n\n"
            )
        system_prompt = params_header + protocol_block + system_prompt
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    # Fallback: single user message (backward compatibility). Even without
    # maestro prompts, the editorial protocol is enforced by prefixing it.
    protocol = _load_phase8_protocol()
    if protocol:
        wrapped = (
            "[Editorial protocol — must be obeyed]\n"
            f"{protocol}\n\n"
            "[Task]\n"
            f"{user_content}"
        )
        return [{"role": "user", "content": wrapped}]
    return [{"role": "user", "content": user_content}]


# ---------------------------------------------------------------------------
# Finding types y categories
# ---------------------------------------------------------------------------

FINDING_TYPES = [
    "corpus_profile", "inductive_theme", "structural_gap", "declared_gap",
    "research_frontier", "burst_keyword", "pivot_node", "sigma_node",
    "leiden_outlier", "leiden_field_bias", "spectroscopy_lifecycle",
    "spectroscopy_seminal", "network_community", "bridge_article",
    "structural_hole", "thematic_quadrant", "scp_mcp_pattern",
    "citation_class", "triangulation_convergence", "sleeping_beauty",
    "fwci_outlier", "concept_evolution", "css_classification",
    "population_pattern", "cagr_trend", "halflife_indicator",
    "sdg_alignment", "funding_pattern", "apc_pattern",
    "language_pattern", "metadata_completeness",
    "rdm_archetype", "rdm_paradigm_shifter", "rdm_axis_pattern",
]

FINDING_CATEGORIES = [
    "trend", "gap", "anomaly", "bridge", "sleeping_beauty",
    "convergence", "decline", "emergence",
]

RESULTS_SECTIONS = {
    1: "Perfil del corpus y crecimiento",
    2: "Estructura intelectual (co-citacion, espectroscopia)",
    3: "Estructura social (colaboracion, SCP/MCP)",
    4: "Estructura conceptual (keywords, temas, clusters)",
    5: "Frentes de investigacion y topicos emergentes",
    6: "Vacios y direcciones futuras",
    7: "Indicadores de impacto y calidad",
    8: "Patrones transversales (hallazgos triangulados)",
    9: "Dinamica investigativa 3D (Research Dynamics Manifold)",
}

# ---------------------------------------------------------------------------
# Semantic output map: what each phase/section produces and what it means.
# This is the structural knowledge the system has about its own outputs,
# independent of whether output files exist.
# ---------------------------------------------------------------------------

SECTION_OUTPUT_MAP = {
    1: {
        "title": "Corpus profile and growth",
        "phases": ["0b", "2a"],
        "outputs": {
            "figures": ["temporal_evolution.png", "annual_growth.png",
                        "bradford_zones.png", "lotka_distribution.png",
                        "price_law.png", "zipf_law.png",
                        "sources_dynamics.png", "most_cited_documents.png"],
            "plotly": ["temporal_*.html", "bradford_*.html", "lotka_*.html",
                       "top_sources_*.html", "top_authors_*.html",
                       "country_production_*.html"],
            "vosviewer": [],
            "reports": ["bibliometric_report.xlsx (Summary sheet)"],
            "data": ["screening_report.json"],
        },
        "describes": (
            "Publication volume over time, growth rate (CAGR), core journals "
            "(Bradford zones), author productivity (Lotka), word frequency (Zipf), "
            "elite authors (Price), geographic distribution, language patterns, "
            "funding patterns, and screening relevance distribution."
        ),
        "narrative_goal": (
            "Establish the size, maturity, and geographic scope of the field. "
            "Identify the core journals, prolific authors, and temporal trends."
        ),
    },
    2: {
        "title": "Intellectual structure",
        "phases": ["2h", "2i", "2j", "3"],
        "outputs": {
            "figures": ["network_cocitation_*.png", "network_bibliographic_coupling_*.png",
                        "historiograph*.png", "spectroscopy_*.png"],
            "plotly": ["cocitation_*.html", "coupling_*.html"],
            "vosviewer": ["cocitation_map.txt", "cocitation_network.txt",
                          "bibliographic_coupling_map.txt",
                          "cocitation_journals_map.txt"],
            "networks": ["cocitation.gexf", "bibliographic_coupling.gexf"],
            "data": ["spectroscopy_report.json", "leiden_indicators.json"],
        },
        "describes": (
            "Co-citation clusters (intellectual foundations), bibliographic coupling "
            "(current research fronts sharing references), historiographic map "
            "(citation lineage), spectroscopy (reference lifecycle and seminal works), "
            "Leiden indicators (MNCS, PP top 10%, field-normalized impact)."
        ),
        "narrative_goal": (
            "Reveal the foundational works, intellectual schools, and how "
            "current research builds on prior knowledge."
        ),
    },
    3: {
        "title": "Social structure",
        "phases": ["3", "3b"],
        "outputs": {
            "figures": ["network_coauthorship_*.png", "three_fields_*.png",
                        "scp_mcp_*.png"],
            "plotly": ["collaboration_*.html", "scp_mcp_*.html"],
            "vosviewer": ["coauthorship_authors_map.txt",
                          "coauthorship_countries_map.txt",
                          "coauthorship_institutions_map.txt"],
            "networks": ["coauthorship_*.gexf", "structural_holes_*.json",
                         "bridge_articles_*.json"],
        },
        "describes": (
            "Collaboration networks (authors, institutions, countries), single-country "
            "vs multi-country publications (SCP/MCP), structural holes (Burt), "
            "bridge articles (betweenness + interdisciplinarity), three-fields plot."
        ),
        "narrative_goal": (
            "Map who collaborates with whom, identify isolated vs connected "
            "research communities, and find bridge articles linking disciplines."
        ),
    },
    4: {
        "title": "Conceptual structure",
        "phases": ["2c", "2e", "2i", "3"],
        "outputs": {
            "figures": ["thematic_map_*.png", "wordcloud_*.png",
                        "keyword_cooccurrence_*.png"],
            "plotly": ["thematic_map_*.html", "keyword_*.html",
                       "cluster_*.html"],
            "vosviewer": ["keyword_cooccurrence_map.txt",
                          "keyword_cooccurrence_network.txt"],
            "inductive": ["inductive_themes_*.json", "inductive_report_*.md"],
            "citespace": ["burst_detection_*.csv", "timeline_*.png"],
        },
        "describes": (
            "Keyword co-occurrence clusters, strategic diagram (motor/niche/basic/emerging), "
            "BERT/SciBERT topic clusters, LLM-discovered inductive themes (3-phase), "
            "CiteSpace burst keywords and timeline of research fronts."
        ),
        "narrative_goal": (
            "Identify the main research themes, how they relate, which are "
            "mature vs emerging, and what the LLM-based inductive analysis reveals."
        ),
    },
    5: {
        "title": "Research fronts and emerging topics",
        "phases": ["2i", "2g"],
        "outputs": {
            "citespace": ["research_fronts_*.csv", "pivot_nodes_*.csv",
                          "sigma_nodes_*.csv"],
            "sota": ["sota_gap_report.md", "sota_dimensions.json"],
        },
        "describes": (
            "CiteSpace research fronts, pivot/sigma nodes, concept evolution, "
            "SOTA analysis dimensions, emerging frontiers identified algorithmically "
            "and via LLM gap detection."
        ),
        "narrative_goal": (
            "Highlight where the field is heading, which topics are gaining "
            "momentum, and what the state of the art looks like."
        ),
    },
    6: {
        "title": "Gaps and future directions",
        "phases": ["2g", "7"],
        "outputs": {
            "sota": ["sota_gap_report.md"],
            "population": ["population_analysis_report.md",
                           "population_extraction.json"],
        },
        "describes": (
            "Structural gaps (under-researched intersections), declared gaps "
            "(from abstracts), population representativeness analysis, "
            "geographic/demographic coverage gaps."
        ),
        "narrative_goal": (
            "Present what the field has NOT studied — the white spaces. "
            "Connect these to the research agenda."
        ),
    },
    7: {
        "title": "Impact and quality indicators",
        "phases": ["2j", "6"],
        "outputs": {
            "figures": ["impact_evolution_*.png", "sleeping_beauty_*.png",
                        "citation_class_*.png"],
            "plotly": ["impact_*.html", "fwci_*.html"],
            "data": ["leiden_indicators.json", "impact_evolution_report.json"],
        },
        "describes": (
            "FWCI outliers, sleeping beauties (delayed recognition), citation "
            "classes (high/moderate/low), Leiden MNCS and PP(top10%), "
            "APC patterns, SDG alignment."
        ),
        "narrative_goal": (
            "Identify the highest-impact works, unexpected citation patterns, "
            "and quality benchmarks for the field."
        ),
    },
    8: {
        "title": "Cross-cutting patterns (triangulated)",
        "phases": ["8"],
        "outputs": {
            "knowledge_map": ["knowledge_map_data.json",
                              "knowledge_map_overview.html",
                              "knowledge_map_synthesis.json"],
        },
        "describes": (
            "Findings corroborated by 2+ independent phases, cross-cutting "
            "themes identified by LLM synthesis, convergence patterns."
        ),
        "narrative_goal": (
            "Present the strongest evidence — findings that appear across "
            "multiple independent analyses."
        ),
    },
    9: {
        "title": "Research Dynamics Manifold (3D)",
        "phases": ["10"],
        "outputs": {
            "rdm": ["rdm_data.json", "rdm_report.md",
                     "rdm_scatter_3d.html", "rdm_projections_2d.html",
                     "citation_chronotope_3d.html",
                     "thematic_landscape_3d.html",
                     "cluster_evolution_3d.html"],
        },
        "describes": (
            "Research Dynamics Manifold (RDM): original 3D metric mapping each article "
            "into Emergence x Impact x Connectivity space. 8 archetypes classify "
            "articles as Paradigm Shifters, Emerging Bridges, Silent Connectors, etc. "
            "Power mean sub-linear (alpha=0.5) for multi-channel impact. "
            "Additional 3D visualizations: Citation Chronotope (timeline + citation arcs), "
            "Thematic Landscape (Callon centrality x density x time), "
            "Cluster Evolution (keyword timeline + inter-cluster arcs)."
        ),
        "narrative_goal": (
            "Synthesize emergence, impact, and structural connectivity into a single "
            "interpretable 3D space. Identify articles that are paradigm-shifting, "
            "emerging bridges, or undervalued connectors. Provide actionable classification "
            "for research portfolio assessment."
        ),
    },
}

# ---------------------------------------------------------------------------
# Finding counter (module-level)
# ---------------------------------------------------------------------------
_finding_counter = 0


def _next_finding_id() -> str:
    global _finding_counter
    _finding_counter += 1
    return f"F{_finding_counter:03d}"


def _reset_finding_counter():
    global _finding_counter
    _finding_counter = 0


# ---------------------------------------------------------------------------
# Normalize
# ---------------------------------------------------------------------------

def normalize_finding(
    raw: dict,
    phase_id: str,
    finding_type: str,
    category: str = "trend",
    tags: Optional[List[str]] = None,
) -> dict:
    """Convierte hallazgo crudo a esquema estandar."""
    return {
        "id": _next_finding_id(),
        "type": finding_type,
        "category": category if category in FINDING_CATEGORIES else "trend",
        "source_phase": phase_id,
        "title": raw.get("title", ""),
        "description": raw.get("description", ""),
        "impact_score": 0.0,
        "triangulation_score": 0,
        "triangulation_sources": [],
        "evidence": raw.get("evidence", {}),
        "connections": [],
        "tags": [t.lower().strip() for t in (tags or raw.get("tags", []))],
        "related_articles": raw.get("related_articles", []),
    }


# ===================================================================
# Layer A — Collectors (1 por fase)
# ===================================================================

def _collect_from_screening(path: Optional[Path] = None) -> List[dict]:
    """Phase 0b: distribucion de relevancia."""
    findings = []
    p = path or (SCREENING_DIR / "screening_report.json")
    data = load_json(p)
    if not data:
        return findings

    dist = data.get("distribution", {})
    total = data.get("total_screened", 0)
    if total > 0:
        findings.append(normalize_finding(
            {
                "title": f"Screening: {total} articles screened, {dist.get('highly_relevant', 0)} highly relevant",
                "description": (
                    f"Distribution: highly_relevant={dist.get('highly_relevant', 0)}, "
                    f"relevant={dist.get('relevant', 0)}, marginal={dist.get('marginal', 0)}, "
                    f"irrelevant={dist.get('irrelevant', 0)}. Mean score={data.get('mean_score', 0):.2f}"
                ),
                "evidence": {"distribution": dist, "mean_score": data.get("mean_score"), "total": total},
                "tags": ["screening", "relevance", "corpus quality"],
            },
            phase_id="0b", finding_type="corpus_profile", category="trend",
        ))

    # Flagged articles as anomalies
    flagged = data.get("flagged_articles", [])
    if len(flagged) >= 3:
        findings.append(normalize_finding(
            {
                "title": f"Screening flagged {len(flagged)} potentially irrelevant articles",
                "description": f"Articles with low relevance scores flagged for review",
                "evidence": {"n_flagged": len(flagged), "sample": flagged[:5]},
                "tags": ["screening", "irrelevant", "quality control"],
            },
            phase_id="0b", finding_type="corpus_profile", category="anomaly",
        ))

    return findings


def _collect_from_descriptive(articles: List[dict]) -> List[dict]:
    """Phase 2a: Lotka, Bradford, top cited, temporal."""
    findings = []
    if not articles:
        return findings

    # Temporal profile
    years = [a.get("publication_year") for a in articles if a.get("publication_year")]
    years = [y for y in years if isinstance(y, (int, float)) and 1900 < y < 2100]
    if years:
        year_counts = Counter(years)
        min_y, max_y = int(min(years)), int(max(years))
        peak_year = year_counts.most_common(1)[0] if year_counts else (0, 0)
        findings.append(normalize_finding(
            {
                "title": f"Corpus spans {min_y}-{max_y}, peak year {peak_year[0]} ({peak_year[1]} articles)",
                "description": f"Total {len(articles)} articles across {max_y - min_y + 1} years",
                "evidence": {
                    "year_range": [min_y, max_y],
                    "peak_year": peak_year[0],
                    "peak_count": peak_year[1],
                    "total_articles": len(articles),
                },
                "tags": ["temporal", "growth", "corpus profile"],
            },
            phase_id="2a", finding_type="corpus_profile", category="trend",
        ))

        # Growth trend (last 5 years vs previous 5)
        if max_y - min_y >= 10:
            recent = sum(v for y, v in year_counts.items() if y > max_y - 5)
            earlier = sum(v for y, v in year_counts.items() if max_y - 10 < y <= max_y - 5)
            if earlier > 0:
                growth = (recent - earlier) / earlier * 100
                cat = "emergence" if growth > 50 else ("decline" if growth < -30 else "trend")
                findings.append(normalize_finding(
                    {
                        "title": f"Publication growth {growth:+.0f}% (last 5y vs prior 5y)",
                        "description": f"Recent 5y: {recent} articles, prior 5y: {earlier} articles",
                        "evidence": {"recent_count": recent, "earlier_count": earlier, "growth_pct": round(growth, 1)},
                        "tags": ["growth", "temporal", "trend"],
                    },
                    phase_id="2a", finding_type="corpus_profile", category=cat,
                ))

    # Top cited articles
    cited = sorted(articles, key=lambda a: a.get("cited_by_count", 0) or 0, reverse=True)
    top5 = cited[:5]
    if top5 and (top5[0].get("cited_by_count", 0) or 0) > 0:
        findings.append(normalize_finding(
            {
                "title": f"Top cited: '{top5[0].get('title', '')[:60]}' ({top5[0].get('cited_by_count', 0)} cites)",
                "description": f"Top 5 most cited articles in corpus",
                "evidence": {
                    "top_articles": [
                        {"key": a.get("key", ""), "title": a.get("title", "")[:80],
                         "citations": a.get("cited_by_count", 0), "year": a.get("publication_year")}
                        for a in top5
                    ]
                },
                "tags": ["citations", "impact", "top cited"],
                "related_articles": [a.get("key", "") for a in top5],
            },
            phase_id="2a", finding_type="corpus_profile", category="trend",
        ))

    # Lotka: author productivity
    author_counts = Counter()
    for a in articles:
        authors = a.get("authors", "")
        if isinstance(authors, str):
            for au in authors.split(";"):
                au = au.strip()
                if au:
                    author_counts[au] += 1
    if author_counts:
        top_authors = author_counts.most_common(5)
        one_pub = sum(1 for v in author_counts.values() if v == 1)
        findings.append(normalize_finding(
            {
                "title": f"Lotka: {len(author_counts)} authors, {one_pub} ({one_pub*100//max(len(author_counts),1)}%) single-publication",
                "description": f"Top author: {top_authors[0][0]} ({top_authors[0][1]} articles)" if top_authors else "",
                "evidence": {
                    "n_authors": len(author_counts),
                    "single_pub_pct": round(one_pub / max(len(author_counts), 1) * 100, 1),
                    "top_authors": [{"name": n, "count": c} for n, c in top_authors],
                },
                "tags": ["authors", "lotka", "productivity"],
            },
            phase_id="2a", finding_type="corpus_profile", category="trend",
        ))

    # Bradford: journal concentration
    journal_counts = Counter()
    for a in articles:
        j = a.get("publication_title", "") or a.get("journal", "")
        if j:
            journal_counts[j.strip()] += 1
    if journal_counts:
        top_journals = journal_counts.most_common(5)
        core_coverage = sum(c for _, c in top_journals)
        findings.append(normalize_finding(
            {
                "title": f"Bradford: top 5 journals cover {core_coverage*100//max(len(articles),1)}% of corpus",
                "description": f"Core journal: {top_journals[0][0]} ({top_journals[0][1]} articles)" if top_journals else "",
                "evidence": {
                    "n_journals": len(journal_counts),
                    "top_journals": [{"name": n, "count": c} for n, c in top_journals],
                    "core_coverage_pct": round(core_coverage / max(len(articles), 1) * 100, 1),
                },
                "tags": ["journals", "bradford", "concentration"],
            },
            phase_id="2a", finding_type="corpus_profile", category="trend",
        ))

    return findings


def _collect_from_inductive(path: Optional[Path] = None) -> List[dict]:
    """Phase 2e: temas emergentes from inductive topic discovery."""
    findings = []
    # Find the most recent inductive results file
    inductive_dir = OUTPUT_DIR / "inductive"
    if path:
        data = load_json(path)
    else:
        candidates = sorted(inductive_dir.glob("inductive_results_*.json")) if inductive_dir.exists() else []
        if not candidates:
            return findings
        data = load_json(candidates[-1])

    if not data:
        return findings

    # Extract themes from phase1
    phase1 = data.get("phase1_thematic_mapping", {})
    synthesis = phase1.get("synthesis", {})
    taxonomy = synthesis.get("taxonomy", [])

    for theme in taxonomy[:15]:  # Top 15 themes
        name = theme.get("name", "") or theme.get("theme", "")
        desc = theme.get("description", "")
        if not name:
            continue
        findings.append(normalize_finding(
            {
                "title": f"Inductive theme: '{name}'",
                "description": desc[:200] if desc else f"Theme discovered via inductive analysis",
                "evidence": {k: v for k, v in theme.items() if k not in ("name", "description")},
                "tags": _extract_tags_from_text(f"{name} {desc}"),
            },
            phase_id="2e", finding_type="inductive_theme", category="trend",
        ))

    # Cross-analysis axes
    phase2 = data.get("phase2_cross_analysis", {})
    axes = phase2.get("analytical_axes", [])
    for axis in axes[:5]:
        axis_name = axis.get("name", "") or axis.get("axis", "")
        if axis_name:
            findings.append(normalize_finding(
                {
                    "title": f"Cross-cutting axis: '{axis_name}'",
                    "description": axis.get("description", "")[:200],
                    "evidence": axis,
                    "tags": _extract_tags_from_text(axis_name),
                },
                phase_id="2e", finding_type="inductive_theme", category="convergence",
            ))

    return findings


def _collect_from_supplementary(articles: List[dict]) -> List[dict]:
    """Phase 2f: CAGR, h-index, halflife from supplementary indicators."""
    findings = []
    # These are computed from articles directly; no dedicated JSON file
    if not articles:
        return findings

    # CAGR from year data
    years = [a.get("publication_year") for a in articles if a.get("publication_year")]
    years = [int(y) for y in years if isinstance(y, (int, float)) and 1900 < y < 2100]
    if len(set(years)) >= 5:
        year_counts = Counter(years)
        sorted_years = sorted(year_counts.keys())
        first_y, last_y = sorted_years[0], sorted_years[-1]
        span = last_y - first_y
        if span > 0 and year_counts[first_y] > 0:
            cagr = ((year_counts[last_y] / max(year_counts[first_y], 1)) ** (1.0 / span) - 1) * 100
            findings.append(normalize_finding(
                {
                    "title": f"Publication CAGR: {cagr:.1f}% ({first_y}-{last_y})",
                    "description": f"Compound annual growth rate of publications",
                    "evidence": {"cagr": round(cagr, 2), "first_year": first_y, "last_year": last_y,
                                 "first_count": year_counts[first_y], "last_count": year_counts[last_y]},
                    "tags": ["cagr", "growth", "temporal"],
                },
                phase_id="2f", finding_type="cagr_trend", category="trend",
            ))

    # Citation half-life
    cite_years = []
    for a in articles:
        cy = a.get("publication_year")
        cc = a.get("cited_by_count", 0) or 0
        if cy and cc > 0:
            cite_years.extend([int(cy)] * int(cc))
    if cite_years:
        cite_years.sort()
        median_idx = len(cite_years) // 2
        median_cite_year = cite_years[median_idx]
        max_year = max(years) if years else 2025
        halflife = max_year - median_cite_year
        findings.append(normalize_finding(
            {
                "title": f"Citation half-life: ~{halflife} years",
                "description": f"Median citation year is {median_cite_year} (corpus max year {max_year})",
                "evidence": {"halflife_years": halflife, "median_cite_year": median_cite_year},
                "tags": ["halflife", "citations", "aging"],
            },
            phase_id="2f", finding_type="halflife_indicator", category="trend",
        ))

    return findings


def _collect_from_sota(path: Optional[Path] = None) -> List[dict]:
    """Phase 2g: gaps, frontiers from SOTA analysis."""
    findings = []
    # SOTA generates markdown report but no JSON — try to read saved results
    sota_json = path or (SOTA_DIR / "sota_results.json")
    data = load_json(sota_json)
    if not data:
        return findings

    # Structural gaps
    for gap in data.get("structural_gaps", [])[:10]:
        findings.append(normalize_finding(
            {
                "title": f"Gap: {gap.get('item_a', '?')} × {gap.get('item_b', '?')} unexplored",
                "description": f"Structural gap between {gap.get('dimension_a', '')} and {gap.get('dimension_b', '')}",
                "evidence": gap,
                "tags": [gap.get("item_a", ""), gap.get("item_b", "")],
            },
            phase_id="2g", finding_type="structural_gap", category="gap",
        ))

    # Frontiers
    for fr in data.get("frontiers", [])[:10]:
        gr = fr.get("growth_ratio", 0)
        try:
            gr_label = f"{float(gr):.1f}x"
        except (ValueError, TypeError):
            gr_label = str(gr)
        findings.append(normalize_finding(
            {
                "title": f"Frontier: '{fr.get('item', '')}' (growth {gr_label})",
                "description": f"Emerging research frontier with high momentum",
                "evidence": fr,
                "tags": [fr.get("item", ""), fr.get("type", "")],
            },
            phase_id="2g", finding_type="research_frontier", category="emergence",
        ))

    # Declared gaps
    for dg in data.get("declared_gaps", [])[:10]:
        findings.append(normalize_finding(
            {
                "title": f"Declared gap: '{dg.get('sentence', '')[:80]}'",
                "description": f"Gap explicitly mentioned in {dg.get('article_key', '')} ({dg.get('year', '')})",
                "evidence": dg,
                "tags": _extract_tags_from_text(dg.get("sentence", "")),
                "related_articles": [dg.get("article_key", "")] if dg.get("article_key") else [],
            },
            phase_id="2g", finding_type="declared_gap", category="gap",
        ))

    return findings


def _collect_from_spectroscopy(path: Optional[Path] = None) -> List[dict]:
    """Phase 2h: ciclos de vida, seminales from reference spectroscopy."""
    findings = []
    p = path or (SPECTROSCOPY_DIR / "spectroscopy_data.json")
    data = load_json(p)
    if not data:
        return findings

    # Seminal works
    seminal = data.get("seminal_works", {})
    rows = seminal.get("rows", [])
    for sw in rows[:10]:
        ref = sw.get("reference", "") or sw.get("ref", "") or str(sw)
        findings.append(normalize_finding(
            {
                "title": f"Seminal work: {ref[:80]}",
                "description": f"Highly cited reference identified via spectroscopy",
                "evidence": sw,
                "tags": _extract_tags_from_text(ref),
            },
            phase_id="2h", finding_type="spectroscopy_seminal", category="trend",
        ))

    # Concept lifecycles
    lifecycles = data.get("lifecycles", [])
    for lc in lifecycles[:10]:
        concept = lc.get("concept", "") or lc.get("name", "")
        if not concept:
            continue
        stage = lc.get("stage", "") or lc.get("lifecycle_stage", "")
        cat = "emergence" if "emerg" in stage.lower() else ("decline" if "declin" in stage.lower() else "trend")
        findings.append(normalize_finding(
            {
                "title": f"Concept lifecycle: '{concept}' — {stage}",
                "description": f"Concept at lifecycle stage '{stage}' per spectroscopy analysis",
                "evidence": lc,
                "tags": [concept.lower()],
            },
            phase_id="2h", finding_type="spectroscopy_lifecycle", category=cat,
        ))

    return findings


def _resolve_openalex_node_label(
    node_id: str,
    articles: Optional[List[dict]] = None,
) -> str:
    """Resolve an OpenAlex work ID or opaque reference label to 'Author (Year) — Title'.

    Delegates to the centralized resolver in src.utils.
    """
    from src.utils import resolve_openalex_label
    return resolve_openalex_label(node_id, articles)


# Module-level cache for resolved labels (populated once per run)
_resolved_node_labels: Dict[str, str] = {}


def _resolve_node_with_cache(node_id: str, articles: Optional[List[dict]] = None) -> str:
    """Resolve node label with caching to avoid repeated lookups."""
    from src.utils import resolve_openalex_label_cached
    resolved = resolve_openalex_label_cached(node_id, articles)
    _resolved_node_labels[node_id] = resolved
    return resolved


def _collect_from_citespace(path: Optional[Path] = None, articles: Optional[List[dict]] = None) -> List[dict]:
    """Phase 2i: bursts, pivots, sigma from CiteSpace analysis."""
    findings = []
    p = path or (CITESPACE_DIR / "citespace_data.json")
    data = load_json(p)
    if not data:
        return findings

    # Burst detection
    bursts = data.get("burst_detection", {})
    burst_items = bursts.get("bursts", []) if isinstance(bursts, dict) else []
    for b in burst_items[:15]:
        keyword = b.get("keyword", "") or b.get("term", "") or b.get("item", "")
        strength = b.get("strength", 0) or b.get("burst_strength", 0)
        start = b.get("start", "") or b.get("burst_start", "")
        end = b.get("end", "") or b.get("burst_end", "")
        if not keyword:
            continue
        findings.append(normalize_finding(
            {
                "title": f"Keyword burst: '{keyword}' {start}-{end} (strength {strength:.1f})",
                "description": f"Keyword experienced citation/usage burst",
                "evidence": {"keyword": keyword, "strength": strength, "start": start, "end": end},
                "tags": [keyword.lower()],
            },
            phase_id="2i", finding_type="burst_keyword", category="emergence",
        ))

    # Pivot nodes
    pivots = data.get("pivot_nodes", [])
    for pv in pivots[:10]:
        node_raw = pv.get("node", "") or pv.get("label", "") or pv.get("id", "")
        if not node_raw:
            continue
        node_label = _resolve_node_with_cache(node_raw, articles)
        findings.append(normalize_finding(
            {
                "title": f"Pivot node: {node_label} (betweenness={pv.get('betweenness', 0):.3f})",
                "description": f"Node connecting different research clusters",
                "evidence": {**pv, "resolved_label": node_label},
                "tags": _extract_tags_from_text(node_label),
            },
            phase_id="2i", finding_type="pivot_node", category="bridge",
        ))

    # Sigma rankings
    sigmas = data.get("sigma_rankings", [])
    for sg in sigmas[:10]:
        node_raw = sg.get("node", "") or sg.get("label", "")
        sigma = sg.get("sigma", 0)
        if not node_raw or sigma < 1.0:
            continue
        node_label = _resolve_node_with_cache(node_raw, articles)
        findings.append(normalize_finding(
            {
                "title": f"Sigma node: {node_label} (σ={sigma:.2f})",
                "description": f"High sigma = high novelty × centrality",
                "evidence": {**sg, "resolved_label": node_label},
                "tags": _extract_tags_from_text(node_label),
            },
            phase_id="2i", finding_type="sigma_node", category="emergence" if sigma > 2 else "trend",
        ))

    return findings


def _collect_from_leiden(path: Optional[Path] = None) -> List[dict]:
    """Phase 2j: MNCS outliers, biases from Leiden indicators."""
    findings = []
    p = path or (LEIDEN_DIR / "leiden_report.json")
    data = load_json(p)
    if not data:
        return findings

    # MNCS summary
    mncs = data.get("mncs", {})
    mean_mncs = mncs.get("mean", 0)
    n_above = mncs.get("n_above_1", 0)
    n_total = mncs.get("n_total", 0)
    if n_total > 0:
        findings.append(normalize_finding(
            {
                "title": f"Leiden MNCS: mean={mean_mncs:.2f}, {n_above}/{n_total} above world average",
                "description": f"Mean Normalized Citation Score indicates corpus citation impact relative to field",
                "evidence": {"mean_mncs": mean_mncs, "n_above_1": n_above, "n_total": n_total},
                "tags": ["mncs", "leiden", "citation impact", "normalized"],
            },
            phase_id="2j", finding_type="leiden_outlier", category="trend",
        ))

    # MNCS by field — outlier fields
    by_field = mncs.get("by_field", {})
    for field_name, field_data in sorted(by_field.items(), key=lambda x: x[1].get("mean_mncs", 0), reverse=True)[:5]:
        fm = field_data.get("mean_mncs", 0)
        if fm > 1.5 or fm < 0.5:
            cat = "anomaly" if fm > 2.0 else ("trend" if fm > 1.0 else "decline")
            findings.append(normalize_finding(
                {
                    "title": f"Leiden field: '{field_name}' MNCS={fm:.2f}",
                    "description": f"Field {'outperforms' if fm > 1 else 'underperforms'} world average",
                    "evidence": {"field": field_name, "mean_mncs": fm, "n_articles": field_data.get("n_articles", 0)},
                    "tags": [field_name.lower(), "leiden", "field impact"],
                },
                phase_id="2j", finding_type="leiden_field_bias", category=cat,
            ))

    # Biases
    biases = data.get("biases", {})
    if biases:
        findings.append(normalize_finding(
            {
                "title": f"Leiden biases detected: {', '.join(list(biases.keys())[:5])}",
                "description": f"Potential biases in citation metrics identified",
                "evidence": biases,
                "tags": ["bias", "leiden", "methodology"],
            },
            phase_id="2j", finding_type="leiden_field_bias", category="anomaly",
        ))

    return findings


def _collect_from_networks(path: Optional[Path] = None) -> List[dict]:
    """Phase 3: comunidades, puentes, Burt structural holes."""
    findings = []

    # Bridge articles
    bridge_path = path or (NETWORKS_DIR / "bridge_articles_report.json")
    bridge_data = load_json(bridge_path)
    if bridge_data:
        bridges = bridge_data if isinstance(bridge_data, list) else bridge_data.get("bridges", [])
        for br in (bridges[:10] if isinstance(bridges, list) else []):
            key = br.get("key", "") or br.get("article", "")
            findings.append(normalize_finding(
                {
                    "title": f"Bridge article: {key}",
                    "description": f"Article connecting different research communities",
                    "evidence": br,
                    "tags": ["bridge", "interdisciplinary"],
                    "related_articles": [key] if key else [],
                },
                phase_id="3", finding_type="bridge_article", category="bridge",
            ))

    # Structural holes
    for net_type in ["cocitation", "bibliographic_coupling", "coupling", "coauthorship", "keyword",
                      "coauthorship_authors", "coauthorship_institutions", "coauthorship_countries"]:
        sh_path = NETWORKS_DIR / f"structural_holes_{net_type}.json"
        sh_data = load_json(sh_path)
        if not sh_data:
            continue
        constraint = sh_data.get("constraint", {}) or sh_data.get("burt_constraint", {})
        if isinstance(constraint, dict):
            # Low constraint = spanning structural holes
            low_constraint = sorted(constraint.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 999)[:5]
            for node, val in low_constraint:
                if isinstance(val, (int, float)) and val < 0.5:
                    findings.append(normalize_finding(
                        {
                            "title": f"Structural hole: '{node}' in {net_type} (constraint={val:.3f})",
                            "description": f"Node spanning structural hole in {net_type} network (Burt)",
                            "evidence": {"node": node, "constraint": val, "network": net_type},
                            "tags": [node.lower(), "structural hole", net_type],
                        },
                        phase_id="3", finding_type="structural_hole", category="bridge",
                    ))

    # Network communities (from GML files — just count if exist)
    for net_type in ["cocitation", "coupling", "coauthorship", "keyword"]:
        gml_files = list(NETWORKS_DIR.glob(f"*{net_type}*.gml"))
        if gml_files:
            findings.append(normalize_finding(
                {
                    "title": f"Network built: {net_type} ({len(gml_files)} graph files)",
                    "description": f"Bibliographic {net_type} network constructed",
                    "evidence": {"network": net_type, "files": [f.name for f in gml_files]},
                    "tags": [net_type, "network"],
                },
                phase_id="3", finding_type="network_community", category="trend",
            ))

    return findings


def _load_bootstrap_ci() -> dict:
    """Carga output/reproducibility/bootstrap_ci.json (Phase 6b) si existe.

    Devuelve {} si Phase 6b no se ha corrido. Los IC95 enriquecen los
    findings de colaboracion (3b) e impacto (6) con intervalos de confianza,
    para que Layer-B pueda reportar cifras como "17.9% [10.7, 25.0]".
    """
    return load_json(OUTPUT_DIR / "reproducibility" / "bootstrap_ci.json") or {}


def _collect_from_thematic(articles: List[dict], path: Optional[Path] = None) -> List[dict]:
    """Phase 3b: cuadrantes tematicos, SCP/MCP."""
    findings = []
    # Thematic analysis doesn't save JSON — extract from articles
    # Check for thematic quadrant data
    keyword_counts = Counter()
    for a in articles:
        kw = a.get("manual_tags", "") or a.get("author_keywords", "")
        if isinstance(kw, str):
            for k in kw.split(";"):
                k = k.strip().lower()
                if k and len(k) > 2:
                    keyword_counts[k] += 1

    if keyword_counts:
        top_kw = keyword_counts.most_common(10)
        findings.append(normalize_finding(
            {
                "title": f"Top keywords: {', '.join(k for k, _ in top_kw[:5])}",
                "description": f"Most frequent author keywords across corpus",
                "evidence": {"top_keywords": [{"keyword": k, "count": c} for k, c in top_kw]},
                "tags": [k for k, _ in top_kw[:5]],
            },
            phase_id="3b", finding_type="thematic_quadrant", category="trend",
        ))

    # SCP/MCP patterns — usa la MISMA logica canonica de Phase 3b
    # (compute_scp_mcp: SCP/MCP por pais de los autores). El bug previo
    # leia `affiliations` como string y saltaba los ~112 articulos donde
    # es lista -> reportaba SCP=14/MCP=0 (falso 100% single-institution).
    try:
        from src.strategic_thematic_analysis import compute_scp_mcp
        summary = compute_scp_mcp(articles).get("summary", {})
    except Exception as e:  # pragma: no cover - defensivo
        logger.warning(f"SCP/MCP: compute_scp_mcp fallo ({e}); finding omitido")
        summary = {}

    classified = summary.get("classified", 0)
    if classified > 0:
        scp_count = summary.get("scp", 0)
        mcp_count = summary.get("mcp", 0)
        mcp_pct = summary.get("mcp_ratio", 0) * 100
        evidence = {
            "scp": scp_count,
            "mcp": mcp_count,
            "mcp_pct": round(mcp_pct, 1),
            "classified": classified,
            "unknown_country": summary.get("unknown_country", 0),
            "corpus_total": summary.get("total_articles", len(articles)),
        }
        # IC95 bootstrap (Phase 6b) si esta disponible
        ci = _load_bootstrap_ci().get("mcp_rate", {})
        if ci:
            evidence["mcp_pct_ci95"] = [
                round(ci.get("ci_lo", 0) * 100, 1),
                round(ci.get("ci_hi", 0) * 100, 1),
            ]
        findings.append(normalize_finding(
            {
                "title": (
                    f"Collaboration: {mcp_pct:.1f}% multi-country (MCP), "
                    f"{100 - mcp_pct:.1f}% single-country (SCP)"
                ),
                "description": (
                    f"SCP={scp_count}, MCP={mcp_count} of {classified} "
                    f"classifiable articles (effective N; "
                    f"{summary.get('unknown_country', 0)} lack country data)"
                ),
                "evidence": evidence,
                "tags": ["collaboration", "scp", "mcp", "international"],
            },
            phase_id="3b", finding_type="scp_mcp_pattern", category="trend",
        ))

    return findings


def _collect_from_bib_alt_tri(path: Optional[Path] = None) -> List[dict]:
    """Phase 5c: discrepancias entre bibliometria y altmetrics."""
    findings = []
    p = path or (BIB_ALT_TRI_DIR / "triangulation_report.json")
    data = load_json(p)
    if not data:
        return findings

    # Correlation
    corr = data.get("correlation", {})
    spearman = corr.get("spearman", {})
    r_val = spearman.get("r", 0)
    p_val = spearman.get("p_value", 1)
    if r_val != 0:
        findings.append(normalize_finding(
            {
                "title": f"Bib-Alt correlation: Spearman r={r_val:.3f} (p={p_val:.4f})",
                "description": f"Correlation between bibliometric coupling and altmetric attention",
                "evidence": {"spearman_r": r_val, "p_value": p_val},
                "tags": ["altmetrics", "correlation", "triangulation"],
            },
            phase_id="5c", finding_type="citation_class", category="trend",
        ))

    # Discrepancies
    disc = data.get("discrepancies", {})
    high_low = disc.get("high_coupling_low_attention", [])
    low_high = disc.get("low_coupling_high_attention", [])
    if high_low:
        findings.append(normalize_finding(
            {
                "title": f"{len(high_low)} articles: high bibliometric coupling, low altmetric attention",
                "description": "Technically important but publicly underappreciated works",
                "evidence": {"articles": high_low[:10]},
                "tags": ["discrepancy", "underappreciated", "altmetrics"],
                "related_articles": [a.get("key", "") for a in high_low[:10] if isinstance(a, dict)],
            },
            phase_id="5c", finding_type="citation_class", category="anomaly",
        ))
    if low_high:
        findings.append(normalize_finding(
            {
                "title": f"{len(low_high)} articles: low coupling, high altmetric attention",
                "description": "Publicly visible but less integrated into intellectual structure",
                "evidence": {"articles": low_high[:10]},
                "tags": ["discrepancy", "overexposed", "altmetrics"],
                "related_articles": [a.get("key", "") for a in low_high[:10] if isinstance(a, dict)],
            },
            phase_id="5c", finding_type="citation_class", category="anomaly",
        ))

    return findings


def _collect_from_impact_evolution(path: Optional[Path] = None) -> List[dict]:
    """Phase 6: FWCI, MNCS, Price index, sleeping beauties, CSS, APC.

    Lee impact_evolution_data.json con sus claves REALES (fwci_mean,
    price_index, beauty_coefficient.top_sleeping_beauties, css_classification,
    apc_impact) y enriquece con los IC95 de Phase 6b (bootstrap_ci.json).
    El collector previo usaba claves inexistentes (fwci.get("mean") en vez
    de "fwci_mean", beauty.get("sleeping_beauties") en vez de
    "top_sleeping_beauties", etc.) y devolvia 0 findings de forma silenciosa
    -> §7 "Indicadores de impacto" se redactaba sin datos y el LLM
    inventaba "no impact indicators could be computed".
    """
    findings = []
    p = path or (IMPACT_EVOLUTION_DIR / "impact_evolution_data.json")
    data = load_json(p) or {}
    boot = _load_bootstrap_ci()
    if not data and not boot:
        return findings

    # --- FWCI corpus mean ---
    fwci = data.get("fwci", {})
    fwci_mean = fwci.get("fwci_mean", 0)
    if fwci_mean:
        n_fwci = fwci.get("n_articles_with_fwci", 0)
        evidence = {
            "fwci_mean": fwci_mean,
            "fwci_median": fwci.get("fwci_median", 0),
            "pct_above_world_avg": fwci.get("pct_above_1", 0),
            "effective_n": n_fwci,
        }
        bf = boot.get("fwci", {}).get("FWCI_mean", {})
        if bf:
            evidence["fwci_mean_ci95"] = [
                round(bf.get("ci_lo", 0), 2), round(bf.get("ci_hi", 0), 2),
            ]
        findings.append(normalize_finding(
            {
                "title": f"FWCI corpus mean: {fwci_mean:.2f} (N={n_fwci})",
                "description": (
                    f"Field-Weighted Citation Impact "
                    f"{'above' if fwci_mean > 1 else 'below'} world average; "
                    f"median {fwci.get('fwci_median', 0):.2f}, "
                    f"{fwci.get('pct_above_1', 0):.1f}% of articles above world average"
                ),
                "evidence": evidence,
                "tags": ["fwci", "impact", "normalized", "citation"],
            },
            phase_id="6", finding_type="fwci_outlier", category="trend",
        ))

    # --- PP(top 10%) + MNCS bootstrap cross-check (Phase 6b) ---
    # El MNCS de aqui (~0.99, N=121) es un RE-ESTIMADO bootstrap; NO es el
    # MNCS Leiden primario (~1.65, N=76) que reporta la seccion de estructura
    # intelectual. Se etiqueta explicitamente como cross-check para que
    # Layer-B no lo presente como una segunda cifra MNCS contradictoria.
    mncs = boot.get("mncs_top10", {})
    if mncs:
        mncs_mean = mncs.get("MNCS_mean", {})
        pp10 = mncs.get("PP_top10_field", {})
        findings.append(normalize_finding(
            {
                "title": (
                    f"PP(top 10%): {pp10.get('point', 0) * 100:.1f}% "
                    f"({pp10.get('n_top10', 0)} articles in the field's top decile)"
                ),
                "description": (
                    f"Proportion of the corpus among the most-cited 10% of their "
                    f"field. The accompanying value is a BOOTSTRAP CROSS-CHECK of "
                    f"MNCS ({mncs_mean.get('point', 0):.2f}, N="
                    f"{mncs_mean.get('effective_n', 0)}): a re-estimate over a "
                    f"larger sample than, and not a replacement for, the primary "
                    f"Leiden MNCS reported in the intellectual-structure section."
                ),
                "evidence": {
                    "pp_top10": pp10.get("point", 0),
                    "pp_top10_ci95": [pp10.get("ci_lo", 0), pp10.get("ci_hi", 0)],
                    "n_top10": pp10.get("n_top10", 0),
                    "mncs_bootstrap_crosscheck": mncs_mean.get("point", 0),
                    "mncs_crosscheck_ci95": [mncs_mean.get("ci_lo", 0), mncs_mean.get("ci_hi", 0)],
                    "mncs_crosscheck_n": mncs_mean.get("effective_n", 0),
                },
                "tags": ["pp-top10", "mncs-crosscheck", "impact", "normalized", "leiden"],
            },
            phase_id="6", finding_type="fwci_outlier", category="trend",
        ))

    # --- Price index (envejecimiento de la literatura citada) ---
    price = data.get("price_index", {})
    if price.get("price_index_median"):
        findings.append(normalize_finding(
            {
                "title": f"Price Index median: {price['price_index_median']:.1f}%",
                "description": (
                    f"{price['price_index_median']:.1f}% of cited references are "
                    f"<=5 years old (N={price.get('n_articles', 0)}); median "
                    f"reference age {price.get('median_ref_age_overall', 0):.1f} years"
                ),
                "evidence": price,
                "tags": ["price index", "reference age", "literature aging"],
            },
            phase_id="6", finding_type="halflife_indicator", category="trend",
        ))

    # --- Sleeping beauties ---
    beauty = data.get("beauty_coefficient", {})
    for sb in beauty.get("top_sleeping_beauties", [])[:5]:
        coeff = sb.get("beauty_coefficient", 0)
        key = sb.get("key", "")
        if coeff <= 0:
            continue
        findings.append(normalize_finding(
            {
                "title": f"Sleeping beauty: {key} (B={coeff:.2f})",
                "description": (
                    f"Delayed-recognition pattern: peak {sb.get('peak_year', '?')}, "
                    f"{sb.get('sleeping_years', 0)} dormant years, "
                    f"{sb.get('cited_by_count', 0)} total citations"
                ),
                "evidence": sb,
                "tags": ["sleeping beauty", "delayed recognition", "beauty coefficient"],
                "related_articles": [key] if key else [],
            },
            phase_id="6", finding_type="sleeping_beauty", category="sleeping_beauty",
        ))

    # --- CSS classification (trayectorias de citacion) ---
    css = data.get("css_classification", {})
    dist = css.get("class_distribution", {})
    if dist:
        outstanding = css.get("outstanding_articles", [])
        findings.append(normalize_finding(
            {
                "title": (
                    "CSS citation trajectories: "
                    + ", ".join(f"{n} {cls.lower()}" for cls, n in dist.items())
                ),
                "description": (
                    f"Citation Success Symbol classification of "
                    f"{css.get('n_articles', 0)} articles into trajectory classes"
                ),
                "evidence": {"class_distribution": dist, "outstanding_articles": outstanding},
                "tags": ["css", "citation trajectory", "classification"],
                "related_articles": [a.get("key", "") for a in outstanding if a.get("key")],
            },
            phase_id="6", finding_type="css_classification", category="trend",
        ))

    # --- APC impact (premium de pago por publicar) ---
    apc = data.get("apc_impact", {})
    if apc.get("n_apc"):
        evidence = dict(apc)
        adiff = boot.get("apc_difference", {})
        if adiff:
            dm = adiff.get("diff_mean", {})
            evidence["bootstrap_diff_mean"] = dm.get("point", 0)
            evidence["bootstrap_diff_ci95"] = [dm.get("ci_lo", 0), dm.get("ci_hi", 0)]
            evidence["mann_whitney_p"] = adiff.get("mann_whitney_p_two_sided")
        findings.append(normalize_finding(
            {
                "title": (
                    f"APC-paid articles: {apc['apc_mean_citations']:.2f} mean citations "
                    f"vs {apc.get('non_apc_mean_citations', 0):.2f} (no APC)"
                ),
                "description": (
                    f"{apc['n_apc']} APC-paid vs {apc.get('n_non_apc', 0)} non-APC; "
                    f"mean APC fee ${apc.get('apc_mean_usd', 0):.0f}. "
                    + (
                        f"Bootstrap: the citation gap is NOT statistically "
                        f"distinguishable from zero (Mann-Whitney p="
                        f"{adiff.get('mann_whitney_p_two_sided', 0):.3f}, IC95 "
                        f"crosses 0) — report as exploratory, not as a real premium."
                        if adiff else ""
                    )
                ),
                "evidence": evidence,
                "tags": ["apc", "open access", "citation impact", "exploratory"],
            },
            phase_id="6", finding_type="apc_pattern", category="trend",
        ))

    # --- Concept lifecycle (fases de desarrollo de conceptos) ---
    concept_evo = data.get("concept_evolution", {})
    lifecycles = concept_evo.get("lifecycles", [])
    if lifecycles:
        phase_counts = Counter(lc.get("phase", "unknown") for lc in lifecycles)
        top_by_phase: Dict[str, List[str]] = {}
        for lc in lifecycles:
            top_by_phase.setdefault(lc.get("phase", "unknown"), []).append(
                lc.get("concept", "")
            )
        findings.append(normalize_finding(
            {
                "title": (
                    "Concept lifecycle phases: "
                    + ", ".join(f"{n} {ph}" for ph, n in phase_counts.most_common())
                ),
                "description": (
                    f"Developmental-phase classification of {len(lifecycles)} top "
                    f"concepts ({concept_evo.get('n_concepts_total', 0)} total). "
                    "Concepts are predominantly foundational or active — not declining."
                ),
                "evidence": {
                    "phase_counts": dict(phase_counts),
                    "concepts_by_phase": {ph: cs[:8] for ph, cs in top_by_phase.items()},
                },
                "tags": ["concept lifecycle", "concept evolution", "temporal"],
            },
            phase_id="6", finding_type="concept_evolution", category="trend",
        ))

    return findings


def _collect_from_population(path: Optional[Path] = None) -> List[dict]:
    """Phase 7: patrones de poblacion."""
    findings = []
    p = path or (POPULATION_ANALYSIS_DIR / "population_analysis_data.json")
    data = load_json(p)
    if not data:
        return findings

    stats = data.get("enrichment_stats", {})
    pop_dist = stats.get("population_categories", {}) or data.get("population_distribution", {})
    if pop_dist:
        top_pops = sorted(pop_dist.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, reverse=True)[:5]
        findings.append(normalize_finding(
            {
                "title": f"Population: top categories — {', '.join(f'{k}({v})' for k, v in top_pops[:3])}",
                "description": f"Most studied population categories in the corpus",
                "evidence": {"population_distribution": dict(top_pops)},
                "tags": ["population", "demographics"] + [k.lower() for k, _ in top_pops[:3]],
            },
            phase_id="7", finding_type="population_pattern", category="trend",
        ))

    # Research focus
    focus = stats.get("research_focus", {}) or data.get("research_focus_distribution", {})
    if focus:
        top_focus = sorted(focus.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, reverse=True)[:5]
        findings.append(normalize_finding(
            {
                "title": f"Research focus: {', '.join(f'{k}({v})' for k, v in top_focus[:3])}",
                "description": f"Dominant research focus areas",
                "evidence": {"focus_distribution": dict(top_focus)},
                "tags": ["research focus"] + [k.lower() for k, _ in top_focus[:3]],
            },
            phase_id="7", finding_type="population_pattern", category="trend",
        ))

    # Sample size stats
    sample_stats = data.get("sample_size_stats", {})
    if sample_stats:
        median_n = sample_stats.get("median", 0)
        if median_n > 0:
            findings.append(normalize_finding(
                {
                    "title": f"Median sample size: N={median_n}",
                    "description": f"Typical sample size across studies",
                    "evidence": sample_stats,
                    "tags": ["sample size", "methodology"],
                },
                phase_id="7", finding_type="population_pattern", category="trend",
            ))

    return findings


def _collect_from_llm_triangulation() -> List[dict]:
    """Phase 9: convergence/divergence from LLM triangulation (cross-model validation)."""
    findings: List[dict] = []

    # Find most recent triangulation results
    tri_dir = TRIANGULATION_DIR
    if not tri_dir.exists():
        return findings

    candidates = sorted(tri_dir.glob("triangulation_results_*.json"))
    if not candidates:
        return findings

    data = load_json(candidates[-1])
    if not data:
        return findings

    model_a = data.get("model_a", "model_A")
    model_b = data.get("model_b", "model_B")

    # Process each triangulated phase (e.g., phase_2e, phase_4b)
    for key in data:
        if not key.startswith("phase_"):
            continue
        phase_data = data[key]
        if not isinstance(phase_data, dict):
            continue

        comparison = phase_data.get("comparison", {})
        grounding = phase_data.get("grounding", {})
        matches = comparison.get("greedy_matches", [])

        # Overall convergence finding
        jaccard_names = comparison.get("jaccard_names", 0)
        jaccard_defs = comparison.get("jaccard_definitions", 0)
        n_matched = comparison.get("n_matched", 0)
        n_a = comparison.get("n_themes_a", 0)
        n_b = comparison.get("n_themes_b", 0)
        grounding_a = grounding.get("model_a", 0) if isinstance(grounding, dict) else 0
        grounding_b = grounding.get("model_b", 0) if isinstance(grounding, dict) else 0

        if n_matched > 0:
            findings.append(normalize_finding(
                {
                    "title": (
                        f"LLM triangulation ({key}): {n_matched} convergent themes "
                        f"(Jaccard={jaccard_names:.2f})"
                    ),
                    "description": (
                        f"Cross-model validation between {model_a} ({n_a} themes) and "
                        f"{model_b} ({n_b} themes). Grounding: {grounding_a:.0%}/{grounding_b:.0%}."
                    ),
                    "evidence": {
                        "model_a": model_a,
                        "model_b": model_b,
                        "n_themes_a": n_a,
                        "n_themes_b": n_b,
                        "n_matched": n_matched,
                        "jaccard_names": jaccard_names,
                        "jaccard_definitions": jaccard_defs,
                        "grounding_a": grounding_a,
                        "grounding_b": grounding_b,
                    },
                    "tags": ["triangulation", "convergence", "cross-model", key],
                },
                phase_id="9", finding_type="triangulation_convergence", category="convergence",
            ))

        # Individual high-confidence matches as convergence findings
        for match in matches:
            sim = match.get("similarity_combined", 0)
            if sim < 0.3:
                continue  # Only report meaningful convergences
            theme_a = match.get("theme_a", "")
            theme_b = match.get("theme_b", "")
            findings.append(normalize_finding(
                {
                    "title": (
                        f"Triangulated theme: '{theme_a[:60]}' "
                        f"(cross-model sim={sim:.2f})"
                    ),
                    "description": (
                        f"Convergent theme across {model_a} and {model_b}. "
                        f"Model A: '{theme_a[:80]}', Model B: '{theme_b[:80]}'."
                    ),
                    "evidence": match,
                    "tags": _extract_tags_from_text(f"{theme_a} {theme_b}"),
                },
                phase_id="9", finding_type="triangulation_convergence", category="convergence",
            ))

    # Also load metrics if available
    metrics_path = tri_dir / "triangulation_metrics.json"
    metrics = load_json(metrics_path)
    if metrics:
        for key in metrics:
            if not key.startswith("phase_"):
                continue
            m = metrics[key]
            if not isinstance(m, dict):
                continue
            grounding_a = m.get("grounding_a", 0)
            grounding_b = m.get("grounding_b", 0)
            if grounding_a and grounding_b:
                avg_grounding = (grounding_a + grounding_b) / 2
                if avg_grounding >= 0.9:
                    findings.append(normalize_finding(
                        {
                            "title": (
                                f"High grounding ({key}): "
                                f"{grounding_a:.0%}/{grounding_b:.0%} corpus-verified"
                            ),
                            "description": (
                                f"Both models show high grounding in corpus evidence, "
                                f"indicating reliable thematic extraction."
                            ),
                            "evidence": {
                                "grounding_a": grounding_a,
                                "grounding_b": grounding_b,
                                "avg_grounding": avg_grounding,
                            },
                            "tags": ["grounding", "reliability", "triangulation"],
                        },
                        phase_id="9", finding_type="triangulation_convergence",
                        category="convergence",
                    ))

    return findings


def _collect_from_corpus_metadata(articles: List[dict]) -> List[dict]:
    """Cross-phase: SDG, funding, language, APC, primary_topic, metadata completeness."""
    findings = []
    if not articles:
        return findings

    n = len(articles)

    # --- SDG distribution ---
    sdg_counts = Counter()
    articles_with_sdg = 0
    for a in articles:
        sdgs = a.get("openalex", {}).get("sustainable_development_goals", [])
        if sdgs:
            articles_with_sdg += 1
            for sdg in sdgs:
                name = sdg.get("display_name", "")
                if name:
                    sdg_counts[name] += 1

    if sdg_counts:
        top_sdgs = sdg_counts.most_common(5)
        sdg_pct = round(articles_with_sdg / max(n, 1) * 100, 1)
        findings.append(normalize_finding(
            {
                "title": f"SDGs: {sdg_pct}% mapped, top={top_sdgs[0][0]} ({top_sdgs[0][1]} articles)",
                "description": f"{articles_with_sdg}/{n} articles have SDG mapping",
                "evidence": {"sdg_pct": sdg_pct, "top_sdgs": [{"name": s, "count": c} for s, c in top_sdgs]},
                "tags": ["sdg", "sustainability"] + [s.lower() for s, _ in top_sdgs[:3]],
            },
            phase_id="2a", finding_type="sdg_alignment", category="trend",
        ))

    # --- Funding patterns ---
    funded = 0
    funder_counts = Counter()
    for a in articles:
        funders = a.get("funding", [])
        if funders:
            funded += 1
            for f in funders:
                name = f.get("name", "")
                if name:
                    funder_counts[name] += 1

    if funded > 0:
        funded_pct = round(funded / max(n, 1) * 100, 1)
        top_funders = funder_counts.most_common(5)
        findings.append(normalize_finding(
            {
                "title": f"Funding: {funded_pct}% articles funded, {len(funder_counts)} unique funders",
                "description": f"Top funder: {top_funders[0][0]} ({top_funders[0][1]} articles)" if top_funders else "",
                "evidence": {
                    "funded_pct": funded_pct, "funded_count": funded,
                    "unique_funders": len(funder_counts),
                    "top_funders": [{"name": f, "count": c} for f, c in top_funders],
                },
                "tags": ["funding", "grants"] + [f.lower() for f, _ in top_funders[:2]],
            },
            phase_id="2a", finding_type="funding_pattern", category="trend",
        ))

    # --- Language distribution ---
    lang_counts = Counter()
    for a in articles:
        lang = a.get("language", "")
        if lang and lang not in ("", "nan"):
            lang_counts[lang] += 1

    if lang_counts and len(lang_counts) > 1:
        top_lang = lang_counts.most_common(1)[0]
        top_pct = round(top_lang[1] / max(n, 1) * 100, 1)
        findings.append(normalize_finding(
            {
                "title": f"Language: {len(lang_counts)} languages, {top_lang[0]} dominant ({top_pct}%)",
                "description": f"Publication language distribution across corpus",
                "evidence": {"top_languages": lang_counts.most_common(5), "n_languages": len(lang_counts)},
                "tags": ["language", "diversity", top_lang[0].lower()],
            },
            phase_id="2a", finding_type="language_pattern", category="trend",
        ))

    # --- APC patterns ---
    apc_articles = []
    for a in articles:
        apc = a.get("openalex", {}).get("apc_paid", {}) or {}
        val = apc.get("value_usd", 0) if isinstance(apc, dict) else 0
        if val and val > 0:
            apc_articles.append(val)

    if apc_articles:
        mean_apc = round(sum(apc_articles) / len(apc_articles), 0)
        findings.append(normalize_finding(
            {
                "title": f"APC: {len(apc_articles)} articles paid, mean=${mean_apc:.0f} USD",
                "description": f"Article Processing Charges in corpus",
                "evidence": {
                    "n_apc": len(apc_articles),
                    "mean_usd": mean_apc,
                    "total_usd": round(sum(apc_articles), 0),
                },
                "tags": ["apc", "open access", "cost"],
            },
            phase_id="6", finding_type="apc_pattern", category="trend",
        ))

    # --- Primary topic coverage ---
    with_topic = sum(1 for a in articles if a.get("openalex", {}).get("primary_topic", {}).get("name"))
    domain_counts = Counter()
    for a in articles:
        pt = a.get("openalex", {}).get("primary_topic", {}) or {}
        d = pt.get("domain", "")
        if d:
            domain_counts[d] += 1

    if with_topic > 0 and domain_counts:
        topic_pct = round(with_topic / max(n, 1) * 100, 1)
        top_domain = domain_counts.most_common(1)[0]
        findings.append(normalize_finding(
            {
                "title": f"Research domains: {top_domain[0]} dominant ({top_domain[1]} articles), {topic_pct}% classified",
                "description": f"{len(domain_counts)} domains identified via OpenAlex primary_topic",
                "evidence": {"topic_coverage_pct": topic_pct, "domains": domain_counts.most_common()},
                "tags": ["domain", "classification", top_domain[0].lower()],
            },
            phase_id="2a", finding_type="corpus_profile", category="trend",
        ))

    # --- Metadata completeness ---
    fields_to_check = {
        "abstract": lambda a: bool(a.get("abstract") and a["abstract"] not in ("", "nan")),
        "doi": lambda a: bool(a.get("doi")),
        "affiliations": lambda a: bool(a.get("affiliations") or a.get("affiliations_raw")),
        "funding": lambda a: bool(a.get("funding")),
        "pmid": lambda a: bool(a.get("pmid") and a["pmid"] not in ("", "nan")),
        "openalex_id": lambda a: bool(a.get("openalex", {}).get("openalex_id")),
        "language": lambda a: bool(a.get("language") and a["language"] not in ("", "nan")),
        "issn": lambda a: bool(a.get("issn") and a["issn"] not in ("", "nan")),
    }
    completeness = {}
    for field, checker in fields_to_check.items():
        count = sum(1 for a in articles if checker(a))
        completeness[field] = {"count": count, "pct": round(count / max(n, 1) * 100, 1)}

    avg_completeness = round(
        sum(v["pct"] for v in completeness.values()) / max(len(completeness), 1), 1
    )

    # Find gaps (fields with <50% coverage)
    gaps = {k: v for k, v in completeness.items() if v["pct"] < 50}

    findings.append(normalize_finding(
        {
            "title": f"Metadata completeness: {avg_completeness}% average across {len(fields_to_check)} fields",
            "description": "Gaps (<50%): " + ", ".join(f"{k}({v['pct']}%)" for k, v in gaps.items()) if gaps else "All fields above 50% coverage",
            "evidence": {"completeness": completeness, "avg_pct": avg_completeness, "gaps": list(gaps.keys())},
            "tags": ["metadata", "completeness", "data quality"],
        },
        phase_id="1", finding_type="metadata_completeness",
        category="anomaly" if gaps else "trend",
    ))

    return findings


# ===================================================================
# Helper: tag extraction
# ===================================================================

def _extract_tags_from_text(text: str, max_tags: int = 5) -> List[str]:
    """Extract meaningful tags from text using simple NLP."""
    if not text:
        return []
    # Remove common stop words and extract multi-word terms
    stop = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "shall", "should", "may", "might", "can", "could", "this", "that",
        "these", "those", "it", "its", "not", "no", "so", "as", "if", "than",
        "which", "what", "who", "whom", "how", "where", "when", "why", "all",
        "each", "every", "both", "few", "more", "most", "other", "some", "such",
        "only", "own", "same", "also", "very", "just", "about", "above", "after",
        "between", "into", "through", "during", "before", "under",
    }
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    tags = [w for w in words if w not in stop]
    return list(dict.fromkeys(tags))[:max_tags]  # unique, preserving order


def _collect_from_rdm(path: Optional[Path] = None) -> List[dict]:
    """Phase 10: Research Dynamics Manifold — archetypes, dynamics, 3D patterns."""
    findings = []
    p = path or (RDM_DIR / "rdm_data.json")
    raw = load_json(p)
    if not raw:
        return findings

    from collections import Counter

    # Support both envelope format (v2) and flat list (v1)
    if isinstance(raw, dict) and "articles" in raw:
        data = raw["articles"]
        rdm_meta = raw  # enriched envelope available
    elif isinstance(raw, list):
        data = raw
        rdm_meta = None
    else:
        return findings

    if not data:
        return findings

    n = len(data)

    # --- 1. Archetype distribution (aggregate finding) ---
    arch_counts = Counter(r["archetype"] for r in data)
    dominant_arch = arch_counts.most_common(1)[0] if arch_counts else ("", 0)
    minority_archs = [a for a, c in arch_counts.items() if c <= max(1, n * 0.05)]

    dist_desc = "; ".join(f"{a}: {c} ({c/n*100:.0f}%)" for a, c in arch_counts.most_common())
    findings.append(normalize_finding(
        {
            "title": f"RDM: {len(arch_counts)} archetypes — dominant: {dominant_arch[0]} ({dominant_arch[1]}/{n})",
            "description": (
                f"Research Dynamics Manifold maps {n} articles into 8 archetypes "
                f"via Emergence x Impact x Connectivity axes. "
                f"Distribution: {dist_desc}"
            ),
            "evidence": {
                "n_articles": n,
                "archetype_distribution": dict(arch_counts),
                "dominant_archetype": dominant_arch[0],
                "minority_archetypes": minority_archs,
            },
            "tags": ["rdm", "archetype", "dynamics", "emergence", "impact"],
        },
        phase_id="10", finding_type="rdm_archetype", category="trend",
    ))

    # --- 2. Paradigm Shifters (highest value articles) ---
    shifters = [r for r in data if r["archetype"] == "Paradigm Shifters"]
    if shifters:
        top_shifters = sorted(shifters, key=lambda r: r["RDM"], reverse=True)[:5]
        for r in top_shifters:
            findings.append(normalize_finding(
                {
                    "title": f"Paradigm Shifter: {r['title'][:60]} (RDM={r['RDM']:.3f})",
                    "description": (
                        f"High emergence (E={r['E']:.2f}), high impact (I={r['I']:.2f}), "
                        f"high connectivity (S={r['S']:.2f}). "
                        f"Year {r['year']}, {r['cited_by_count']} citations."
                    ),
                    "evidence": r,
                    "tags": ["paradigm shifter", "high impact", "emergence", "connected"],
                    "related_articles": [r["key"]],
                },
                phase_id="10", finding_type="rdm_paradigm_shifter", category="emergence",
            ))

    # --- 3. Emerging Bridges (future potential) ---
    bridges = [r for r in data if r["archetype"] == "Emerging Bridges"]
    if bridges:
        top_bridges = sorted(bridges, key=lambda r: r["RDM"], reverse=True)[:3]
        for r in top_bridges:
            findings.append(normalize_finding(
                {
                    "title": f"Emerging Bridge: {r['title'][:60]}",
                    "description": (
                        f"Novel and well-connected but not yet high-impact. "
                        f"E={r['E']:.2f}, S={r['S']:.2f}, I={r['I']:.2f}. "
                        f"Potential future high-impact article."
                    ),
                    "evidence": r,
                    "tags": ["emerging", "bridge", "potential", "connected"],
                    "related_articles": [r["key"]],
                },
                phase_id="10", finding_type="rdm_archetype", category="emergence",
            ))

    # --- 4. Isolated Seeds (innovation niches) ---
    seeds = [r for r in data if r["archetype"] == "Isolated Seeds"]
    if len(seeds) >= 3:
        findings.append(normalize_finding(
            {
                "title": f"RDM: {len(seeds)} Isolated Seeds — niche innovations not yet integrated",
                "description": (
                    f"{len(seeds)} articles show high emergence but low impact and connectivity. "
                    f"These represent early-stage or niche innovations that may indicate "
                    f"underexplored research directions."
                ),
                "evidence": {
                    "count": len(seeds),
                    "sample_titles": [r["title"][:80] for r in seeds[:5]],
                    "mean_E": round(sum(r["E"] for r in seeds) / len(seeds), 3),
                },
                "tags": ["isolated", "niche", "innovation", "underexplored"],
                "related_articles": [r["key"] for r in seeds[:10]],
            },
            phase_id="10", finding_type="rdm_archetype", category="gap",
        ))

    # --- 5. Silent Connectors (undervalued methodological bridges) ---
    connectors = [r for r in data if r["archetype"] == "Silent Connectors"]
    if connectors:
        top_conn = sorted(connectors, key=lambda r: r["S"], reverse=True)[:3]
        for r in top_conn:
            findings.append(normalize_finding(
                {
                    "title": f"Silent Connector: {r['title'][:60]}",
                    "description": (
                        f"Structurally important (S={r['S']:.2f}) but low citation impact "
                        f"(I={r['I']:.2f}) and low novelty (E={r['E']:.2f}). "
                        f"Likely a methodological or bridging work undervalued by citation metrics."
                    ),
                    "evidence": r,
                    "tags": ["bridge", "methodology", "undervalued", "structural"],
                    "related_articles": [r["key"]],
                },
                phase_id="10", finding_type="rdm_archetype", category="bridge",
            ))

    # --- 6. Axis dominance pattern ---
    axis_counts = Counter(r["dominant_axis"] for r in data)
    dominant_axis = axis_counts.most_common(1)[0] if axis_counts else ("E", 0)
    axis_names = {"E": "Emergence", "I": "Impact", "S": "Connectivity"}
    findings.append(normalize_finding(
        {
            "title": f"RDM axis dominance: {axis_names.get(dominant_axis[0], dominant_axis[0])} "
                     f"({dominant_axis[1]}/{n}, {dominant_axis[1]/n*100:.0f}%)",
            "description": (
                f"The dominant axis across the corpus is {axis_names.get(dominant_axis[0], dominant_axis[0])}. "
                f"Axis distribution: E={axis_counts.get('E', 0)}, "
                f"I={axis_counts.get('I', 0)}, S={axis_counts.get('S', 0)}. "
                f"This reveals the field's primary dynamic character."
            ),
            "evidence": dict(axis_counts),
            "tags": ["rdm", "dynamics", "axis", dominant_axis[0].lower()],
        },
        phase_id="10", finding_type="rdm_axis_pattern", category="trend",
    ))

    # --- 7. Top RDM score articles (overall ranking) ---
    top5 = data[:5]
    if top5:
        findings.append(normalize_finding(
            {
                "title": f"Top RDM articles: {top5[0]['title'][:50]}... (RDM={top5[0]['RDM']:.3f})",
                "description": (
                    f"Top 5 articles by RDM score (multi-dimensional excellence): "
                    + "; ".join(f"{r['title'][:40]}... ({r['RDM']:.3f})" for r in top5)
                ),
                "evidence": {"top_5": top5},
                "tags": ["rdm", "ranking", "excellence", "multidimensional"],
                "related_articles": [r["key"] for r in top5],
            },
            phase_id="10", finding_type="rdm_axis_pattern", category="trend",
        ))

    logger.info(f"  RDM collector: {len(findings)} findings from {n} articles")
    return findings


# ===================================================================
# Layer A — Core Functions
# ===================================================================

def collect_all_findings(articles: List[dict]) -> List[dict]:
    """Collect findings from all phases."""
    _reset_finding_counter()
    all_findings = []

    collectors = [
        ("0b", lambda: _collect_from_screening()),
        ("2a", lambda: _collect_from_descriptive(articles)),
        ("2e", lambda: _collect_from_inductive()),
        ("2f", lambda: _collect_from_supplementary(articles)),
        ("2g", lambda: _collect_from_sota()),
        ("2h", lambda: _collect_from_spectroscopy()),
        ("2i", lambda: _collect_from_citespace(articles=articles)),
        ("2j", lambda: _collect_from_leiden()),
        ("3",  lambda: _collect_from_networks()),
        ("3b", lambda: _collect_from_thematic(articles)),
        ("5c", lambda: _collect_from_bib_alt_tri()),
        ("6",  lambda: _collect_from_impact_evolution()),
        ("7",  lambda: _collect_from_population()),
        ("9",  lambda: _collect_from_llm_triangulation()),
        ("10", lambda: _collect_from_rdm()),
        ("meta", lambda: _collect_from_corpus_metadata(articles)),
    ]

    for phase_id, collector in collectors:
        try:
            phase_findings = collector()
            if phase_findings:
                logger.info(f"  Phase {phase_id}: {len(phase_findings)} findings collected")
                all_findings.extend(phase_findings)
        except Exception as e:
            logger.warning(f"  Phase {phase_id}: collection failed — {e}")

    logger.info(f"Total findings collected: {len(all_findings)}")
    return all_findings


# Pesos por defecto del impact score (gap #3). Justificacion: significancia y
# triangulacion (corroboracion cruzada) pesan igual y dominan; la recencia es
# secundaria (un hallazgo viejo muy corroborado sigue siendo de alto impacto).
# Configurables por --kmap-impact-weights; se renormalizan a suma 1.
DEFAULT_IMPACT_WEIGHTS = {
    "significance": 0.4, "recency": 0.2, "triangulation": 0.4,
}

_CATEGORY_WEIGHT = {
    "emergence": 0.9, "gap": 0.85, "anomaly": 0.8, "bridge": 0.75,
    "sleeping_beauty": 0.9, "convergence": 0.95, "decline": 0.7, "trend": 0.6,
}


def _normalize_impact_weights(weights: Optional[dict]) -> dict:
    """Valida y RENORMALIZA pesos a suma 1. Cualquier entrada invalida
    (None, claves faltantes, no numerico, suma <= 0) -> defaults. Agnostico:
    no depende del dominio de la revision."""
    keys = ("significance", "recency", "triangulation")
    if not isinstance(weights, dict):
        return dict(DEFAULT_IMPACT_WEIGHTS)
    try:
        vals = {k: max(0.0, float(weights[k])) for k in keys}
    except (KeyError, TypeError, ValueError):
        return dict(DEFAULT_IMPACT_WEIGHTS)
    s = sum(vals.values())
    if s <= 0:
        return dict(DEFAULT_IMPACT_WEIGHTS)
    return {k: v / s for k, v in vals.items()}


def _finding_components(f: dict) -> tuple:
    """(significance, recency, triangulation) de un finding — PURO (no muta).
    Misma matematica historica; separado para reusar en la sensibilidad."""
    evidence = f.get("evidence", {})
    ev_richness = min(len(evidence) / 5.0, 1.0)
    cat_w = _CATEGORY_WEIGHT.get(f.get("category", "trend"), 0.5)
    significance = 0.5 * ev_richness + 0.5 * cat_w

    recency = 0.5
    ev_year = (evidence.get("year", 0) or evidence.get("peak_year", 0)
               or evidence.get("last_year", 0))
    if ev_year and isinstance(ev_year, (int, float)):
        recency = min(max((ev_year - 2000) / 25.0, 0.0), 1.0)

    tri_score = f.get("triangulation_score", 0) / 5.0  # normalize to 0-1
    return significance, recency, tri_score


def compute_impact_scores(findings: List[dict],
                          weights: Optional[dict] = None) -> List[dict]:
    """Compute impact score = w_s*significance + w_r*recency + w_t*triangulation.

    `weights` configurable (gap #3); None -> DEFAULT_IMPACT_WEIGHTS (=
    comportamiento historico 0.4/0.2/0.4, sin regresion). Se renormaliza.
    triangulation se rellena luego por detect_triangulation -> re-scoring.
    """
    if not findings:
        return findings
    w = _normalize_impact_weights(weights)
    for f in findings:
        sig, rec, tri = _finding_components(f)
        score = (w["significance"] * sig + w["recency"] * rec
                 + w["triangulation"] * tri)
        f["impact_score"] = round(score, 4)
    return findings


def _impact_weight_sensitivity(findings: List[dict],
                               base_weights: dict) -> dict:
    """Robustez del ranking ante reponderacion (gap #3, verificable).

    Recalcula el ranking bajo una rejilla fija de pesos y reporta correlacion
    de rango (Spearman) y solape Jaccard del top-N vs. los pesos elegidos.
    Determinista y sin dependencias externas."""
    if not findings:
        return {"note": "no findings", "base_weights": base_weights}
    comps = {f["id"]: _finding_components(f) for f in findings}
    ids = list(comps.keys())

    def _order(w: dict):
        return sorted(
            ids,
            key=lambda i: -(w["significance"] * comps[i][0]
                            + w["recency"] * comps[i][1]
                            + w["triangulation"] * comps[i][2]),
        )

    base_order = _order(base_weights)
    base_rank = {i: r for r, i in enumerate(base_order)}
    topn = min(20, len(ids))
    base_top = set(base_order[:topn])

    grid = {
        "equal": {"significance": 1, "recency": 1, "triangulation": 1},
        "significance_heavy": {"significance": 0.6, "recency": 0.2,
                               "triangulation": 0.2},
        "recency_heavy": {"significance": 0.2, "recency": 0.6,
                          "triangulation": 0.2},
        "triangulation_heavy": {"significance": 0.2, "recency": 0.2,
                                "triangulation": 0.6},
    }
    n = len(ids)
    perts = []
    for name, raw in grid.items():
        w = _normalize_impact_weights(raw)
        order = _order(w)
        rank = {i: r for r, i in enumerate(order)}
        d2 = sum((base_rank[i] - rank[i]) ** 2 for i in ids)
        rho = 1.0 if n < 2 else 1.0 - (6.0 * d2) / (n * (n * n - 1))
        top = set(order[:topn])
        jac = len(base_top & top) / max(1, len(base_top | top))
        perts.append({
            "name": name, "weights": {k: round(v, 4) for k, v in w.items()},
            "spearman_vs_base": round(rho, 4),
            f"jaccard_top{topn}": round(jac, 4),
        })
    min_rho = min(p["spearman_vs_base"] for p in perts)
    interp = (
        "robusto: el ranking es estable ante reponderacion"
        if min_rho >= 0.8 else
        "moderado: el top depende de los pesos; reportar la sensibilidad"
        if min_rho >= 0.5 else
        "fragil: el ranking es muy sensible a los pesos; justificar la eleccion"
    )
    return {
        "base_weights": {k: round(v, 4) for k, v in base_weights.items()},
        "n_findings": n, "top_n": topn,
        "perturbations": perts, "min_spearman": round(min_rho, 4),
        "interpretation": interp,
    }


def detect_triangulation(findings: List[dict],
                          weights: Optional[dict] = None) -> Tuple[List[dict], dict]:
    """Cross-reference findings from different phases by tag/article overlap.

    Returns (updated_findings, triangulation_matrix).
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        logger.warning("rapidfuzz not available — using basic string matching for triangulation")
        fuzz = None

    n = len(findings)
    matrix = {}  # {(id_a, id_b): similarity_score}

    for i in range(n):
        for j in range(i + 1, n):
            fa, fb = findings[i], findings[j]

            # Skip same phase
            if fa["source_phase"] == fb["source_phase"]:
                continue

            score = 0.0

            # 1. Tag overlap (rapidfuzz > 80 or exact match)
            tags_a = set(fa.get("tags", []))
            tags_b = set(fb.get("tags", []))
            if tags_a and tags_b:
                exact_overlap = tags_a & tags_b
                if exact_overlap:
                    score += len(exact_overlap) * 0.4

                # Fuzzy matching for non-exact
                if fuzz:
                    for ta in tags_a - exact_overlap:
                        for tb in tags_b - exact_overlap:
                            if fuzz.ratio(ta, tb) > 80:
                                score += 0.3

            # 2. Article overlap (shared keys)
            arts_a = set(fa.get("related_articles", []))
            arts_b = set(fb.get("related_articles", []))
            if arts_a and arts_b:
                shared = arts_a & arts_b
                if shared:
                    score += len(shared) * 0.5

            # 3. Type-category coherence bonus
            if fa["category"] == fb["category"] and score > 0:
                score += 0.2

            if score > 0.3:
                matrix[(fa["id"], fb["id"])] = round(score, 3)

    # Update triangulation_score on each finding
    tri_counts = Counter()
    tri_sources = {}
    for (id_a, id_b), sim in matrix.items():
        if sim > 0.3:
            tri_counts[id_a] += 1
            tri_counts[id_b] += 1
            tri_sources.setdefault(id_a, []).append(id_b)
            tri_sources.setdefault(id_b, []).append(id_a)

    # Map IDs to findings for source lookup
    id_to_finding = {f["id"]: f for f in findings}

    for f in findings:
        fid = f["id"]
        f["triangulation_score"] = tri_counts.get(fid, 0)
        # Build triangulation sources as "phase:type" strings
        src_ids = tri_sources.get(fid, [])
        f["triangulation_sources"] = list(set(
            f"{id_to_finding[sid]['source_phase']}:{id_to_finding[sid]['type']}"
            for sid in src_ids if sid in id_to_finding
        ))[:10]
        f["connections"] = src_ids[:20]

    # Recompute impact scores with triangulation
    findings = compute_impact_scores(findings, weights)

    logger.info(
        f"Triangulation: {len(matrix)} cross-phase links found, "
        f"{sum(1 for f in findings if f['triangulation_score'] >= 2)} findings with ≥2 corroborations"
    )

    return findings, matrix


def build_results_skeleton(findings: List[dict]) -> dict:
    """Group findings into standard bibliometric result sections."""
    skeleton = {sec_id: {"title": title, "findings": []} for sec_id, title in RESULTS_SECTIONS.items()}

    # Mapping from finding type → primary section
    type_to_section = {
        "corpus_profile": 1,
        "cagr_trend": 1,
        "halflife_indicator": 1,
        "spectroscopy_seminal": 2,
        "spectroscopy_lifecycle": 2,
        "leiden_outlier": 2,
        "leiden_field_bias": 2,
        "network_community": 3,
        "bridge_article": 3,
        "structural_hole": 3,
        "scp_mcp_pattern": 3,
        "thematic_quadrant": 4,
        "inductive_theme": 4,
        "burst_keyword": 4,
        "pivot_node": 4,
        "sigma_node": 4,
        "research_frontier": 5,
        "concept_evolution": 5,
        "structural_gap": 6,
        "declared_gap": 6,
        "population_pattern": 6,
        "fwci_outlier": 7,
        "sleeping_beauty": 7,
        "css_classification": 7,
        "citation_class": 7,
        "apc_pattern": 7,
        "sdg_alignment": 1,
        "funding_pattern": 1,
        "language_pattern": 1,
        "metadata_completeness": 1,
        "triangulation_convergence": 8,
        # Fase 10 RDM -> seccion 9 (antes sin regla -> default 8 -> §9 vacia
        # aunque el finding source_phase:"10" SI existe en los datos)
        "rdm_archetype": 9,
        "rdm_paradigm_shifter": 9,
        "rdm_axis_pattern": 9,
    }

    # Secondary sections: some finding types feed multiple sections
    type_to_secondary = {
        "burst_keyword": 5,       # Also research front indicator
        "pivot_node": 5,          # Pivot nodes indicate emerging connections
        "sigma_node": 5,          # High sigma = novelty × centrality
        "spectroscopy_lifecycle": 5,  # Lifecycle stages show emerging/declining
        "inductive_theme": 5,     # Emerging themes = emerging fronts
    }

    for f in sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True):
        sec = type_to_section.get(f["type"], 8)
        skeleton[sec]["findings"].append(f["id"])

    # Add secondary section assignments
    for f in sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True):
        sec2 = type_to_secondary.get(f["type"])
        if sec2 and f["id"] not in skeleton[sec2]["findings"]:
            skeleton[sec2]["findings"].append(f["id"])

    # Triangulated findings → section 8
    for f in findings:
        if f.get("triangulation_score", 0) >= 2 and f["id"] not in skeleton[8]["findings"]:
            skeleton[8]["findings"].append(f["id"])

    return skeleton


def build_knowledge_map(articles: List[dict],
                        impact_weights: Optional[dict] = None) -> dict:
    """Orchestrate Layer A: collect → normalize → score → triangulate → skeleton."""
    logger.info("=" * 60)
    logger.info("Knowledge Map — Layer A (algorithmic)")
    logger.info("=" * 60)

    # Pesos de impacto efectivos (renormalizados; default si None/invalido).
    eff_weights = _normalize_impact_weights(impact_weights)
    logger.info(f"Impact weights: {eff_weights}")

    # 1. Collect
    findings = collect_all_findings(articles)
    if not findings:
        logger.warning("No findings collected — skipping Knowledge Map")
        return {"findings": [], "skeleton": {}, "matrix": {}, "stats": {}}

    # 2. Initial scoring (pesos configurables; default 0.4/0.2/0.4)
    findings = compute_impact_scores(findings, eff_weights)

    # 3. Triangulation (re-scoring usa los mismos pesos)
    findings, matrix = detect_triangulation(findings, eff_weights)

    # 4. Skeleton
    skeleton = build_results_skeleton(findings)

    # 5. Stats
    phase_counts = Counter(f["source_phase"] for f in findings)
    type_counts = Counter(f["type"] for f in findings)
    cat_counts = Counter(f["category"] for f in findings)
    tri_findings = [f for f in findings if f.get("triangulation_score", 0) >= 2]

    stats = {
        "total_findings": len(findings),
        "by_phase": dict(phase_counts),
        "by_type": dict(type_counts),
        "by_category": dict(cat_counts),
        "triangulated_findings": len(tri_findings),
        "cross_phase_links": len(matrix),
        "impact_weights": eff_weights,
        # L3#3: metodo REAL de triangulacion (lexico, NO embeddings) ->
        # provenance deja de registrar null y refleja la verdad.
        "triangulation_method": {
            "method": "lexical_overlap",
            "components": ["tag_overlap", "article_overlap", "title_fuzzy"],
            "fuzzy_lib": "rapidfuzz",
            "link_threshold": 0.3,
            "semantic_backend": None,
        },
        "timestamp": datetime.now().isoformat(),
    }

    result = {
        "findings": findings,
        "skeleton": skeleton,
        "matrix": {f"{k[0]}-{k[1]}": v for k, v in matrix.items()},
        "stats": stats,
    }

    # Save Layer A output
    KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
    save_json(result, KNOWLEDGE_MAP_DIR / "knowledge_map_data.json")
    # Sensibilidad del ranking a los pesos (gap #3, verificable).
    save_json(
        _impact_weight_sensitivity(findings, eff_weights),
        KNOWLEDGE_MAP_DIR / "impact_weight_sensitivity.json",
    )
    logger.info(
        f"Knowledge Map Layer A: {len(findings)} findings, "
        f"{len(tri_findings)} triangulated, {len(matrix)} cross-links"
    )

    return result


# ===================================================================
# Layer B — LLM Synthesis
# ===================================================================

def _get_kmap_llm_client(provider: str = "auto", model: Optional[str] = None):
    """Get LLM client with auto-detect and reasoning-model defaults.

    Returns (client, resolved_model).
    """
    try:
        from src.llm_client import LLMClient
    except ImportError:
        logger.warning("LLM client not available")
        return None, None

    import os

    # Auto-detect provider
    if provider == "auto" or provider is None:
        if os.getenv("DEEPSEEK_API_KEY"):
            provider = "deepseek"
        elif os.getenv("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("KIMI_API_KEY"):
            provider = "kimi"
        elif os.getenv("ZAI_API_KEY"):
            provider = "zai"
        else:
            logger.warning("No LLM API key found for Knowledge Map Layer B")
            return None, None

    # Default to reasoning models
    if not model:
        _reasoner_defaults = {
            "deepseek": "deepseek-reasoner",
            "openai": "o3-mini",
            "openrouter": "deepseek/deepseek-reasoner",
            "anthropic": "claude-sonnet-4-20250514",
            "kimi": "kimi-k2-thinking",
            "zai": "glm-z1",
        }
        model = _reasoner_defaults.get(provider, "deepseek-reasoner")

    try:
        client = LLMClient(provider=provider)
        if not client.client:
            logger.warning(f"LLM client could not initialize for provider={provider}")
            return None, None
        return client, model
    except Exception as e:
        logger.warning(f"LLM client init failed: {e}")
        return None, None


# ---------------------------------------------------------------------------
# Kimi Formula Tools — web search integration for enhanced synthesis
# ---------------------------------------------------------------------------

class KimiFormulaTools:
    """Kimi Formula tools client for web search and date queries.

    Uses Kimi's Formula API to provide the LLM with web search capabilities
    during Knowledge Map synthesis, allowing it to verify findings against
    current literature and enrich academic drafts.
    """

    FORMULA_URIS = [
        "moonshot/web-search:latest",
        "moonshot/date:latest",
    ]

    def __init__(self, api_key: str, base_url: str = "https://api.moonshot.ai/v1"):
        self._tools: List[dict] = []
        self._tool_to_uri: Dict[str, str] = {}
        self._http = None

        try:
            import httpx
            self._http = httpx.Client(
                base_url=base_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30.0,
            )
            self._load_tools()
        except ImportError:
            logger.warning("httpx not installed — Kimi Formula tools unavailable (pip install httpx)")
        except Exception as e:
            logger.warning(f"Kimi Formula tools init failed: {e}")

    def _load_tools(self):
        """Load tool definitions from Kimi Formula API."""
        if not self._http:
            return
        for uri in self.FORMULA_URIS:
            try:
                resp = self._http.get(f"/formulas/{uri}/tools")
                resp.raise_for_status()
                tools = resp.json().get("tools", [])
                for tool in tools:
                    func = tool.get("function", {})
                    name = func.get("name", "")
                    if name:
                        self._tool_to_uri[name] = uri
                        self._tools.append(tool)
                        logger.debug(f"  Kimi Formula tool loaded: {name} from {uri}")
            except Exception as e:
                logger.debug(f"  Could not load Formula {uri}: {e}")
        if self._tools:
            logger.info(f"Kimi Formula: {len(self._tools)} tools loaded")

    @property
    def tools(self) -> List[dict]:
        return self._tools

    @property
    def available(self) -> bool:
        return bool(self._tools and self._http)

    def execute(self, function_name: str, arguments: dict) -> str:
        """Execute a Formula tool call and return the result."""
        if not self._http:
            return "Error: httpx client not available"
        uri = self._tool_to_uri.get(function_name)
        if not uri:
            return f"Error: unknown tool {function_name}"
        try:
            resp = self._http.post(
                f"/formulas/{uri}/fibers",
                json={"name": function_name, "arguments": json.dumps(arguments)},
            )
            resp.raise_for_status()
            fiber = resp.json()

            if fiber.get("status") == "succeeded":
                return fiber.get("context", {}).get("output") or \
                       fiber.get("context", {}).get("encrypted_output") or ""

            err = fiber.get("error") or fiber.get("context", {}).get("error", "Unknown error")
            return f"Error: {err}"
        except Exception as e:
            logger.warning(f"Kimi Formula call failed ({function_name}): {e}")
            return f"Error: {e}"

    def close(self):
        if self._http:
            self._http.close()
            self._http = None


def _get_kimi_formula_tools(provider: str) -> Optional[KimiFormulaTools]:
    """Get Kimi Formula tools if provider is kimi and API key is available."""
    if provider != "kimi":
        return None
    import os
    key = os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY")
    if not key:
        return None
    tools = KimiFormulaTools(api_key=key)
    return tools if tools.available else None


def _verify_kmap_hallucinations(
    text: str,
    findings: List[dict],
    bib_entries: Optional[Dict[str, dict]] = None,
    context_label: str = "output",
    canonical_n: Optional[int] = None,
) -> dict:
    """Anti-hallucination verification for Knowledge Map LLM outputs.

    Checks:
    1. Finding ID grounding — all [Fxxx] references exist in the findings set
    2. Citation grounding — all \\cite{key} references exist in BibTeX entries
    3. Phase grounding — all mentioned phase IDs exist in findings
    4. Fabricated metrics — detects suspicious invented numbers/percentages
       not traceable to known findings

    Returns dict with grounding scores and hallucination flags.
    """
    valid_ids = {f["id"] for f in findings}
    valid_phases = {f["source_phase"] for f in findings}
    known_scores = {f["id"]: f.get("impact_score", 0) for f in findings}
    known_tri = {f["id"]: f.get("triangulation_score", 0) for f in findings}

    result = {
        "context": context_label,
        "finding_ids_referenced": [],
        "finding_ids_hallucinated": [],
        "citations_referenced": [],
        "citations_hallucinated": [],
        "phases_referenced": [],
        "phases_hallucinated": [],
        "fabricated_metrics": [],
        "grounding_score": 0.0,
        "hallucination_flags": [],
    }

    # 1. Finding IDs: match [F001], [F012], etc.
    fid_refs = set(re.findall(r'\[?(F\d{3})\]?', text))
    for fid in fid_refs:
        if fid in valid_ids:
            result["finding_ids_referenced"].append(fid)
        else:
            result["finding_ids_hallucinated"].append(fid)
            result["hallucination_flags"].append(
                f"Hallucinated finding ID: {fid} not in findings set"
            )

    # 2. Citations: match \cite{key}
    if bib_entries is not None:
        cite_refs = set(re.findall(r'\\cite\{([^}]+)\}', text))
        for cite_key in cite_refs:
            # Handle multi-cite: \cite{key1, key2}
            for k in cite_key.split(","):
                k = k.strip()
                if not k:
                    continue
                if k in bib_entries:
                    result["citations_referenced"].append(k)
                else:
                    result["citations_hallucinated"].append(k)
                    result["hallucination_flags"].append(
                        f"Hallucinated citation: \\cite{{{k}}} not in BibTeX"
                    )

    # 3. Phases: match "Phase X" or "phase X" patterns
    phase_refs = set(re.findall(r'[Pp]hase\s+(\d+[a-z]?)', text))
    for p in phase_refs:
        if p in valid_phases:
            result["phases_referenced"].append(p)
        else:
            result["phases_hallucinated"].append(p)
            result["hallucination_flags"].append(
                f"Hallucinated phase reference: Phase {p} not in findings"
            )

    # 4. Fabricated metrics: detect specific numeric claims like "87.3%", "r=0.92"
    # that don't correspond to known impact scores
    known_values = set()
    for f in findings:
        imp = f.get("impact_score", 0)
        known_values.add(round(imp, 2))
        known_values.add(round(imp * 100, 1))
        known_values.add(int(imp * 100))
        tri = f.get("triangulation_score", 0)
        known_values.add(tri)
    # Add corpus-level stats
    if findings:
        known_values.add(len(findings))
        known_values.add(len(valid_phases))

    suspicious_patterns = re.findall(
        r'(?:r\s*=\s*|correlation\s+of\s+|r²\s*=\s*)(0\.\d{2,})', text, re.IGNORECASE
    )
    for val in suspicious_patterns:
        v = float(val)
        if v not in known_values and abs(v) > 0:
            result["fabricated_metrics"].append(f"Suspicious correlation: {val}")
            result["hallucination_flags"].append(
                f"Potentially fabricated metric: {val} (not traceable to findings)"
            )

    # 4b. Fabricated corpus TOTAL — MISMOS patrones inequivocos que el
    # anclaje (_CORPUS_TOTAL_PATTERNS). El texto ya se anclo antes de
    # verificar; esto solo atrapa lo que se escape (defensa en profundidad).
    if canonical_n:
        for rx in _CORPUS_TOTAL_PATTERNS:
            for m in rx.finditer(text):
                stated = int(m.group(2))
                if stated != canonical_n:
                    result["fabricated_metrics"].append(
                        f"corpus total {stated} != canonical {canonical_n}"
                    )
                    result["hallucination_flags"].append(
                        f"Fabricated corpus size: text says {stated}, "
                        f"canonical is {canonical_n}"
                    )

    # Compute grounding score
    total_refs = max(
        len(fid_refs) +
        len(result.get("citations_referenced", []) + result.get("citations_hallucinated", [])) +
        len(phase_refs),
        1,
    )
    grounded_refs = (
        len(result["finding_ids_referenced"]) +
        len(result["citations_referenced"]) +
        len(result["phases_referenced"])
    )
    hallucinated_refs = (
        len(result["finding_ids_hallucinated"]) +
        len(result["citations_hallucinated"]) +
        len(result["phases_hallucinated"]) +
        len(result["fabricated_metrics"])
    )

    result["grounding_score"] = round(
        grounded_refs / total_refs if total_refs > 0 else 1.0, 2
    )
    result["total_hallucination_flags"] = len(result["hallucination_flags"])

    if result["hallucination_flags"]:
        logger.warning(
            f"    Hallucination control ({context_label}): "
            f"grounding={result['grounding_score']:.0%}, "
            f"flags={result['total_hallucination_flags']} "
            f"(IDs: {len(result['finding_ids_hallucinated'])}, "
            f"cites: {len(result['citations_hallucinated'])}, "
            f"phases: {len(result['phases_hallucinated'])}, "
            f"metrics: {len(result['fabricated_metrics'])})"
        )
    else:
        logger.info(
            f"    Hallucination control ({context_label}): "
            f"grounding={result['grounding_score']:.0%}, no flags"
        )

    return result


def synthesize_cross_cutting_themes(
    findings: List[dict],
    matrix: dict,
    provider: str = "auto",
    model: Optional[str] = None,
) -> Optional[dict]:
    """LLM Call 1: identify cross-cutting themes connecting findings from ≥2 phases."""
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    # Build findings summary for prompt
    top_findings = sorted(findings, key=lambda f: f.get("impact_score", 0), reverse=True)[:30]
    findings_text = "\n".join(
        f"- [{f['id']}] (Phase {f['source_phase']}, {f['type']}, {f['category']}): {f['title']}"
        for f in top_findings
    )

    # Triangulated pairs
    tri_pairs = []
    for key_str, sim in sorted(matrix.items(), key=lambda x: x[1], reverse=True)[:20]:
        tri_pairs.append(f"  {key_str}: similarity={sim}")
    tri_text = "\n".join(tri_pairs) if tri_pairs else "No triangulated pairs found."

    prompt = f"""You are an expert bibliometric researcher. Analyze these findings from a systematic bibliometric review and identify cross-cutting themes.

## Findings (ranked by impact score):
{findings_text}

## Cross-phase connections (triangulated):
{tri_text}

## Task:
Identify 3-7 cross-cutting themes that connect findings from at LEAST 2 different phases.
For each theme:
1. Name it concisely
2. List the finding IDs that support it (use ONLY IDs from the list above)
3. Explain why these findings converge
4. Rate the strength of evidence (strong/moderate/suggestive)

Respond ONLY with valid JSON in this format:
{{
  "cross_cutting_themes": [
    {{
      "theme": "Theme name",
      "finding_ids": ["F001", "F012", "F034"],
      "phases_involved": ["2a", "2i", "3"],
      "rationale": "Explanation of convergence...",
      "evidence_strength": "strong|moderate|suggestive"
    }}
  ],
  "meta_observation": "One-paragraph overall observation about the research field"
}}"""

    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(resolved_model, messages, max_tokens=3000, temperature=0.1)
        if not response:
            return None

        # Parse JSON from response
        content = response.content
        # Try to extract JSON from markdown code blocks (greedy to capture full nested JSON)
        json_match = re.search(r'```(?:json)?\s*(\{.*\})\s*```', content, re.DOTALL)
        if json_match:
            content = json_match.group(1)
        else:
            # Fallback: find outermost { ... } in response
            brace_match = re.search(r'(\{.*\})', content, re.DOTALL)
            if brace_match:
                content = brace_match.group(1)

        result = json.loads(content)

        # --- Hallucination control ---
        valid_ids = {f["id"] for f in findings}
        valid_phases = {f["source_phase"] for f in findings}
        hallucination_flags = []
        total_ids_before = 0
        total_ids_after = 0

        for theme in result.get("cross_cutting_themes", []):
            ids_before = theme.get("finding_ids", [])
            total_ids_before += len(ids_before)
            # Filter hallucinated finding IDs
            theme["finding_ids"] = [fid for fid in ids_before if fid in valid_ids]
            total_ids_after += len(theme["finding_ids"])
            hallucinated_ids = [fid for fid in ids_before if fid not in valid_ids]
            for fid in hallucinated_ids:
                hallucination_flags.append(f"Hallucinated finding ID in theme '{theme.get('theme', '')}': {fid}")

            # Validate phases_involved
            phases_before = theme.get("phases_involved", [])
            theme["phases_involved"] = [p for p in phases_before if p in valid_phases]
            hallucinated_phases = [p for p in phases_before if p not in valid_phases]
            for p in hallucinated_phases:
                hallucination_flags.append(f"Hallucinated phase in theme '{theme.get('theme', '')}': {p}")

            # Validate evidence_strength
            if theme.get("evidence_strength") not in ("strong", "moderate", "suggestive"):
                theme["evidence_strength"] = "suggestive"
                hallucination_flags.append(f"Invalid evidence_strength in theme '{theme.get('theme', '')}' — reset to suggestive")

            # Remove themes with 0 valid finding IDs (fully hallucinated)
        result["cross_cutting_themes"] = [
            t for t in result.get("cross_cutting_themes", [])
            if len(t.get("finding_ids", [])) >= 1
        ]

        grounding_score = total_ids_after / max(total_ids_before, 1)
        result["_hallucination_control"] = {
            "ids_grounded": total_ids_after,
            "ids_total": total_ids_before,
            "ids_hallucinated": total_ids_before - total_ids_after,
            "grounding_score": round(grounding_score, 2),
            "total_flags": len(hallucination_flags),
            "flags": hallucination_flags[:20],  # Cap log
            "verification_status": "verified" if grounding_score >= 0.8 else (
                "warning" if grounding_score >= 0.5 else "low_grounding"
            ),
        }

        if hallucination_flags:
            logger.warning(
                f"    Hallucination control (themes): grounding={grounding_score:.0%}, "
                f"flags={len(hallucination_flags)} "
                f"(IDs: {total_ids_before - total_ids_after} hallucinated)"
            )
        else:
            logger.info(f"    Hallucination control (themes): grounding={grounding_score:.0%}, no flags")

        result["llm_metadata"] = response.to_metadata_dict()
        return result

    except json.JSONDecodeError as e:
        logger.warning(f"LLM synthesis: JSON parse error — {e}")
        return None
    except Exception as e:
        logger.warning(f"LLM synthesis failed: {e}")
        return None


def generate_results_narrative(
    findings: List[dict],
    themes: Optional[dict],
    skeleton: dict,
    provider: str = "auto",
    model: Optional[str] = None,
    bib_entries: Optional[Dict[str, dict]] = None,
    articles: Optional[List[dict]] = None,
) -> Optional[str]:
    """LLM Call 2: generate Results section framework (3000-4000 words).

    Produces a narrative draft with:
    - Descriptive data (no internal codes like [F001])
    - Figure placement markers for real figures from output/ (max 10)
    - Table placement markers (max 5)
    - \\cite{key} references from resultados.bib
    """
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    # --- Build per-section descriptive summaries (no internal IDs) ---
    evidence = _build_results_evidence(findings, skeleton)
    sections_text = []
    for sec_id in sorted(evidence.keys()):
        ev = evidence[sec_id]
        if not ev["has_data"]:
            continue
        # Convert findings to descriptive data the LLM can narrate
        items = []
        for f in ev["top_findings"][:8]:
            tri_note = " [TRIANGULATED — corroborated by multiple independent analyses]" if f.get("triangulation_score", 0) >= 2 else ""
            items.append(
                f"  - {f.get('title', '')} "
                f"(category: {f.get('category', '')}, source phase: {f.get('source_phase', '')}){tri_note}\n"
                f"    Data: {f.get('description', '')[:200]}"
            )
        # Available figures for this section
        figs = ev.get("existing_outputs", [])
        figs_text = "\n".join(f"    - {fig}" for fig in figs[:4]) if figs else "    (no figures generated yet)"

        sec_block = (
            f"### Section {sec_id}: {ev['title']}\n"
            f"**Narrative goal**: {ev['narrative_goal']}\n"
            f"**Available figures/visualizations**:\n{figs_text}\n\n"
            f"**Findings (by impact, descending)**:\n" + "\n".join(items)
        )
        sections_text.append(sec_block)

    sections_block = "\n\n".join(sections_text)

    # --- Build citation pool ---
    cites_block = "(no BibTeX entries available)"
    if bib_entries:
        sample = list(bib_entries.items())[:25]
        cites_block = "\n".join(
            f"  - \\cite{{{k}}} → {v.get('short_cite', k)}"
            for k, v in sample
        )

    # --- Build figure registry from actual outputs ---
    figure_registry = _build_figure_registry()
    fig_pool = []
    for fig in figure_registry[:30]:  # Cap to avoid prompt bloat
        fig_pool.append(f"  - {fig['filename']} ({fig['type']}): {fig['description']}")
    figs_available = "\n".join(fig_pool) if fig_pool else "(no figures found in output/)"

    # --- Cross-cutting themes ---
    themes_block = ""
    if themes and themes.get("cross_cutting_themes"):
        theme_items = []
        for t in themes["cross_cutting_themes"]:
            theme_items.append(
                f"- **{t.get('theme', '')}** ({t.get('evidence_strength', 'N/A')}): "
                f"{t.get('rationale', '')[:150]}"
            )
        themes_block = "\n## Cross-cutting themes:\n" + "\n".join(theme_items)

    # --- Research context ---
    research_ctx = _load_research_context()
    research_block = ""
    if research_ctx:
        research_block = f"\n## Research context:\n{research_ctx[:600]}\n"

    # --- Read actual output reports for grounded data ---
    output_reports = _read_output_reports()

    prompt = f"""Act as a senior researcher and academic writer specialized in Q1/Q2 journal articles. Your task is to write a rigorous, well-organized, methodologically prudent Results section based EXCLUSIVELY on the evidence provided. The text must interpret patterns without exaggerating, maintain internal coherence, and clearly differentiate between observation, synthesis, and inference. Write a FRAMEWORK DRAFT in narrative academic prose (3000-4000 words total).
{research_block}
## ACTUAL DATA from pipeline output reports (this is the primary source — use these facts):
{output_reports}

## Findings summary by section (secondary source — structured metadata):
{sections_block}
{themes_block}

## Available BibTeX citations (use \\cite{{key}} where pertinent):
{cites_block}

## Available figures and visualizations (select the 10 most relevant):
{figs_available}

## CRITICAL INSTRUCTIONS:

### Role
Act as a senior researcher and academic writer specialized in Q1/Q2 journal articles. Transform dispersed findings into a solid, clear, precise results narrative defensible before expert reviewers.

### Structure and format
1. Write 8 subsections (400-500 words each, 3000-4000 total) in NARRATIVE PROSE — flowing paragraphs, NOT bullet lists
2. **DO NOT use internal codes** like [F001], [F002], etc. — describe findings by their content and data
3. **Include up to 10 figure references** as placement markers:
   [Insert Figure N: filename — brief caption describing what the figure shows]
   Choose the most informative figures from the available list above.
4. **Include up to 5 table suggestions** as placement markers:
   [Insert Table N: title — columns: col1, col2, col3 — summarize what data to include]
   Tables should synthesize key quantitative findings per section.
5. Use \\cite{{key}} from the BibTeX list where pertinent to support claims

### Three analytical levels (CRITICAL)
6. In each paragraph clearly distinguish:
   (a) **empirical observation** — what the data directly shows,
   (b) **pattern synthesis** — what the set of observations means as a whole,
   (c) **prudent inference** — what the pattern could suggest or imply.
   Do NOT convert the Results section into a Discussion. Do NOT include causal explanations, normative judgments, policy recommendations, extensive comparison with prior studies, general conclusions, or a future research agenda, unless explicitly requested.

### Academic writing quality
7. **Rhetorical moderation**: NEVER use "demonstrates", "proves", "reveals that the field has not...", "establishes", "confirms definitively". Instead use hedged formulations: "suggests", "appears to indicate", "is consistent with", "could reflect", "points to", "shows a pattern of", "allows us to observe". This does NOT weaken the text — it makes it more scientifically defensible. Reserve strong claims ONLY for unambiguous findings.
8. **Anti-overinterpretation rules** (apply strictly):
   - Do NOT convert a frequency into a causality.
   - Do NOT convert a correlation into an explanatory mechanism.
   - Do NOT convert a network pattern into an absolute sociological judgment.
   - Do NOT convert a temporal trend into a claim of irreversible consolidation.
   - Do NOT convert an observed absence into a real inexistence without warning about coverage or metadata limits.
9. **Verify extreme findings**: Any result that is extreme (e.g., 0% collaboration, 100% coverage, unusually high/low metrics) must be flagged with a caveat sentence like "This pattern warrants further verification, as it may reflect [methodological artifact / data limitation]."
10. **Robustness hierarchy** (apply strictly):
   - **High-weight findings** (foreground these): based on full corpus, repeated across multiple indicators, triangulated across analytical phases, quantitatively stable, or central to the study's main contribution.
   - **Moderate-weight findings** (present with measured confidence): meaningful but supported by fewer indicators, dependent on one main analytical approach, or relevant but not dominant.
   - **Cautious findings** (explicitly soften): derived from very small groups, vulnerable to metadata limitations, exploratory, method-dependent, or unusually extreme. When a result may reflect either a real pattern or a data limitation, make that ambiguity explicit.
   Do NOT fill gaps with assumptions. Do not eliminate fragile findings, but present them with methodological caution.
11. **Tension acknowledgment**: When multiple findings appear related but do not fully converge, acknowledge the tension honestly rather than forcing artificial coherence.
12. **Hierarchize results**: The narrative backbone should be: field growth and maturity, intellectual convergence, collaboration structure, dominant thematic-methodological orientations, population biases, and strategic gaps. Other indicators support but do not lead.
13. **Separate result from interpretation**: For each finding, FIRST state the empirical pattern (what the data shows), THEN provide 1-2 sentences of reading/interpretation. Example: "The corpus shows a CAGR of 13.7%. This sustained growth rate suggests an expanding field that has not yet reached saturation."
14. **Claim calibration**: Before finalizing any paragraph, evaluate whether the wording is stronger than the evidence. If so, reduce intensity. Examples:
   - Replace "shows that the field has matured" → "suggests increasing maturation of the field"
   - Replace "confirms fragmentation" → "is consistent with a fragmented pattern"
   - Replace "demonstrates the absence of collaboration" → "reveals limited evidence of collaboration in the available data"
   Always prefer defensibility over rhetorical force.

### Analytical integration (NOT mechanical listing)
15. **Do NOT write as an inventory or checklist of findings.** Integrate convergent findings into analytical paragraphs with a central idea. When multiple indicators point to the same phenomenon, synthesize them into a single argumentative line. Do NOT repeat the same information with different names across subsections.
16. **Ensure category consistency**: Each data point should appear once, in its most relevant subsection. If a finding spans two sections, present it in one and reformulate it from a new analytical angle in the other — do not simply repeat it.
17. When a finding is corroborated by multiple independent analyses, emphasize it as particularly robust evidence (say "corroborated by multiple analyses" or "consistent across independent methods").

### Figure and table treatment
18. Do NOT describe figures superficially or visually. Extract from each figure or table the most analytically relevant pattern. Mention values, contrasts, trends, concentrations, dispersions, or changes ONLY when they add interpretive value. Do not saturate the text with numbers if they do not change the understanding of the finding. Use numbers selectively — only when they materially strengthen the interpretation.

### Multi-method coherence
19. Since this study combines multiple analytical phases, ensure that:
   - each block maintains its analytical identity;
   - convergent patterns are highlighted without unduly mixing distinct techniques;
   - cross-phase inferences appear ONLY when supported by more than one source or phase;
   - clear separation is maintained between descriptive analysis, networks, themes, temporal dynamics, impact, and gaps.
   Distinguish clearly between: (a) core bibliometric findings, (b) complementary semantic or thematic findings, (c) AI-assisted or exploratory findings, and (d) triangulated cross-phase findings.
20. **AI-assisted findings**: If any finding originates from LLM-supported analysis (e.g., inductive themes, gap detection, population extraction), present those outputs with appropriate methodological caution. Do NOT give them stronger authority than the underlying corpus evidence.
21. When findings from different methods do not fully align, acknowledge the discrepancy honestly rather than smoothing it away.

### Subsection structure
22. Each subsection should:
   a. Open with a nucleus idea (interpretive topic sentence)
   b. Present the key empirical patterns (data first)
   c. Follow with 1-2 sentences of synthesis per pattern
   d. Introduce methodological nuances when relevant
   e. Reference relevant figures/tables analytically
   f. End with a natural transition to the next block
23. End with a Synthesis subsection connecting all sections

### Stylistic quality
24. Write in continuous, clear, and elegant academic prose. Avoid telegraphic sentences, internal bullet points, redundancies, and repetitive structures. Alternate sentence length naturally. Maintain analytical density without sacrificing readability. Each paragraph must develop a recognizable idea and close with a complete sense.
25. Maintain stable terminology throughout — do not alternate between close concepts if they have different meanings. If the study distinguishes between intellectual structure, social structure, conceptual structure, thematic fronts, impact patterns, knowledge gaps, and cross-cutting themes, keep those terms distinct and stable.
26. **Editorial quality**: Prioritize conceptual precision over verbal flourish. Favor depth over volume. Avoid empty intensifiers and decorative academic language. Aim for authority through control, not through exaggeration. The writing should sound like a careful expert, not like an enthusiastic summarizer.
27. Do NOT fabricate data, metrics, or citations
28. Write in English, formal academic style suitable for a Q1 journal

### Self-verification (apply before producing output)
Before writing, internally verify that the section:
- foregrounds the strongest findings,
- does not overinterpret weak evidence,
- does not repeat the same point across subsections,
- does not drift into Discussion,
- uses moderate and defensible wording,
- maintains conceptual consistency,
- and reads as a unified scientific narrative rather than a sequence of reported outputs.

Output the complete Markdown starting with ## Results."""

    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(resolved_model, messages, max_tokens=8000, temperature=0.2)
        if not response:
            return None

        content = response.content

        # --- Hallucination control ---
        verification = _verify_kmap_hallucinations(
            content, findings, bib_entries, context_label="narrative",
        )
        n_flags = verification["total_hallucination_flags"]
        grounding = verification["grounding_score"]
        content += (
            f"\n\n---\n\n*Hallucination control: grounding={grounding:.0%}, "
            f"flags={n_flags}, "
            f"citations verified={len(verification['citations_referenced'])}, "
            f"hallucinated={len(verification['citations_hallucinated'])}*\n"
        )

        return content
    except Exception as e:
        logger.warning(f"LLM narrative generation failed: {e}")
        return None


def generate_overview_html(
    findings: List[dict],
    matrix: dict,
    themes: Optional[dict] = None,
) -> Optional[Path]:
    """Generate enhanced interactive Plotly dashboard with 11 sections."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        logger.warning("Plotly not available — skipping HTML overview")
        return None

    import math
    from html import escape as html_escape

    KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Pre-computation
    # ------------------------------------------------------------------
    CATEGORY_COLORS = {
        "trend": "#3498db", "gap": "#e74c3c", "anomaly": "#f39c12",
        "bridge": "#2ecc71", "sleeping_beauty": "#9b59b6",
        "convergence": "#1abc9c", "decline": "#95a5a6", "emergence": "#e67e22",
    }

    type_to_section = {
        "corpus_profile": 1, "cagr_trend": 1, "halflife_indicator": 1,
        "sdg_alignment": 1, "funding_pattern": 1, "language_pattern": 1,
        "metadata_completeness": 1,
        "spectroscopy_seminal": 2, "spectroscopy_lifecycle": 2,
        "leiden_outlier": 2, "leiden_field_bias": 2,
        "network_community": 3, "bridge_article": 3,
        "structural_hole": 3, "scp_mcp_pattern": 3,
        "thematic_quadrant": 4, "inductive_theme": 4,
        "burst_keyword": 4, "pivot_node": 4, "sigma_node": 4,
        "research_frontier": 5, "concept_evolution": 5,
        "structural_gap": 6, "declared_gap": 6, "population_pattern": 6,
        "fwci_outlier": 7, "sleeping_beauty": 7, "css_classification": 7,
        "citation_class": 7, "apc_pattern": 7,
        "triangulation_convergence": 8,
        "rdm_archetype": 9, "rdm_paradigm_shifter": 9, "rdm_axis_pattern": 9,
    }

    def _sec_for(f):
        return type_to_section.get(f.get("type", ""), 8)

    # Secondary section assignments (findings that also feed other sections)
    type_to_secondary = {
        "burst_keyword": 5,
        "pivot_node": 5,
        "sigma_node": 5,
        "spectroscopy_lifecycle": 5,
        "inductive_theme": 5,
    }

    # Build skeleton grouping (primary)
    skeleton = {sid: {"title": t, "findings": []} for sid, t in RESULTS_SECTIONS.items()}
    for f in sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True):
        skeleton[_sec_for(f)]["findings"].append(f)

    # Add secondary section assignments
    sec_ids_per_section = {sid: {ff["id"] for ff in sdata["findings"]} for sid, sdata in skeleton.items()}
    for f in sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True):
        sec2 = type_to_secondary.get(f.get("type"))
        if sec2 and f["id"] not in sec_ids_per_section.get(sec2, set()):
            skeleton[sec2]["findings"].append(f)
            sec_ids_per_section.setdefault(sec2, set()).add(f["id"])

    # Also place triangulated into section 8
    sec8_ids = sec_ids_per_section.get(8, set())
    for f in findings:
        if f.get("triangulation_score", 0) >= 2 and f["id"] not in sec8_ids:
            skeleton[8]["findings"].append(f)
            sec8_ids.add(f["id"])

    # Lookup dicts
    f_by_id = {f["id"]: f for f in findings}
    phases = sorted(set(f["source_phase"] for f in findings)) if findings else []
    categories_present = sorted(set(f.get("category", "trend") for f in findings)) if findings else []
    n_findings = len(findings)

    # KPIs
    n_tri = sum(1 for f in findings if f.get("triangulation_score", 0) >= 2)
    n_phases = len(phases)
    n_crosslinks = len(matrix)
    impact_scores = [f.get("impact_score", 0) for f in findings]
    avg_impact = sum(impact_scores) / max(n_findings, 1)
    n_high_impact = sum(1 for s in impact_scores if s > 0.5)
    cat_counter = Counter(f.get("category", "trend") for f in findings)
    top_cat, top_cat_n = cat_counter.most_common(1)[0] if cat_counter else ("—", 0)
    avg_per_section = n_findings / 8.0

    def _cat_color(cat):
        return CATEGORY_COLORS.get(cat, "#3498db")

    # ------------------------------------------------------------------
    # Figure 1: Impact Score Distribution (box + histogram)
    # ------------------------------------------------------------------
    fig_dist_html = ""
    try:
        fig_dist = make_subplots(rows=2, cols=1, row_heights=[0.3, 0.7],
                                 shared_xaxes=True, vertical_spacing=0.05)
        fig_dist.add_trace(go.Box(x=impact_scores, name="Impact", marker_color="#3498db",
                                  boxmean=True), row=1, col=1)
        for cat in categories_present:
            scores = [f.get("impact_score", 0) for f in findings if f.get("category") == cat]
            if scores:
                fig_dist.add_trace(go.Histogram(
                    x=scores, name=cat, marker_color=_cat_color(cat),
                    xbins=dict(start=0, end=1.05, size=0.05), opacity=0.7,
                ), row=2, col=1)
        fig_dist.update_layout(barmode="stack", height=400, title="Impact Score Distribution",
                               xaxis2_title="Impact Score", yaxis2_title="Count",
                               margin=dict(t=40, b=40))
        fig_dist_html = json.dumps(fig_dist.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Impact distribution chart failed: {e}")

    # ------------------------------------------------------------------
    # Figure 2: Sunburst (Section → Category → Finding)
    # ------------------------------------------------------------------
    fig_sun_html = ""
    try:
        sun_ids, sun_labels, sun_parents, sun_values, sun_colors = [], [], [], [], []
        sun_ids.append("root")
        sun_labels.append("All Findings")
        sun_parents.append("")
        sun_values.append(0)
        sun_colors.append("#ecf0f1")

        for sid, sdata in RESULTS_SECTIONS.items():
            sec_node = f"S{sid}"
            sun_ids.append(sec_node)
            sun_labels.append(f"S{sid}: {sdata[:25]}")
            sun_parents.append("root")
            sun_values.append(0)
            sun_colors.append("#bdc3c7")

            cats_in_sec = set()
            for f in skeleton[sid]["findings"]:
                cats_in_sec.add(f.get("category", "trend"))
            for cat in sorted(cats_in_sec):
                cat_node = f"S{sid}_{cat}"
                sun_ids.append(cat_node)
                sun_labels.append(cat)
                sun_parents.append(sec_node)
                sun_values.append(0)
                sun_colors.append(_cat_color(cat))

        # Leaves — top 50 by impact
        leaf_findings = sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True)[:50]
        for f in leaf_findings:
            sec = _sec_for(f)
            cat = f.get("category", "trend")
            parent_node = f"S{sec}_{cat}"
            if parent_node not in sun_ids:
                sun_ids.append(parent_node)
                sun_labels.append(cat)
                sun_parents.append(f"S{sec}")
                sun_values.append(0)
                sun_colors.append(_cat_color(cat))
            sun_ids.append(f["id"])
            sun_labels.append(f"{f['id']}: {f.get('title', '')[:30]}")
            sun_parents.append(parent_node)
            sun_values.append(max(int(f.get("impact_score", 0) * 100), 1))
            sun_colors.append(_cat_color(cat))

        fig_sun = go.Figure(go.Sunburst(
            ids=sun_ids, labels=sun_labels, parents=sun_parents,
            values=sun_values, branchvalues="total",
            marker=dict(colors=sun_colors),
            hovertemplate="<b>%{label}</b><br>Value: %{value}<extra></extra>",
        ))
        fig_sun.update_layout(height=600, title="Findings Hierarchy: Section → Category → Finding",
                              margin=dict(t=40, b=10))
        fig_sun_html = json.dumps(fig_sun.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Sunburst chart failed: {e}")

    # ------------------------------------------------------------------
    # Figure 3: Triangulation Phase × Phase heatmap
    # ------------------------------------------------------------------
    fig_tri_html = ""
    try:
        if phases and matrix:
            phase_idx = {p: i for i, p in enumerate(phases)}
            n_p = len(phases)
            tri_z = [[0.0] * n_p for _ in range(n_p)]
            tri_text = [[""] * n_p for _ in range(n_p)]
            # Diagonal: finding count
            for f in findings:
                pi = phase_idx.get(f["source_phase"])
                if pi is not None:
                    tri_z[pi][pi] += 1
                    tri_text[pi][pi] = f"{int(tri_z[pi][pi])} findings"
            # Off-diagonal: aggregate similarity
            for key_str, sim in matrix.items():
                parts = key_str.split("-")
                if len(parts) == 2:
                    fa, fb = f_by_id.get(parts[0]), f_by_id.get(parts[1])
                    if fa and fb:
                        pa = phase_idx.get(fa["source_phase"])
                        pb = phase_idx.get(fb["source_phase"])
                        if pa is not None and pb is not None and pa != pb:
                            sim_val = sim if isinstance(sim, (int, float)) else 0
                            tri_z[pa][pb] += sim_val
                            tri_z[pb][pa] += sim_val
                            pair = f"{parts[0]}-{parts[1]}"
                            tri_text[pa][pb] = (tri_text[pa][pb] + " " + pair).strip()
                            tri_text[pb][pa] = tri_text[pa][pb]
            fig_tri = go.Figure(go.Heatmap(
                z=tri_z, x=phases, y=phases, colorscale="Teal",
                text=tri_text, hovertemplate="Phase %{x} ↔ %{y}<br>Score: %{z:.2f}<br>%{text}<extra></extra>",
            ))
            fig_tri.update_layout(title="Triangulation: Phase × Phase Similarity",
                                  height=450, xaxis_title="Phase", yaxis_title="Phase")
            fig_tri_html = json.dumps(fig_tri.to_dict(), default=str)
        else:
            fig_tri_html = ""
    except Exception as e:
        logger.warning(f"Triangulation matrix chart failed: {e}")

    # ------------------------------------------------------------------
    # Figure 4: Phase → Section Sankey
    # ------------------------------------------------------------------
    fig_sankey_html = ""
    try:
        if findings:
            sankey_phases = sorted(set(f["source_phase"] for f in findings))
            sankey_sections = list(RESULTS_SECTIONS.keys())
            phase_colors = ["#2c3e50", "#2980b9", "#27ae60", "#f39c12",
                            "#e74c3c", "#9b59b6", "#1abc9c", "#e67e22",
                            "#34495e", "#16a085", "#c0392b", "#8e44ad"]
            sec_colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12",
                          "#9b59b6", "#1abc9c", "#e67e22", "#95a5a6"]
            node_labels = [f"Phase {p}" for p in sankey_phases] + \
                          [f"S{s}: {RESULTS_SECTIONS[s][:20]}" for s in sankey_sections]
            node_colors = [phase_colors[i % len(phase_colors)] for i in range(len(sankey_phases))] + \
                          [sec_colors[i % len(sec_colors)] for i in range(len(sankey_sections))]
            n_sp = len(sankey_phases)
            flow = Counter()
            for f in findings:
                pi = sankey_phases.index(f["source_phase"]) if f["source_phase"] in sankey_phases else 0
                si = _sec_for(f)
                si_idx = sankey_sections.index(si) if si in sankey_sections else 7
                flow[(pi, n_sp + si_idx)] += 1
            sources, targets, values = [], [], []
            for (s, t), v in flow.items():
                sources.append(s)
                targets.append(t)
                values.append(v)
            fig_sankey = go.Figure(go.Sankey(
                node=dict(label=node_labels, color=node_colors, pad=15, thickness=20),
                link=dict(source=sources, target=targets, value=values),
            ))
            fig_sankey.update_layout(title="Flow: Source Phase → Results Section",
                                     height=500, margin=dict(t=40, b=20))
            fig_sankey_html = json.dumps(fig_sankey.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Sankey chart failed: {e}")

    # ------------------------------------------------------------------
    # Figure 5: Top-30 findings bar chart (enhanced existing)
    # ------------------------------------------------------------------
    fig_bar_html = ""
    try:
        top_n = sorted(findings, key=lambda f: f.get("impact_score", 0), reverse=True)[:30]
        fig_bar = go.Figure(go.Bar(
            x=[f["impact_score"] for f in top_n],
            y=[f"{f['id']}: {f.get('title', '')[:50]}" for f in top_n],
            orientation="h",
            marker_color=[_cat_color(f.get("category", "trend")) for f in top_n],
            text=[f"Phase {f['source_phase']} | Tri={f.get('triangulation_score', 0)}" for f in top_n],
            textposition="inside",
            hovertext=[f"{f['id']}: {f.get('title', '')[:80]}<br>{f.get('description', '')[:120]}" for f in top_n],
            hoverinfo="text",
        ))
        fig_bar.update_layout(
            title="Top 30 Findings by Impact Score",
            xaxis_title="Impact Score",
            yaxis=dict(autorange="reversed"),
            height=700, margin=dict(l=350),
        )
        fig_bar_html = json.dumps(fig_bar.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Bar chart failed: {e}")

    # ------------------------------------------------------------------
    # Figure 6: Phase × Category heatmap (existing, kept)
    # ------------------------------------------------------------------
    fig_heat_html = ""
    try:
        if findings:
            heatmap_data = []
            for cat in categories_present:
                row = [sum(1 for f in findings if f["source_phase"] == p and f.get("category") == cat) for p in phases]
                heatmap_data.append(row)
            fig_heat = go.Figure(go.Heatmap(
                z=heatmap_data, x=phases, y=categories_present,
                colorscale="YlOrRd", text=heatmap_data, texttemplate="%{text}",
            ))
            fig_heat.update_layout(title="Findings Distribution: Phase × Category",
                                   xaxis_title="Source Phase", yaxis_title="Category", height=400)
            fig_heat_html = json.dumps(fig_heat.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Heatmap failed: {e}")

    # ------------------------------------------------------------------
    # Figure 7: Network graph (enhanced — top 40, category colors)
    # ------------------------------------------------------------------
    fig_net_html = ""
    try:
        top_net = sorted(findings, key=lambda f: f.get("impact_score", 0), reverse=True)[:40]
        n_nodes = len(top_net)
        node_positions = {}
        for i, f in enumerate(top_net):
            angle = 2 * math.pi * i / max(n_nodes, 1)
            node_positions[f["id"]] = (math.cos(angle), math.sin(angle))

        fig_net = go.Figure()
        # Edges with variable width
        for key_str, sim in matrix.items():
            parts = key_str.split("-")
            if len(parts) == 2:
                id_a, id_b = parts
                if id_a in node_positions and id_b in node_positions:
                    x0, y0 = node_positions[id_a]
                    x1, y1 = node_positions[id_b]
                    sim_val = sim if isinstance(sim, (int, float)) else 0.3
                    fig_net.add_trace(go.Scatter(
                        x=[x0, x1, None], y=[y0, y1, None],
                        mode="lines", line=dict(width=max(0.5, sim_val * 3), color="#ccc"),
                        hoverinfo="none", showlegend=False,
                    ))
        # Nodes — size by impact, color by category
        fig_net.add_trace(go.Scatter(
            x=[node_positions[f["id"]][0] for f in top_net],
            y=[node_positions[f["id"]][1] for f in top_net],
            mode="markers+text",
            marker=dict(
                size=[8 + f.get("impact_score", 0) * 22 for f in top_net],
                color=[_cat_color(f.get("category", "trend")) for f in top_net],
                line=dict(width=1, color="#fff"),
            ),
            text=[f["id"] for f in top_net],
            textposition="top center", textfont=dict(size=9),
            hovertext=[
                f"{f['id']}: {f.get('title', '')[:60]}<br>Phase {f['source_phase']}, "
                f"Cat={f.get('category', '')}, Impact={f.get('impact_score', 0):.2f}, "
                f"Tri={f.get('triangulation_score', 0)}"
                for f in top_net
            ],
            hoverinfo="text", showlegend=False,
        ))
        fig_net.update_layout(
            title="Knowledge Map: Finding Connections (top 40)",
            showlegend=False, height=600,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
        fig_net_html = json.dumps(fig_net.to_dict(), default=str)
    except Exception as e:
        logger.warning(f"Network chart failed: {e}")

    # ------------------------------------------------------------------
    # HTML Sections: Section tabs, findings table, themes panel
    # ------------------------------------------------------------------

    # Section tabs HTML
    tabs_buttons = ""
    tabs_panels = ""
    for sid, sdata in RESULTS_SECTIONS.items():
        sec_findings = skeleton[sid]["findings"]
        n_sf = len(sec_findings)
        active = "active" if sid == 1 else ""
        display = "block" if sid == 1 else "none"
        tabs_buttons += (
            f'<button class="tab-btn {active}" onclick="showSection(\'sec{sid}\')">'
            f'S{sid} <span class="badge" style="background:#7f8c8d">{n_sf}</span></button>\n'
        )
        rows_html = ""
        for f in sec_findings:
            imp = f.get("impact_score", 0)
            cat = f.get("category", "trend")
            tri = f.get("triangulation_score", 0)
            tri_marker = ' <span class="badge" style="background:#e74c3c">TRI</span>' if tri >= 2 else ""
            desc = html_escape(f.get("description", "")[:120])
            title = html_escape(f.get("title", ""))
            tags_html = "".join(
                f'<span class="badge" style="background:#ecf0f1;color:#2c3e50">{html_escape(t)}</span>'
                for t in f.get("tags", [])[:5]
            )
            rows_html += f"""<div class="finding-row">
  <span class="badge" style="background:{_cat_color(cat)}">{html_escape(f['id'])}</span>
  <strong>{title}</strong>{tri_marker}
  <div class="impact-bar-container"><div class="impact-bar" style="width:{imp*100:.0f}%;background:{_cat_color(cat)}"></div></div>
  <small>Phase {html_escape(str(f.get('source_phase', '')))} | {html_escape(f.get('type', ''))} | Impact: {imp:.2f}</small><br>
  <small>{desc}</small><br>{tags_html}
</div>\n"""
        tabs_panels += f'<div class="section-content" id="sec{sid}" style="display:{display}">\n'
        tabs_panels += f'<h3>{html_escape(sdata)}</h3>\n'
        tabs_panels += (rows_html if rows_html else '<p class="empty">No findings in this section.</p>')
        tabs_panels += '</div>\n'

    # Findings table HTML
    table_filter_badges = "".join(
        f'<span class="badge cat-filter" style="background:{_cat_color(c)};cursor:pointer" '
        f'onclick="toggleCatFilter(\'{c}\')">{html_escape(c)}</span>'
        for c in categories_present
    )
    table_rows = ""
    for f in sorted(findings, key=lambda x: x.get("impact_score", 0), reverse=True):
        cat = f.get("category", "trend")
        sec = _sec_for(f)
        tags_str = ", ".join(f.get("tags", [])[:3])
        table_rows += (
            f'<tr class="frow" data-cat="{html_escape(cat)}">'
            f'<td><span class="badge" style="background:{_cat_color(cat)}">{html_escape(f["id"])}</span></td>'
            f'<td>{html_escape(f.get("title", "")[:80])}</td>'
            f'<td>{html_escape(str(f.get("source_phase", "")))}</td>'
            f'<td>S{sec}</td>'
            f'<td>{html_escape(cat)}</td>'
            f'<td>{html_escape(f.get("type", ""))}</td>'
            f'<td data-value="{f.get("impact_score", 0):.4f}">{f.get("impact_score", 0):.3f}</td>'
            f'<td data-value="{f.get("triangulation_score", 0)}">{f.get("triangulation_score", 0)}</td>'
            f'<td>{html_escape(tags_str)}</td>'
            f'</tr>\n'
        )

    # Themes panel HTML
    themes_html = ""
    if themes and themes.get("cross_cutting_themes"):
        for th in themes["cross_cutting_themes"]:
            strength = th.get("evidence_strength", "suggestive")
            strength_colors = {"strong": "#27ae60", "moderate": "#f39c12", "suggestive": "#95a5a6"}
            s_color = strength_colors.get(strength, "#95a5a6")
            th_name = html_escape(th.get("name", "Unnamed Theme"))
            rationale = html_escape(th.get("rationale", "")[:200])
            fids = ", ".join(th.get("finding_ids", [])[:10])
            ph_list = ", ".join(str(p) for p in th.get("phases", [])[:8])
            themes_html += f"""<div class="theme-card">
  <h4>{th_name} <span class="badge" style="background:{s_color}">{html_escape(strength)}</span></h4>
  <p>{rationale}</p>
  <small>Findings: {html_escape(fids)} | Phases: {html_escape(ph_list)}</small>
</div>\n"""
        if themes.get("meta_observation"):
            themes_html += f'<div class="meta-obs"><strong>Meta-observation:</strong> {html_escape(themes["meta_observation"][:300])}</div>\n'
    else:
        themes_html = '<p class="empty">Cross-cutting themes not available. Run Layer B (--kmap-provider) to generate theme synthesis.</p>'

    # ------------------------------------------------------------------
    # Plotly chart divs — with graceful fallback
    # ------------------------------------------------------------------
    def _chart_div(div_id, fig_json, fallback_msg):
        if fig_json:
            return f'<div class="chart" id="{div_id}"></div>'
        return f'<div class="chart"><p class="empty">{html_escape(fallback_msg)}</p></div>'

    chart_dist = _chart_div("distplot", fig_dist_html, "Impact distribution unavailable.")
    chart_sun = _chart_div("sunburst", fig_sun_html, "Sunburst unavailable.")
    chart_tri = _chart_div("trimatrix", fig_tri_html, "No cross-phase connections for triangulation matrix.")
    chart_sankey = _chart_div("sankey", fig_sankey_html, "Sankey flow unavailable.")
    chart_bar = _chart_div("bar", fig_bar_html, "Bar chart unavailable.")
    chart_heat = _chart_div("heatmap", fig_heat_html, "Heatmap unavailable.")
    chart_net = _chart_div("network", fig_net_html, "Network graph unavailable.")

    # Plotly.newPlot calls
    plotly_calls = ""
    for div_id, fig_json in [("distplot", fig_dist_html), ("sunburst", fig_sun_html),
                              ("trimatrix", fig_tri_html), ("sankey", fig_sankey_html),
                              ("bar", fig_bar_html), ("heatmap", fig_heat_html),
                              ("network", fig_net_html)]:
        if fig_json:
            plotly_calls += (
                f"try {{ var d_{div_id} = {fig_json}; "
                f"Plotly.newPlot('{div_id}', d_{div_id}.data, d_{div_id}.layout); }} "
                f"catch(e) {{ console.warn('{div_id} chart error', e); }}\n"
            )

    # ------------------------------------------------------------------
    # CSS
    # ------------------------------------------------------------------
    css = """
body { font-family: Arial, sans-serif; margin: 0; padding: 0 20px 40px; background: #f8f9fa; }
.topnav { position: sticky; top: 0; background: #2c3e50; color: white; padding: 8px 20px;
  display: flex; flex-wrap: wrap; gap: 6px; z-index: 999; margin: 0 -20px; }
.topnav a { color: #ecf0f1; text-decoration: none; font-size: 0.85em; padding: 4px 10px;
  border-radius: 4px; transition: background 0.2s; }
.topnav a:hover { background: #34495e; }
h1 { color: #2c3e50; margin-top: 20px; }
h2 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 6px; }
.chart { background: white; border-radius: 8px; padding: 15px; margin: 20px 0;
  box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
.stats { display: flex; gap: 15px; flex-wrap: wrap; margin: 20px 0; }
.stat-card { background: white; padding: 15px 20px; border-radius: 8px;
  box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; min-width: 130px; }
.stat-card .number { font-size: 1.8em; font-weight: bold; }
.stat-card .label { color: #7f8c8d; font-size: 0.85em; }
.tab-container { display: flex; flex-wrap: wrap; gap: 4px; margin: 10px 0; }
.tab-btn { padding: 6px 14px; border: 1px solid #bdc3c7; border-radius: 4px 4px 0 0;
  background: #ecf0f1; cursor: pointer; font-size: 0.85em; }
.tab-btn.active { background: #3498db; color: white; border-color: #3498db; }
.section-content { background: white; border-radius: 0 8px 8px 8px; padding: 15px;
  box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
.finding-row { padding: 10px; border-bottom: 1px solid #ecf0f1; }
.finding-row:hover { background: #f8f9fa; }
.impact-bar-container { background: #ecf0f1; border-radius: 4px; height: 8px; width: 200px;
  display: inline-block; margin: 4px 8px; vertical-align: middle; }
.impact-bar { height: 100%; border-radius: 4px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.78em;
  color: white; margin: 1px 2px; }
.theme-card { background: white; border-left: 4px solid #3498db; padding: 12px 16px;
  margin: 10px 0; border-radius: 0 8px 8px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
.meta-obs { background: #fef9e7; border-left: 4px solid #f39c12; padding: 12px 16px;
  margin: 10px 0; border-radius: 0 8px 8px 0; }
table.findings-table { width: 100%; border-collapse: collapse; font-size: 0.85em; }
table.findings-table thead { position: sticky; top: 52px; background: #2c3e50; color: white; z-index: 10; }
table.findings-table th { padding: 8px 6px; cursor: pointer; user-select: none; white-space: nowrap; }
table.findings-table th:hover { background: #34495e; }
table.findings-table td { padding: 6px; border-bottom: 1px solid #ecf0f1; }
table.findings-table tr:nth-child(even) { background: #f8f9fa; }
table.findings-table tr:hover { background: #eaf2f8; }
.empty { color: #95a5a6; font-style: italic; padding: 20px; text-align: center; }
.cat-filter { opacity: 1; transition: opacity 0.2s; }
.cat-filter.dim { opacity: 0.35; }
@media print { .topnav { display: none; } .section-content { display: block !important; } }
"""

    # ------------------------------------------------------------------
    # JavaScript
    # ------------------------------------------------------------------
    js = """
function showSection(secId) {
  document.querySelectorAll('.section-content').forEach(function(el) { el.style.display = 'none'; });
  var el = document.getElementById(secId);
  if (el) el.style.display = 'block';
  document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
  event.target.classList.add('active');
}

function sortTable(col) {
  var table = document.getElementById('allFindingsTable');
  var tbody = table.querySelector('tbody');
  var rows = Array.from(tbody.querySelectorAll('tr'));
  var asc = table.getAttribute('data-sort-col') == col && table.getAttribute('data-sort-dir') == 'asc';
  rows.sort(function(a, b) {
    var ca = a.children[col], cb = b.children[col];
    var va = ca.getAttribute('data-value') !== null ? parseFloat(ca.getAttribute('data-value')) : ca.textContent.trim();
    var vb = cb.getAttribute('data-value') !== null ? parseFloat(cb.getAttribute('data-value')) : cb.textContent.trim();
    if (typeof va === 'number' && typeof vb === 'number') return asc ? va - vb : vb - va;
    va = String(va); vb = String(vb);
    return asc ? va.localeCompare(vb) : vb.localeCompare(va);
  });
  rows.forEach(function(r) { tbody.appendChild(r); });
  table.setAttribute('data-sort-col', col);
  table.setAttribute('data-sort-dir', asc ? 'desc' : 'asc');
}

var catFilters = {};
function toggleCatFilter(cat) {
  catFilters[cat] = !catFilters[cat];
  var anyActive = Object.values(catFilters).some(function(v) { return v; });
  document.querySelectorAll('.cat-filter').forEach(function(b) {
    var c = b.textContent.trim();
    b.classList.toggle('dim', anyActive && !catFilters[c]);
  });
  document.querySelectorAll('.frow').forEach(function(r) {
    var rc = r.getAttribute('data-cat');
    r.style.display = (!anyActive || catFilters[rc]) ? '' : 'none';
  });
}
"""

    # ------------------------------------------------------------------
    # Stat cards
    # ------------------------------------------------------------------
    stat_cards = f"""
<div class="stat-card"><div class="number" style="color:#3498db">{n_findings}</div><div class="label">Total Findings</div></div>
<div class="stat-card"><div class="number" style="color:#2ecc71">{n_tri}</div><div class="label">Triangulated (≥2)</div></div>
<div class="stat-card"><div class="number" style="color:#9b59b6">{n_phases}</div><div class="label">Phases</div></div>
<div class="stat-card"><div class="number" style="color:#1abc9c">{n_crosslinks}</div><div class="label">Cross-links</div></div>
<div class="stat-card"><div class="number" style="color:#e67e22">{avg_impact:.2f}</div><div class="label">Avg Impact</div></div>
<div class="stat-card"><div class="number" style="color:{_cat_color(top_cat)}">{html_escape(top_cat)} ({top_cat_n})</div><div class="label">Top Category</div></div>
<div class="stat-card"><div class="number" style="color:#e74c3c">{n_high_impact}</div><div class="label">High-Impact (&gt;0.5)</div></div>
<div class="stat-card"><div class="number" style="color:#34495e">{avg_per_section:.1f}</div><div class="label">Findings/Section</div></div>
"""

    # ------------------------------------------------------------------
    # Assemble HTML
    # ------------------------------------------------------------------
    html_path = KNOWLEDGE_MAP_DIR / "knowledge_map_overview.html"

    nav_links = (
        '<a href="#summary">Summary</a>'
        '<a href="#sections">Sections</a>'
        '<a href="#distribution">Distribution</a>'
        '<a href="#sunburst">Hierarchy</a>'
        '<a href="#trimatrix">Triangulation</a>'
        '<a href="#sankey">Flow</a>'
        '<a href="#table">Table</a>'
        '<a href="#themes">Themes</a>'
        '<a href="#bar">Top 30</a>'
        '<a href="#heatmap">Phase×Cat</a>'
        '<a href="#network">Network</a>'
    )

    empty_msg = '<p class="empty">No findings collected. Run pipeline phases first.</p>' if not findings else ""

    html_content = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<title>Knowledge Map — Bibliometric Review</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>{css}</style>
</head><body>

<nav class="topnav">{nav_links}</nav>

<h1>Knowledge Map — Global Results Overview</h1>
{empty_msg}

<div id="summary"><h2>Executive Summary</h2>
<div class="stats">{stat_cards}</div></div>

<div id="sections"><h2>Section-by-Section Breakdown</h2>
<div class="tab-container">{tabs_buttons}</div>
{tabs_panels}</div>

<div id="distribution"><h2>Impact Score Distribution</h2>
{chart_dist}</div>

<div id="sunburst"><h2>Findings Hierarchy</h2>
{chart_sun}</div>

<div id="trimatrix"><h2>Triangulation Matrix</h2>
{chart_tri}</div>

<div id="sankey"><h2>Phase → Section Flow</h2>
{chart_sankey}</div>

<div id="table"><h2>All Findings</h2>
<div style="margin:10px 0">{table_filter_badges}</div>
<div class="chart" style="overflow-x:auto">
<table class="findings-table" id="allFindingsTable">
<thead><tr>
  <th onclick="sortTable(0)">ID</th><th onclick="sortTable(1)">Title</th>
  <th onclick="sortTable(2)">Phase</th><th onclick="sortTable(3)">Section</th>
  <th onclick="sortTable(4)">Category</th><th onclick="sortTable(5)">Type</th>
  <th onclick="sortTable(6)">Impact</th><th onclick="sortTable(7)">Tri.</th>
  <th onclick="sortTable(8)">Tags</th>
</tr></thead>
<tbody>{table_rows}</tbody>
</table></div></div>

<div id="themes"><h2>Cross-Cutting Themes</h2>
{themes_html}</div>

<div id="bar"><h2>Top 30 by Impact</h2>
{chart_bar}</div>

<div id="heatmap"><h2>Phase × Category</h2>
{chart_heat}</div>

<div id="network"><h2>Network Graph</h2>
{chart_net}</div>

<script>
{js}
{plotly_calls}
</script>
</body></html>"""

    html_path.write_text(html_content, encoding="utf-8")
    logger.info(f"Knowledge Map HTML dashboard saved: {html_path}")
    return html_path


# ===================================================================
# Layer B-Enhanced — Academic Paper Draft Generator
# ===================================================================


def _parse_bibtex_file(bib_path: Path) -> Dict[str, dict]:
    """Regex-based BibTeX parser — extract keys and core fields."""
    entries: Dict[str, dict] = {}
    if not bib_path.exists():
        logger.warning(f"BibTeX file not found: {bib_path}")
        return entries

    text = bib_path.read_text(encoding="utf-8", errors="replace")
    # Match each entry: @type{key, ... }
    entry_pattern = re.compile(
        r'@\w+\{([^,]+),\s*(.*?)\n\}', re.DOTALL
    )
    field_pattern = re.compile(
        r'(\w+)\s*=\s*\{(.*?)\}', re.DOTALL
    )

    for m in entry_pattern.finditer(text):
        key = m.group(1).strip()
        body = m.group(2)
        fields: Dict[str, str] = {}
        for fm in field_pattern.finditer(body):
            fname = fm.group(1).lower().strip()
            fval = fm.group(2).strip()
            # Collapse whitespace
            fval = re.sub(r'\s+', ' ', fval)
            fields[fname] = fval

        # Build short citation
        author = fields.get("author", "Unknown")
        year = fields.get("year", "n.d.")
        # First author surname
        first_author = author.split(" and ")[0].split(",")[0].strip()
        n_authors = len(author.split(" and "))
        if n_authors > 2:
            short_cite = f"{first_author} et al. ({year})"
        elif n_authors == 2:
            second = author.split(" and ")[1].split(",")[0].strip()
            short_cite = f"{first_author} & {second} ({year})"
        else:
            short_cite = f"{first_author} ({year})"

        entries[key] = {
            "key": key,
            "author": author,
            "year": year,
            "title": fields.get("title", ""),
            "journal": fields.get("journal", ""),
            "doi": fields.get("doi", ""),
            "abstract": fields.get("abstract", ""),
            "keywords": fields.get("keywords", ""),
            "short_cite": short_cite,
        }

    logger.info(f"Parsed {len(entries)} BibTeX entries from {bib_path.name}")
    return entries


def _build_article_bib_mapping(
    articles: List[dict], bib_entries: Dict[str, dict],
) -> Dict[str, str]:
    """Map article keys to BibTeX keys. Direct match first, fuzzy fallback."""
    mapping: Dict[str, str] = {}
    bib_keys_set = set(bib_entries.keys())

    # Direct match
    for a in articles:
        akey = a.get("key", "")
        if akey and akey in bib_keys_set:
            mapping[akey] = akey

    # Fuzzy fallback for unmatched articles
    unmatched = [a for a in articles if a.get("key", "") not in mapping]
    if unmatched and bib_entries:
        try:
            from rapidfuzz import fuzz
            bib_titles = {k: v.get("title", "").lower() for k, v in bib_entries.items()}
            for a in unmatched:
                atitle = a.get("title", "").lower()
                if not atitle:
                    continue
                best_key, best_score = None, 0
                for bk, bt in bib_titles.items():
                    score = fuzz.token_sort_ratio(atitle, bt)
                    if score > best_score:
                        best_score = score
                        best_key = bk
                if best_key and best_score >= 80:
                    mapping[a.get("key", "")] = best_key
        except ImportError:
            logger.debug("rapidfuzz not available — skipping fuzzy bib matching")

    logger.info(f"Article-BibTeX mapping: {len(mapping)} matched out of {len(articles)}")
    return mapping


def _build_figure_registry() -> List[dict]:
    """Scan output directories for figures/visualizations."""
    registry: List[dict] = []
    fig_id = 0

    # Known filename → description map
    desc_map = {
        "bradford": "Bradford's Law of journal productivity zones",
        "lotka": "Lotka's Law of author productivity distribution",
        "temporal": "Temporal evolution of publications",
        "thematic_map": "Strategic diagram (thematic map) of keyword clusters",
        "cocitation": "Co-citation network of influential references",
        "keyword_cooccurrence": "Keyword co-occurrence network",
        "collaboration": "International collaboration network",
        "zipf": "Zipf's Law of word frequency distribution",
        "three_fields": "Three-fields plot (authors-keywords-sources)",
        "coupling": "Bibliographic coupling network",
        "authors_production": "Authors' production over time",
        "most_cited": "Most cited documents",
        "sources_dynamics": "Sources dynamics over time",
        "wordcloud": "Keyword word cloud",
        "co_authorship": "Co-authorship network",
        "historiograph": "Historiographic map of citation lineage",
        "price": "Price's Law of elite author productivity",
        "growth": "Annual publication growth rate",
        "heatmap": "Phase × category findings heatmap",
        "network": "Knowledge map finding connections network",
        "impact_score": "Impact score distribution of findings",
        "spectroscopy": "Spectroscopy lifecycle analysis",
        "leiden": "Leiden community structure",
    }

    # Also scan inductive and SOTA output directories
    inductive_dir = OUTPUT_DIR / "inductive"
    dirs_to_scan = [
        (FIGURES_DIR, "figure"),
        (PLOTLY_DIR, "interactive"),
        (VOSVIEWER_DIR, "vosviewer"),
        (CITESPACE_DIR, "citespace"),
        (NETWORKS_DIR, "network"),
        (KNOWLEDGE_MAP_DIR, "knowledge_map"),
        (inductive_dir, "inductive"),
        (SOTA_DIR, "sota"),
        (IMPACT_EVOLUTION_DIR, "impact"),
        (POPULATION_ANALYSIS_DIR, "population"),
        (SPECTROSCOPY_DIR, "spectroscopy"),
    ]

    for dirpath, fig_type in dirs_to_scan:
        if not dirpath.exists():
            continue
        for fpath in sorted(dirpath.iterdir()):
            if fpath.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".html", ".pdf"):
                fig_id += 1
                stem = fpath.stem.lower()
                # Find best description from map
                description = None
                for keyword, desc in desc_map.items():
                    if keyword in stem:
                        description = desc
                        break
                if not description:
                    description = stem.replace("_", " ").replace("-", " ").title()

                registry.append({
                    "id": f"Fig{fig_id}",
                    "filename": fpath.name,
                    "path": str(fpath),
                    "description": description,
                    "type": fig_type,
                    "suggested_label": f"Figure {fig_id}: {description}",
                })

    logger.info(f"Figure registry: {len(registry)} items from {len(dirs_to_scan)} directories")
    return registry


# ---------------------------------------------------------------------------
# VERBATIM_NUMBERS — tabla canonica por seccion, leida DIRECTAMENTE de los
# artefactos de output/ (no derivada de findings). Inyectada en el user
# prompt de Layer-B; el system prompt obliga a copiar las cifras LITERALES.
# Razon: el LLM, incluso con grounding correcto, parafrasea numeros
# ("17.86%" -> "~18%", "[10.71, 25.00]" -> "[12.1, 24.8]"). El verifier
# lo detecta, pero solo despues. Anclar literalmente reduce la divergencia
# manuscrito <-> output/ con cualquier modelo (incluido el barato).
# ---------------------------------------------------------------------------

def _build_verbatim_numbers_block(section_id: int,
                                   articles: Optional[List[dict]] = None) -> str:
    """Construye una tabla de cifras *verbatim* para una seccion de Results.

    Lee artefactos canonicos de output/ y entrega filas (indicador, valor
    LITERAL, IC95 si aplica, N efectivo, archivo origen). El bloque se pega
    en el user prompt antes de los findings, y el system prompt instruye al
    LLM a copiarlo sin reformular. Determinista, sin LLM, sin red.

    Devuelve cadena vacia para secciones cuyos numeros NO requieren anclaje
    (4, 5, 8, 9 son mas interpretativas) y un placeholder informativo en su
    lugar para que el LLM sepa que NO debe inventar cifras.
    """
    boot = _load_bootstrap_ci()
    impact = load_json(IMPACT_EVOLUTION_DIR / "impact_evolution_data.json") or {}

    rows: List[str] = []

    def _add(indicator: str, value: str, source: str,
             n: Optional[int] = None, note: str = "") -> None:
        n_part = f", N={n}" if n is not None else ""
        note_part = f" -- {note}" if note else ""
        rows.append(
            f"- {indicator} = {value} (source: {source}{n_part}){note_part}"
        )

    # --- Section 1: corpus profile and growth ---
    if section_id == 1:
        total_n = len(articles) if articles else None
        if total_n:
            _add("corpus total", f"{total_n} articles", "data/enriched_articles.json",
                 n=total_n, note="canonical corpus size; use this exact integer")
        # Descriptive report numbers (parsed lightly to keep things deterministic)
        desc_path = REPORTS_DIR / "descriptive_report.md"
        if desc_path.exists():
            try:
                txt = desc_path.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"Year range:\s*(\d{4})-(\d{4})", txt)
                if m:
                    _add("publication period", f"{m.group(1)}-{m.group(2)}",
                         "output/reports/descriptive_report.md")
                    # CAGR: only if both endpoints have year-counts that look right
                    yrs = dict(re.findall(r"-\s*(\d{4}):\s*(\d+)\s+articles", txt))
                    if m.group(1) in yrs and m.group(2) in yrs:
                        try:
                            start, end = int(yrs[m.group(1)]), int(yrs[m.group(2)])
                            n_years = int(m.group(2)) - int(m.group(1))
                            if start > 0 and end > 0 and n_years > 0:
                                cagr = ((end / start) ** (1 / n_years) - 1) * 100
                                _add("CAGR", f"{cagr:.1f}%",
                                     "computed from descriptive_report.md year counts",
                                     note=f"({m.group(1)}: {start} -> {m.group(2)}: {end})")
                        except Exception:
                            pass
                m = re.search(r"Total citations:\s*(\d+)", txt)
                if m:
                    _add("total citations", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"Mean citations:\s*([\d.]+)", txt)
                if m:
                    _add("mean citations/article", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"h-index:\s*(\d+)", txt)
                if m:
                    _add("corpus h-index", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"Total unique authors:\s*(\d+)", txt)
                if m:
                    _add("total unique authors", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"Total journals:\s*(\d+)", txt)
                if m:
                    _add("total journals", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"Countries represented:\s*(\d+)", txt)
                if m:
                    _add("countries represented", m.group(1),
                         "output/reports/descriptive_report.md")
                m = re.search(r"Institutions represented:\s*(\d+)", txt)
                if m:
                    _add("institutions represented", m.group(1),
                         "output/reports/descriptive_report.md")
            except Exception as e:
                logger.debug("verbatim section 1 parse: %s", e)

    # --- Section 2: intellectual structure (MNCS Leiden, modularity) ---
    elif section_id == 2:
        leiden_path = LEIDEN_DIR / "leiden_summary.md"
        if leiden_path.exists():
            try:
                txt = leiden_path.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"Corpus mean MNCS:\s*([\d.]+)", txt)
                if m:
                    _add("MNCS mean (Leiden, primary)", m.group(1),
                         "output/leiden/leiden_summary.md",
                         note="primary Leiden MNCS; do NOT confuse with the bootstrap cross-check in section 7")
                m = re.search(r"Articles above field mean.*?:\s*(\d+)\s*/\s*(\d+)", txt)
                if m:
                    _add("articles above field mean", f"{m.group(1)}/{m.group(2)}",
                         "output/leiden/leiden_summary.md",
                         n=int(m.group(2)))
                m = re.search(r"PP\(top 10%\):\s*([\d.]+)", txt)
                if m:
                    _add("PP(top 10%) Leiden", m.group(1),
                         "output/leiden/leiden_summary.md")
            except Exception as e:
                logger.debug("verbatim section 2 parse: %s", e)

    # --- Section 3: social structure (SCP/MCP) ---
    elif section_id == 3:
        # SCP/MCP via the canonical computer (the only source we trust here)
        try:
            from src.strategic_thematic_analysis import compute_scp_mcp
            summary = compute_scp_mcp(articles or []).get("summary", {})
            scp = summary.get("scp", 0)
            mcp = summary.get("mcp", 0)
            classified = summary.get("classified", 0)
            if classified:
                mcp_pct = (mcp / classified) * 100
                ci = boot.get("mcp_rate", {})
                if ci:
                    ci_lo = ci.get("ci_lo", 0) * 100
                    ci_hi = ci.get("ci_hi", 0) * 100
                    _add("MCP rate", f"{mcp_pct:.2f}% [95% CI {ci_lo:.2f}-{ci_hi:.2f}]",
                         "src.strategic_thematic_analysis.compute_scp_mcp + bootstrap_ci.json",
                         n=classified,
                         note="N is classifiable articles (with country data); do NOT divide by 126")
                else:
                    _add("MCP rate", f"{mcp_pct:.2f}%",
                         "src.strategic_thematic_analysis.compute_scp_mcp",
                         n=classified)
                _add("SCP count (single-country)", str(scp),
                     "src.strategic_thematic_analysis.compute_scp_mcp",
                     n=classified)
                _add("MCP count (multi-country)", str(mcp),
                     "src.strategic_thematic_analysis.compute_scp_mcp",
                     n=classified)
                unknown = summary.get("unknown_country", 0)
                if unknown:
                    _add("articles without country data", str(unknown),
                         "src.strategic_thematic_analysis.compute_scp_mcp",
                         note="excluded from SCP/MCP classification")
        except Exception as e:
            logger.debug("verbatim section 3 SCP/MCP failed: %s", e)

    # --- Section 6: gaps, population representativeness ---
    elif section_id == 6:
        pop = boot.get("median_population", {})
        if pop:
            _add("median participants N",
                 f"{pop.get('point', 0):.1f} [95% CI {pop.get('ci_lo', 0):.1f}-{pop.get('ci_hi', 0):.1f}]",
                 "output/reproducibility/bootstrap_ci.json#median_population",
                 n=pop.get("effective_n"),
                 note="median of population-size estimates; mean and min/max in 'extra'")
            extra = pop.get("extra", {})
            if extra:
                _add("mean participants N", f"{extra.get('mean', 0):.1f}",
                     "output/reproducibility/bootstrap_ci.json#median_population.extra",
                     n=pop.get("effective_n"))
                _add("min-max participants N",
                     f"{int(extra.get('min', 0))}-{int(extra.get('max', 0))}",
                     "output/reproducibility/bootstrap_ci.json#median_population.extra",
                     n=pop.get("effective_n"))

    # --- Section 7: impact and quality (FWCI, PP, APC, Price, Beauty) ---
    elif section_id == 7:
        # FWCI block (corpus point estimates + bootstrap IC95)
        fwci = impact.get("fwci", {})
        bfwci = boot.get("fwci", {})
        if fwci.get("fwci_mean") is not None:
            n_eff = fwci.get("n_articles_with_fwci")
            bm = bfwci.get("FWCI_mean", {})
            if bm:
                _add("FWCI mean",
                     f"{fwci['fwci_mean']:.3f} [95% CI {bm.get('ci_lo', 0):.2f}-{bm.get('ci_hi', 0):.2f}]",
                     "output/impact_evolution/impact_evolution_data.json#fwci.fwci_mean + bootstrap_ci.json",
                     n=n_eff)
            else:
                _add("FWCI mean", f"{fwci['fwci_mean']:.3f}",
                     "output/impact_evolution/impact_evolution_data.json#fwci.fwci_mean",
                     n=n_eff)
            bmd = bfwci.get("FWCI_median", {})
            if fwci.get("fwci_median") is not None and bmd:
                _add("FWCI median",
                     f"{fwci['fwci_median']:.3f} [95% CI {bmd.get('ci_lo', 0):.2f}-{bmd.get('ci_hi', 0):.2f}]",
                     "output/impact_evolution/impact_evolution_data.json#fwci.fwci_median + bootstrap_ci.json",
                     n=n_eff)
            babw = bfwci.get("pct_above_world_avg", {})
            if fwci.get("pct_above_1") is not None and babw:
                _add("% above world average (FWCI > 1)",
                     f"{fwci['pct_above_1']:.2f}% [95% CI {babw.get('ci_lo', 0)*100:.2f}-{babw.get('ci_hi', 0)*100:.2f}]",
                     "output/impact_evolution/impact_evolution_data.json#fwci.pct_above_1 + bootstrap_ci.json",
                     n=n_eff)
        # MNCS and PP top10 (bootstrap cross-check)
        mncs = boot.get("mncs_top10", {})
        if mncs:
            mm = mncs.get("MNCS_mean", {})
            pp10 = mncs.get("PP_top10_field", {})
            if mm:
                _add("MNCS bootstrap cross-check",
                     f"{mm.get('point', 0):.3f} [95% CI {mm.get('ci_lo', 0):.2f}-{mm.get('ci_hi', 0):.2f}]",
                     "output/reproducibility/bootstrap_ci.json#mncs_top10.MNCS_mean",
                     n=mm.get("effective_n"),
                     note="re-estimate with larger N than the Leiden primary; not a rival figure")
            if pp10:
                _add("PP(top 10%)",
                     f"{pp10.get('point', 0)*100:.2f}% [95% CI {pp10.get('ci_lo', 0)*100:.2f}-{pp10.get('ci_hi', 0)*100:.2f}]",
                     "output/reproducibility/bootstrap_ci.json#mncs_top10.PP_top10_field",
                     n=pp10.get("effective_n"),
                     note=f"absolute count: {pp10.get('n_top10', 0)} articles in the field's top decile")
        # APC
        adiff = boot.get("apc_difference", {})
        if adiff:
            am = adiff.get("apc_mean", {})
            nm = adiff.get("no_apc_mean", {})
            dm = adiff.get("diff_mean", {})
            if am:
                _add("APC-paid mean citations",
                     f"{am.get('point', 0):.2f} [95% CI {am.get('ci_lo', 0):.2f}-{am.get('ci_hi', 0):.2f}]",
                     "output/reproducibility/bootstrap_ci.json#apc_difference.apc_mean",
                     n=am.get("n"))
            if nm:
                _add("non-APC mean citations",
                     f"{nm.get('point', 0):.2f} [95% CI {nm.get('ci_lo', 0):.2f}-{nm.get('ci_hi', 0):.2f}]",
                     "output/reproducibility/bootstrap_ci.json#apc_difference.no_apc_mean",
                     n=nm.get("n"))
            if dm:
                _add("APC - non-APC citation gap",
                     f"{dm.get('point', 0):+.2f} [95% CI {dm.get('ci_lo', 0):+.2f}, {dm.get('ci_hi', 0):+.2f}]",
                     "output/reproducibility/bootstrap_ci.json#apc_difference.diff_mean",
                     note="IC95 crosses 0 -> not statistically distinguishable; report as exploratory")
            p_mw = adiff.get("mann_whitney_p_two_sided")
            if p_mw is not None:
                _add("Mann-Whitney p (APC vs non-APC)", f"{p_mw:.3f}",
                     "output/reproducibility/bootstrap_ci.json#apc_difference.mann_whitney_p_two_sided",
                     note="p > 0.05 -> non-significant; the citation premium is not real evidence")
        # Price Index
        price = impact.get("price_index", {})
        if price.get("price_index_median") is not None:
            _add("Price Index median", f"{price['price_index_median']:.1f}%",
                 "output/impact_evolution/impact_evolution_data.json#price_index.price_index_median",
                 n=price.get("n_articles"))
        # Top sleeping beauty
        sbs = (impact.get("beauty_coefficient", {}) or {}).get("top_sleeping_beauties", [])
        if sbs:
            top = sbs[0]
            _add("max Beauty Coefficient (top sleeping beauty)",
                 f"B={top.get('beauty_coefficient', 0):.2f}",
                 "output/impact_evolution/impact_evolution_data.json#beauty_coefficient.top_sleeping_beauties[0]",
                 note=(f"article '{top.get('key', '?')}', peak {top.get('peak_year', '?')}, "
                       f"{top.get('sleeping_years', 0)} dormant years"))

    if not rows:
        return (
            "(no canonical numerical anchors registered for this section -- "
            "use ONLY the findings list below; do not introduce numerical "
            "claims that are not present there)"
        )

    # Header lives in the user template (promptUserResultados.txt); the
    # block here is purely the data rows so the prompt is not redundant.
    return "\n".join(rows)


def _get_section_context(
    section_id: int,
    findings: List[dict],
    skeleton: dict,
    bib_entries: Dict[str, dict],
    article_bib_mapping: Dict[str, str],
    figure_registry: List[dict],
    top_n: int = 15,
    canonical_n: Optional[int] = None,
    articles: Optional[List[dict]] = None,
) -> dict:
    """Build context for a specific results section."""
    id_to_finding = {f["id"]: f for f in findings}
    sec_data = skeleton.get(section_id, {})
    sec_finding_ids = sec_data.get("findings", [])[:top_n]

    # Findings text
    lines = []
    all_cited_keys = set()
    finding_tags_combined = set()
    for fid in sec_finding_ids:
        f = id_to_finding.get(fid, {})
        tri_mark = " [TRIANGULATED]" if f.get("triangulation_score", 0) >= 2 else ""
        # Incluir description + cifras de evidence: antes solo se pasaba el
        # titulo -> el LLM no veia "Total 126 articles" y fabricaba el N.
        ev = f.get("evidence", {}) or {}
        ev_nums = "; ".join(
            f"{k}={v}" for k, v in ev.items()
            if isinstance(v, (int, float, bool))
            or (isinstance(v, str) and 0 < len(v) <= 60)
        )[:300]
        desc = (f.get("description", "") or "")[:240]
        lines.append(
            f"- [{fid}] {f.get('title', '')} "
            f"(impact={f.get('impact_score', 0):.2f}, "
            f"type={f.get('type', '')}, "
            f"category={f.get('category', '')}){tri_mark}"
            + (f"\n    Data: {desc}" if desc else "")
            + (f"\n    Numbers: {ev_nums}" if ev_nums else "")
        )
        # Collect BibTeX keys from related articles
        for akey in f.get("related_articles", []):
            bib_key = article_bib_mapping.get(akey, akey)
            if bib_key in bib_entries:
                all_cited_keys.add(bib_key)
        # Collect tags for keyword-based citation matching
        for tag in f.get("tags", []):
            if tag and len(tag) > 2:
                finding_tags_combined.add(tag.lower())

    # --- L2: seleccion de citas AMPLIA y por RELEVANCIA (no alfabetica) ---
    # Mapa de terminos topicos por seccion (reusado para citas y figuras).
    section_keywords = {
        1: ["temporal", "growth", "bradford", "lotka", "zipf", "price", "sources_dynamics",
            "annual", "production", "countries"],
        2: ["cocitation", "coupling", "historiograph", "spectroscopy", "leiden",
            "co_citation", "cocitation_map", "cocitation_journal"],
        3: ["collaboration", "co_authorship", "three_fields", "scp", "mcp",
            "coauthorship", "institutions", "countries_map"],
        4: ["keyword", "thematic_map", "wordcloud", "cooccurrence", "cluster",
            "inductive", "topic", "thematic_evolution", "theme"],
        5: ["burst", "frontier", "evolution", "emerging", "citespace", "timeline",
            "sota", "research_front"],
        6: ["gap", "population", "sota", "void", "direction", "declared"],
        7: ["impact", "cited", "leiden", "fwci", "sleeping", "citation_class"],
        8: ["heatmap", "network", "knowledge_map", "triangul", "sankey", "sunburst"],
        9: ["rdm", "archetype", "dynamics", "emergence", "manifold", "trajectory"],
    }
    sec_terms = [t for t in section_keywords.get(section_id, []) if len(t) > 3]

    # Puntua candidatos del .bib: (1) articulos citados directamente por los
    # findings (alta confianza) -> tope; (2) solape de tags de finding;
    # (3) terminos topicos de seccion (rescata §3/§7 sin finding-keys).
    cand_scores: Dict[str, float] = {
        k: 1000.0 for k in all_cited_keys if k in bib_entries
    }
    if bib_entries:
        for bk, be in bib_entries.items():
            blob = (
                str(be.get("keywords", "")) + " "
                + str(be.get("title", "")) + " "
                + str(be.get("abstract", ""))[:400]
            ).lower()
            if not blob.strip():
                continue
            tag_hits = sum(1 for t in finding_tags_combined if t and t in blob)
            sec_hits = sum(1 for t in sec_terms if t in blob)
            sc = tag_hits * 3.0 + sec_hits * 1.0
            if sc > 0:
                cand_scores[bk] = max(
                    cand_scores.get(bk, 0.0),
                    1000.0 if bk in all_cited_keys else sc,
                )

    # Determinista: score desc, desempate por clave asc. Cap amplio (25).
    ranked = sorted(cand_scores.keys(), key=lambda k: (-cand_scores[k], k))
    cited_keys = [k for k in ranked if k in bib_entries][:25]

    citation_lines = []
    for k in cited_keys:
        be = bib_entries[k]
        abstract_snippet = be.get("abstract", "")[:200]
        if abstract_snippet:
            abstract_snippet = f" — {abstract_snippet}..."
        citation_lines.append(
            f"  - \\cite{{{k}}} → {be['short_cite']}: "
            f"{be.get('title', '')[:100]}"
            f"{abstract_snippet}"
        )
    citations_text = "\n".join(citation_lines)

    # Section-relevant figures (reusa el mismo mapa topico)
    keywords = section_keywords.get(section_id, [])
    relevant_figs = []
    for fig in figure_registry:
        fname_lower = fig["filename"].lower()
        if any(kw in fname_lower for kw in keywords):
            relevant_figs.append(fig)
    relevant_figs = relevant_figs[:8]

    figures_text = "\n".join(
        f"  - [{fig['id']}] {fig['filename']}: {fig['description']}"
        for fig in relevant_figs
    )

    facts_hdr = ""
    if canonical_n:
        facts_hdr = (
            f"CORPUS FACTS (canonical — use these EXACT figures verbatim; "
            f"NEVER invent or alter totals): the corpus contains exactly "
            f"{canonical_n} articles. Any corpus-size statement MUST say "
            f"{canonical_n}.\n\n"
        )

    verbatim_block = _build_verbatim_numbers_block(section_id, articles)

    return {
        "findings_text": facts_hdr + "\n".join(lines),
        "available_citations": citations_text or "(No BibTeX citations available for this section)",
        "relevant_figures": figures_text or "(No figures identified for this section)",
        "verbatim_numbers": verbatim_block,
        "n_findings": len(sec_finding_ids),
        "n_citations": len(cited_keys),
        "n_figures": len(relevant_figs),
    }


def _log_model_recommendation(provider: str, model: Optional[str]) -> None:
    """Log recommendation for advanced reasoning models."""
    logger.info("=" * 60)
    logger.info("ENHANCED ACADEMIC DRAFT — Model Recommendation")
    logger.info("=" * 60)
    logger.info(
        "This feature generates a publication-ready academic draft "
        "across 8 interconnected results sections plus intro, methodology, "
        "and discussion proposals (11 LLM calls total)."
    )
    logger.info(
        "For best results, use an advanced reasoning model: "
        "deepseek-reasoner, claude-sonnet-4-20250514, o3-mini, gpt-4o"
    )
    logger.info(f"Current provider={provider}, model={model}")
    logger.info("Estimated cost: ~$0.50-2.00 USD for 11 LLM calls")
    logger.info("=" * 60)


def _generate_section_narrative(
    section_id: int,
    section_title: str,
    section_context: dict,
    themes: Optional[dict],
    provider: str,
    model: Optional[str],
    findings: Optional[List[dict]] = None,
    bib_entries: Optional[Dict[str, dict]] = None,
    language: str = "en",
    target_length: Optional[str] = None,
    canonical_n: Optional[int] = None,
) -> Optional[str]:
    """Generate narrative for a single results section (400-500 words).

    Uses two-layer prompt architecture:
    - System: loaded from promptMaestroResultados.txt
    - User: rendered from promptUserResultados.txt template
    """
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    # Build themes context
    themes_text = ""
    if themes and themes.get("cross_cutting_themes"):
        theme_items = [
            f"- {t['theme']} ({t.get('evidence_strength', 'N/A')})"
            for t in themes["cross_cutting_themes"]
        ]
        themes_text = "\nCross-cutting themes for reference:\n" + "\n".join(theme_items)

    # Load research proposal for context
    research_ctx = _load_research_context()
    research_block = ""
    if research_ctx:
        research_block = (
            "\n## Research context (from proposal — align narrative with this scope):\n"
            f"{research_ctx[:800]}\n"
        )

    # Render user template
    tl = target_length or _DEFAULT_TARGET_LENGTHS["results"]
    user_content = _render_user_template(
        PROMPT_USER_FILES["results"],
        fallback_template=(
            "## Section $section_id: $section_title\n\n"
            "## Verbatim numbers (copy literally — no paraphrase):\n$verbatim_numbers\n\n"
            "## Findings:\n$findings_text\n\n"
            "## Citations:\n$available_citations\n\n"
            "## Figures:\n$relevant_figures\n"
            "$themes_text\n$research_block\n\n"
            "Language: $language | Target: $target_length words\n"
            "Output ONLY the section text."
        ),
        section_id=section_id,
        section_title=section_title,
        verbatim_numbers=section_context.get(
            "verbatim_numbers",
            "(verbatim numbers block unavailable -- do not introduce numerical claims)",
        ),
        findings_text=section_context["findings_text"],
        available_citations=section_context["available_citations"],
        relevant_figures=section_context["relevant_figures"],
        themes_text=themes_text,
        research_block=research_block,
        language=language,
        target_length=tl,
    )

    # Build two-layer messages
    messages = _build_two_layer_messages(
        "results", user_content, language=language, target_length=tl,
    )

    try:
        response = client.chat(resolved_model, messages, max_tokens=2000, temperature=0.3)
        if not response:
            return None

        content = response.content

        # Orden: limpiar ANTES de verificar -> el verifier mide lo que se
        # entrega (no el crudo del LLM). (1) quita \cite fuera-de-bib;
        # (2) normaliza cicatrices; (3) ancla el TOTAL del corpus al n
        # canonico (anti-fabricacion, p.ej. el "148" inventado); (4) ancla
        # cifras canonicas (MCP, FWCI, PP, p-value, etc.) a su forma
        # literal del output/ -- red de seguridad contra parafrasis
        # numerica (modelos baratos redondean 17.86% -> ~18%).
        content = _strip_unknown_citations(content, bib_entries)
        content = _clean_citation_scars(content)
        content, _num_fixed = _anchor_corpus_number(content, canonical_n)
        content, _anchored_indicators = _anchor_canonical_numbers(content)

        # --- Hallucination control (sobre el texto YA saneado) ---
        if findings:
            verification = _verify_kmap_hallucinations(
                content, findings, bib_entries,
                context_label=f"section_{section_id}",
                canonical_n=canonical_n,
            )
            if _num_fixed:
                verification.setdefault("fabricated_metrics", []).append(
                    f"corpus_total_auto-corrected_to_{canonical_n}"
                )
            if _anchored_indicators:
                verification.setdefault("fabricated_metrics", []).extend(
                    f"canonical_anchor_applied:{lbl}" for lbl in _anchored_indicators
                )
            # Store verification in a discoverable way (returned as tuple metadata)
            content = (content, verification)

        return content
    except Exception as e:
        logger.warning(f"Section {section_id} narrative failed: {e}")
        return None


def _canonical_corpus_n(findings: List[dict]) -> Optional[int]:
    """Fuente UNICA del tamano del corpus: `evidence.total_articles` del
    finding corpus_profile (lo fija `_collect_from_descriptive` EN VIVO =
    len(articles)). Fallback a `evidence.n_articles`. Se usa para anclar el
    texto y para que el verifier detecte totales fabricados por el LLM."""
    for f in findings or []:
        ev = f.get("evidence", {}) or {}
        for k in ("total_articles", "n_articles"):
            v = ev.get(k)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _clean_citation_scars(text: str) -> str:
    """Normaliza huecos que deja la remocion determinista de `\\cite{}`
    (p.ej. 'by  and ', 'works of  (', ' ()'). Conservador."""
    if not text:
        return text
    t = text
    t = re.sub(r'\(\s*\)', '', t)
    t = re.sub(r'\(\s*;\s*', '(', t)
    t = re.sub(r'\s*;\s*\)', ')', t)
    t = re.sub(r'\bby\s+and\s+', 'by ', t, flags=re.IGNORECASE)
    t = re.sub(r'\bof\s+and\s+', 'of ', t, flags=re.IGNORECASE)
    t = re.sub(r'\b(works?|study|studies|reviews?)\s+of\s+\(',
               r'\1 (', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+([,;.])', r'\1', t)
    t = re.sub(r'[ \t]{2,}', ' ', t)
    return t


# Patrones INEQUIVOCOS de TOTAL del corpus (grupo 1=prefijo, 2=numero,
# 3=sufijo). Deliberadamente NO matchean subtotales legitimos como
# "14 articles with affiliation data", "73 studies use simulation" o
# "41 articles in 2025". Compartidos por _anchor_corpus_number (corrige) y
# _verify_kmap_hallucinations (detecta) -> una sola fuente, sin redundancia.
_UNIT = r'(?:articles|publications|studies|papers|records|documents)'
_CORPUS_TOTAL_PATTERNS = [
    re.compile(r'(corpus\D{0,40}?)(\d{1,5})(\s+' + _UNIT + r')',
               re.IGNORECASE),
    re.compile(r'(\b)(\d{1,5})(\s+' + _UNIT +
               r'\s+published\s+between\s+\d{4})', re.IGNORECASE),
    re.compile(r'((?:systematic\s+review|review)\s+identified\s+)'
               r'(\d{1,5})(\s+' + _UNIT + r')', re.IGNORECASE),
]


def _anchor_corpus_number(text: str, n: Optional[int]) -> tuple:
    """Ancla deterministamente el TOTAL del corpus al valor canonico `n`
    (solo afirmaciones inequivocas de corpus completo). (texto, cambiado)."""
    if not text or not n:
        return text, False
    changed = {"v": False}

    def _r(m):
        if m.group(2) != str(n):
            changed["v"] = True
            return f"{m.group(1)}{n}{m.group(3)}"
        return m.group(0)

    for rx in _CORPUS_TOTAL_PATTERNS:
        text = rx.sub(_r, text)
    return text, changed["v"]


# ---------------------------------------------------------------------------
# Anclaje canonico extendido (post-LLM, deterministico). Cada indicador tiene
# (a) patron de regex que matchea el contexto del LLM con su numero/IC, y
# (b) la cadena canonica VERBATIM que reemplaza la version parafraseada.
#
# Filosofia: el system prompt + verbatim block ya empujan al LLM a copiar
# literalmente. Este modulo es la RED DE SEGURIDAD para los casos en que el
# modelo aun redondea ("17.86%" -> "~18%") o reformula IC ("[10.71, 25.00]"
# -> "[10.7, 25.0]"). Solo dispara cuando el patron es INEQUIVOCO (el nombre
# del indicador esta a < ~40 chars del numero); nunca toca subtotales
# legitimos no relacionados con el indicador.
# ---------------------------------------------------------------------------

def _build_canonical_anchors() -> List[Tuple[re.Pattern, str, str]]:
    """Construye (pattern, canonical_value, label) por indicador.

    Lee bootstrap_ci.json + impact_evolution_data.json. Lazy: si Phase 6b
    no se ha corrido, el modulo devuelve solo los anclajes que pudo
    resolver (degradacion suave).
    """
    boot = _load_bootstrap_ci()
    impact = load_json(IMPACT_EVOLUTION_DIR / "impact_evolution_data.json") or {}
    anchors: List[Tuple[re.Pattern, str, str]] = []

    # --- MCP rate (Phase 3b + bootstrap) ---
    mcp = boot.get("mcp_rate", {})
    if mcp:
        pt = mcp.get("point", 0) * 100
        lo = mcp.get("ci_lo", 0) * 100
        hi = mcp.get("ci_hi", 0) * 100
        canonical = f"{pt:.2f}% [95% CI {lo:.2f}-{hi:.2f}]"
        # Patron: "MCP rate of <num>%" o "MCP rate is <num>%" o "MCP rate: <num>%"
        # con IC opcional (que sera sobrescrito tambien).
        rx = re.compile(
            r"(MCP\s+rate(?:\s+(?:of|is|was|stands\s+at|reaches|equals|=))?\s*[:,]?\s*)"
            r"(~?\s*\d{1,2}(?:\.\d{1,3})?\s*%)"
            r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
            re.IGNORECASE,
        )
        anchors.append((rx, canonical, "mcp_rate"))
        # Tambien "X% multi-country" cuando es claramente el corpus-level MCP.
        rx2 = re.compile(
            r"(\b)(~?\s*\d{1,2}(?:\.\d{1,3})?\s*%)"
            r"(\s+multi[-\s]country\b)",
            re.IGNORECASE,
        )
        anchors.append((rx2, f"{pt:.2f}% multi-country", "mcp_rate_inline"))

    # --- FWCI mean/median/% above 1 (Phase 6 + bootstrap) ---
    fwci_data = impact.get("fwci", {})
    bfwci = boot.get("fwci", {})
    if fwci_data and bfwci:
        fwci_mean = fwci_data.get("fwci_mean")
        bm = bfwci.get("FWCI_mean", {})
        if fwci_mean is not None and bm:
            can = f"{fwci_mean:.3f} [95% CI {bm.get('ci_lo', 0):.2f}-{bm.get('ci_hi', 0):.2f}]"
            rx = re.compile(
                r"(FWCI\s+mean(?:\s+(?:of|is|was|=))?\s*[:,]?\s*)"
                r"(~?\s*\d{1,3}(?:\.\d{1,3})?)"
                r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
                re.IGNORECASE,
            )
            anchors.append((rx, can, "fwci_mean"))
            rx2 = re.compile(
                r"(mean\s+FWCI(?:\s+(?:of|is|=))?\s*[:,]?\s*)"
                r"(~?\s*\d{1,3}(?:\.\d{1,3})?)"
                r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
                re.IGNORECASE,
            )
            anchors.append((rx2, can, "fwci_mean_inv"))
        fwci_med = fwci_data.get("fwci_median")
        bmd = bfwci.get("FWCI_median", {})
        if fwci_med is not None and bmd:
            can = f"{fwci_med:.3f} [95% CI {bmd.get('ci_lo', 0):.2f}-{bmd.get('ci_hi', 0):.2f}]"
            rx = re.compile(
                r"(FWCI\s+median(?:\s+(?:of|is|was|=))?\s*[:,]?\s*)"
                r"(~?\s*\d{1,3}(?:\.\d{1,3})?)"
                r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
                re.IGNORECASE,
            )
            anchors.append((rx, can, "fwci_median"))
        pct = fwci_data.get("pct_above_1")
        babw = bfwci.get("pct_above_world_avg", {})
        if pct is not None and babw:
            can = (f"{pct:.2f}% [95% CI {babw.get('ci_lo', 0)*100:.2f}-"
                   f"{babw.get('ci_hi', 0)*100:.2f}]")
            rx = re.compile(
                r"((?:%\s+above\s+(?:the\s+)?world\s+average|"
                r"percentage\s+above\s+(?:the\s+)?world\s+average|"
                r"FWCI\s*>\s*1)(?:\s*[:,]\s*|\s+(?:is|of|=)\s+))"
                r"(~?\s*\d{1,2}(?:\.\d{1,3})?\s*%)"
                r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
                re.IGNORECASE,
            )
            anchors.append((rx, can, "pct_above_world_avg"))

    # --- PP(top 10%) (Phase 6b) ---
    pp10 = (boot.get("mncs_top10", {}) or {}).get("PP_top10_field", {})
    if pp10:
        pt = pp10.get("point", 0) * 100
        lo = pp10.get("ci_lo", 0) * 100
        hi = pp10.get("ci_hi", 0) * 100
        can = f"{pt:.2f}% [95% CI {lo:.2f}-{hi:.2f}]"
        rx = re.compile(
            r"(PP\s*\(\s*top\s+10\s*%\s*\)(?:\s*(?:of|is|was|=))?\s*[:,]?\s*)"
            r"(~?\s*\d{1,2}(?:\.\d{1,3})?\s*%)"
            r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
            re.IGNORECASE,
        )
        anchors.append((rx, can, "pp_top10"))

    # --- MNCS bootstrap cross-check (NOT the Leiden primary) ---
    mncs_b = (boot.get("mncs_top10", {}) or {}).get("MNCS_mean", {})
    if mncs_b:
        pt = mncs_b.get("point", 0)
        lo = mncs_b.get("ci_lo", 0)
        hi = mncs_b.get("ci_hi", 0)
        can = f"{pt:.3f} [95% CI {lo:.2f}-{hi:.2f}]"
        rx = re.compile(
            r"(MNCS\s+bootstrap\s+cross[-\s]check(?:\s+(?:of|is|=))?\s*[:,]?\s*)"
            r"(~?\s*\d{1,3}(?:\.\d{1,3})?)"
            r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
            re.IGNORECASE,
        )
        anchors.append((rx, can, "mncs_crosscheck"))

    # --- Mann-Whitney p (APC) ---
    adiff = boot.get("apc_difference", {})
    if adiff and adiff.get("mann_whitney_p_two_sided") is not None:
        p = adiff["mann_whitney_p_two_sided"]
        can = f"{p:.3f}"
        rx = re.compile(
            r"(Mann[-\s]Whitney\s*(?:U\s*)?(?:test\s*)?p(?:[-\s]?value)?\s*[:=]?\s*)"
            r"(~?\s*\d?\.\d{1,4})",
            re.IGNORECASE,
        )
        anchors.append((rx, can, "mw_p"))

    # --- Median participants N (Phase 6b) ---
    pop = boot.get("median_population", {})
    if pop:
        pt = pop.get("point", 0)
        lo = pop.get("ci_lo", 0)
        hi = pop.get("ci_hi", 0)
        can = f"{pt:.1f} [95% CI {lo:.1f}-{hi:.1f}]"
        # Acepta variantes "median participants", "median sample size",
        # "median participants N", "median number of participants" y
        # opcionalmente "is/of/=/was" antes del numero.
        rx = re.compile(
            r"(median\s+(?:number\s+of\s+)?(?:participants|sample\s+size)"
            r"(?:\s+N)?"
            r"(?:\s+(?:of|is|was|equals|=))?"
            r"\s*[:,]?\s*)"
            r"(~?\s*\d{1,4}(?:\.\d{1,2})?)"
            r"(\s*(?:\[[^\]]*\]|\([^)]*CI[^)]*\))?)",
            re.IGNORECASE,
        )
        anchors.append((rx, can, "median_pop"))

    # --- Price Index median (Phase 6) ---
    price = impact.get("price_index", {})
    if price.get("price_index_median") is not None:
        can = f"{price['price_index_median']:.1f}%"
        # "Price Index", "Price Index median", con "is/of/=/was" opcional.
        rx = re.compile(
            r"(Price\s+Index"
            r"(?:\s+median)?"
            r"(?:\s+(?:of|is|was|equals|=))?"
            r"\s*[:,]?\s*)"
            r"(~?\s*\d{1,2}(?:\.\d{1,2})?\s*%)",
            re.IGNORECASE,
        )
        anchors.append((rx, can, "price_index"))

    return anchors


def _anchor_canonical_numbers(text: str) -> Tuple[str, List[str]]:
    """Reescribe cifras parafraseadas a su forma canonica del output/.

    Devuelve (texto, lista de indicadores normalizados). Es la red de
    seguridad final entre el LLM y el archivo persistido: aun con el
    verbatim block y el system prompt anti-parafrasis, modelos baratos
    aproximan ("17.86%" -> "~18%") y este modulo lo corrige.

    No tira sentencias enteras; solo sobrescribe el numero (y, si esta
    presente, el IC que lo sigue) hasta dejar la cadena canonica.
    """
    if not text:
        return text, []
    anchors = _build_canonical_anchors()
    fired: List[str] = []
    for rx, canonical, label in anchors:
        def _r(m, _can=canonical, _lbl=label):
            head = m.group(1)
            return f"{head}{_can}"
        new_text, n = rx.subn(_r, text)
        if n > 0 and new_text != text:
            fired.append(f"{label}x{n}")
        text = new_text
    return text, fired


# Patrones de referencias a artefactos internos del pipeline. Estas referencias
# no son verificables por un revisor externo y, por convencion editorial Q1, no
# deben aparecer en el cuerpo de Results/Discussion del manuscrito. La logica
# del pipeline (metricas, parametros, replicabilidad) debe describirse en
# Methods, no senalando a ficheros del repositorio. Patrones inequivocos:
_INTERNAL_ARTIFACT_PATTERNS = [
    # Referencia entre parentesis con archivo del pipeline + opcional seccion.
    # Captura tanto "(`foo.md` §3)" como "(foo_report.md §1)" sin backticks.
    re.compile(r"\(\s*`?[A-Za-z0-9_./-]+\.(?:json|md|csv)`?[^)]*\)"),
    # Path estilo "output/foo/bar.json" o "output/foo.md" suelto; opcionalmente
    # con sufijo JSON-path ".json:key.subkey".
    re.compile(r"\boutput/[A-Za-z0-9_./-]+\.(?:json|md|csv|png|html|txt)(?::[\w.\[\]-]+)?\b"),
    # Backtick aislado a un archivo del pipeline: "`bla_data.json`"
    re.compile(r"`[A-Za-z0-9_./-]+\.(?:json|md|csv)`"),
    # Referencia a llaves de phase8 JSON path-style: ".json:key.subkey"
    re.compile(r"\.json:[\w.\[\]]+"),
    # Frases tipo "as shown in foo_report.md" o "see foo_data.json"
    re.compile(r"(?:see|as\s+shown\s+in|as\s+described\s+in|reported\s+in)\s+[A-Za-z0-9_./-]+\.(?:json|md|csv)\b",
               re.IGNORECASE),
]

# Patrones de F-codes en prosa (los IDs viven en knowledge_map_data.json, no
# en texto user-facing): elimina [Fxxx], (Fxxx, Fxxx, ...) y referencias en
# prosa tipo "theme F005", "finding F012". Conservador: no toca cosas como
# F-1, F1, ni texto fuera de patron Fxxx.
_FCODE_PATTERNS = [
    re.compile(r"\[\s*F\d{3}\s*\]"),
    re.compile(r"\(\s*F\d{3}(?:\s*,\s*F\d{3})*\s*\)"),
    # F-code precedido por palabra-articulo o sustantivo de hallazgo
    re.compile(r"\b(?:theme|finding|node|item|code|cluster|gap|axis)\s+F\d{3}\b",
               re.IGNORECASE),
    # F-code suelto al final de palabra; ejemplo "Theme F005 also appears"
    # -> capturamos "F005" si va precedido por whitespace y seguido por whitespace+letra.
    re.compile(r"\s+F\d{3}\b"),
]


def _sanitize_for_publication(text: str,
                              bib_entries: Optional[Dict[str, dict]] = None) -> str:
    """Capa final de sanitizado del texto user-facing producido por Phase 8.

    Objetivo Q1: ningun manuscrito final debe contener (a) referencias a
    ficheros internos del pipeline, ni (b) F-codes leakeados del finding-set.

    Es deterministica y se aplica DESPUES de la verificacion anti-alucinacion;
    asi el verifier reporta sobre el contenido bruto del LLM (medicion fiel)
    pero el archivo que persistimos ya esta limpio para entregar.
    """
    if not text:
        return text
    t = text
    # 1) Referencias a archivos internos -> se eliminan completamente.
    for rx in _INTERNAL_ARTIFACT_PATTERNS:
        t = rx.sub("", t)
    # 2) F-codes en prosa -> se eliminan; la trazabilidad vive en knowledge_map_data.json.
    for rx in _FCODE_PATTERNS:
        t = rx.sub(" ", t)
    # 3) Citas fuera-de-bib (defensa en profundidad; ya lo hace _strip_unknown_citations).
    if bib_entries is not None:
        t = _strip_unknown_citations(t, bib_entries)
    # 4) Cicatrices: parentesis vacios, dobles espacios, comas huerfanas.
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\(\s*[,;]\s*", "(", t)
    t = re.sub(r"\s+([,;.])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n[ \t]+\n", "\n\n", t)
    return t


def _strip_unknown_citations(text: str,
                             bib_entries: Optional[Dict[str, dict]]) -> str:
    """L3#1: elimina claves \\cite{} ausentes del .bib (determinista).

    `\\cite{A,B,C}` conserva solo claves validas; si ninguna lo es, se
    elimina el `\\cite{}` entero. Capa de defensa: garantiza que NINGUN
    entregable (results_draft, proposals, narrative) cite fuera de
    resultados.bib aunque el LLM lo intente."""
    if not text or not bib_entries:
        return text
    valid = set(bib_entries.keys())

    def _repl(m):
        kept = [k.strip() for k in m.group(1).split(",")
                if k.strip() in valid]
        return "\\cite{" + ",".join(kept) + "}" if kept else ""

    return re.sub(r"\\cite\{([^}]*)\}", _repl, text)


def generate_enhanced_results(
    findings: List[dict],
    themes: Optional[dict],
    skeleton: dict,
    bib_entries: Dict[str, dict],
    figure_registry: List[dict],
    article_bib_mapping: Dict[str, str],
    provider: str = "auto",
    model: Optional[str] = None,
    language: str = "en",
    target_length: Optional[str] = None,
    articles: Optional[List[dict]] = None,
) -> Optional[str]:
    """Generate full enhanced Results section (8 subsections + synthesis).

    `articles` is the enriched corpus; used by _build_verbatim_numbers_block
    to compute SCP/MCP canonically (and to anchor the total N). Optional for
    backward compatibility, but strongly recommended (the verbatim block for
    section 3 is empty without it).
    """
    sections_md = ["## Results\n"]
    total_words = 0
    all_verifications = []
    canonical_n = _canonical_corpus_n(findings)  # fuente unica del N

    for sec_id in sorted(RESULTS_SECTIONS.keys()):
        sec_title = RESULTS_SECTIONS[sec_id]
        logger.info(f"  Generating section {sec_id}/8: {sec_title}")

        ctx = _get_section_context(
            sec_id, findings, skeleton, bib_entries,
            article_bib_mapping, figure_registry,
            canonical_n=canonical_n,
            articles=articles,
        )

        if ctx["n_findings"] == 0:
            logger.info(f"    Section {sec_id}: no findings — skipping")
            sections_md.append(f"\n### {sec_id}. {sec_title}\n\n*No findings available for this section.*\n")
            continue

        result = _generate_section_narrative(
            sec_id, sec_title, ctx, themes, provider, model,
            findings=findings, bib_entries=bib_entries,
            language=language, target_length=target_length,
            canonical_n=canonical_n,
        )

        # Handle tuple (narrative, verification) from hallucination control
        if isinstance(result, tuple):
            narrative, verification = result
            all_verifications.append(verification)
        else:
            narrative = result

        if narrative:
            word_count = len(narrative.split())
            total_words += word_count
            sections_md.append(f"\n### {sec_id}. {sec_title}\n\n{narrative}\n")
            logger.info(f"    Section {sec_id}: {word_count} words generated")
        else:
            sections_md.append(
                f"\n### {sec_id}. {sec_title}\n\n"
                f"*[Section generation failed — please regenerate with an alternative model]*\n"
            )
            logger.warning(f"    Section {sec_id}: generation failed")

    # Synthesis closing paragraph
    if themes and themes.get("meta_observation"):
        sections_md.append(
            f"\n### Synthesis\n\n{themes['meta_observation']}\n"
        )

    # Figure/Table index
    if figure_registry:
        sections_md.append("\n---\n\n### Figure and Visualization Index\n")
        for fig in figure_registry:
            sections_md.append(f"- **{fig['id']}**: {fig['suggested_label']} (`{fig['filename']}`)")
        sections_md.append("")

    # --- Hallucination control summary ---
    if all_verifications:
        total_flags = sum(v.get("total_hallucination_flags", 0) for v in all_verifications)
        total_ids_ok = sum(len(v.get("finding_ids_referenced", [])) for v in all_verifications)
        total_ids_bad = sum(len(v.get("finding_ids_hallucinated", [])) for v in all_verifications)
        total_cites_ok = sum(len(v.get("citations_referenced", [])) for v in all_verifications)
        total_cites_bad = sum(len(v.get("citations_hallucinated", [])) for v in all_verifications)
        # L3#2: promediar SOLO secciones aplicables (con citas o finding
        # refs). Las secciones de sintesis sin nada que fundamentar
        # (grounding 0.0, 0 flags) no deben arrastrar el promedio ni el
        # estado. status VERIFIED exige ademas flags==0 (honesto).
        applicable = [
            v for v in all_verifications
            if v.get("citations_referenced") or v.get("finding_ids_referenced")
        ]
        denom = applicable if applicable else all_verifications
        avg_grounding = sum(v.get("grounding_score", 0) for v in denom) / len(denom)
        status = (
            "VERIFIED" if (avg_grounding >= 0.8 and total_flags == 0)
            else "WARNING" if avg_grounding >= 0.5
            else "LOW GROUNDING"
        )

        sections_md.append("\n---\n\n### Hallucination Control Report\n")
        sections_md.append(f"| Metric | Value |")
        sections_md.append(f"|--------|-------|")
        sections_md.append(f"| Sections verified | {len(all_verifications)} |")
        sections_md.append(
            f"| Applicable (cited) sections | {len(applicable)}/{len(all_verifications)} |"
        )
        sections_md.append(f"| Avg grounding (applicable) | {avg_grounding:.0%} |")
        sections_md.append(f"| Finding IDs verified | {total_ids_ok} |")
        sections_md.append(f"| Finding IDs hallucinated | {total_ids_bad} |")
        sections_md.append(f"| Citations verified | {total_cites_ok} |")
        sections_md.append(f"| Citations hallucinated | {total_cites_bad} |")
        sections_md.append(f"| Total flags | {total_flags} |")
        sections_md.append(f"| Status | **{status}** |")
        sections_md.append("")

        logger.info(
            f"  Enhanced hallucination control: grounding(applicable)="
            f"{avg_grounding:.0%} over {len(applicable)}/{len(all_verifications)} "
            f"sections, flags={total_flags}, IDs ok={total_ids_ok}/bad={total_ids_bad}, "
            f"cites ok={total_cites_ok}/bad={total_cites_bad}"
        )

        # Save verification data
        verif_path = KNOWLEDGE_MAP_DIR / "hallucination_control_enhanced.json"
        save_json({
            "sections": all_verifications,
            "summary": {
                "avg_grounding_score": round(avg_grounding, 2),
                "avg_grounding_basis": "applicable_sections_only",
                "applicable_sections": len(applicable),
                "sections_total": len(all_verifications),
                "total_flags": total_flags,
                "finding_ids_verified": total_ids_ok,
                "finding_ids_hallucinated": total_ids_bad,
                "citations_verified": total_cites_ok,
                "citations_hallucinated": total_cites_bad,
                "verification_status": status,
            },
        }, verif_path)

    full_md = "\n".join(sections_md)
    total_words = len(full_md.split())

    # Save
    KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = KNOWLEDGE_MAP_DIR / "knowledge_map_results_draft.md"
    full_md = _strip_unknown_citations(full_md, bib_entries)
    full_md = _clean_citation_scars(full_md)
    full_md, _ = _anchor_corpus_number(full_md, canonical_n)
    full_md = _sanitize_for_publication(full_md, bib_entries)
    out_path.write_text(full_md, encoding="utf-8")
    logger.info(f"Enhanced results draft: {total_words} words → {out_path}")

    return full_md


def generate_introduction_proposal(
    findings: List[dict],
    themes: Optional[dict],
    bib_entries: Dict[str, dict],
    articles: List[dict],
    provider: str = "auto",
    model: Optional[str] = None,
    skeleton: Optional[dict] = None,
    language: str = "en",
    target_length: Optional[str] = None,
) -> Optional[str]:
    """Generate introduction STRUCTURE PLAN based on actual results.

    Uses two-layer prompt architecture:
    - System: loaded from promptMaestroIntroduccion.txt
    - User: rendered from promptUserIntroduccion.txt template
    """
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    # Build evidence summary (used ONLY to inform the plan, NOT to dominate it)
    evidence = _build_results_evidence(findings, skeleton or {})

    n_articles = len(articles)
    years = [a.get("year", 0) for a in articles if a.get("year")]
    year_range = f"{min(years)}-{max(years)}" if years else "N/A"
    n_sources = len(set(a.get("journal", "") for a in articles if a.get("journal")))

    # Minimal results summary — only corpus-level facts to motivate, not dominate
    corpus_facts = f"Corpus: {n_articles} articles, {year_range}, {n_sources} journals."
    growth_f = [f for f in findings if f.get("type") == "cagr_trend"]
    if growth_f:
        corpus_facts += f" Growth: {growth_f[0].get('title', '')}."
    collab_f = [f for f in findings if f.get("type") == "scp_mcp_pattern"]
    if collab_f:
        corpus_facts += f" Collaboration: {collab_f[0].get('title', '')}."
    theme_f = [f for f in findings if f.get("type") == "inductive_theme"]
    if theme_f:
        corpus_facts += f" {len(theme_f)} inductive themes identified."

    # What the 8 results sections actually cover
    sections_covered = []
    for sid in sorted(evidence.keys()):
        ev = evidence[sid]
        if ev["has_data"]:
            sections_covered.append(f"S{sid}: {ev['title']} ({ev['n_findings']} findings)")

    themes_text = ""
    if themes and themes.get("cross_cutting_themes"):
        themes_text = "\n".join(
            f"- {t['theme']} ({t.get('evidence_strength', '')})"
            for t in themes["cross_cutting_themes"]
        )

    research_ctx = _load_research_context()

    # Render user template
    tl = target_length or _DEFAULT_TARGET_LENGTHS["introduction"]
    user_content = _render_user_template(
        PROMPT_USER_FILES["introduction"],
        fallback_template=(
            "## Research proposal:\n$research_context\n\n"
            "## Corpus facts:\n$corpus_facts\n\n"
            "## Sections covered:\n$sections_covered\n\n"
            "## Themes:\n$themes_text\n\n"
            "Generate a structural plan for the Introduction.\n"
            "Language: $language | Target: $target_length words"
        ),
        research_context=research_ctx[:1200] if research_ctx else "(not available — infer from corpus data below)",
        corpus_facts=corpus_facts,
        sections_covered=chr(10).join(sections_covered),
        themes_text=themes_text or "(not yet generated)",
        language=language,
        target_length=tl,
    )

    # Build two-layer messages
    messages = _build_two_layer_messages(
        "introduction", user_content, language=language, target_length=tl,
    )

    try:
        response = client.chat(resolved_model, messages, max_tokens=4000, temperature=0.3)
        if not response:
            return None

        content = response.content

        # --- Hallucination control ---
        verification = _verify_kmap_hallucinations(
            content, findings, bib_entries, context_label="introduction_plan",
        )
        content += (
            f"\n\n---\n\n*Hallucination control: grounding={verification['grounding_score']:.0%}, "
            f"flags={verification['total_hallucination_flags']}*\n"
        )

        KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = KNOWLEDGE_MAP_DIR / "knowledge_map_introduction_proposal.md"
        content = _strip_unknown_citations(content, bib_entries)
        content = _sanitize_for_publication(content, bib_entries)
        out_path.write_text(content, encoding="utf-8")
        logger.info(f"Introduction plan: {len(content.split())} words → {out_path}")
        return content
    except Exception as e:
        logger.warning(f"Introduction plan generation failed: {e}")
        return None


def generate_methodology_proposal(
    findings: List[dict],
    bib_entries: Dict[str, dict],
    articles: List[dict],
    provider: str = "auto",
    model: Optional[str] = None,
    skeleton: Optional[dict] = None,
    language: str = "en",
    target_length: Optional[str] = None,
) -> Optional[str]:
    """Generate methodology STRUCTURE PLAN based on actual pipeline phases used.

    Uses two-layer prompt architecture:
    - System: loaded from promptMaestroMetodologia.txt
    - User: rendered from promptUserMetodologia.txt template
    """
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    evidence = _build_results_evidence(findings, skeleton or {})

    n_articles = len(articles)
    years = [a.get("year", 0) for a in articles if a.get("year")]
    year_range = f"{min(years)}-{max(years)}" if years else "N/A"
    n_findings = len(findings)
    n_tri = sum(1 for f in findings if f.get("triangulation_score", 0) >= 2)
    active_phases = sorted(set(f.get("source_phase", "") for f in findings))

    research_ctx = _load_research_context()
    search_string_block = ""
    if research_ctx:
        import re as _re
        search_match = _re.search(r'```\s*\n(.*?)```', research_ctx, _re.DOTALL)
        if search_match:
            search_string_block = f"\n## Original search string from proposal:\n```\n{search_match.group(1).strip()}\n```\n"

    # Which sections actually have findings (= which methods were used)
    methods_used = []
    for sid in sorted(evidence.keys()):
        ev = evidence[sid]
        if ev["has_data"]:
            methods_used.append(f"- S{sid} {ev['title']}: {ev['n_findings']} findings from phases {', '.join(ev['phases'])}")

    # Render user template
    tl = target_length or _DEFAULT_TARGET_LENGTHS["methodology"]
    user_content = _render_user_template(
        PROMPT_USER_FILES["methodology"],
        fallback_template=(
            "## Research proposal:\n$research_context\n$search_string_block\n"
            "## Study parameters:\n- Corpus: $n_articles articles, $year_range\n"
            "- Findings: $n_findings, triangulated: $n_triangulated\n"
            "- Phases: $active_phases\n\n"
            "## Methods used:\n$methods_used\n\n"
            "Generate a structural plan for the Methodology.\n"
            "Language: $language | Target: $target_length words"
        ),
        research_context=research_ctx[:600] if research_ctx else "(not available)",
        search_string_block=search_string_block,
        n_articles=n_articles,
        year_range=year_range,
        n_findings=n_findings,
        n_triangulated=n_tri,
        active_phases=", ".join(active_phases),
        methods_used=chr(10).join(methods_used),
        language=language,
        target_length=tl,
    )

    # Build two-layer messages
    messages = _build_two_layer_messages(
        "methodology", user_content, language=language, target_length=tl,
    )

    try:
        response = client.chat(resolved_model, messages, max_tokens=4000, temperature=0.3)
        if not response:
            return None

        content = response.content
        verification = _verify_kmap_hallucinations(
            content, findings, context_label="methodology_plan",
        )
        content += (
            f"\n\n---\n\n*Hallucination control: grounding={verification['grounding_score']:.0%}, "
            f"flags={verification['total_hallucination_flags']}*\n"
        )

        KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = KNOWLEDGE_MAP_DIR / "knowledge_map_methodology_proposal.md"
        content = _strip_unknown_citations(content, bib_entries)
        content = _sanitize_for_publication(content, bib_entries)
        out_path.write_text(content, encoding="utf-8")
        logger.info(f"Methodology plan: {len(content.split())} words → {out_path}")
        return content
    except Exception as e:
        logger.warning(f"Methodology plan generation failed: {e}")
        return None


def generate_discussion_proposal(
    findings: List[dict],
    themes: Optional[dict],
    bib_entries: Dict[str, dict],
    provider: str = "auto",
    model: Optional[str] = None,
    skeleton: Optional[dict] = None,
    language: str = "en",
    target_length: Optional[str] = None,
) -> Optional[str]:
    """Generate discussion STRUCTURE PLAN grounded in actual results.

    Uses two-layer prompt architecture:
    - System: loaded from promptMaestroDiscusion.txt
    - User: rendered from promptUserDiscusion.txt template
    """
    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    evidence = _build_results_evidence(findings, skeleton or {})

    # Build per-section result summaries for discussion grounding
    results_for_discussion = []
    for sid in sorted(evidence.keys()):
        ev = evidence[sid]
        if not ev["has_data"]:
            continue
        top3 = ev["top_findings"][:3]
        fstr = "; ".join(
            f"[{f['id']}] {f.get('title', '')[:50]} ({f.get('category', '')})"
            for f in top3
        )
        results_for_discussion.append(
            f"- S{sid} {ev['title']}: {ev['n_findings']} findings — {fstr}"
        )

    themes_text = ""
    if themes and themes.get("cross_cutting_themes"):
        themes_text = "\n".join(
            f"- {t['theme']} ({t.get('evidence_strength', '')}): {t.get('rationale', '')[:120]}"
            for t in themes["cross_cutting_themes"]
        )

    # Gaps found (from section 6)
    gaps = evidence.get(6, {}).get("top_findings", [])
    gaps_text = "\n".join(
        f"- [{f['id']}] {f.get('title', '')[:80]}" for f in gaps[:5]
    ) if gaps else "(no gaps identified)"

    # Fronts found (from section 5)
    fronts = evidence.get(5, {}).get("top_findings", [])
    fronts_text = "\n".join(
        f"- [{f['id']}] {f.get('title', '')[:80]}" for f in fronts[:5]
    ) if fronts else "(no fronts identified)"

    research_ctx = _load_research_context()

    # Render user template
    tl = target_length or _DEFAULT_TARGET_LENGTHS["discussion"]
    user_content = _render_user_template(
        PROMPT_USER_FILES["discussion"],
        fallback_template=(
            "## Research proposal:\n$research_context\n\n"
            "## Results:\n$results_for_discussion\n\n"
            "## Themes:\n$themes_text\n\n"
            "## Gaps:\n$gaps_text\n\n"
            "## Fronts:\n$fronts_text\n\n"
            "Generate a structural plan for the Discussion.\n"
            "Language: $language | Target: $target_length words"
        ),
        research_context=research_ctx[:600] if research_ctx else "(not available)",
        results_for_discussion=chr(10).join(results_for_discussion),
        themes_text=themes_text or "(none yet)",
        gaps_text=gaps_text,
        fronts_text=fronts_text,
        language=language,
        target_length=tl,
    )

    # Build two-layer messages
    messages = _build_two_layer_messages(
        "discussion", user_content, language=language, target_length=tl,
    )

    try:
        response = client.chat(resolved_model, messages, max_tokens=4000, temperature=0.3)
        if not response:
            return None

        content = response.content
        verification = _verify_kmap_hallucinations(
            content, findings, bib_entries, context_label="discussion_plan",
        )
        content += (
            f"\n\n---\n\n*Hallucination control: grounding={verification['grounding_score']:.0%}, "
            f"flags={verification['total_hallucination_flags']}*\n"
        )

        KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = KNOWLEDGE_MAP_DIR / "knowledge_map_discussion_proposal.md"
        content = _strip_unknown_citations(content, bib_entries)
        content = _sanitize_for_publication(content, bib_entries)
        out_path.write_text(content, encoding="utf-8")
        logger.info(f"Discussion plan: {len(content.split())} words → {out_path}")
        return content
    except Exception as e:
        logger.warning(f"Discussion plan generation failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Web-enhanced verification via Kimi Formula tools
# ---------------------------------------------------------------------------

def _web_verify_themes(
    themes: dict,
    findings: List[dict],
    formula_tools: "KimiFormulaTools",
    provider: str,
    model: Optional[str],
) -> Optional[dict]:
    """Use Kimi Formula web search to verify cross-cutting themes.

    For each theme, asks the LLM (with web search tool) to find supporting
    or contradicting evidence from recent literature. Returns verification
    results with web sources.
    """
    from src.llm_client import LLMClient

    client, resolved_model = _get_kmap_llm_client(provider, model)
    if not client:
        return None

    cross_themes = themes.get("cross_cutting_themes", [])
    if not cross_themes:
        return None

    # Build compact findings reference
    f_by_id = {f["id"]: f for f in findings}
    themes_summary = []
    for t in cross_themes:
        fids = t.get("finding_ids", [])[:5]
        titles = [f_by_id[fid].get("title", "")[:60] for fid in fids if fid in f_by_id]
        themes_summary.append(
            f"- {t.get('theme', 'unnamed')}: {t.get('rationale', '')[:100]} "
            f"(findings: {', '.join(titles[:3])})"
        )

    prompt = f"""You are an expert bibliometric researcher. I have identified these cross-cutting themes from a systematic review. Use web search to verify each theme against recent literature (2020-2025).

## Themes to verify:
{chr(10).join(themes_summary)}

## Task:
For each theme:
1. Search for recent papers/reviews that support or contradict it
2. Note if the theme is well-established, emerging, or potentially novel
3. Find 1-2 key references per theme

Respond with a brief verification summary for each theme, including any web sources found."""

    try:
        messages = [
            {"role": "system", "content": "You are Kimi, an expert bibliometric researcher with web search capabilities."},
            {"role": "user", "content": prompt},
        ]

        response = client.chat_with_tools(
            model=resolved_model,
            messages=messages,
            tools=formula_tools.tools,
            tool_executor=formula_tools.execute,
            max_tokens=4096,
            temperature=0.3,
            max_iterations=6,
        )

        if not response:
            return None

        verification = {
            "themes_verified": len(cross_themes),
            "web_sources_found": response.content.lower().count("http"),
            "verification_text": response.content[:2000],
            "reasoning_length": len(response.reasoning_content) if response.reasoning_content else 0,
            "llm_metadata": response.to_metadata_dict(),
        }

        # Save full verification
        KNOWLEDGE_MAP_DIR.mkdir(parents=True, exist_ok=True)
        verif_path = KNOWLEDGE_MAP_DIR / "web_verification_themes.md"
        verif_path.write_text(
            f"# Web Verification of Cross-Cutting Themes\n\n{response.content}\n",
            encoding="utf-8",
        )
        logger.info(f"  Web verification saved: {verif_path}")

        return verification

    except Exception as e:
        logger.warning(f"Web verification failed: {e}")
        return None


def _load_research_context() -> str:
    """Contexto de investigacion del protocolo v2 activo (fuente unica).

    Delega en ``src.review_protocol`` (lee
    ``archivosIniciales/propuestaRevision.txt`` en formato v2). "" si no hay
    propuesta o no esta en v2 (modo generico) — agnostico del dominio.
    """
    try:
        from src.review_protocol import load_research_context
        return load_research_context()
    except Exception:
        return ""


def _scan_available_outputs() -> Dict[str, List[str]]:
    """Scan output/ directory and return what actually exists, grouped by subdir."""
    available: Dict[str, List[str]] = {}
    if not OUTPUT_DIR.exists():
        return available
    for subdir in sorted(OUTPUT_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        files = []
        for f in sorted(subdir.rglob("*")):
            if f.is_file() and f.suffix.lower() in (
                ".json", ".md", ".csv", ".png", ".jpg", ".svg", ".html",
                ".gexf", ".graphml", ".txt", ".pdf", ".xlsx",
            ):
                files.append(str(f.relative_to(OUTPUT_DIR)))
        if files:
            available[subdir.name] = files
    return available


def _read_output_reports() -> str:
    """Read key reports and data files from output/ to ground the narrative.

    Reads .md reports, key .json summaries, and extracts the most important
    data from each phase's outputs. Returns a consolidated text summary
    that the LLM can use as factual grounding.
    """
    summaries = []
    max_chars_per_report = 1500
    total_cap = 12000  # Total chars cap to fit in LLM context

    # Priority order: most distinctive analyses first
    report_sources = [
        ("inductive", [
            "inductive/inductive_report_phase3.md",
            "inductive/inductive_report_phase2.md",
            "inductive/inductive_report_phase1.md",
        ]),
        ("leiden", [
            "leiden/leiden_report.md",
            "leiden/leiden_indicators.json",
        ]),
        ("impact_evolution", [
            "impact_evolution/impact_evolution_report.md",
        ]),
        ("population_analysis", [
            "population_analysis/population_analysis_report.md",
            "population_sample/population_extraction_report.md",
        ]),
        ("spectroscopy", [
            "spectroscopy/spectroscopy_report.md",
        ]),
        ("sota_analysis", [
            "sota_analysis/sota_gap_report.md",
        ]),
        ("citespace", [
            "citespace/citespace_report.md",
        ]),
        ("screening", [
            "screening/screening_report.json",
        ]),
        ("quality", [
            "quality/abstract_quality_report.md",
        ]),
        ("reports", [
            "reports/integrated_report.md",
        ]),
        ("bib_alt_triangulation", [
            "bib_alt_triangulation/triangulation_report.json",
        ]),
    ]

    total_chars = 0
    for source_name, paths in report_sources:
        if total_chars >= total_cap:
            break
        for rel_path in paths:
            full_path = OUTPUT_DIR / rel_path
            if not full_path.exists():
                continue
            try:
                text = full_path.read_text(encoding="utf-8", errors="replace")
                # For JSON files, extract key summary fields
                if full_path.suffix == ".json":
                    try:
                        data = json.loads(text)
                        if isinstance(data, dict):
                            # Extract summary/overview fields
                            summary_keys = ["summary", "overview", "total", "distribution",
                                            "mean_score", "n_themes", "status", "metrics"]
                            extracted = {}
                            for k in summary_keys:
                                if k in data:
                                    extracted[k] = data[k]
                            if extracted:
                                text = json.dumps(extracted, indent=2, default=str)[:max_chars_per_report]
                            else:
                                text = json.dumps(data, indent=2, default=str)[:max_chars_per_report]
                    except json.JSONDecodeError:
                        text = text[:max_chars_per_report]
                else:
                    text = text[:max_chars_per_report]

                summaries.append(f"\n### [{source_name}] {rel_path}\n{text}")
                total_chars += len(text)
                break  # One file per source is enough
            except Exception:
                continue

    if not summaries:
        return "(No output reports found. Run pipeline phases 0-7 first.)"

    return "\n".join(summaries)


def _build_results_evidence(
    findings: List[dict],
    skeleton: dict,
) -> Dict[int, dict]:
    """Build per-section evidence summary from actual findings + output map.

    Returns {section_id: {findings_summary, output_map, narrative_goal, ...}}
    for the LLM to use as grounded context.
    """
    f_by_id = {f["id"]: f for f in findings}
    available = _scan_available_outputs()
    evidence = {}

    for sec_id, sec_meta in SECTION_OUTPUT_MAP.items():
        sec_findings = skeleton.get(sec_id, {}).get("findings", [])
        # Sort by impact
        sorted_f = sorted(
            [f for f in sec_findings if isinstance(f, dict)],
            key=lambda x: x.get("impact_score", 0), reverse=True,
        )
        # If skeleton stores IDs instead of dicts
        if sorted_f == [] and sec_findings:
            sorted_f = sorted(
                [f_by_id[fid] for fid in sec_findings if fid in f_by_id],
                key=lambda x: x.get("impact_score", 0), reverse=True,
            )

        # Check which expected outputs actually exist
        existing_outputs = []
        for out_type, patterns in sec_meta.get("outputs", {}).items():
            if out_type in available:
                for f in available[out_type]:
                    for pat in patterns:
                        # Simple glob-like match
                        pat_base = pat.replace("*", "")
                        if pat_base.lower() in f.lower():
                            existing_outputs.append(f"{out_type}/{f}" if "/" not in f else f)
                            break

        evidence[sec_id] = {
            "title": sec_meta["title"],
            "n_findings": len(sorted_f),
            "top_findings": sorted_f[:10],
            "describes": sec_meta["describes"],
            "narrative_goal": sec_meta["narrative_goal"],
            "phases": sec_meta["phases"],
            "existing_outputs": existing_outputs[:15],
            "has_data": len(sorted_f) > 0 or len(existing_outputs) > 0,
        }

    return evidence


# ===================================================================
# Orchestrator
# ===================================================================

def run_knowledge_map(
    articles: List[dict],
    provider: str = "auto",
    model: Optional[str] = None,
    skip_llm: bool = False,
    top_n: int = 20,
    enhanced_results: bool = False,
    bib_path: Optional[str] = None,
    language: str = "en",
    target_length: Optional[str] = None,
    impact_weights: Optional[dict] = None,
) -> dict:
    """Run the complete Knowledge Map pipeline.

    Args:
        articles: Enriched articles list.
        provider: LLM provider for Layer B (auto-detected if "auto").
        model: Specific reasoning model for Layer B.
        skip_llm: If True, only run Layer A (algorithmic).
        top_n: Number of top findings for synthesis.
        enhanced_results: If True, generate publication-ready academic drafts.
        bib_path: Path to BibTeX file for citations (default: resultados.bib).
        language: Output language for enhanced drafts ('en' or 'es').
        target_length: Override default target word counts for sections.
        impact_weights: Pesos {significance,recency,triangulation} del impact
            score (gap #3). None -> DEFAULT_IMPACT_WEIGHTS. Se renormalizan.

    Returns:
        Dictionary with all results.
    """
    logger.info("=" * 60)
    logger.info("PHASE 8 — Knowledge Map")
    logger.info("=" * 60)

    # --- Layer A ---
    kmap = build_knowledge_map(articles, impact_weights=impact_weights)
    findings = kmap.get("findings", [])
    matrix = kmap.get("matrix", {})
    skeleton = kmap.get("skeleton", {})

    result = {
        "layer_a": kmap,
        "layer_b": None,
        "status": "ok",
    }

    if not findings:
        logger.warning("No findings to process — Knowledge Map complete (empty)")
        return result

    # --- Layer B (optional) ---
    themes = None
    formula_tools = None
    if not skip_llm:
        logger.info("Knowledge Map — Layer B (LLM synthesis)")

        # Initialize Kimi Formula tools if available (web search)
        formula_tools = _get_kimi_formula_tools(provider)
        if formula_tools:
            logger.info("  Kimi Formula tools available (web search enabled)")

        # Call 1: Cross-cutting themes
        themes = synthesize_cross_cutting_themes(findings, matrix, provider, model)
        if themes:
            save_json(themes, KNOWLEDGE_MAP_DIR / "knowledge_map_synthesis.json")
            n_themes = len(themes.get("cross_cutting_themes", []))
            logger.info(f"  LLM synthesis: {n_themes} cross-cutting themes identified")
        else:
            logger.warning("  LLM synthesis: no themes returned")

        # Call 1b (optional): Web-enhanced verification with Kimi Formula tools
        if formula_tools and themes and themes.get("cross_cutting_themes"):
            web_enhanced = _web_verify_themes(
                themes, findings, formula_tools, provider, model,
            )
            if web_enhanced:
                themes["web_verification"] = web_enhanced
                save_json(themes, KNOWLEDGE_MAP_DIR / "knowledge_map_synthesis.json")
                logger.info(
                    f"  Web verification: {web_enhanced.get('themes_verified', 0)} themes "
                    f"checked, {web_enhanced.get('web_sources_found', 0)} sources found"
                )

        # Consolidacion (un solo entregable): knowledge_map_results_draft.md
        # es el UNICO documento de resultados — anclado con \cite + §9 +
        # metricas reales (ahora via description/evidence de los findings en
        # _get_section_context). Se retira knowledge_map_narrative.md
        # (redundante: misma sustancia sin anclar) y su llamada LLM
        # (optimizacion, sin redundancia ni doble fuente que se contradiga).
        narrative = None

        # HTML overview
        html_path = generate_overview_html(findings, matrix, themes)

        # Collect hallucination control from themes
        themes_hc = themes.get("_hallucination_control", {}) if themes else {}

        result["layer_b"] = {
            "themes": themes,
            "narrative_length": len(narrative) if narrative else 0,
            "html_path": str(html_path) if html_path else None,
            "hallucination_control": {
                "themes_grounding": themes_hc.get("grounding_score", None),
                "themes_flags": themes_hc.get("total_flags", 0),
                "themes_status": themes_hc.get("verification_status", "unknown"),
            },
        }
    else:
        # Still generate HTML (no LLM needed)
        html_path = generate_overview_html(findings, matrix)
        if html_path:
            logger.info(f"  HTML overview generated (Layer A only): {html_path}")

    # --- Layer B-Enhanced (optional academic draft) ---
    if not skip_llm and enhanced_results:
        _log_model_recommendation(provider, model)
        logger.info("Knowledge Map — Layer B-Enhanced (academic draft generation)")

        # 1. Parse BibTeX
        resolved_bib = Path(bib_path) if bib_path else BASE_DIR / "resultados.bib"
        bib_entries = _parse_bibtex_file(resolved_bib)

        # 2. Build article-bib mapping
        article_bib_mapping = _build_article_bib_mapping(articles, bib_entries)

        # 3. Build figure registry
        figure_registry = _build_figure_registry()

        # 4. Generate enhanced results (8+ LLM calls)
        enhanced_md = generate_enhanced_results(
            findings, themes,
            skeleton, bib_entries, figure_registry,
            article_bib_mapping, provider, model,
            language=language, target_length=target_length,
            articles=articles,
        )

        # 5. Introduction structural plan (1 call)
        intro_md = generate_introduction_proposal(
            findings, themes,
            bib_entries, articles, provider, model,
            skeleton=skeleton,
            language=language, target_length=target_length,
        )

        # 6. Methodology structural plan (1 call)
        method_md = generate_methodology_proposal(
            findings, bib_entries, articles, provider, model,
            skeleton=skeleton,
            language=language, target_length=target_length,
        )

        # 7. Discussion structural plan (1 call)
        discussion_md = generate_discussion_proposal(
            findings, themes,
            bib_entries, provider, model,
            skeleton=skeleton,
            language=language, target_length=target_length,
        )

        # Load hallucination control data if generated
        enh_hc_path = KNOWLEDGE_MAP_DIR / "hallucination_control_enhanced.json"
        enh_hc = load_json(enh_hc_path) or {}

        result["layer_b_enhanced"] = {
            "results_words": len(enhanced_md.split()) if enhanced_md else 0,
            "introduction_words": len(intro_md.split()) if intro_md else 0,
            "methodology_words": len(method_md.split()) if method_md else 0,
            "discussion_words": len(discussion_md.split()) if discussion_md else 0,
            "bib_entries_parsed": len(bib_entries),
            "figures_registered": len(figure_registry),
            "article_bib_mapped": len(article_bib_mapping),
            "hallucination_control": enh_hc.get("summary", {}),
        }

        enh = result["layer_b_enhanced"]
        logger.info(
            f"  Enhanced drafts: results={enh['results_words']}w, "
            f"intro={enh['introduction_words']}w, "
            f"method={enh['methodology_words']}w, "
            f"discussion={enh['discussion_words']}w"
        )

    # Summary
    tri_count = sum(1 for f in findings if f.get("triangulation_score", 0) >= 2)
    logger.info("=" * 60)
    # Cleanup Formula tools
    if formula_tools:
        formula_tools.close()

    logger.info(
        f"Knowledge Map complete: {len(findings)} findings, "
        f"{tri_count} triangulated, LLM={'yes' if not skip_llm else 'no'}"
        f"{', enhanced=yes' if enhanced_results else ''}"
        f"{', web-search=yes' if formula_tools else ''}"
    )
    logger.info("=" * 60)

    return result

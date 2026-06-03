"""Fase 2g: Estado del Arte + Descubrimiento de Vacios de Conocimiento.

Layer A (Algoritmico — sin LLM):
  - Descubrimiento de dimensiones del corpus
  - Matrices de cobertura cruzada
  - Deteccion de vacios estructurales, declarados y emergentes
  - Evolucion temporal de gaps
  - Fronteras de investigacion
  - Paisaje de rendimiento
  - Taxonomia unificada de gaps

Layer B (LLM-enhanced — opcional):
  - Narrativa SOTA
  - Interpretacion contextual de gaps
  - Agenda de investigacion priorizada
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import SOTA_DIR, FIGURES_DIR, REPORTS_DIR, PLOTLY_DIR, LLM_CACHE_DIR
from src.utils import save_json

logger = logging.getLogger("bibliometrico.sota_gap")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


# ===========================================================================
# Layer A: Algorithmic analysis
# ===========================================================================

# ---------------------------------------------------------------------------
# A1: Extract Research Dimensions
# ---------------------------------------------------------------------------

# Common method-related terms
_METHOD_PATTERNS = [
    r"(?i)\b(deep learning|machine learning|neural network|CNN|RNN|LSTM|transformer"
    r"|random forest|SVM|support vector|logistic regression|decision tree"
    r"|reinforcement learning|transfer learning|federated learning"
    r"|natural language processing|NLP|computer vision"
    r"|regression analysis|meta-analysis|systematic review"
    r"|qualitative|quantitative|mixed method|grounded theory"
    r"|case study|survey|experiment|simulation|Monte Carlo"
    r"|Bayesian|clustering|classification|segmentation"
    r"|attention mechanism|GAN|autoencoder|BERT|GPT"
    r"|feature extraction|dimensionality reduction|PCA"
    r"|cross-validation|ensemble|boosting|bagging)\b",
]

# Captura GENERICA y agnostica de datasets nombrados ("dataset/benchmark/
# corpus/database of X"). Se eliminaron los nombres especificos foraneos
# (ImageNet/MNIST/Kaggle/WHO...) por no ser agnosticos del dominio.
_DATASET_PATTERNS = [
    r"(?i)\b(dataset|benchmark|corpus|database)\s+(?:of\s+)?([A-Z][\w-]+)",
]

# El eje "applications" (areas/dominios de aplicacion) NO se hardcodea: antes
# habia una taxonomia multi-dominio foranea (healthcare/finance/education/...)
# que forzaba salida fuera de tema. Ahora se deriva del corpus (conceptos
# OpenAlex) en extract_research_dimensions -> agnostico entre revisiones.
# _METHOD_PATTERNS se conserva (metodologico, valido para cualquier revision).


def _compile_patterns(patterns: list[str]) -> list[re.Pattern]:
    return [re.compile(p) for p in patterns]


_COMPILED_METHODS = _compile_patterns(_METHOD_PATTERNS)
_COMPILED_DATASETS = _compile_patterns(_DATASET_PATTERNS)


def _extract_from_text(text: str, compiled_patterns: list[re.Pattern]) -> list[str]:
    """Extract all matches from text using compiled patterns."""
    found = []
    for pat in compiled_patterns:
        for match in pat.finditer(text):
            term = match.group(1) if match.lastindex else match.group(0)
            found.append(term.strip().lower())
    return found


def extract_research_dimensions(articles: list[dict]) -> dict:
    """Discover research dimensions from the corpus.

    Sources: abstracts, titles, manual/auto tags, OpenAlex concepts,
    BERT keywords, inductive themes.

    Returns dict with keys: methods, datasets, applications, concepts.
    """
    methods = Counter()
    datasets = Counter()
    applications = Counter()
    concepts = Counter()

    for art in articles:
        text = f"{art.get('title', '')} {art.get('abstract', '')}"

        # Pattern-based extraction (metodologico + datasets nombrados;
        # ambos agnosticos del dominio)
        for m in _extract_from_text(text, _COMPILED_METHODS):
            methods[m] += 1
        for d in _extract_from_text(text, _COMPILED_DATASETS):
            datasets[d] += 1

        # Eje "applications" AGNOSTICO: areas/dominios de aplicacion
        # derivados del CORPUS (conceptos OpenAlex de cada articulo), NO de
        # una taxonomia foranea hardcodeada. Tambien alimentan "concepts".
        for c in art.get("concepts", []):
            name = c.get("name", "").lower().strip()
            if name:
                concepts[name] += 1
                applications[name] += 1

        # Tags
        for tag in art.get("all_tags", []):
            tag_l = tag.strip().lower()
            if tag_l:
                concepts[tag_l] += 1

        # BERT keywords (if available)
        bert_kws = art.get("bert_keywords", [])
        if isinstance(bert_kws, list):
            for kw in bert_kws:
                if isinstance(kw, str):
                    concepts[kw.lower().strip()] += 1

        # Inductive themes (if available)
        for theme in art.get("inductive_themes", []):
            if isinstance(theme, str):
                concepts[theme.lower().strip()] += 1

    # Filter by minimum frequency
    min_freq = max(2, len(articles) // 50)
    methods = Counter({k: v for k, v in methods.items() if v >= min_freq})
    datasets = Counter({k: v for k, v in datasets.items() if v >= min_freq})
    applications = Counter({k: v for k, v in applications.items() if v >= min_freq})
    concepts = Counter({k: v for k, v in concepts.items() if v >= min_freq})

    logger.info(
        f"Dimensions found: {len(methods)} methods, {len(datasets)} datasets, "
        f"{len(applications)} applications, {len(concepts)} concepts"
    )

    return {
        "methods": methods,
        "datasets": datasets,
        "applications": applications,
        "concepts": concepts,
    }


# ---------------------------------------------------------------------------
# A2: Build Coverage Matrix
# ---------------------------------------------------------------------------

def build_coverage_matrix(
    articles: list[dict],
    dim_a: Counter,
    dim_b: Counter,
    dim_a_name: str = "dim_a",
    dim_b_name: str = "dim_b",
    top_n: int = 20,
) -> pd.DataFrame:
    """Build cross-tabulation matrix between two dimensions.

    Returns a DataFrame where cell (i,j) = count of articles mentioning both.
    """
    top_a = [k for k, _ in dim_a.most_common(top_n)]
    top_b = [k for k, _ in dim_b.most_common(top_n)]

    matrix = pd.DataFrame(0, index=top_a, columns=top_b)

    for art in articles:
        text = f"{art.get('title', '')} {art.get('abstract', '')}".lower()
        tags = " ".join(art.get("all_tags", [])).lower()
        full_text = f"{text} {tags}"

        art_a = [t for t in top_a if t in full_text]
        art_b = [t for t in top_b if t in full_text]

        for a in art_a:
            for b in art_b:
                matrix.loc[a, b] += 1

    matrix.index.name = dim_a_name
    matrix.columns.name = dim_b_name
    return matrix


# ---------------------------------------------------------------------------
# A3: Detect Structural Gaps
# ---------------------------------------------------------------------------

def detect_structural_gaps(
    matrix: pd.DataFrame,
    min_individual_freq: int = 3,
) -> list[dict]:
    """Find empty cells in coverage matrix where both items are individually frequent.

    A structural gap = combination (A, B) where:
      - A appears in >= min_individual_freq articles (row sum)
      - B appears in >= min_individual_freq articles (col sum)
      - A+B co-occurrence == 0
    """
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)

    gaps = []
    for row_item in matrix.index:
        if row_sums[row_item] < min_individual_freq:
            continue
        for col_item in matrix.columns:
            if col_sums[col_item] < min_individual_freq:
                continue
            if matrix.loc[row_item, col_item] == 0:
                gaps.append({
                    "type": "structural",
                    "dimension_a": matrix.index.name or "dim_a",
                    "item_a": row_item,
                    "item_a_freq": int(row_sums[row_item]),
                    "dimension_b": matrix.columns.name or "dim_b",
                    "item_b": col_item,
                    "item_b_freq": int(col_sums[col_item]),
                    "priority": float(row_sums[row_item] * col_sums[col_item]),
                })

    gaps.sort(key=lambda g: g["priority"], reverse=True)
    logger.info(f"Structural gaps found: {len(gaps)}")
    return gaps


# ---------------------------------------------------------------------------
# A4: Analyze Declared Gaps
# ---------------------------------------------------------------------------

_GAP_CUE_PATTERNS = [
    re.compile(r"(?i)(gap|gaps)\s+in\s+(the\s+)?(literature|knowledge|research|understanding)"),
    re.compile(r"(?i)(lack|absence|scarcity)\s+of\s+(research|studies|evidence|data)"),
    re.compile(r"(?i)remains?\s+(poorly|under|insufficiently)\s+(understood|studied|explored|investigated)"),
    re.compile(r"(?i)no\s+(previous|prior|existing)\s+(study|research|work)\s+(has|have)"),
    re.compile(r"(?i)(limited|few|little|scarce)\s+(research|studies|evidence|attention)"),
    re.compile(r"(?i)need\s+for\s+(further|more|additional)\s+(research|investigation|study)"),
    re.compile(r"(?i)future\s+(research|work|studies)\s+should"),
    re.compile(r"(?i)(under-?explored|under-?studied|under-?researched|overlooked)"),
    re.compile(r"(?i)research\s+is\s+(needed|required|warranted)"),
]


def analyze_declared_gaps(articles: list[dict]) -> list[dict]:
    """Extract explicitly declared gaps from abstracts and full text."""
    declared_gaps = []

    for art in articles:
        abstract = art.get("abstract", "")
        if not abstract or abstract == "nan":
            continue

        # Also include future_research_sentences from Phase 2b
        future_sents = art.get("future_research_sentences", [])
        limitation_sents = art.get("limitation_sentences", [])

        # Search for gap cues in abstract
        sentences = re.split(r'[.!?]+', abstract)
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            for pat in _GAP_CUE_PATTERNS:
                if pat.search(sent):
                    declared_gaps.append({
                        "type": "declared",
                        "source": "abstract",
                        "article_key": art.get("key", ""),
                        "year": art.get("publication_year"),
                        "sentence": sent[:500],
                        "journal": art.get("publication_title", ""),
                    })
                    break

        # Add future research sentences
        for sent in future_sents:
            if isinstance(sent, str) and len(sent) > 20:
                declared_gaps.append({
                    "type": "declared",
                    "source": "future_research",
                    "article_key": art.get("key", ""),
                    "year": art.get("publication_year"),
                    "sentence": sent[:500],
                    "journal": art.get("publication_title", ""),
                })

    logger.info(f"Declared gaps extracted: {len(declared_gaps)}")
    return declared_gaps


# ---------------------------------------------------------------------------
# A5: Temporal Gap Evolution
# ---------------------------------------------------------------------------

def analyze_temporal_gap_evolution(
    articles: list[dict],
    dimensions: dict,
    n_periods: int = 3,
) -> dict:
    """Divide corpus into temporal periods and track dimension coverage shifts."""
    years = [a["publication_year"] for a in articles if a.get("publication_year")]
    if not years:
        return {}

    min_year, max_year = min(years), max(years)
    span = max_year - min_year + 1
    period_size = max(1, span // n_periods)

    periods = []
    for i in range(n_periods):
        start = min_year + i * period_size
        end = start + period_size - 1 if i < n_periods - 1 else max_year
        period_articles = [
            a for a in articles
            if a.get("publication_year") and start <= a["publication_year"] <= end
        ]
        periods.append({
            "start": start,
            "end": end,
            "n_articles": len(period_articles),
            "articles": period_articles,
        })

    # Track method and application coverage per period
    evolution = {}
    for dim_name in ["methods", "applications"]:
        dim_counter = dimensions.get(dim_name, Counter())
        top_items = [k for k, _ in dim_counter.most_common(15)]
        if not top_items:
            continue

        period_data = {}
        for period in periods:
            label = f"{period['start']}-{period['end']}"
            counts = Counter()
            for art in period["articles"]:
                text = f"{art.get('title', '')} {art.get('abstract', '')}".lower()
                for item in top_items:
                    if item in text:
                        counts[item] += 1
            # Normalize by period size
            n = max(1, period["n_articles"])
            period_data[label] = {item: counts.get(item, 0) / n for item in top_items}

        evolution[dim_name] = period_data

    logger.info(f"Temporal evolution tracked across {n_periods} periods")
    return evolution


# ---------------------------------------------------------------------------
# A6: Identify Research Frontiers
# ---------------------------------------------------------------------------

def identify_research_frontiers(
    articles: list[dict],
    dimensions: dict,
    recent_years: int = 3,
    growth_threshold: float = 1.5,
) -> list[dict]:
    """Identify items with accelerating growth in recent period."""
    years = [a["publication_year"] for a in articles if a.get("publication_year")]
    if not years:
        return []

    max_year = max(years)
    cutoff = max_year - recent_years

    early = [a for a in articles if a.get("publication_year") and a["publication_year"] <= cutoff]
    recent = [a for a in articles if a.get("publication_year") and a["publication_year"] > cutoff]

    if not early or not recent:
        return []

    frontiers = []

    for dim_name in ["methods", "applications", "concepts"]:
        dim_counter = dimensions.get(dim_name, Counter())
        top_items = [k for k, _ in dim_counter.most_common(30)]

        for item in top_items:
            early_count = sum(
                1 for a in early
                if item in f"{a.get('title', '')} {a.get('abstract', '')}".lower()
            )
            recent_count = sum(
                1 for a in recent
                if item in f"{a.get('title', '')} {a.get('abstract', '')}".lower()
            )

            # Normalize by period size
            early_rate = early_count / max(1, len(early))
            recent_rate = recent_count / max(1, len(recent))

            if early_rate > 0:
                growth = recent_rate / early_rate
            elif recent_count > 0:
                growth = float("inf")
            else:
                growth = 0

            if growth >= growth_threshold and recent_count >= 2:
                frontiers.append({
                    "dimension": dim_name,
                    "item": item,
                    "early_count": early_count,
                    "recent_count": recent_count,
                    "early_rate": round(early_rate, 4),
                    "recent_rate": round(recent_rate, 4),
                    "growth_ratio": round(growth, 2) if growth != float("inf") else "new",
                })

    frontiers.sort(
        key=lambda f: f["recent_count"] * (f["growth_ratio"] if isinstance(f["growth_ratio"], (int, float)) else 100),
        reverse=True,
    )
    logger.info(f"Research frontiers identified: {len(frontiers)}")
    return frontiers


# ---------------------------------------------------------------------------
# A7: Detect Emergent Gaps
# ---------------------------------------------------------------------------

def detect_emergent_gaps(
    frontiers: list[dict],
    structural_gaps: list[dict],
) -> list[dict]:
    """Find frontier topics that lack coverage in existing methods/data."""
    frontier_items = {f["item"] for f in frontiers}
    gap_items = set()
    for g in structural_gaps:
        gap_items.add(g["item_a"])
        gap_items.add(g["item_b"])

    emergent = []
    for f in frontiers:
        item = f["item"]
        # Check if this frontier appears in structural gaps
        related_gaps = [
            g for g in structural_gaps
            if g["item_a"] == item or g["item_b"] == item
        ]
        if related_gaps:
            emergent.append({
                "type": "emergent",
                "frontier_item": item,
                "frontier_dimension": f["dimension"],
                "growth_ratio": f["growth_ratio"],
                "recent_count": f["recent_count"],
                "uncovered_combinations": len(related_gaps),
                "example_gaps": [
                    f"{g['item_a']} x {g['item_b']}"
                    for g in related_gaps[:5]
                ],
            })

    emergent.sort(key=lambda e: e["uncovered_combinations"], reverse=True)
    logger.info(f"Emergent gaps detected: {len(emergent)}")
    return emergent


# ---------------------------------------------------------------------------
# A8: Performance Landscape
# ---------------------------------------------------------------------------

_PERF_PATTERNS = [
    (re.compile(r"(?i)(accuracy|acc)\s*(?:of\s*)?(\d+\.?\d*)\s*%"), "accuracy"),
    (re.compile(r"(?i)(f1[- ]?score?|f1)\s*(?:of\s*)?(\d+\.?\d*)"), "f1_score"),
    (re.compile(r"(?i)(auc|auroc)\s*(?:of\s*)?(\d+\.?\d*)"), "auc"),
    (re.compile(r"(?i)(precision)\s*(?:of\s*)?(\d+\.?\d*)"), "precision"),
    (re.compile(r"(?i)(recall|sensitivity)\s*(?:of\s*)?(\d+\.?\d*)"), "recall"),
]


def build_performance_landscape(articles: list[dict]) -> list[dict]:
    """Extract performance metrics mapped to methods and years."""
    results = []

    for art in articles:
        abstract = art.get("abstract", "")
        if not abstract or abstract == "nan":
            continue

        for pat, metric_name in _PERF_PATTERNS:
            for match in pat.finditer(abstract):
                try:
                    value = float(match.group(2))
                    # Sanity check
                    if 0 <= value <= 100:
                        results.append({
                            "article_key": art.get("key", ""),
                            "year": art.get("publication_year"),
                            "metric": metric_name,
                            "value": value,
                            "title": art.get("title", "")[:80],
                        })
                except (ValueError, IndexError):
                    pass

    logger.info(f"Performance metrics extracted: {len(results)}")
    return results


# ---------------------------------------------------------------------------
# A9: Build Gap Taxonomy
# ---------------------------------------------------------------------------

def build_gap_taxonomy(
    structural_gaps: list[dict],
    declared_gaps: list[dict],
    emergent_gaps: list[dict],
) -> dict:
    """Build a unified taxonomy: structural / declared / emergent."""
    return {
        "structural": {
            "count": len(structural_gaps),
            "description": "Combinations of frequent items that never co-occur",
            "top_gaps": structural_gaps[:20],
        },
        "declared": {
            "count": len(declared_gaps),
            "description": "Gaps explicitly stated by authors in abstracts",
            "top_gaps": declared_gaps[:20],
        },
        "emergent": {
            "count": len(emergent_gaps),
            "description": "Growing topics lacking coverage in existing methods/data",
            "top_gaps": emergent_gaps[:20],
        },
        "total_gaps": len(structural_gaps) + len(declared_gaps) + len(emergent_gaps),
    }


# ===========================================================================
# Visualizations
# ===========================================================================

def _plot_coverage_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Plot a coverage heatmap."""
    if matrix.empty:
        return

    fig_height = max(6, len(matrix.index) * 0.4)
    fig_width = max(8, len(matrix.columns) * 0.5)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="YlOrRd",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Co-occurrence count"},
    )
    ax.set_title(title, fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved: {output_path.name}")


def _plot_gap_priority_scatter(
    structural_gaps: list[dict],
    output_path: Path,
) -> None:
    """Scatter plot of gap priority (frequency A vs frequency B)."""
    if not structural_gaps:
        return

    top = structural_gaps[:50]
    x = [g["item_a_freq"] for g in top]
    y = [g["item_b_freq"] for g in top]
    labels = [f"{g['item_a'][:15]}\nx\n{g['item_b'][:15]}" for g in top]

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(x, y, s=80, alpha=0.6, c=range(len(top)), cmap="coolwarm")
    ax.set_xlabel(f"Frequency of {top[0].get('dimension_a', 'dim A')}")
    ax.set_ylabel(f"Frequency of {top[0].get('dimension_b', 'dim B')}")
    ax.set_title("Structural Gaps: Priority by Component Frequency")

    # Label top 10
    for i, (xi, yi, lbl) in enumerate(zip(x[:10], y[:10], labels[:10])):
        ax.annotate(lbl, (xi, yi), fontsize=6, alpha=0.8,
                    xytext=(5, 5), textcoords="offset points")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved: {output_path.name}")


def _plot_frontier_radar(
    frontiers: list[dict],
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Radar chart of research frontiers."""
    if not frontiers:
        return

    top = frontiers[:top_n]
    labels = [f["item"][:20] for f in top]
    values = [f["recent_count"] for f in top]

    N = len(labels)
    if N < 3:
        return

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, values_plot, alpha=0.25, color="steelblue")
    ax.plot(angles, values_plot, "o-", linewidth=2, color="steelblue")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Research Frontiers (Recent Period)", pad=20)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved: {output_path.name}")


def _plot_temporal_evolution(
    evolution: dict,
    output_path: Path,
) -> None:
    """Stacked area chart of temporal evolution."""
    for dim_name, period_data in evolution.items():
        if not period_data:
            continue

        periods = list(period_data.keys())
        # Get top items that appear in at least 2 periods
        all_items = set()
        for pd_items in period_data.values():
            all_items.update(pd_items.keys())

        active_items = []
        for item in all_items:
            n_periods_present = sum(
                1 for p in periods if period_data[p].get(item, 0) > 0
            )
            if n_periods_present >= 1:
                active_items.append(item)

        if not active_items:
            continue

        # Sort by total occurrence
        active_items.sort(
            key=lambda i: sum(period_data[p].get(i, 0) for p in periods),
            reverse=True,
        )
        active_items = active_items[:12]

        data = {item: [period_data[p].get(item, 0) for p in periods] for item in active_items}
        df = pd.DataFrame(data, index=periods)

        fig, ax = plt.subplots(figsize=(10, 6))
        df.plot.area(ax=ax, alpha=0.7, stacked=True)
        ax.set_title(f"Temporal Evolution: {dim_name.title()}")
        ax.set_xlabel("Period")
        ax.set_ylabel("Normalized Frequency")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
        plt.tight_layout()

        suffix = f"_{dim_name}"
        out = output_path.parent / f"{output_path.stem}{suffix}{output_path.suffix}"
        fig.savefig(out)
        plt.close(fig)
        logger.info(f"Saved: {out.name}")


def _generate_plotly_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Generate interactive Plotly heatmap."""
    try:
        import plotly.graph_objects as go

        fig = go.Figure(data=go.Heatmap(
            z=matrix.values,
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            colorscale="YlOrRd",
            hovertemplate="%{y} x %{x}: %{z}<extra></extra>",
        ))
        fig.update_layout(
            title=title,
            xaxis_title=matrix.columns.name or "",
            yaxis_title=matrix.index.name or "",
            height=max(500, len(matrix.index) * 30),
            width=max(700, len(matrix.columns) * 40),
        )
        fig.write_html(str(output_path))
        logger.info(f"Saved: {output_path.name}")
    except ImportError:
        logger.debug("Plotly not available for interactive heatmap")


# ===========================================================================
# Report Generation
# ===========================================================================

def generate_sota_report(
    dimensions: dict,
    matrices: dict[str, pd.DataFrame],
    taxonomy: dict,
    frontiers: list[dict],
    evolution: dict,
    performance: list[dict],
    llm_narrative: Optional[str] = None,
    llm_gap_interpretation: Optional[str] = None,
    llm_agenda: Optional[str] = None,
    output_path: Path = None,
) -> Path:
    """Generate comprehensive SOTA/Gap markdown report."""
    if output_path is None:
        output_path = REPORTS_DIR / "sota_gap_report.md"

    lines = [
        "# State of the Art & Knowledge Gap Analysis",
        "",
        "---",
        "",
    ]

    # Section 1: Dimensions panorama
    lines.append("## 1. Research Dimensions Panorama")
    lines.append("")
    for dim_name in ["methods", "applications", "datasets", "concepts"]:
        counter = dimensions.get(dim_name, Counter())
        if counter:
            lines.append(f"### {dim_name.title()} ({len(counter)} unique)")
            for item, count in counter.most_common(15):
                lines.append(f"  - **{item}**: {count} articles")
            lines.append("")

    # Section 2: Coverage matrices
    lines.append("## 2. Coverage Analysis")
    lines.append("")
    for name, matrix in matrices.items():
        if matrix is not None and not matrix.empty:
            lines.append(f"### {name}")
            lines.append(f"- Matrix size: {matrix.shape[0]} x {matrix.shape[1]}")
            total_cells = matrix.shape[0] * matrix.shape[1]
            empty_cells = (matrix == 0).sum().sum()
            coverage = (1 - empty_cells / max(1, total_cells)) * 100
            lines.append(f"- Coverage: {coverage:.1f}% ({total_cells - empty_cells}/{total_cells} cells)")
            lines.append(f"- See heatmap: `sota_analysis/coverage_{name.lower().replace(' ', '_')}.png`")
            lines.append("")

    # Section 3: Gap taxonomy
    lines.append("## 3. Knowledge Gap Taxonomy")
    lines.append("")
    for gap_type in ["structural", "declared", "emergent"]:
        data = taxonomy.get(gap_type, {})
        lines.append(f"### {gap_type.title()} Gaps ({data.get('count', 0)})")
        lines.append(f"_{data.get('description', '')}_")
        lines.append("")
        for g in data.get("top_gaps", [])[:10]:
            if gap_type == "structural":
                lines.append(
                    f"  - **{g['item_a']}** x **{g['item_b']}** "
                    f"(freq: {g['item_a_freq']} / {g['item_b_freq']})"
                )
            elif gap_type == "declared":
                lines.append(
                    f"  - [{g.get('year', '?')}] {g.get('sentence', '')[:120]}..."
                )
            elif gap_type == "emergent":
                lines.append(
                    f"  - **{g.get('frontier_item', '')}** "
                    f"(growth: {g.get('growth_ratio', '?')}x, "
                    f"{g.get('uncovered_combinations', 0)} uncovered combos)"
                )
        lines.append("")

    lines.append(f"**Total gaps identified: {taxonomy.get('total_gaps', 0)}**")
    lines.append("")

    # Section 4: Frontiers
    lines.append("## 4. Research Frontiers")
    lines.append("")
    if frontiers:
        lines.append("| Item | Dimension | Growth | Recent Count |")
        lines.append("|------|-----------|--------|-------------|")
        for f in frontiers[:15]:
            lines.append(
                f"| {f['item']} | {f['dimension']} | "
                f"{f['growth_ratio']}x | {f['recent_count']} |"
            )
        lines.append("")
    else:
        lines.append("_No significant growth patterns detected._")
        lines.append("")

    # Section 5: Performance landscape
    lines.append("## 5. Performance Landscape")
    lines.append("")
    if performance:
        perf_df = pd.DataFrame(performance)
        for metric in perf_df["metric"].unique():
            metric_data = perf_df[perf_df["metric"] == metric]
            vals = metric_data["value"]
            lines.append(
                f"- **{metric}**: n={len(vals)}, "
                f"mean={vals.mean():.1f}, max={vals.max():.1f}, "
                f"min={vals.min():.1f}"
            )
        lines.append("")
    else:
        lines.append("_No quantitative performance metrics detected._")
        lines.append("")

    # Section 6: LLM-enhanced (if available)
    if llm_narrative or llm_gap_interpretation or llm_agenda:
        lines.append("## 6. AI-Enhanced Analysis")
        lines.append("")
        if llm_narrative:
            lines.append("### State of the Art Narrative")
            lines.append(llm_narrative)
            lines.append("")
        if llm_gap_interpretation:
            lines.append("### Gap Interpretation")
            lines.append(llm_gap_interpretation)
            lines.append("")
        if llm_agenda:
            lines.append("### Research Agenda")
            lines.append(llm_agenda)
            lines.append("")

    # Footer
    lines.append("---")
    lines.append("_Generated by SOTA/Gap Analysis Module (Phase 2g)_")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"SOTA report saved: {output_path}")
    return output_path


# ===========================================================================
# Layer B: LLM-enhanced (optional)
# ===========================================================================

def _get_llm_client(provider: str, model: Optional[str] = None):
    """Get LLM client and resolve provider/model defaults.

    Returns (client, resolved_model) tuple.
    """
    try:
        from src.llm_client import LLMClient
    except ImportError:
        logger.warning("LLM client not available (import failed)")
        return None, None

    # Resolve "auto" provider
    if provider == "auto":
        provider = "deepseek"

    # Resolve default model per provider
    if not model:
        _default_models = {
            "deepseek": "deepseek-reasoner",
            "openai": "gpt-4o",
            "openrouter": "deepseek/deepseek-reasoner",
        }
        model = _default_models.get(provider, "deepseek-reasoner")

    try:
        client = LLMClient(provider=provider)
        if not client.client:
            logger.warning(f"LLM client could not initialize for provider={provider}")
            return None, None
        return client, model
    except Exception as e:
        logger.warning(f"LLM client init failed: {e}")
        return None, None


def synthesize_sota_narrative(
    dimensions: dict,
    matrices: dict,
    provider: str = "auto",
    model: Optional[str] = None,
) -> Optional[str]:
    """Generate SOTA narrative using LLM."""
    client, resolved_model = _get_llm_client(provider, model)
    if not client:
        return None

    # Build a data summary for the LLM
    summary_parts = []
    for dim_name, counter in dimensions.items():
        if counter:
            top = counter.most_common(10)
            summary_parts.append(f"{dim_name}: {', '.join(f'{k}({v})' for k, v in top)}")

    prompt = (
        "Based on the following research dimension summary from a bibliometric corpus, "
        "write a concise State of the Art narrative (3-5 paragraphs). "
        "Focus on identifying main trends, dominant approaches, and evolution.\n\n"
        f"Dimensions:\n{chr(10).join(summary_parts)}\n\n"
        "Write in an academic style. Do NOT fabricate citations."
    )

    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(resolved_model, messages, max_tokens=1500)
        return response.content if response else None
    except Exception as e:
        logger.warning(f"LLM SOTA narrative failed: {e}")
        return None


def interpret_gaps(
    taxonomy: dict,
    provider: str = "auto",
    model: Optional[str] = None,
) -> Optional[str]:
    """LLM interpretation of discovered gaps."""
    client, resolved_model = _get_llm_client(provider, model)
    if not client:
        return None

    # Build gap summary
    gap_lines = []
    for gap_type in ["structural", "declared", "emergent"]:
        data = taxonomy.get(gap_type, {})
        gap_lines.append(f"\n{gap_type.upper()} GAPS ({data.get('count', 0)}):")
        for g in data.get("top_gaps", [])[:5]:
            if gap_type == "structural":
                gap_lines.append(f"  - {g['item_a']} x {g['item_b']}")
            elif gap_type == "declared":
                gap_lines.append(f"  - {g.get('sentence', '')[:150]}")
            elif gap_type == "emergent":
                gap_lines.append(f"  - {g.get('frontier_item', '')} ({g.get('uncovered_combinations', 0)} gaps)")

    prompt = (
        "Based on the following knowledge gaps discovered in a bibliometric analysis, "
        "provide a brief interpretation (2-3 paragraphs). "
        "Explain why these gaps may exist and their significance for the field.\n\n"
        f"{''.join(gap_lines)}\n\n"
        "Be analytical and specific. Do NOT fabricate information."
    )

    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(resolved_model, messages, max_tokens=1000)
        return response.content if response else None
    except Exception as e:
        logger.warning(f"LLM gap interpretation failed: {e}")
        return None


def generate_research_agenda(
    taxonomy: dict,
    frontiers: list[dict],
    provider: str = "auto",
    model: Optional[str] = None,
) -> Optional[str]:
    """LLM-generated research agenda prioritized by gaps and frontiers."""
    client, resolved_model = _get_llm_client(provider, model)
    if not client:
        return None

    # Combine frontiers and gaps
    context_parts = ["RESEARCH FRONTIERS (growing topics):"]
    for f in frontiers[:10]:
        context_parts.append(f"  - {f['item']} (growth: {f['growth_ratio']}x)")

    context_parts.append("\nTOP STRUCTURAL GAPS:")
    for g in taxonomy.get("structural", {}).get("top_gaps", [])[:10]:
        context_parts.append(f"  - {g['item_a']} x {g['item_b']}")

    context_parts.append("\nTOP EMERGENT GAPS:")
    for g in taxonomy.get("emergent", {}).get("top_gaps", [])[:5]:
        context_parts.append(f"  - {g.get('frontier_item', '')} ({g.get('uncovered_combinations', 0)} uncovered)")

    prompt = (
        "Based on the following research frontiers and knowledge gaps, "
        "generate a prioritized research agenda with 5-7 concrete research directions. "
        "For each, briefly explain the rationale and expected impact.\n\n"
        f"{chr(10).join(context_parts)}\n\n"
        "Format as a numbered list. Be specific and actionable."
    )

    try:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(resolved_model, messages, max_tokens=1500)
        return response.content if response else None
    except Exception as e:
        logger.warning(f"LLM research agenda failed: {e}")
        return None


# ===========================================================================
# Main orchestrator
# ===========================================================================

def run_phase2g_sota(
    articles: list[dict],
    provider: str = "auto",
    model: Optional[str] = None,
    skip_llm: bool = False,
) -> dict:
    """Execute Phase 2g: SOTA + Gap Analysis.

    Args:
        articles: List of enriched article dicts.
        provider: LLM provider for Layer B (auto/deepseek/openai/...).
        model: Specific model for Layer B.
        skip_llm: If True, run only Layer A (algorithmic).

    Returns:
        dict with all analysis results.
    """
    logger.info("=== FASE 2g: Estado del Arte + Vacios de Conocimiento ===")

    # Create output directories
    sota_fig_dir = SOTA_DIR / "figures"
    sota_plotly_dir = SOTA_DIR / "plotly"
    sota_fig_dir.mkdir(parents=True, exist_ok=True)
    sota_plotly_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # A1: Extract dimensions
    logger.info("A1: Extracting research dimensions...")
    dimensions = extract_research_dimensions(articles)
    results["dimensions"] = {k: dict(v.most_common(30)) for k, v in dimensions.items()}

    # A2: Build coverage matrices
    logger.info("A2: Building coverage matrices...")
    matrices = {}

    if dimensions["methods"] and dimensions["applications"]:
        m = build_coverage_matrix(
            articles, dimensions["methods"], dimensions["applications"],
            "Methods", "Applications",
        )
        matrices["Methods x Applications"] = m
        _plot_coverage_heatmap(
            m, "Coverage: Methods x Applications",
            sota_fig_dir / "coverage_methods_applications.png",
        )
        _generate_plotly_heatmap(
            m, "Coverage: Methods x Applications",
            sota_plotly_dir / "coverage_methods_applications.html",
        )

    if dimensions["methods"] and dimensions["datasets"]:
        m = build_coverage_matrix(
            articles, dimensions["methods"], dimensions["datasets"],
            "Methods", "Datasets",
        )
        matrices["Methods x Datasets"] = m
        _plot_coverage_heatmap(
            m, "Coverage: Methods x Datasets",
            sota_fig_dir / "coverage_methods_datasets.png",
        )

    if dimensions["methods"] and dimensions["concepts"]:
        m = build_coverage_matrix(
            articles, dimensions["methods"], dimensions["concepts"],
            "Methods", "Concepts", top_n=15,
        )
        matrices["Methods x Concepts"] = m
        _plot_coverage_heatmap(
            m, "Coverage: Methods x Concepts",
            sota_fig_dir / "coverage_methods_concepts.png",
        )

    results["matrices_shapes"] = {k: list(v.shape) for k, v in matrices.items()}

    # A3: Structural gaps
    logger.info("A3: Detecting structural gaps...")
    all_structural_gaps = []
    for name, matrix in matrices.items():
        gaps = detect_structural_gaps(matrix)
        all_structural_gaps.extend(gaps)
    all_structural_gaps.sort(key=lambda g: g["priority"], reverse=True)
    results["structural_gaps_count"] = len(all_structural_gaps)

    if all_structural_gaps:
        _plot_gap_priority_scatter(
            all_structural_gaps,
            sota_fig_dir / "gap_priority_scatter.png",
        )

    # A4: Declared gaps
    logger.info("A4: Analyzing declared gaps...")
    declared_gaps = analyze_declared_gaps(articles)
    results["declared_gaps_count"] = len(declared_gaps)

    # A5: Temporal evolution
    logger.info("A5: Analyzing temporal gap evolution...")
    evolution = analyze_temporal_gap_evolution(articles, dimensions)
    results["temporal_periods"] = len(evolution.get("methods", {}))

    if evolution:
        _plot_temporal_evolution(
            evolution,
            sota_fig_dir / "temporal_evolution.png",
        )

    # A6: Research frontiers
    logger.info("A6: Identifying research frontiers...")
    frontiers = identify_research_frontiers(articles, dimensions)
    results["frontiers_count"] = len(frontiers)

    if frontiers:
        _plot_frontier_radar(
            frontiers,
            sota_fig_dir / "frontier_radar.png",
        )

    # A7: Emergent gaps
    logger.info("A7: Detecting emergent gaps...")
    emergent_gaps = detect_emergent_gaps(frontiers, all_structural_gaps)
    results["emergent_gaps_count"] = len(emergent_gaps)

    # A8: Performance landscape
    logger.info("A8: Building performance landscape...")
    performance = build_performance_landscape(articles)
    results["performance_metrics_count"] = len(performance)

    # A9: Gap taxonomy
    logger.info("A9: Building gap taxonomy...")
    taxonomy = build_gap_taxonomy(all_structural_gaps, declared_gaps, emergent_gaps)
    results["taxonomy"] = {
        k: {"count": v["count"], "description": v["description"]}
        for k, v in taxonomy.items()
        if isinstance(v, dict) and "count" in v
    }

    # Layer B: LLM-enhanced (optional)
    llm_narrative = None
    llm_gap_interpretation = None
    llm_agenda = None

    if not skip_llm:
        logger.info("Layer B: LLM-enhanced analysis...")
        try:
            llm_narrative = synthesize_sota_narrative(dimensions, matrices, provider, model)
            if llm_narrative:
                logger.info("  SOTA narrative generated")
        except Exception as e:
            logger.warning(f"  SOTA narrative failed: {e}")

        try:
            llm_gap_interpretation = interpret_gaps(taxonomy, provider, model)
            if llm_gap_interpretation:
                logger.info("  Gap interpretation generated")
        except Exception as e:
            logger.warning(f"  Gap interpretation failed: {e}")

        try:
            llm_agenda = generate_research_agenda(taxonomy, frontiers, provider, model)
            if llm_agenda:
                logger.info("  Research agenda generated")
        except Exception as e:
            logger.warning(f"  Research agenda failed: {e}")

    # Generate report
    report_path = generate_sota_report(
        dimensions=dimensions,
        matrices=matrices,
        taxonomy=taxonomy,
        frontiers=frontiers,
        evolution=evolution,
        performance=performance,
        llm_narrative=llm_narrative,
        llm_gap_interpretation=llm_gap_interpretation,
        llm_agenda=llm_agenda,
        output_path=SOTA_DIR / "sota_gap_report.md",
    )
    results["report_path"] = str(report_path)

    # --- Save structured JSON for Knowledge Map consumption ---
    data_export = {
        "structural_gaps": [
            {
                "item_a": g.get("row", g.get("item_a", "")),
                "item_b": g.get("col", g.get("item_b", "")),
                "dimension_a": g.get("dimension_a", g.get("row_dimension", "")),
                "dimension_b": g.get("dimension_b", g.get("col_dimension", "")),
                "freq_a": g.get("row_freq", g.get("freq_a", 0)),
                "freq_b": g.get("col_freq", g.get("freq_b", 0)),
                "priority": g.get("priority", 0),
            }
            for g in all_structural_gaps
        ],
        "declared_gaps": [
            {
                "sentence": dg.get("sentence", ""),
                "article_key": dg.get("article_key", dg.get("key", "")),
                "year": dg.get("year", ""),
            }
            for dg in declared_gaps
        ],
        "frontiers": [
            {
                "item": fr.get("item", ""),
                "type": fr.get("type", ""),
                "growth_ratio": fr.get("growth_ratio", 0),
                "recent_count": fr.get("recent_count", 0),
                "uncovered_combinations": fr.get("uncovered_combinations", 0),
            }
            for fr in frontiers
        ],
        "emergent_gaps": [
            {
                "item": eg.get("item", ""),
                "growth_ratio": eg.get("growth_ratio", 0),
                "uncovered_combinations": eg.get("uncovered_combinations", 0),
            }
            for eg in emergent_gaps
        ],
        "taxonomy": {
            k: {
                "count": v.get("count", 0),
                "description": v.get("description", ""),
                "top_gaps": v.get("top_gaps", [])[:10],
            }
            for k, v in taxonomy.items()
            if isinstance(v, dict) and "count" in v
        },
        "evolution_periods": len(evolution.get("methods", {})),
        "performance_metrics_count": len(performance),
    }
    try:
        save_json(data_export, SOTA_DIR / "sota_results.json")
        logger.info(f"SOTA data saved: {len(all_structural_gaps)} gaps, "
                     f"{len(frontiers)} frontiers → sota_results.json")
    except Exception as e:
        logger.warning(f"SOTA JSON save failed: {e}")

    logger.info(
        f"Phase 2g complete: {taxonomy.get('total_gaps', 0)} gaps, "
        f"{len(frontiers)} frontiers, {len(performance)} metrics"
    )

    return results

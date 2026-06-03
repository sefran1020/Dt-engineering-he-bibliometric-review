"""Phase 2h: Reference Spectroscopy — concept evolution through cited references.

Five analyses:
1. Enhanced RPYS (year histogram with concept-colored stacked bars + deviation)
2. Concept Evolution Heatmap (top concepts x reference years matrix)
3. Concept Lifecycle (emergence -> growth -> peak -> decline per concept)
4. Seminal Works (top-cited references per concept per decade)
5. Concept Co-occurrence (how concepts co-occur within same references over time)

Plus: spectroscopy_report.md and spectroscopy_data.json
"""
from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import numpy as np

from config import OPENALEX_CACHE_DIR, SPECTROSCOPY_DIR
from src.utils import DiskCache, save_json

logger = logging.getLogger("bibliometrico.reference_spectroscopy")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_CONCEPT_SCORE = 0.3
MIN_CONCEPT_FREQ = 10
TOP_N_CONCEPTS = 30
CONCEPT_LEVEL_MAX = 2
MIN_YEAR = 1950
MAX_YEAR = 2026


# ---------------------------------------------------------------------------
# Plotly save helper (same pattern used elsewhere)
# ---------------------------------------------------------------------------

def _save_plotly_figure(fig, output_dir: Path, name: str) -> None:
    """Save Plotly figure as HTML and optionally PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)

    html_path = output_dir / f"{name}.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    logger.info(f"Saved: {html_path}")

    try:
        png_path = output_dir / f"{name}.png"
        fig.write_image(str(png_path), width=1600, height=1000, scale=2)
        logger.info(f"Saved: {png_path}")
    except (ValueError, ImportError, OSError) as e:
        logger.warning(f"PNG export failed (install kaleido): {e}")


# ---------------------------------------------------------------------------
# Cache enrichment — fetch missing fields for cached references
# ---------------------------------------------------------------------------

def _enrich_cache_if_needed(articles: list[dict]) -> int:
    """Re-fetch OpenAlex data for references whose cache entry lacks
    cited_by_count or concepts (due to a restrictive `select` in Phase 3).

    Returns number of entries updated.
    """
    from config import OPENALEX_EMAIL, OPENALEX_API_KEY, OPENALEX_RATE_LIMIT
    from src.utils import RateLimiter, create_session

    cache = DiskCache(OPENALEX_CACHE_DIR)

    # Collect all ref work IDs
    all_refs: set[str] = set()
    for a in articles:
        for ref in a.get("referenced_works") or []:
            if ref and isinstance(ref, str):
                wid = ref.split("/")[-1] if "/" in ref else ref
                if wid.startswith("W") and wid[1:].isdigit():
                    all_refs.add(wid)

    # Find which ones need enrichment
    needs_update: list[str] = []
    for wid in all_refs:
        cached = cache.get(f"work:{wid}")
        if cached and isinstance(cached, dict):
            # Missing critical fields?
            if cached.get("cited_by_count") is None or not cached.get("concepts"):
                needs_update.append(wid)
        # Not cached at all — also fetch
        elif cached is None:
            needs_update.append(wid)

    if not needs_update:
        return 0

    logger.info(
        f"Enriching cache: {len(needs_update)}/{len(all_refs)} refs need "
        f"cited_by_count/concepts data"
    )

    session = create_session()
    base_params: dict = {}
    if OPENALEX_API_KEY:
        base_params["api_key"] = OPENALEX_API_KEY
    elif OPENALEX_EMAIL:
        base_params["mailto"] = OPENALEX_EMAIL

    rate = min(OPENALEX_RATE_LIMIT * (5 if OPENALEX_API_KEY else 1), 50)
    rate_limiter = RateLimiter(rate)

    BATCH_SIZE = 25
    batches = [needs_update[i:i + BATCH_SIZE]
               for i in range(0, len(needs_update), BATCH_SIZE)]

    updated = 0
    for batch in batches:
        rate_limiter.wait()
        full_urls = [f"https://openalex.org/{wid}" for wid in batch]
        filter_str = "|".join(full_urls)
        params = {
            **base_params,
            "filter": f"openalex_id:{filter_str}",
            "select": "id,doi,authorships,publication_year,title,cited_by_count,concepts,primary_location,biblio",
            "per_page": str(BATCH_SIZE),
        }
        try:
            resp = session.get(
                "https://api.openalex.org/works",
                params=params,
                timeout=30,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            for work in results:
                oa_id = work.get("id", "")
                wid = oa_id.split("/")[-1] if "/" in oa_id else oa_id
                cache.set(f"work:{wid}", work)
                updated += 1
        except Exception as e:
            logger.warning(f"Cache enrichment batch failed: {e}")

    logger.info(f"Cache enriched: {updated} refs updated with full data")
    return updated


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def _extract_concept_name_key(c: dict) -> str:
    """Normalize concept name for grouping."""
    return (c.get("name") or "").strip()


def _build_ref_concept_data(articles: list[dict]) -> tuple[list[dict], dict]:
    """Extract reference-concept pairs from references_resolved.

    Returns:
        records: list of dicts {year, title, first_author, cited_by_count,
                                concepts: [{name, level, score}], openalex_id}
        concept_freq: Counter of concept name -> total frequency
    """
    records: list[dict] = []
    concept_freq: Counter = Counter()
    seen_ids: set[str] = set()

    for a in articles:
        for ref in a.get("references_resolved") or []:
            oa_id = ref.get("openalex_id", "")
            if oa_id in seen_ids:
                continue
            seen_ids.add(oa_id)

            year = ref.get("year")
            if not year or not isinstance(year, int):
                continue
            if year < MIN_YEAR or year > MAX_YEAR:
                continue

            concepts = []
            for c in ref.get("concepts") or []:
                score = c.get("score", 0) or 0
                level = c.get("level", 0) or 0
                name = _extract_concept_name_key(c)
                if not name:
                    continue
                if float(score) < MIN_CONCEPT_SCORE:
                    continue
                if int(level) > CONCEPT_LEVEL_MAX:
                    continue
                concepts.append({
                    "name": name,
                    "level": int(level),
                    "score": float(score),
                })
                concept_freq[name] += 1

            if not concepts:
                continue

            records.append({
                "year": year,
                "title": ref.get("title", ""),
                "first_author": ref.get("first_author", "Unknown"),
                "cited_by_count": ref.get("cited_by_count", 0) or 0,
                "concepts": concepts,
                "openalex_id": oa_id,
            })

    return records, concept_freq


def _build_ref_concept_data_from_cache(
    articles: list[dict],
) -> tuple[list[dict], dict]:
    """Fallback: read references from OpenAlex cache when references_resolved
    is missing (Phase 1i was skipped)."""
    cache = DiskCache(OPENALEX_CACHE_DIR)
    records: list[dict] = []
    concept_freq: Counter = Counter()
    seen_ids: set[str] = set()

    all_refs: set[str] = set()
    for a in articles:
        for ref in a.get("referenced_works") or []:
            if ref and isinstance(ref, str):
                all_refs.add(ref)

    logger.info(f"Fallback: reading {len(all_refs)} refs from cache...")

    for ref_url in all_refs:
        work_id = ref_url.split("/")[-1] if "/" in ref_url else ref_url
        if work_id in seen_ids:
            continue
        seen_ids.add(work_id)

        cached = cache.get(f"work:{work_id}")
        if not cached or not isinstance(cached, dict):
            continue

        year = cached.get("publication_year")
        if not year or not isinstance(year, int):
            continue
        if year < MIN_YEAR or year > MAX_YEAR:
            continue

        raw_concepts = cached.get("concepts") or []
        if not raw_concepts:
            continue

        concepts = []
        for c in raw_concepts:
            score = c.get("score", 0) or 0
            level = c.get("level", 0) or 0
            name = (c.get("display_name") or c.get("name") or "").strip()
            if not name:
                continue
            if float(score) < MIN_CONCEPT_SCORE:
                continue
            if int(level) > CONCEPT_LEVEL_MAX:
                continue
            concepts.append({
                "name": name,
                "level": int(level),
                "score": float(score),
            })
            concept_freq[name] += 1

        if not concepts:
            continue

        # Extract first author
        authorships = cached.get("authorships") or []
        first_author = "Unknown"
        if authorships:
            author = authorships[0].get("author", {})
            disp = author.get("display_name", "")
            if disp:
                first_author = disp.split()[-1] if " " in disp else disp

        records.append({
            "year": year,
            "title": cached.get("title", ""),
            "first_author": first_author,
            "cited_by_count": cached.get("cited_by_count", 0) or 0,
            "concepts": concepts,
            "openalex_id": cached.get("id", ""),
        })

    return records, concept_freq


def _build_ref_data_from_article_proxy(
    articles: list[dict],
) -> tuple[list[dict], Counter]:
    """Fallback: use article-level concepts/keywords as thematic proxy for references.

    When references lack their own concept data, each reference inherits the
    thematic profile of its citing article. This is methodologically justified:
    a reference cited by an article on 'LSTM + forex prediction' participates
    in that thematic spectrum.

    Data sources (in priority order):
    1. Article concepts from OpenAlex (name + score)
    2. Author keywords (parsed from string)
    3. Keywords Plus / index terms

    References come from referenced_works_detailed (Crossref) or
    referenced_works_raw with year extraction.
    """
    records: list[dict] = []
    concept_freq: Counter = Counter()
    seen_refs: set[str] = set()

    # Build DOI→cited_by_count map from OpenAlex cache for citation enrichment
    cache = DiskCache(OPENALEX_CACHE_DIR)
    _doi_to_cites: dict[str, int] = {}
    _oa_id_to_cites: dict[str, int] = {}
    all_ref_urls: set[str] = set()
    for a in articles:
        for ref in a.get("referenced_works") or []:
            if ref and isinstance(ref, str):
                all_ref_urls.add(ref)
    for ref_url in all_ref_urls:
        work_id = ref_url.split("/")[-1] if "/" in ref_url else ref_url
        cached = cache.get(f"work:{work_id}")
        if cached and isinstance(cached, dict):
            cites = cached.get("cited_by_count", 0) or 0
            _oa_id_to_cites[ref_url] = cites
            ref_doi = cached.get("doi", "")
            if ref_doi:
                # Normalize DOI
                ref_doi = ref_doi.replace("https://doi.org/", "").lower().strip()
                _doi_to_cites[ref_doi] = cites

    for a in articles:
        # Build concept list from article-level data
        article_concepts = []

        # Source 1: OpenAlex concepts (structured, with scores)
        for c in a.get("concepts") or []:
            name = (c.get("name") or c.get("display_name") or "").strip()
            score = c.get("score", 0) or 0
            level = c.get("level", 0) or 0
            if name and float(score) >= MIN_CONCEPT_SCORE and int(level) <= CONCEPT_LEVEL_MAX:
                article_concepts.append({
                    "name": name,
                    "level": int(level),
                    "score": float(score),
                })

        # Source 2: Author keywords (string or list)
        kw_raw = a.get("author_keywords", "") or ""
        if isinstance(kw_raw, str) and kw_raw.strip():
            for kw in kw_raw.split(";"):
                kw = kw.strip()
                if kw and len(kw) > 2:
                    article_concepts.append({
                        "name": kw,
                        "level": 2,
                        "score": 0.5,
                    })

        # Source 3: Keywords Plus / index terms
        kp_raw = a.get("keywords_plus", "") or a.get("index_keywords", "") or ""
        if isinstance(kp_raw, str) and kp_raw.strip():
            for kw in kp_raw.split(";"):
                kw = kw.strip()
                if kw and len(kw) > 2:
                    # Avoid duplicates with author keywords
                    if not any(c["name"].lower() == kw.lower() for c in article_concepts):
                        article_concepts.append({
                            "name": kw,
                            "level": 3,
                            "score": 0.3,
                        })

        if not article_concepts:
            continue

        # Extract references with year data
        refs = a.get("referenced_works_detailed") or []
        for ref in refs:
            # Build a unique key for dedup
            doi = ref.get("doi", "")
            ref_key = doi or f"{ref.get('author', '')}_{ref.get('year', '')}_{ref.get('first_page', '')}"
            if not ref_key or ref_key in seen_refs:
                continue

            # Extract year
            year = ref.get("year")
            if isinstance(year, str) and year.strip():
                try:
                    year = int(float(year))
                except (ValueError, TypeError):
                    continue
            if not year or not isinstance(year, (int, float)):
                continue
            year = int(year)
            if year < MIN_YEAR or year > MAX_YEAR:
                continue

            seen_refs.add(ref_key)

            # Each ref inherits citing article's concepts
            for c in article_concepts:
                concept_freq[c["name"]] += 1

            first_author = ref.get("author", "Unknown")
            if isinstance(first_author, str) and " and " in first_author:
                first_author = first_author.split(" and ")[0]

            # Try to recover cited_by_count from OpenAlex cache via DOI
            cites = 0
            if doi:
                norm_doi = doi.replace("https://doi.org/", "").lower().strip()
                cites = _doi_to_cites.get(norm_doi, 0)

            records.append({
                "year": year,
                "title": ref.get("article_title", "") or ref.get("title", ""),
                "first_author": first_author or "Unknown",
                "cited_by_count": cites,
                "concepts": article_concepts,
                "openalex_id": "",
                "proxy_source": "article_level",
            })

        # Also use referenced_works_raw if detailed refs are sparse
        if not refs:
            for raw_ref in (a.get("referenced_works_raw") or [])[:50]:
                if isinstance(raw_ref, str):
                    # Try to extract year from raw reference string
                    import re
                    year_match = re.search(r'\b(19[5-9]\d|20[0-2]\d)\b', raw_ref)
                    if not year_match:
                        continue
                    year = int(year_match.group(1))
                    if year < MIN_YEAR or year > MAX_YEAR:
                        continue

                    ref_key = raw_ref[:80]
                    if ref_key in seen_refs:
                        continue
                    seen_refs.add(ref_key)

                    for c in article_concepts:
                        concept_freq[c["name"]] += 1

                    records.append({
                        "year": year,
                        "title": raw_ref[:120],
                        "first_author": raw_ref.split(",")[0][:40] if "," in raw_ref else "Unknown",
                        "cited_by_count": 0,
                        "concepts": article_concepts,
                        "openalex_id": "",
                        "proxy_source": "raw_reference",
                    })

    logger.info(
        f"Article-proxy fallback: {len(records)} refs with "
        f"{len(concept_freq)} unique concepts from article-level data"
    )
    return records, concept_freq


def _get_top_concepts(concept_freq: Counter) -> list[str]:
    """Get top N concepts that meet the minimum frequency threshold."""
    filtered = {k: v for k, v in concept_freq.items() if v >= MIN_CONCEPT_FREQ}
    return [name for name, _ in Counter(filtered).most_common(TOP_N_CONCEPTS)]


# ---------------------------------------------------------------------------
# Analysis 1: Enhanced RPYS
# ---------------------------------------------------------------------------

def compute_enhanced_rpys(
    records: list[dict],
    top_concepts: list[str],
    output_dir: Path,
) -> dict:
    """Enhanced RPYS: year histogram with concept-colored stacked bars + deviation."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.ndimage import gaussian_filter1d

    # Build year -> concept -> count matrix
    year_concept_counts: dict[int, Counter] = defaultdict(Counter)
    year_total: Counter = Counter()

    for rec in records:
        y = rec["year"]
        year_total[y] += 1
        for c in rec["concepts"]:
            if c["name"] in top_concepts:
                year_concept_counts[y][c["name"]] += 1

    if not year_total:
        return {"status": "no_data"}

    min_yr = min(year_total.keys())
    max_yr = max(year_total.keys())
    all_years = list(range(min_yr, max_yr + 1))
    counts = np.array([year_total.get(y, 0) for y in all_years], dtype=float)

    # Deviation from running median (5-year window)
    from scipy.ndimage import median_filter
    running_median = median_filter(counts, size=5, mode="nearest")
    deviation = counts - running_median
    smooth_deviation = gaussian_filter1d(deviation.astype(float), sigma=2)

    # Peak years (deviation > 1 std)
    dev_std = np.std(smooth_deviation)
    peak_years = [
        all_years[i] for i in range(len(all_years))
        if smooth_deviation[i] > dev_std
    ]

    # --- Stacked bar chart ---
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=(
            "Reference Year Frequency (concept-colored stacking)",
            "RPYS Deviation from Running Median (smoothed)",
        ),
        vertical_spacing=0.08,
        row_heights=[0.6, 0.4],
    )

    # Color palette
    colors = [
        "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
        "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac",
        "#86bcb6", "#8cd17d", "#b6992d", "#499894", "#d37295",
        "#a0cbe8", "#ffbe7d", "#d4a6c8", "#fabfd2", "#d7b5a6",
        "#79706e", "#b3e2cd", "#fdcdac", "#cbd5e8", "#f4cae4",
        "#e6f5c9", "#fff2ae", "#f1e2cc", "#cccccc", "#d9d9d9",
    ]

    # "Other" bar (refs not matching top concepts)
    other_per_year = []
    concept_per_year: dict[str, list[int]] = {cn: [] for cn in top_concepts}
    for y in all_years:
        total = year_total.get(y, 0)
        concept_sum = 0
        for cn in top_concepts:
            val = year_concept_counts.get(y, {}).get(cn, 0)
            concept_per_year[cn].append(val)
            concept_sum += val
        other_per_year.append(max(0, total - concept_sum))

    year_labels = [str(y) for y in all_years]

    # Add concept bars (stacked)
    for i, cn in enumerate(top_concepts[:15]):  # limit legend to 15 for readability
        fig.add_trace(go.Bar(
            x=year_labels,
            y=concept_per_year[cn],
            name=cn,
            marker_color=colors[i % len(colors)],
            hovertemplate=f"{cn}<br>Year %{{x}}: %{{y}}<extra></extra>",
        ), row=1, col=1)

    # Add "Other" bar
    fig.add_trace(go.Bar(
        x=year_labels, y=other_per_year,
        name="Other concepts",
        marker_color="#d9d9d9",
        hovertemplate="Other<br>Year %{x}: %{y}<extra></extra>",
    ), row=1, col=1)

    # Smoothed line overlay
    smoothed_total = gaussian_filter1d(counts, sigma=2)
    fig.add_trace(go.Scatter(
        x=year_labels, y=smoothed_total,
        mode="lines", line=dict(color="black", width=2, dash="dot"),
        name="Smoothed total", showlegend=True,
    ), row=1, col=1)

    # Bottom: deviation bars
    dev_colors = ["#e15759" if d > 0 else "#4e79a7" for d in smooth_deviation]
    fig.add_trace(go.Bar(
        x=year_labels, y=smooth_deviation.tolist(),
        marker_color=dev_colors, name="Deviation",
        hovertemplate="Year %{x}: deviation %{y:.1f}<extra></extra>",
        showlegend=False,
    ), row=2, col=1)

    fig.update_layout(
        barmode="stack",
        title="Enhanced Reference Publication Year Spectroscopy (RPYS)",
        width=1800, height=1000, paper_bgcolor="white",
        showlegend=True,
        legend=dict(font=dict(size=9), orientation="h", y=-0.15),
    )
    fig.update_xaxes(title_text="Reference Publication Year", row=2, col=1)
    fig.update_yaxes(title_text="Number of References", row=1, col=1)
    fig.update_yaxes(title_text="Deviation", row=2, col=1)

    _save_plotly_figure(fig, output_dir, "rpys_enhanced")

    return {
        "peak_years": peak_years,
        "total_refs": int(counts.sum()),
        "year_range": [min_yr, max_yr],
        "deviation_std": round(float(dev_std), 2),
    }


# ---------------------------------------------------------------------------
# Analysis 2: Concept Evolution Heatmap
# ---------------------------------------------------------------------------

def compute_concept_evolution_heatmap(
    records: list[dict],
    top_concepts: list[str],
    output_dir: Path,
) -> dict:
    """Top N concepts x reference years frequency heatmap."""
    import plotly.graph_objects as go

    # Build matrix: concept x year
    year_concept: dict[str, Counter] = {cn: Counter() for cn in top_concepts}
    for rec in records:
        y = rec["year"]
        for c in rec["concepts"]:
            if c["name"] in year_concept:
                year_concept[c["name"]][y] += 1

    # Determine year range from data
    all_years_set: set[int] = set()
    for cn in top_concepts:
        all_years_set.update(year_concept[cn].keys())
    if not all_years_set:
        return {"status": "no_data"}

    min_yr = min(all_years_set)
    max_yr = max(all_years_set)
    all_years = list(range(min_yr, max_yr + 1))

    z_matrix = []
    for cn in top_concepts:
        row = [year_concept[cn].get(y, 0) for y in all_years]
        z_matrix.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=z_matrix,
        x=[str(y) for y in all_years],
        y=top_concepts,
        colorscale="YlOrRd",
        hovertemplate="Concept: %{y}<br>Year: %{x}<br>Frequency: %{z}<extra></extra>",
    ))

    fig.update_layout(
        title="Concept Evolution Heatmap (reference years)",
        xaxis_title="Reference Publication Year",
        yaxis_title="Concept",
        width=1800, height=max(600, len(top_concepts) * 25 + 200),
        paper_bgcolor="white",
        yaxis=dict(autorange="reversed"),
    )

    _save_plotly_figure(fig, output_dir, "concept_evolution_heatmap")

    return {
        "n_concepts": len(top_concepts),
        "year_range": [min_yr, max_yr],
    }


# ---------------------------------------------------------------------------
# Analysis 3: Concept Lifecycle
# ---------------------------------------------------------------------------

def compute_concept_lifecycle(
    records: list[dict],
    top_concepts: list[str],
    output_dir: Path,
) -> list[dict]:
    """Timeline per concept: emergence, growth, peak, decline phases."""
    import plotly.graph_objects as go

    # Build year series per concept
    concept_years: dict[str, Counter] = {cn: Counter() for cn in top_concepts}
    for rec in records:
        y = rec["year"]
        for c in rec["concepts"]:
            if c["name"] in concept_years:
                concept_years[c["name"]][y] += 1

    lifecycles = []
    fig = go.Figure()

    colors = [
        "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
        "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac",
        "#86bcb6", "#8cd17d", "#b6992d", "#499894", "#d37295",
    ]

    for i, cn in enumerate(top_concepts[:15]):  # limit to top 15 for readability
        yc = concept_years[cn]
        if not yc:
            continue

        years_sorted = sorted(yc.keys())
        counts = [yc[y] for y in years_sorted]

        # Determine lifecycle phases
        emergence_year = years_sorted[0]
        peak_year = years_sorted[counts.index(max(counts))]
        total = sum(counts)

        # Determine phase: cumulative 10% = emergence, 10-50% = growth, 50-90% = peak, >90% = decline
        cumsum = np.cumsum(counts)
        pct = cumsum / total if total > 0 else cumsum

        growth_start = emergence_year
        peak_start = emergence_year
        decline_start = years_sorted[-1]

        for j, p in enumerate(pct):
            if p >= 0.1 and growth_start == emergence_year and j > 0:
                growth_start = years_sorted[j]
            if p >= 0.5 and peak_start == emergence_year:
                peak_start = years_sorted[j]
            if p >= 0.9:
                decline_start = years_sorted[j]
                break

        lifecycle = {
            "concept": cn,
            "emergence_year": emergence_year,
            "growth_year": growth_start,
            "peak_year": peak_year,
            "decline_year": decline_start,
            "last_year": years_sorted[-1],
            "total_refs": total,
            "max_annual": max(counts),
        }
        lifecycles.append(lifecycle)

        # Plot line
        fig.add_trace(go.Scatter(
            x=years_sorted, y=counts,
            mode="lines+markers",
            name=cn,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=4),
            hovertemplate=f"{cn}<br>Year: %{{x}}<br>Refs: %{{y}}<extra></extra>",
        ))

    fig.update_layout(
        title="Concept Lifecycle: Temporal Evolution of Key Concepts",
        xaxis_title="Reference Publication Year",
        yaxis_title="Number of References",
        width=1600, height=800, paper_bgcolor="white",
        showlegend=True,
        legend=dict(font=dict(size=9)),
    )

    _save_plotly_figure(fig, output_dir, "concept_lifecycle")

    return lifecycles


# ---------------------------------------------------------------------------
# Analysis 4: Seminal Works
# ---------------------------------------------------------------------------

def compute_seminal_works(
    records: list[dict],
    top_concepts: list[str],
    output_dir: Path,
) -> dict:
    """Top-cited references per concept per decade."""
    import plotly.graph_objects as go

    # Group records by concept and decade
    concept_decade_works: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for rec in records:
        y = rec["year"]
        decade = f"{(y // 10) * 10}s"
        for c in rec["concepts"]:
            if c["name"] in top_concepts:
                concept_decade_works[c["name"]][decade].append(rec)

    # Build table data: top 3 per concept per decade
    table_rows = []
    for cn in top_concepts:
        decades = concept_decade_works.get(cn, {})
        for decade in sorted(decades.keys()):
            works = decades[decade]
            works_sorted = sorted(
                works, key=lambda w: w.get("cited_by_count", 0), reverse=True
            )
            for w in works_sorted[:3]:
                table_rows.append({
                    "concept": cn,
                    "decade": decade,
                    "year": w["year"],
                    "first_author": w["first_author"],
                    "title": (w["title"] or "")[:80],
                    "cited_by_count": w.get("cited_by_count", 0),
                    "openalex_id": w.get("openalex_id", ""),
                })

    if not table_rows:
        return {"status": "no_data", "rows": []}

    # Build Plotly table
    header_vals = ["Concept", "Decade", "Year", "Author", "Title", "Citations"]
    cell_vals = [
        [r["concept"] for r in table_rows],
        [r["decade"] for r in table_rows],
        [r["year"] for r in table_rows],
        [r["first_author"] for r in table_rows],
        [r["title"] for r in table_rows],
        [r["cited_by_count"] for r in table_rows],
    ]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_vals,
            fill_color="#4e79a7",
            font=dict(color="white", size=12),
            align="left",
        ),
        cells=dict(
            values=cell_vals,
            fill_color=[
                ["#f0f0f0" if i % 2 == 0 else "white" for i in range(len(table_rows))]
            ] * len(header_vals),
            font=dict(size=11),
            align="left",
            height=28,
        ),
    )])

    fig.update_layout(
        title="Seminal Works: Top-Cited References per Concept per Decade",
        width=1600, height=max(600, len(table_rows) * 28 + 200),
        paper_bgcolor="white",
    )

    _save_plotly_figure(fig, output_dir, "seminal_works_table")

    return {
        "n_rows": len(table_rows),
        "n_concepts": len(set(r["concept"] for r in table_rows)),
        "rows": table_rows,
    }


# ---------------------------------------------------------------------------
# Analysis 5: Concept Co-occurrence
# ---------------------------------------------------------------------------

def compute_concept_cooccurrence(
    records: list[dict],
    top_concepts: list[str],
    output_dir: Path,
) -> dict:
    """How concepts co-occur within same references over time."""
    import plotly.graph_objects as go

    # Build co-occurrence matrix
    top_set = set(top_concepts)
    cooccur: Counter = Counter()
    n_refs_with_multi = 0

    for rec in records:
        ref_concepts = [
            c["name"] for c in rec["concepts"] if c["name"] in top_set
        ]
        ref_concepts = list(set(ref_concepts))  # deduplicate within ref
        if len(ref_concepts) >= 2:
            n_refs_with_multi += 1
            for pair in combinations(sorted(ref_concepts), 2):
                cooccur[pair] += 1

    if not cooccur:
        return {"status": "no_data"}

    # Build matrix for top concepts
    n = len(top_concepts)
    matrix = np.zeros((n, n), dtype=int)
    idx = {cn: i for i, cn in enumerate(top_concepts)}

    for (a, b), count in cooccur.items():
        if a in idx and b in idx:
            matrix[idx[a]][idx[b]] = count
            matrix[idx[b]][idx[a]] = count

    # Diagonal = self-frequency (total refs per concept)
    concept_totals: Counter = Counter()
    for rec in records:
        for c in rec["concepts"]:
            if c["name"] in top_set:
                concept_totals[c["name"]] += 1
    for cn in top_concepts:
        if cn in idx:
            matrix[idx[cn]][idx[cn]] = concept_totals.get(cn, 0)

    fig = go.Figure(data=go.Heatmap(
        z=matrix.tolist(),
        x=top_concepts,
        y=top_concepts,
        colorscale="Blues",
        hovertemplate="Row: %{y}<br>Col: %{x}<br>Co-occurrences: %{z}<extra></extra>",
    ))

    fig.update_layout(
        title="Concept Co-occurrence in Referenced Works",
        width=1200, height=1000, paper_bgcolor="white",
        xaxis=dict(tickangle=45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9), autorange="reversed"),
    )

    _save_plotly_figure(fig, output_dir, "concept_cooccurrence")

    # Top pairs
    top_pairs = cooccur.most_common(20)
    return {
        "n_refs_with_multiple_concepts": n_refs_with_multi,
        "n_unique_pairs": len(cooccur),
        "top_pairs": [
            {"concepts": list(pair), "count": count}
            for pair, count in top_pairs
        ],
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _generate_report(
    records: list[dict],
    top_concepts: list[str],
    concept_freq: Counter,
    rpys_result: dict,
    heatmap_result: dict,
    lifecycles: list[dict],
    seminal_result: dict,
    cooccur_result: dict,
    output_dir: Path,
) -> None:
    """Generate spectroscopy_report.md summary."""
    lines = [
        "# Reference Spectroscopy Report",
        "",
        "## Overview",
        f"- **References analyzed**: {len(records)}",
        f"- **Unique concepts extracted**: {len(concept_freq)}",
        f"- **Top concepts (freq >= {MIN_CONCEPT_FREQ})**: {len(top_concepts)}",
        f"- **Concept score threshold**: >= {MIN_CONCEPT_SCORE}",
        f"- **Concept level**: 0-{CONCEPT_LEVEL_MAX}",
        "",
    ]

    # RPYS summary
    lines.append("## 1. Enhanced RPYS")
    if rpys_result.get("status") != "no_data":
        lines.append(f"- Year range: {rpys_result.get('year_range', [])}")
        lines.append(f"- Total referenced works: {rpys_result.get('total_refs', 0)}")
        lines.append(f"- Deviation std: {rpys_result.get('deviation_std', 0)}")
        peak_years = rpys_result.get("peak_years", [])
        if peak_years:
            lines.append(f"- Peak years (above 1 std): {', '.join(str(y) for y in peak_years[:15])}")
    else:
        lines.append("- *Insufficient data*")
    lines.append("")

    # Heatmap summary
    lines.append("## 2. Concept Evolution Heatmap")
    lines.append(f"- Concepts visualized: {heatmap_result.get('n_concepts', 0)}")
    lines.append(f"- Year range: {heatmap_result.get('year_range', [])}")
    lines.append("")

    # Lifecycle summary
    lines.append("## 3. Concept Lifecycle")
    lines.append("")
    if lifecycles:
        lines.append("| Concept | Emergence | Peak Year | Total Refs | Max Annual |")
        lines.append("|---------|-----------|-----------|------------|------------|")
        for lc in lifecycles[:20]:
            lines.append(
                f"| {lc['concept']} | {lc['emergence_year']} | "
                f"{lc['peak_year']} | {lc['total_refs']} | {lc['max_annual']} |"
            )
    lines.append("")

    # Seminal works summary
    lines.append("## 4. Seminal Works")
    n_sem = seminal_result.get("n_rows", 0)
    lines.append(f"- Entries in table: {n_sem}")
    lines.append(f"- Concepts covered: {seminal_result.get('n_concepts', 0)}")
    lines.append("")

    # Co-occurrence summary
    lines.append("## 5. Concept Co-occurrence")
    if cooccur_result.get("status") != "no_data":
        lines.append(
            f"- References with multiple concepts: "
            f"{cooccur_result.get('n_refs_with_multiple_concepts', 0)}"
        )
        lines.append(
            f"- Unique concept pairs: {cooccur_result.get('n_unique_pairs', 0)}"
        )
        top_pairs = cooccur_result.get("top_pairs", [])
        if top_pairs:
            lines.append("")
            lines.append("### Top co-occurring concept pairs")
            lines.append("| Concept A | Concept B | Count |")
            lines.append("|-----------|-----------|-------|")
            for p in top_pairs[:15]:
                a, b = p["concepts"]
                lines.append(f"| {a} | {b} | {p['count']} |")
    else:
        lines.append("- *Insufficient data for co-occurrence analysis*")
    lines.append("")

    # Top concepts list
    lines.append("## Top Concepts by Frequency")
    lines.append("")
    lines.append("| Rank | Concept | Frequency |")
    lines.append("|------|---------|-----------|")
    for i, cn in enumerate(top_concepts, 1):
        lines.append(f"| {i} | {cn} | {concept_freq[cn]} |")
    lines.append("")

    report_path = output_dir / "spectroscopy_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Saved: {report_path}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_phase2h(articles: list[dict]) -> dict:
    """Phase 2h: Reference Spectroscopy.

    1. Extract reference-concept data (from references_resolved or cache fallback)
    2. Filter top concepts
    3. Run 5 analyses with visualizations
    4. Generate report + data JSON
    """
    logger.info("=" * 60)
    logger.info("Phase 2h: Reference Spectroscopy")
    logger.info("=" * 60)

    output_dir = SPECTROSCOPY_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract data — try references_resolved first, cache, then article-level proxy
    has_resolved = any(
        a.get("references_resolved") for a in articles
    )
    if has_resolved:
        logger.info("Using references_resolved from Phase 1i")
        records, concept_freq = _build_ref_concept_data(articles)
    else:
        # Enrich cache if refs are missing cited_by_count/concepts
        _enrich_cache_if_needed(articles)
        logger.info("references_resolved not found — falling back to cache")
        records, concept_freq = _build_ref_concept_data_from_cache(articles)

    # Fallback: use article-level concepts/keywords as proxy for reference themes
    if len(records) < 10:
        logger.info("Insufficient ref-level concepts — using article-level proxy")
        records, concept_freq = _build_ref_data_from_article_proxy(articles)

    logger.info(f"Extracted {len(records)} refs with concepts, "
                f"{len(concept_freq)} unique concepts")

    if len(records) < 10:
        logger.warning("Not enough reference data for spectroscopy analysis")
        return {"status": "insufficient_data", "n_refs_analyzed": len(records)}

    # 2. Top concepts
    top_concepts = _get_top_concepts(concept_freq)
    logger.info(f"Top concepts (freq >= {MIN_CONCEPT_FREQ}): {len(top_concepts)}")

    if not top_concepts:
        logger.warning("No concepts meet minimum frequency threshold")
        return {
            "status": "no_frequent_concepts",
            "n_refs_analyzed": len(records),
            "n_concepts": len(concept_freq),
        }

    # 3. Run analyses
    logger.info("Analysis 1/5: Enhanced RPYS...")
    rpys_result = compute_enhanced_rpys(records, top_concepts, output_dir)

    logger.info("Analysis 2/5: Concept Evolution Heatmap...")
    heatmap_result = compute_concept_evolution_heatmap(
        records, top_concepts, output_dir
    )

    logger.info("Analysis 3/5: Concept Lifecycle...")
    lifecycles = compute_concept_lifecycle(records, top_concepts, output_dir)

    logger.info("Analysis 4/5: Seminal Works...")
    seminal_result = compute_seminal_works(records, top_concepts, output_dir)

    logger.info("Analysis 5/5: Concept Co-occurrence...")
    cooccur_result = compute_concept_cooccurrence(
        records, top_concepts, output_dir
    )

    # 4. Report
    _generate_report(
        records, top_concepts, concept_freq,
        rpys_result, heatmap_result, lifecycles,
        seminal_result, cooccur_result, output_dir,
    )

    # 5. Data JSON
    data_export = {
        "n_refs_analyzed": len(records),
        "n_concepts": len(concept_freq),
        "n_top_concepts": len(top_concepts),
        "top_concepts": [
            {"name": cn, "frequency": concept_freq[cn]}
            for cn in top_concepts
        ],
        "rpys": rpys_result,
        "heatmap": {k: v for k, v in heatmap_result.items() if k != "status"},
        "lifecycles": lifecycles,
        "seminal_works": {
            "n_rows": seminal_result.get("n_rows", 0),
            "rows": seminal_result.get("rows", []),
        },
        "cooccurrence": {
            k: v for k, v in cooccur_result.items() if k != "status"
        },
    }
    save_json(data_export, output_dir / "spectroscopy_data.json")

    result = {
        "status": "ok",
        "n_refs_analyzed": len(records),
        "n_concepts": len(top_concepts),
        "output_dir": str(output_dir),
    }
    logger.info(f"Phase 2h complete — {len(records)} refs, {len(top_concepts)} concepts")
    return result

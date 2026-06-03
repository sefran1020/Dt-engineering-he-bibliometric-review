"""
Replication Wrapper for Inductive Topic Discovery
====================================================
Runs multiple replicates with different seeds to measure
stability and reproducibility of the inductive analysis.

Mejora 4: Replicabilidad intra-modelo e inter-modelo.
"""
from __future__ import annotations

import logging
from datetime import datetime

from src.inductive.config import ExperimentConfig
from src.inductive.pipeline import InductivePipeline
from src.inductive.verification import normalize_text

logger = logging.getLogger("bibliometrico.inductive.replication")


def run_replicates(
    articles: list[dict],
    config_base: ExperimentConfig,
    n: int = 3,
    seed_list: list[int] = None,
) -> dict:
    """
    Run multiple replicates of the inductive analysis.

    Each replicate uses a different batch seed while keeping
    all other parameters constant. Computes stability metrics
    to demonstrate methodological robustness.

    Args:
        articles: List of articles with abstracts
        config_base: Base experiment configuration
        n: Number of replicates
        seed_list: Explicit seed list. If None, uses [42, 123, 456, ...]

    Returns:
        dict with:
        - replicate_results: list of results per run
        - stability_report: aggregated stability metrics
    """
    if seed_list is None:
        seed_list = [42 + i * 111 for i in range(n)]

    if len(seed_list) < n:
        raise ValueError(f"seed_list has {len(seed_list)} seeds but n={n} replicates requested")

    logger.info("=" * 60)
    logger.info(f"REPLICATION: Running {n} replicates")
    logger.info("=" * 60)

    replicate_results = []

    for i in range(n):
        seed = seed_list[i]
        logger.info(f"\n  Replicate {i+1}/{n} (seed={seed})")

        # Create replicate config
        rep_config = ExperimentConfig.for_replicate(config_base, seed)

        # Run pipeline
        pipeline = InductivePipeline(articles, rep_config)
        results = pipeline.run()

        replicate_results.append({
            "replicate_index": i,
            "seed": seed,
            "session_id": results.get("session_id", ""),
            "results": results,
        })

    # Compute stability metrics
    stability = _compute_stability(replicate_results)

    logger.info("\n  STABILITY REPORT:")
    logger.info(f"    Themes per run: {stability['n_themes_per_run']}")
    logger.info(f"    Taxonomy overlap (avg Jaccard): {stability['avg_taxonomy_overlap']:.3f}")
    logger.info(f"    Grounding stability (std): {stability['grounding_std']:.3f}")
    logger.info(f"    Axis stability (avg Jaccard): {stability['avg_axis_overlap']:.3f}")

    return {
        "n_replicates": n,
        "seeds": seed_list[:n],
        "base_config": config_base.to_dict(),
        "timestamp": datetime.now().isoformat(),
        "replicate_sessions": [r["session_id"] for r in replicate_results],
        "stability_report": stability,
    }


def _compute_stability(replicate_results: list[dict]) -> dict:
    """Compute stability metrics across replicates."""
    n_themes_list = []
    grounding_list = []
    flags_list = []
    theme_name_sets = []
    axis_name_sets = []

    for rep in replicate_results:
        results = rep["results"]
        p1 = results.get("phase1_thematic_mapping", {})
        p2 = results.get("phase2_cross_analysis", {})

        # Theme count
        taxonomy = p1.get("synthesis", {}).get("taxonomy", [])
        n_themes_list.append(len(taxonomy))

        # Theme names (normalized)
        names = set()
        for t in taxonomy:
            name = t.get("theme", "")
            if name:
                names.add(normalize_text(name))
        theme_name_sets.append(names)

        # Grounding
        ctrl = p1.get("hallucination_control", {})
        grounding_list.append(ctrl.get("avg_grounding_score", 0))
        flags_list.append(ctrl.get("total_hallucination_flags", 0))

        # Axes
        axes = set()
        for ax in p2.get("analytical_axes", []):
            name = ax.get("axis", "")
            if name:
                axes.add(normalize_text(name))
        axis_name_sets.append(axes)

    # Pairwise Jaccard for themes
    taxonomy_overlaps = _pairwise_jaccard(theme_name_sets)
    axis_overlaps = _pairwise_jaccard(axis_name_sets)

    # Statistics
    import statistics as stats

    return {
        "n_themes_per_run": n_themes_list,
        "n_themes_mean": round(stats.mean(n_themes_list), 1) if n_themes_list else 0,
        "n_themes_std": round(stats.stdev(n_themes_list), 2) if len(n_themes_list) > 1 else 0,
        "avg_taxonomy_overlap": round(stats.mean(taxonomy_overlaps), 3) if taxonomy_overlaps else 0,
        "avg_grounding": round(stats.mean(grounding_list), 3) if grounding_list else 0,
        "grounding_std": round(stats.stdev(grounding_list), 3) if len(grounding_list) > 1 else 0,
        "avg_flags": round(stats.mean(flags_list), 1) if flags_list else 0,
        "flags_per_run": flags_list,
        "avg_axis_overlap": round(stats.mean(axis_overlaps), 3) if axis_overlaps else 0,
    }


def _pairwise_jaccard(sets: list[set]) -> list[float]:
    """Compute all pairwise Jaccard similarities."""
    overlaps = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            if not a and not b:
                overlaps.append(1.0)
            elif not a or not b:
                overlaps.append(0.0)
            else:
                overlaps.append(len(a & b) / len(a | b))
    return overlaps

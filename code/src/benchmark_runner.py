"""
Benchmark Runner for Citation Classification
==============================================
Coordinates systematic benchmarking across models, prompts,
and replicates to evaluate protocol invariance.

Mejora 12 de mejorasTriangulacion: capa de benchmarking interno.
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from config import OUTPUT_DIR

logger = logging.getLogger("bibliometrico.benchmark")


@dataclass
class BenchmarkSpec:
    """Specification for a benchmark run."""
    corpus: list[dict]
    task: str = "citation_classification"  # or "inductive_discovery"
    models: list[dict] = field(default_factory=list)
    prompt_versions: list[str] = field(default_factory=lambda: ["v1"])
    n_replicates: int = 1
    export_dir: Path = None
    max_citations: int = 30
    article_key: str = None

    def __post_init__(self):
        if self.export_dir is None:
            self.export_dir = Path(OUTPUT_DIR) / "benchmark"


def run_benchmark(spec: BenchmarkSpec) -> dict:
    """
    Execute a systematic benchmark across models x prompts x replicates.

    For each combination:
    - Runs the appropriate analyzer
    - Collects results and metrics
    - Runs triangulation across all models

    Args:
        spec: BenchmarkSpec defining the benchmark parameters

    Returns:
        dict with benchmark results, stability metrics, and file paths.
    """
    from src.citation.config import CitationExperimentConfig
    from src.llm_analyzer import LLMAnalyzer, run_phase4b
    from src.llm_triangulation import ModelConfig, run_triangulation

    spec.export_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    logger.info("=" * 60)
    logger.info("BENCHMARK RUNNER")
    logger.info("=" * 60)
    logger.info(f"  Task: {spec.task}")
    logger.info(f"  Models: {len(spec.models)}")
    logger.info(f"  Prompt versions: {spec.prompt_versions}")
    logger.info(f"  Replicates per combo: {spec.n_replicates}")
    logger.info(f"  Export dir: {spec.export_dir}")

    run_results = []

    if spec.task == "citation_classification":
        run_results = _benchmark_citation(spec, session_id)
    else:
        logger.error(f"Unknown task: {spec.task}")
        return {"error": f"Unknown task: {spec.task}"}

    # Run triangulation across all models (if >1 model)
    triangulation_result = None
    if len(spec.models) > 1:
        try:
            tri_result = run_triangulation(
                articles=spec.corpus,
                models=spec.models,
                phases=["4b"],
                article_key=spec.article_key,
                max_citations=spec.max_citations,
            )
            triangulation_result = {
                "session_id": tri_result.get("triangulation_session_id", ""),
                "agreement": tri_result.get("phase_4b", {}).get("agreement", {}),
            }
        except Exception as e:
            logger.error(f"Triangulation failed: {e}")
            triangulation_result = {"error": str(e)}

    # Export benchmark summary CSVs
    csv_paths = _export_benchmark_csvs(
        spec.export_dir, session_id, spec, run_results, triangulation_result,
    )

    result = {
        "session_id": session_id,
        "timestamp": timestamp,
        "spec": {
            "task": spec.task,
            "n_models": len(spec.models),
            "models": [m.get("model", "") for m in spec.models],
            "prompt_versions": spec.prompt_versions,
            "n_replicates": spec.n_replicates,
        },
        "n_runs": len(run_results),
        "runs": run_results,
        "triangulation": triangulation_result,
        "csv_paths": {k: str(v) for k, v in csv_paths.items()},
    }

    # Save full results JSON
    results_path = spec.export_dir / f"benchmark_results_{session_id}.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"  Results saved: {results_path}")

    return result


def _benchmark_citation(spec: BenchmarkSpec, session_id: str) -> list[dict]:
    """Run citation classification benchmark."""
    from src.citation.config import CitationExperimentConfig
    from src.llm_analyzer import LLMAnalyzer

    run_results = []

    for model_spec in spec.models:
        provider = model_spec["provider"]
        model = model_spec["model"]

        for prompt_ver in spec.prompt_versions:
            for rep in range(spec.n_replicates):
                run_id = f"{provider}_{model}_{prompt_ver}_rep{rep}"
                logger.info(f"\n  Run: {run_id}")

                config = CitationExperimentConfig(
                    provider=provider,
                    model=model,
                    prompt_version=prompt_ver,
                    cache_namespace=f"bench_{session_id}_{run_id}_",
                    use_cache=rep == 0,  # only first rep uses cache
                    max_citations_per_article=spec.max_citations,
                    replicate_seed=rep if rep > 0 else None,
                )

                analyzer = LLMAnalyzer(config=config)
                if not analyzer.llm or not analyzer.llm.client:
                    logger.error(f"  {run_id}: client not available")
                    run_results.append({
                        "run_id": run_id,
                        "error": "client_not_available",
                    })
                    continue

                # Filter articles
                if spec.article_key:
                    targets = [a for a in spec.corpus if a.get("key") == spec.article_key]
                else:
                    targets = [a for a in spec.corpus if a.get("citation_contexts")]

                n_classified = 0
                n_total = 0
                for article in targets:
                    classifications = analyzer.analyze_article_citations(article)
                    n_classified += len(classifications)
                    n_total += len(article.get("citation_contexts", [])[:spec.max_citations])

                analyzer.save_trace_log()
                summary = analyzer.get_session_summary()

                run_results.append({
                    "run_id": run_id,
                    "provider": provider,
                    "model": model,
                    "prompt_version": prompt_ver,
                    "replicate": rep,
                    "session_id": summary["session_id"],
                    "n_classified": n_classified,
                    "n_total": n_total,
                    "n_api_calls": summary["n_api_calls"],
                    "n_cache_hits": summary["n_cache_hits"],
                    "total_tokens": summary["total_tokens"],
                    "error_counts": summary["error_counts"],
                })

    return run_results


def _export_benchmark_csvs(
    export_dir: Path,
    session_id: str,
    spec: BenchmarkSpec,
    run_results: list[dict],
    triangulation: dict = None,
) -> dict:
    """Export benchmark summary CSVs."""
    csv_dir = export_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    # --- benchmark_runs.csv ---
    runs_path = csv_dir / f"benchmark_runs_{session_id}.csv"
    if run_results:
        fieldnames = [
            "run_id", "provider", "model", "prompt_version", "replicate",
            "session_id", "n_classified", "n_total", "n_api_calls",
            "n_cache_hits", "total_tokens",
        ]
        with open(runs_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in run_results:
                if "error" not in r:
                    writer.writerow(r)
        paths["runs"] = runs_path
        logger.info(f"  CSV: {runs_path.name}")

    # --- benchmark_agreement.csv ---
    if triangulation and "agreement" in triangulation:
        agreement = triangulation["agreement"]
        agree_path = csv_dir / f"benchmark_agreement_{session_id}.csv"
        row = {
            "session_id": session_id,
            "n_models": len(spec.models),
            "total_paired": agreement.get("total_paired", 0),
            "kappa_type": agreement.get("kappa_type", agreement.get("fleiss_kappa_type", "")),
            "kappa_purpose": agreement.get("kappa_purpose", agreement.get("fleiss_kappa_purpose", "")),
        }
        with open(agree_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        paths["agreement"] = agree_path
        logger.info(f"  CSV: {agree_path.name}")

    return paths

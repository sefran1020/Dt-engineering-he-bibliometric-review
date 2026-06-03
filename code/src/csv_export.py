"""
CSV Export for Inductive Topic Discovery
==========================================
Exports tabular data for audit, cross-model comparison,
and supplementary materials.

Mejora 6: Exportacion tabular adicional.
"""
from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("bibliometrico.inductive.csv_export")


def _ensure_csv_dir(output_dir: Path) -> Path:
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    return csv_dir


def export_runs_csv(
    csv_dir: Path,
    session_id: str,
    config_dict: dict,
    phase1: dict,
    phase2: dict,
    phase3: dict,
) -> Path:
    """Export one row per run: session, provider, model, metrics."""
    path = csv_dir / "runs.csv"

    halluc = phase1.get("hallucination_control", {})
    synth = phase1.get("synthesis", {})
    synth_v = synth.get("_synthesis_verification", {})

    row = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),
        "provider": config_dict.get("provider", ""),
        "extraction_model": config_dict.get("extraction_model", ""),
        "reasoning_model": config_dict.get("reasoning_model", ""),
        "experiment_mode": config_dict.get("experiment_mode", ""),
        "batching_policy": config_dict.get("batching_policy", ""),
        "batch_seed": config_dict.get("batch_seed", ""),
        "n_articles": config_dict.get("valid_articles", 0),
        "n_batches": phase1.get("n_batches", 0),
        "n_themes": len(synth.get("taxonomy", [])),
        "avg_grounding_score": halluc.get("avg_grounding_score", 0),
        "avg_quote_grounding": halluc.get("avg_quote_grounding", 0),
        "avg_article_grounding": halluc.get("avg_article_grounding", 0),
        "taxonomy_grounding": synth_v.get("taxonomy_grounding", 0),
        "total_hallucination_flags": halluc.get("total_hallucination_flags", 0),
        "verification_status": halluc.get("verification_status", ""),
        "n_relationships": len(phase2.get("key_relationships", [])),
        "n_axes": len(phase2.get("analytical_axes", [])),
        "n_frameworks": len(phase3.get("frameworks", [])),
        "prompt_version": config_dict.get("prompt_version", "v1"),
    }

    # Append mode: add header only if file is new
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    logger.info(f"  CSV: runs.csv")
    return path


def export_batch_assignments_csv(
    csv_dir: Path,
    session_id: str,
    batching_trace: dict,
) -> Path:
    """Export one row per article: article_key, batch_number, position."""
    path = csv_dir / f"batch_assignments_{session_id}.csv"

    rows = []
    for comp in batching_trace.get("batch_composition", []):
        batch_idx = comp.get("batch_index", 0)
        for pos, key in enumerate(comp.get("article_keys", [])):
            rows.append({
                "session_id": session_id,
                "article_key": key,
                "batch_index": batch_idx,
                "position_in_batch": pos,
            })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: batch_assignments_{session_id}.csv ({len(rows)} rows)")
    return path


def export_themes_phase1_csv(
    csv_dir: Path,
    session_id: str,
    phase1: dict,
) -> Path:
    """Export one row per theme per batch."""
    path = csv_dir / f"themes_phase1_{session_id}.csv"

    rows = []
    for batch_idx, batch in enumerate(phase1.get("batch_results", [])):
        for theme in batch.get("themes", []):
            verif = theme.get("_verification", {})
            rows.append({
                "session_id": session_id,
                "batch_index": batch_idx,
                "theme_name": theme.get("name", ""),
                "frequency": theme.get("frequency", ""),
                "confidence": theme.get("confidence", ""),
                "n_articles": len(theme.get("articles", [])),
                "n_evidence": len(theme.get("evidence", [])),
                "grounding_score": verif.get("grounding_score", ""),
                "quote_grounding": verif.get("quote_grounding", ""),
                "article_grounding": verif.get("article_grounding", ""),
                "n_hallucination_flags": verif.get("n_hallucination_flags", 0),
                "verified": verif.get("verified", ""),
                "related_concepts": "; ".join(theme.get("related_concepts", [])),
            })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: themes_phase1_{session_id}.csv ({len(rows)} rows)")
    return path


def export_theme_verification_csv(
    csv_dir: Path,
    session_id: str,
    phase1: dict,
) -> Path:
    """Export one row per verification detail."""
    path = csv_dir / f"theme_verification_{session_id}.csv"

    rows = []
    for batch_idx, batch in enumerate(phase1.get("batch_results", [])):
        ctrl = batch.get("_hallucination_control", {})
        for detail in ctrl.get("verification_details", []):
            theme_name = detail.get("theme_name", "")

            for ev in detail.get("evidence_verified", []):
                rows.append({
                    "session_id": session_id,
                    "batch_index": batch_idx,
                    "theme_name": theme_name,
                    "type": "evidence_verified",
                    "quote": ev.get("quote", "")[:200],
                    "score": ev.get("score", ""),
                    "confidence": ev.get("confidence", ""),
                })

            for ev in detail.get("evidence_unverified", []):
                rows.append({
                    "session_id": session_id,
                    "batch_index": batch_idx,
                    "theme_name": theme_name,
                    "type": "evidence_unverified",
                    "quote": ev.get("quote", "")[:200],
                    "score": ev.get("score", ""),
                    "confidence": ev.get("confidence", ""),
                })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: theme_verification_{session_id}.csv ({len(rows)} rows)")
    return path


def export_theme_relationships_csv(
    csv_dir: Path,
    session_id: str,
    phase2: dict,
) -> Path:
    """Export one row per relationship from Phase 2."""
    path = csv_dir / f"theme_relationships_{session_id}.csv"

    rows = []
    for rel in phase2.get("key_relationships", []):
        rows.append({
            "session_id": session_id,
            "theme_a": rel.get("theme_a", ""),
            "theme_b": rel.get("theme_b", ""),
            "relationship_type": rel.get("relationship_type", ""),
            "description": rel.get("description", ""),
            "n_studies_support": rel.get("n_studies_support", ""),
            "robustness": rel.get("robustness", ""),
        })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: theme_relationships_{session_id}.csv ({len(rows)} rows)")
    return path


def export_framework_objectives_csv(
    csv_dir: Path,
    session_id: str,
    phase3: dict,
) -> Path:
    """Export one row per specific objective from Phase 3."""
    path = csv_dir / f"framework_objectives_{session_id}.csv"

    rows = []
    for fw in phase3.get("frameworks", []):
        approach = fw.get("approach", "")
        for obj in fw.get("specific_objectives", []):
            rows.append({
                "session_id": session_id,
                "framework": approach,
                "objective_text": obj.get("text", ""),
                "key_themes": "; ".join(obj.get("key_themes", [])),
                "n_studies_support": obj.get("n_studies_support", ""),
                "analysis_type": obj.get("analysis_type", ""),
            })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: framework_objectives_{session_id}.csv ({len(rows)} rows)")
    return path


def export_hallucination_flags_csv(
    csv_dir: Path,
    session_id: str,
    phase1: dict,
) -> Path:
    """Export one row per hallucination flag."""
    path = csv_dir / f"hallucination_flags_{session_id}.csv"

    rows = []
    for batch_idx, batch in enumerate(phase1.get("batch_results", [])):
        ctrl = batch.get("_hallucination_control", {})
        for detail in ctrl.get("verification_details", []):
            theme_name = detail.get("theme_name", "")
            for flag in detail.get("hallucination_flags", []):
                rows.append({
                    "session_id": session_id,
                    "batch_index": batch_idx,
                    "theme_name": theme_name,
                    "flag": flag[:300],
                })

    if not rows:
        return path

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"  CSV: hallucination_flags_{session_id}.csv ({len(rows)} rows)")
    return path


def export_all(
    output_dir: Path,
    session_id: str,
    config_dict: dict,
    phase1: dict,
    phase2: dict,
    phase3: dict,
    batching_trace: dict,
) -> dict[str, Path]:
    """
    Export all CSV files.

    Returns dict mapping name to file path.
    """
    csv_dir = _ensure_csv_dir(output_dir)

    paths = {}
    paths["runs"] = export_runs_csv(csv_dir, session_id, config_dict, phase1, phase2, phase3)
    paths["batch_assignments"] = export_batch_assignments_csv(csv_dir, session_id, batching_trace)
    paths["themes_phase1"] = export_themes_phase1_csv(csv_dir, session_id, phase1)
    paths["theme_verification"] = export_theme_verification_csv(csv_dir, session_id, phase1)
    paths["theme_relationships"] = export_theme_relationships_csv(csv_dir, session_id, phase2)
    paths["framework_objectives"] = export_framework_objectives_csv(csv_dir, session_id, phase3)
    paths["hallucination_flags"] = export_hallucination_flags_csv(csv_dir, session_id, phase1)

    logger.info(f"  All CSVs exported to: {csv_dir}")
    return paths

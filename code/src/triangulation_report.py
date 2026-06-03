"""
Generador de Reportes de Triangulacion LLM
============================================
Genera reportes Markdown y JSON con metricas de acuerdo inter-codificador
para credibilidad publicable.

Outputs:
- triangulation_report.md: Reporte detallado en Markdown
- triangulation_metrics.json: Metricas computadas en JSON

VERSION: 1.1 (con LLM Provenance)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from config import TRIANGULATION_DIR

logger = logging.getLogger("bibliometrico.triangulation_report")


# ---------------------------------------------------------------------------
# Interpretacion Landis & Koch para Cohen's Kappa
# ---------------------------------------------------------------------------

LANDIS_KOCH = [
    (0.81, 1.00, "Almost Perfect"),
    (0.61, 0.80, "Substantial"),
    (0.41, 0.60, "Moderate"),
    (0.21, 0.40, "Fair"),
    (0.00, 0.20, "Slight"),
    (-1.00, -0.01, "Poor"),
]


def interpret_kappa(kappa: float) -> str:
    """Interpreta Cohen's Kappa segun escala Landis & Koch (1977)."""
    for low, high, label in LANDIS_KOCH:
        if low <= kappa <= high:
            return label
    return "Undefined"


# ---------------------------------------------------------------------------
# Generacion de reporte Markdown
# ---------------------------------------------------------------------------

def _render_confusion_matrix(cm_data: dict) -> list[str]:
    """Renderiza matriz de confusion como tabla Markdown."""
    labels = cm_data.get("labels", [])
    matrix = cm_data.get("matrix", [])

    if not labels or not matrix:
        return ["No confusion matrix data available."]

    lines = []
    # Header
    header = "| | " + " | ".join(f"**{l}** (B)" for l in labels) + " |"
    sep = "|---|" + "|".join("---:" for _ in labels) + "|"
    lines.append(header)
    lines.append(sep)

    # Rows
    for i, label in enumerate(labels):
        row_data = matrix[i] if i < len(matrix) else [0] * len(labels)
        row = f"| **{label}** (A) | " + " | ".join(str(v) for v in row_data) + " |"
        lines.append(row)

    return lines


def _render_disagreement_examples(disagreements: list[dict], max_show: int = 10) -> list[str]:
    """Renderiza ejemplos de desacuerdo."""
    if not disagreements:
        return ["No disagreements found (perfect agreement)."]

    lines = [
        "| Article | Idx | Model A (type/purpose) | Model B (type/purpose) |",
        "|---------|-----|------------------------|------------------------|",
    ]

    for d in disagreements[:max_show]:
        ma = d.get("model_a", {})
        mb = d.get("model_b", {})
        lines.append(
            f"| {d.get('article_key', '?')} | {d.get('citation_idx', '?')} "
            f"| {ma.get('type', '?')}/{ma.get('purpose', '?')} "
            f"| {mb.get('type', '?')}/{mb.get('purpose', '?')} |"
        )

    if len(disagreements) > max_show:
        lines.append(f"| ... | ... | ({len(disagreements) - max_show} more) | |")

    return lines


def _render_greedy_matches(matches: list[dict]) -> list[str]:
    """Renderiza matches greedy de temas."""
    if not matches:
        return ["No theme matches found."]

    lines = [
        "| Theme (Model A) | Theme (Model B) | Sim (name) | Sim (def) | Sim (combined) |",
        "|-----------------|-----------------|------------|-----------|----------------|",
    ]

    for m in matches:
        lines.append(
            f"| {m.get('theme_a', '?')} | {m.get('theme_b', '?')} "
            f"| {m.get('similarity_name', 0):.3f} "
            f"| {m.get('similarity_definition', 0):.3f} "
            f"| {m.get('similarity_combined', 0):.3f} |"
        )

    return lines


def _render_provenance_table(results: dict) -> list[str]:
    """Renderiza tabla comparativa de LLM Provenance."""
    # Recoger provenance de phase_4b si existe
    provenance = {}
    phase4b = results.get("phase_4b", {})
    if isinstance(phase4b, dict) and "provenance" in phase4b:
        provenance = phase4b["provenance"]

    summary_a = provenance.get("model_a", {})
    summary_b = provenance.get("model_b", {})
    tri_session = provenance.get("triangulation_session_id", results.get("triangulation_session_id", "N/A"))

    if not summary_a and not summary_b:
        return ["No provenance data available."]

    lines = [
        f"**Triangulation Session ID:** `{tri_session}`",
        "",
        "| Attribute | Model A | Model B |",
        "|-----------|---------|---------|",
        f"| **Provider** | {summary_a.get('provider', 'N/A')} | {summary_b.get('provider', 'N/A')} |",
        f"| **Model** | {summary_a.get('model', 'N/A')} | {summary_b.get('model', 'N/A')} |",
        f"| **Temperature** | {summary_a.get('temperature', 'N/A')} | {summary_b.get('temperature', 'N/A')} |",
        f"| **Max Tokens** | {summary_a.get('max_tokens', 'N/A')} | {summary_b.get('max_tokens', 'N/A')} |",
        f"| **Prompt Hash** | `{summary_a.get('prompt_hash', 'N/A')}` | `{summary_b.get('prompt_hash', 'N/A')}` |",
        f"| **Session ID** | `{summary_a.get('session_id', 'N/A')}` | `{summary_b.get('session_id', 'N/A')}` |",
        f"| **Total Tokens** | {summary_a.get('total_tokens', 'N/A'):,} | {summary_b.get('total_tokens', 'N/A'):,} |" if isinstance(summary_a.get('total_tokens'), (int, float)) else f"| **Total Tokens** | {summary_a.get('total_tokens', 'N/A')} | {summary_b.get('total_tokens', 'N/A')} |",
        f"| **API Calls** | {summary_a.get('n_api_calls', 'N/A')} | {summary_b.get('n_api_calls', 'N/A')} |",
        f"| **Cache Hits** | {summary_a.get('n_cache_hits', 'N/A')} | {summary_b.get('n_cache_hits', 'N/A')} |",
        f"| **Operations** | {summary_a.get('n_operations', 'N/A')} | {summary_b.get('n_operations', 'N/A')} |",
    ]
    return lines


def generate_markdown_report(results: dict, output_path: Path = None) -> Path:
    """
    Genera reporte Markdown completo de triangulacion.

    Args:
        results: Resultados de run_triangulation()
        output_path: Ruta de salida (opcional)

    Returns:
        Path del archivo generado
    """
    if output_path is None:
        output_path = TRIANGULATION_DIR / "triangulation_report.md"

    model_a = results.get("model_a", "Model A")
    model_b = results.get("model_b", "Model B")

    lines = [
        "# LLM Triangulation Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Model A:** {model_a}",
        f"**Model B:** {model_b}",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
    ]

    # --- Phase 4b Summary ---
    phase4b = results.get("phase_4b", {})
    if phase4b and "error" not in phase4b:
        agreement = phase4b.get("agreement", {})
        if "error" not in agreement:
            k_type = agreement.get("kappa_type", 0)
            k_purpose = agreement.get("kappa_purpose", 0)
            pct_both = agreement.get("pct_agree_both", 0)

            lines.extend([
                "### Phase 4b: Citation Classification",
                "",
                f"- **Cohen's Kappa (type):** {k_type:.4f} ({interpret_kappa(k_type)})",
                f"- **Cohen's Kappa (purpose):** {k_purpose:.4f} ({interpret_kappa(k_purpose)})",
                f"- **% Agreement (both dimensions):** {pct_both:.1%}",
                f"- **Total paired citations:** {agreement.get('total_paired', 0)}",
                f"- **Disagreements:** {agreement.get('n_disagreements', 0)}",
                "",
            ])
        else:
            lines.extend([
                "### Phase 4b: Citation Classification",
                "",
                f"Error: {agreement.get('error', 'Unknown')}",
                "",
            ])
    elif phase4b and "error" in phase4b:
        lines.extend([
            "### Phase 4b: Citation Classification",
            "",
            f"Error: {phase4b['error']}",
            "",
        ])

    # --- Phase 2e Summary ---
    phase2e = results.get("phase_2e", {})
    if phase2e and "error" not in phase2e:
        comparison = phase2e.get("comparison", {})
        if "error" not in comparison:
            lines.extend([
                "### Phase 2e: Inductive Topic Discovery",
                "",
                f"- **Themes discovered (Model A):** {comparison.get('n_themes_a', 0)}",
                f"- **Themes discovered (Model B):** {comparison.get('n_themes_b', 0)}",
                f"- **Jaccard similarity (names):** {comparison.get('jaccard_names', 0):.4f}",
                f"- **Jaccard similarity (definitions):** {comparison.get('jaccard_definitions', 0):.4f}",
                f"- **Subtopic overlap:** {comparison.get('subtopic_overlap', 0):.4f}",
                f"- **Matched themes (greedy):** {comparison.get('n_matched', 0)}",
                "",
                "**Grounding scores:**",
                "",
                f"- Model A: {phase2e.get('grounding', {}).get('model_a', 0):.0%}",
                f"- Model B: {phase2e.get('grounding', {}).get('model_b', 0):.0%}",
                "",
            ])
        else:
            lines.extend([
                "### Phase 2e: Inductive Topic Discovery",
                "",
                f"Error: {comparison.get('error', 'Unknown')}",
                "",
            ])
    elif phase2e and "error" in phase2e:
        lines.extend([
            "### Phase 2e: Inductive Topic Discovery",
            "",
            f"Error: {phase2e['error']}",
            "",
        ])

    # --- LLM Provenance ---
    provenance_lines = _render_provenance_table(results)
    if provenance_lines and provenance_lines[0] != "No provenance data available.":
        lines.extend([
            "## LLM Provenance",
            "",
        ])
        lines.extend(provenance_lines)
        lines.extend(["", "---", ""])
    else:
        lines.extend(["---", ""])

    # --- Detailed Phase 4b ---
    if phase4b and "error" not in phase4b:
        agreement = phase4b.get("agreement", {})
        if "error" not in agreement:
            lines.extend([
                "## Phase 4b: Detailed Results",
                "",
                "### Cohen's Kappa Interpretation (Landis & Koch, 1977)",
                "",
                "| Range | Interpretation |",
                "|-------|---------------|",
                "| 0.81-1.00 | Almost Perfect |",
                "| 0.61-0.80 | Substantial |",
                "| 0.41-0.60 | Moderate |",
                "| 0.21-0.40 | Fair |",
                "| 0.00-0.20 | Slight |",
                "| < 0.00 | Poor |",
                "",
                "### Confusion Matrix: Citation Type",
                "",
            ])
            lines.extend(_render_confusion_matrix(
                agreement.get("confusion_matrix_type", {})
            ))
            lines.extend([
                "",
                "### Confusion Matrix: Citation Purpose",
                "",
            ])
            lines.extend(_render_confusion_matrix(
                agreement.get("confusion_matrix_purpose", {})
            ))
            lines.extend([
                "",
                "### Disagreement Examples",
                "",
            ])
            lines.extend(_render_disagreement_examples(
                agreement.get("disagreements", [])
            ))
            lines.append("")

    # --- Detailed Phase 2e ---
    if phase2e and "error" not in phase2e:
        comparison = phase2e.get("comparison", {})
        if "error" not in comparison:
            lines.extend([
                "---",
                "",
                "## Phase 2e: Detailed Results",
                "",
                "### Greedy Theme Matching",
                "",
            ])
            lines.extend(_render_greedy_matches(
                comparison.get("greedy_matches", [])
            ))

            # Taxonomias lado a lado
            lines.extend([
                "",
                "### Taxonomy Comparison",
                "",
                f"**Model A ({model_a}):** {comparison.get('n_themes_a', 0)} themes",
                "",
            ])

            for t in phase2e.get("taxonomy_a", []):
                lines.append(f"- **{t.get('theme', '?')}**: {t.get('definition', 'N/A')[:100]}...")

            lines.extend([
                "",
                f"**Model B ({model_b}):** {comparison.get('n_themes_b', 0)} themes",
                "",
            ])

            for t in phase2e.get("taxonomy_b", []):
                lines.append(f"- **{t.get('theme', '?')}**: {t.get('definition', 'N/A')[:100]}...")

            lines.append("")

    # --- Methodology ---
    lines.extend([
        "---",
        "",
        "## Methodology",
        "",
        "This report implements **LLM triangulation** for bibliometric credibility.",
        "Two independent LLMs classify the same data, and inter-coder reliability (ICR)",
        "metrics are computed to emulate standard qualitative research practices.",
        "",
        "### Phase 4b Metrics",
        "",
        "- **Cohen's Kappa**: Chance-corrected agreement measure for categorical data",
        "- **Confusion matrices**: Cross-tabulation of classifications by both models",
        "- **% Agreement**: Proportion of citations where both dimensions match",
        "",
        "### Phase 2e Metrics",
        "",
        "- **Jaccard similarity**: Word-level overlap between theme names/definitions",
        "- **Greedy matching**: 1:1 theme pairing by combined name+definition similarity",
        "- **Subtopic overlap**: Jaccard of normalized subtopic sets",
        "- **Grounding scores**: Hallucination control scores side by side",
        "",
        "### References",
        "",
        "- Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement",
        "  for categorical data. *Biometrics*, 33(1), 159-174.",
        "- Cohen, J. (1960). A coefficient of agreement for nominal scales.",
        "  *Educational and Psychological Measurement*, 20(1), 37-46.",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"  Generated: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Generacion de JSON con metricas
# ---------------------------------------------------------------------------

def generate_json_metrics(results: dict, output_path: Path = None) -> Path:
    """
    Genera archivo JSON con metricas computadas de triangulacion.

    Args:
        results: Resultados de run_triangulation()
        output_path: Ruta de salida (opcional)

    Returns:
        Path del archivo generado
    """
    if output_path is None:
        output_path = TRIANGULATION_DIR / "triangulation_metrics.json"

    metrics = {
        "generated_at": datetime.now().isoformat(),
        "model_a": results.get("model_a", ""),
        "model_b": results.get("model_b", ""),
        "triangulation_session_id": results.get("triangulation_session_id", ""),
    }

    # Provenance from phase_4b (contains per-analyzer session summaries)
    phase4b_data = results.get("phase_4b", {})
    if isinstance(phase4b_data, dict) and "provenance" in phase4b_data:
        metrics["provenance"] = phase4b_data["provenance"]

    # Phase 4b metrics
    phase4b = results.get("phase_4b", {})
    if phase4b and "error" not in phase4b:
        agreement = phase4b.get("agreement", {})
        if "error" not in agreement:
            metrics["phase_4b"] = {
                "n_articles": phase4b.get("n_articles", 0),
                "total_paired": agreement.get("total_paired", 0),
                "kappa_type": agreement.get("kappa_type", 0),
                "kappa_type_interpretation": interpret_kappa(
                    agreement.get("kappa_type", 0)
                ),
                "kappa_purpose": agreement.get("kappa_purpose", 0),
                "kappa_purpose_interpretation": interpret_kappa(
                    agreement.get("kappa_purpose", 0)
                ),
                "pct_agree_type": agreement.get("pct_agree_type", 0),
                "pct_agree_purpose": agreement.get("pct_agree_purpose", 0),
                "pct_agree_both": agreement.get("pct_agree_both", 0),
                "n_disagreements": agreement.get("n_disagreements", 0),
                "confusion_matrix_type": agreement.get("confusion_matrix_type", {}),
                "confusion_matrix_purpose": agreement.get("confusion_matrix_purpose", {}),
            }
        else:
            metrics["phase_4b"] = {"error": agreement.get("error", "")}
    elif phase4b:
        metrics["phase_4b"] = {"error": phase4b.get("error", "")}

    # Phase 2e metrics
    phase2e = results.get("phase_2e", {})
    if phase2e and "error" not in phase2e:
        comparison = phase2e.get("comparison", {})
        if "error" not in comparison:
            metrics["phase_2e"] = {
                "n_themes_a": comparison.get("n_themes_a", 0),
                "n_themes_b": comparison.get("n_themes_b", 0),
                "jaccard_names": comparison.get("jaccard_names", 0),
                "jaccard_definitions": comparison.get("jaccard_definitions", 0),
                "subtopic_overlap": comparison.get("subtopic_overlap", 0),
                "n_matched": comparison.get("n_matched", 0),
                "greedy_matches": comparison.get("greedy_matches", []),
                "grounding_a": phase2e.get("grounding", {}).get("model_a", 0),
                "grounding_b": phase2e.get("grounding", {}).get("model_b", 0),
            }
        else:
            metrics["phase_2e"] = {"error": comparison.get("error", "")}
    elif phase2e:
        metrics["phase_2e"] = {"error": phase2e.get("error", "")}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info(f"  Generated: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_triangulation_report(results: dict) -> dict:
    """
    Genera reporte completo de triangulacion (Markdown + JSON).

    Args:
        results: Resultados de run_triangulation()

    Returns:
        dict con rutas de archivos generados
    """
    logger.info("=" * 60)
    logger.info("Generating Triangulation Report")
    logger.info("=" * 60)

    TRIANGULATION_DIR.mkdir(parents=True, exist_ok=True)

    files = {}

    md_path = generate_markdown_report(results)
    files["markdown_report"] = str(md_path)

    json_path = generate_json_metrics(results)
    files["json_metrics"] = str(json_path)

    logger.info(f"  Generated {len(files)} files in {TRIANGULATION_DIR}")
    return files

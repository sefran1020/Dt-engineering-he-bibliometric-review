"""
Audit Reporter for Inductive Topic Discovery
===============================================
Generates markdown reports, saves trace logs, and exports results JSON.
Enriched with all verification metrics, batching details, prompt hashes,
provider capability, and experiment mode.

Mejora 1: Separar reporting del pipeline.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("bibliometrico.inductive.report")


class AuditReporter:
    """
    Handles all output artifacts: markdown report, JSON results, trace log.
    """

    def __init__(
        self,
        output_dir: Path,
        logs_dir: Path,
        session_id: str,
        trace_log: dict,
    ):
        self._output_dir = output_dir
        self._logs_dir = logs_dir
        self._session_id = session_id
        self._trace_log = trace_log

        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

    def save_trace_log(self) -> Path:
        """Save trace log JSON."""
        self._trace_log["completed_at"] = datetime.now().isoformat()
        log_path = self._logs_dir / f"trace_{self._session_id}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self._trace_log, f, indent=2, ensure_ascii=False)
        logger.info(f"  Trace log saved: {log_path}")
        return log_path

    def save_results_json(self, results: dict) -> Path:
        """Save full results JSON."""
        output_path = self._output_dir / f"inductive_results_{self._session_id}.json"
        results["trace_log"] = self._trace_log
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"  Results saved: {output_path}")
        return output_path

    def generate_markdown(
        self,
        config_dict: dict,
        phase1: dict,
        phase2: dict,
        phase3: dict,
        provider_capability: dict,
        prompt_hashes: dict,
        batching_trace: dict,
    ) -> Path:
        """
        Generate enriched markdown report.

        Includes: 4 grounding metrics, structural signatures, batching details,
        prompt hashes, provider capability, experiment mode.
        """
        report_path = self._output_dir / f"inductive_report_{self._session_id}.md"

        taxonomy = phase1.get("synthesis", {}).get("taxonomy", [])
        axes = phase2.get("analytical_axes", [])
        frameworks = phase3.get("frameworks", [])

        hallucination_ctrl = phase1.get("hallucination_control", {})
        grounding_score = hallucination_ctrl.get("avg_grounding_score", 0)
        n_flags = hallucination_ctrl.get("total_hallucination_flags", 0)
        verification_status = hallucination_ctrl.get("verification_status", "unknown")

        # Separated grounding metrics (Mejora 9)
        avg_quote = hallucination_ctrl.get("avg_quote_grounding", grounding_score)
        avg_article = hallucination_ctrl.get("avg_article_grounding", 0)

        # Synthesis verification
        synth_verif = phase1.get("synthesis", {}).get("_synthesis_verification", {})
        taxonomy_grounding = synth_verif.get("taxonomy_grounding", 0)

        # Theme reference grounding
        ref_check_p2 = phase2.get("_theme_reference_check", {})
        ref_check_p3 = phase3.get("_theme_reference_check", {})
        theme_ref_grounding = (
            ref_check_p2.get("theme_reference_grounding", 1.0)
            + ref_check_p3.get("theme_reference_grounding", 1.0)
        ) / 2

        lines = [
            "# Inductive Thematic Analysis Report",
            "",
            f"**Session ID:** {self._session_id}",
            f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"**Total articles:** {config_dict.get('total_articles', 'N/A')}",
            f"**Valid abstracts:** {config_dict.get('valid_articles', 'N/A')}",
            f"**Provider:** {provider_capability.get('current_run_provider', 'N/A')}",
            f"**Extraction model:** {provider_capability.get('current_run_model', 'N/A')}",
            f"**Reasoning model:** {provider_capability.get('current_run_reasoning_model', 'N/A')}",
            f"**Experiment mode:** {config_dict.get('experiment_mode', 'N/A')}",
            "",
            "---",
            "",
            "## Methodology",
            "",
            "This analysis used an **inductive approach** where themes emerged from the data",
            "without predefined categories. The analysis followed three phases:",
            "",
            "1. **Phase 1:** Inductive thematic mapping (batch processing)",
            "2. **Phase 2:** Cross-thematic analysis (relationships)",
            "3. **Phase 3:** Analytical framework construction",
            "",
            "### Experiment Configuration",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Batching policy | {config_dict.get('batching_policy', 'sequential')} |",
            f"| Batch seed | {config_dict.get('batch_seed', 'N/A')} |",
            f"| Batch size | {config_dict.get('batch_size', 'auto')} |",
            f"| Temperature | {config_dict.get('temperature', 0.3)} |",
            f"| Prompt version | {config_dict.get('prompt_version', 'v1')} |",
            f"| Schema version | {config_dict.get('schema_version', 'v1')} |",
            "",
            "### Provider Capability (Mejora 7)",
            "",
            f"| Property | Value |",
            f"|----------|-------|",
            f"| Interface | {provider_capability.get('provider_interface', 'N/A')} |",
            f"| Current provider | {provider_capability.get('current_run_provider', 'N/A')} |",
            f"| Protocol invariance tested | {provider_capability.get('protocol_invariance_tested', False)} |",
            "",
            "### Prompt Hashes (Mejora 3)",
            "",
            "| Prompt/Schema | Hash |",
            "|---------------|------|",
        ]

        for name, h in prompt_hashes.items():
            lines.append(f"| {name} | `{h}` |")

        lines.extend([
            "",
            "### Hallucination Control — Separated Metrics (Mejora 9)",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Quote Grounding | **{avg_quote:.1%}** |",
            f"| Article Grounding | **{avg_article:.1%}** |",
            f"| Taxonomy Grounding | **{taxonomy_grounding:.1%}** |",
            f"| Theme Reference Grounding | **{theme_ref_grounding:.1%}** |",
            f"| Combined Grounding | **{grounding_score:.1%}** |",
            f"| Hallucination Flags | {n_flags} |",
            f"| Verification Status | {verification_status} |",
            "",
            "### Batching Details (Mejora 2)",
            "",
            f"- **Strategy:** {batching_trace.get('strategy', 'sequential')}",
            f"- **Seed:** {batching_trace.get('seed_used', 'N/A')}",
            f"- **N batches:** {len(batching_trace.get('batch_composition', []))}",
            "",
        ])

        # Batch composition table
        compositions = batching_trace.get("batch_composition", [])
        if compositions:
            lines.append("| Batch | N articles |")
            lines.append("|-------|-----------|")
            for comp in compositions:
                lines.append(f"| {comp.get('batch_index', '?')} | {comp.get('n_articles', '?')} |")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## Phase 1: Emergent Taxonomy",
            "",
        ])

        for theme in taxonomy:
            lines.append(f"### {theme.get('theme', 'Unknown')}")
            lines.append(f"- **Studies:** ~{theme.get('n_studies_approx', 'N/A')}")
            lines.append(f"- **Robustness:** {theme.get('robustness', 'N/A')}")
            verification = theme.get("_verification", {})
            if verification:
                g = verification.get("grounding_score", 0)
                qg = verification.get("quote_grounding", 0)
                ag = verification.get("article_grounding", 0)
                status = "Verified" if verification.get("verified") else "Review needed"
                lines.append(f"- **Grounding:** {g:.0%} (quote: {qg:.0%}, article: {ag:.0%}) — {status}")
            lines.append(f"- **Definition:** {theme.get('definition', 'N/A')}")
            if theme.get("subthemes"):
                lines.append(f"- **Subthemes:** {', '.join(theme['subthemes'])}")
            lines.append("")

        # Structural signatures (Mejora 5)
        signatures = phase1.get("synthesis", {}).get("_structural_signatures", [])
        if signatures:
            lines.extend([
                "### Structural Signatures (Mejora 5)",
                "",
                "| Theme | Source Batches | Articles | Quotes | Combined Grounding |",
                "|-------|--------------|----------|--------|-------------------|",
            ])
            for sig in signatures:
                g = sig.get("grounding", {})
                lines.append(
                    f"| {sig.get('name', '?')} "
                    f"| {len(sig.get('source_batches', []))} "
                    f"| {len(sig.get('associated_articles', []))} "
                    f"| {len(sig.get('supporting_quotes', []))} "
                    f"| {g.get('combined', 0):.1%} |"
                )
            lines.append("")

        lines.extend([
            "---",
            "",
            "## Phase 2: Analytical Axes",
            "",
        ])

        for axis in axes:
            lines.append(f"### {axis.get('axis', 'Unknown')}")
            lines.append(f"- **Coverage:** {axis.get('coverage', 'N/A')}")
            lines.append(f"- **Justification:** {axis.get('justification', 'N/A')}")
            lines.append(f"- **Research potential:** {axis.get('research_potential', 'N/A')}")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## Phase 3: Proposed Frameworks",
            "",
        ])

        for i, fw in enumerate(frameworks, 1):
            lines.append(f"### Framework {i}: {fw.get('approach', 'Unknown')}")
            lines.append(f"**Justification:** {fw.get('justification', 'N/A')}")
            lines.append("")
            lines.append(f"**General Objective:** {fw.get('general_objective', 'N/A')}")
            lines.append("")
            lines.append("**Specific Objectives:**")
            for so in fw.get("specific_objectives", []):
                lines.append(f"- {so.get('text', 'N/A')}")
            lines.append("")
            lines.append(f"**Coverage:** {fw.get('estimated_coverage', 'N/A')}")
            lines.append("")

        if phase3.get("recommendation"):
            lines.extend([
                "---",
                "",
                "## Recommendation",
                "",
                phase3["recommendation"],
            ])

        lines.extend([
            "",
            "---",
            "",
            "## Traceability",
            "",
            "This analysis is fully traceable. See:",
            f"- Results: `inductive_results_{self._session_id}.json`",
            f"- Trace log: `logs/trace_{self._session_id}.json`",
            f"- Cache: `.cache/{self._session_id}_*`",
            f"- CSV exports: `csv/`",
        ])

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"  Report saved: {report_path}")
        return report_path

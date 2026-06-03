"""
Inductive Pipeline Orchestrator
=================================
Slim orchestrator that coordinates all modules for the
3-phase inductive thematic analysis.

Mejora 1: Separar logica analitica de configuracion y reporting.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

from config import OUTPUT_DIR, INDUCTIVE_PROMPTS_DIR

from src.inductive.config import ExperimentConfig
from src.inductive.provider import ProviderAdapter
from src.inductive.batching import get_batching_strategy, calculate_batch_size
from src.inductive.prompts import PromptLoader
from src.inductive.verification import (
    verify_batch_results,
    verify_synthesis,
    verify_theme_references,
)
from src.inductive.report import AuditReporter
from src.inductive import csv_export

logger = logging.getLogger("bibliometrico.inductive.pipeline")

# Directories
INDUCTIVE_DIR = Path(OUTPUT_DIR) / "inductive"
CACHE_DIR = INDUCTIVE_DIR / ".cache"
LOGS_DIR = INDUCTIVE_DIR / "logs"


class InductivePipeline:
    """
    Orchestrates the 3-phase inductive thematic analysis.

    Coordinates: ExperimentConfig, ProviderAdapter, BatchingStrategy,
    PromptLoader, verification functions, AuditReporter, and CSV export.
    """

    def __init__(self, articles: list[dict], config: ExperimentConfig):
        self._articles = articles
        self._config = config

        # Ensure directories
        INDUCTIVE_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(exist_ok=True)
        LOGS_DIR.mkdir(exist_ok=True)

        # Filter valid abstracts
        self._valid_articles = self._filter_valid_abstracts()

        # Initialize components
        self._provider = ProviderAdapter(config)
        self._prompt_loader = PromptLoader(INDUCTIVE_PROMPTS_DIR, config.prompt_version)

        # Batch size
        batch_size = config.batch_size or calculate_batch_size(
            self._valid_articles,
            self._provider.count_tokens,
            config.context_tokens,
            config.prompt_overhead_tokens,
        )
        self._batch_size = batch_size

        # Batching strategy
        self._batching = get_batching_strategy(config.batching_policy, config.batch_seed)

        # Session
        self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Trace log
        self._trace_log = {
            "session_id": self._session_id,
            "started_at": datetime.now().isoformat(),
            "config": {
                **config.to_dict(),
                "total_articles": len(articles),
                "valid_articles": len(self._valid_articles),
                "batch_size_actual": batch_size,
            },
            "prompt_hashes": self._prompt_loader.all_hashes(),
            "provider_capability": self._provider.capability.to_dict(),
            "operations": [],
        }

        # Reporter
        self._reporter = AuditReporter(
            INDUCTIVE_DIR, LOGS_DIR, self._session_id, self._trace_log,
        )

        # Results storage
        self._results_phase1 = {}
        self._results_phase2 = {}
        self._results_phase3 = {}
        self._batching_trace = {}

        logger.info("=" * 60)
        logger.info("INDUCTIVE PIPELINE v2.0")
        logger.info("=" * 60)
        logger.info(f"  Total articles: {len(articles)}")
        logger.info(f"  Valid abstracts: {len(self._valid_articles)}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Batching: {config.batching_policy} (seed={config.batch_seed})")
        logger.info(f"  Experiment mode: {config.experiment_mode}")
        logger.info(f"  Session ID: {self._session_id}")

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _filter_valid_abstracts(self) -> list[dict]:
        valid = []
        quality_stats = {"high": 0, "medium": 0, "low": 0, "no_quality_data": 0}

        for i, article in enumerate(self._articles):
            abstract = article.get("abstract", "")
            if abstract and abstract != "nan" and len(str(abstract)) >= self._config.min_abstract_length:
                article["_inductive_idx"] = i

                quality = article.get("abstract_quality", {})
                quality_level = quality.get("overall_quality", "unknown")
                article["_quality_level"] = quality_level
                article["_quality_score"] = quality.get("overall_score", None)
                article["_quality_flags"] = quality.get("quality_flags", [])

                if quality_level in quality_stats:
                    quality_stats[quality_level] += 1
                else:
                    quality_stats["no_quality_data"] += 1

                valid.append(article)

        self._quality_stats = quality_stats
        logger.info(f"  Filtered: {len(valid)}/{len(self._articles)} valid abstracts")
        logger.info(f"  Quality breakdown: {quality_stats}")
        return valid

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    def _get_cache_path(self, phase: str, batch_num: int = None) -> Path:
        if batch_num is not None:
            return CACHE_DIR / f"{self._session_id}_phase{phase}_batch{batch_num}.json"
        return CACHE_DIR / f"{self._session_id}_phase{phase}_complete.json"

    def _save_cache(self, phase: str, data: dict, batch_num: int = None):
        cache_path = self._get_cache_path(phase, batch_num)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({
                "session_id": self._session_id,
                "phase": phase,
                "batch": batch_num,
                "timestamp": datetime.now().isoformat(),
                "data": data,
            }, f, indent=2, ensure_ascii=False)

    def _load_cache(self, phase: str, batch_num: int = None):
        cache_path = self._get_cache_path(phase, batch_num)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                return cached.get("data")
        return None

    def _log_operation(self, operation: str, details: dict):
        self._trace_log["operations"].append({
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "details": details,
        })

    # ------------------------------------------------------------------
    # Batch text preparation
    # ------------------------------------------------------------------

    def _prepare_batch_text(self, batch: list[dict]) -> str:
        texts = []
        for article in batch:
            idx = article.get("_inductive_idx", "N/A")
            title = article.get("title", "No title")
            abstract = article.get("abstract", "")
            key = article.get("key", f"Article-{idx}")

            quality_flags = article.get("_quality_flags", [])
            quality_note = ""
            if quality_flags:
                flags_str = ", ".join(quality_flags)
                quality_note = f"\n[QUALITY NOTE: This abstract has issues: {flags_str}. Extract only what is EXPLICITLY stated.]"

            texts.append(f"[{key}]\nTitle: {title}\nAbstract: {abstract}{quality_note}")
        return "\n\n---\n\n".join(texts)

    # ------------------------------------------------------------------
    # Phase 1: Inductive Thematic Mapping
    # ------------------------------------------------------------------

    def _run_phase1(self) -> dict:
        logger.info("=" * 60)
        logger.info("PHASE 1: Inductive Thematic Mapping")
        logger.info("=" * 60)

        # Create batches using strategy
        batches, self._batching_trace = self._batching.create_batches(
            self._valid_articles, self._batch_size,
        )
        n_batches = len(batches)

        logger.info(f"  Processing {len(self._valid_articles)} abstracts in {n_batches} batches")

        batch_results = []

        for i, batch in enumerate(batches):
            logger.info(f"  Batch {i+1}/{n_batches} ({len(batch)} articles)...")

            # Check cache
            if self._config.use_cache:
                cached = self._load_cache("1", i + 1)
                if cached:
                    batch_results.append(cached)
                    logger.info("    Loaded from cache")
                    continue

            # Prepare batch
            batch_text = self._prepare_batch_text(batch)
            batch_keys = [a.get("key", f"Article-{a.get('_inductive_idx', '?')}") for a in batch]

            # Render prompt from template
            prompt = self._prompt_loader.load_prompt("phase1_extract", {
                "keys_list": ", ".join(batch_keys),
                "n_valid_articles": str(len(self._valid_articles)),
                "batch_num": str(i + 1),
                "total_batches": str(n_batches),
                "batch_text": batch_text,
            })

            try:
                response = self._provider.call(prompt)
                result = self._provider.extract_json(response)

                # Verify evidence
                result = verify_batch_results(result, batch)

                batch_results.append(result)

                n_themes = len(result.get("themes", []))
                ctrl = result.get("_hallucination_control", {})
                grounding = ctrl.get("avg_grounding_score", 0)
                n_flags = ctrl.get("total_hallucination_flags", 0)

                logger.info(f"    Found {n_themes} themes (grounding: {grounding:.0%}, flags: {n_flags})")

                self._save_cache("1", result, i + 1)
                self._log_operation("phase1_batch", {
                    "batch": i + 1,
                    "n_articles": len(batch),
                    "n_themes": n_themes,
                    "grounding_score": grounding,
                    "hallucination_flags": n_flags,
                })

            except Exception as e:
                logger.error(f"    Error: {e}")
                self._log_operation("phase1_error", {"batch": i + 1, "error": str(e)})
                raise

            time.sleep(0.5)

        # Synthesize
        logger.info("  Synthesizing batches...")
        synthesis = self._synthesize_phase1(batch_results)

        # Verify synthesis (Mejora 5: stronger)
        synthesis = verify_synthesis(synthesis, batch_results, self._valid_articles)

        # Compute hallucination summary with separated metrics (Mejora 9)
        total_grounding = 0.0
        total_quote = 0.0
        total_article = 0.0
        total_flags = 0
        n_with_ctrl = 0

        for br in batch_results:
            ctrl = br.get("_hallucination_control", {})
            if ctrl:
                total_grounding += ctrl.get("avg_grounding_score", 0)
                total_quote += ctrl.get("avg_quote_grounding", 0)
                total_article += ctrl.get("avg_article_grounding", 0)
                total_flags += ctrl.get("total_hallucination_flags", 0)
                n_with_ctrl += 1

        hallucination_summary = {
            "avg_grounding_score": round(total_grounding / n_with_ctrl, 3) if n_with_ctrl else 0,
            "avg_quote_grounding": round(total_quote / n_with_ctrl, 3) if n_with_ctrl else 0,
            "avg_article_grounding": round(total_article / n_with_ctrl, 3) if n_with_ctrl else 0,
            "total_hallucination_flags": total_flags,
            "batches_verified": n_with_ctrl,
            "verification_status": (
                "verified" if total_flags == 0
                else ("warnings" if total_flags < 10 else "review_needed")
            ),
        }

        self._results_phase1 = {
            "n_batches": n_batches,
            "n_articles": len(self._valid_articles),
            "batch_results": batch_results,
            "synthesis": synthesis,
            "hallucination_control": hallucination_summary,
        }

        self._save_cache("1", self._results_phase1)
        self._log_operation("phase1_complete", {
            "n_batches": n_batches,
            "n_themes_final": len(synthesis.get("taxonomy", [])),
            "avg_grounding_score": hallucination_summary["avg_grounding_score"],
            "total_hallucination_flags": total_flags,
        })

        logger.info(
            f"  Hallucination control: grounding={hallucination_summary['avg_grounding_score']:.0%}, "
            f"flags={total_flags}, status={hallucination_summary['verification_status']}"
        )
        logger.info("  Phase 1 complete")
        return self._results_phase1

    def _synthesize_phase1(self, batch_results: list[dict]) -> dict:
        all_themes = []
        for batch in batch_results:
            if "themes" in batch:
                all_themes.extend(batch["themes"])

        if not all_themes:
            return {"error": "No themes found"}

        themes_summary = json.dumps(all_themes, indent=2, ensure_ascii=False)[:12000]

        prompt = self._prompt_loader.load_prompt("phase1_synthesis", {
            "n_batches": str(len(batch_results)),
            "themes_summary": themes_summary,
        })

        try:
            response = self._provider.call(prompt, max_tokens=6000)
            return self._provider.extract_json(response)
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # Phase 2: Cross-Thematic Analysis
    # ------------------------------------------------------------------

    def _run_phase2(self) -> dict:
        logger.info("=" * 60)
        logger.info("PHASE 2: Cross-Thematic Analysis")
        logger.info("=" * 60)

        if not self._results_phase1:
            raise ValueError("Must run phase1 first")

        synthesis = self._results_phase1.get("synthesis", {})
        taxonomy_data = synthesis.get("taxonomy", [])
        taxonomy = json.dumps(taxonomy_data, indent=2, ensure_ascii=False)

        valid_themes = [t.get("theme", "") for t in taxonomy_data if t.get("theme")]
        valid_subthemes = []
        for t in taxonomy_data:
            for st in t.get("subthemes", []):
                if isinstance(st, str):
                    valid_subthemes.append(st)

        themes_whitelist = ", ".join(f'"{t}"' for t in valid_themes)
        subthemes_list = ", ".join(f'"{s}"' for s in valid_subthemes) if valid_subthemes else "(none)"

        prompt = self._prompt_loader.load_prompt("phase2_cross", {
            "themes_whitelist": themes_whitelist,
            "subthemes_list": subthemes_list,
            "n_valid_articles": str(len(self._valid_articles)),
            "taxonomy": taxonomy,
        })

        try:
            # Use reasoning model for phase 2
            reasoning_model = self._provider.reasoning_model
            response = self._provider.call(prompt, max_tokens=8000, model_override=reasoning_model)
            self._results_phase2 = self._provider.extract_json(response)

            # Verify theme references (Mejora 10: thematic package)
            self._results_phase2 = verify_theme_references(
                self._results_phase2, "2", taxonomy_data,
            )

            self._save_cache("2", self._results_phase2)

            ref_check = self._results_phase2.get("_theme_reference_check", {})
            self._log_operation("phase2_complete", {
                "n_relationships": len(self._results_phase2.get("key_relationships", [])),
                "n_axes": len(self._results_phase2.get("analytical_axes", [])),
                "grounded": ref_check.get("grounded", False),
                "invalid_refs": ref_check.get("invalid_references", 0),
                "model_used": reasoning_model,
            })

            logger.info(f"  Phase 2 complete (grounded: {ref_check.get('grounded', False)})")
            return self._results_phase2

        except Exception as e:
            logger.error(f"Phase 2 error: {e}")
            self._log_operation("phase2_error", {"error": str(e)})
            raise

    # ------------------------------------------------------------------
    # Phase 3: Analytical Framework
    # ------------------------------------------------------------------

    def _run_phase3(self, n_alternatives: int = 3) -> dict:
        logger.info("=" * 60)
        logger.info("PHASE 3: Analytical Framework Construction")
        logger.info("=" * 60)

        if not self._results_phase2:
            raise ValueError("Must run phase2 first")

        taxonomy_data = self._results_phase1.get("synthesis", {}).get("taxonomy", [])
        taxonomy = json.dumps(taxonomy_data, indent=2, ensure_ascii=False)[:4000]
        axes = json.dumps(self._results_phase2.get("analytical_axes", []), indent=2, ensure_ascii=False)
        relationships = json.dumps(
            self._results_phase2.get("key_relationships", [])[:5],
            indent=2, ensure_ascii=False,
        )

        valid_themes = [t.get("theme", "") for t in taxonomy_data if t.get("theme")]
        themes_whitelist = ", ".join(f'"{t}"' for t in valid_themes)

        prompt = self._prompt_loader.load_prompt("phase3_framework", {
            "themes_whitelist": themes_whitelist,
            "n_valid_articles": str(len(self._valid_articles)),
            "taxonomy": taxonomy,
            "axes": axes,
            "relationships": relationships,
            "n_alternatives": str(n_alternatives),
        })

        try:
            reasoning_model = self._provider.reasoning_model
            response = self._provider.call(prompt, max_tokens=10000, model_override=reasoning_model)
            self._results_phase3 = self._provider.extract_json(response)

            self._results_phase3 = verify_theme_references(
                self._results_phase3, "3", taxonomy_data,
            )

            self._save_cache("3", self._results_phase3)

            ref_check = self._results_phase3.get("_theme_reference_check", {})
            self._log_operation("phase3_complete", {
                "n_frameworks": len(self._results_phase3.get("frameworks", [])),
                "grounded": ref_check.get("grounded", False),
                "invalid_refs": ref_check.get("invalid_references", 0),
                "model_used": reasoning_model,
            })

            logger.info(f"  Phase 3 complete (grounded: {ref_check.get('grounded', False)})")
            return self._results_phase3

        except Exception as e:
            logger.error(f"Phase 3 error: {e}")
            self._log_operation("phase3_error", {"error": str(e)})
            raise

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Execute complete 3-phase analysis."""
        # Log model switch if split mode
        if (self._config.experiment_mode == "split_extraction_reasoning"
                and self._provider.extraction_model != self._provider.reasoning_model):
            self._log_operation("model_config", {
                "extraction_model": self._provider.extraction_model,
                "reasoning_model": self._provider.reasoning_model,
                "mode": "split_extraction_reasoning",
            })

        self._run_phase1()
        self._run_phase2()
        self._run_phase3()

        results = self.get_results()

        # Save all outputs
        self._reporter.save_results_json(results)
        self._reporter.save_trace_log()
        self._reporter.generate_markdown(
            config_dict={
                **self._config.to_dict(),
                "total_articles": len(self._articles),
                "valid_articles": len(self._valid_articles),
            },
            phase1=self._results_phase1,
            phase2=self._results_phase2,
            phase3=self._results_phase3,
            provider_capability=self._provider.capability.to_dict(),
            prompt_hashes=self._prompt_loader.all_hashes(),
            batching_trace=self._batching_trace,
        )

        # CSV export (Mejora 6)
        csv_export.export_all(
            output_dir=INDUCTIVE_DIR,
            session_id=self._session_id,
            config_dict={
                **self._config.to_dict(),
                "total_articles": len(self._articles),
                "valid_articles": len(self._valid_articles),
            },
            phase1=self._results_phase1,
            phase2=self._results_phase2,
            phase3=self._results_phase3,
            batching_trace=self._batching_trace,
        )

        return results

    def get_results(self) -> dict:
        """Get all results with quality assurance metadata."""
        hallucination_ctrl = self._results_phase1.get("hallucination_control", {})

        return {
            "session_id": self._session_id,
            "config": {
                **self._config.to_dict(),
                "total_articles": len(self._articles),
                "valid_articles": len(self._valid_articles),
                "batch_size_actual": self._batch_size,
            },
            "phase1_thematic_mapping": self._results_phase1,
            "phase2_cross_analysis": self._results_phase2,
            "phase3_analytical_framework": self._results_phase3,
            "quality_assurance": {
                "hallucination_control": {
                    "enabled": True,
                    "avg_grounding_score": hallucination_ctrl.get("avg_grounding_score", 0),
                    "avg_quote_grounding": hallucination_ctrl.get("avg_quote_grounding", 0),
                    "avg_article_grounding": hallucination_ctrl.get("avg_article_grounding", 0),
                    "total_flags": hallucination_ctrl.get("total_hallucination_flags", 0),
                    "verification_status": hallucination_ctrl.get("verification_status", "unknown"),
                    "methodology": "Verbatim quote verification against source abstracts",
                },
                "provider_capability": self._provider.capability.to_dict(),
                "prompt_hashes": self._prompt_loader.all_hashes(),
                "batching_trace": self._batching_trace,
            },
        }

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def valid_articles(self) -> list[dict]:
        return self._valid_articles

    @property
    def results_phase1(self) -> dict:
        return self._results_phase1

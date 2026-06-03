"""
Motor de Triangulacion LLM para Credibilidad Bibliometrica
============================================================
Ejecuta clasificacion/analisis con N LLMs independientes y computa
metricas de acuerdo inter-codificador (ICR) para credibilidad publicable.

Fases soportadas:
- Phase 4b: clasificacion de citas (Cohen's/Fleiss' Kappa, matrices de confusion)
- Phase 2e: descubrimiento inductivo de temas (Jaccard, match greedy)

Mejoras aplicadas (mejorasTriangulacion):
- Mejora 5: Soporte N-model (no solo dual)
- Mejora 7: Exportes tabulares estandar via csv_export
- Mejora 11: Metricas avanzadas (per-class agreement, asymmetry, disagreement concentration)

VERSION: 2.0 (N-model, trazabilidad completa)
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Optional, List

from config import CITATION_TYPES, CITATION_PURPOSES, TRIANGULATION_DIR, OUTPUT_DIR

logger = logging.getLogger("bibliometrico.triangulation")

# Directorio de logs para trazabilidad
TRIANGULATION_LOGS_DIR = Path(OUTPUT_DIR) / "triangulation" / "logs"


# ---------------------------------------------------------------------------
# Tabla de equivalencia de modelos para triangulacion valida
# ---------------------------------------------------------------------------
# Tier: nivel de capacidad comparable.  Los modelos dentro del mismo tier
# son considerados "equivalentes" para inter-coder reliability.
# Tier 1 = frontier, Tier 2 = strong, Tier 3 = mid, Tier 4 = small/free

_MODEL_TIERS: dict[str, int] = {
    # --- Tier 1: frontier ---
    "deepseek-reasoner": 1,
    "deepseek/deepseek-r1-0528": 1,
    "deepseek/deepseek-r1-0528:free": 1,
    "deepseek/deepseek-r1": 1,
    "anthropic/claude-sonnet-4-20250514": 1,
    "anthropic/claude-sonnet-4": 1,
    "anthropic/claude-sonnet-4.5": 1,
    "anthropic/claude-opus-4": 1,
    "gpt-4o": 1,
    "openai/gpt-4o": 1,
    "o3-mini": 1,
    "openai/o3-mini": 1,
    "qwen/qwen3-235b-a22b": 1,
    "qwen/qwen3-235b-a22b-2507": 1,
    # Kimi (Moonshot AI)
    "kimi-k2": 1,
    "moonshot-v1-128k": 1,
    # xAI (Grok)
    "grok-3": 1,
    "grok-3-mini": 1,
    # --- Tier 2: strong ---
    "deepseek-chat": 2,
    "deepseek/deepseek-chat": 2,
    "deepseek/deepseek-v3-0324": 2,
    "anthropic/claude-3.5-sonnet": 2,
    "anthropic/claude-haiku-3.5": 2,
    "gpt-4o-mini": 2,
    "openai/gpt-4o-mini": 2,
    "qwen/qwen3-30b-a3b": 2,
    "google/gemini-2.5-flash-preview": 2,
    # Kimi (Moonshot AI)
    "moonshot-v1-32k": 2,
    "moonshot-v1-8k": 2,
    # xAI (Grok)
    "grok-2": 2,
    # --- Tier 3: mid ---
    "qwen/qwen3-8b": 3,
    "meta-llama/llama-3.1-70b-instruct": 3,
    "google/gemma-2-27b-it": 3,
    # --- Tier 4: small/free ---
    "meta-llama/llama-3.1-8b-instruct": 4,
    "qwen/qwen3-4b": 4,
}


def _get_model_tier(model: str) -> Optional[int]:
    """Retorna el tier del modelo, o None si no esta en la tabla."""
    return _MODEL_TIERS.get(model)


def _check_model_equivalence(model_a_name: str, model_b_name: str) -> dict:
    """Verifica equivalencia de tier entre dos modelos.

    Returns:
        dict con tier_a, tier_b, equivalent (bool), warning (str o None).
    """
    tier_a = _get_model_tier(model_a_name)
    tier_b = _get_model_tier(model_b_name)

    result = {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "tier_a": tier_a,
        "tier_b": tier_b,
        "equivalent": False,
        "warning": None,
    }

    if tier_a is None or tier_b is None:
        unknown = []
        if tier_a is None:
            unknown.append(model_a_name)
        if tier_b is None:
            unknown.append(model_b_name)
        result["warning"] = (
            f"Model(s) not in equivalence table: {unknown}. "
            f"Cannot verify tier equivalence. Proceeding anyway — "
            f"verify manually that models are comparable."
        )
        return result

    if tier_a == tier_b:
        result["equivalent"] = True
    else:
        result["warning"] = (
            f"Model tier mismatch: {model_a_name} (tier {tier_a}) vs "
            f"{model_b_name} (tier {tier_b}). "
            f"For publishable inter-coder reliability, use models of "
            f"equivalent capability (same tier). Proceeding anyway."
        )

    return result


def _check_multi_model_equivalence(models: List["ModelConfig"]) -> dict:
    """Check pairwise tier equivalence for N models."""
    pairwise = []
    all_equivalent = True

    for i, j in combinations(range(len(models)), 2):
        eq = _check_model_equivalence(models[i].model, models[j].model)
        pairwise.append(eq)
        if not eq["equivalent"]:
            all_equivalent = False

    tiers = {m.label: _get_model_tier(m.model) for m in models}

    return {
        "n_models": len(models),
        "all_equivalent": all_equivalent,
        "model_tiers": tiers,
        "pairwise": pairwise,
    }


# ---------------------------------------------------------------------------
# Configuracion de modelos
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Configuracion de un modelo LLM para triangulacion."""
    provider: str
    model: str
    label: str = ""
    cache_prefix: str = ""

    def __post_init__(self):
        if not self.label:
            self.label = f"{self.provider}/{self.model}"
        if not self.cache_prefix:
            self.cache_prefix = f"{self.provider}__{self.model}_"


# ---------------------------------------------------------------------------
# Fleiss' Kappa implementation (no statsmodels dependency)
# ---------------------------------------------------------------------------

def _fleiss_kappa(ratings_matrix: list[list[int]], n_categories: int) -> float:
    """Compute Fleiss' kappa for N raters and N subjects.

    Args:
        ratings_matrix: List of lists where each inner list has n_categories
            integers representing the number of raters who assigned each category
            for a given subject.
        n_categories: Number of categories.

    Returns:
        Fleiss' kappa coefficient.
    """
    n_subjects = len(ratings_matrix)
    if n_subjects == 0:
        return 0.0

    n_raters = sum(ratings_matrix[0]) if ratings_matrix else 0
    if n_raters <= 1:
        return 0.0

    # P_i: agreement for each subject
    P_i = []
    for row in ratings_matrix:
        n = sum(row)
        if n <= 1:
            P_i.append(0.0)
        else:
            P_i.append(
                (sum(r * r for r in row) - n) / (n * (n - 1))
            )

    P_bar = sum(P_i) / n_subjects

    # P_j: proportion of assignments to each category
    total_ratings = n_subjects * n_raters
    if total_ratings == 0:
        return 0.0

    p_j = []
    for j in range(n_categories):
        col_sum = sum(row[j] for row in ratings_matrix)
        p_j.append(col_sum / total_ratings)

    P_e = sum(p * p for p in p_j)

    if P_e >= 1.0:
        return 1.0 if P_bar >= 1.0 else 0.0

    return (P_bar - P_e) / (1.0 - P_e)


# ---------------------------------------------------------------------------
# Triangulador principal
# ---------------------------------------------------------------------------

class LLMTriangulator:
    """Orquesta ejecucion N-model y computo de acuerdo entre LLMs.

    Supports both 2-model (legacy) and N-model triangulation.
    """

    def __init__(
        self,
        models: List[ModelConfig] = None,
        articles: list[dict] = None,
        article_key: str = None,
        max_citations: int = 30,
        # Legacy 2-model interface (backward compatible)
        model_a: ModelConfig = None,
        model_b: ModelConfig = None,
    ):
        # Accept either models list or model_a/model_b pair
        if models is not None:
            self.models = list(models)
        elif model_a is not None and model_b is not None:
            self.models = [model_a, model_b]
        else:
            raise ValueError("Provide either 'models' list or 'model_a'+'model_b'")

        if len(self.models) < 2:
            raise ValueError("At least 2 models required for triangulation")

        self.articles = articles or []
        self.article_key = article_key
        self.max_citations = max_citations

        TRIANGULATION_DIR.mkdir(parents=True, exist_ok=True)

        # Verificar equivalencia de modelos
        if len(self.models) == 2:
            self.equivalence = _check_model_equivalence(
                self.models[0].model, self.models[1].model
            )
        else:
            self.equivalence = _check_multi_model_equivalence(self.models)

        # Trazabilidad
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.trace_log = {
            'session_id': self.session_id,
            'started_at': datetime.now().isoformat(),
            'config': {
                'n_models': len(self.models),
                'models': [m.label for m in self.models],
                'n_articles': len(self.articles),
                'article_key': article_key,
                'max_citations': max_citations,
                'model_equivalence': self.equivalence,
            },
            'operations': [],
        }

        logger.info("=" * 60)
        logger.info("LLM TRIANGULATION ENGINE")
        logger.info("=" * 60)
        for i, m in enumerate(self.models):
            tier = _get_model_tier(m.model)
            logger.info(f"  Model {i}: {m.label} (tier {tier or '?'})")
        if len(self.models) == 2:
            if self.equivalence.get("equivalent"):
                logger.info(f"  Equivalence: OK (both tier {self.equivalence.get('tier_a')})")
            elif self.equivalence.get("warning"):
                logger.warning(f"  {self.equivalence['warning']}")
        else:
            if self.equivalence.get("all_equivalent"):
                logger.info("  Equivalence: OK (all models same tier)")
            else:
                logger.warning("  Some models are not tier-equivalent")
        logger.info(f"  Session ID: {self.session_id}")

    # Backward-compatible properties
    @property
    def model_a(self) -> ModelConfig:
        return self.models[0]

    @property
    def model_b(self) -> ModelConfig:
        return self.models[1] if len(self.models) > 1 else self.models[0]

    def _log_operation(self, operation: str, details: dict):
        """Registrar operacion para trazabilidad."""
        self.trace_log['operations'].append({
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'details': details,
        })

    def save_trace_log(self):
        """Guardar log de trazabilidad unificado a disco."""
        TRIANGULATION_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.trace_log['completed_at'] = datetime.now().isoformat()
        log_path = TRIANGULATION_LOGS_DIR / f"trace_triangulation_{self.session_id}.json"
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.trace_log, f, indent=2, ensure_ascii=False)
        logger.info(f"  Trace log saved: {log_path}")

    # =====================================================================
    # PHASE 4b: Citation Classification Triangulation
    # =====================================================================

    def triangulate_phase4b(self) -> dict:
        """
        Ejecuta clasificacion de citas con N modelos y computa acuerdo.

        Returns:
            dict con clasificaciones de todos los modelos y metricas de acuerdo.
        """
        from src.llm_analyzer import LLMAnalyzer

        logger.info("--- Phase 4b Triangulation ---")
        self._log_operation("phase4b_start", {"n_models": len(self.models)})

        # Seleccionar articulos target
        if self.article_key:
            targets = [a for a in self.articles if a["key"] == self.article_key]
        else:
            targets = [a for a in self.articles if a.get("citation_contexts")]

        if not targets:
            logger.warning("No articles with citation contexts found")
            return {"error": "No citation contexts to triangulate"}

        # Instanciar N analizadores con cache_prefix distinto
        analyzers = []
        for m in self.models:
            analyzer = LLMAnalyzer(
                provider=m.provider,
                model=m.model,
                cache_prefix=m.cache_prefix,
            )
            analyzers.append(analyzer)

        # Verificar que todos los clientes estan disponibles
        for i, analyzer in enumerate(analyzers):
            if not analyzer.llm or not analyzer.llm.client:
                return {"error": f"Model {i} ({self.models[i].label}) client not available"}

        self._log_operation("analyzers_initialized", {
            "sessions": {m.label: a.session_id for m, a in zip(self.models, analyzers)},
        })

        # Clasificar con todos los modelos
        all_results: dict[str, dict[str, list[dict]]] = {}
        for m, analyzer in zip(self.models, analyzers):
            results = {}
            for article in targets:
                key = article["key"]
                logger.info(f"  [{key}] Classifying with {m.label}...")
                results[key] = analyzer.analyze_article_citations(
                    article, max_citations=self.max_citations
                )
            all_results[m.label] = results

        # Guardar trace logs individuales
        summaries = {}
        for m, analyzer in zip(self.models, analyzers):
            analyzer.save_trace_log()
            summaries[m.label] = analyzer.get_session_summary()

        self._log_operation("phase4b_classification_done", {
            "n_articles": len(targets),
            "summaries": summaries,
        })

        # Computar metricas de acuerdo
        if len(self.models) == 2:
            # Legacy 2-model agreement
            agreement = self._compute_citation_agreement(
                all_results[self.models[0].label],
                all_results[self.models[1].label],
            )
        else:
            # N-model agreement
            agreement = self._compute_multi_model_agreement(all_results)

        self._log_operation("phase4b_complete", {
            "total_paired": agreement.get("total_paired", 0),
            "kappa_type": agreement.get("kappa_type", agreement.get("fleiss_kappa_type", 0)),
            "kappa_purpose": agreement.get("kappa_purpose", agreement.get("fleiss_kappa_purpose", 0)),
        })

        # Export CSV if available
        try:
            from src.citation.csv_export import export_disagreements_csv, export_agreement_summary_csv
            csv_dir = Path(OUTPUT_DIR) / "triangulation" / "csv"
            export_agreement_summary_csv(
                csv_dir=csv_dir,
                session_id=self.session_id,
                agreement=agreement,
                models=self.models,
            )
            if agreement.get("disagreements"):
                export_disagreements_csv(
                    csv_dir=csv_dir,
                    session_id=self.session_id,
                    disagreements=agreement["disagreements"],
                )
        except ImportError:
            pass

        # Build result
        result = {
            "n_models": len(self.models),
            "models": [m.label for m in self.models],
            "model_equivalence": self.equivalence,
            "n_articles": len(targets),
            "results": all_results,
            "agreement": agreement,
            "provenance": {
                "summaries": summaries,
                "triangulation_session_id": self.session_id,
            },
        }

        # Backward-compatible keys for 2-model case
        if len(self.models) == 2:
            result["model_a"] = self.models[0].label
            result["model_b"] = self.models[1].label
            result["results_a"] = all_results[self.models[0].label]
            result["results_b"] = all_results[self.models[1].label]

        return result

    def _compute_citation_agreement(
        self,
        results_a: dict[str, list[dict]],
        results_b: dict[str, list[dict]],
    ) -> dict:
        """Computa Cohen's Kappa y % acuerdo entre clasificaciones (2-model)."""
        from sklearn.metrics import cohen_kappa_score, confusion_matrix

        types_a = []
        types_b = []
        purposes_a = []
        purposes_b = []
        both_agree = 0
        total_paired = 0
        disagreements = []

        for key in results_a:
            list_a = results_a.get(key, [])
            list_b = results_b.get(key, [])

            # Parear por indice (mismas citas en mismo orden)
            n_pairs = min(len(list_a), len(list_b))
            for i in range(n_pairs):
                ca = list_a[i]
                cb = list_b[i]

                t_a = ca.get("type", "neutral")
                t_b = cb.get("type", "neutral")
                p_a = ca.get("purpose", "context")
                p_b = cb.get("purpose", "context")

                types_a.append(t_a)
                types_b.append(t_b)
                purposes_a.append(p_a)
                purposes_b.append(p_b)

                total_paired += 1
                if t_a == t_b and p_a == p_b:
                    both_agree += 1
                else:
                    disagreements.append({
                        "article_key": key,
                        "citation_idx": i,
                        "model_a": {"type": t_a, "purpose": p_a},
                        "model_b": {"type": t_b, "purpose": p_b},
                    })

        if total_paired == 0:
            return {"error": "No paired classifications to compare"}

        # Cohen's Kappa para type
        kappa_type = cohen_kappa_score(
            types_a, types_b, labels=CITATION_TYPES
        )
        # Cohen's Kappa para purpose
        kappa_purpose = cohen_kappa_score(
            purposes_a, purposes_b, labels=CITATION_PURPOSES
        )

        # Matrices de confusion
        cm_type = confusion_matrix(
            types_a, types_b, labels=CITATION_TYPES
        ).tolist()
        cm_purpose = confusion_matrix(
            purposes_a, purposes_b, labels=CITATION_PURPOSES
        ).tolist()

        # % acuerdo
        pct_agree_type = sum(
            1 for a, b in zip(types_a, types_b) if a == b
        ) / total_paired
        pct_agree_purpose = sum(
            1 for a, b in zip(purposes_a, purposes_b) if a == b
        ) / total_paired
        pct_agree_both = both_agree / total_paired

        # Per-class agreement (Mejora 11)
        per_class_type = self._per_class_agreement(types_a, types_b, CITATION_TYPES)
        per_class_purpose = self._per_class_agreement(purposes_a, purposes_b, CITATION_PURPOSES)

        logger.info(f"  Kappa (type): {kappa_type:.3f}")
        logger.info(f"  Kappa (purpose): {kappa_purpose:.3f}")
        logger.info(f"  % Agreement (both): {pct_agree_both:.1%}")

        return {
            "total_paired": total_paired,
            "kappa_type": round(kappa_type, 4),
            "kappa_purpose": round(kappa_purpose, 4),
            "pct_agree_type": round(pct_agree_type, 4),
            "pct_agree_purpose": round(pct_agree_purpose, 4),
            "pct_agree_both": round(pct_agree_both, 4),
            "per_class_agreement_type": per_class_type,
            "per_class_agreement_purpose": per_class_purpose,
            "confusion_matrix_type": {
                "labels": CITATION_TYPES,
                "matrix": cm_type,
            },
            "confusion_matrix_purpose": {
                "labels": CITATION_PURPOSES,
                "matrix": cm_purpose,
            },
            "disagreements": disagreements[:20],  # Limitar ejemplos
            "n_disagreements": len(disagreements),
        }

    def _compute_multi_model_agreement(
        self,
        all_results: dict[str, dict[str, list[dict]]],
    ) -> dict:
        """Compute N-model agreement with Fleiss' kappa and pairwise metrics.

        Mejora 5: Soporte N-model.
        """
        from sklearn.metrics import cohen_kappa_score

        model_labels = list(all_results.keys())
        n_models = len(model_labels)

        # Collect paired data for all articles
        # Each citation gets a list of (type, purpose) from each model
        citation_ratings_type: list[list[str]] = []
        citation_ratings_purpose: list[list[str]] = []
        article_keys_and_indices = []

        # Find all article keys present in all models
        common_keys = set.intersection(*(set(r.keys()) for r in all_results.values()))

        for key in sorted(common_keys):
            lists = [all_results[m].get(key, []) for m in model_labels]
            n_min = min(len(l) for l in lists)

            for i in range(n_min):
                types = [l[i].get("type", "neutral") for l in lists]
                purposes = [l[i].get("purpose", "context") for l in lists]
                citation_ratings_type.append(types)
                citation_ratings_purpose.append(purposes)
                article_keys_and_indices.append((key, i))

        total_paired = len(citation_ratings_type)
        if total_paired == 0:
            return {"error": "No paired classifications to compare"}

        # --- Fleiss' kappa ---
        type_labels = list(CITATION_TYPES)
        purpose_labels = list(CITATION_PURPOSES)

        # Build rating matrices for Fleiss
        type_matrix = []
        for ratings in citation_ratings_type:
            counts = [0] * len(type_labels)
            for r in ratings:
                if r in type_labels:
                    counts[type_labels.index(r)] += 1
            type_matrix.append(counts)

        purpose_matrix = []
        for ratings in citation_ratings_purpose:
            counts = [0] * len(purpose_labels)
            for r in ratings:
                if r in purpose_labels:
                    counts[purpose_labels.index(r)] += 1
            purpose_matrix.append(counts)

        fleiss_type = _fleiss_kappa(type_matrix, len(type_labels))
        fleiss_purpose = _fleiss_kappa(purpose_matrix, len(purpose_labels))

        # --- Pairwise Cohen's kappa ---
        pairwise_kappa_type = {}
        pairwise_kappa_purpose = {}

        for i, j in combinations(range(n_models), 2):
            label = f"{model_labels[i]} vs {model_labels[j]}"
            t_i = [r[i] for r in citation_ratings_type]
            t_j = [r[j] for r in citation_ratings_type]
            p_i = [r[i] for r in citation_ratings_purpose]
            p_j = [r[j] for r in citation_ratings_purpose]

            pairwise_kappa_type[label] = round(
                cohen_kappa_score(t_i, t_j, labels=type_labels), 4
            )
            pairwise_kappa_purpose[label] = round(
                cohen_kappa_score(p_i, p_j, labels=purpose_labels), 4
            )

        # --- Majority vote consensus ---
        consensus_type = []
        consensus_purpose = []
        for ratings in citation_ratings_type:
            consensus_type.append(Counter(ratings).most_common(1)[0][0])
        for ratings in citation_ratings_purpose:
            consensus_purpose.append(Counter(ratings).most_common(1)[0][0])

        # --- Unanimity rate ---
        unanimity_both = sum(
            1 for t_ratings, p_ratings in zip(citation_ratings_type, citation_ratings_purpose)
            if len(set(t_ratings)) == 1 and len(set(p_ratings)) == 1
        ) / total_paired

        # --- Outlier detection ---
        # Model whose average pairwise kappa is > 1 stdev below group mean
        model_avg_kappa = {}
        for idx, label in enumerate(model_labels):
            kappas = []
            for pair_label, kappa in pairwise_kappa_type.items():
                if label in pair_label:
                    kappas.append(kappa)
            model_avg_kappa[label] = sum(kappas) / len(kappas) if kappas else 0

        mean_kappa = sum(model_avg_kappa.values()) / len(model_avg_kappa) if model_avg_kappa else 0
        std_kappa = (
            (sum((v - mean_kappa) ** 2 for v in model_avg_kappa.values()) / len(model_avg_kappa)) ** 0.5
            if len(model_avg_kappa) > 1 else 0
        )
        outlier_threshold = mean_kappa - std_kappa
        outlier_models = [
            m for m, k in model_avg_kappa.items()
            if k < outlier_threshold and std_kappa > 0
        ]

        # --- Disagreement concentration by class (Mejora 11) ---
        type_disagreement_counts = Counter()
        purpose_disagreement_counts = Counter()
        disagreements = []

        for idx, (t_ratings, p_ratings) in enumerate(
            zip(citation_ratings_type, citation_ratings_purpose)
        ):
            if len(set(t_ratings)) > 1 or len(set(p_ratings)) > 1:
                key, cite_idx = article_keys_and_indices[idx]
                for t in t_ratings:
                    type_disagreement_counts[t] += 1
                for p in p_ratings:
                    purpose_disagreement_counts[p] += 1
                if len(disagreements) < 20:
                    disagreements.append({
                        "article_key": key,
                        "citation_idx": cite_idx,
                        "ratings_type": dict(zip(model_labels, t_ratings)),
                        "ratings_purpose": dict(zip(model_labels, p_ratings)),
                        "consensus_type": consensus_type[idx],
                        "consensus_purpose": consensus_purpose[idx],
                    })

        logger.info(f"  Fleiss' kappa (type): {fleiss_type:.3f}")
        logger.info(f"  Fleiss' kappa (purpose): {fleiss_purpose:.3f}")
        logger.info(f"  Unanimity rate (both): {unanimity_both:.1%}")
        if outlier_models:
            logger.warning(f"  Outlier models: {outlier_models}")

        return {
            "n_models": n_models,
            "total_paired": total_paired,
            "fleiss_kappa_type": round(fleiss_type, 4),
            "fleiss_kappa_purpose": round(fleiss_purpose, 4),
            "pairwise_kappa_type": pairwise_kappa_type,
            "pairwise_kappa_purpose": pairwise_kappa_purpose,
            "unanimity_rate_both": round(unanimity_both, 4),
            "model_avg_kappa_type": {k: round(v, 4) for k, v in model_avg_kappa.items()},
            "outlier_models": outlier_models,
            "disagreement_concentration_type": dict(type_disagreement_counts.most_common()),
            "disagreement_concentration_purpose": dict(purpose_disagreement_counts.most_common()),
            "disagreements": disagreements,
            "n_disagreements": total_paired - int(unanimity_both * total_paired),
        }

    @staticmethod
    def _per_class_agreement(labels_a: list, labels_b: list, classes: list) -> dict:
        """Per-class agreement rate (Mejora 11)."""
        result = {}
        for cls in classes:
            indices = [i for i, (a, b) in enumerate(zip(labels_a, labels_b))
                       if a == cls or b == cls]
            if not indices:
                result[cls] = {"n": 0, "agreement": None}
            else:
                agree = sum(1 for i in indices if labels_a[i] == labels_b[i])
                result[cls] = {
                    "n": len(indices),
                    "agreement": round(agree / len(indices), 4),
                }
        return result

    # =====================================================================
    # PHASE 2e: Inductive Topic Discovery Triangulation
    # =====================================================================

    def triangulate_phase2e(self) -> dict:
        """
        Ejecuta descubrimiento inductivo con ambos modelos y compara taxonomias.

        Note: Phase 2e currently supports 2-model comparison.
        N-model comparison of taxonomies is planned for future versions.

        Returns:
            dict con taxonomias de ambos modelos y metricas de similitud.
        """
        from src.inductive_topic_discovery import InductiveAbstractAnalyzer

        logger.info("--- Phase 2e Triangulation ---")
        self._log_operation("phase2e_start", {})

        # Use first two models for Phase 2e
        m_a = self.models[0]
        m_b = self.models[1] if len(self.models) > 1 else self.models[0]

        # Instanciar dos analizadores (session_id automatico unico por timestamp)
        import time

        analyzer_a = InductiveAbstractAnalyzer(
            articles=self.articles,
            provider=m_a.provider,
            model=m_a.model,
            reasoning_model="same",
        )

        # Pequena pausa para asegurar session_id distinto
        time.sleep(1.1)

        analyzer_b = InductiveAbstractAnalyzer(
            articles=self.articles,
            provider=m_b.provider,
            model=m_b.model,
            reasoning_model="same",
        )

        self._log_operation("phase2e_analyzers_initialized", {
            "session_a": analyzer_a.session_id,
            "session_b": analyzer_b.session_id,
        })

        # Ejecutar analisis completo con ambos
        logger.info(f"  Running Model A ({m_a.label})...")
        results_a = analyzer_a.run_complete_analysis()

        logger.info(f"  Running Model B ({m_b.label})...")
        results_b = analyzer_b.run_complete_analysis()

        self._log_operation("phase2e_analysis_done", {
            "session_a": results_a.get("session_id", ""),
            "session_b": results_b.get("session_id", ""),
        })

        # Comparar taxonomias
        taxonomy_a = (
            results_a.get("phase1_thematic_mapping", {})
            .get("synthesis", {})
            .get("taxonomy", [])
        )
        taxonomy_b = (
            results_b.get("phase1_thematic_mapping", {})
            .get("synthesis", {})
            .get("taxonomy", [])
        )

        comparison = self._compare_taxonomies(taxonomy_a, taxonomy_b)

        # Comparar grounding scores
        grounding_a = (
            results_a.get("phase1_thematic_mapping", {})
            .get("hallucination_control", {})
            .get("avg_grounding_score", 0)
        )
        grounding_b = (
            results_b.get("phase1_thematic_mapping", {})
            .get("hallucination_control", {})
            .get("avg_grounding_score", 0)
        )

        self._log_operation("phase2e_complete", {
            "n_themes_a": len(taxonomy_a),
            "n_themes_b": len(taxonomy_b),
            "jaccard_names": comparison.get("jaccard_names", 0),
        })

        # Export CSV if available
        try:
            from src.citation.csv_export import export_taxonomy_matches_csv
            csv_dir = Path(OUTPUT_DIR) / "triangulation" / "csv"
            if comparison.get("greedy_matches"):
                export_taxonomy_matches_csv(
                    csv_dir=csv_dir,
                    session_id=self.session_id,
                    matches=comparison["greedy_matches"],
                    model_a_label=m_a.label,
                    model_b_label=m_b.label,
                )
        except ImportError:
            pass

        return {
            "model_a": m_a.label,
            "model_b": m_b.label,
            "model_equivalence": self.equivalence,
            "session_a": results_a.get("session_id", ""),
            "session_b": results_b.get("session_id", ""),
            "taxonomy_a": taxonomy_a,
            "taxonomy_b": taxonomy_b,
            "comparison": comparison,
            "grounding": {
                "model_a": grounding_a,
                "model_b": grounding_b,
            },
            "results_a_full": results_a,
            "results_b_full": results_b,
        }

    def _normalize_text(self, text: str) -> str:
        """Normalizar texto para comparacion."""
        import re
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _text_jaccard(self, text_a: str, text_b: str) -> float:
        """Calcula Jaccard similarity entre conjuntos de palabras."""
        words_a = set(self._normalize_text(text_a).split())
        words_b = set(self._normalize_text(text_b).split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def _compare_taxonomies(
        self,
        taxonomy_a: list[dict],
        taxonomy_b: list[dict],
    ) -> dict:
        """Compara dos taxonomias con Jaccard y match greedy."""
        if not taxonomy_a or not taxonomy_b:
            return {"error": "One or both taxonomies are empty"}

        # Jaccard global de nombres de temas
        names_a = " ".join(t.get("theme", "") for t in taxonomy_a)
        names_b = " ".join(t.get("theme", "") for t in taxonomy_b)
        global_jaccard_names = self._text_jaccard(names_a, names_b)

        # Jaccard global de definiciones
        defs_a = " ".join(t.get("definition", "") for t in taxonomy_a)
        defs_b = " ".join(t.get("definition", "") for t in taxonomy_b)
        global_jaccard_defs = self._text_jaccard(defs_a, defs_b)

        # Match greedy 1:1 de temas por similitud nombre+definicion
        matches = self._greedy_theme_match(taxonomy_a, taxonomy_b)

        # Overlap de subtemas
        subtopics_a = set()
        for t in taxonomy_a:
            for st in t.get("subthemes", []):
                subtopics_a.add(self._normalize_text(st))

        subtopics_b = set()
        for t in taxonomy_b:
            for st in t.get("subthemes", []):
                subtopics_b.add(self._normalize_text(st))

        subtopic_overlap = 0.0
        if subtopics_a or subtopics_b:
            intersection = subtopics_a & subtopics_b
            union = subtopics_a | subtopics_b
            subtopic_overlap = len(intersection) / len(union) if union else 0.0

        # Article overlap per theme match (Mejora 6: overlap de articulos soporte)
        article_overlaps = []
        for match in matches:
            theme_a = next(
                (t for t in taxonomy_a if t.get("theme") == match["theme_a"]), {}
            )
            theme_b = next(
                (t for t in taxonomy_b if t.get("theme") == match["theme_b"]), {}
            )
            arts_a = set(theme_a.get("articles", []))
            arts_b = set(theme_b.get("articles", []))
            if arts_a or arts_b:
                overlap = len(arts_a & arts_b) / len(arts_a | arts_b) if (arts_a | arts_b) else 0
                match["article_overlap"] = round(overlap, 4)
                article_overlaps.append(overlap)

        avg_article_overlap = (
            sum(article_overlaps) / len(article_overlaps)
            if article_overlaps else 0.0
        )

        logger.info(f"  Jaccard (names): {global_jaccard_names:.3f}")
        logger.info(f"  Jaccard (definitions): {global_jaccard_defs:.3f}")
        logger.info(f"  Matched themes: {len(matches)}")

        return {
            "n_themes_a": len(taxonomy_a),
            "n_themes_b": len(taxonomy_b),
            "jaccard_names": round(global_jaccard_names, 4),
            "jaccard_definitions": round(global_jaccard_defs, 4),
            "subtopic_overlap": round(subtopic_overlap, 4),
            "avg_article_overlap": round(avg_article_overlap, 4),
            "greedy_matches": matches,
            "n_matched": len(matches),
        }

    def _greedy_theme_match(
        self,
        taxonomy_a: list[dict],
        taxonomy_b: list[dict],
    ) -> list[dict]:
        """
        Pareamiento greedy 1:1 de temas por similitud combinada
        (nombre + definicion).
        """
        # Computar matriz de similitud
        sim_matrix = []
        for i, ta in enumerate(taxonomy_a):
            for j, tb in enumerate(taxonomy_b):
                name_sim = self._text_jaccard(
                    ta.get("theme", ""), tb.get("theme", "")
                )
                def_sim = self._text_jaccard(
                    ta.get("definition", ""), tb.get("definition", "")
                )
                combined = 0.6 * name_sim + 0.4 * def_sim
                sim_matrix.append((i, j, combined, name_sim, def_sim))

        # Ordenar por similitud descendente
        sim_matrix.sort(key=lambda x: x[2], reverse=True)

        used_a = set()
        used_b = set()
        matches = []

        for i, j, combined, name_sim, def_sim in sim_matrix:
            if i in used_a or j in used_b:
                continue
            if combined < 0.05:  # umbral minimo
                break
            used_a.add(i)
            used_b.add(j)
            matches.append({
                "theme_a": taxonomy_a[i].get("theme", ""),
                "theme_b": taxonomy_b[j].get("theme", ""),
                "similarity_name": round(name_sim, 4),
                "similarity_definition": round(def_sim, 4),
                "similarity_combined": round(combined, 4),
            })

        return matches


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_triangulation(
    articles: list[dict],
    primary_provider: str = None,
    primary_model: str = None,
    secondary_provider: str = None,
    secondary_model: str = None,
    phases: Optional[list[str]] = None,
    article_key: str = None,
    max_citations: int = 30,
    # N-model interface (Mejora 5)
    models: Optional[List[dict]] = None,
) -> dict:
    """
    Entry point para triangulacion LLM.

    Supports both legacy 2-model and new N-model interface.

    Args:
        articles: Lista de articulos enriquecidos
        primary_provider: Proveedor del modelo primario (legacy)
        primary_model: Modelo primario (legacy)
        secondary_provider: Proveedor del modelo secundario (legacy)
        secondary_model: Modelo secundario (legacy)
        phases: Lista de fases a triangular ["4b", "2e"]. None = todas.
        article_key: Clave de articulo especifico (opcional)
        max_citations: Maximo de citas por articulo (Phase 4b)
        models: Lista de dicts con {provider, model, label?} para N-model.
                Takes precedence over primary/secondary params.

    Returns:
        dict con resultados de triangulacion y reportes generados.
    """
    if phases is None:
        phases = ["4b", "2e"]

    # Build ModelConfig list
    if models is not None:
        model_configs = [
            ModelConfig(
                provider=m["provider"],
                model=m["model"],
                label=m.get("label", ""),
            )
            for m in models
        ]
    else:
        model_configs = [
            ModelConfig(
                provider=primary_provider,
                model=primary_model,
                label=f"{primary_provider}/{primary_model}",
            ),
            ModelConfig(
                provider=secondary_provider,
                model=secondary_model,
                label=f"{secondary_provider}/{secondary_model}",
            ),
        ]

    triangulator = LLMTriangulator(
        models=model_configs,
        articles=articles,
        article_key=article_key,
        max_citations=max_citations,
    )

    results = {
        "n_models": len(model_configs),
        "models": [m.label for m in model_configs],
        "triangulation_session_id": triangulator.session_id,
    }

    # Backward-compatible keys
    if len(model_configs) == 2:
        results["model_a"] = model_configs[0].label
        results["model_b"] = model_configs[1].label

    # Phase 4b
    if "4b" in phases:
        try:
            results["phase_4b"] = triangulator.triangulate_phase4b()
        except Exception as e:
            logger.error(f"Phase 4b triangulation failed: {e}")
            results["phase_4b"] = {"error": str(e)}

    # Phase 2e
    if "2e" in phases:
        try:
            results["phase_2e"] = triangulator.triangulate_phase2e()
        except Exception as e:
            logger.error(f"Phase 2e triangulation failed: {e}")
            results["phase_2e"] = {"error": str(e)}

    # Guardar trace log unificado del triangulador
    triangulator.save_trace_log()

    # Guardar resultados raw completos a disco (backup independiente de reportes)
    raw_path = TRIANGULATION_DIR / f"triangulation_results_{triangulator.session_id}.json"
    try:
        # Excluir results_*_full (muy grandes) del archivo raw
        raw_save = {k: v for k, v in results.items()
                    if not k.endswith("_full")}
        # Limpiar tambien results_*_full dentro de phase_2e si existe
        if "phase_2e" in raw_save and isinstance(raw_save["phase_2e"], dict):
            raw_save["phase_2e"] = {
                k: v for k, v in raw_save["phase_2e"].items()
                if not k.endswith("_full")
            }
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw_save, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"  Raw results saved: {raw_path}")
    except Exception as e:
        logger.error(f"Failed to save raw results: {e}")

    # Export model run registry CSV
    try:
        from src.citation.csv_export import export_model_run_registry_csv
        csv_dir = Path(OUTPUT_DIR) / "triangulation" / "csv"
        summaries = results.get("phase_4b", {}).get("provenance", {}).get("summaries", {})
        export_model_run_registry_csv(
            csv_dir=csv_dir,
            session_id=triangulator.session_id,
            models=model_configs,
            summaries=summaries,
        )
    except ImportError:
        pass

    # Generar reportes (Markdown + JSON metricas)
    try:
        from src.triangulation_report import generate_triangulation_report
        report_files = generate_triangulation_report(results)
        results["report_files"] = report_files
        logger.info(f"  Reports generated: {len(report_files)} files")
    except Exception as e:
        logger.error(f"Report generation failed: {e}", exc_info=True)
        results["report_files"] = {"error": str(e)}

    logger.info("Triangulation complete.")
    return results

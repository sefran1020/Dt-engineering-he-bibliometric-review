"""Replicabilidad del analisis inductivo (Fase 2e) — gap #2 (eval biblio1403Rev).

La evaluacion senalo ausencia de un protocolo de replicabilidad por defecto.
Este script ejecuta N replicas del descubrimiento inductivo variando la seed
(cada replica es internamente reproducible: la seed determinista se propaga al
backend LLM y al batching) y reporta metricas de estabilidad:
  - n. de temas por corrida (media/desv.),
  - solape de taxonomia entre replicas (Jaccard medio),
  - estabilidad de grounding y de ejes analiticos.

Uso:
  python replication.py --n 3
  python replication.py --n 5 --seeds 42 153 264 375 486 --provider deepseek
  # Reutilizado por main.py cuando se pasa --replicate-2e N (opt-in).

No corre por defecto en el pipeline (coste LLM ~Nx); es el paso de validacion
recomendado antes de resultados publicables.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config import ENRICHED_PATH, OUTPUT_DIR
from src.utils import setup_logging, load_json, save_json

logger = logging.getLogger("bibliometrico.replication")

REPRODUCIBILITY_DIR = OUTPUT_DIR / "reproducibility"


def run_replication(
    articles: List[dict],
    n: int = 3,
    seeds: Optional[List[int]] = None,
    provider: str = "auto",
    model: Optional[str] = None,
    reasoning_model: Optional[str] = None,
    min_abstract_length: int = 50,
) -> dict:
    """Ejecuta N replicas de la Fase 2e y persiste un reporte de estabilidad.

    Returns el dict de run_replicates() enriquecido con la ruta del reporte.
    """
    from src.inductive.config import ExperimentConfig
    from src.inductive.replication import run_replicates

    config_base = ExperimentConfig.from_legacy_kwargs(
        articles=articles,
        provider=provider,
        model=model,
        reasoning_model=reasoning_model,
        min_abstract_length=min_abstract_length,
        use_cache=False,  # las replicas no deben usar cache
    )

    report = run_replicates(
        articles=articles,
        config_base=config_base,
        n=n,
        seed_list=seeds,
    )

    REPRODUCIBILITY_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPRODUCIBILITY_DIR / f"replication_report_{ts}.json"
    md_path = REPRODUCIBILITY_DIR / f"replication_report_{ts}.md"
    save_json(report, json_path)
    _write_markdown(report, md_path)
    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)

    logger.info("Replication report: %s", md_path)
    return report


def _write_markdown(report: dict, path: Path) -> None:
    s = report.get("stability_report", {})
    base = report.get("base_config", {})
    lines = [
        "# Reporte de Replicabilidad — Fase 2e (Inductivo)",
        "",
        f"- Fecha: {report.get('timestamp', '')}",
        f"- Replicas: {report.get('n_replicates', 0)}",
        f"- Seeds: {report.get('seeds', [])}",
        f"- Proveedor/modelo: {base.get('provider')} / {base.get('extraction_model')}",
        f"- Seed LLM determinista (config): {base.get('seed')}",
        f"- Modo experimento: {base.get('experiment_mode')}",
        "",
        "## Metricas de estabilidad",
        "",
        f"- Temas por corrida: {s.get('n_themes_per_run', [])} "
        f"(media={s.get('n_themes_mean', 0)}, desv={s.get('n_themes_std', 0)})",
        f"- Solape de taxonomia (Jaccard medio): {s.get('avg_taxonomy_overlap', 0)}",
        f"- Grounding medio: {s.get('avg_grounding', 0)} "
        f"(desv={s.get('grounding_std', 0)})",
        f"- Solape de ejes analiticos (Jaccard medio): {s.get('avg_axis_overlap', 0)}",
        f"- Flags de alucinacion por corrida: {s.get('flags_per_run', [])}",
        "",
        "## Interpretacion",
        "",
        _interpret(s),
        "",
        "## Sesiones",
        "",
    ]
    for sid in report.get("replicate_sessions", []):
        lines.append(f"- {sid}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _interpret(s: dict) -> str:
    tax = s.get("avg_taxonomy_overlap", 0) or 0
    axis = s.get("avg_axis_overlap", 0) or 0
    if tax >= 0.7 and axis >= 0.6:
        return (
            "Alta estabilidad: la taxonomia y los ejes analiticos son "
            "consistentes entre replicas; los hallazgos inductivos son robustos "
            "a la variacion de seed/muestreo."
        )
    if tax >= 0.5:
        return (
            "Estabilidad moderada: nucleo tematico consistente con variacion "
            "periferica. Reportar el solape y discutir los temas estables."
        )
    return (
        "Estabilidad baja: la taxonomia varia entre replicas. Reportar el "
        "rango, aumentar N y considerar consolidacion cross-replica antes de "
        "publicar."
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="Replicabilidad de la Fase 2e (analisis inductivo)"
    )
    p.add_argument("--n", type=int, default=3, help="Numero de replicas (default 3)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Lista explicita de seeds (default 42,153,264,...)")
    p.add_argument("--provider", type=str, default="auto",
                   help="Proveedor LLM (default auto)")
    p.add_argument("--model", type=str, default=None, help="Modelo de extraccion")
    p.add_argument("--reasoning-model", type=str, default=None,
                   help="Modelo razonador para fases 2-3 del inductivo")
    p.add_argument("--csv", type=str, default=None,
                   help="CSV alternativo (si no, usa checkpoint enriquecido)")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)

    if args.csv:
        from src.data_loader import run_phase0
        articles = run_phase0(csv_path=Path(args.csv))
    else:
        articles = load_json(ENRICHED_PATH)
    if not articles:
        logger.error(
            "No hay articulos. Ejecute primero el pipeline (--phases 0 ...) "
            "o pase --csv."
        )
        sys.exit(1)

    logger.info("Replicabilidad Fase 2e: %d articulos, n=%d", len(articles), args.n)
    report = run_replication(
        articles,
        n=args.n,
        seeds=args.seeds,
        provider=args.provider,
        model=args.model,
        reasoning_model=args.reasoning_model,
    )
    s = report.get("stability_report", {})
    logger.info(
        "Listo. Taxonomia Jaccard medio=%s, temas/corrida=%s",
        s.get("avg_taxonomy_overlap"), s.get("n_themes_per_run"),
    )


if __name__ == "__main__":
    main()

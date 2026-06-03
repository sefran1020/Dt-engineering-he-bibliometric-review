"""Orquestador CLI del sistema de analisis bibliometrico."""

import argparse
import logging
import sys

from pathlib import Path

from config import (
    CSV_PATH, DATA_DIR, ENRICHED_PATH, LOGS_DIR, OUTPUT_DIR,
    clean_dirs, clean_output, clean_review, count_review_state_files,
    ensure_dirs,
)
from src.utils import setup_logging, add_file_logging, save_json, load_json
from src.provenance import RunRecorder, write_fingerprint, verify_fingerprint


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sistema de Analisis Bibliometrico de Frontera"
    )
    parser.add_argument(
        "--phases", nargs="+", type=int, default=[0, 1, 2],
        help="Fases a ejecutar (0-7). Ejemplo: --phases 0 1 2",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Ruta alternativa al CSV de entrada",
    )
    parser.add_argument(
        "--skip-llm", action="store_true",
        help="Omitir analisis LLM (Fase 4b)",
    )
    parser.add_argument(
        "--skip-bert", action="store_true",
        help="Omitir analisis BERT/SciBERT",
    )
    parser.add_argument(
        "--bert-model", type=str, default=None,
        help="Modelo BERT a usar (default: allenai/scibert_scivocab_uncased)",
    )
    parser.add_argument(
        "--wordcloud-sources", nargs="+", type=str,
        default=["abstracts", "titles", "author_keywords", "keywords_plus"],
        help="Fuentes para wordclouds: abstracts titles author_keywords keywords_plus",
    )
    parser.add_argument(
        "--article-key", type=str, default=None,
        help="Procesar solo un articulo por key (para Fase 4)",
    )
    parser.add_argument(
        "--max-citations", type=int, default=30,
        help="Maximo de contextos de cita a clasificar por articulo (Fase 4b)",
    )
    parser.add_argument(
        "--llm-provider", type=str, default=None,
        choices=["deepseek", "openai", "openrouter", "anthropic", "qwen", "ollama", "kimi", "zai", "custom"],
        help="Proveedor LLM para Fase 4b (opcional)",
    )
    parser.add_argument(
        "--llm-model", type=str, default=None,
        help="Modelo LLM para Fase 4b (opcional)",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de logging",
    )
    parser.add_argument(
        "--run-id", type=str, default=None,
        help="Identificador de corrida para registrar metadatos (no cambia rutas de salida)",
    )
    parser.add_argument(
        "--skip-crossref", action="store_true",
        help="Omitir enriquecimiento Crossref (Fase 1b)",
    )
    parser.add_argument(
        "--skip-s2", action="store_true",
        help="Omitir enriquecimiento Semantic Scholar (Fase 1c)",
    )
    parser.add_argument(
        "--openalex-rate", type=float, default=None,
        help="Limite de tasa (req/s) para Fase 1 (OpenAlex)",
    )
    parser.add_argument(
        "--skip-ref-resolution", action="store_true",
        help="Fase 3: omitir resolucion de etiquetas de referencias (offline)",
    )
    parser.add_argument(
        "--resolve-rate", type=float, default=None,
        help="Fase 3: limite de tasa (req/s) para resolver etiquetas de referencias",
    )
    parser.add_argument(
        "--resolve-batch-size", type=int, default=25,
        help="Fase 3: tamano de lote para resolver etiquetas de referencias",
    )
    parser.add_argument(
        "--resolve-backoff", type=float, default=1.0,
        help="Fase 3: backoff base (s) entre lotes fallidos",
    )
    parser.add_argument(
        "--skip-quality", action="store_true",
        help="Omitir evaluacion de calidad de abstracts (Fase 2d)",
    )
    parser.add_argument(
        "--quality-threshold", type=float, default=50.0,
        help="Umbral minimo de calidad de abstract (0-100). Default: 50.0",
    )
    parser.add_argument(
        "--skip-inductive", action="store_true",
        help="Omitir analisis inductivo de abstracts (Fase 2e)",
    )
    parser.add_argument(
        "--inductive-provider", type=str, default="auto",
        choices=["auto", "deepseek", "openai", "openrouter", "anthropic", "qwen", "ollama", "kimi", "zai", "together", "groq", "custom"],
        help="Proveedor LLM para analisis inductivo (agnostico). Default: auto",
    )
    parser.add_argument(
        "--inductive-model", type=str, default=None,
        help="Modelo para Fase 1 (extraccion tematica, no razonador recomendado)",
    )
    parser.add_argument(
        "--inductive-reasoning-model", type=str, default=None,
        help="Modelo razonador para Fases 2-3 (analisis cruzado). "
             "None=auto, 'same'=mismo modelo. Ej: deepseek-reasoner, o3-mini",
    )
    parser.add_argument(
        "--replicate-2e", type=int, default=0,
        help="Fase 2e: ejecutar N replicas para medir estabilidad "
             "(reproducibilidad). Opt-in, coste LLM ~Nx. 0=desactivado",
    )
    parser.add_argument(
        "--replicate-seeds", nargs="+", type=int, default=None,
        help="Seeds explicitas para --replicate-2e (default 42,153,264,...)",
    )
    # --- Enrichment Sources (Phase 1d-1h) ---
    parser.add_argument(
        "--skip-openalex-meta", action="store_true",
        help="Omitir enriquecimiento OpenAlex Meta - Sources/Authors (Fase 1d)",
    )
    parser.add_argument(
        "--skip-scimago", action="store_true",
        help="Omitir enriquecimiento SCImago SJR (Fase 1e)",
    )
    parser.add_argument(
        "--skip-altmetric", action="store_true", default=True,
        help="Omitir enriquecimiento Altmetric (Fase 1f). Desactivado por defecto (requiere API key)",
    )
    parser.add_argument(
        "--enable-altmetric", action="store_true",
        help="Activar enriquecimiento Altmetric (requiere ALTMETRIC_API_KEY)",
    )
    parser.add_argument(
        "--skip-opencitations", action="store_true",
        help="Omitir enriquecimiento OpenCitations (Fase 1g)",
    )
    parser.add_argument(
        "--skip-unpaywall", action="store_true",
        help="Omitir enriquecimiento Unpaywall (Fase 1h)",
    )
    # --- Reference Resolution (Phase 1i) ---
    parser.add_argument(
        "--skip-ref-resolve", action="store_true",
        help="Omitir resolucion mejorada de referencias (Fase 1i)",
    )
    # --- Metadata Completion (Phase 1j) ---
    parser.add_argument(
        "--skip-metadata-complete", action="store_true",
        help="Omitir completado de metadatos desde caches (Fase 1j)",
    )
    # --- Metadata Gap-Filler (Phase 1k) ---
    parser.add_argument(
        "--skip-gap-filler", action="store_true",
        help="Omitir gap-filler multi-fuente (Fase 1k: Europe PMC, DOAJ, NLM, langdetect)",
    )
    # --- Crossref Event Data (Phase 1l) ---
    parser.add_argument(
        "--skip-events", action="store_true",
        help="Omitir enriquecimiento Crossref Event Data (Fase 1l: impacto social)",
    )
    # --- Reference Spectroscopy (Phase 2h) ---
    parser.add_argument(
        "--skip-spectroscopy", action="store_true",
        help="Omitir espectroscopia de referencias (Fase 2h)",
    )
    # --- SOTA / Gap Analysis (Phase 2g) ---
    parser.add_argument(
        "--skip-sota", action="store_true",
        help="Omitir analisis SOTA/gaps (Fase 2g)",
    )
    parser.add_argument(
        "--sota-provider", type=str, default="auto",
        choices=["auto", "deepseek", "openai", "openrouter", "anthropic", "qwen", "ollama", "kimi", "zai", "together", "groq", "custom"],
        help="Proveedor LLM para Layer B de SOTA (agnostico). Default: auto",
    )
    parser.add_argument(
        "--sota-model", type=str, default=None,
        help="Modelo especifico para SOTA Layer B (opcional)",
    )
    parser.add_argument(
        "--sota-skip-llm", action="store_true",
        help="Solo Layer A (algoritmico) para SOTA, sin LLM",
    )
    # --- CiteSpace Analysis (Phase 2i) ---
    parser.add_argument(
        "--skip-citespace", action="store_true",
        help="Omitir analisis CiteSpace (Fase 2i)",
    )
    parser.add_argument(
        "--citespace-burst-s", type=float, default=2.0,
        help="Costo de transicion de estado Kleinberg (default: 2.0)",
    )
    parser.add_argument(
        "--citespace-burst-gamma", type=float, default=1.0,
        help="Parametro de dificultad Kleinberg (default: 1.0)",
    )
    # --- Bootstrap CIs (Phase 6b, auto after Phase 6) ---
    parser.add_argument(
        "--skip-bootstrap-ci", action="store_true",
        help="Omitir bootstrap de IC95 sobre indicadores cabecera (Fase 6b)",
    )
    parser.add_argument(
        "--bootstrap-B", type=int, default=10000,
        help="Replicates del bootstrap no parametrico (default: 10000)",
    )
    parser.add_argument(
        "--bootstrap-seed", type=int, default=42,
        help="Seed del bootstrap (default: 42, reproducibilidad bit-a-bit)",
    )
    # --- Stratified Analysis ---
    parser.add_argument(
        "--skip-stratified", action="store_true",
        help="Omitir analisis estratificado por tipo de documento",
    )
    parser.add_argument(
        "--min-stratum-size", type=int, default=15,
        help="Minimo de articulos por estrato (default: 15)",
    )
    # --- Population/Sample Extraction (Phase 7a) ---
    parser.add_argument(
        "--skip-population-extract", action="store_true",
        help="Omitir extraccion LLM de poblacion/muestra (Fase 7a)",
    )
    parser.add_argument(
        "--population-provider", type=str, default="auto",
        choices=["auto", "deepseek", "openai", "openrouter", "anthropic",
                 "qwen", "ollama", "kimi", "zai", "together", "groq", "custom"],
        help="Proveedor LLM para Fase 7a. Default: auto",
    )
    parser.add_argument(
        "--population-model", type=str, default=None,
        help="Modelo LLM para Fase 7a (opcional)",
    )
    # --- Screening (Phase 0b) ---
    parser.add_argument(
        "--skip-screening", action="store_true",
        help="Omitir cribado semantico automatizado (Fase 0b)",
    )
    parser.add_argument(
        "--screening-question", type=str, default=None,
        help="Pregunta de investigacion para cribado semantico (requiere LLM)",
    )
    parser.add_argument(
        "--screening-provider", type=str, default="deepseek",
        choices=["deepseek", "openai", "openrouter", "anthropic", "qwen", "ollama", "kimi", "zai", "custom"],
        help="Proveedor LLM para cribado semantico. Default: deepseek",
    )
    parser.add_argument(
        "--screening-model", type=str, default=None,
        help="Modelo LLM para cribado semantico (opcional)",
    )
    # --- Disambiguation (Phase 0c) ---
    parser.add_argument(
        "--skip-disambiguation", action="store_true",
        help="Omitir desambiguacion de autores/instituciones (Fase 0c)",
    )
    # --- Leiden Indicators (Phase 2j) ---
    parser.add_argument(
        "--skip-leiden", action="store_true",
        help="Omitir indicadores Leiden (Fase 2j)",
    )
    # --- Bibliometric-Altmetric Triangulation (Phase 5c) ---
    parser.add_argument(
        "--skip-bib-alt-tri", action="store_true",
        help="Omitir triangulacion bibliometrico-altmetrica (Fase 5c)",
    )
    # --- OA Corpus Export ---
    parser.add_argument(
        "--skip-oa-export", action="store_true",
        help="Omitir exportacion de corpus OA (Fase 5b)",
    )
    # --- Knowledge Map (Phase 8) ---
    parser.add_argument(
        "--skip-knowledge-map", action="store_true",
        help="Omitir Knowledge Map (Fase 8)",
    )
    parser.add_argument(
        "--kmap-provider", type=str, default="auto",
        choices=["auto", "deepseek", "openai", "openrouter", "anthropic",
                 "qwen", "ollama", "kimi", "zai", "together", "groq", "custom"],
        help="Proveedor LLM para Knowledge Map Layer B. Default: auto",
    )
    parser.add_argument(
        "--kmap-model", type=str, default=None,
        help="Modelo razonador para Knowledge Map Layer B (opcional)",
    )
    parser.add_argument(
        "--kmap-skip-llm", action="store_true",
        help="Solo Layer A (algoritmico) para Knowledge Map, sin LLM",
    )
    parser.add_argument(
        "--kmap-top-n", type=int, default=20,
        help="Top N findings para sintesis del Knowledge Map (default: 20)",
    )
    parser.add_argument(
        "--kmap-enhanced", action="store_true",
        help="Generate enhanced academic drafts (results, intro, methodology, discussion)",
    )
    parser.add_argument(
        "--kmap-language", type=str, default="en",
        choices=["en", "es"],
        help="Language for Knowledge Map narrative generation (default: en)",
    )
    parser.add_argument(
        "--kmap-target-length", type=str, default=None,
        help="Override target word count for sections, e.g. '400-500' (default: per-section defaults)",
    )
    parser.add_argument(
        "--kmap-bib-path", type=str, default=None,
        help="Path to BibTeX file for citations (default: resultados.bib)",
    )
    parser.add_argument(
        "--kmap-impact-weights", type=str, default=None,
        help="Pesos del impact score Fase 8 como 'sig,rec,tri' "
             "(renormalizados a suma 1). Default: 0.4,0.2,0.4",
    )
    # --- Limpieza ---
    parser.add_argument(
        "--clean", action="store_true",
        help="Limpiar data/ y output/ antes de ejecutar (pide confirmacion)",
    )
    parser.add_argument(
        "--clean-yes", action="store_true",
        help="Limpiar data/ y output/ sin confirmacion (uso en scripts)",
    )
    parser.add_argument(
        "--clean-output", action="store_true",
        help="Limpiar solo output/ (preserva data/caches) y salir sin ejecutar fases",
    )
    parser.add_argument(
        "--new-review", action="store_true",
        help="Reset entre revisiones: borra data/ y output/ EXCEPTO "
             "output/inductive/, data/scimagojr.csv, consolidado.csv y "
             "archivosIniciales/. Pide confirmacion y sale.",
    )
    parser.add_argument(
        "--new-review-yes", action="store_true",
        help="Igual que --new-review pero sin confirmacion (uso en scripts).",
    )
    # --- Triangulacion LLM ---
    parser.add_argument(
        "--triangulate", action="store_true",
        help="Activar triangulacion LLM con modelo secundario",
    )
    parser.add_argument(
        "--secondary-provider", type=str, default=None,
        choices=["deepseek", "openai", "openrouter", "anthropic", "qwen", "ollama", "kimi", "zai", "custom"],
        help="Proveedor del modelo secundario para triangulacion",
    )
    parser.add_argument(
        "--secondary-model", type=str, default=None,
        help="Modelo secundario para triangulacion",
    )
    parser.add_argument(
        "--triangulate-phases", nargs="+", type=str, default=["4b", "2e"],
        help="Fases a triangular: 4b 2e (default: ambas)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("bibliometrico.main")

    # Procedencia: captura args completos + ts unico (log + manifiesto).
    recorder = RunRecorder(args)

    # Validacion de fases
    valid_phases = set([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    invalid = [p for p in args.phases if p not in valid_phases]
    if invalid:
        logger.error(f"Fases invalidas: {invalid}. Deben estar en 0-10.")
        sys.exit(2)

    # Asegurar estructura de directorios
    ensure_dirs()

    # Reset entre revisiones: borra TODO el estado generado (data/ + output/)
    # salvo los inputs portables. Garantiza que ninguna informacion (incl.
    # data/enriched_articles.json) pase de una revision a la siguiente.
    if args.new_review or args.new_review_yes:
        n_files = count_review_state_files()
        if n_files == 0:
            logger.info("No hay estado de revision que borrar (ya esta limpio).")
        else:
            if not args.new_review_yes:
                resp = input(
                    f"Se eliminaran {n_files} archivos de data/ y output/ "
                    "(incl. data/enriched_articles.json y todos los caches). "
                    "Se preservan output/inductive/, data/scimagojr.csv, "
                    "consolidado.csv y archivosIniciales/. Continuar? [s/N] "
                )
                if resp.strip().lower() != "s":
                    logger.info("Reset de revision cancelado por el usuario.")
                    sys.exit(0)
            clean_review()
        sys.exit(0)

    # Limpieza de SOLO output/ y salir (preserva data/ y sus caches)
    if args.clean_output:
        n_files = sum(
            1 for f in OUTPUT_DIR.rglob("*") if f.is_file()
        ) if OUTPUT_DIR.exists() else 0
        if n_files == 0:
            logger.info("output/ ya esta vacio, nada que limpiar.")
        else:
            removed = clean_output()
            logger.info(
                f"output/ limpiado ({removed} archivos eliminados); "
                "data/ y sus caches se conservan."
            )
        sys.exit(0)

    # Limpieza de directorios si se solicita
    if args.clean or args.clean_yes:
        n_files = sum(1 for d in (DATA_DIR, OUTPUT_DIR) if d.exists()
                      for f in d.rglob("*") if f.is_file())
        if n_files == 0:
            logger.info("Directorios ya vacios, nada que limpiar.")
        else:
            if not args.clean_yes:
                resp = input(
                    f"Se eliminaran {n_files} archivos en data/ y output/. "
                    "Continuar? [s/N] "
                )
                if resp.strip().lower() != "s":
                    logger.info("Limpieza cancelada por el usuario.")
                    sys.exit(0)
            removed = clean_dirs()
            logger.info(f"Directorios limpiados ({removed} elementos eliminados).")

    # Log persistido por corrida. Se adjunta DESPUES de las ramas de
    # limpieza/reset (que hacen unlink + sys.exit): un FileHandler abierto
    # antes bloquearia el borrado en Windows. output/logs/ -> lo borra
    # clean_review() entre revisiones (procedencia, no input portable).
    add_file_logging(LOGS_DIR / f"run_{recorder.ts}.log", args.log_level)

    # Entrada de corpus efectiva (para huella agnostica + manifiesto).
    csv_path = Path(args.csv) if args.csv else CSV_PATH

    # NOTA: el antiguo run_meta.json (parcial, escrito solo con --run-id) fue
    # reemplazado por el manifiesto completo output/logs/run_manifest_<ts>.json
    # (vars(args) integro + entradas + entorno + estado por fase). --run-id se
    # registra dentro del manifiesto via args; evitamos dos artefactos de
    # procedencia parciales y contradictorios.

    logger.info("=" * 60)
    logger.info("Sistema de Analisis Bibliometrico de Frontera")
    logger.info(f"Fases seleccionadas: {args.phases}")
    logger.info("=" * 60)

    articles = None
    networks = {}  # Almacena grafos de Fase 3 para visualizaciones avanzadas

    # try/finally: el manifiesto se escribe SIEMPRE (exito, fase fallida o
    # crash duro / sys.exit del guard) -> trazabilidad real (T4).
    try:
        # Fase 0: Carga del CSV
        if 0 in args.phases:
            with recorder.phase("0: Carga CSV", swallow=False):
                from src.data_loader import run_phase0
                if args.csv:
                    try:
                        articles = run_phase0(csv_path=csv_path)
                    except Exception as e:
                        logger.error(f"Error cargando CSV {args.csv}: {e}")
                        sys.exit(1)
                else:
                    articles = run_phase0()
                save_json(articles, ENRICHED_PATH)
                # Liga el estado derivado a (protocolo, corpus) de ESTA revision.
                write_fingerprint(csv_path)

        # Cargar checkpoint si no se ejecuto fase 0
        if articles is None:
            articles = load_json(ENRICHED_PATH)
            if articles is None:
                logger.error(
                    "No se encontro checkpoint. Ejecute primero --phases 0"
                )
                sys.exit(1)
            logger.info(f"Checkpoint cargado: {len(articles)} articulos")

            # Guard agnostico: el checkpoint debe pertenecer a la MISMA
            # revision (mismo protocolo + mismo corpus). Si no, abortar y
            # pedir --new-review (evita mezclar revisiones en silencio).
            status, detail = verify_fingerprint(csv_path)
            if status == "mismatch":
                logger.error(
                    "El checkpoint pertenece a OTRA revision (%s). "
                    "Ejecuta: python main.py --new-review  antes de continuar.",
                    detail,
                )
                sys.exit(1)
            if status == "absent":
                # Auto-sanado (opcion 2): el flujo canonico reusa el
                # checkpoint sin pasar por Fase 0, asi que el sidecar nunca
                # se creaba y el guard no protegia. Sellamos AHORA el
                # checkpoint actual con (protocolo, corpus) vigentes: a
                # partir de la proxima corrida el guard SI detecta mismatch.
                write_fingerprint(csv_path)
                logger.info(
                    "Sin huella previa: checkpoint sellado con protocolo+"
                    "corpus vigentes (auto-sanado). El guard agnostico queda "
                    "activo desde la proxima corrida. Si este checkpoint NO "
                    "es de la revision vigente, ejecuta: python main.py "
                    "--new-review"
                )

        # Fase 0b: Cribado Semantico Automatizado
        if 0 in args.phases and not args.skip_screening and args.screening_question:
            with recorder.phase("0b: Cribado semantico"):
                from src.semantic_screening import run_phase0b
                articles, screening_report = run_phase0b(
                    articles,
                    research_question=args.screening_question,
                    provider=args.screening_provider,
                    model=args.screening_model,
                )
                save_json(articles, ENRICHED_PATH)
                logger.info(
                    f"Screening: {screening_report.get('distribution', {}).get('highly_relevant', 0)} highly relevant, "
                    f"{screening_report.get('n_flagged', 0)} flagged"
                )

        # Fase 0c: Desambiguacion de Autores/Instituciones
        if 0 in args.phases and not args.skip_disambiguation:
            with recorder.phase("0c: Desambiguacion"):
                from src.name_disambiguation import run_phase0c
                articles = run_phase0c(articles)
                save_json(articles, ENRICHED_PATH)

        # Re-key: migrar DOI-based keys a formato Apellido+Año legible
        with recorder.phase("rekey", swallow=False):
            from src.data_loader import rekey_articles, _is_doi_key, migrate_keys_in_outputs
            needs_rekey = any(
                not a.get("key") or _is_doi_key(a.get("key", ""))
                for a in articles
            )
            if needs_rekey:
                key_map = rekey_articles(articles)
                if key_map:
                    save_json(articles, ENRICHED_PATH)
                    logger.info(f"Checkpoint actualizado con {len(key_map)} keys migradas")
                    # Migrar keys en archivos de output existentes
                    migrate_keys_in_outputs(key_map)

        # Fase 1: Enriquecimiento OpenAlex
        if 1 in args.phases:
            with recorder.phase("1: OpenAlex", swallow=False):
                from src.openalex_enricher import run_phase1
                articles = run_phase1(articles, rate_override=args.openalex_rate)

        # Fase 1b: Crossref
        if 1 in args.phases and not args.skip_crossref:
            with recorder.phase("1b: Crossref"):
                from src.crossref_enricher import run_phase1b
                articles = run_phase1b(articles)

        # Fase 1c: Semantic Scholar
        if 1 in args.phases and not args.skip_s2:
            with recorder.phase("1c: Semantic Scholar"):
                from src.semantic_scholar_enricher import run_phase1c
                articles = run_phase1c(articles)

        # Fase 1d: OpenAlex Meta (Sources + Authors)
        if 1 in args.phases and not args.skip_openalex_meta:
            with recorder.phase("1d: OpenAlex Meta"):
                from src.openalex_meta_enricher import run_phase1d
                articles = run_phase1d(articles, rate_override=args.openalex_rate)

        # Fase 1e: SCImago SJR (CSV local)
        if 1 in args.phases and not args.skip_scimago:
            with recorder.phase("1e: SCImago SJR"):
                from src.scimago_enricher import run_phase1e
                articles = run_phase1e(articles)

        # Fase 1f: Altmetric (impacto social) — desactivado por defecto
        if 1 in args.phases and args.enable_altmetric:
            with recorder.phase("1f: Altmetric"):
                from src.altmetric_enricher import run_phase1f
                articles = run_phase1f(articles)

        # Fase 1g: OpenCitations
        if 1 in args.phases and not args.skip_opencitations:
            with recorder.phase("1g: OpenCitations"):
                from src.opencitations_enricher import run_phase1g
                articles = run_phase1g(articles)

        # Fase 1h: Unpaywall (OA detallado)
        if 1 in args.phases and not args.skip_unpaywall:
            with recorder.phase("1h: Unpaywall"):
                from src.unpaywall_enricher import run_phase1h
                articles = run_phase1h(articles)

        # Fase 1i: Enhanced Reference Resolution (concepts/topics)
        if 1 in args.phases and not args.skip_ref_resolve:
            with recorder.phase("1i: Reference resolution"):
                from src.reference_resolver import run_phase1i
                articles = run_phase1i(articles, rate_override=args.openalex_rate)

        # Fase 1j: Metadata Completion (from caches + minimal API)
        if 1 in args.phases and not args.skip_metadata_complete:
            with recorder.phase("1j: Metadata completion"):
                from src.metadata_completer import run_phase1j
                articles = run_phase1j(articles, rate_override=args.openalex_rate)

        # Fase 1k: Metadata Gap-Filler (Europe PMC, DOAJ, NLM, langdetect)
        if 1 in args.phases and not args.skip_gap_filler:
            with recorder.phase("1k: Metadata gap-filler"):
                from src.metadata_gap_filler import run_phase1k
                articles = run_phase1k(articles)

        # Fase 1l: Crossref Event Data (social impact)
        if 1 in args.phases and not args.skip_events:
            with recorder.phase("1l: Crossref Event Data"):
                from src.crossref_events_enricher import run_phase1l
                articles = run_phase1l(articles)

        # Fase 2: Analisis Descriptivo
        if 2 in args.phases:
            with recorder.phase("2: Descriptivo", swallow=False):
                from src.descriptive_analysis import run_phase2
                run_phase2(articles)

            # EDA Report
            with recorder.phase("2: EDA report"):
                from src.eda_report import run_eda_report
                run_eda_report(articles)

        # Fase 2b: Analisis de Abstracts
        if 2 in args.phases:
            with recorder.phase("2b: Abstracts", swallow=False):
                from src.abstract_analysis import run_phase2b
                run_phase2b(articles)

            # WordClouds
            with recorder.phase("2b: WordClouds"):
                from src.wordcloud_generator import run_wordclouds
                run_wordclouds(articles, sources=args.wordcloud_sources)

            save_json(articles, ENRICHED_PATH)

        # Fase 2c: BERT/SciBERT Analysis (optional)
        if 2 in args.phases:
            with recorder.phase("2c: BERT/SciBERT"):
                from src.bert_topic_analysis import run_bert_analysis
                bert_kwargs = {"skip": args.skip_bert}
                if args.bert_model:
                    bert_kwargs["model_name"] = args.bert_model
                run_bert_analysis(articles, **bert_kwargs)
                save_json(articles, ENRICHED_PATH)

        # Fase 2d: Evaluacion de Calidad de Abstracts
        if 2 in args.phases and not args.skip_quality:
            with recorder.phase("2d: Calidad de abstracts"):
                from src.abstract_quality_assessment import run_phase2d_quality
                articles, high_quality_articles, quality_stats = run_phase2d_quality(
                    articles,
                    threshold=args.quality_threshold,
                )
                save_json(articles, ENRICHED_PATH)

                # Log resumen de calidad
                logger.info(
                    f"Calidad de abstracts: {quality_stats['above_threshold']}/{quality_stats['total']} "
                    f"superan umbral {args.quality_threshold}"
                )

                # Generar reportes de calidad
                try:
                    from src.quality_report_generator import run_quality_report
                    quality_files = run_quality_report(articles, threshold=args.quality_threshold)
                    logger.info(f"Quality report: {len(quality_files)} files generated")
                except Exception as e:
                    logger.warning(f"Quality report generation failed: {e}")

        # Fase 2e: Descubrimiento Inductivo de Temas (LLM)
        if 2 in args.phases and not args.skip_inductive:
            with recorder.phase("2e: Inductivo (LLM)"):
                from src.inductive_topic_discovery import run_phase2e_inductive
                articles, inductive_results = run_phase2e_inductive(
                    articles,
                    provider=args.inductive_provider,
                    model=args.inductive_model,
                    reasoning_model=args.inductive_reasoning_model,
                )
                save_json(articles, ENRICHED_PATH)

                # Log resumen
                n_themes = len(
                    inductive_results.get('phase1_thematic_mapping', {})
                    .get('synthesis', {})
                    .get('taxonomy', [])
                )
                logger.info(f"Analisis inductivo: {n_themes} temas emergentes descubiertos")

                # Replicabilidad opt-in (gap #2): N replicas con seeds variadas
                if args.replicate_2e and args.replicate_2e > 0:
                    try:
                        from replication import run_replication
                        rep = run_replication(
                            articles,
                            n=args.replicate_2e,
                            seeds=args.replicate_seeds,
                            provider=args.inductive_provider,
                            model=args.inductive_model,
                            reasoning_model=args.inductive_reasoning_model,
                        )
                        s = rep.get("stability_report", {})
                        logger.info(
                            f"Replicabilidad 2e: {args.replicate_2e} replicas, "
                            f"taxonomia Jaccard medio={s.get('avg_taxonomy_overlap', 0)}"
                        )
                    except Exception as e:
                        logger.error(f"Replication (2e) failed: {e}")

        # Fase 2f: Indicadores Bibliometricos Suplementarios
        if 2 in args.phases:
            with recorder.phase("2f: Indicadores suplementarios"):
                from src.supplementary_indicators import run_phase2f
                run_phase2f(articles)

        # Fase 2g: SOTA + Vacios de Conocimiento
        if 2 in args.phases and not args.skip_sota:
            with recorder.phase("2g: SOTA/gaps"):
                from src.sota_gap_analysis import run_phase2g_sota
                sota_results = run_phase2g_sota(
                    articles,
                    provider=args.sota_provider,
                    model=args.sota_model,
                    skip_llm=args.sota_skip_llm,
                )
                logger.info(
                    f"SOTA analysis: {sota_results.get('taxonomy', {}).get('structural', {}).get('count', 0)} structural gaps, "
                    f"{sota_results.get('frontiers_count', 0)} frontiers"
                )

        # Fase 2h: Espectroscopia de Referencias
        if 2 in args.phases and not args.skip_spectroscopy:
            with recorder.phase("2h: Espectroscopia"):
                from src.reference_spectroscopy import run_phase2h
                spectro_results = run_phase2h(articles)
                logger.info(
                    f"Spectroscopy: {spectro_results.get('n_concepts', 0)} concepts, "
                    f"{spectro_results.get('n_refs_analyzed', 0)} refs analyzed"
                )

        # Fase 2i: CiteSpace Analysis Suite
        if 2 in args.phases and not args.skip_citespace:
            with recorder.phase("2i: CiteSpace"):
                from src.citespace_analysis import run_phase2i
                citespace_results = run_phase2i(
                    articles, networks=networks,
                    burst_s=args.citespace_burst_s,
                    burst_gamma=args.citespace_burst_gamma,
                )
                logger.info(
                    f"CiteSpace: {citespace_results.get('n_bursts', 0)} bursts, "
                    f"{citespace_results.get('n_pivot_nodes', 0)} pivot nodes, "
                    f"{citespace_results.get('n_clusters', 0)} labeled clusters"
                )

        # Fase 2j: Indicadores Leiden
        if 2 in args.phases and not args.skip_leiden:
            with recorder.phase("2j: Leiden"):
                from src.leiden_indicators import run_phase2j
                leiden_results = run_phase2j(articles)
                logger.info(
                    f"Leiden: MNCS={leiden_results.get('mncs', {}).get('mean', 0)}, "
                    f"PP(top10%)={leiden_results.get('pp_top10', {}).get('global_pp_top10', 0)}"
                )

        # Fase 3: Analisis de Redes
        if 3 in args.phases:
            with recorder.phase("3: Redes", swallow=False):
                from src.network_analysis import run_phase3
                networks = run_phase3(
                    articles,
                    resolve_ref_labels=not args.skip_ref_resolution,
                    resolve_rate_limit=args.resolve_rate,
                    resolve_batch_size=args.resolve_batch_size,
                    resolve_backoff=args.resolve_backoff,
                )

        # Fase 3b: Analisis Tematico Estrategico (mapa tematico, evolucion, SCP/MCP)
        if 3 in args.phases:
            with recorder.phase("3b: Tematico estrategico"):
                from src.strategic_thematic_analysis import run_phase3b
                run_phase3b(articles, networks=networks)

        # Stratified Analysis (after all global phases 2-3b, before Phase 4)
        if (2 in args.phases or 3 in args.phases) and not args.skip_stratified:
            with recorder.phase("Estratificado"):
                from src.stratified_analysis import run_stratified_analysis
                strat_results = run_stratified_analysis(
                    articles,
                    min_stratum_size=args.min_stratum_size,
                )
                if not strat_results.get("skipped"):
                    logger.info(
                        f"Stratified analysis: {strat_results['strata_count']} strata analyzed"
                    )

        # Fase 4: PDFs + LLM
        if 4 in args.phases:
            with recorder.phase("4: PDFs+LLM", swallow=False):
                from src.pdf_processor import run_phase4a
                from src.llm_analyzer import run_phase4b

                articles = run_phase4a(articles, article_key=args.article_key)
                articles = run_phase4b(
                    articles,
                    article_key=args.article_key,
                    skip_llm=args.skip_llm,
                    max_citations=args.max_citations,
                    provider=args.llm_provider,
                    model=args.llm_model,
                )
                save_json(articles, ENRICHED_PATH)

        # Fase 9: Triangulacion LLM (fase independiente, antes requeria --phases 2 --triangulate)
        if args.triangulate or 9 in args.phases:
            if not args.secondary_provider or not args.secondary_model:
                logger.error(
                    "Triangulacion (--phases 9 / --triangulate) requiere --secondary-provider y --secondary-model"
                )
            else:
                with recorder.phase("9: Triangulacion LLM"):
                    from src.llm_triangulation import run_triangulation

                    # Determinar modelo primario segun fases a triangular
                    tri_phases = args.triangulate_phases
                    primary_provider = args.llm_provider or "deepseek"
                    primary_model = args.llm_model or "deepseek-chat"

                    # Si solo triangulamos 2e, usar provider/model inductivo
                    if tri_phases == ["2e"]:
                        primary_provider = args.inductive_provider or primary_provider
                        primary_model = args.inductive_model or primary_model

                    tri_results = run_triangulation(
                        articles=articles,
                        primary_provider=primary_provider,
                        primary_model=primary_model,
                        secondary_provider=args.secondary_provider,
                        secondary_model=args.secondary_model,
                        phases=tri_phases,
                        article_key=args.article_key,
                        max_citations=args.max_citations,
                    )

                    n_files = len(tri_results.get("report_files", {}))
                    logger.info(f"Triangulation complete: {n_files} report files generated")

        # Validacion de datos antes de exportar (paso interno; tolerante a
        # ausencia de modulo -> se mantiene su semantica lenient original).
        if 5 in args.phases:
            try:
                from src.metadata_completer import validate_export_readiness
                validation = validate_export_readiness(articles)
                if validation["warnings"]:
                    for w in validation["warnings"]:
                        logger.warning(f"Export validation: {w}")
                if validation["info"]:
                    for i in validation["info"]:
                        logger.info(f"Export validation: {i}")
                logger.info(f"Export validation: {validation['summary']}")
            except ImportError:
                pass
            except Exception as e:
                logger.warning(f"Export validation failed: {e}")

        # Fase 5: Exportacion + Visualizaciones Avanzadas
        if 5 in args.phases:
            with recorder.phase("5: Exportacion", swallow=False):
                from src.export_integration import run_phase5
                run_phase5(articles)

            # Si no se ejecuto Fase 3 en esta sesion, reconstruir redes
            # (necesarias para VOSviewer export, advanced viz y static viz)
            if not networks:
                logger.info("Rebuilding networks for Phase 5 outputs...")
                with recorder.phase("5: Rebuild redes"):
                    from src.network_analysis import (
                        build_bibliographic_coupling_network,
                        build_cocitation_network,
                        build_keyword_cooccurrence_network,
                        build_coauthorship_network,
                        build_bibliographic_coupling_by_source,
                        build_cocitation_by_source,
                        detect_communities,
                    )
                    G_coupling = build_bibliographic_coupling_network(articles)
                    detect_communities(G_coupling)
                    G_cocit = build_cocitation_network(articles, min_cocitations=2)
                    detect_communities(G_cocit)
                    G_kw = build_keyword_cooccurrence_network(articles, min_cooccurrence=2)
                    detect_communities(G_kw)
                    networks = {
                        "bibliographic_coupling": G_coupling,
                        "cocitation": G_cocit,
                        "keyword_cooccurrence": G_kw,
                    }
                    # Co-authorship networks
                    for level in ("authors", "institutions", "countries"):
                        G_ca = build_coauthorship_network(articles, level=level)
                        detect_communities(G_ca)
                        networks[f"coauthorship_{level}"] = G_ca
                    # Bibliographic coupling by source levels
                    for level in ("journals", "institutions", "countries"):
                        G_cs = build_bibliographic_coupling_by_source(articles, level=level)
                        if G_cs.number_of_nodes() > 2:
                            detect_communities(G_cs)
                            networks[f"coupling_{level}"] = G_cs
                    # Co-citation by journals
                    G_cocit_j = build_cocitation_by_source(articles, min_cocitations=2)
                    if G_cocit_j.number_of_nodes() > 2:
                        detect_communities(G_cocit_j)
                        networks["cocitation_journals"] = G_cocit_j
                    logger.info(f"Networks rebuilt: {len(networks)} graphs available")

            # Visualizaciones avanzadas Plotly
            with recorder.phase("5: Visualizaciones avanzadas"):
                from src.advanced_visualizations import run_advanced_visualizations
                run_advanced_visualizations(articles, OUTPUT_DIR, networks=networks)

            # Interactive charts (bar, heatmap, sankey, reference graph, RPYS, etc.)
            with recorder.phase("5: Interactive charts"):
                from src.interactive_charts import run_interactive_charts
                run_interactive_charts(articles)

            # VOSviewer native export (.map + .net files)
            with recorder.phase("5: VOSviewer export"):
                from src.vosviewer_export import run_vosviewer_export
                run_vosviewer_export(articles, networks)

            # VOSviewer static high-impact visualizations
            with recorder.phase("5: VOSviewer static"):
                from src.vosviewer_static import run_vosviewer_static
                run_vosviewer_static(articles, networks)

            # Fase 5b: OA Corpus Export
            if not args.skip_oa_export:
                with recorder.phase("5b: OA corpus export"):
                    from src.oa_corpus_export import run_oa_corpus_export
                    oa_result = run_oa_corpus_export(articles)
                    if 'error' not in oa_result:
                        logger.info(
                            f"OA corpus export: {oa_result['total_oa']} articles "
                            f"({oa_result['pct_oa']}% OA), {oa_result['with_pdf']} with PDF"
                        )

            # Fase 5c: Triangulacion Bibliometrico-Altmetrica
            if not args.skip_bib_alt_tri:
                with recorder.phase("5c: Bib-Alt triangulacion"):
                    from src.bibliometric_altmetric_triangulation import run_phase5c
                    tri_results = run_phase5c(articles, networks=networks)
                    if "error" not in tri_results:
                        logger.info(
                            f"Bib-Alt Triangulation: {tri_results.get('n_clusters', 0)} clusters, "
                            f"{tri_results.get('n_charts', 0)} charts"
                        )

        # Fase 6: Impact Evolution Analysis
        if 6 in args.phases:
            with recorder.phase("6: Impacto evolucion"):
                from src.impact_evolution_analysis import run_phase6
                phase6_results = run_phase6(articles)
                logger.info(
                    f"Phase 6: {phase6_results.get('analyses_completed', 0)}/8 analyses, "
                    f"{phase6_results.get('charts_saved', 0)} charts"
                )

        # Fase 6b: Bootstrap CIs sobre indicadores cabecera (reproducibilidad).
        # Se ejecuta junto con Fase 6 porque comparte fuente (OpenAlex cache + enriched);
        # idempotente, sin coste LLM. Persiste output/reproducibility/bootstrap_ci.{json,md}
        # que Phase 8 puede ingerir para reportar cifras con IC95.
        if 6 in args.phases and not args.skip_bootstrap_ci:
            with recorder.phase("6b: Bootstrap CIs"):
                from src.bootstrap_ci_phase import run_phase6b
                bootstrap_results = run_phase6b(
                    articles,
                    B=args.bootstrap_B,
                    seed=args.bootstrap_seed,
                )
                _mcp = bootstrap_results.get("mcp_rate", {})
                _fwci = bootstrap_results.get("fwci", {}).get("FWCI_mean", {})
                logger.info(
                    f"Phase 6b: bootstrap done (MCP={_mcp.get('point', 0)*100:.2f}%, "
                    f"FWCI mean={_fwci.get('point', float('nan')):.3f})"
                )

        # Fase 7a: LLM Population/Sample Extraction
        if 7 in args.phases and not args.skip_population_extract:
            with recorder.phase("7a: Poblacion (extract LLM)"):
                from src.population_sample_extractor import run_phase7a_population_extract
                articles, pop_results = run_phase7a_population_extract(
                    articles,
                    provider=args.population_provider,
                    model=args.population_model,
                )
                save_json(articles, ENRICHED_PATH)
                logger.info(
                    f"Phase 7a: {pop_results.get('n_extracted', 0)} extracted "
                    f"({pop_results.get('n_cached', 0)} cached)"
                )

        # Fase 7: Population & Study Focus Analysis
        if 7 in args.phases:
            with recorder.phase("7: Poblacion"):
                from src.population_analysis import run_phase7
                phase7_results = run_phase7(articles)
                save_json(articles, ENRICHED_PATH)
                logger.info(
                    f"Phase 7: {phase7_results.get('analyses_completed', 0)} analyses, "
                    f"{phase7_results.get('charts_saved', 0)} charts"
                )

        # Fase 10: Research Dynamics Manifold (RDM)
        # Se ejecuta ANTES de Phase 8 para que el Knowledge Map incluya los findings RDM
        if 10 in args.phases:
            with recorder.phase("10: RDM"):
                from src.rdm_analysis import run_phase10_rdm

                # Rebuild networks if not available from Phase 3
                if not networks:
                    logger.info("Rebuilding networks for Phase 10 (RDM)...")
                    try:
                        from src.network_analysis import (
                            build_bibliographic_coupling_network,
                            detect_communities,
                            compute_network_metrics,
                        )
                        G_coupling = build_bibliographic_coupling_network(articles)
                        detect_communities(G_coupling)
                        compute_network_metrics(G_coupling)
                        networks = {"bibliographic_coupling": G_coupling}
                    except Exception as net_e:
                        logger.warning(f"Network rebuild failed; RDM will use neutral S axis: {net_e}")

                rdm_results = run_phase10_rdm(articles, networks=networks)
                logger.info(
                    f"Phase 10: RDM — {rdm_results.get('n_articles', 0)} articles, "
                    f"{rdm_results.get('n_archetypes', 0)} archetypes, "
                    f"{rdm_results.get('charts_saved', 0)} charts"
                )

        # Fase 8: Knowledge Map (se ejecuta al final para recoger findings de TODAS las fases)
        if 8 in args.phases and not args.skip_knowledge_map:
            with recorder.phase("8: Knowledge Map"):
                from src.knowledge_map import run_knowledge_map

                # Pesos del impact score (gap #3): 'sig,rec,tri' -> dict
                impact_weights = None
                if args.kmap_impact_weights:
                    try:
                        parts = [float(x) for x in args.kmap_impact_weights.split(",")]
                        if len(parts) == 3:
                            impact_weights = {
                                "significance": parts[0],
                                "recency": parts[1],
                                "triangulation": parts[2],
                            }
                        else:
                            logger.warning(
                                "--kmap-impact-weights requiere 3 valores 'sig,rec,tri'; "
                                "usando defaults"
                            )
                    except ValueError:
                        logger.warning(
                            "--kmap-impact-weights invalido; usando defaults"
                        )

                kmap_results = run_knowledge_map(
                    articles,
                    provider=args.kmap_provider,
                    model=args.kmap_model,
                    skip_llm=args.kmap_skip_llm,
                    top_n=args.kmap_top_n,
                    enhanced_results=args.kmap_enhanced,
                    bib_path=args.kmap_bib_path,
                    language=args.kmap_language,
                    target_length=args.kmap_target_length,
                    impact_weights=impact_weights,
                )
                n_findings = kmap_results.get("layer_a", {}).get("stats", {}).get("total_findings", 0)
                n_tri = kmap_results.get("layer_a", {}).get("stats", {}).get("triangulated_findings", 0)
                logger.info(
                    f"Phase 8: Knowledge Map — {n_findings} findings, "
                    f"{n_tri} triangulated, LLM={'yes' if not args.kmap_skip_llm else 'no'}"
                )

        # Guardar estado final
        save_json(articles, ENRICHED_PATH)
        logger.info("=" * 60)
        logger.info("Pipeline completado.")
        logger.info("=" * 60)
    finally:
        # Procedencia: se escribe SIEMPRE (exito, fase fallida o crash/guard).
        recorder.finalize(articles, csv_path)


if __name__ == "__main__":
    main()

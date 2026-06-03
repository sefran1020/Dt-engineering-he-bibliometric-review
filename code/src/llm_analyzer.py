"""Fase 4b: Clasificacion de citas con LLM (proveedor-agnostico).

Mejoras aplicadas (mejorasTriangulacion):
- Mejora 2: CitationExperimentConfig para control experimental
- Mejora 3: Prompts y schemas externos versionados via PromptLoader
- Mejora 4: Validacion estructural con JSON Schema (granular error types)
- Mejora 9: Validacion endurecida de salida (confidence range, reasoning)
- Mejora 10: Decision provenance enriquecida
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_RATE_LIMIT,
    LLM_CACHE_DIR, CITATION_TYPES, CITATION_PURPOSES,
    ENRICHED_PATH, OUTPUT_DIR, BASE_DIR,
)
from src.utils import RateLimiter, DiskCache, save_json

logger = logging.getLogger("bibliometrico.llm")

# Directorio de logs para trazabilidad
LLM_LOGS_DIR = Path(OUTPUT_DIR) / "llm_analysis" / "logs"

# Directorio de prompts para citation classification
CITATION_PROMPTS_DIR = Path(BASE_DIR) / "prompts" / "citation"


class LLMAnalyzer:
    """Clasificador de citas usando LLM (proveedor-agnostico).

    Supports two initialization modes:
    - Legacy: provider, model, cache_prefix kwargs (backward compatible)
    - Config: CitationExperimentConfig for full experimental control
    """

    def __init__(
        self,
        provider: str = None,
        model: str = None,
        cache_prefix: str = "",
        config: Optional["CitationExperimentConfig"] = None,
    ):
        # Config mode vs legacy mode
        if config is not None:
            self._config = config
            self.provider = config.provider
            self.model = config.model
            self.cache_prefix = config.cache_namespace
            self._temperature = config.temperature
            self._max_tokens = config.max_tokens
            self._retry_on_parse_error = config.retry_on_parse_error
        else:
            self._config = None
            self.provider = provider or "deepseek"
            self.model = model or DEEPSEEK_MODEL
            self.cache_prefix = cache_prefix
            self._temperature = LLM_TEMPERATURE
            self._max_tokens = LLM_MAX_TOKENS
            self._retry_on_parse_error = True

        self.cache = DiskCache(LLM_CACHE_DIR)
        self.rate_limiter = RateLimiter(LLM_RATE_LIMIT)
        self.llm = None
        self._init_client()

        # PromptLoader (external versioned prompts)
        self._prompt_loader = None
        self._schema = None
        self._init_prompts()

        # Trazabilidad
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.prompt_hash = self._compute_prompt_hash()
        self.schema_hash = self._compute_schema_hash()
        self.trace_log = {
            'session_id': self.session_id,
            'started_at': datetime.now().isoformat(),
            'config': self._build_trace_config(),
            'operations': [],
        }
        # Contadores acumulativos
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_tokens = 0
        self._n_api_calls = 0
        self._n_cache_hits = 0
        # Error counters (Mejora 4: granular error classification)
        self._error_counts = {
            "schema_error": 0,
            "enum_violation": 0,
            "missing_field": 0,
            "range_error": 0,
            "json_parse_error": 0,
            "retry_success": 0,
            "retry_failure": 0,
        }

    def _build_trace_config(self) -> dict:
        """Build trace log config section."""
        base = {
            'provider': self.provider,
            'model': self.model,
            'cache_prefix': self.cache_prefix,
            'prompt_hash': self.prompt_hash,
            'schema_hash': self.schema_hash,
            'temperature': self._temperature,
            'max_tokens': self._max_tokens,
        }
        if self._config is not None:
            base['experiment_config'] = self._config.to_dict()
        return base

    def _init_prompts(self):
        """Initialize PromptLoader and JSON schema for citation classification."""
        try:
            from src.inductive.prompts import PromptLoader
            version = self._config.prompt_version if self._config else "v1"
            self._prompt_loader = PromptLoader(CITATION_PROMPTS_DIR, version=version)

            # Load JSON Schema for output validation
            schema_name = "classify_output"
            self._schema = self._prompt_loader.load_schema(schema_name)
            if self._schema:
                logger.debug("Loaded citation classification schema: %s", schema_name)
            else:
                logger.debug("No schema found, falling back to inline validation")
        except ImportError:
            logger.debug("PromptLoader not available, using inline prompts")
        except Exception as e:
            logger.debug("PromptLoader init failed: %s, using inline prompts", e)

    def _compute_prompt_hash(self) -> str:
        """SHA-256 truncado del template de prompt para versionado."""
        if self._prompt_loader:
            return self._prompt_loader.prompt_hash("classify")
        # Fallback: hash of inline prompt
        template = self._build_citation_prompt_inline("{{CONTEXT}}", "{{TITLE}}")
        return hashlib.sha256(template.encode()).hexdigest()[:12]

    def _compute_schema_hash(self) -> str:
        """SHA-256 truncado del JSON Schema."""
        if self._prompt_loader:
            return self._prompt_loader.schema_hash("classify_output")
        return "inline"

    def _log_operation(self, operation: str, details: dict):
        """Registrar operacion para trazabilidad."""
        self.trace_log['operations'].append({
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'details': details,
        })

    def save_trace_log(self):
        """Guardar log de trazabilidad a disco."""
        LLM_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.trace_log['completed_at'] = datetime.now().isoformat()
        self.trace_log['summary'] = {
            'n_api_calls': self._n_api_calls,
            'n_cache_hits': self._n_cache_hits,
            'total_prompt_tokens': self._total_prompt_tokens,
            'total_completion_tokens': self._total_completion_tokens,
            'total_tokens': self._total_tokens,
            'error_counts': self._error_counts,
        }
        log_path = LLM_LOGS_DIR / f"trace_{self.session_id}.json"
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.trace_log, f, indent=2, ensure_ascii=False)
        logger.info(f"  Trace log saved: {log_path}")

    def get_session_summary(self) -> dict:
        """Resumen de sesion para reportes de provenance."""
        return {
            'session_id': self.session_id,
            'provider': self.provider,
            'model': self.model,
            'prompt_hash': self.prompt_hash,
            'schema_hash': self.schema_hash,
            'temperature': self._temperature,
            'max_tokens': self._max_tokens,
            'n_api_calls': self._n_api_calls,
            'n_cache_hits': self._n_cache_hits,
            'total_tokens': self._total_tokens,
            'n_operations': len(self.trace_log['operations']),
            'error_counts': self._error_counts,
        }

    def _init_client(self):
        """Inicializa cliente LLM (proveedor-agnostico con preferencia por DeepSeek)."""
        try:
            from src.llm_client import LLMClient
            self.llm = LLMClient(provider=self.provider)
            if self.llm.client:
                logger.info(f"LLM client initialized (provider={self.provider})")
            else:
                logger.warning("LLM client not available; skipping LLM analysis")
        except Exception as e:
            logger.error(f"LLM client initialization failed: {e}")

    def _build_citation_prompt(self, context: str, article_title: str) -> str:
        """Construye prompt para clasificacion de cita.

        Uses external versioned prompt if available, falls back to inline.
        """
        types_list = ", ".join(f'"{t}"' for t in CITATION_TYPES)
        purposes_list = ", ".join(f'"{p}"' for p in CITATION_PURPOSES)

        if self._prompt_loader:
            try:
                return self._prompt_loader.load_prompt("classify", {
                    "article_title": article_title,
                    "context": context,
                    "types_list": types_list,
                    "purposes_list": purposes_list,
                })
            except FileNotFoundError:
                logger.debug("External prompt not found, using inline")

        return self._build_citation_prompt_inline(context, article_title)

    def _build_citation_prompt_inline(self, context: str, article_title: str) -> str:
        """Inline fallback prompt (original implementation)."""
        types_list = ", ".join(f'"{t}"' for t in CITATION_TYPES)
        purposes_list = ", ".join(f'"{p}"' for p in CITATION_PURPOSES)
        return f"""Analyze the following citation context from a scientific article.

Article title: {article_title}

Citation context (the citation marker is in the center):
\"\"\"{context}\"\"\"

Classify this citation along two dimensions.

1. Citation Type — choose EXACTLY ONE from this CLOSED SET: [{types_list}]
   - "organic": The citation is integral to the argument, the work is discussed substantively
   - "perfunctory": The citation is a brief mention, not elaborated upon
   - "negative": The cited work is criticized or contradicted
   - "neutral": General reference without clear positive/negative tone

2. Citation Purpose — choose EXACTLY ONE from this CLOSED SET: [{purposes_list}]
   - "methodology": Cited for methods, algorithms, or techniques used
   - "theoretical_basis": Cited as theoretical foundation or framework
   - "comparison": Cited for comparing results or approaches
   - "data_source": Cited as source of datasets or benchmarks
   - "context": Cited to provide background or general context
   - "gap_identification": Cited to identify research gaps
   - "tool_usage": Cited as a tool or software used

CRITICAL CONSTRAINTS — VIOLATION INVALIDATES THE ENTIRE OUTPUT:
- The "type" value MUST be one of: [{types_list}]. Any other value is INVALID.
- The "purpose" value MUST be one of: [{purposes_list}]. Any other value is INVALID.
- Do NOT invent, combine, paraphrase, or abbreviate category names.
- "confidence" MUST be a number between 0.0 and 1.0.

Respond ONLY with valid JSON (no markdown, no explanation outside the JSON):
{{"type": "...", "purpose": "...", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""

    def _build_retry_prompt(self, context: str) -> str:
        """Build retry prompt from external template or inline fallback."""
        types_list = ", ".join(f'"{t}"' for t in CITATION_TYPES)
        purposes_list = ", ".join(f'"{p}"' for p in CITATION_PURPOSES)

        if self._prompt_loader:
            try:
                return self._prompt_loader.load_prompt("classify_retry", {
                    "context_short": context[:300],
                    "types_list": types_list,
                    "purposes_list": purposes_list,
                })
            except FileNotFoundError:
                pass

        return (
            f"Classify this scientific citation context.\n"
            f"Context: \"{context[:300]}\"\n"
            f"CLOSED SET for type (use EXACTLY one): [{types_list}]\n"
            f"CLOSED SET for purpose (use EXACTLY one): [{purposes_list}]\n"
            f"Reply ONLY: {{\"type\": \"...\", \"purpose\": \"...\", \"confidence\": 0.8}}"
        )

    def _read_cache(self, cache_key: str) -> Optional[dict]:
        """Lee cache con soporte backward-compatible para formato envelope."""
        cached = self.cache.get(cache_key)
        if cached is None:
            return None
        # Formato envelope: {"_meta": {...}, "result": {...}}
        if isinstance(cached, dict) and "_meta" in cached and "result" in cached:
            return cached["result"]
        # Formato legacy: resultado directo
        return cached

    def _write_cache(self, cache_key: str, result: dict, response_meta: dict = None):
        """Escribe cache con formato envelope incluyendo metadata."""
        envelope = {
            "_meta": {
                "session_id": self.session_id,
                "provider": self.provider,
                "model": self.model,
                "prompt_hash": self.prompt_hash,
                "schema_hash": self.schema_hash,
                "cached_at": datetime.now().isoformat(),
                **(response_meta or {}),
            },
            "result": result,
        }
        self.cache.set(cache_key, envelope)

    def _validate_result(self, result: dict, cache_key: str) -> dict:
        """Validate classification result with JSON Schema and business rules.

        Mejora 4: Granular error classification.
        Mejora 9: Hardened output validation.

        Returns:
            Validated (possibly corrected) result dict.
        """
        validation_flags = []

        # --- JSON Schema validation (if available) ---
        if self._schema:
            try:
                import jsonschema
                jsonschema.validate(result, self._schema)
            except ImportError:
                pass  # jsonschema not installed, fall through to manual validation
            except jsonschema.ValidationError as e:
                # Classify the error type
                error_type = "schema_error"
                if "is not one of" in str(e.message) or "is not valid under any of" in str(e.message):
                    error_type = "enum_violation"
                elif "is a required property" in str(e.message):
                    error_type = "missing_field"
                elif "is less than" in str(e.message) or "is greater than" in str(e.message):
                    error_type = "range_error"

                self._error_counts[error_type] = self._error_counts.get(error_type, 0) + 1
                self._log_operation(error_type, {
                    "cache_key": cache_key,
                    "message": str(e.message)[:200],
                    "path": list(e.path) if e.path else [],
                })
                validation_flags.append(error_type)

        # --- Manual enum validation (always runs as safety net) ---
        raw_type = result.get("type")
        raw_purpose = result.get("purpose")

        if raw_type not in CITATION_TYPES:
            logger.warning(f"Hallucinated type '{raw_type}' -> defaulting to 'neutral'")
            self._error_counts["enum_violation"] += 1
            self._log_operation("hallucinated_value", {
                "field": "type", "value": raw_type, "cache_key": cache_key
            })
            result["type"] = "neutral"
            validation_flags.append("enum_violation:type")

        if raw_purpose not in CITATION_PURPOSES:
            logger.warning(f"Hallucinated purpose '{raw_purpose}' -> defaulting to 'context'")
            self._error_counts["enum_violation"] += 1
            self._log_operation("hallucinated_value", {
                "field": "purpose", "value": raw_purpose, "cache_key": cache_key
            })
            result["purpose"] = "context"
            validation_flags.append("enum_violation:purpose")

        # --- Confidence range validation (Mejora 9) ---
        confidence = result.get("confidence")
        if confidence is not None:
            try:
                confidence = float(confidence)
                if confidence < 0.0 or confidence > 1.0:
                    self._error_counts["range_error"] += 1
                    self._log_operation("range_error", {
                        "field": "confidence", "value": confidence, "cache_key": cache_key
                    })
                    result["confidence"] = max(0.0, min(1.0, confidence))
                    validation_flags.append("range_error:confidence")
                else:
                    result["confidence"] = confidence
            except (TypeError, ValueError):
                self._error_counts["range_error"] += 1
                result["confidence"] = 0.5
                validation_flags.append("range_error:confidence_parse")

        # --- Reasoning validation (Mejora 9) ---
        reasoning = result.get("reasoning", "")
        if isinstance(reasoning, str) and len(reasoning) > 500:
            result["reasoning"] = reasoning[:500]
            validation_flags.append("reasoning_truncated")

        # Flag: high confidence with empty reasoning
        if result.get("confidence", 0) > 0.9 and not result.get("reasoning", "").strip():
            validation_flags.append("high_confidence_no_reasoning")

        # Attach validation flags to result
        if validation_flags:
            result["_validation_flags"] = validation_flags

        return result

    def classify_citation(
        self, context: str, article_title: str, cache_key: str
    ) -> Optional[dict]:
        """Clasifica una cita individual."""
        # Check cache
        cached = self._read_cache(cache_key)
        if cached is not None:
            self._n_cache_hits += 1
            self._log_operation("cache_hit", {"cache_key": cache_key})
            return cached

        if not self.llm or not self.llm.client:
            return None

        self.rate_limiter.wait()

        prompt = self._build_citation_prompt(context, article_title)

        try:
            response = self.llm.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a bibliometrics expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )

            content = response.content.strip() if response else ""
            response_meta = response.to_metadata_dict() if response else {}

            # Actualizar contadores
            self._n_api_calls += 1
            if response:
                self._total_prompt_tokens += response.prompt_tokens
                self._total_completion_tokens += response.completion_tokens
                self._total_tokens += response.total_tokens

            self._log_operation("api_call", {
                "cache_key": cache_key,
                "model": response_meta.get("model", ""),
                "latency_ms": response_meta.get("latency_ms", 0),
                "total_tokens": response_meta.get("total_tokens", 0),
                "finish_reason": response_meta.get("finish_reason", ""),
            })

            # Intentar parsear JSON
            # Limpiar posibles markdown code blocks
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            result = json.loads(content)

            # Validate with schema + business rules
            result = self._validate_result(result, cache_key)

            self._write_cache(cache_key, result, response_meta)
            return result

        except json.JSONDecodeError as e:
            logger.warning(f"Invalid JSON from LLM: {e}")
            self._error_counts["json_parse_error"] += 1
            self._log_operation("json_parse_error", {"cache_key": cache_key, "error": str(e)})
            # Reintento con formato mas estricto
            if self._retry_on_parse_error:
                return self._retry_classification(context, article_title, cache_key)
            return None
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            self._log_operation("api_error", {"cache_key": cache_key, "error": str(e)})
            return None

    def _retry_classification(
        self, context: str, article_title: str, cache_key: str
    ) -> Optional[dict]:
        """Reintento de clasificacion con prompt mas estricto."""
        if not self.llm or not self.llm.client:
            return None

        self.rate_limiter.wait()

        try:
            retry_prompt = self._build_retry_prompt(context)

            response = self.llm.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Respond with ONLY a JSON object, no other text."},
                    {"role": "user", "content": retry_prompt},
                ],
                max_tokens=200,
                temperature=0.0,
            )

            content = response.content.strip() if response else ""
            response_meta = response.to_metadata_dict() if response else {}

            # Actualizar contadores
            self._n_api_calls += 1
            if response:
                self._total_prompt_tokens += response.prompt_tokens
                self._total_completion_tokens += response.completion_tokens
                self._total_tokens += response.total_tokens

            self._log_operation("retry_api_call", {
                "cache_key": cache_key,
                "model": response_meta.get("model", ""),
                "latency_ms": response_meta.get("latency_ms", 0),
                "total_tokens": response_meta.get("total_tokens", 0),
            })

            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3]

            result = json.loads(content)

            # Validate retry result too
            result = self._validate_result(result, cache_key)

            self._error_counts["retry_success"] += 1
            self._log_operation("retry_success", {"cache_key": cache_key})
            self._write_cache(cache_key, result, response_meta)
            return result
        except Exception as e:
            logger.error(f"Retry failed: {e}")
            self._error_counts["retry_failure"] += 1
            self._log_operation("retry_failed", {"cache_key": cache_key, "error": str(e)})
            return None

    def analyze_article_citations(self, article: dict, max_citations: int = 30) -> list[dict]:
        """Analiza todas las citas de un articulo."""
        key = article["key"]
        title = article.get("title", "")
        contexts = article.get("citation_contexts", [])

        if not contexts:
            logger.info(f"[{key}] No citation contexts to classify")
            return []

        # Limitar para control de costos
        if self._config:
            max_citations = self._config.max_citations_per_article
        contexts = contexts[:max_citations]

        classifications = []
        for i, ctx in enumerate(contexts):
            cache_key = f"{self.cache_prefix}{key}_citation_{i}" if self.cache_prefix else f"{key}_citation_{i}"
            result = self.classify_citation(ctx["context"], title, cache_key)
            if result:
                result["ref_markers"] = ctx.get("ref_markers", [])
                result["citation_type_in_text"] = ctx.get("type", "")
                classifications.append(result)

        logger.info(f"[{key}] Classified {len(classifications)}/{len(contexts)} citations")
        return classifications


def run_phase4b(
    articles: list[dict],
    article_key: str = None,
    skip_llm: bool = False,
    max_citations: int = 30,
    provider: str = None,
    model: str = None,
    config: Optional["CitationExperimentConfig"] = None,
) -> list[dict]:
    """Ejecuta Fase 4b: clasificacion LLM de citas.

    Supports both legacy kwargs and new CitationExperimentConfig.
    """
    logger.info("=== FASE 4b: Clasificacion LLM de citas ===")

    if skip_llm:
        logger.info("LLM analysis skipped (--skip-llm)")
        return articles

    if config is not None:
        analyzer = LLMAnalyzer(config=config)
    else:
        analyzer = LLMAnalyzer(provider=provider, model=model)

    if not analyzer.llm or not analyzer.llm.client:
        logger.warning("LLM client not available, skipping classification")
        return articles

    if article_key:
        targets = [a for a in articles if a["key"] == article_key]
    else:
        targets = [a for a in articles if a.get("citation_contexts")]

    for article in tqdm(targets, desc="LLM classification"):
        classifications = analyzer.analyze_article_citations(
            article, max_citations=max_citations
        )
        article["llm_classifications"] = classifications

    # Guardar trace log
    analyzer.save_trace_log()

    # Export CSV if citation.csv_export is available
    try:
        from src.citation.csv_export import export_classifications_csv
        csv_dir = Path(OUTPUT_DIR) / "llm_analysis" / "csv"
        export_classifications_csv(
            csv_dir=csv_dir,
            session_id=analyzer.session_id,
            articles=targets,
            model=analyzer.model,
            provider=analyzer.provider,
        )
    except ImportError:
        pass

    # Guardar checkpoint
    save_json(articles, ENRICHED_PATH)
    logger.info("Fase 4b completada.")
    return articles

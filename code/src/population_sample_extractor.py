"""Phase 7a: LLM-based Population & Sample Data Extraction.

Extracts structured population/sample metadata from article abstracts using LLM,
including: population type, sample size, country, discipline, age range,
research context, study duration, and empirical/theoretical classification.

Follows the provider-agnostic pattern from inductive_topic_discovery.py.
Uses per-article DiskCache from src/utils.py for incremental processing.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("bibliometrico.population_sample")

from config import POPULATION_SAMPLE_DIR, POPULATION_SAMPLE_CACHE_DIR
from src.utils import DiskCache, RateLimiter, save_json

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOKENS_CONTEXTO_EFECTIVO = 40000
TOKENS_RESPUESTA_MAX_BASE = 4000
TOKENS_PER_ARTICLE_RESPONSE = 700  # ~330 tokens output per article + margin (includes research_focus, research_focus_category, tools_or_interventions, extended fields, _evidence)
TOKENS_PROMPT_OVERHEAD = 2800
TEMPERATURA = 0.1

# Acronyms to preserve during Title Case normalization
_PRESERVE_ACRONYMS = {
    "AI", "ML", "STEM", "ESD", "CT", "NLP", "LLM", "GPT", "EFL", "ESL",
    "MOOC", "ICT", "PBL", "AR", "VR", "XR", "IoT", "HE", "K-12", "TPACK",
    "STEAM", "SRL", "CBL", "CLIL", "EMI", "SDG", "GAI", "GenAI", "DALL-E",
    "PhD", "MBA", "RCT", "ANOVA", "GPA", "SPSS", "ITS", "CAI", "OER",
}

# System message for LLM
_SYSTEM_MESSAGE = (
    "You are an expert research methodology analyst. Extract structured population, "
    "sample, and study focus data from academic article abstracts. Respond ONLY with "
    "valid JSON. Extract ONLY what is explicitly stated. Use null for unavailable information. "
    "Include an _evidence object with verbatim quotes from the abstract supporting each extraction."
)


def _load_domain_context() -> dict:
    """Carga el contexto de dominio desde la propuesta de revision v2.

    Fuente UNICA de verdad: ``src.review_protocol`` (lee
    ``archivosIniciales/propuestaRevision.txt`` en formato v2). Nada
    hardcodeado y agnostico del dominio/framework. Mantiene la forma del
    dict que consumen los prompts de Fase 7a: ``has_context``,
    ``pico_text``, ``pico_components`` (P/I/C/O), ``research_question``,
    ``domain_summary``, ``few_shot_examples``, ``context_hash``.

    El ``context_hash`` deriva del texto completo del protocolo: si la
    propuesta cambia, la clave de cache por-articulo cambia y NO se
    reutilizan extracciones de otra revision (aislamiento entre revisiones).
    """
    from src.review_protocol import load_protocol

    proto = load_protocol()
    if not proto.available:
        return {"has_context": False}

    pico_text = proto.as_legacy_pico_text()
    research_question = proto.research_question
    has_context = bool(pico_text or research_question)
    if not has_context:
        return {"has_context": False}

    context_hash = proto.context_hash() or hashlib.md5(
        (pico_text + research_question).encode("utf-8", "replace")
    ).hexdigest()[:8]

    return {
        "has_context": True,
        "pico_text": pico_text,
        "pico_components": proto.pico_components(),
        "research_question": research_question,
        "domain_summary": proto.domain_summary(),
        "few_shot_examples": proto.few_shot_examples(max_n=3),
        "context_hash": context_hash,
        # Dimensiones extendidas opcionales EN ALCANCE (agnostico, fuente
        # unica: review_protocol). Para un protocolo que no las trata el
        # set es vacio -> no se piden al LLM (no se fabrican fuera de tema).
        "optional_dimensions": sorted(proto.optional_dimensions()),
        # Etiquetas de foco SUGERIDAS derivadas del OUTCOME del protocolo
        # (misma fuente unica). Reemplazan ejemplos de dominio hardcodeados
        # en el prompt -> research_focus_category no se sesga fuera de tema.
        "focus_label_hints": [lbl for lbl, _ in proto.outcome_items()],
    }


def _normalize_text_for_matching(text: str) -> str:
    """Normalize text for fuzzy matching: lowercase, strip punctuation, collapse whitespace."""
    import re as _re
    text = text.lower()
    text = _re.sub(r'[^\w\s]', ' ', text)
    text = _re.sub(r'\s+', ' ', text)
    return text.strip()


def _find_quote_in_text(quote: str, text: str, threshold: float = 0.75) -> tuple[bool, float, str]:
    """Verify if a quote exists in the original text via sliding-window + n-gram fuzzy matching.

    Returns:
        (found, similarity_score, confidence_level)
        Confidence levels:
            - verified_exact: score >= 0.90
            - verified_approximate: score >= 0.75
            - warning_paraphrase: score >= 0.60
            - hallucination_flag: score < 0.60
    """
    if not quote or not text:
        return False, 0.0, 'hallucination_flag'

    quote_norm = _normalize_text_for_matching(quote)
    text_norm = _normalize_text_for_matching(text)

    # Exact substring match
    if quote_norm in text_norm:
        return True, 1.0, 'verified_exact'

    # Short quotes: only exact match
    quote_words = quote_norm.split()
    if len(quote_words) < 3:
        return quote_norm in text_norm, 1.0 if quote_norm in text_norm else 0.0, \
            'verified_exact' if quote_norm in text_norm else 'hallucination_flag'

    # Sliding window matching
    text_words = text_norm.split()
    window_size = len(quote_words)
    best_score = 0.0

    for i in range(max(1, len(text_words) - window_size + 1)):
        window = text_words[i:i + window_size]
        matches = sum(1 for qw, tw in zip(quote_words, window) if qw == tw)
        score = matches / len(quote_words)
        best_score = max(best_score, score)

    # N-gram fallback if window wasn't sufficient
    if best_score < threshold:
        for n in range(min(6, len(quote_words)), 3, -1):
            for i in range(len(quote_words) - n + 1):
                ngram = ' '.join(quote_words[i:i + n])
                if ngram in text_norm:
                    best_score = max(best_score, n / len(quote_words))
                    break

    # Classify confidence level
    if best_score >= 0.90:
        confidence = 'verified_exact'
    elif best_score >= 0.75:
        confidence = 'verified_approximate'
    elif best_score >= 0.60:
        confidence = 'warning_paraphrase'
    else:
        confidence = 'hallucination_flag'

    return best_score >= threshold, best_score, confidence


# ---------------------------------------------------------------------------
# PopulationSampleExtractor
# ---------------------------------------------------------------------------

class PopulationSampleExtractor:
    """Extracts population/sample data from article abstracts using LLM."""

    def __init__(
        self,
        articles: list[dict],
        provider: str = "auto",
        model: str = None,
        batch_size: int = None,
        use_cache: bool = True,
        min_abstract_length: int = 50,
    ):
        POPULATION_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        POPULATION_SAMPLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        self.articles = articles
        self.min_abstract_length = min_abstract_length
        self.use_cache = use_cache
        self.cache = DiskCache(POPULATION_SAMPLE_CACHE_DIR)
        self.rate_limiter = RateLimiter(3)  # 3 req/s

        # Filter extractable articles
        self.extractable = self._filter_extractable_articles()

        # Configure LLM provider
        self.provider = None
        self.model = None
        self.base_url = None
        self.api_key_var = None
        self.client = None
        self._sdk = "openai"
        self._configure_provider(provider, model)

        # Tokenizer
        self.tokenizer = self._init_tokenizer()

        # Domain context from archivosIniciales/
        self.domain_context = _load_domain_context()
        if self.domain_context.get("has_context"):
            n_fs = len(self.domain_context.get("few_shot_examples", []))
            ctx_hash = self.domain_context.get("context_hash", "N/A")
            logger.info(
                f"  Domain context loaded: PICO={'yes' if self.domain_context.get('pico_text') else 'no'}, "
                f"few-shot={n_fs}, hash={ctx_hash}"
            )
        else:
            logger.info("  Domain context: not available (generic mode)")

        # Batch size
        self.batch_size = batch_size or self._calculate_batch_size()

        # Session tracking
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trace_log: dict[str, Any] = {
            "session_id": self.session_id,
            "started_at": datetime.now().isoformat(),
            "config": {
                "total_articles": len(articles),
                "extractable_articles": len(self.extractable),
                "min_abstract_length": min_abstract_length,
                "batch_size": self.batch_size,
                "provider": self.provider,
                "model": self.model,
                "use_cache": use_cache,
            },
            "operations": [],
        }

        # Stats
        self.stats = Counter()

        logger.info("=" * 60)
        logger.info("POPULATION SAMPLE EXTRACTOR v2.0 (domain-agnostic)")
        logger.info("=" * 60)
        logger.info(f"  Total articles: {len(articles)}")
        logger.info(f"  Extractable (abstract >= {min_abstract_length} chars): {len(self.extractable)}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Provider: {self.provider} ({self.model})")
        logger.info(f"  Session: {self.session_id}")

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _filter_extractable_articles(self) -> list[dict]:
        """Filter articles with abstracts long enough for extraction."""
        extractable = []
        for art in self.articles:
            abstract = art.get("abstract", "") or art.get("abstract_raw", "")
            if not abstract or not isinstance(abstract, str):
                continue
            abstract = abstract.strip()
            if abstract.lower() == "nan" or len(abstract) < self.min_abstract_length:
                continue
            extractable.append(art)
        logger.info(f"  Filtered: {len(extractable)}/{len(self.articles)} extractable")
        return extractable

    # ------------------------------------------------------------------
    # System message (domain-aware)
    # ------------------------------------------------------------------

    def _get_system_message(self) -> str:
        """Return system message, enriched with domain context if available.

        Derives the domain description from propuestaRevision.txt — nothing hardcoded.
        """
        if not self.domain_context.get("has_context"):
            return _SYSTEM_MESSAGE
        # Build domain hint from research question or domain summary
        rq = self.domain_context.get("research_question", "")
        summary = self.domain_context.get("domain_summary", "")
        domain_hint = rq or summary
        if domain_hint:
            return f"{_SYSTEM_MESSAGE} This corpus focuses on: {domain_hint}"
        return _SYSTEM_MESSAGE

    # ------------------------------------------------------------------
    # Provider configuration (same pattern as inductive_topic_discovery.py)
    # ------------------------------------------------------------------

    def _configure_provider(self, provider: str, model: str = None):
        """Configure LLM provider with auto-detection."""
        if provider == "auto" or provider is None:
            if os.getenv("DEEPSEEK_API_KEY"):
                provider = "deepseek"
            elif os.getenv("OPENROUTER_API_KEY"):
                provider = "openrouter"
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            elif os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY"):
                provider = "qwen"
            elif os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST"):
                provider = "ollama"
            else:
                raise ValueError(
                    "No API key found. Set one of: DEEPSEEK_API_KEY, OPENROUTER_API_KEY, "
                    "OPENAI_API_KEY, ANTHROPIC_API_KEY, DASHSCOPE_API_KEY, or OLLAMA_BASE_URL"
                )

        provider = provider.lower()

        PROVIDER_CONFIG = {
            "deepseek": {
                "name": "DeepSeek",
                "api_key_var": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com",
                "default_model": "deepseek-chat",
                "sdk": "openai",
            },
            "openrouter": {
                "name": "OpenRouter",
                "api_key_var": "OPENROUTER_API_KEY",
                "base_url": "https://openrouter.ai/api/v1",
                "default_model": "qwen/qwen3-235b-a22b-2507",
                "sdk": "openai",
            },
            "openai": {
                "name": "OpenAI",
                "api_key_var": "OPENAI_API_KEY",
                "base_url": None,
                "default_model": "gpt-4o",
                "sdk": "openai",
            },
            "anthropic": {
                "name": "Anthropic",
                "api_key_var": "ANTHROPIC_API_KEY",
                "base_url": None,
                "default_model": "claude-sonnet-4-20250514",
                "sdk": "anthropic",
            },
            "qwen": {
                "name": "Qwen",
                "api_key_var": "DASHSCOPE_API_KEY",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "default_model": "qwen-plus",
                "sdk": "openai",
            },
            "ollama": {
                "name": "Ollama",
                "api_key_var": None,
                "base_url": os.getenv(
                    "OLLAMA_BASE_URL",
                    os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                ) + "/v1",
                "default_model": "llama3.1:8b",
                "sdk": "openai",
            },
            "together": {
                "name": "Together",
                "api_key_var": "TOGETHER_API_KEY",
                "base_url": "https://api.together.xyz/v1",
                "default_model": "meta-llama/Llama-3.1-70B-Instruct-Turbo",
                "sdk": "openai",
            },
            "groq": {
                "name": "Groq",
                "api_key_var": "GROQ_API_KEY",
                "base_url": "https://api.groq.com/openai/v1",
                "default_model": "llama-3.1-70b-versatile",
                "sdk": "openai",
            },
        }

        if provider == "custom":
            self.provider = os.getenv("CUSTOM_LLM_PROVIDER_NAME", "Custom")
            self.api_key_var = "CUSTOM_LLM_API_KEY"
            self.base_url = os.getenv("CUSTOM_LLM_BASE_URL")
            self.model = model or os.getenv("CUSTOM_LLM_MODEL", "gpt-4")
            self._sdk = "openai"
            if not self.base_url:
                raise ValueError("CUSTOM_LLM_BASE_URL required for custom provider")
        elif provider in PROVIDER_CONFIG:
            config = PROVIDER_CONFIG[provider]
            self.provider = config["name"]
            self.api_key_var = config["api_key_var"]
            self.base_url = config["base_url"]
            self.model = model or config["default_model"]
            self._sdk = config["sdk"]
        else:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Supported: {list(PROVIDER_CONFIG.keys())} or 'custom'"
            )

        if provider == "qwen" and not os.getenv("DASHSCOPE_API_KEY"):
            self.api_key_var = "QWEN_API_KEY"

        api_key = None
        if self.api_key_var:
            api_key = os.getenv(self.api_key_var)
            if not api_key:
                raise ValueError(f"{self.api_key_var} not found in environment")
        elif self.provider != "Ollama":
            raise ValueError(f"API key configuration missing for {self.provider}")

        if self._sdk == "anthropic":
            self._init_anthropic_client(api_key)
        else:
            self._init_openai_client(api_key)

    def _init_anthropic_client(self, api_key: str):
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")

    def _init_openai_client(self, api_key: str = None):
        try:
            from openai import OpenAI
            client_kwargs = {}
            if api_key:
                client_kwargs["api_key"] = api_key
            elif self.provider == "Ollama":
                client_kwargs["api_key"] = "ollama"
            if self.base_url:
                client_kwargs["base_url"] = self.base_url
            if self.provider == "OpenRouter":
                client_kwargs["default_headers"] = {
                    "HTTP-Referer": "https://github.com/bibliometric-analysis",
                    "X-Title": "Population Sample Extractor",
                }
            self.client = OpenAI(**client_kwargs)
        except ImportError:
            raise ImportError("openai package required: pip install openai")

    # ------------------------------------------------------------------
    # Tokenizer & batch sizing
    # ------------------------------------------------------------------

    def _init_tokenizer(self):
        try:
            import tiktoken
            try:
                return tiktoken.encoding_for_model("gpt-4")
            except Exception:
                return tiktoken.get_encoding("cl100k_base")
        except ImportError:
            logger.warning("tiktoken not installed, using approximate token count")
            return None

    def _count_tokens(self, text: str) -> int:
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        return len(text) // 4

    def _calculate_batch_size(self) -> int:
        if not self.extractable:
            return 20

        sample = self.extractable[:min(20, len(self.extractable))]
        tokens_per_article = []
        for art in sample:
            text = self._prepare_article_text(art)
            tokens_per_article.append(self._count_tokens(text))

        if not tokens_per_article:
            return 20

        import statistics
        avg_input_tokens = statistics.mean(tokens_per_article)

        # Budget: context must fit input prompt + response tokens
        # response tokens = batch_size * TOKENS_PER_ARTICLE_RESPONSE
        # input tokens = batch_size * avg_input_tokens + TOKENS_PROMPT_OVERHEAD
        # Total: batch_size * (avg_input + per_article_response) + overhead <= context
        tokens_per_article_total = avg_input_tokens + TOKENS_PER_ARTICLE_RESPONSE
        tokens_available = TOKENS_CONTEXTO_EFECTIVO - TOKENS_PROMPT_OVERHEAD - 500
        batch_size = int(tokens_available / max(tokens_per_article_total, 100))
        # Also constrain by max_tokens ceiling (8192 for DeepSeek etc.)
        max_batch_by_response = (8192 - 200) // TOKENS_PER_ARTICLE_RESPONSE
        batch_size = max(5, min(batch_size, max_batch_by_response, 30))

        logger.info(
            f"  Calculated batch size: {batch_size} "
            f"(avg {avg_input_tokens:.0f} input + {TOKENS_PER_ARTICLE_RESPONSE} response tokens/article)"
        )
        return batch_size

    def _response_tokens_for_batch(self, batch_size: int) -> int:
        """Calculate max_tokens for LLM response based on batch size."""
        ideal = max(TOKENS_RESPUESTA_MAX_BASE, batch_size * TOKENS_PER_ARTICLE_RESPONSE + 200)
        # Cap at 8192 for providers with strict limits (e.g. DeepSeek)
        return min(ideal, 8192)

    # ------------------------------------------------------------------
    # Article text preparation
    # ------------------------------------------------------------------

    def _prepare_article_text(self, article: dict) -> str:
        """Format a single article for the LLM prompt."""
        key = article.get("key", "unknown")
        title = article.get("title", "N/A")
        abstract = article.get("abstract", "") or article.get("abstract_raw", "")

        keywords_parts = []
        for kw_field in ("manual_tags", "automatic_tags", "author_keywords",
                         "keywords_plus", "openalex_keywords"):
            val = article.get(kw_field)
            if isinstance(val, str) and val.strip():
                keywords_parts.append(val.strip())
            elif isinstance(val, list) and val:
                keywords_parts.append("; ".join(str(k) for k in val))
        keywords = "; ".join(keywords_parts) if keywords_parts else "N/A"

        return f"[{key}]\nTitle: {title}\nAbstract: {abstract}\nKeywords: {keywords}"

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_domain_preamble(self) -> str:
        """Build domain-specific preamble for the extraction prompt.

        All content is derived from archivosIniciales/ files — nothing hardcoded.
        """
        if not self.domain_context.get("has_context"):
            return ""

        parts = []
        parts.append("=== DOMAIN CONTEXT ===")

        # Domain summary from Contexto section
        summary = self.domain_context.get("domain_summary", "")
        if summary:
            parts.append(f"Review domain: {summary}")

        pico = self.domain_context.get("pico_text", "")
        if pico:
            parts.append(f"\nPICO Framework:\n{pico}")

        rq = self.domain_context.get("research_question", "")
        if rq:
            parts.append(f"\nResearch Question: {rq}")

        # Population guidance derived from PICO-P (not hardcoded)
        pico_p = self.domain_context.get("pico_components", {}).get("P", "")
        if pico_p:
            parts.append(
                f"\nPopulation guidance (from PICO-P): When classifying population_category, "
                f"use the population scope of this review as reference: {pico_p}"
            )

        # Intervention guidance from PICO-I for analytical_methods and data_sources
        pico_i = self.domain_context.get("pico_components", {}).get("I", "")
        if pico_i:
            parts.append(
                f"\nIntervention/Methods guidance (from PICO-I): When extracting analytical_methods "
                f"and data_sources, consider the review's intervention scope: {pico_i}"
            )

        # Dimensiones extendidas opcionales EN ALCANCE para esta revision
        # (agnostico). Vacio -> no se menciona/solicita la dimension.
        opt_dims = set(self.domain_context.get("optional_dimensions", []))

        # Outcome guidance derived from PICO-O (research_focus + outcome_variables
        # siempre; wellbeing_constructs solo si el protocolo lo trata)
        pico_o = self.domain_context.get("pico_components", {}).get("O", "")
        if pico_o:
            o_fields = "research_focus"
            if "wellbeing_constructs" in opt_dims:
                o_fields += ", wellbeing_constructs"
            o_fields += ", and outcome_variables"
            parts.append(
                f"\nOutcome guidance (from PICO-O): When identifying {o_fields}, "
                f"consider the review's outcome scope: {pico_o}"
            )

        # Vulnerability guidance from PICO-P — solo si el protocolo trata
        # poblaciones en riesgo/desfavorecidas (si no, no se solicita).
        if pico_p and "vulnerability_conditions" in opt_dims:
            parts.append(
                f"\nVulnerability guidance (from PICO-P): When extracting vulnerability_conditions, "
                f"look for at-risk populations, disadvantaged groups, or special needs within: {pico_p}"
            )

        few_shot = self.domain_context.get("few_shot_examples", [])
        if few_shot:
            parts.append("\nDomain examples (for context):")
            for i, ex in enumerate(few_shot, 1):
                parts.append(f"  Example {i}: \"{ex['title']}\" — Abstract: {ex['abstract']}...")

        parts.append("=== END DOMAIN CONTEXT ===\n")
        return "\n".join(parts)

    def _build_extraction_prompt(self, batch: list[dict]) -> str:
        n = len(batch)
        batch_text = "\n\n---\n\n".join(
            self._prepare_article_text(art) for art in batch
        )

        domain_preamble = self._build_domain_preamble()

        # Dimensiones extendidas opcionales: se solicitan SOLO si el
        # protocolo de esta revision las trata (agnostico). Asi el LLM no
        # fuerza wellbeing/vulnerabilidad en corpus fuera de tema.
        opt_dims = set(self.domain_context.get("optional_dimensions", []))
        _opt_bullets = []
        if "vulnerability_conditions" in opt_dims:
            _opt_bullets.append(
                '- vulnerability_conditions: list of at-risk or disadvantaged '
                'conditions mentioned, or null (e.g., ["at-risk of dropout", '
                '"low-SES", "first-generation students"])'
            )
        if "wellbeing_constructs" in opt_dims:
            _opt_bullets.append(
                '- wellbeing_constructs: list of wellbeing/psychological '
                'constructs measured, or null (e.g., ["burnout", '
                '"academic stress", "self-efficacy", "motivation"])'
            )
        # Etiquetas de foco sugeridas: del protocolo (agnostico), NO una
        # lista de dominio hardcodeada. Vacio -> guia puramente inductiva.
        _focus_hints = self.domain_context.get("focus_label_hints", []) or []
        focus_hint = (
            f" For THIS review, focus themes typically center on: "
            f"{', '.join(_focus_hints[:8])} (create other labels as the "
            f"corpus requires)."
            if _focus_hints else ""
        )
        ext_optional_block = ("\n".join(_opt_bullets) + "\n") if _opt_bullets else ""
        arr_fields = ", ".join(
            [d for d in ("vulnerability_conditions", "wellbeing_constructs")
             if d in opt_dims]
            + ["data_sources", "analytical_methods", "outcome_variables"]
        )

        return f"""{domain_preamble}Analyze {n} article abstracts. For EACH article, extract:

=== CORE FIELDS ===
- population_type: free text describing the population (e.g., "undergraduate CS students", "secondary school teachers")
- population_category: short canonical label in Title Case (e.g., "Undergraduate Students", "In-Service Teachers", "Healthcare Professionals"). Use your best judgment — do NOT force into predefined categories.
- sample_size: integer or null
- sample_size_text: verbatim text (e.g., "N=120")
- age_range: string or null (e.g., "18-22")
- educational_level_detail: specific detail (e.g., "2nd year computer science")
- country: country name or null
- research_context: setting (e.g., "classroom", "online", "laboratory")
- study_duration: string or null (e.g., "one semester")
- discipline: academic field or null
- research_focus: what the study investigates — concise free text (e.g., "AI-assisted formative feedback on writing", "impact of ChatGPT on critical thinking skills")
- research_focus_category: broad thematic category for the research focus (2-4 words). Derive the label inductively from the study's primary theme; use reusable labels that group similar studies under the SAME category, and reuse them across articles with similar objectives. Do NOT force studies into predefined categories.{focus_hint} NOT the specific research question — the SAME label should apply to many studies.
- tools_or_interventions: tools, technologies, or interventions used in the study, comma-separated or null (e.g., "ChatGPT, peer review rubric", "Copilot", "flipped classroom with AI tutoring")
- is_empirical: true/false (false for reviews, meta-analyses, theoretical)
- confidence: "high"/"medium"/"low"

=== EXTENDED POPULATION CHARACTERIZATION ===
{ext_optional_block}- data_sources: list of data collection sources/instruments, or null (e.g., ["LMS logs", "surveys", "wearables", "interviews"])
- analytical_methods: list of analysis methods used, or null (e.g., ["random forest", "SEM", "thematic analysis", "logistic regression"])
- sample_composition: text describing sample demographics, or null (e.g., "62% female, 38% male")
- comparison_groups: text describing experimental/control groups, or null (e.g., "experimental (n=60) vs control (n=55)")
- outcome_variables: list of measured outcomes, or null (e.g., ["GPA", "dropout probability", "satisfaction scores"])
- modality: study delivery mode or null — one of: "Online", "Face-to-Face", "Hybrid/Blended", or null if not mentioned

=== EVIDENCE (required) ===
- _evidence: object mapping field names to verbatim quotes from the abstract that support the extraction. Include quotes for key fields where evidence exists. Example:
  "_evidence": {{"population_type": "150 undergraduate engineering students", "analytical_methods": "using structural equation modeling (SEM)", "data_sources": "pre/post tests and a survey"}}

RULES:
1. population_category: use a short, descriptive canonical label. Do NOT use generic labels like "General" unless the abstract truly provides no population info.
2. Reviews/meta-analyses/theoretical: is_empirical=false, population_type="N/A"
3. No abstract mention of population -> population_category="Not Specified"
4. sample_size = integer or null, never text
5. research_focus: summarize the main research question or objective concisely.
5b. research_focus_category: assign a broad thematic category (2-4 words). Group similar studies under the SAME label. Reuse labels across articles.
6. tools_or_interventions: list specific tools/technologies/pedagogical interventions. null if none mentioned.
7. Only extract what the abstract states. null for anything not mentioned.
8. {arr_fields}: extract as JSON arrays of strings. null if not mentioned.
9. modality: normalize to "Online", "Face-to-Face", or "Hybrid/Blended". null if not explicitly stated.
10. _evidence: include verbatim snippets from the abstract for each non-null field where possible. This is critical for verification.

Output: {{"extractions": [{{"article_key": "Key1", ...}}, ...]}}

ARTICLES:
{batch_text}"""

    # ------------------------------------------------------------------
    # LLM calls (multi-SDK)
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str, max_tokens: int = None) -> str:
        max_tokens = max_tokens or TOKENS_RESPUESTA_MAX_BASE

        if self._sdk == "anthropic":
            return self._call_anthropic(prompt, max_tokens)
        return self._call_openai_compat(prompt, max_tokens)

    def _call_anthropic(self, prompt: str, max_tokens: int) -> str:
        try:
            params = {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": TEMPERATURA,
                "system": self._get_system_message(),
                "messages": [{"role": "user", "content": prompt}],
            }
            response = self.client.messages.create(**params)
            text_parts = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
            return "\n".join(text_parts)
        except Exception as e:
            raise Exception(f"Anthropic call failed: {e}")

    def _call_openai_compat(self, prompt: str, max_tokens: int) -> str:
        try:
            params = {
                "model": self.model,
                "temperature": TEMPERATURA,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": self._get_system_message()},
                    {"role": "user", "content": prompt},
                ],
            }
            response = self.client.chat.completions.create(**params)
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"LLM call failed ({self.provider}): {e}")

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    def _extract_json(self, response: str) -> dict:
        """Parse JSON from LLM response, with truncation recovery."""
        # Step 1: Extract JSON text from markdown fences
        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            json_text = response[start:end].strip() if end > start else response[start:].strip()
        elif "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            json_text = response[start:end].strip() if end > start else response[start:].strip()
        else:
            json_text = response.strip()

        # Step 2: Try direct parse
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            pass

        # Step 3: Try to recover truncated JSON by closing brackets
        # Common pattern: JSON cut off mid-array → close the array + object
        for suffix in ("]}", "]}}", '"}]}', '"}}]}', "null}]}"):
            # Find last complete object (ends with })
            last_brace = json_text.rfind("}")
            if last_brace > 0:
                candidate = json_text[:last_brace + 1]
                # Try closing the extractions array
                for close in ("]}", "]}"):
                    try:
                        result = json.loads(candidate + close)
                        if "extractions" in result:
                            n = len(result["extractions"])
                            logger.warning(
                                f"  Recovered truncated JSON: {n} extractions salvaged"
                            )
                            return result
                    except json.JSONDecodeError:
                        continue

        # Step 4: Try to find and parse individual extraction objects
        # Look for the extractions array start
        import re
        match = re.search(r'"extractions"\s*:\s*\[', json_text)
        if match:
            array_start = match.end()
            # Extract all complete {...} objects
            extractions = []
            depth = 0
            obj_start = None
            for i in range(array_start, len(json_text)):
                if json_text[i] == '{':
                    if depth == 0:
                        obj_start = i
                    depth += 1
                elif json_text[i] == '}':
                    depth -= 1
                    if depth == 0 and obj_start is not None:
                        try:
                            obj = json.loads(json_text[obj_start:i + 1])
                            extractions.append(obj)
                        except json.JSONDecodeError:
                            pass
                        obj_start = None

            if extractions:
                logger.warning(
                    f"  Recovered {len(extractions)} extractions from partial JSON"
                )
                return {"extractions": extractions}

        logger.debug(f"  Raw response preview: {response[:500]}...")
        return {"raw_response": response}

    # ------------------------------------------------------------------
    # Validation & anti-hallucination
    # ------------------------------------------------------------------

    def _normalize_free_text(self, raw: str, default: str = "Not Specified") -> str:
        """Normalize a free-text field: strip, Title Case, preserve acronyms."""
        if not raw or not isinstance(raw, str):
            return default

        raw = raw.strip()

        # Map null-like values
        if raw.lower() in ("null", "n/a", "none", "not specified", "not specified / general",
                           "general", "na", "unknown", ""):
            return default

        # Title Case then restore known acronyms
        result = raw.title()
        for acronym in _PRESERVE_ACRONYMS:
            # Replace title-cased version with original acronym
            title_form = acronym.title()
            if title_form != acronym and title_form in result:
                result = result.replace(title_form, acronym)

        return result

    def _normalize_tools_list(self, raw) -> list[str] | None:
        """Normalize tools_or_interventions to a clean list or None."""
        if raw is None:
            return None
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, str):
            raw = raw.strip()
            if raw.lower() in ("null", "n/a", "none", ""):
                return None
            # Try JSON array first
            if raw.startswith("["):
                try:
                    items = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    items = [s.strip() for s in raw.split(",")]
            else:
                items = [s.strip() for s in raw.split(",")]
        else:
            return None

        cleaned = []
        for item in items:
            if isinstance(item, str):
                norm = self._normalize_free_text(item.strip(), default=None)
                if norm:
                    cleaned.append(norm)
        return cleaned if cleaned else None

    def _validate_extraction(self, extraction: dict, article_key: str) -> dict:
        """Validate and fix a single article extraction."""
        # 1. Normalize population_category (free text)
        extraction["population_category"] = self._normalize_free_text(
            extraction.get("population_category", ""), default="Not Specified"
        )

        # 2. Validate sample_size (must be positive int or null)
        sample = extraction.get("sample_size")
        if sample is not None:
            try:
                sample = int(sample)
                if sample <= 0:
                    sample = None
            except (ValueError, TypeError):
                sample = None
            extraction["sample_size"] = sample

        # 3. Validate is_empirical (must be bool)
        emp = extraction.get("is_empirical")
        if not isinstance(emp, bool):
            if isinstance(emp, str):
                emp = emp.lower().strip() in ("true", "yes", "1")
            else:
                emp = True  # default assumption
            extraction["is_empirical"] = emp

        # 4. Validate confidence
        conf = extraction.get("confidence", "medium")
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        extraction["confidence"] = conf

        # 5. Normalize research_focus (free text)
        extraction["research_focus"] = self._normalize_free_text(
            extraction.get("research_focus", ""), default=None
        )

        # 5b. Normalize research_focus_category (categorical label)
        extraction["research_focus_category"] = self._normalize_free_text(
            extraction.get("research_focus_category", ""), default=None
        )

        # 6. Normalize tools_or_interventions (list)
        extraction["tools_or_interventions"] = self._normalize_tools_list(
            extraction.get("tools_or_interventions")
        )

        # --- Extended population characterization ---
        # List fields: vulnerability_conditions, wellbeing_constructs, data_sources,
        # analytical_methods, outcome_variables
        for list_field in ("vulnerability_conditions", "wellbeing_constructs",
                           "data_sources", "analytical_methods", "outcome_variables"):
            extraction[list_field] = self._normalize_tools_list(
                extraction.get(list_field)
            )

        # Text fields: sample_composition, comparison_groups
        for text_field in ("sample_composition", "comparison_groups"):
            val = extraction.get(text_field)
            if val and isinstance(val, str):
                val = val.strip()
                if val.lower() in ("null", "n/a", "none", ""):
                    val = None
            else:
                val = None
            extraction[text_field] = val

        # Semi-closed field: modality
        modality = extraction.get("modality")
        if modality and isinstance(modality, str):
            modality_lower = modality.strip().lower()
            modality_map = {
                "online": "Online",
                "face-to-face": "Face-to-Face",
                "face to face": "Face-to-Face",
                "in-person": "Face-to-Face",
                "in person": "Face-to-Face",
                "f2f": "Face-to-Face",
                "hybrid": "Hybrid/Blended",
                "blended": "Hybrid/Blended",
                "hybrid/blended": "Hybrid/Blended",
                "mixed": "Hybrid/Blended",
            }
            extraction["modality"] = modality_map.get(modality_lower, modality.strip().title())
            if extraction["modality"].lower() in ("null", "n/a", "none", ""):
                extraction["modality"] = None
        else:
            extraction["modality"] = None

        # 7. Normalize discipline (free text)
        extraction["discipline"] = self._normalize_free_text(
            extraction.get("discipline", ""), default=None
        )

        # Ensure article_key is set
        extraction["article_key"] = article_key

        return extraction

    def _verify_extraction_evidence(self, extraction: dict, abstract: str) -> dict:
        """Verify extraction evidence quotes against the original abstract.

        Returns dict with per-field verification, global grounding_score, and flags.
        """
        evidence = extraction.get("_evidence")
        if not evidence or not isinstance(evidence, dict):
            return {
                "verified": False,
                "score": 0.0,
                "n_fields_checked": 0,
                "n_verified": 0,
                "n_flags": 0,
                "details": {},
            }

        # Core fields get weight 2, extended fields get weight 1
        core_fields = {
            "population_type", "population_category", "sample_size", "sample_size_text",
            "research_focus", "research_context", "country", "discipline",
        }

        details = {}
        total_weight = 0
        weighted_score = 0.0
        n_flags = 0
        n_verified = 0
        hallucinated_fields = []

        for field, quote in evidence.items():
            if not quote or not isinstance(quote, str):
                continue

            found, score, confidence = _find_quote_in_text(quote, abstract)
            weight = 2 if field in core_fields else 1
            total_weight += weight
            weighted_score += score * weight

            details[field] = {
                "quote": quote[:200],
                "score": round(score, 3),
                "confidence": confidence,
            }

            if confidence in ('verified_exact', 'verified_approximate'):
                n_verified += 1
            elif confidence == 'hallucination_flag':
                n_flags += 1
                hallucinated_fields.append(field)

        grounding_score = round(weighted_score / total_weight, 3) if total_weight > 0 else 0.0

        return {
            "verified": True,
            "score": grounding_score,
            "n_fields_checked": len(details),
            "n_verified": n_verified,
            "n_flags": n_flags,
            "hallucinated_fields": hallucinated_fields,
            "details": details,
        }

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_key(self, article: dict) -> str:
        """Generate cache key for an article."""
        art_key = article.get("key", "unknown")
        abstract = article.get("abstract", "") or article.get("abstract_raw", "")
        abstract_hash = hashlib.md5(str(abstract).encode()).hexdigest()[:16]
        if self.domain_context.get("has_context"):
            ctx_hash = self.domain_context["context_hash"]
            return f"pop_v5:{ctx_hash}:{art_key}:{abstract_hash}"
        return f"pop_v4:{art_key}:{abstract_hash}"

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def _process_batch(
        self, batch: list[dict], batch_num: int, total_batches: int
    ) -> list[dict]:
        """Process a single batch of articles. Returns list of extractions."""
        results = []

        # Check cache for each article
        uncached = []
        for art in batch:
            ckey = self._cache_key(art)
            if self.use_cache:
                cached = self.cache.get(ckey)
                if cached:
                    results.append(cached)
                    self.stats["n_cached"] += 1
                    continue
            uncached.append(art)

        if not uncached:
            logger.info(f"  Batch {batch_num}/{total_batches}: all {len(batch)} from cache")
            return results

        logger.info(
            f"  Batch {batch_num}/{total_batches}: "
            f"{len(uncached)} to extract, {len(batch) - len(uncached)} cached"
        )

        # Build prompt and call LLM (with retry)
        prompt = self._build_extraction_prompt(uncached)
        response_tokens = self._response_tokens_for_batch(len(uncached))
        max_retries = 2
        llm_result = None

        for attempt in range(max_retries + 1):
            try:
                self.rate_limiter.wait()
                response = self._call_llm(prompt, max_tokens=response_tokens)
                llm_result = self._extract_json(response)
                if "extractions" in llm_result:
                    break
                if "raw_response" in llm_result:
                    logger.warning(f"  Batch {batch_num}: JSON parse failed, attempt {attempt + 1}")
                    if attempt < max_retries:
                        time.sleep(2 ** (attempt + 1))
                        continue
            except Exception as e:
                logger.warning(f"  Batch {batch_num}: LLM error attempt {attempt + 1}: {e}")
                if attempt < max_retries:
                    time.sleep(2 ** (attempt + 1))
                else:
                    # Mark all as batch_error
                    for art in uncached:
                        art_key = art.get("key", "unknown")
                        err_result = {
                            "article_key": art_key,
                            "extraction_status": "batch_error",
                            "population_category": "Not Specified",
                            "research_focus": None,
                            "research_focus_category": None,
                            "tools_or_interventions": None,
                            "is_empirical": True,
                            "confidence": "low",
                            "_grounding": {"score": 0.0, "n_flags": 0, "verified": False},
                        }
                        results.append(err_result)
                        self.stats["n_errors"] += 1
                    return results

        # Parse extractions
        extractions = llm_result.get("extractions", []) if llm_result else []

        # Build key->extraction lookup
        extraction_map: dict[str, dict] = {}
        for ext in extractions:
            ext_key = ext.get("article_key", "")
            if ext_key:
                extraction_map[ext_key] = ext

        # Match extractions to articles
        for art in uncached:
            art_key = art.get("key", "unknown")
            ext = extraction_map.get(art_key)

            if ext:
                ext = self._validate_extraction(ext, art_key)

                # Verify evidence against original abstract
                abstract = art.get("abstract", "") or art.get("abstract_raw", "")
                grounding = self._verify_extraction_evidence(ext, abstract)
                ext["_grounding"] = {
                    "score": grounding["score"],
                    "n_flags": grounding["n_flags"],
                    "verified": grounding["verified"],
                }

                # Nullify hallucinated field values
                n_nulled = 0
                for hallucinated_field in grounding.get("hallucinated_fields", []):
                    if hallucinated_field in ext and ext[hallucinated_field] is not None:
                        logger.debug(
                            f"  Nullifying hallucinated field '{hallucinated_field}' "
                            f"for {art_key}"
                        )
                        ext[hallucinated_field] = None
                        n_nulled += 1
                if n_nulled:
                    self.stats["n_hallucination_nulled"] += n_nulled

                ext["extraction_status"] = "ok"
                self.stats["n_extracted"] += 1
            else:
                # Not found in LLM response
                ext = {
                    "article_key": art_key,
                    "extraction_status": "parse_error",
                    "population_category": "Not Specified",
                    "research_focus": None,
                    "research_focus_category": None,
                    "tools_or_interventions": None,
                    "is_empirical": True,
                    "confidence": "low",
                    "_grounding": {"score": 0.0, "n_flags": 0, "verified": False},
                }
                self.stats["n_errors"] += 1
                logger.debug(f"  Article {art_key} not found in LLM response")

            results.append(ext)

            # Save to cache
            if self.use_cache:
                self.cache.set(self._cache_key(art), ext)

        return results

    # ------------------------------------------------------------------
    # Main orchestrator
    # ------------------------------------------------------------------

    def run_extraction(self) -> tuple[list[dict], dict]:
        """Run extraction on all articles. Returns (updated_articles, results_dict)."""
        logger.info("Starting population/sample extraction...")

        # Mark non-extractable articles
        extractable_keys = {a.get("key") for a in self.extractable}
        for art in self.articles:
            key = art.get("key", "unknown")
            if key not in extractable_keys:
                abstract = art.get("abstract", "") or art.get("abstract_raw", "")
                if not abstract or (isinstance(abstract, str) and abstract.lower() == "nan"):
                    status = "no_abstract"
                else:
                    status = "abstract_too_short"
                art["population_sample"] = {
                    "extraction_status": status,
                    "population_category": "Not Specified",
                    "research_focus": None,
                    "research_focus_category": None,
                    "tools_or_interventions": None,
                    "is_empirical": True,
                    "confidence": "low",
                    "_grounding": {"score": 0.0, "n_flags": 0, "verified": False},
                    "vulnerability_conditions": None,
                    "wellbeing_constructs": None,
                    "data_sources": None,
                    "analytical_methods": None,
                    "sample_composition": None,
                    "comparison_groups": None,
                    "outcome_variables": None,
                    "modality": None,
                }
                self.stats["n_skipped"] += 1

        # Process in batches
        n_batches = max(1, (len(self.extractable) + self.batch_size - 1) // self.batch_size)
        all_extractions: dict[str, dict] = {}

        for i in range(n_batches):
            start = i * self.batch_size
            end = min((i + 1) * self.batch_size, len(self.extractable))
            batch = self.extractable[start:end]

            batch_results = self._process_batch(batch, i + 1, n_batches)

            for ext in batch_results:
                ext_key = ext.get("article_key", "")
                if ext_key:
                    all_extractions[ext_key] = ext

            time.sleep(0.3)  # brief pause between batches

        # Attach extractions to articles
        for art in self.articles:
            key = art.get("key", "unknown")
            if key in all_extractions:
                art["population_sample"] = all_extractions[key]

        # Cluster free-text values for consistency
        self._cluster_free_text_values()

        # Build summary stats
        extraction_stats = self._compute_stats()

        results_dict = {
            "session_id": self.session_id,
            "provider": self.provider,
            "model": self.model,
            "n_total": len(self.articles),
            "n_extracted": self.stats.get("n_extracted", 0),
            "n_cached": self.stats.get("n_cached", 0),
            "n_skipped": self.stats.get("n_skipped", 0),
            "n_errors": self.stats.get("n_errors", 0),
            "extraction_stats": extraction_stats,
        }

        # Save summary and trace
        self._save_summary(results_dict)
        self._save_trace_log()

        logger.info(
            f"Extraction complete: {results_dict['n_extracted']} extracted, "
            f"{results_dict['n_cached']} cached, "
            f"{results_dict['n_skipped']} skipped, "
            f"{results_dict['n_errors']} errors"
        )

        return self.articles, results_dict

    # ------------------------------------------------------------------
    # Post-extraction clustering
    # ------------------------------------------------------------------

    def _cluster_free_text_values(self):
        """Cluster free-text field values for consistency across articles.

        For scalar fields (population_category, research_focus, discipline):
          1. Case-insensitive dedup → keep most frequent form
          2. Fuzzy merge with SequenceMatcher (ratio >= 0.85)

        For list field (tools_or_interventions): same clustering per element.
        """
        scalar_fields = ["population_category", "research_focus", "research_focus_category",
                         "discipline", "sample_composition", "comparison_groups", "modality"]
        list_fields = ["tools_or_interventions", "vulnerability_conditions", "wellbeing_constructs",
                       "data_sources", "analytical_methods", "outcome_variables"]

        for field in scalar_fields + list_fields:
            is_list = field in list_fields
            # Collect all values
            value_counts: Counter = Counter()
            for art in self.articles:
                pop = art.get("population_sample", {})
                if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
                    continue
                val = pop.get(field)
                if is_list:
                    if isinstance(val, list):
                        for v in val:
                            if v:
                                value_counts[v] += 1
                else:
                    if val and val != "Not Specified":
                        value_counts[val] += 1

            if not value_counts:
                continue

            # Step 1: Case-insensitive dedup
            lower_to_best: dict[str, str] = {}
            lower_to_count: dict[str, int] = {}
            for val, count in value_counts.items():
                low = val.lower()
                if low not in lower_to_best or count > lower_to_count.get(low, 0):
                    lower_to_best[low] = val
                    lower_to_count[low] = count

            # Build canonical map: original -> canonical form
            canonical_map: dict[str, str] = {}
            for val in value_counts:
                canonical_map[val] = lower_to_best[val.lower()]

            # Step 2: Fuzzy merge within canonical forms
            unique_canonicals = list(set(canonical_map.values()))
            unique_canonicals.sort(
                key=lambda v: sum(c for orig, c in value_counts.items()
                                  if canonical_map.get(orig) == v),
                reverse=True,
            )

            merge_map: dict[str, str] = {}
            for i, val_a in enumerate(unique_canonicals):
                if val_a in merge_map:
                    continue
                for val_b in unique_canonicals[i + 1:]:
                    if val_b in merge_map:
                        continue
                    ratio = difflib.SequenceMatcher(None, val_a.lower(), val_b.lower()).ratio()
                    if ratio >= 0.85:
                        merge_map[val_b] = val_a
                        logger.debug(f"  Clustering '{val_b}' -> '{val_a}' (ratio={ratio:.2f})")

            # Build final map: original -> final canonical
            final_map: dict[str, str] = {}
            for orig, canon in canonical_map.items():
                final_map[orig] = merge_map.get(canon, canon)

            n_merged = len(set(final_map.keys()) - set(final_map.values()))
            if n_merged:
                logger.info(f"  Clustered {field}: {len(value_counts)} -> {len(set(final_map.values()))} unique values")

            # Apply to articles
            for art in self.articles:
                pop = art.get("population_sample", {})
                if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
                    continue
                val = pop.get(field)
                if is_list and isinstance(val, list):
                    pop[field] = [final_map.get(v, v) for v in val]
                elif not is_list and val and val in final_map:
                    pop[field] = final_map[val]

                # Update cache with clustered values
                if self.use_cache:
                    art_key = art.get("key", "unknown")
                    ckey = self._cache_key(art)
                    self.cache.set(ckey, pop)

    # ------------------------------------------------------------------
    # Stats & output
    # ------------------------------------------------------------------

    def _compute_stats(self) -> dict:
        """Compute aggregate statistics from extractions."""
        category_counts = Counter()
        country_counts = Counter()
        discipline_counts = Counter()
        research_focus_counts = Counter()
        tools_counts = Counter()
        wellbeing_counts = Counter()
        methods_counts = Counter()
        modality_counts = Counter()
        vulnerability_counts = Counter()
        outcome_counts = Counter()
        data_source_counts = Counter()
        empirical_count = 0
        theoretical_count = 0
        sample_sizes = []
        grounding_scores = []
        grounding_verified = 0
        grounding_review_needed = 0
        grounding_total_flags = 0

        for art in self.articles:
            pop = art.get("population_sample", {})
            if not isinstance(pop, dict):
                continue
            if pop.get("extraction_status") != "ok":
                continue

            cat = pop.get("population_category", "Not Specified")
            category_counts[cat] += 1

            country = pop.get("country")
            if country and isinstance(country, str) and country.lower() != "null":
                country_counts[country] += 1

            discipline = pop.get("discipline")
            if discipline and isinstance(discipline, str) and discipline.lower() != "null":
                discipline_counts[discipline] += 1

            focus = pop.get("research_focus")
            if focus and isinstance(focus, str):
                research_focus_counts[focus] += 1

            tools = pop.get("tools_or_interventions")
            if isinstance(tools, list):
                for t in tools:
                    if t and isinstance(t, str):
                        tools_counts[t] += 1

            # Extended fields
            for wc in (pop.get("wellbeing_constructs") or []):
                if wc and isinstance(wc, str):
                    wellbeing_counts[wc] += 1
            for am in (pop.get("analytical_methods") or []):
                if am and isinstance(am, str):
                    methods_counts[am] += 1
            modality_val = pop.get("modality")
            if modality_val and isinstance(modality_val, str):
                modality_counts[modality_val] += 1
            for vc in (pop.get("vulnerability_conditions") or []):
                if vc and isinstance(vc, str):
                    vulnerability_counts[vc] += 1
            for ov in (pop.get("outcome_variables") or []):
                if ov and isinstance(ov, str):
                    outcome_counts[ov] += 1
            for ds in (pop.get("data_sources") or []):
                if ds and isinstance(ds, str):
                    data_source_counts[ds] += 1

            if pop.get("is_empirical"):
                empirical_count += 1
                ss = pop.get("sample_size")
                if ss and isinstance(ss, (int, float)) and ss > 0:
                    sample_sizes.append(int(ss))
            else:
                theoretical_count += 1

            # Grounding metrics
            grounding = pop.get("_grounding", {})
            if grounding.get("verified"):
                grounding_scores.append(grounding.get("score", 0))
                grounding_verified += 1
                if grounding.get("n_flags", 0) > 0:
                    grounding_review_needed += 1
                grounding_total_flags += grounding.get("n_flags", 0)

        return {
            "categories": dict(category_counts.most_common()),
            "top_countries": dict(country_counts.most_common(20)),
            "top_disciplines": dict(discipline_counts.most_common(20)),
            "research_focus": dict(research_focus_counts.most_common(30)),
            "tools_or_interventions": dict(tools_counts.most_common(30)),
            "n_empirical": empirical_count,
            "n_theoretical": theoretical_count,
            "n_with_sample_size": len(sample_sizes),
            "sample_size_median": sorted(sample_sizes)[len(sample_sizes) // 2] if sample_sizes else None,
            "sample_size_min": min(sample_sizes) if sample_sizes else None,
            "sample_size_max": max(sample_sizes) if sample_sizes else None,
            "wellbeing_constructs": dict(wellbeing_counts.most_common(30)),
            "analytical_methods": dict(methods_counts.most_common(30)),
            "modality": dict(modality_counts.most_common()),
            "vulnerability_conditions": dict(vulnerability_counts.most_common(30)),
            "outcome_variables": dict(outcome_counts.most_common(30)),
            "data_sources": dict(data_source_counts.most_common(30)),
            "grounding": {
                "avg_score": round(sum(grounding_scores) / len(grounding_scores), 3) if grounding_scores else 0.0,
                "n_verified": grounding_verified,
                "n_review_needed": grounding_review_needed,
                "total_hallucination_flags": grounding_total_flags,
            },
        }

    def _save_summary(self, results_dict: dict):
        """Save extraction summary JSON."""
        summary_path = POPULATION_SAMPLE_DIR / "extraction_summary.json"
        save_json(results_dict, summary_path)

    def _save_trace_log(self):
        """Save traceability log."""
        self.trace_log["completed_at"] = datetime.now().isoformat()
        self.trace_log["stats"] = dict(self.stats)
        log_path = POPULATION_SAMPLE_DIR / f"trace_{self.session_id}.json"
        save_json(self.trace_log, log_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_phase7a_population_extract(
    articles: list[dict],
    provider: str = "auto",
    model: str = None,
    batch_size: int = None,
    use_cache: bool = True,
    skip: bool = False,
) -> tuple[list[dict], dict]:
    """Run Phase 7a: LLM Population/Sample Extraction.

    Args:
        articles: List of enriched article dicts.
        provider: LLM provider ('auto', 'deepseek', 'openai', etc.).
        model: Specific model name (optional).
        batch_size: Articles per LLM batch (None = auto).
        use_cache: Use per-article disk cache.
        skip: If True, skip entirely.

    Returns:
        (updated_articles, results_dict) with results_dict containing
        n_total, n_extracted, n_cached, n_skipped, n_errors, extraction_stats.
    """
    if skip:
        logger.info("Phase 7a (Population/Sample extraction) skipped by user request")
        return articles, {}

    logger.info("=" * 60)
    logger.info("PHASE 7a: LLM Population & Sample Extraction")
    logger.info("=" * 60)

    extractor = PopulationSampleExtractor(
        articles=articles,
        provider=provider,
        model=model,
        batch_size=batch_size,
        use_cache=use_cache,
    )

    return extractor.run_extraction()

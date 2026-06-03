"""Configuracion central del sistema de analisis bibliometrico."""

import logging
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Rutas ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CSV_PATH = BASE_DIR / "consolidado.csv"
ARCHIVOS_INICIALES_DIR = BASE_DIR / "archivosIniciales"

ENRICHED_PATH = DATA_DIR / "enriched_articles.json"
OPENALEX_CACHE_DIR = DATA_DIR / "openalex_cache"
OPENALEX_META_CACHE_DIR = DATA_DIR / "openalex_meta_cache"
CROSSREF_CACHE_DIR = DATA_DIR / "crossref_cache"
S2_CACHE_DIR = DATA_DIR / "s2_cache"
ALTMETRIC_CACHE_DIR = DATA_DIR / "altmetric_cache"
OPENCITATIONS_CACHE_DIR = DATA_DIR / "opencitations_cache"
UNPAYWALL_CACHE_DIR = DATA_DIR / "unpaywall_cache"
PDF_TEXTS_DIR = DATA_DIR / "pdf_texts"
LLM_CACHE_DIR = DATA_DIR / "llm_cache"
SCIMAGO_CSV_PATH = DATA_DIR / "scimagojr.csv"

FIGURES_DIR = OUTPUT_DIR / "figures"
NETWORKS_DIR = OUTPUT_DIR / "networks"
REPORTS_DIR = OUTPUT_DIR / "reports"
BIBLIOMETRIX_CSV = OUTPUT_DIR / "bibliometrix_export.csv"
BIBLIOMETRIX_BIB = OUTPUT_DIR / "bibliometrix_export.bib"
PLOTLY_DIR = OUTPUT_DIR / "plotly"
VOSVIEWER_DIR = OUTPUT_DIR / "vosviewer"
TRIANGULATION_DIR = OUTPUT_DIR / "triangulation"
SOTA_DIR = OUTPUT_DIR / "sota_analysis"
STRATIFIED_SUBDIR = "by_item_type"
OA_CORPUS_DIR = OUTPUT_DIR / "oa_corpus"
SPECTROSCOPY_DIR = OUTPUT_DIR / "spectroscopy"
IMPACT_EVOLUTION_DIR = OUTPUT_DIR / "impact_evolution"
POPULATION_ANALYSIS_DIR = OUTPUT_DIR / "population_analysis"
POPULATION_SAMPLE_DIR = OUTPUT_DIR / "population_sample"
POPULATION_SAMPLE_CACHE_DIR = DATA_DIR / "population_sample_cache"
GAP_FILLER_CACHE_DIR = DATA_DIR / "gap_filler_cache"
CROSSREF_EVENTS_CACHE_DIR = DATA_DIR / "crossref_events_cache"

CITESPACE_DIR = OUTPUT_DIR / "citespace"
RDM_DIR = OUTPUT_DIR / "rdm"

# Procedencia / trazabilidad: log y manifiesto por corrida. Vive bajo
# output/ a proposito -> clean_review() lo borra entre revisiones (es
# procedencia de ESTA revision, no un input portable). No es output/inductive/.
LOGS_DIR = OUTPUT_DIR / "logs"

# --- Nuevas fases ---
SCREENING_CACHE_DIR = DATA_DIR / "screening_cache"
SCREENING_DIR = OUTPUT_DIR / "screening"
DISAMBIGUATION_CACHE_DIR = DATA_DIR / "disambiguation_cache"
LEIDEN_DIR = OUTPUT_DIR / "leiden"
BIB_ALT_TRI_DIR = OUTPUT_DIR / "bib_alt_triangulation"
KNOWLEDGE_MAP_DIR = OUTPUT_DIR / "knowledge_map"

# --- Inductive Topic Discovery (prompts externos) ---
INDUCTIVE_PROMPTS_DIR = BASE_DIR / "prompts" / "inductive"

def ensure_dirs() -> None:
    """Crea los directorios base requeridos si no existen.
    Evita efectos colaterales en import; invocar desde main.
    """
    for d in [
        DATA_DIR,
        OPENALEX_CACHE_DIR,
        OPENALEX_META_CACHE_DIR,
        CROSSREF_CACHE_DIR,
        S2_CACHE_DIR,
        ALTMETRIC_CACHE_DIR,
        OPENCITATIONS_CACHE_DIR,
        UNPAYWALL_CACHE_DIR,
        PDF_TEXTS_DIR,
        LLM_CACHE_DIR,
        FIGURES_DIR,
        NETWORKS_DIR,
        REPORTS_DIR,
        PLOTLY_DIR,
        VOSVIEWER_DIR,
        TRIANGULATION_DIR,
        SOTA_DIR,
        OA_CORPUS_DIR,
        SPECTROSCOPY_DIR,
        IMPACT_EVOLUTION_DIR,
        POPULATION_ANALYSIS_DIR,
        POPULATION_SAMPLE_DIR,
        POPULATION_SAMPLE_CACHE_DIR,
        GAP_FILLER_CACHE_DIR,
        CROSSREF_EVENTS_CACHE_DIR,
        CITESPACE_DIR,
        SCREENING_CACHE_DIR,
        SCREENING_DIR,
        DISAMBIGUATION_CACHE_DIR,
        LEIDEN_DIR,
        BIB_ALT_TRI_DIR,
        KNOWLEDGE_MAP_DIR,
        RDM_DIR,
        LOGS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def clean_output() -> int:
    """Elimina todos los archivos dentro de OUTPUT_DIR, preservando directorios.

    Returns:
        Total de archivos eliminados.
    """
    logger = logging.getLogger("bibliometrico.config")
    if not OUTPUT_DIR.exists():
        return 0
    count = 0
    for f in OUTPUT_DIR.rglob("*"):
        if f.is_file():
            f.unlink()
            count += 1
    logger.info(f"Limpiado: output/ ({count} archivos)")
    return count


def clean_dirs() -> int:
    """Elimina archivos dentro de DATA_DIR y OUTPUT_DIR, preservando directorios.

    Returns:
        Total de archivos eliminados.
    """
    logger = logging.getLogger("bibliometrico.config")
    total = 0
    for root_dir in (DATA_DIR, OUTPUT_DIR):
        if not root_dir.exists():
            continue
        count = 0
        for f in root_dir.rglob("*"):
            if f.is_file():
                f.unlink()
                count += 1
        total += count
        logger.info(f"Limpiado: {root_dir.name}/ ({count} archivos)")
    return total


def clean_review() -> int:
    """Reset ENTRE REVISIONES: borra todo el estado generado preservando
    solo los inputs portables de la siguiente revision.

    Borra (para que ninguna informacion pase de una revision a otra):
      - data/enriched_articles.json (el analisis, no la propuesta)
      - todos los data/*_cache/ y demas estado en data/
      - todo output/ salvo output/inductive/

    Preserva (no se tocan):
      - output/inductive/   export del analisis de resumenes; input portable
                             de la revision, regenerarlo es caro
      - data/scimagojr.csv  dataset SJR externo (no es de la revision)
      - consolidado.csv y archivosIniciales/  viven en la raiz, fuera de
                             data/ y output/: este reset nunca los toca

    Returns:
        Total de archivos eliminados.
    """
    logger = logging.getLogger("bibliometrico.config")
    inductive_dir = (OUTPUT_DIR / "inductive").resolve()
    preserve_files = {SCIMAGO_CSV_PATH.resolve()}
    total = 0
    for root_dir in (DATA_DIR, OUTPUT_DIR):
        if not root_dir.exists():
            continue
        count = 0
        for f in root_dir.rglob("*"):
            if not f.is_file():
                continue
            rf = f.resolve()
            # Preservar todo el arbol output/inductive/ (incl. .cache, logs)
            if rf.parent == inductive_dir or inductive_dir in rf.parents:
                continue
            if rf in preserve_files:
                continue
            f.unlink()
            count += 1
        total += count
        logger.info(
            f"Reset revision: {root_dir.name}/ "
            f"({count} archivos eliminados)"
        )
    logger.info(
        "Reset revision completado. Preservados: output/inductive/ y "
        "data/scimagojr.csv (consolidado.csv y archivosIniciales/ intactos)."
    )
    return total


def count_review_state_files() -> int:
    """Cuenta los archivos que clean_review() eliminaria (para confirmar)."""
    inductive_dir = (OUTPUT_DIR / "inductive").resolve()
    preserve_files = {SCIMAGO_CSV_PATH.resolve()}
    n = 0
    for root_dir in (DATA_DIR, OUTPUT_DIR):
        if not root_dir.exists():
            continue
        for f in root_dir.rglob("*"):
            if not f.is_file():
                continue
            rf = f.resolve()
            if rf.parent == inductive_dir or inductive_dir in rf.parents:
                continue
            if rf in preserve_files:
                continue
            n += 1
    return n


# --- API Keys ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
KIMI_API_KEY = os.getenv("KIMI_API_KEY", "") or os.getenv("MOONSHOT_API_KEY", "")
ZAI_API_KEY = os.getenv("ZAI_API_KEY", "")
OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL", "")
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
ALTMETRIC_API_KEY = os.getenv("ALTMETRIC_API_KEY", "")
OPENCITATIONS_TOKEN = os.getenv("OPENCITATIONS_TOKEN", "")
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL", OPENALEX_EMAIL)

# --- CSV Parsing ---
CSV_SEPARATOR = ";"
CSV_ENCODING = "utf-8-sig"

# --- OpenAlex ---
OPENALEX_BASE_URL = "https://api.openalex.org"
OPENALEX_RATE_LIMIT = 10  # requests per second (polite pool)
OPENALEX_FUZZY_THRESHOLD = 85  # minimum rapidfuzz score for title match

# --- Crossref ---
CROSSREF_BASE_URL = "https://api.crossref.org"
CROSSREF_EMAIL = os.getenv("CROSSREF_EMAIL", OPENALEX_EMAIL)
CROSSREF_PLUS_API_TOKEN = os.getenv("CROSSREF_PLUS_API_TOKEN", "")
CROSSREF_RATE_LIMIT = 10
CROSSREF_FUZZY_THRESHOLD = 85

# --- Semantic Scholar ---
S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
S2_API_KEY = os.getenv("S2_API_KEY", "")
S2_RATE_LIMIT = 1  # 1 req/s con key (estable)
S2_FUZZY_THRESHOLD = 85

# --- Altmetric ---
ALTMETRIC_BASE_URL = "https://api.altmetric.com/v1"
ALTMETRIC_RATE_LIMIT = 1  # 1 req/s (free tier)

# --- OpenCitations ---
OPENCITATIONS_BASE_URL = "https://opencitations.net/index/api/v2"
OPENCITATIONS_META_URL = "https://api.opencitations.net/meta/v1"
OPENCITATIONS_RATE_LIMIT = 3  # 3 req/s

# --- Unpaywall ---
UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"
UNPAYWALL_RATE_LIMIT = 10  # 10 req/s

# --- Metadata Gap-Filler (Phase 1k) ---
EUROPE_PMC_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUROPE_PMC_RATE_LIMIT = 3  # 3 req/s (conservative)
DOAJ_BASE_URL = "https://doaj.org/api"
DOAJ_RATE_LIMIT = 2  # 2 req/s
NLM_CATALOG_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NLM_RATE_LIMIT = 3  # 3 req/s (NCBI without API key)
ISSN_PORTAL_BASE_URL = "https://portal.issn.org/resource/ISSN"
ISSN_RATE_LIMIT = 1  # 1 req/s (conservative)
GAP_FILLER_FUZZY_THRESHOLD = 85

# --- LLM ---
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
LLM_MAX_TOKENS = 2000
LLM_TEMPERATURE = 0.1
LLM_RATE_LIMIT = 5  # requests per second

# --- IMRaD Section Patterns ---
IMRAD_PATTERNS = {
    "introduction": [
        r"(?i)^[\s\d.]*introduction",
        r"(?i)^[\s\d.]*background",
        r"(?i)^[\s\d.]*literature\s+review",
    ],
    "methods": [
        r"(?i)^[\s\d.]*method(?:s|ology)?",
        r"(?i)^[\s\d.]*materials?\s+and\s+methods?",
        r"(?i)^[\s\d.]*experimental\s+(?:setup|design|procedure)",
        r"(?i)^[\s\d.]*proposed\s+(?:method|approach|framework|model)",
        r"(?i)^[\s\d.]*system\s+(?:design|architecture|model)",
    ],
    "results": [
        r"(?i)^[\s\d.]*results?",
        r"(?i)^[\s\d.]*results?\s+and\s+discussion",
        r"(?i)^[\s\d.]*experiment(?:s|al)?\s+results?",
        r"(?i)^[\s\d.]*findings",
        r"(?i)^[\s\d.]*performance\s+(?:evaluation|analysis|comparison)",
    ],
    "discussion": [
        r"(?i)^[\s\d.]*discussion",
        r"(?i)^[\s\d.]*analysis",
        r"(?i)^[\s\d.]*interpretation",
    ],
    "conclusion": [
        r"(?i)^[\s\d.]*conclusions?",
        r"(?i)^[\s\d.]*summary",
        r"(?i)^[\s\d.]*concluding\s+remarks",
        r"(?i)^[\s\d.]*future\s+work",
    ],
    "references": [
        r"(?i)^[\s\d.]*references?",
        r"(?i)^[\s\d.]*bibliography",
    ],
}

# --- Cue Words for Future Research & Limitations ---
FUTURE_RESEARCH_CUES = [
    "future research", "future work", "future studies", "further research",
    "further investigation", "further studies", "remains to be",
    "should be explored", "could be investigated", "warrants further",
    "promising direction", "open question", "yet to be determined",
    "needs further", "deserves further", "future direction",
]

LIMITATION_CUES = [
    "limitation", "limitations", "limited by", "shortcoming",
    "drawback", "constraint", "restricted to", "confined to",
    "weakness", "caveat", "however, this study", "despite these",
    "small sample", "limited sample", "generalizability",
    "should be interpreted with caution",
]

# --- Citation Classification (LLM) ---
# --- BERT / SciBERT ---
BERT_MODEL_NAME = "allenai/scibert_scivocab_uncased"
BERT_BATCH_SIZE = 32

# --- WordCloud ---
WORDCLOUD_MAX_WORDS = 200

# --- Interactive Charts ---
CHART_TOP_N = 15

CITATION_TYPES = ["organic", "perfunctory", "negative", "neutral"]
CITATION_PURPOSES = [
    "methodology", "theoretical_basis", "comparison",
    "data_source", "context", "gap_identification", "tool_usage",
]

# --- Bibliometrix Export Column Mapping ---
BIBLIOMETRIX_COLUMNS = {
    "AU": "authors",          # Authors (semicolon separated)
    "TI": "title",            # Title
    "SO": "publication_title", # Source
    "JI": "journal_abbrev",   # Journal Abbreviation
    "DT": "item_type",        # Document Type
    "DE": "manual_tags",      # Author Keywords
    "ID": "automatic_tags",   # Keywords Plus
    "AB": "abstract",         # Abstract
    "C1": "affiliations",     # Author Affiliations
    "RP": "corresponding",    # Corresponding Author
    "CR": "cited_references", # Cited References
    "TC": "cited_by_count",   # Times Cited
    "PY": "publication_year", # Year
    "VL": "volume",           # Volume
    "IS": "issue",            # Issue
    "PP": "pages",            # Pages
    "DI": "doi",              # DOI
    "SN": "issn",             # ISSN
    "LA": "language",         # Language
    "OA": "open_access",      # Open Access status
    "URL": "url",             # URL
}

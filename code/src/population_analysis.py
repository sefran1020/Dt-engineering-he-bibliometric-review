"""Phase 7: Population & Study Focus Analysis.

Analyses (all driven by LLM-extracted data from Phase 7a):
1. Population Category Distribution — bar chart
2. Population x Research Focus Heatmap — crosstab heatmap
3. Sankey: Population -> Focus -> Tool — flow diagram
4. Temporal Evolution by Population — stacked area chart
5. Research Design by Population — bubble chart
6. Research Focus Radar by Population — radar/polar chart
7. Research Focus Distribution — bar chart (NEW)
8. Tools/Interventions Distribution — bar chart (NEW)
9. Sample Size Distribution — histogram + box plot
10. Geographic Distribution — bar chart
11. Discipline Distribution — bar chart
12. Wellbeing Constructs Distribution — bar chart (NEW)
13. Analytical Methods Distribution — bar chart (NEW)
14. Modality Distribution — donut chart (NEW)
15. Vulnerability Conditions — bar chart (NEW)

Plus: population_analysis_report.md and population_analysis_data.json
"""
from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config import POPULATION_ANALYSIS_DIR, ARCHIVOS_INICIALES_DIR
from src.utils import save_json

logger = logging.getLogger("bibliometrico.population_analysis")

# ---------------------------------------------------------------------------
# Research designs (domain-agnostic, kept from original)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Research Focus categorization (domain-agnostic patterns)
# Derives broad thematic categories from free-text research_focus descriptions.
# Ordered by specificity: more specific patterns first.
# ---------------------------------------------------------------------------

_FOCUS_CATEGORY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("Professional Development", re.compile(
        r"professional\s+develop|faculty\s+develop|teacher\s+train|"
        r"staff\s+(?:develop|train)|capacity\s+(?:build|need)|"
        r"educator\s+prepar|training\s+program|"
        r"pd\s+program|teacher\s+competency",
        re.IGNORECASE)),
    ("Curriculum Design & Integration", re.compile(
        r"curricul\w*\s+(?:design|develop|integrat|framework|reform|reorient|embed|map|align|audit)|"
        r"program(?:me)?\s+design|course\s+design|syllabus|degree\s+program|study\s+program|"
        r"embedding\s+|mainstream|whole[\s-]institution|"
        r"integrat\w+\s+(?:into|in\b|of\b)|reorient",
        re.IGNORECASE)),
    ("Perceptions & Attitudes", re.compile(
        r"perception|attitude|belief|awareness|opinion|"
        r"view(?:s|point)|consciousness|readiness|"
        r"self[\s-]perceived",
        re.IGNORECASE)),
    ("Competencies & Skills", re.compile(
        r"competenc|(?:green\s+)?skill|literac|capabilit|self[\s-]efficacy|"
        r"key\s+competenc|sustainability\s+competenc|"
        r"21st[\s.-]?century\s+skill",
        re.IGNORECASE)),
    ("Assessment & Evaluation", re.compile(
        r"assess(?:ing|ment)|evaluat(?:ing|ion)\s+(?:of|the)|"
        r"measur(?:ing|ement)\s+(?:of|the|sustain)|"
        r"scale\s+(?:develop|to\s+measur|validat)|instrument\s+(?:develop|validat)|"
        r"benchmark|indicator\s+|validat(?:ing|ion)",
        re.IGNORECASE)),
    ("Teaching Methods & Pedagogy", re.compile(
        r"teach(?:ing)?\s+(?:method|approach|practice|strateg|and\s+learn|format|innovation)|"
        r"pedagog|didactic|"
        r"instruction(?:al)?\s+(?:design|approach|method|deliver)|"
        r"learning\s+approach|active\s+learn|"
        r"cooperative\s+learn|collaborative\s+learn|"
        r"flipped\s+|blended\s+learn|learner[\s-]cent",
        re.IGNORECASE)),
    ("Technology & Digital Learning", re.compile(
        r"technolog\w*\s+(?:enhanced|integrat|based)|"
        r"digital\s+(?:learn|education|tool|material)|e[\s-]learn|"
        r"online\s+(?:learn|course|education)|virtual\s+|"
        r"\bAI[\s-]|augmented\s+reality|game[\s-]based|"
        r"simulat|MOOC|gamif|video[\s-]based|\bICT\b|"
        r"serious\s+game|smart\s+campus",
        re.IGNORECASE)),
    ("Learning Outcomes & Effectiveness", re.compile(
        r"learning\s+(?:outcome|effect)|"
        r"knowledge\s+(?:gain|acqui|understand|and\s+practice)|"
        r"academic\s+achiev|effectiveness\s+of|"
        r"(?:impact|effect)\s+(?:of|on)\s+(?:a\s+)?(?:\w+\s+){0,3}"
        r"(?:program|course|intervention|education)",
        re.IGNORECASE)),
    ("Behavior & Engagement", re.compile(
        r"behavio(?:u)?r|(?:student\s+)?engagement|participation|motivation|"
        r"pro[\s-]environ|sustainable\s+(?:behavio|consumption|action|practice|energy)|"
        r"long[\s-]term\s+meaning",
        re.IGNORECASE)),
    ("Institutional Policy & Strategy", re.compile(
        r"institution(?:al)?\s+(?:approach|polic|strateg|role|transform|manage)|"
        r"(?:universit\w*|higher\s+education)\s+(?:role|strateg|contribut|polic|foster|transition|governance)|"
        r"governance|environmental\s+manage|strategic\s+plan|"
        r"university\s+(?:management|leadership|governance|administration)|"
        r"regional\s+transition",
        re.IGNORECASE)),
    ("Framework & Model Development", re.compile(
        r"(?:develop|propos|design)\w*\s+(?:a\s+)?(?:framework|model|scale|hierarchy|methodolog)|"
        r"conceptual\s+(?:framework|model)|theoretical\s+(?:framework|model)|"
        r"mapping\s+tool|hierarchical\s+methodolog",
        re.IGNORECASE)),
    ("Experiential & Project-Based Learning", re.compile(
        r"experiential|service[\s-]learn|project[\s-]based|problem[\s-]based|"
        r"challenge[\s-](?:based|driven)|design[\s-]think|"
        r"field[\s-](?:work|study)|community[\s-]engag|hands[\s-]on|"
        r"practicum|inquiry[\s-](?:based|perspect)|transformative\s+learn",
        re.IGNORECASE)),
    ("Interdisciplinary & Systems Thinking", re.compile(
        r"interdisciplin|transdisciplin|cross[\s-]disciplin|"
        r"multi[\s-]disciplin|holistic|systems\s+think|"
        r"complexity|wicked\s+problem|interdependenc",
        re.IGNORECASE)),
    ("Review & Bibliometric Analysis", re.compile(
        r"(?:systematic|literature|scoping)\s+review|"
        r"meta[\s-]analysis|bibliometric|"
        r"(?:content|document|comparative|critical)\s+analysis|"
        r"status\s+(?:of|and)|current\s+state|mapping\s+(?:study|analysis)",
        re.IGNORECASE)),
    ("Entrepreneurship & Innovation", re.compile(
        r"entrepreneur|eco[\s-]innovation|"
        r"social\s+enterprise|startup|"
        r"business\s+model|green\s+business|"
        r"innovation\s+(?:management|strategy|process|ecosystem|policy)",
        re.IGNORECASE)),
]


def _build_pattern_from_outcome(raw_text: str) -> re.Pattern | None:
    """Generate a regex pattern from a PICO outcome description.

    Splits the text into key phrases (by 'and'/',') and builds
    flexible regex alternatives from multi-word terms.
    Allows up to 2 intervening words between key terms for flexibility.
    """
    stopwords = {"and", "or", "of", "the", "a", "an", "in", "for", "to", "with",
                 "as", "by", "both", "are", "is", "be", "its", "their"}
    # Gap pattern: allows 0-2 intervening words between key terms
    _GAP = r"(?:\s+\w+){0,2}\s+"
    raw_lower = raw_text.lower().strip()

    # Split into sub-phrases by "and" / ","
    sub_phrases = re.split(r'\s+and\s+|,\s*', raw_lower)
    alternatives = []

    for phrase in sub_phrases:
        words = [w.strip() for w in phrase.split() if w.strip() not in stopwords and len(w.strip()) > 2]
        if not words:
            continue
        if len(words) >= 2:
            # Build pattern with flexible gaps between content words
            alt = _GAP.join(re.escape(w) for w in words[:3])
            alternatives.append(alt)
            # Also add reversed pair for 2-word phrases
            if len(words) == 2:
                alternatives.append(_GAP.join(re.escape(w) for w in reversed(words)))
        else:
            # Single significant word — only if it's specific enough (>5 chars)
            if len(words[0]) > 5:
                alternatives.append(re.escape(words[0]))

    if not alternatives:
        return None

    pattern_str = "|".join(alternatives)
    try:
        return re.compile(pattern_str, re.IGNORECASE)
    except re.error:
        return None


def _load_domain_focus_patterns() -> list[tuple[str, re.Pattern]]:
    """Domain-specific focus patterns derived from the protocol OUTCOME.

    Fuente UNICA agnostica: ``src.review_protocol.load_protocol().outcome_items()``
    (v2-native; sigue la misma resolucion de archivo/env REVIEW_PROTOCOL_PATH
    que Fase 7a/8). NO lee propuestaRevision.txt directo ni asume dominio ni
    duplica parsers (contrato agnostico). Devuelve [] si no hay OUTCOME.
    """
    try:
        from src.review_protocol import load_protocol
        outcomes = load_protocol().outcome_items()
    except Exception as e:
        logger.debug(f"outcome_items() unavailable: {e}")
        return []

    if not outcomes:
        return []

    patterns = []
    for label, raw_text in outcomes:
        pattern = _build_pattern_from_outcome(raw_text)
        if pattern:
            patterns.append((label, pattern))
            logger.debug(f"Domain focus pattern: '{label}' -> {pattern.pattern}")

    if patterns:
        logger.info(
            f"Loaded {len(patterns)} domain focus patterns from protocol OUTCOME"
        )

    return patterns


# Module-level cache for focus patterns (lazy loaded once)
_cached_focus_patterns: list[tuple[str, re.Pattern]] | None = None


def _get_focus_patterns() -> list[tuple[str, re.Pattern]]:
    """Get combined focus patterns: domain-specific (priority) + generic.

    Uses module-level cache to load domain patterns only once.
    """
    global _cached_focus_patterns
    if _cached_focus_patterns is None:
        domain_patterns = _load_domain_focus_patterns()
        _cached_focus_patterns = domain_patterns + _FOCUS_CATEGORY_PATTERNS
    return _cached_focus_patterns


def _derive_focus_category(focus_text: str) -> str:
    """Derive a broad thematic category from a free-text research_focus.

    Matches against domain-specific patterns first (if available), then
    generic patterns. Returns the first matching category or 'Other Research Focus'.
    """
    if not focus_text or not isinstance(focus_text, str):
        return "Other Research Focus"
    for category_name, pattern in _get_focus_patterns():
        if pattern.search(focus_text):
            return category_name
    return "Other Research Focus"


# ---------------------------------------------------------------------------
# Tool name normalization for better aggregation
# ---------------------------------------------------------------------------

def _normalize_tool_counter(counter: Counter) -> Counter:
    """Merge similar tool/intervention names for better chart aggregation.

    Uses: containment check, suffix stripping, and fuzzy matching.
    Most frequent form becomes the canonical name.
    """
    import difflib

    if not counter:
        return counter

    # Sort by frequency (most common = canonical form)
    items = sorted(counter.keys(), key=lambda x: counter[x], reverse=True)

    def _norm(name: str) -> str:
        """Strip parentheticals and common suffixes for comparison."""
        n = re.sub(r'\s*\([^)]*\)\s*', ' ', name.lower()).strip()
        n = re.sub(
            r'\s+(?:methodology|approach|design|method|technique|'
            r'framework|strategy|tool|instrument|platform|software|analysis)$',
            '', n,
        )
        # Normalize plurals
        if n.endswith('ies'):
            n = n[:-3] + 'y'
        elif n.endswith('ses'):
            n = n[:-2]
        elif n.endswith('s') and not n.endswith('ss'):
            n = n[:-1]
        return n.strip()

    merge_map: dict[str, str] = {}

    for i, tool_a in enumerate(items):
        if tool_a in merge_map:
            continue
        a_norm = _norm(tool_a)

        for tool_b in items[i + 1:]:
            if tool_b in merge_map:
                continue
            b_norm = _norm(tool_b)

            # Containment: if one is substring of the other → merge
            # (require min 4 chars to avoid false positives like "q" in "questionnaire")
            shorter = min(len(a_norm), len(b_norm))
            if shorter >= 4 and (a_norm in b_norm or b_norm in a_norm):
                merge_map[tool_b] = tool_a
                continue

            # Fuzzy match at 0.75 threshold (lower than the default 0.85)
            ratio = difflib.SequenceMatcher(None, a_norm, b_norm).ratio()
            if ratio >= 0.75:
                merge_map[tool_b] = tool_a

    if merge_map:
        n_merged = len(merge_map)
        logger.debug(f"Tool normalization: merged {n_merged} variants")

    # Apply merges
    merged = Counter()
    for tool, count in counter.items():
        canonical = merge_map.get(tool, tool)
        merged[canonical] += count

    return merged


RESEARCH_DESIGN_PATTERNS: dict[str, list[re.Pattern]] = {
    "Experimental": [
        re.compile(
            r"\b(?:experiment(?:al)?(?:\s+(?:design|study|research|group)))"
            r"|(?:randomized\s+control)"
            r"|(?:RCT\b)"
            r"|(?:control\s+group)"
            r"|(?:treatment\s+(?:group|condition))"
            r"|(?:pre[\s-]*test[\s-]*post[\s-]*test)",
            re.IGNORECASE,
        ),
    ],
    "Quasi-experimental": [
        re.compile(
            r"\b(?:quasi[\s-]*experiment(?:al)?)"
            r"|(?:non[\s-]*(?:random|equivalent)\s+(?:control|group))",
            re.IGNORECASE,
        ),
    ],
    "Survey": [
        re.compile(
            r"\b(?:survey(?:\s+(?:study|research|design|method|instrument))?)"
            r"|(?:questionnaire(?:\s+(?:study|survey|based)))"
            r"|(?:Likert\s+scale)"
            r"|(?:cross[\s-]*sectional\s+(?:study|survey|design))",
            re.IGNORECASE,
        ),
    ],
    "Case Study": [
        re.compile(
            r"\b(?:case\s+stud(?:y|ies))",
            re.IGNORECASE,
        ),
    ],
    "Mixed Methods": [
        re.compile(
            r"\b(?:mixed[\s-]*method)"
            r"|(?:multi[\s-]*method)"
            r"|(?:quantitative\s+and\s+qualitative)"
            r"|(?:qualitative\s+and\s+quantitative)",
            re.IGNORECASE,
        ),
    ],
    "Qualitative": [
        re.compile(
            r"\b(?:qualitative\s+(?:study|research|design|method|approach|analysis|data))"
            r"|(?:thematic\s+analysis)"
            r"|(?:grounded\s+theory)"
            r"|(?:phenomenolog(?:y|ical))"
            r"|(?:ethnograph(?:y|ic))"
            r"|(?:narrative\s+(?:analysis|inquiry|research))",
            re.IGNORECASE,
        ),
    ],
    "Quantitative": [
        re.compile(
            r"\b(?:quantitative\s+(?:study|research|design|method|approach|analysis|data))"
            r"|(?:statistical\s+analysis)"
            r"|(?:regression\s+analysis)"
            r"|(?:ANOVA|t[\s-]*test|chi[\s-]*square)",
            re.IGNORECASE,
        ),
    ],
    "Action Research": [
        re.compile(
            r"\b(?:action\s+research)"
            r"|(?:design[\s-]*based\s+research)"
            r"|(?:participatory\s+(?:action|research))",
            re.IGNORECASE,
        ),
    ],
    "Content Analysis": [
        re.compile(
            r"\b(?:content\s+analysis)"
            r"|(?:textual\s+analysis)"
            r"|(?:discourse\s+analysis)",
            re.IGNORECASE,
        ),
    ],
    "Systematic Review": [
        re.compile(
            r"\b(?:systematic\s+(?:review|literature\s+review))"
            r"|(?:meta[\s-]*analysis)"
            r"|(?:scoping\s+review)"
            r"|(?:bibliometric\s+(?:analysis|review|study))"
            r"|(?:PRISMA)",
            re.IGNORECASE,
        ),
    ],
    "Interview-based": [
        re.compile(
            r"\b(?:interview(?:s|[\s-]*based)?(?:\s+(?:study|data|method)))"
            r"|(?:semi[\s-]*structured\s+interview)"
            r"|(?:focus\s+group)",
            re.IGNORECASE,
        ),
    ],
}


# ---------------------------------------------------------------------------
# Text extraction helper (for research design classification)
# ---------------------------------------------------------------------------

def _get_searchable_text(article: dict) -> str:
    """Extract combined text from article for regex classification."""
    parts = []
    title = article.get("title", "")
    if title and isinstance(title, str):
        parts.append(title)
    for field in ("abstract", "abstract_raw"):
        val = article.get(field)
        if val and isinstance(val, str):
            parts.append(val)
            break
    for kw_field in ("manual_tags", "automatic_tags", "author_keywords",
                      "keywords_plus", "openalex_keywords"):
        val = article.get(kw_field)
        if isinstance(val, str) and val:
            parts.append(val)
        elif isinstance(val, list):
            parts.append(" ".join(str(k) for k in val))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Population inference from keywords (fallback for "Not Specified")
# ---------------------------------------------------------------------------
# Tiered regex patterns ordered by specificity. First match wins.
# Labels are compatible with existing LLM-assigned population categories.

_POPULATION_INFERENCE_PATTERNS: list[tuple[str, re.Pattern]] = [
    # --- Tier 1: Discipline-specific students ---
    ("Engineering Students",
     re.compile(r"engineering\s+(?:student|education|program)", re.I)),
    ("Medical Students",
     re.compile(r"(?:medical|medicine)\s+(?:student|education)", re.I)),
    ("Nursing Students",
     re.compile(r"nursing\s+(?:student|education)", re.I)),
    ("Business Students",
     re.compile(r"(?:business|management)\s+(?:student|education)", re.I)),
    ("Science Students",
     re.compile(r"(?:science|STEM)\s+(?:student|education)", re.I)),

    # --- Tier 2: Level-specific students ---
    ("Undergraduate Students",
     re.compile(r"\bundergraduate\b", re.I)),
    ("Graduate Students",
     re.compile(r"\b(?:graduate\s+student|postgraduate)", re.I)),
    ("Vocational Students",
     re.compile(r"vocational\s+(?:student|education|training)", re.I)),
    ("Secondary Students",
     re.compile(r"(?:secondary|high\s+school)\s+(?:student|education)", re.I)),
    ("Primary Students",
     re.compile(r"(?:primary|elementary)\s+(?:student|education|school)", re.I)),

    # --- Tier 3: Teachers & faculty ---
    ("Pre-Service Teachers",
     re.compile(r"pre[\s-]?service\s+teacher", re.I)),
    ("In-Service Teachers",
     re.compile(r"in[\s-]?service\s+teacher", re.I)),
    ("Teacher Educators",
     re.compile(r"teacher\s+educat(?:or|ion)", re.I)),
    ("University Faculty",
     re.compile(r"(?:university|college)\s+(?:faculty|lecturer|instructor|professor)", re.I)),

    # --- Tier 4: Institutional ---
    ("Higher Education Institutions",
     re.compile(r"institutional\s+(?:policy|strateg|sustainab|transform|assessment)", re.I)),

    # --- Tier 5: Professionals ---
    ("Healthcare Professionals",
     re.compile(r"healthcare\s+(?:professional|practitioner|worker)", re.I)),
    ("Industry Professionals",
     re.compile(r"(?:industry|corporate)\s+(?:professional|practitioner|employee)", re.I)),

    # --- Tier 6: Generic education actors ---
    ("Higher Education Students",
     re.compile(r"higher\s+education\s+(?:student|context|learning|course|curricul)", re.I)),
    ("Educators",
     re.compile(r"\b(?:educator|teaching\s+staff|academic\s+staff)\b", re.I)),
    ("Students",
     re.compile(
         r"\b(?:student|learner)\s+(?:perception|attitude|engagement|learning|outcome)",
         re.I)),

    # --- Tier 7: Safety net (broad context) ---
    ("Higher Education Context",
     re.compile(
         r"(?:higher\s+education|universit(?:y|ies)|college|campus)\b", re.I)),
    ("Educational Context",
     re.compile(r"\beducation(?:al)?\b", re.I)),
]


def _infer_population_from_keywords(article: dict) -> str | None:
    """Infer population category from keywords and OpenAlex metadata.

    Used as fallback when LLM assigns "Not Specified".
    Returns the first matching category label or None.
    """
    # Start with standard searchable text (title + abstract + keywords)
    text = _get_searchable_text(article)

    # Augment with OpenAlex topics and concepts
    extra_parts: list[str] = []
    topics = article.get("topics")
    if isinstance(topics, list):
        for t in topics:
            if isinstance(t, dict):
                for key in ("name", "subfield"):
                    val = t.get(key)
                    if val and isinstance(val, str):
                        extra_parts.append(val)

    concepts = article.get("concepts")
    if isinstance(concepts, list):
        for c in concepts:
            if isinstance(c, dict):
                level = c.get("level", 99)
                score = c.get("score", 0)
                if level <= 1 and score >= 0.3:
                    name = c.get("name") or c.get("display_name")
                    if name and isinstance(name, str):
                        extra_parts.append(name)

    if extra_parts:
        text = text + " " + " ".join(extra_parts)

    if not text.strip():
        return None

    for label, pattern in _POPULATION_INFERENCE_PATTERNS:
        if pattern.search(text):
            return label

    return None


def classify_research_design(article: dict) -> list[str]:
    """Classify research design/methodology. Multi-label."""
    text = _get_searchable_text(article)
    if not text:
        return []
    matched = []
    for design, patterns in RESEARCH_DESIGN_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                matched.append(design)
                break
    return matched


# ---------------------------------------------------------------------------
# Dynamic color palette
# ---------------------------------------------------------------------------

def _get_colors(n: int) -> list[str]:
    """Generate n distinct colors from combined qualitative palettes."""
    import plotly.express as px
    palette = (
        list(px.colors.qualitative.Set3)
        + list(px.colors.qualitative.Pastel)
        + list(px.colors.qualitative.Dark24)
    )
    return [palette[i % len(palette)] for i in range(n)]


# ---------------------------------------------------------------------------
# Article enrichment (LLM-first)
# ---------------------------------------------------------------------------

def enrich_articles(articles: list[dict]) -> dict:
    """Add classification fields from LLM data (Phase 7a) to each article.

    - population_categories: from LLM population_category
    - research_focus_tags: from LLM research_focus
    - tools_identified: from LLM tools_or_interventions
    - research_design: from regex (domain-agnostic)

    Returns summary statistics dict.
    """
    stats = {
        "total": len(articles),
        "population_categories": Counter(),
        "research_focus": Counter(),
        "tools": Counter(),
        "designs": Counter(),
        "n_with_llm_data": 0,
        "population_source": Counter(),
        "wellbeing_constructs": Counter(),
        "analytical_methods": Counter(),
        "modality": Counter(),
        "vulnerability_conditions": Counter(),
    }

    for art in articles:
        pop = art.get("population_sample")
        has_llm = (
            pop and isinstance(pop, dict)
            and pop.get("extraction_status") == "ok"
        )

        if has_llm:
            stats["n_with_llm_data"] += 1

        # Population categories (LLM-first, keyword fallback)
        if has_llm and pop.get("population_category"):
            cat = pop["population_category"]
            if cat != "Not Specified":
                categories = [cat]
                art["population_category_source"] = "llm"
            else:
                inferred = _infer_population_from_keywords(art)
                if inferred:
                    categories = [inferred]
                    art["population_category_source"] = "keyword_inference"
                else:
                    categories = ["Not Specified"]
                    art["population_category_source"] = "none"
        else:
            inferred = _infer_population_from_keywords(art)
            if inferred:
                categories = [inferred]
                art["population_category_source"] = "keyword_inference"
            else:
                categories = ["Not Specified"]
                art["population_category_source"] = "none"
        art["population_categories"] = categories

        # Research focus — use categorical label, not free text
        if has_llm:
            # Prefer LLM-provided category (Phase 7a v2+), else derive from free text
            rfc = pop.get("research_focus_category")
            if rfc and isinstance(rfc, str) and rfc.lower() not in (
                "null", "n/a", "none", "not specified", "other", ""
            ):
                focus_tags = [rfc]
            elif pop.get("research_focus"):
                derived = _derive_focus_category(pop["research_focus"])
                focus_tags = [derived]
            else:
                focus_tags = []
        else:
            focus_tags = []
        art["research_focus_tags"] = focus_tags

        # Tools/interventions
        if has_llm and pop.get("tools_or_interventions"):
            tools = pop["tools_or_interventions"]
            if isinstance(tools, list):
                tools_list = [t for t in tools if t]
            else:
                tools_list = []
        else:
            tools_list = []
        art["tools_identified"] = tools_list

        # Research design: regex-based (domain-agnostic)
        designs = classify_research_design(art)
        art["research_design"] = designs

        stats["population_source"][art["population_category_source"]] += 1
        for c in categories:
            stats["population_categories"][c] += 1
        for f in focus_tags:
            stats["research_focus"][f] += 1
        for t in tools_list:
            stats["tools"][t] += 1

        # Extended population characterization
        if has_llm:
            for wc in (pop.get("wellbeing_constructs") or []):
                if wc:
                    stats["wellbeing_constructs"][wc] += 1
            for am in (pop.get("analytical_methods") or []):
                if am:
                    stats["analytical_methods"][am] += 1
            modality_val = pop.get("modality")
            if modality_val:
                stats["modality"][modality_val] += 1
            for vc in (pop.get("vulnerability_conditions") or []):
                if vc:
                    stats["vulnerability_conditions"][vc] += 1

        for d in designs:
            stats["designs"][d] += 1

    src = stats["population_source"]
    logger.info(
        "Population sources: llm=%d, keyword_inference=%d, none=%d",
        src.get("llm", 0), src.get("keyword_inference", 0), src.get("none", 0),
    )
    return stats


# ---------------------------------------------------------------------------
# Manual review list
# ---------------------------------------------------------------------------

def generate_manual_review_list(articles: list[dict], output_dir: Path) -> dict:
    """Generate MD and CSV files listing articles needing manual review."""
    unclassified = []
    for art in articles:
        categories = art.get("population_categories", [])
        pop = art.get("population_sample", {})
        low_confidence = (
            isinstance(pop, dict)
            and pop.get("extraction_status") == "ok"
            and pop.get("confidence") == "low"
        )
        if categories != ["Not Specified"] and not low_confidence:
            continue
        key = art.get("key", art.get("id", "unknown"))
        title = art.get("title", "N/A")
        abstract = ""
        for field in ("abstract", "abstract_raw"):
            val = art.get(field)
            if val and isinstance(val, str):
                abstract = val[:300]
                break
        keywords = ""
        for kw_field in ("manual_tags", "automatic_tags", "author_keywords",
                         "keywords_plus", "openalex_keywords"):
            val = art.get(kw_field)
            if isinstance(val, str) and val:
                keywords = val
                break
            elif isinstance(val, list) and val:
                keywords = "; ".join(str(k) for k in val)
                break
        unclassified.append({
            "key": key,
            "title": title,
            "abstract_preview": abstract,
            "keywords": keywords,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"unclassified_count": len(unclassified)}

    if not unclassified:
        logger.info("No unclassified articles — skipping manual review list.")
        return stats

    md_path = output_dir / "manual_review_unclassified.md"
    md_lines = [
        "# Manual Review: Unclassified Articles",
        "",
        f"**Total articles for review**: {len(unclassified)}",
        "",
        "These articles have no population category assigned by the LLM extraction.",
        "Review each entry and assess whether population data can be determined.",
        "",
        "| # | Key | Title | Keywords | Abstract Preview |",
        "|---|-----|-------|----------|------------------|",
    ]
    for i, item in enumerate(unclassified, 1):
        title = item["title"].replace("|", "\\|")
        kw = item["keywords"].replace("|", "\\|")
        abstract = item["abstract_preview"].replace("|", "\\|").replace("\n", " ")
        md_lines.append(f"| {i} | {item['key']} | {title} | {kw} | {abstract} |")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info(f"Manual review MD saved: {md_path}")
    stats["md_path"] = str(md_path)

    csv_path = output_dir / "manual_review_unclassified.csv"
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["key", "title", "keywords", "abstract_preview",
                             "suggested_category", "notes"],
            )
            writer.writeheader()
            for item in unclassified:
                writer.writerow({
                    "key": item["key"],
                    "title": item["title"],
                    "keywords": item["keywords"],
                    "abstract_preview": item["abstract_preview"],
                    "suggested_category": "",
                    "notes": "",
                })
        logger.info(f"Manual review CSV saved: {csv_path}")
        stats["csv_path"] = str(csv_path)
    except PermissionError:
        logger.warning(f"CSV file locked: {csv_path} — MD file is available")

    return stats


# ---------------------------------------------------------------------------
# Plotly helpers
# ---------------------------------------------------------------------------

def _save_plotly_figure(fig, output_dir: Path, name: str) -> int:
    """Save Plotly figure as HTML and optionally PNG. Returns chart count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts = 0

    html_path = output_dir / f"{name}.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    logger.info(f"Saved: {html_path}")
    charts += 1

    try:
        png_path = output_dir / f"{name}.png"
        fig.write_image(str(png_path), width=1600, height=1000, scale=2)
        logger.info(f"Saved: {png_path}")
        charts += 1
    except (ValueError, ImportError, OSError) as e:
        logger.warning(f"PNG export failed (install kaleido): {e}")

    return charts


def _top_n_with_other(counter: Counter, n: int = 15) -> Counter:
    """Return top-N items, aggregating the rest as 'Other'."""
    top = counter.most_common(n)
    other = sum(c for _, c in counter.most_common()[n:])
    result = Counter(dict(top))
    if other > 0:
        result["Other"] = other
    return result


# ---------------------------------------------------------------------------
# Analysis 1: Population Category Distribution
# ---------------------------------------------------------------------------

def analyze_population_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of population category distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        for cat in art.get("population_categories", []):
            counter[cat] += 1

    if not counter:
        return {"status": "no_data"}

    display = _top_n_with_other(counter, n=20)
    sorted_items = display.most_common()
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    total = len(articles)
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 30 + 100)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    fig.update_layout(
        title="Population Category Distribution",
        xaxis_title="Number of Articles",
        yaxis_title="Population Category",
        height=height,
        margin=dict(l=300, r=50, t=80, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "population_distribution")

    return {
        "status": "ok",
        "distribution": dict(counter.most_common()),
        "total_articles": total,
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 2: Population x Research Focus Heatmap
# ---------------------------------------------------------------------------

def analyze_population_focus_heatmap(articles: list[dict], output_dir: Path) -> dict:
    """Heatmap of population category vs research focus."""
    import plotly.graph_objects as go

    crosstab: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pop_counts = Counter()
    focus_counts = Counter()

    for art in articles:
        categories = art.get("population_categories", [])
        focus_tags = art.get("research_focus_tags", [])
        if not focus_tags:
            continue
        for cat in categories:
            pop_counts[cat] += 1
            for focus in focus_tags:
                crosstab[cat][focus] += 1
                focus_counts[focus] += 1

    if not crosstab:
        return {"status": "no_data"}

    # Top populations and foci
    top_pops = [p for p, _ in pop_counts.most_common(10)]
    top_foci = [f for f, _ in focus_counts.most_common(15)]

    z = []
    for pop in top_pops:
        row = [crosstab[pop].get(f, 0) for f in top_foci]
        z.append(row)

    # Truncate long labels
    x_labels = [f[:50] + "..." if len(f) > 50 else f for f in top_foci]
    y_labels = [p[:40] + "..." if len(p) > 40 else p for p in top_pops]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        colorscale="YlOrRd",
        text=z,
        texttemplate="%{text}",
        textfont=dict(size=9),
        hovertemplate="Population: %{y}<br>Research Focus: %{x}<br>Count: %{z}<extra></extra>",
    ))

    fig.update_layout(
        title="Population Category vs Research Focus (Top combinations)",
        xaxis_title="Research Focus",
        yaxis_title="Population Category",
        height=max(500, len(top_pops) * 40 + 200),
        margin=dict(l=300, r=50, t=80, b=250),
        xaxis=dict(tickangle=-45),
    )

    charts = _save_plotly_figure(fig, output_dir, "population_focus_heatmap")

    return {
        "status": "ok",
        "crosstab_size": f"{len(top_pops)}x{len(top_foci)}",
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 3: Sankey — Population -> Focus -> Tool
# ---------------------------------------------------------------------------

def analyze_sankey_population_focus_tool(articles: list[dict], output_dir: Path) -> dict:
    """Sankey diagram: population -> research focus -> tool/intervention."""
    import plotly.graph_objects as go

    flow_pop_focus: Counter = Counter()
    flow_focus_tool: Counter = Counter()

    for art in articles:
        categories = art.get("population_categories", [])
        focus_tags = art.get("research_focus_tags", [])
        tools = art.get("tools_identified", [])

        for cat in categories:
            for focus in focus_tags:
                flow_pop_focus[(cat, focus)] += 1
        for focus in focus_tags:
            for tool in tools:
                flow_focus_tool[(focus, tool)] += 1

    if not flow_pop_focus and not flow_focus_tool:
        return {"status": "no_data"}

    # Top-8 per layer
    pop_totals = Counter()
    for (pop, _), c in flow_pop_focus.items():
        pop_totals[pop] += c
    top_pops = set(p for p, _ in pop_totals.most_common(8))

    focus_totals = Counter()
    for (_, focus), c in flow_pop_focus.items():
        focus_totals[focus] += c
    for (focus, _), c in flow_focus_tool.items():
        focus_totals[focus] += c
    top_foci = set(f for f, _ in focus_totals.most_common(8))

    tool_totals = Counter()
    for (_, tool), c in flow_focus_tool.items():
        tool_totals[tool] += c
    top_tools = set(t for t, _ in tool_totals.most_common(8))

    # Build unique node labels
    all_pops = sorted(p for p in top_pops)
    all_foci = sorted(f for f in top_foci)
    all_tools = sorted(t for t in top_tools)

    node_labels = all_pops + all_foci + all_tools
    # Truncate for display
    node_display = [l[:40] + "..." if len(l) > 40 else l for l in node_labels]
    node_idx = {label: i for i, label in enumerate(node_labels)}

    n_pops = len(all_pops)
    n_foci = len(all_foci)
    n_tools = len(all_tools)

    pop_colors = ["rgba(31, 119, 180, 0.8)"] * n_pops
    focus_colors = ["rgba(44, 160, 44, 0.8)"] * n_foci
    tool_colors = ["rgba(214, 39, 40, 0.8)"] * n_tools
    node_colors = pop_colors + focus_colors + tool_colors

    sources, targets, values = [], [], []
    min_flow = max(2, len(articles) // 50)

    for (pop, focus), count in flow_pop_focus.items():
        if count >= min_flow and pop in node_idx and focus in node_idx:
            sources.append(node_idx[pop])
            targets.append(node_idx[focus])
            values.append(count)

    for (focus, tool), count in flow_focus_tool.items():
        if count >= min_flow and focus in node_idx and tool in node_idx:
            sources.append(node_idx[focus])
            targets.append(node_idx[tool])
            values.append(count)

    if not sources:
        return {"status": "no_data", "reason": "flows below threshold"}

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=node_display,
            color=node_colors,
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color="rgba(200, 200, 200, 0.4)",
        ),
    ))

    fig.update_layout(
        title="Flow: Population -> Research Focus -> Tool/Intervention",
        height=700,
        font_size=11,
    )

    charts = _save_plotly_figure(fig, output_dir, "sankey_population_focus_tool")

    return {
        "status": "ok",
        "n_flows": len(sources),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 4: Temporal Evolution by Population (Stacked Area)
# ---------------------------------------------------------------------------

def analyze_temporal_evolution(articles: list[dict], output_dir: Path) -> dict:
    """Stacked area chart of population categories over time."""
    import plotly.graph_objects as go

    year_pop: defaultdict[int, Counter] = defaultdict(Counter)
    for art in articles:
        year = art.get("publication_year") or art.get("year")
        if not year:
            continue
        try:
            year = int(year)
        except (ValueError, TypeError):
            continue
        if year < 2000 or year > 2026:
            continue
        for cat in art.get("population_categories", []):
            year_pop[year][cat] += 1

    if not year_pop:
        return {"status": "no_data"}

    years = sorted(year_pop.keys())
    pop_totals = Counter()
    for counts in year_pop.values():
        pop_totals.update(counts)
    ordered_pops = [p for p, _ in pop_totals.most_common(15)]

    colors = _get_colors(len(ordered_pops))

    fig = go.Figure()
    for i, pop in enumerate(ordered_pops):
        y_vals = [year_pop[yr].get(pop, 0) for yr in years]
        fig.add_trace(go.Scatter(
            x=years,
            y=y_vals,
            name=pop[:35],
            mode="lines",
            stackgroup="one",
            line=dict(width=0.5),
            fillcolor=colors[i],
        ))

    fig.update_layout(
        title="Temporal Evolution of Population Categories",
        xaxis_title="Year",
        yaxis_title="Number of Articles",
        height=550,
        legend=dict(font=dict(size=10)),
        hovermode="x unified",
    )

    charts = _save_plotly_figure(fig, output_dir, "temporal_evolution_populations")

    return {
        "status": "ok",
        "year_range": (min(years), max(years)),
        "n_years": len(years),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 5: Research Design by Population (Bubble Chart)
# ---------------------------------------------------------------------------

def analyze_design_by_population(articles: list[dict], output_dir: Path) -> dict:
    """Bubble chart of research design vs population category."""
    import plotly.graph_objects as go

    crosstab: defaultdict[str, Counter] = defaultdict(Counter)
    for art in articles:
        categories = art.get("population_categories", [])
        designs = art.get("research_design", [])
        if not designs:
            designs = ["Not specified"]
        for cat in categories:
            for d in designs:
                crosstab[cat][d] += 1

    if not crosstab:
        return {"status": "no_data"}

    # Top populations
    pop_totals = Counter()
    for cat, designs in crosstab.items():
        pop_totals[cat] = sum(designs.values())
    top_pops = [p for p, _ in pop_totals.most_common(15)]

    all_designs = sorted(set(d for cat in top_pops for d in crosstab[cat]))

    x_vals, y_vals, sizes, texts = [], [], [], []
    for cat in top_pops:
        for d in all_designs:
            count = crosstab[cat].get(d, 0)
            if count > 0:
                x_vals.append(d)
                y_vals.append(cat[:40])
                sizes.append(count)
                texts.append(f"{count}")

    if not sizes:
        return {"status": "no_data"}

    max_size = max(sizes)
    scaled_sizes = [max(8, (s / max_size) * 60) for s in sizes]

    fig = go.Figure(go.Scatter(
        x=x_vals,
        y=y_vals,
        mode="markers+text",
        marker=dict(
            size=scaled_sizes,
            color=sizes,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Count"),
            line=dict(width=1, color="white"),
        ),
        text=texts,
        textposition="middle center",
        textfont=dict(size=8, color="white"),
        hovertemplate="Design: %{x}<br>Population: %{y}<br>Count: %{text}<extra></extra>",
    ))

    height = max(500, len(top_pops) * 35 + 200)
    fig.update_layout(
        title="Research Design by Population Category",
        xaxis_title="Research Design",
        yaxis_title="Population Category",
        height=height,
        margin=dict(l=300, r=50, t=80, b=200),
        xaxis=dict(tickangle=-45),
    )

    charts = _save_plotly_figure(fig, output_dir, "bubble_design_by_population")

    return {
        "status": "ok",
        "n_combinations": len(sizes),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 6: Research Focus Radar by Population
# ---------------------------------------------------------------------------

def analyze_focus_radar_by_population(articles: list[dict], output_dir: Path) -> dict:
    """Radar/polar chart of research focus per population category."""
    import plotly.graph_objects as go

    pop_focus: defaultdict[str, Counter] = defaultdict(Counter)
    for art in articles:
        for cat in art.get("population_categories", []):
            for focus in art.get("research_focus_tags", []):
                pop_focus[cat][focus] += 1

    if not pop_focus:
        return {"status": "no_data"}

    # Get top foci globally
    global_focus = Counter()
    for cat, foci in pop_focus.items():
        global_focus.update(foci)
    top_foci = [f for f, _ in global_focus.most_common(12)]

    if len(top_foci) < 3:
        logger.info("Fewer than 3 research foci — skipping radar chart")
        return {"status": "skipped", "reason": "fewer than 3 research foci"}

    # Select top populations
    pop_totals = Counter()
    for cat, foci in pop_focus.items():
        pop_totals[cat] = sum(foci.values())
    top_pops = [p for p, _ in pop_totals.most_common(6)]

    colors = [
        "rgba(31, 119, 180, 0.6)", "rgba(255, 127, 14, 0.6)",
        "rgba(44, 160, 44, 0.6)", "rgba(214, 39, 40, 0.6)",
        "rgba(148, 103, 189, 0.6)", "rgba(140, 86, 75, 0.6)",
    ]

    # Truncate focus labels for readability
    focus_labels = [f[:35] + "..." if len(f) > 35 else f for f in top_foci]

    fig = go.Figure()
    for i, pop in enumerate(top_pops):
        raw = [pop_focus[pop].get(f, 0) for f in top_foci]
        total = sum(raw) or 1
        values = [v / total * 100 for v in raw]
        values_closed = values + [values[0]]
        labels_closed = focus_labels + [focus_labels[0]]

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=labels_closed,
            fill="toself",
            name=f"{pop[:30]} (n={total})",
            fillcolor=colors[i % len(colors)],
            line=dict(width=2),
        ))

    fig.update_layout(
        title="Research Focus by Population Category – Normalized % (Top 6)",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, None], ticksuffix="%"),
        ),
        height=700,
        showlegend=True,
        legend=dict(font=dict(size=10)),
    )

    charts = _save_plotly_figure(fig, output_dir, "focus_radar_by_population")

    return {
        "status": "ok",
        "populations_shown": top_pops,
        "foci_shown": top_foci,
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 7: Research Focus Distribution (NEW)
# ---------------------------------------------------------------------------

def analyze_research_focus_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of research focus thematic-category distribution.

    Uses broad categories derived from free-text research_focus
    (via ``_derive_focus_category``) so the chart shows meaningful
    groupings instead of unique per-article descriptions.
    """
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        for focus in art.get("research_focus_tags", []):
            counter[focus] += 1

    if not counter:
        return {"status": "no_data"}

    # All categories should now be broad labels — show all of them
    sorted_items = counter.most_common()
    labels = [item[0][:60] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    total = sum(counter.values())
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 35 + 120)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    fig.update_layout(
        title="Research Focus Distribution (Thematic Categories)",
        xaxis_title="Number of Articles",
        yaxis_title="Research Focus Category",
        height=height,
        margin=dict(l=300, r=50, t=80, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "research_focus_distribution")

    return {
        "status": "ok",
        "n_unique_foci": len(counter),
        "n_categories": len(sorted_items),
        "top_foci": dict(counter.most_common(20)),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 8: Tools/Interventions Distribution (NEW)
# ---------------------------------------------------------------------------

def analyze_tools_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of tools/interventions distribution.

    Applies synonym normalization to merge variants before charting,
    and shows top-N items without a monolithic "Other" bar.
    """
    import plotly.graph_objects as go

    raw_counter = Counter()
    for art in articles:
        for tool in art.get("tools_identified", []):
            raw_counter[tool] += 1

    if not raw_counter:
        return {"status": "no_data"}

    # Normalize tool names (merge synonyms, strip suffixes)
    counter = _normalize_tool_counter(raw_counter)
    n_unique_raw = len(raw_counter)
    n_unique_merged = len(counter)

    # Show top 25 items; only add "Other" if remainder is < 40% of total
    n_show = 25
    sorted_all = counter.most_common()
    top_items = sorted_all[:n_show]
    remainder = sum(c for _, c in sorted_all[n_show:])
    total = sum(counter.values())

    if remainder > 0 and remainder < total * 0.40:
        display_items = top_items + [("Other", remainder)]
    elif remainder > 0:
        # Too many in "Other" → show top N without aggregation, add subtitle
        display_items = top_items
    else:
        display_items = top_items

    labels = [item[0][:50] for item in display_items]
    values = [item[1] for item in display_items]
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 30 + 120)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    subtitle = (
        f"<br><sub>Top {n_show} of {n_unique_merged} tools shown "
        f"({n_unique_raw} raw, {n_unique_raw - n_unique_merged} merged)</sub>"
        if n_unique_merged > n_show else ""
    )
    fig.update_layout(
        title=f"Tools & Interventions Distribution{subtitle}",
        xaxis_title="Number of Articles",
        yaxis_title="Tool / Intervention",
        height=height,
        margin=dict(l=300, r=50, t=100, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "tools_distribution")

    return {
        "status": "ok",
        "n_unique_tools": n_unique_merged,
        "n_unique_raw": n_unique_raw,
        "n_merged": n_unique_raw - n_unique_merged,
        "top_tools": dict(counter.most_common(25)),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 12: Wellbeing Constructs Distribution
# ---------------------------------------------------------------------------

def analyze_wellbeing_constructs_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of wellbeing/psychological constructs distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        for wc in (pop.get("wellbeing_constructs") or []):
            if wc and isinstance(wc, str):
                counter[wc] += 1

    if not counter:
        return {"status": "no_data"}

    n_show = 25
    sorted_all = counter.most_common()
    top_items = sorted_all[:n_show]
    total = sum(counter.values())

    labels = [item[0][:50] for item in top_items]
    values = [item[1] for item in top_items]
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 30 + 120)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    subtitle = (
        f"<br><sub>Top {n_show} of {len(counter)} constructs shown</sub>"
        if len(counter) > n_show else ""
    )
    fig.update_layout(
        title=f"Wellbeing & Psychological Constructs{subtitle}",
        xaxis_title="Number of Articles",
        yaxis_title="Construct",
        height=height,
        margin=dict(l=300, r=50, t=100, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "wellbeing_constructs_distribution")

    return {
        "status": "ok",
        "n_unique": len(counter),
        "top_items": dict(counter.most_common(25)),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 13: Analytical Methods Distribution
# ---------------------------------------------------------------------------

def analyze_methods_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of analytical methods distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        for am in (pop.get("analytical_methods") or []):
            if am and isinstance(am, str):
                counter[am] += 1

    if not counter:
        return {"status": "no_data"}

    n_show = 25
    sorted_all = counter.most_common()
    top_items = sorted_all[:n_show]
    total = sum(counter.values())

    labels = [item[0][:50] for item in top_items]
    values = [item[1] for item in top_items]
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 30 + 120)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    subtitle = (
        f"<br><sub>Top {n_show} of {len(counter)} methods shown</sub>"
        if len(counter) > n_show else ""
    )
    fig.update_layout(
        title=f"Analytical Methods Distribution{subtitle}",
        xaxis_title="Number of Articles",
        yaxis_title="Method",
        height=height,
        margin=dict(l=300, r=50, t=100, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "methods_distribution")

    return {
        "status": "ok",
        "n_unique": len(counter),
        "top_items": dict(counter.most_common(25)),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 14: Modality Distribution
# ---------------------------------------------------------------------------

def analyze_modality_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Donut chart of study delivery modality distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        modality = pop.get("modality")
        if modality and isinstance(modality, str):
            counter[modality] += 1

    if not counter:
        return {"status": "no_data"}

    labels = list(counter.keys())
    values = list(counter.values())
    colors = _get_colors(len(labels))

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        marker_colors=colors,
        textinfo="label+percent+value",
        textposition="auto",
    ))

    fig.update_layout(
        title="Study Modality Distribution",
        height=500,
        margin=dict(l=50, r=50, t=100, b=50),
    )

    charts = _save_plotly_figure(fig, output_dir, "modality_distribution")

    return {
        "status": "ok",
        "n_unique": len(counter),
        "distribution": dict(counter.most_common()),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 15: Vulnerability Conditions Distribution
# ---------------------------------------------------------------------------

def analyze_vulnerability_conditions(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of vulnerability conditions distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        for vc in (pop.get("vulnerability_conditions") or []):
            if vc and isinstance(vc, str):
                counter[vc] += 1

    if not counter:
        return {"status": "no_data"}

    n_show = 25
    sorted_all = counter.most_common()
    top_items = sorted_all[:n_show]
    total = sum(counter.values())

    labels = [item[0][:50] for item in top_items]
    values = [item[1] for item in top_items]
    pcts = [round(v / total * 100, 1) for v in values]
    colors = _get_colors(len(labels))

    height = max(400, len(labels) * 30 + 120)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=colors,
    ))

    subtitle = (
        f"<br><sub>Top {n_show} of {len(counter)} conditions shown</sub>"
        if len(counter) > n_show else ""
    )
    fig.update_layout(
        title=f"Vulnerability & At-Risk Conditions{subtitle}",
        xaxis_title="Number of Articles",
        yaxis_title="Condition",
        height=height,
        margin=dict(l=300, r=50, t=100, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "vulnerability_conditions_distribution")

    return {
        "status": "ok",
        "n_unique": len(counter),
        "top_items": dict(counter.most_common(25)),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 9: Sample Size Distribution (generic, unchanged)
# ---------------------------------------------------------------------------

def analyze_sample_sizes(articles: list[dict], output_dir: Path) -> dict:
    """Histogram + box plot of sample sizes from LLM extraction."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sizes_by_pop: defaultdict[str, list[int]] = defaultdict(list)
    all_sizes: list[int] = []

    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict):
            continue
        if pop.get("extraction_status") != "ok" or not pop.get("is_empirical"):
            continue
        ss = pop.get("sample_size")
        if not ss or not isinstance(ss, (int, float)) or ss <= 0:
            continue
        ss = int(ss)
        all_sizes.append(ss)
        cat = pop.get("population_category", "Not Specified")
        sizes_by_pop[cat].append(ss)

    if not all_sizes:
        return {"status": "no_data"}

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sample Size Distribution", "Sample Size by Population"),
        column_widths=[0.5, 0.5],
    )

    fig.add_trace(
        go.Histogram(x=all_sizes, nbinsx=30, marker_color="#1f77b4", name="All"),
        row=1, col=1,
    )

    sorted_pops = sorted(sizes_by_pop.items(), key=lambda x: len(x[1]), reverse=True)
    colors = _get_colors(min(8, len(sorted_pops)))
    for i, (pop, sizes) in enumerate(sorted_pops[:8]):
        fig.add_trace(
            go.Box(y=sizes, name=pop[:30], marker_color=colors[i]),
            row=1, col=2,
        )

    fig.update_layout(
        title="Sample Size Distribution (Empirical Studies)",
        height=500,
        showlegend=False,
    )
    fig.update_xaxes(title_text="Sample Size", row=1, col=1)
    fig.update_yaxes(title_text="Frequency", row=1, col=1)
    fig.update_yaxes(title_text="Sample Size", row=1, col=2)

    charts = _save_plotly_figure(fig, output_dir, "sample_size_distribution")

    import statistics
    return {
        "status": "ok",
        "n_studies": len(all_sizes),
        "median": statistics.median(all_sizes),
        "mean": round(statistics.mean(all_sizes), 1),
        "min": min(all_sizes),
        "max": max(all_sizes),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 10: Geographic Distribution (unchanged)
# ---------------------------------------------------------------------------

def analyze_geographic_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Horizontal bar chart of countries from LLM extraction."""
    import plotly.graph_objects as go

    country_counts = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        country = pop.get("country")
        if country and isinstance(country, str) and country.lower() not in ("null", "n/a", ""):
            country_counts[country] += 1

    if not country_counts:
        return {"status": "no_data"}

    top = country_counts.most_common(25)
    labels = [c for c, _ in reversed(top)]
    values = [v for _, v in reversed(top)]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[str(v) for v in values],
        textposition="auto",
        marker_color="#2ca02c",
    ))

    fig.update_layout(
        title="Geographic Distribution of Studies",
        xaxis_title="Number of Articles",
        yaxis_title="Country",
        height=max(400, len(top) * 25 + 100),
        margin=dict(l=200, r=50, t=80, b=50),
    )

    charts = _save_plotly_figure(fig, output_dir, "geographic_distribution")

    return {
        "status": "ok",
        "n_countries": len(country_counts),
        "top_countries": dict(top),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 11: Discipline Distribution (unchanged)
# ---------------------------------------------------------------------------

def analyze_discipline_distribution(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of academic disciplines from LLM extraction."""
    import plotly.graph_objects as go

    discipline_counts = Counter()
    for art in articles:
        pop = art.get("population_sample", {})
        if not isinstance(pop, dict) or pop.get("extraction_status") != "ok":
            continue
        discipline = pop.get("discipline")
        if discipline and isinstance(discipline, str) and discipline.lower() not in ("null", "n/a", ""):
            discipline_counts[discipline] += 1

    if not discipline_counts:
        return {"status": "no_data"}

    top = discipline_counts.most_common(20)
    labels = [d for d, _ in reversed(top)]
    values = [v for _, v in reversed(top)]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[str(v) for v in values],
        textposition="auto",
        marker_color="#9467bd",
    ))

    fig.update_layout(
        title="Discipline Distribution of Studies",
        xaxis_title="Number of Articles",
        yaxis_title="Discipline",
        height=max(400, len(top) * 25 + 100),
        margin=dict(l=250, r=50, t=80, b=50),
    )

    charts = _save_plotly_figure(fig, output_dir, "discipline_distribution")

    return {
        "status": "ok",
        "n_disciplines": len(discipline_counts),
        "top_disciplines": dict(top),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _generate_report(
    pop_result: dict,
    heatmap_result: dict,
    sankey_result: dict,
    temporal_result: dict,
    design_result: dict,
    radar_result: dict,
    focus_result: dict,
    tools_result: dict,
    enrichment_stats: dict,
    output_dir: Path,
    sample_result: dict | None = None,
    geo_result: dict | None = None,
    discipline_result: dict | None = None,
    wellbeing_result: dict | None = None,
    methods_result: dict | None = None,
    modality_result: dict | None = None,
    vulnerability_result: dict | None = None,
    grounding_stats: dict | None = None,
) -> None:
    """Generate population_analysis_report.md."""

    lines = [
        "# Phase 7: Population & Study Focus Analysis",
        "",
        "## Summary",
        "",
        f"- **Total articles analyzed**: {enrichment_stats.get('total', 0)}",
        f"- **Articles with LLM data**: {enrichment_stats.get('n_with_llm_data', 0)}",
        "",
    ]

    # 1. Population distribution
    lines.append("## 1. Population Category Distribution")
    lines.append("")
    if pop_result.get("status") == "ok":
        dist = pop_result.get("distribution", {})
        total = pop_result.get("total_articles", 1)
        lines.append("| Population Category | Count | % |")
        lines.append("|---------------------|------:|--:|")
        for cat, count in list(dist.items())[:20]:
            pct = round(count / total * 100, 1)
            lines.append(f"| {cat} | {count} | {pct}% |")
        lines.append("")
        top_cat = next(iter(dist)) if dist else "N/A"
        top_count = next(iter(dist.values())) if dist else 0
        top_pct = round(top_count / total * 100, 1) if total else 0
        lines.append(f"**Key finding**: {top_cat} dominates with {top_count} articles ({top_pct}%).")
        lines.append("")
    else:
        lines.append("No data available.")
        lines.append("")

    # 2. Population x Focus Heatmap
    lines.append("## 2. Population Category vs Research Focus")
    lines.append("")
    if heatmap_result.get("status") == "ok":
        lines.append(f"Heatmap showing {heatmap_result.get('crosstab_size', 'N/A')} combinations.")
        lines.append("See `population_focus_heatmap.html` for the interactive heatmap.")
    else:
        lines.append("No data available.")
    lines.append("")

    # 3. Sankey
    lines.append("## 3. Flow: Population -> Research Focus -> Tool")
    lines.append("")
    if sankey_result.get("status") == "ok":
        lines.append(f"Sankey diagram with {sankey_result.get('n_flows', 0)} flows.")
        lines.append("See `sankey_population_focus_tool.html` for the interactive diagram.")
    else:
        lines.append("No data available or flows below threshold.")
    lines.append("")

    # 4. Temporal evolution
    lines.append("## 4. Temporal Evolution of Population Categories")
    lines.append("")
    if temporal_result.get("status") == "ok":
        yr = temporal_result.get("year_range", (0, 0))
        lines.append(f"Coverage: {yr[0]}-{yr[1]} ({temporal_result.get('n_years', 0)} years).")
        lines.append("See `temporal_evolution_populations.html` for the stacked area chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # 5. Research design
    lines.append("## 5. Research Design by Population")
    lines.append("")
    if design_result.get("status") == "ok":
        lines.append(
            f"Bubble chart with {design_result.get('n_combinations', 0)} "
            "design-population combinations."
        )
        lines.append("See `bubble_design_by_population.html` for the interactive chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # 6. Radar
    lines.append("## 6. Research Focus Radar by Population")
    lines.append("")
    if radar_result.get("status") == "ok":
        pops_shown = radar_result.get("populations_shown", [])
        lines.append(f"Radar chart showing top {len(pops_shown)} populations:")
        for p in pops_shown:
            lines.append(f"  - {p}")
        lines.append("See `focus_radar_by_population.html` for the interactive radar.")
    elif radar_result.get("status") == "skipped":
        lines.append(f"Skipped: {radar_result.get('reason', 'insufficient data')}")
    else:
        lines.append("No data available.")
    lines.append("")

    # 7. Research Focus Distribution
    lines.append("## 7. Research Focus Distribution")
    lines.append("")
    if focus_result.get("status") == "ok":
        lines.append(f"- Unique research foci: {focus_result.get('n_unique_foci', 0)}")
        top_foci = focus_result.get("top_foci", {})
        if top_foci:
            lines.append("")
            lines.append("| Research Focus | Count |")
            lines.append("|---------------|------:|")
            for f, c in list(top_foci.items())[:15]:
                lines.append(f"| {f[:60]} | {c} |")
        lines.append("")
        lines.append("See `research_focus_distribution.html` for the interactive chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # 8. Tools Distribution
    lines.append("## 8. Tools & Interventions Distribution")
    lines.append("")
    if tools_result.get("status") == "ok":
        lines.append(f"- Unique tools/interventions: {tools_result.get('n_unique_tools', 0)}")
        top_tools = tools_result.get("top_tools", {})
        if top_tools:
            lines.append("")
            lines.append("| Tool / Intervention | Count |")
            lines.append("|---------------------|------:|")
            for t, c in list(top_tools.items())[:15]:
                lines.append(f"| {t[:50]} | {c} |")
        lines.append("")
        lines.append("See `tools_distribution.html` for the interactive chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # Research Designs
    design_stats = enrichment_stats.get("designs", {})
    if design_stats:
        lines.append("## Research Designs (regex-based)")
        lines.append("")
        lines.append("| Design | Count |")
        lines.append("|--------|------:|")
        for d, count in design_stats.most_common():
            lines.append(f"| {d} | {count} |")
        lines.append("")

    # Population/Sample Data section
    has_pop = sample_result or geo_result or discipline_result
    if has_pop:
        lines.append("## Population/Sample Data (Phase 7a — LLM Extraction)")
        lines.append("")

        if sample_result and sample_result.get("status") == "ok":
            lines.append("### Sample Sizes")
            lines.append("")
            lines.append(f"- Studies with sample size: {sample_result.get('n_studies', 0)}")
            lines.append(f"- Median: {sample_result.get('median', 'N/A')}")
            lines.append(f"- Mean: {sample_result.get('mean', 'N/A')}")
            lines.append(f"- Range: {sample_result.get('min', 'N/A')}-{sample_result.get('max', 'N/A')}")
            lines.append("")
            lines.append("See `sample_size_distribution.html` for the interactive chart.")
            lines.append("")

        if geo_result and geo_result.get("status") == "ok":
            lines.append("### Geographic Distribution")
            lines.append("")
            lines.append(f"- Countries identified: {geo_result.get('n_countries', 0)}")
            top_countries = geo_result.get("top_countries", {})
            if top_countries:
                lines.append("")
                lines.append("| Country | Count |")
                lines.append("|---------|------:|")
                for country, count in list(top_countries.items())[:10]:
                    lines.append(f"| {country} | {count} |")
            lines.append("")
            lines.append("See `geographic_distribution.html` for the interactive chart.")
            lines.append("")

        if discipline_result and discipline_result.get("status") == "ok":
            lines.append("### Discipline Distribution")
            lines.append("")
            lines.append(f"- Disciplines identified: {discipline_result.get('n_disciplines', 0)}")
            top_disciplines = discipline_result.get("top_disciplines", {})
            if top_disciplines:
                lines.append("")
                lines.append("| Discipline | Count |")
                lines.append("|------------|------:|")
                for disc, count in list(top_disciplines.items())[:10]:
                    lines.append(f"| {disc} | {count} |")
            lines.append("")
            lines.append("See `discipline_distribution.html` for the interactive chart.")
            lines.append("")

    # Extended analyses (12-15)
    has_extended = any(r and r.get("status") == "ok" for r in [
        wellbeing_result, methods_result, modality_result, vulnerability_result
    ])
    if has_extended:
        lines.append("## Extended Population Characterization (Phase 7a Deep Extraction)")
        lines.append("")

        if wellbeing_result and wellbeing_result.get("status") == "ok":
            lines.append("### Wellbeing & Psychological Constructs")
            lines.append("")
            lines.append(f"- Unique constructs: {wellbeing_result.get('n_unique', 0)}")
            top_items = wellbeing_result.get("top_items", {})
            if top_items:
                lines.append("")
                lines.append("| Construct | Count |")
                lines.append("|-----------|------:|")
                for item, count in list(top_items.items())[:15]:
                    lines.append(f"| {item[:50]} | {count} |")
            lines.append("")
            lines.append("See `wellbeing_constructs_distribution.html` for the interactive chart.")
            lines.append("")

        if methods_result and methods_result.get("status") == "ok":
            lines.append("### Analytical Methods")
            lines.append("")
            lines.append(f"- Unique methods: {methods_result.get('n_unique', 0)}")
            top_items = methods_result.get("top_items", {})
            if top_items:
                lines.append("")
                lines.append("| Method | Count |")
                lines.append("|--------|------:|")
                for item, count in list(top_items.items())[:15]:
                    lines.append(f"| {item[:50]} | {count} |")
            lines.append("")
            lines.append("See `methods_distribution.html` for the interactive chart.")
            lines.append("")

        if modality_result and modality_result.get("status") == "ok":
            lines.append("### Study Modality")
            lines.append("")
            dist = modality_result.get("distribution", {})
            for mod, count in dist.items():
                lines.append(f"- {mod}: {count}")
            lines.append("")
            lines.append("See `modality_distribution.html` for the interactive chart.")
            lines.append("")

        if vulnerability_result and vulnerability_result.get("status") == "ok":
            lines.append("### Vulnerability & At-Risk Conditions")
            lines.append("")
            lines.append(f"- Unique conditions: {vulnerability_result.get('n_unique', 0)}")
            top_items = vulnerability_result.get("top_items", {})
            if top_items:
                lines.append("")
                lines.append("| Condition | Count |")
                lines.append("|-----------|------:|")
                for item, count in list(top_items.items())[:15]:
                    lines.append(f"| {item[:50]} | {count} |")
            lines.append("")
            lines.append("See `vulnerability_conditions_distribution.html` for the interactive chart.")
            lines.append("")

    # Data Quality section
    if grounding_stats:
        lines.append("## Data Quality (Grounding Verification)")
        lines.append("")
        lines.append(f"- **Average grounding score**: {grounding_stats.get('avg_score', 0):.3f}")
        lines.append(f"- **Verified extractions**: {grounding_stats.get('n_verified', 0)}")
        lines.append(f"- **Extractions needing review**: {grounding_stats.get('n_review_needed', 0)}")
        lines.append(f"- **Total hallucination flags**: {grounding_stats.get('total_hallucination_flags', 0)}")
        lines.append("")

    report_path = output_dir / "population_analysis_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report saved: {report_path}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_phase7(articles: list[dict]) -> dict:
    """Run Phase 7: Population & Study Focus Analysis.

    Returns dict with status, analyses_completed, charts_saved.
    """
    output_dir = POPULATION_ANALYSIS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Phase 7: Population & Study Focus Analysis")
    logger.info(f"Corpus size: {len(articles)} articles")
    logger.info("=" * 60)

    # Step 1: Enrich articles with classifications
    logger.info("Enriching articles with population & study focus data...")
    enrichment_stats = enrich_articles(articles)
    logger.info(
        f"Enrichment complete: {len(enrichment_stats['population_categories'])} population categories, "
        f"{len(enrichment_stats['research_focus'])} research foci, "
        f"{len(enrichment_stats['tools'])} tools, "
        f"{len(enrichment_stats['designs'])} designs detected "
        f"({enrichment_stats['n_with_llm_data']} articles with LLM data)"
    )

    # Check if we have LLM data
    has_llm_data = enrichment_stats.get("n_with_llm_data", 0) > 0
    if not has_llm_data:
        logger.warning(
            "No Phase 7a LLM data found. Population-dependent analyses require "
            "running Phase 7a first (--phases 7 --population-provider auto)."
        )

    # Generate manual review list
    review_stats = generate_manual_review_list(articles, output_dir)
    logger.info(f"Manual review needed: {review_stats['unclassified_count']} articles")

    analyses_completed = 0
    total_charts = 0

    # Analysis 1: Population Category Distribution
    try:
        pop_result = analyze_population_distribution(articles, output_dir)
        if pop_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += pop_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Population distribution failed: {e}")
        pop_result = {"status": "error", "error": str(e)}

    # Analysis 2: Population x Research Focus Heatmap
    try:
        heatmap_result = analyze_population_focus_heatmap(articles, output_dir)
        if heatmap_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += heatmap_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Population-Focus heatmap failed: {e}")
        heatmap_result = {"status": "error", "error": str(e)}

    # Analysis 3: Sankey Population -> Focus -> Tool
    try:
        sankey_result = analyze_sankey_population_focus_tool(articles, output_dir)
        if sankey_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += sankey_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Sankey analysis failed: {e}")
        sankey_result = {"status": "error", "error": str(e)}

    # Analysis 4: Temporal Evolution
    try:
        temporal_result = analyze_temporal_evolution(articles, output_dir)
        if temporal_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += temporal_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Temporal evolution analysis failed: {e}")
        temporal_result = {"status": "error", "error": str(e)}

    # Analysis 5: Research Design by Population
    try:
        design_result = analyze_design_by_population(articles, output_dir)
        if design_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += design_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Research design analysis failed: {e}")
        design_result = {"status": "error", "error": str(e)}

    # Analysis 6: Research Focus Radar by Population
    try:
        radar_result = analyze_focus_radar_by_population(articles, output_dir)
        if radar_result.get("status") in ("ok",):
            analyses_completed += 1
            total_charts += radar_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Radar analysis failed: {e}")
        radar_result = {"status": "error", "error": str(e)}

    # Analysis 7: Research Focus Distribution (NEW)
    try:
        focus_result = analyze_research_focus_distribution(articles, output_dir)
        if focus_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += focus_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Research focus distribution failed: {e}")
        focus_result = {"status": "error", "error": str(e)}

    # Analysis 8: Tools Distribution (NEW)
    try:
        tools_result = analyze_tools_distribution(articles, output_dir)
        if tools_result.get("status") == "ok":
            analyses_completed += 1
            total_charts += tools_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Tools distribution failed: {e}")
        tools_result = {"status": "error", "error": str(e)}

    # Analyses 9-11: Population/Sample data (only when Phase 7a data exists)
    sample_result: dict = {"status": "no_data"}
    geo_result: dict = {"status": "no_data"}
    discipline_result: dict = {"status": "no_data"}
    wellbeing_result: dict = {"status": "no_data"}
    methods_result: dict = {"status": "no_data"}
    modality_result: dict = {"status": "no_data"}
    vulnerability_result: dict = {"status": "no_data"}

    if has_llm_data:
        logger.info("Phase 7a data detected — running population/sample analyses...")

        # Dimensiones extendidas opcionales EN ALCANCE para esta revision
        # (fuente UNICA agnostica: review_protocol.optional_dimensions()).
        # Conjunto vacio -> wellbeing/vulnerability NO se grafican (fuera de
        # tema): garantiza que la Fase 7 sea agnostica entre revisiones.
        try:
            from src.review_protocol import load_protocol
            _opt_dims = load_protocol().optional_dimensions()
        except Exception:
            _opt_dims = set()

        # Analysis 9: Sample Size Distribution
        try:
            sample_result = analyze_sample_sizes(articles, output_dir)
            if sample_result.get("status") == "ok":
                analyses_completed += 1
                total_charts += sample_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Sample size analysis failed: {e}")
            sample_result = {"status": "error", "error": str(e)}

        # Analysis 10: Geographic Distribution
        try:
            geo_result = analyze_geographic_distribution(articles, output_dir)
            if geo_result.get("status") == "ok":
                analyses_completed += 1
                total_charts += geo_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Geographic distribution analysis failed: {e}")
            geo_result = {"status": "error", "error": str(e)}

        # Analysis 11: Discipline Distribution
        try:
            discipline_result = analyze_discipline_distribution(articles, output_dir)
            if discipline_result.get("status") == "ok":
                analyses_completed += 1
                total_charts += discipline_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Discipline distribution analysis failed: {e}")
            discipline_result = {"status": "error", "error": str(e)}

        # Analysis 12: Wellbeing Constructs Distribution — AGNOSTICO:
        # solo si el protocolo de esta revision trata bienestar psicologico.
        if "wellbeing_constructs" in _opt_dims:
            try:
                wellbeing_result = analyze_wellbeing_constructs_distribution(articles, output_dir)
                if wellbeing_result.get("status") == "ok":
                    analyses_completed += 1
                    total_charts += wellbeing_result.get("charts", 0)
            except Exception as e:
                logger.error(f"Wellbeing constructs analysis failed: {e}")
                wellbeing_result = {"status": "error", "error": str(e)}
        else:
            wellbeing_result = {"status": "skipped",
                                "reason": "out_of_protocol_scope"}
            logger.info(
                "Wellbeing constructs: fuera del alcance del protocolo "
                "-> analisis y grafico omitidos (revision agnostica)"
            )

        # Analysis 13: Analytical Methods Distribution
        try:
            methods_result = analyze_methods_distribution(articles, output_dir)
            if methods_result.get("status") == "ok":
                analyses_completed += 1
                total_charts += methods_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Methods distribution analysis failed: {e}")
            methods_result = {"status": "error", "error": str(e)}

        # Analysis 14: Modality Distribution
        try:
            modality_result = analyze_modality_distribution(articles, output_dir)
            if modality_result.get("status") == "ok":
                analyses_completed += 1
                total_charts += modality_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Modality distribution analysis failed: {e}")
            modality_result = {"status": "error", "error": str(e)}

        # Analysis 15: Vulnerability Conditions Distribution — AGNOSTICO:
        # solo si el protocolo trata poblaciones en riesgo/desfavorecidas.
        if "vulnerability_conditions" in _opt_dims:
            try:
                vulnerability_result = analyze_vulnerability_conditions(articles, output_dir)
                if vulnerability_result.get("status") == "ok":
                    analyses_completed += 1
                    total_charts += vulnerability_result.get("charts", 0)
            except Exception as e:
                logger.error(f"Vulnerability conditions analysis failed: {e}")
                vulnerability_result = {"status": "error", "error": str(e)}
        else:
            vulnerability_result = {"status": "skipped",
                                    "reason": "out_of_protocol_scope"}
            logger.info(
                "Vulnerability conditions: fuera del alcance del protocolo "
                "-> analisis y grafico omitidos (revision agnostica)"
            )
    else:
        logger.info("No Phase 7a data — skipping population/sample analyses (9-11)")

    # Collect grounding stats for report
    grounding_stats = None
    grounding_scores_all = []
    grounding_verified_all = 0
    grounding_review_all = 0
    grounding_flags_all = 0
    for art in articles:
        pop = art.get("population_sample", {})
        if isinstance(pop, dict) and pop.get("extraction_status") == "ok":
            g = pop.get("_grounding", {})
            if g.get("verified"):
                grounding_scores_all.append(g.get("score", 0))
                grounding_verified_all += 1
                if g.get("n_flags", 0) > 0:
                    grounding_review_all += 1
                grounding_flags_all += g.get("n_flags", 0)
    if grounding_scores_all:
        grounding_stats = {
            "avg_score": round(sum(grounding_scores_all) / len(grounding_scores_all), 3),
            "n_verified": grounding_verified_all,
            "n_review_needed": grounding_review_all,
            "total_hallucination_flags": grounding_flags_all,
        }

    # Generate report
    try:
        _generate_report(
            pop_result, heatmap_result, sankey_result,
            temporal_result, design_result, radar_result,
            focus_result, tools_result,
            enrichment_stats, output_dir,
            sample_result=sample_result if has_llm_data else None,
            geo_result=geo_result if has_llm_data else None,
            discipline_result=discipline_result if has_llm_data else None,
            wellbeing_result=wellbeing_result,
            methods_result=methods_result,
            modality_result=modality_result,
            vulnerability_result=vulnerability_result,
            grounding_stats=grounding_stats,
        )
    except Exception as e:
        logger.error(f"Report generation failed: {e}")

    # Save data JSON
    data_export = {
        "enrichment_stats": {
            "total": enrichment_stats["total"],
            "n_with_llm_data": enrichment_stats["n_with_llm_data"],
            "population_categories": dict(enrichment_stats["population_categories"].most_common()),
            "research_focus": dict(enrichment_stats["research_focus"].most_common()),
            "tools": dict(enrichment_stats["tools"].most_common()),
            "designs": dict(enrichment_stats["designs"].most_common()),
        },
        "population_distribution": pop_result.get("distribution", {}),
        "heatmap_size": heatmap_result.get("crosstab_size"),
        "sankey_flows": sankey_result.get("n_flows", 0),
        "temporal_year_range": temporal_result.get("year_range"),
        "design_combinations": design_result.get("n_combinations", 0),
        "radar_populations_shown": radar_result.get("populations_shown", []),
        "research_focus_distribution": focus_result.get("top_foci", {}),
        "tools_distribution": tools_result.get("top_tools", {}),
    }

    if has_llm_data:
        if sample_result.get("status") == "ok":
            data_export["sample_size_stats"] = {
                "n_studies": sample_result.get("n_studies", 0),
                "median": sample_result.get("median"),
                "mean": sample_result.get("mean"),
                "min": sample_result.get("min"),
                "max": sample_result.get("max"),
            }
        if geo_result.get("status") == "ok":
            data_export["top_countries"] = geo_result.get("top_countries", {})
        if discipline_result.get("status") == "ok":
            data_export["top_disciplines"] = discipline_result.get("top_disciplines", {})
        if wellbeing_result.get("status") == "ok":
            data_export["wellbeing_constructs"] = wellbeing_result.get("top_items", {})
        if methods_result.get("status") == "ok":
            data_export["analytical_methods"] = methods_result.get("top_items", {})
        if modality_result.get("status") == "ok":
            data_export["modality_distribution"] = modality_result.get("distribution", {})
        if vulnerability_result.get("status") == "ok":
            data_export["vulnerability_conditions"] = vulnerability_result.get("top_items", {})
        if grounding_stats:
            data_export["grounding"] = grounding_stats

    try:
        save_json(data_export, output_dir / "population_analysis_data.json")
    except Exception as e:
        logger.error(f"Data JSON save failed: {e}")

    total_possible = 15 if has_llm_data else 8
    result = {
        "status": "ok",
        "analyses_completed": analyses_completed,
        "charts_saved": total_charts,
        "output_dir": str(output_dir),
        "has_llm_data": has_llm_data,
    }
    logger.info(
        f"Phase 7 complete - {analyses_completed}/{total_possible} analyses, "
        f"{total_charts} charts saved"
    )
    return result

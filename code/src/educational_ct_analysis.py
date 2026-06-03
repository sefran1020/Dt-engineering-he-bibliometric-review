"""Phase 7: Educational Population & Critical Thinking Level Analysis.

Six analyses:
1. Educational Level Distribution — bar chart of population representation
2. Level x CT Dimension Crosstab — heatmap of educational level vs CT dimension
3. Sankey: Level -> CT -> AI Tool — flow diagram across three dimensions
4. Temporal Evolution by Level — stacked area chart over publication years
5. Research Design by Level — bubble chart of methodology vs population
6. Radar CT by Level — radar/polar chart of CT dimensions per level

Plus: educational_ct_report.md and educational_ct_data.json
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

from config import EDUCATIONAL_CT_DIR
from src.utils import save_json

logger = logging.getLogger("bibliometrico.educational_ct")

# ---------------------------------------------------------------------------
# Pre-compiled regex pattern dictionaries
# ---------------------------------------------------------------------------

# Educational levels (10 categories)
# Each key -> list of compiled regex patterns
EDUCATIONAL_LEVEL_PATTERNS: dict[str, list[re.Pattern]] = {
    "K-12 (Primary/Elementary)": [
        re.compile(
            r"\b(?:primary\s+(?:school|education|student|learner|pupil|grade|level|classroom))"
            r"|(?:elementary\s+(?:school|education|student|learner|pupil|grade|level|classroom))"
            r"|(?:grade\s+[1-5]\b)"
            r"|(?:(?:first|second|third|fourth|fifth)\s+grade)"
            r"|(?:young\s+learner)"
            r"|(?:children\s+(?:learning|education))",
            re.IGNORECASE,
        ),
    ],
    "K-12 (Middle School)": [
        re.compile(
            r"\b(?:middle\s+school)"
            r"|(?:junior\s+high)"
            r"|(?:grade\s+[6-8]\b)"
            r"|(?:(?:sixth|seventh|eighth)\s+grade)"
            r"|(?:(?:sixth|seventh|eighth)[\s-]*grader)",
            re.IGNORECASE,
        ),
    ],
    "K-12 (Secondary/High School)": [
        re.compile(
            r"\b(?:secondary\s+(?:school|education|student|learner|level))"
            r"|(?:high[\s-]*school\s*(?:student|learner|teacher)?)"
            r"|(?:grade\s+(?:9|1[0-2])\b)"
            r"|(?:(?:ninth|tenth|eleventh|twelfth)\s+grade)"
            r"|(?:(?:ninth|tenth|eleventh|twelfth)[\s-]*grader)"
            r"|(?:upper\s+secondary)"
            r"|(?:K[\s-]*12)"
            r"|(?:adolescen\w*\s+(?:student|learner))",
            re.IGNORECASE,
        ),
    ],
    "Higher Education (Undergraduate)": [
        re.compile(
            r"\b(?:undergraduate)"
            r"|(?:bachelor)"
            r"|(?:college\s+student)"
            r"|(?:first[\s-]*year\s+(?:student|university))"
            r"|(?:(?:freshman|sophomore|junior(?!\s+high)|senior)\s+(?:student|year))"
            # Standalone "college" in educational context
            r"|(?:college\s+(?:education|level|course|setting|freshm|sophomore|class|instructor|campus))"
            r"|(?:college\s+(?:English|writing|composition|algebra|calculus|biology|chemistry|physics))"
            # EFL/ESL/EAP implying higher education
            r"|(?:(?:EFL|ESL|EAP)\s+(?:student|learner|class|course|context))"
            # Discipline courses implying HE
            r"|(?:(?:organic\s+chemistry|biochemistry|calculus|linear\s+algebra)\s+(?:student|course|class))",
            re.IGNORECASE,
        ),
    ],
    "Higher Education (Graduate/Postgraduate)": [
        re.compile(
            r"\b(?:graduate\s+student)"
            r"|(?:postgraduate)"
            r"|(?:master(?:'?s)?\s+(?:student|degree|program|level))"
            r"|(?:doctoral|ph\.?d\.?\s+(?:student|candidate|program))"
            r"|(?:thesis|dissertation)",
            re.IGNORECASE,
        ),
    ],
    "Higher Education (General/Unspecified)": [
        re.compile(
            r"\b(?:higher\s+education)"
            r"|(?:university\s+(?:student|education|level|course|setting))"
            r"|(?:college\s+(?:education|level|course|setting))"
            r"|(?:tertiary\s+education)"
            r"|(?:academic\s+(?:student|setting))"
            # Standalone mentions implying HE
            r"|(?:(?:college|universit(?:y|ies))\b)"
            r"|(?:campus\b)"
            r"|(?:(?:semester|syllabus|curriculum)\s+(?:design|development|reform))"
            # Online/blended learning modes common in HE
            r"|(?:(?:MOOC|massive\s+open|online\s+course))"
            r"|(?:(?:blended|flipped|hybrid)\s+(?:learning|classroom|course))"
            # Domain-specific education
            r"|(?:(?:FinTech|STEM|STEAM)\s+education)",
            re.IGNORECASE,
        ),
    ],
    "Teacher Education (Pre-service)": [
        re.compile(
            r"\b(?:pre[\s-]*service\s+teacher)"
            r"|(?:student\s+teacher)"
            r"|(?:teacher\s+(?:candidate|preparation|training\s+program))"
            r"|(?:initial\s+teacher\s+(?:education|training))",
            re.IGNORECASE,
        ),
    ],
    "Teacher Education (In-service)": [
        re.compile(
            r"\b(?:in[\s-]*service\s+teacher)"
            r"|(?:teacher\s+professional\s+development)"
            r"|(?:practicing\s+teacher)"
            r"|(?:experienced\s+teacher)"
            r"|(?:teacher(?:s')?\s+(?:perception|belief|attitude|competenc|readiness|knowledge|view|opinion|experience))"
            r"|(?:teacher(?:s)?\s+(?:adopti|integrat|implement|attitude|readiness))"
            r"|(?:(?:faculty|instructor|lecturer|professor)\s+(?:perception|belief|use|adoption|training|development|view|experience))"
            r"|(?:educator(?:s')?\s+(?:perception|belief|use|adoption|readiness|knowledge|view|preparation))",
            re.IGNORECASE,
        ),
    ],
    "Professional/Continuing Education": [
        re.compile(
            r"\b(?:professional\s+(?:education|development|training|learning))"
            r"|(?:continuing\s+education)"
            r"|(?:workplace\s+(?:learning|training))"
            r"|(?:corporate\s+training)"
            r"|(?:lifelong\s+learning)"
            r"|(?:vocational\s+(?:education|training))"
            r"|(?:medical\s+(?:education|student|resident))"
            r"|(?:nursing\s+(?:education|student))"
            r"|(?:engineering\s+(?:education|student))"
            r"|(?:law\s+(?:education|student))"
            # Additional health professions
            r"|(?:(?:dental|dentistry)\s+(?:education|student|school|prosthetic|program))"
            r"|(?:(?:veterinar|physiotherap|physical\s+therap|pharmac|occupational\s+therap)\w*\s+(?:education|student|program|school))"
            r"|(?:(?:clinical|health\s+(?:profession|science|education))\s+(?:education|student|program|training))"
            # Business/management education
            r"|(?:(?:business|management|MBA|accounting)\s+(?:education|student|program|school))"
            # Clinical training contexts
            r"|(?:residency|clerkship|clinical\s+rotation)",
            re.IGNORECASE,
        ),
    ],
    "Not specified / General": [
        # Fallback — assigned if no other level matches
    ],
}

# CT dimensions (13 categories, Facione-based taxonomy)
CT_DIMENSION_PATTERNS: dict[str, list[re.Pattern]] = {
    "Analysis": [
        re.compile(
            r"\b(?:analy(?:sis|tical|ze)\s+(?:skill|thinking|abilit|capacit|competen))"
            r"|(?:analytical\s+(?:reasoning|judgment))",
            re.IGNORECASE,
        ),
    ],
    "Evaluation": [
        re.compile(
            r"\b(?:evaluat(?:ion|ive|e)\s+(?:skill|thinking|abilit|capacit|competen))"
            r"|(?:critical\s+evaluation)"
            r"|(?:evaluative\s+(?:judgment|reasoning|thinking))",
            re.IGNORECASE,
        ),
    ],
    "Inference/Reasoning": [
        re.compile(
            r"\b(?:inferenc(?:e|ing)\s+(?:skill|abilit|making))"
            r"|(?:logical\s+(?:reasoning|thinking))"
            r"|(?:deductive|inductive)\s+(?:reasoning|thinking)"
            r"|(?:reasoning\s+(?:skill|abilit|capacit|competen))",
            re.IGNORECASE,
        ),
    ],
    "Interpretation": [
        re.compile(
            r"\b(?:interpret(?:ation|ive|ing)\s+(?:skill|abilit|capacit))"
            r"|(?:interpretive\s+(?:thinking|analysis))",
            re.IGNORECASE,
        ),
    ],
    "Explanation": [
        re.compile(
            r"\b(?:explanation\s+(?:skill|abilit))"
            r"|(?:explanatory\s+(?:skill|writing|thinking))",
            re.IGNORECASE,
        ),
    ],
    "Self-regulation/Metacognition": [
        re.compile(
            r"\b(?:self[\s-]*regulat(?:ion|ed|ory))"
            r"|(?:metacognit(?:ion|ive))"
            r"|(?:self[\s-]*(?:monitor|assess|aware|reflect))"
            r"|(?:learning\s+strateg(?:y|ies))",
            re.IGNORECASE,
        ),
    ],
    "Problem-solving": [
        re.compile(
            r"\b(?:problem[\s-]*solv(?:ing|e))"
            r"|(?:problem[\s-]*based\s+learning)",
            re.IGNORECASE,
        ),
    ],
    "Reflection": [
        re.compile(
            r"\b(?:reflect(?:ive|ion)\s+(?:thinking|practice|skill|journal|writing|learning))"
            r"|(?:critical\s+reflection)",
            re.IGNORECASE,
        ),
    ],
    "Argumentation": [
        re.compile(
            r"\b(?:argument(?:ation|ative))"
            r"|(?:debate\s+(?:skill|abilit))"
            r"|(?:persuasive\s+(?:writing|essay|argument))"
            r"|(?:counter[\s-]*argument)",
            re.IGNORECASE,
        ),
    ],
    "Higher-order Thinking (General)": [
        re.compile(
            r"\b(?:higher[\s-]*order\s+(?:thinking|cognitive|skill))"
            r"|(?:bloom(?:'?s)?\s+(?:taxonomy|higher|level))"
            r"|(?:HOTS\b)"
            r"|(?:cognitive\s+(?:skill|complex|demand|level))",
            re.IGNORECASE,
        ),
    ],
    "Creative Thinking": [
        re.compile(
            r"\b(?:creativ(?:e|ity)\s+(?:thinking|skill|abilit|capacit))"
            r"|(?:creative\s+problem)"
            r"|(?:divergent\s+thinking)"
            r"|(?:ideation\s+(?:skill|process))",
            re.IGNORECASE,
        ),
    ],
    "Decision-making": [
        re.compile(
            r"\b(?:decision[\s-]*making\s+(?:skill|abilit|process|capacit))"
            r"|(?:informed\s+decision)"
            r"|(?:ethical\s+(?:reasoning|judgment|decision))",
            re.IGNORECASE,
        ),
    ],
    "Critical Thinking (Generic)": [
        re.compile(
            r"\b(?:critical\s+thinking)"
            r"|(?:CT\s+(?:skill|abilit|disposit|competen))",
            re.IGNORECASE,
        ),
    ],
}

# AI tools (14 categories)
AI_TOOL_PATTERNS: dict[str, list[re.Pattern]] = {
    "ChatGPT": [
        re.compile(r"\bChatGPT\b", re.IGNORECASE),
    ],
    "GPT-4": [
        re.compile(r"\bGPT[\s-]*4(?:o|\.?5)?\b", re.IGNORECASE),
    ],
    "GPT-3/3.5": [
        re.compile(r"\bGPT[\s-]*3(?:\.5)?\b", re.IGNORECASE),
    ],
    "Copilot": [
        re.compile(r"\b(?:GitHub\s+)?Copilot\b", re.IGNORECASE),
    ],
    "Gemini/Bard": [
        re.compile(r"\b(?:Gemini|Google\s+Bard|Bard)\b", re.IGNORECASE),
    ],
    "DALL-E": [
        re.compile(r"\bDALL[\s-]*E\b", re.IGNORECASE),
    ],
    "Midjourney": [
        re.compile(r"\bMidjourney\b", re.IGNORECASE),
    ],
    "Stable Diffusion": [
        re.compile(r"\bStable\s+Diffusion\b", re.IGNORECASE),
    ],
    "Claude": [
        re.compile(r"\bClaude\b(?:\s+(?:AI|Anthropic))?", re.IGNORECASE),
    ],
    "Perplexity": [
        re.compile(r"\bPerplexity(?:\s+AI)?\b", re.IGNORECASE),
    ],
    "Bing Chat": [
        re.compile(r"\bBing\s+(?:Chat|AI)\b", re.IGNORECASE),
    ],
    "LLM (Generic)": [
        re.compile(
            r"\b(?:large\s+language\s+model|LLM)s?\b",
            re.IGNORECASE,
        ),
    ],
    "AI Chatbot (Generic)": [
        re.compile(
            r"\b(?:AI\s+chatbot|chatbot|conversational\s+AI|AI\s+assistant)\b",
            re.IGNORECASE,
        ),
    ],
    "Generative AI (Generic)": [
        re.compile(
            r"\b(?:generative\s+(?:artificial\s+intelligence|AI))"
            r"|(?:GenAI|GAI)\b",
            re.IGNORECASE,
        ),
    ],
}

# Research designs (11 categories)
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
# Text extraction helper
# ---------------------------------------------------------------------------

def _get_searchable_text(article: dict) -> str:
    """Extract combined text from article for classification.

    Uses title + abstract + keywords to maximize match chance.
    """
    parts = []

    # Title
    title = article.get("title", "")
    if title and isinstance(title, str):
        parts.append(title)

    # Abstract (use first available)
    for field in ("abstract", "abstract_raw"):
        val = article.get(field)
        if val and isinstance(val, str):
            parts.append(val)
            break

    # Keywords
    for kw_field in ("manual_tags", "automatic_tags", "author_keywords",
                      "keywords_plus", "openalex_keywords"):
        val = article.get(kw_field)
        if isinstance(val, str) and val:
            parts.append(val)
        elif isinstance(val, list):
            parts.append(" ".join(str(k) for k in val))

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Classification functions (multi-label)
# ---------------------------------------------------------------------------

def classify_educational_levels(article: dict) -> list[str]:
    """Classify article into educational level(s). Multi-label."""
    text = _get_searchable_text(article)
    if not text:
        return ["Not specified / General"]

    matched = []
    for level, patterns in EDUCATIONAL_LEVEL_PATTERNS.items():
        if level == "Not specified / General":
            continue  # Fallback handled below
        for pat in patterns:
            if pat.search(text):
                matched.append(level)
                break

    return matched if matched else ["Not specified / General"]


def classify_ct_dimensions(article: dict) -> list[str]:
    """Classify article CT dimensions. Multi-label."""
    text = _get_searchable_text(article)
    if not text:
        return ["Critical Thinking (Generic)"]

    matched = []
    for dim, patterns in CT_DIMENSION_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                matched.append(dim)
                break

    # If nothing matched but text mentions critical thinking broadly
    if not matched:
        if re.search(r"\bcritical\s+thinking\b", text, re.IGNORECASE):
            matched.append("Critical Thinking (Generic)")

    return matched if matched else ["Critical Thinking (Generic)"]


def classify_ai_tools(article: dict) -> list[str]:
    """Classify AI tools mentioned in article. Multi-label."""
    text = _get_searchable_text(article)
    if not text:
        return ["Generative AI (Generic)"]

    matched = []
    for tool, patterns in AI_TOOL_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                matched.append(tool)
                break

    return matched if matched else ["Generative AI (Generic)"]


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
# Article enrichment
# ---------------------------------------------------------------------------

def enrich_articles(articles: list[dict]) -> dict:
    """Add classification fields to each article.

    Prefers LLM-extracted population_sample data (Phase 7a) over regex when
    available and extraction_status == "ok".

    Returns summary statistics dict.
    """
    stats = {
        "total": len(articles),
        "levels": Counter(),
        "ct_dims": Counter(),
        "ai_tools": Counter(),
        "designs": Counter(),
        "level_source": Counter(),
    }

    for art in articles:
        # Educational level: prefer LLM data from Phase 7a
        pop = art.get("population_sample")
        if (pop and isinstance(pop, dict)
                and pop.get("extraction_status") == "ok"
                and pop.get("population_category")):
            levels = [pop["population_category"]]
            stats["level_source"]["llm"] += 1
        else:
            levels = classify_educational_levels(art)
            stats["level_source"]["regex"] += 1

        # CT, tools, design: remain regex-based
        ct_dims = classify_ct_dimensions(art)
        tools = classify_ai_tools(art)
        designs = classify_research_design(art)

        art["educational_levels"] = levels
        art["ct_dimensions"] = ct_dims
        art["ai_tools_identified"] = tools
        art["research_design"] = designs

        for lv in levels:
            stats["levels"][lv] += 1
        for d in ct_dims:
            stats["ct_dims"][d] += 1
        for t in tools:
            stats["ai_tools"][t] += 1
        for rd in designs:
            stats["designs"][rd] += 1

    return stats


# ---------------------------------------------------------------------------
# Manual review list for remaining unclassified articles
# ---------------------------------------------------------------------------

def generate_manual_review_list(articles: list[dict], output_dir: Path) -> dict:
    """Generate MD and CSV files listing articles needing manual review.

    Includes articles classified as 'Not specified / General' AND articles
    where LLM extraction confidence is 'low'.

    Returns dict with unclassified_count and file paths.
    """
    unclassified = []
    for art in articles:
        levels = art.get("educational_levels", [])
        pop = art.get("population_sample", {})
        low_confidence = (
            isinstance(pop, dict)
            and pop.get("extraction_status") == "ok"
            and pop.get("confidence") == "low"
        )
        if levels != ["Not specified / General"] and not low_confidence:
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
        searchable = _get_searchable_text(art)[:400]
        unclassified.append({
            "key": key,
            "title": title,
            "abstract_preview": abstract,
            "keywords": keywords,
            "searchable_preview": searchable,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"unclassified_count": len(unclassified)}

    if not unclassified:
        logger.info("No unclassified articles remaining — skipping manual review list.")
        return stats

    # Generate Markdown file
    md_path = output_dir / "manual_review_unclassified.md"
    md_lines = [
        "# Manual Review: Unclassified Articles",
        "",
        f"**Total articles for review**: {len(unclassified)}",
        "",
        "These articles were classified as 'Not specified / General' by the automated",
        "regex patterns. Review each entry and assign the appropriate educational level.",
        "",
        "| # | Key | Title | Keywords | Abstract Preview |",
        "|---|-----|-------|----------|------------------|",
    ]
    for i, item in enumerate(unclassified, 1):
        # Escape pipe characters in content for markdown table
        title = item["title"].replace("|", "\\|")
        kw = item["keywords"].replace("|", "\\|")
        abstract = item["abstract_preview"].replace("|", "\\|").replace("\n", " ")
        md_lines.append(f"| {i} | {item['key']} | {title} | {kw} | {abstract} |")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info(f"Manual review MD saved: {md_path}")
    stats["md_path"] = str(md_path)

    # Generate CSV file
    csv_path = output_dir / "manual_review_unclassified.csv"
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["key", "title", "keywords", "abstract_preview",
                             "suggested_level", "notes"],
            )
            writer.writeheader()
            for item in unclassified:
                writer.writerow({
                    "key": item["key"],
                    "title": item["title"],
                    "keywords": item["keywords"],
                    "abstract_preview": item["abstract_preview"],
                    "suggested_level": "",
                    "notes": "",
                })
        logger.info(f"Manual review CSV saved: {csv_path}")
        stats["csv_path"] = str(csv_path)
    except PermissionError:
        logger.warning(f"CSV file locked (open in Excel?): {csv_path} — MD file is available")

    return stats


# ---------------------------------------------------------------------------
# Plotly helper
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


# ---------------------------------------------------------------------------
# Analysis 1: Educational Level Distribution
# ---------------------------------------------------------------------------

def analyze_educational_levels(articles: list[dict], output_dir: Path) -> dict:
    """Bar chart of educational level distribution."""
    import plotly.graph_objects as go

    counter = Counter()
    for art in articles:
        for lv in art.get("educational_levels", []):
            counter[lv] += 1

    if not counter:
        return {"status": "no_data"}

    # Sort by count descending
    sorted_items = counter.most_common()
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    total = len(articles)
    pcts = [round(v / total * 100, 1) for v in values]

    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        text=[f"{v} ({p}%)" for v, p in zip(values, pcts)],
        textposition="auto",
        marker_color=[colors[i % len(colors)] for i in range(len(labels))],
    ))

    fig.update_layout(
        title="Educational Level Distribution in Corpus",
        xaxis_title="Number of Articles",
        yaxis_title="Educational Level",
        height=500,
        margin=dict(l=250, r=50, t=80, b=50),
        yaxis=dict(autorange="reversed"),
    )

    charts = _save_plotly_figure(fig, output_dir, "educational_level_distribution")

    return {
        "status": "ok",
        "distribution": dict(counter.most_common()),
        "total_articles": total,
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 2: Level x CT Dimension Crosstab (Heatmap)
# ---------------------------------------------------------------------------

def analyze_level_ct_crosstab(articles: list[dict], output_dir: Path) -> dict:
    """Heatmap of educational level vs CT dimension."""
    import plotly.graph_objects as go

    # Build crosstab
    crosstab: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_levels = set()
    all_dims = set()

    for art in articles:
        levels = art.get("educational_levels", [])
        dims = art.get("ct_dimensions", [])
        for lv in levels:
            for dim in dims:
                crosstab[lv][dim] += 1
                all_levels.add(lv)
                all_dims.add(dim)

    if not all_levels or not all_dims:
        return {"status": "no_data"}

    # Sort for consistent display
    level_order = [lv for lv in EDUCATIONAL_LEVEL_PATTERNS if lv in all_levels]
    dim_order = [d for d in CT_DIMENSION_PATTERNS if d in all_dims]

    z = []
    for lv in level_order:
        row = [crosstab[lv].get(d, 0) for d in dim_order]
        z.append(row)

    fig = go.Figure(go.Heatmap(
        z=z,
        x=dim_order,
        y=level_order,
        colorscale="YlOrRd",
        text=z,
        texttemplate="%{text}",
        textfont=dict(size=10),
        hovertemplate="Level: %{y}<br>CT Dimension: %{x}<br>Count: %{z}<extra></extra>",
    ))

    fig.update_layout(
        title="Educational Level vs Critical Thinking Dimension",
        xaxis_title="CT Dimension",
        yaxis_title="Educational Level",
        height=600,
        margin=dict(l=250, r=50, t=80, b=200),
        xaxis=dict(tickangle=-45),
    )

    charts = _save_plotly_figure(fig, output_dir, "level_ct_heatmap")

    return {
        "status": "ok",
        "crosstab": {lv: dict(dims) for lv, dims in crosstab.items()},
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 3: Sankey — Level -> CT -> AI Tool
# ---------------------------------------------------------------------------

def analyze_sankey_level_ct_tool(articles: list[dict], output_dir: Path) -> dict:
    """Sankey diagram: educational level -> CT dimension -> AI tool."""
    import plotly.graph_objects as go

    # Collect flows
    flow_level_ct: Counter = Counter()
    flow_ct_tool: Counter = Counter()

    for art in articles:
        levels = art.get("educational_levels", [])
        dims = art.get("ct_dimensions", [])
        tools = art.get("ai_tools_identified", [])

        for lv in levels:
            for dim in dims:
                flow_level_ct[(lv, dim)] += 1
        for dim in dims:
            for tool in tools:
                flow_ct_tool[(dim, tool)] += 1

    if not flow_level_ct and not flow_ct_tool:
        return {"status": "no_data"}

    # Build unique node labels
    all_levels = sorted(set(k[0] for k in flow_level_ct))
    all_dims = sorted(set(k[1] for k in flow_level_ct) | set(k[0] for k in flow_ct_tool))
    all_tools = sorted(set(k[1] for k in flow_ct_tool))

    node_labels = all_levels + all_dims + all_tools
    node_idx = {label: i for i, label in enumerate(node_labels)}

    # Colors for three groups
    n_levels = len(all_levels)
    n_dims = len(all_dims)
    n_tools = len(all_tools)

    level_colors = ["rgba(31, 119, 180, 0.8)"] * n_levels
    dim_colors = ["rgba(44, 160, 44, 0.8)"] * n_dims
    tool_colors = ["rgba(214, 39, 40, 0.8)"] * n_tools
    node_colors = level_colors + dim_colors + tool_colors

    sources, targets, values = [], [], []

    # Filter to top flows to avoid clutter (min threshold)
    min_flow = max(1, len(articles) // 100)

    for (lv, dim), count in flow_level_ct.items():
        if count >= min_flow:
            sources.append(node_idx[lv])
            targets.append(node_idx[dim])
            values.append(count)

    for (dim, tool), count in flow_ct_tool.items():
        if count >= min_flow:
            sources.append(node_idx[dim])
            targets.append(node_idx[tool])
            values.append(count)

    if not sources:
        return {"status": "no_data", "reason": "flows below threshold"}

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=node_labels,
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
        title="Flow: Educational Level -> CT Dimension -> AI Tool",
        height=700,
        font_size=11,
    )

    charts = _save_plotly_figure(fig, output_dir, "sankey_level_ct_tool")

    return {
        "status": "ok",
        "n_flows": len(sources),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 4: Temporal Evolution by Level (Stacked Area)
# ---------------------------------------------------------------------------

def analyze_temporal_evolution(articles: list[dict], output_dir: Path) -> dict:
    """Stacked area chart of educational levels over time."""
    import plotly.graph_objects as go

    # Collect year x level counts
    year_level: defaultdict[int, Counter] = defaultdict(Counter)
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
        for lv in art.get("educational_levels", []):
            year_level[year][lv] += 1

    if not year_level:
        return {"status": "no_data"}

    years = sorted(year_level.keys())
    # Get all levels that appear
    all_levels = set()
    for counts in year_level.values():
        all_levels.update(counts.keys())

    # Order by overall frequency
    level_totals = Counter()
    for counts in year_level.values():
        level_totals.update(counts)
    ordered_levels = [lv for lv, _ in level_totals.most_common()]

    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    fig = go.Figure()
    for i, lv in enumerate(ordered_levels):
        y_vals = [year_level[yr].get(lv, 0) for yr in years]
        fig.add_trace(go.Scatter(
            x=years,
            y=y_vals,
            name=lv,
            mode="lines",
            stackgroup="one",
            line=dict(width=0.5),
            fillcolor=colors[i % len(colors)],
        ))

    fig.update_layout(
        title="Temporal Evolution of Educational Levels in Research",
        xaxis_title="Year",
        yaxis_title="Number of Articles",
        height=550,
        legend=dict(font=dict(size=10)),
        hovermode="x unified",
    )

    charts = _save_plotly_figure(fig, output_dir, "temporal_evolution_levels")

    return {
        "status": "ok",
        "year_range": (min(years), max(years)),
        "n_years": len(years),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 5: Research Design by Level (Bubble Chart)
# ---------------------------------------------------------------------------

def analyze_research_design_by_level(articles: list[dict], output_dir: Path) -> dict:
    """Bubble chart of research design vs educational level."""
    import plotly.graph_objects as go

    # Build crosstab
    crosstab: defaultdict[str, Counter] = defaultdict(Counter)
    for art in articles:
        levels = art.get("educational_levels", [])
        designs = art.get("research_design", [])
        if not designs:
            designs = ["Not specified"]
        for lv in levels:
            for d in designs:
                crosstab[lv][d] += 1

    if not crosstab:
        return {"status": "no_data"}

    all_levels = sorted(crosstab.keys())
    all_designs = sorted(set(d for counts in crosstab.values() for d in counts))

    # Build bubble data
    x_vals, y_vals, sizes, texts = [], [], [], []
    for lv in all_levels:
        for d in all_designs:
            count = crosstab[lv].get(d, 0)
            if count > 0:
                x_vals.append(d)
                y_vals.append(lv)
                sizes.append(count)
                texts.append(f"{count}")

    if not sizes:
        return {"status": "no_data"}

    max_size = max(sizes)
    # Scale bubble sizes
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
        hovertemplate="Design: %{x}<br>Level: %{y}<br>Count: %{text}<extra></extra>",
    ))

    fig.update_layout(
        title="Research Design by Educational Level",
        xaxis_title="Research Design",
        yaxis_title="Educational Level",
        height=600,
        margin=dict(l=250, r=50, t=80, b=200),
        xaxis=dict(tickangle=-45),
    )

    charts = _save_plotly_figure(fig, output_dir, "bubble_design_by_level")

    return {
        "status": "ok",
        "n_combinations": len(sizes),
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 6: Radar CT Dimensions by Level
# ---------------------------------------------------------------------------

def analyze_radar_ct_by_level(articles: list[dict], output_dir: Path) -> dict:
    """Radar/polar chart of CT dimensions per educational level."""
    import plotly.graph_objects as go

    # Build level -> dimension counts
    level_dims: defaultdict[str, Counter] = defaultdict(Counter)
    for art in articles:
        for lv in art.get("educational_levels", []):
            for dim in art.get("ct_dimensions", []):
                level_dims[lv][dim] += 1

    if not level_dims:
        return {"status": "no_data"}

    # Select top levels by article count (max 6 for readability)
    level_totals = Counter()
    for lv, dims in level_dims.items():
        level_totals[lv] = sum(dims.values())
    top_levels = [lv for lv, _ in level_totals.most_common(6)]

    # Use all CT dimensions as categories
    all_dims = [d for d in CT_DIMENSION_PATTERNS.keys()]

    colors = [
        "rgba(31, 119, 180, 0.6)", "rgba(255, 127, 14, 0.6)",
        "rgba(44, 160, 44, 0.6)", "rgba(214, 39, 40, 0.6)",
        "rgba(148, 103, 189, 0.6)", "rgba(140, 86, 75, 0.6)",
    ]

    # --- Normalized radar (percentage per level, excluding generic CT) ---
    # Exclude "Critical Thinking (Generic)" so specific dimensions spread out
    specific_dims = [d for d in all_dims if d != "Critical Thinking (Generic)"]

    fig_norm = go.Figure()
    for i, lv in enumerate(top_levels):
        raw = [level_dims[lv].get(d, 0) for d in specific_dims]
        total = sum(raw) or 1
        values = [v / total * 100 for v in raw]
        values_closed = values + [values[0]]
        dims_closed = specific_dims + [specific_dims[0]]

        fig_norm.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=dims_closed,
            fill="toself",
            name=f"{lv} (n={total})",
            fillcolor=colors[i % len(colors)],
            line=dict(width=2),
        ))

    fig_norm.update_layout(
        title="CT Specific Dimensions by Educational Level – Normalized % (Top 6)",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, None],
                            ticksuffix="%"),
        ),
        height=700,
        showlegend=True,
        legend=dict(font=dict(size=10)),
    )

    charts = _save_plotly_figure(fig_norm, output_dir, "radar_ct_by_level")

    # --- Raw counts radar (kept as secondary chart) ---
    fig_raw = go.Figure()
    for i, lv in enumerate(top_levels):
        values = [level_dims[lv].get(d, 0) for d in all_dims]
        values_closed = values + [values[0]]
        dims_closed = all_dims + [all_dims[0]]

        fig_raw.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=dims_closed,
            fill="toself",
            name=lv,
            fillcolor=colors[i % len(colors)],
            line=dict(width=2),
        ))

    fig_raw.update_layout(
        title="CT Dimensions by Educational Level – Raw Counts (Top 6 Levels)",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, None]),
        ),
        height=700,
        showlegend=True,
        legend=dict(font=dict(size=10)),
    )

    charts_raw = _save_plotly_figure(fig_raw, output_dir, "radar_ct_by_level_raw")
    charts.update(charts_raw)

    return {
        "status": "ok",
        "levels_shown": top_levels,
        "charts": charts,
    }


# ---------------------------------------------------------------------------
# Analysis 7: Sample Size Distribution (requires Phase 7a data)
# ---------------------------------------------------------------------------

def analyze_sample_sizes(articles: list[dict], output_dir: Path) -> dict:
    """Histogram + box plot of sample sizes from LLM extraction."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sizes_by_level: defaultdict[str, list[int]] = defaultdict(list)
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
        cat = pop.get("population_category", "Not specified / General")
        sizes_by_level[cat].append(ss)

    if not all_sizes:
        return {"status": "no_data"}

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sample Size Distribution", "Sample Size by Level"),
        column_widths=[0.5, 0.5],
    )

    # Histogram
    fig.add_trace(
        go.Histogram(x=all_sizes, nbinsx=30, marker_color="#1f77b4", name="All"),
        row=1, col=1,
    )

    # Box plot by level (top levels with data)
    sorted_levels = sorted(sizes_by_level.items(), key=lambda x: len(x[1]), reverse=True)
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    for i, (level, sizes) in enumerate(sorted_levels[:8]):
        fig.add_trace(
            go.Box(y=sizes, name=level[:30], marker_color=colors[i % len(colors)]),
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
# Analysis 8: Geographic Distribution (requires Phase 7a data)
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
# Analysis 9: Discipline Distribution (requires Phase 7a data)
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
    level_result: dict,
    crosstab_result: dict,
    sankey_result: dict,
    temporal_result: dict,
    design_result: dict,
    radar_result: dict,
    enrichment_stats: dict,
    output_dir: Path,
    sample_result: dict | None = None,
    geo_result: dict | None = None,
    discipline_result: dict | None = None,
) -> None:
    """Generate educational_ct_report.md."""

    lines = [
        "# Phase 7: Educational Population & Critical Thinking Level Analysis",
        "",
        "## Summary",
        "",
        f"- **Total articles analyzed**: {enrichment_stats.get('total', 0)}",
    ]

    # Population/Sample data source summary
    level_source = enrichment_stats.get("level_source", {})
    if level_source:
        llm_n = level_source.get("llm", 0)
        regex_n = level_source.get("regex", 0)
        lines.append(f"- **Level classification source**: LLM={llm_n}, regex={regex_n}")
    lines.append("")

    # Educational level distribution
    lines.append("## 1. Educational Level Distribution")
    lines.append("")
    if level_result.get("status") == "ok":
        dist = level_result.get("distribution", {})
        total = level_result.get("total_articles", 1)
        lines.append("| Level | Count | % |")
        lines.append("|-------|------:|--:|")
        for lv, count in dist.items():
            pct = round(count / total * 100, 1)
            lines.append(f"| {lv} | {count} | {pct}% |")
        lines.append("")

        # Key findings
        top_level = next(iter(dist)) if dist else "N/A"
        top_count = next(iter(dist.values())) if dist else 0
        top_pct = round(top_count / total * 100, 1) if total else 0
        lines.append(f"**Key finding**: {top_level} dominates with {top_count} articles ({top_pct}%).")
        lines.append("")
    else:
        lines.append("No data available.")
        lines.append("")

    # CT dimensions
    lines.append("## 2. Educational Level vs CT Dimension")
    lines.append("")
    if crosstab_result.get("status") == "ok":
        lines.append("See `level_ct_heatmap.html` for the interactive heatmap.")
        lines.append("")
        # Summary of top cross-tabulations
        crosstab = crosstab_result.get("crosstab", {})
        top_combos = []
        for lv, dims in crosstab.items():
            for dim, count in dims.items():
                top_combos.append((lv, dim, count))
        top_combos.sort(key=lambda x: x[2], reverse=True)
        if top_combos:
            lines.append("**Top 5 Level-Dimension combinations:**")
            lines.append("")
            lines.append("| Level | CT Dimension | Count |")
            lines.append("|-------|-------------|------:|")
            for lv, dim, count in top_combos[:5]:
                lines.append(f"| {lv} | {dim} | {count} |")
            lines.append("")
    else:
        lines.append("No data available.")
        lines.append("")

    # Sankey
    lines.append("## 3. Flow: Educational Level -> CT Dimension -> AI Tool")
    lines.append("")
    if sankey_result.get("status") == "ok":
        lines.append(f"Sankey diagram with {sankey_result.get('n_flows', 0)} flows.")
        lines.append("See `sankey_level_ct_tool.html` for the interactive diagram.")
    else:
        lines.append("No data available or flows below threshold.")
    lines.append("")

    # Temporal evolution
    lines.append("## 4. Temporal Evolution of Educational Levels")
    lines.append("")
    if temporal_result.get("status") == "ok":
        yr = temporal_result.get("year_range", (0, 0))
        lines.append(f"Coverage: {yr[0]}-{yr[1]} ({temporal_result.get('n_years', 0)} years).")
        lines.append("See `temporal_evolution_levels.html` for the stacked area chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # Research design
    lines.append("## 5. Research Design by Educational Level")
    lines.append("")
    if design_result.get("status") == "ok":
        lines.append(
            f"Bubble chart with {design_result.get('n_combinations', 0)} "
            "design-level combinations."
        )
        lines.append("See `bubble_design_by_level.html` for the interactive chart.")
    else:
        lines.append("No data available.")
    lines.append("")

    # Radar
    lines.append("## 6. CT Dimensions Radar by Educational Level")
    lines.append("")
    if radar_result.get("status") == "ok":
        levels_shown = radar_result.get("levels_shown", [])
        lines.append(f"Radar chart showing top {len(levels_shown)} levels:")
        for lv in levels_shown:
            lines.append(f"  - {lv}")
        lines.append("See `radar_ct_by_level.html` for the interactive radar.")
    else:
        lines.append("No data available.")
    lines.append("")

    # Enrichment stats
    lines.append("## Enrichment Statistics")
    lines.append("")
    ct_stats = enrichment_stats.get("ct_dims", {})
    if ct_stats:
        lines.append("**CT Dimensions detected:**")
        lines.append("")
        lines.append("| Dimension | Count |")
        lines.append("|-----------|------:|")
        for dim, count in ct_stats.most_common():
            lines.append(f"| {dim} | {count} |")
        lines.append("")

    ai_stats = enrichment_stats.get("ai_tools", {})
    if ai_stats:
        lines.append("**AI Tools identified:**")
        lines.append("")
        lines.append("| Tool | Count |")
        lines.append("|------|------:|")
        for tool, count in ai_stats.most_common():
            lines.append(f"| {tool} | {count} |")
        lines.append("")

    design_stats = enrichment_stats.get("designs", {})
    if design_stats:
        lines.append("**Research Designs:**")
        lines.append("")
        lines.append("| Design | Count |")
        lines.append("|--------|------:|")
        for d, count in design_stats.most_common():
            lines.append(f"| {d} | {count} |")
        lines.append("")

    # Population/Sample Data section (from Phase 7a)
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

    # Write report
    report_path = output_dir / "educational_ct_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report saved: {report_path}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_phase7(articles: list[dict]) -> dict:
    """Run Phase 7: Educational Population & Critical Thinking Level Analysis.

    Returns dict with status, analyses_completed, charts_saved.
    """
    output_dir = EDUCATIONAL_CT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Phase 7: Educational Population & Critical Thinking Level Analysis")
    logger.info(f"Corpus size: {len(articles)} articles")
    logger.info("=" * 60)

    # Step 1: Enrich articles with classifications
    logger.info("Enriching articles with educational level & CT classifications...")
    enrichment_stats = enrich_articles(articles)
    logger.info(
        f"Enrichment complete: {len(enrichment_stats['levels'])} levels, "
        f"{len(enrichment_stats['ct_dims'])} CT dims, "
        f"{len(enrichment_stats['ai_tools'])} AI tools, "
        f"{len(enrichment_stats['designs'])} designs detected"
    )

    # Generate manual review list for remaining unclassified articles
    review_stats = generate_manual_review_list(articles, output_dir)
    logger.info(f"Manual review needed: {review_stats['unclassified_count']} articles")

    analyses_completed = 0
    total_charts = 0

    # Analysis 1: Educational Level Distribution
    try:
        level_result = analyze_educational_levels(articles, output_dir)
        if level_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += level_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Educational level distribution failed: {e}")
        level_result = {"status": "error", "error": str(e)}

    # Analysis 2: Level x CT Dimension Crosstab
    try:
        crosstab_result = analyze_level_ct_crosstab(articles, output_dir)
        if crosstab_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += crosstab_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Level-CT crosstab failed: {e}")
        crosstab_result = {"status": "error", "error": str(e)}

    # Analysis 3: Sankey Level -> CT -> Tool
    try:
        sankey_result = analyze_sankey_level_ct_tool(articles, output_dir)
        if sankey_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += sankey_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Sankey analysis failed: {e}")
        sankey_result = {"status": "error", "error": str(e)}

    # Analysis 4: Temporal Evolution
    try:
        temporal_result = analyze_temporal_evolution(articles, output_dir)
        if temporal_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += temporal_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Temporal evolution analysis failed: {e}")
        temporal_result = {"status": "error", "error": str(e)}

    # Analysis 5: Research Design by Level
    try:
        design_result = analyze_research_design_by_level(articles, output_dir)
        if design_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += design_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Research design analysis failed: {e}")
        design_result = {"status": "error", "error": str(e)}

    # Analysis 6: Radar CT by Level
    try:
        radar_result = analyze_radar_ct_by_level(articles, output_dir)
        if radar_result.get("status") != "no_data":
            analyses_completed += 1
            total_charts += radar_result.get("charts", 0)
    except Exception as e:
        logger.error(f"Radar CT analysis failed: {e}")
        radar_result = {"status": "error", "error": str(e)}

    # Analyses 7-9: Population/Sample data (only when Phase 7a data exists)
    has_pop_data = any(
        isinstance(art.get("population_sample"), dict)
        and art["population_sample"].get("extraction_status") == "ok"
        for art in articles
    )

    sample_result: dict = {"status": "no_data"}
    geo_result: dict = {"status": "no_data"}
    discipline_result: dict = {"status": "no_data"}

    if has_pop_data:
        logger.info("Phase 7a data detected — running population/sample analyses...")

        # Analysis 7: Sample Size Distribution
        try:
            sample_result = analyze_sample_sizes(articles, output_dir)
            if sample_result.get("status") != "no_data":
                analyses_completed += 1
                total_charts += sample_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Sample size analysis failed: {e}")
            sample_result = {"status": "error", "error": str(e)}

        # Analysis 8: Geographic Distribution
        try:
            geo_result = analyze_geographic_distribution(articles, output_dir)
            if geo_result.get("status") != "no_data":
                analyses_completed += 1
                total_charts += geo_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Geographic distribution analysis failed: {e}")
            geo_result = {"status": "error", "error": str(e)}

        # Analysis 9: Discipline Distribution
        try:
            discipline_result = analyze_discipline_distribution(articles, output_dir)
            if discipline_result.get("status") != "no_data":
                analyses_completed += 1
                total_charts += discipline_result.get("charts", 0)
        except Exception as e:
            logger.error(f"Discipline distribution analysis failed: {e}")
            discipline_result = {"status": "error", "error": str(e)}
    else:
        logger.info("No Phase 7a data — skipping population/sample analyses (7-9)")

    # Generate report
    try:
        _generate_report(
            level_result, crosstab_result, sankey_result,
            temporal_result, design_result, radar_result,
            enrichment_stats, output_dir,
            sample_result=sample_result if has_pop_data else None,
            geo_result=geo_result if has_pop_data else None,
            discipline_result=discipline_result if has_pop_data else None,
        )
    except Exception as e:
        logger.error(f"Report generation failed: {e}")

    # Save data JSON
    level_source = enrichment_stats.get("level_source", {})
    data_export = {
        "enrichment_stats": {
            "total": enrichment_stats["total"],
            "levels": dict(enrichment_stats["levels"].most_common()),
            "ct_dims": dict(enrichment_stats["ct_dims"].most_common()),
            "ai_tools": dict(enrichment_stats["ai_tools"].most_common()),
            "designs": dict(enrichment_stats["designs"].most_common()),
            "level_source": dict(level_source) if isinstance(level_source, Counter) else level_source,
        },
        "level_distribution": level_result.get("distribution", {}),
        "crosstab": crosstab_result.get("crosstab", {}),
        "sankey_flows": sankey_result.get("n_flows", 0),
        "temporal_year_range": temporal_result.get("year_range"),
        "design_combinations": design_result.get("n_combinations", 0),
        "radar_levels_shown": radar_result.get("levels_shown", []),
    }

    # Add population/sample stats when available
    if has_pop_data:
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

    try:
        save_json(data_export, output_dir / "educational_ct_data.json")
    except Exception as e:
        logger.error(f"Data JSON save failed: {e}")

    total_possible = 9 if has_pop_data else 6
    result = {
        "status": "ok",
        "analyses_completed": analyses_completed,
        "charts_saved": total_charts,
        "output_dir": str(output_dir),
        "has_population_data": has_pop_data,
    }
    logger.info(
        f"Phase 7 complete - {analyses_completed}/{total_possible} analyses, "
        f"{total_charts} charts saved"
    )
    return result

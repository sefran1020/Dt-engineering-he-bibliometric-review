"""
Verification Module for Inductive Topic Discovery
====================================================
Pure functions for hallucination control, grounding verification,
structural signatures, and thematic package matching.

Mejoras 5 (verificacion de sintesis mas fuerte),
        9 (metricas de grounding separadas),
       10 (paquete tematico en vez de matching exacto).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("bibliometrico.inductive.verification")


# ---------------------------------------------------------------------------
# Dataclasses (Mejora 9)
# ---------------------------------------------------------------------------

@dataclass
class GroundingReport:
    """
    Separated grounding metrics.

    Always reports four dimensions independently plus a weighted combined score,
    reinforcing transparency in verification methodology.
    """
    quote_grounding: float = 0.0
    article_grounding: float = 0.0
    taxonomy_grounding: float = 0.0
    theme_reference_grounding: float = 0.0
    combined: float = 0.0
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "quote_grounding": round(self.quote_grounding, 3),
            "article_grounding": round(self.article_grounding, 3),
            "taxonomy_grounding": round(self.taxonomy_grounding, 3),
            "theme_reference_grounding": round(self.theme_reference_grounding, 3),
            "combined": round(self.combined, 3),
            "n_flags": len(self.flags),
            "flags": self.flags[:20],  # limit output size
        }

    @staticmethod
    def compute_combined(
        quote: float, article: float, taxonomy: float, theme_ref: float
    ) -> float:
        """Weighted combined grounding score."""
        return round(0.40 * quote + 0.25 * article + 0.20 * taxonomy + 0.15 * theme_ref, 3)


@dataclass
class StructuralSignature:
    """
    Structural signature for a synthesized theme (Mejora 5).

    Each final theme gets a complete provenance trace: where it came from,
    what evidence supports it, and how well it is grounded.
    """
    name: str = ""
    definition: str = ""
    source_batches: list[int] = field(default_factory=list)
    associated_articles: list[str] = field(default_factory=list)
    supporting_quotes: list[str] = field(default_factory=list)
    subtopics: list[str] = field(default_factory=list)
    grounding: GroundingReport = field(default_factory=GroundingReport)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "definition": self.definition,
            "source_batches": self.source_batches,
            "associated_articles": self.associated_articles[:20],
            "supporting_quotes": self.supporting_quotes[:10],
            "subtopics": self.subtopics,
            "grounding": self.grounding.to_dict(),
        }


@dataclass
class ThematicPackage:
    """
    Thematic package for verification (Mejora 10).

    Instead of verifying just the label string, we verify against the
    full conceptual package: name + subtopics + related concepts + articles.
    """
    name: str
    subtopics: list[str] = field(default_factory=list)
    related_concepts: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)

    def match_score(self, reference: str) -> float:
        """
        Compute how well a reference string matches this thematic package.

        Returns a score between 0 and 1.
        """
        ref_lower = normalize_text(reference)
        if not ref_lower:
            return 0.0

        # Exact name match
        name_norm = normalize_text(self.name)
        if ref_lower == name_norm:
            return 1.0

        # Partial name match (substring)
        if ref_lower in name_norm or name_norm in ref_lower:
            return 0.9

        # Word overlap with name
        name_overlap = text_overlap(ref_lower, name_norm)
        if name_overlap > 0.5:
            return 0.7 + 0.3 * name_overlap

        # Check against subtopics
        for sub in self.subtopics:
            sub_norm = normalize_text(sub)
            if ref_lower in sub_norm or sub_norm in ref_lower:
                return 0.8
            if text_overlap(ref_lower, sub_norm) > 0.5:
                return 0.6

        # Check against related concepts
        for concept in self.related_concepts:
            concept_norm = normalize_text(concept)
            if ref_lower in concept_norm or concept_norm in ref_lower:
                return 0.7
            if text_overlap(ref_lower, concept_norm) > 0.5:
                return 0.5

        # Fallback: word overlap with all package text
        all_text = " ".join([self.name] + self.subtopics + self.related_concepts)
        all_norm = normalize_text(all_text)
        return min(text_overlap(ref_lower, all_norm), 0.4)


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize text for flexible comparison."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_overlap(text_a: str, text_b: str) -> float:
    """Compute word overlap between two texts (Jaccard-like)."""
    words_a = set(normalize_text(text_a).split())
    words_b = set(normalize_text(text_b).split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


def find_quote_in_text(
    quote: str, text: str, threshold: float = 0.75
) -> tuple[bool, float, str]:
    """
    Verify if a quote exists in the original text.

    Returns:
        tuple: (found, similarity_score, confidence_level)
        Confidence levels:
            - verified_exact: score >= 0.90
            - verified_approximate: score >= 0.75
            - warning_paraphrase: score >= 0.60
            - hallucination_flag: score < 0.60
    """
    if not quote or not text:
        return False, 0.0, "hallucination_flag"

    quote_norm = normalize_text(quote)
    text_norm = normalize_text(text)

    # Exact match
    if quote_norm in text_norm:
        return True, 1.0, "verified_exact"

    # Short quotes
    quote_words = quote_norm.split()
    if len(quote_words) < 3:
        found = quote_norm in text_norm
        if found:
            return True, 1.0, "verified_exact"
        return False, 0.0, "hallucination_flag"

    # Sliding window best match
    text_words = text_norm.split()
    window_size = len(quote_words)
    best_score = 0.0

    for i in range(len(text_words) - window_size + 1):
        window = text_words[i : i + window_size]
        matches = sum(1 for qw, tw in zip(quote_words, window) if qw == tw)
        score = matches / len(quote_words)
        best_score = max(best_score, score)

    # N-gram fallback
    if best_score < threshold:
        for n in range(min(6, len(quote_words)), 3, -1):
            for i in range(len(quote_words) - n + 1):
                ngram = " ".join(quote_words[i : i + n])
                if ngram in text_norm:
                    best_score = max(best_score, n / len(quote_words))
                    break

    # Classify confidence
    if best_score >= 0.90:
        confidence = "verified_exact"
    elif best_score >= 0.75:
        confidence = "verified_approximate"
    elif best_score >= 0.60:
        confidence = "warning_paraphrase"
    else:
        confidence = "hallucination_flag"

    return best_score >= threshold, best_score, confidence


# ---------------------------------------------------------------------------
# Theme evidence verification
# ---------------------------------------------------------------------------

def verify_theme_evidence(theme: dict, batch_articles: list[dict]) -> dict:
    """Verify evidence of a theme against original abstracts."""
    verification = {
        "theme_name": theme.get("name", "Unknown"),
        "evidence_verified": [],
        "evidence_unverified": [],
        "articles_verified": [],
        "articles_unverified": [],
        "grounding_score": 0.0,
        "quote_grounding": 0.0,
        "article_grounding": 0.0,
        "hallucination_flags": [],
    }

    # Build article lookup
    articles_by_key = {}
    for article in batch_articles:
        key = article.get("key", "")
        articles_by_key[key] = article
        if key:
            articles_by_key[key.lower()] = article
            match = re.match(r"([a-zA-Z]+)(\d{4})", key)
            if match:
                articles_by_key[f"{match.group(1).lower()}{match.group(2)}"] = article

    # Concatenate all text for global search
    all_text = " ".join(
        str(a.get("abstract", "")) + " " + str(a.get("title", ""))
        for a in batch_articles
    )

    # Verify evidence quotes
    evidence_list = theme.get("evidence", [])
    if isinstance(evidence_list, str):
        evidence_list = [evidence_list]

    verified_count = 0
    for quote in evidence_list:
        if not quote:
            continue

        found, score, confidence = find_quote_in_text(quote, all_text)

        if found:
            verification["evidence_verified"].append({
                "quote": quote,
                "score": round(score, 2),
                "confidence": confidence,
            })
            verified_count += 1
        elif confidence == "warning_paraphrase":
            verification["evidence_unverified"].append({
                "quote": quote,
                "score": round(score, 2),
                "confidence": confidence,
            })
            verification["hallucination_flags"].append(
                f"Paraphrase detected (score={score:.2f}), not verbatim: '{quote[:50]}...'"
            )
        else:
            verification["evidence_unverified"].append({
                "quote": quote,
                "score": round(score, 2),
                "confidence": confidence,
            })
            verification["hallucination_flags"].append(
                f"Quote not found in source texts (score={score:.2f}): '{quote[:50]}...'"
            )

    # Verify cited articles
    cited_articles = theme.get("articles", [])
    if isinstance(cited_articles, str):
        cited_articles = [cited_articles]

    for article_key in cited_articles:
        if not article_key:
            continue
        found_article = None
        for lookup_key in [article_key, article_key.lower()]:
            if lookup_key in articles_by_key:
                found_article = articles_by_key[lookup_key]
                break
        if found_article:
            verification["articles_verified"].append(article_key)
        else:
            verification["articles_unverified"].append(article_key)
            verification["hallucination_flags"].append(
                f"Article key not found in batch: '{article_key}'"
            )

    # Compute separated grounding scores (Mejora 9)
    quote_score = verified_count / len(evidence_list) if evidence_list else 1.0
    article_score = (
        len(verification["articles_verified"]) / len(cited_articles)
        if cited_articles
        else 1.0
    )

    verification["quote_grounding"] = round(quote_score, 3)
    verification["article_grounding"] = round(article_score, 3)
    verification["grounding_score"] = round(0.7 * quote_score + 0.3 * article_score, 3)

    return verification


def verify_batch_results(batch_result: dict, batch_articles: list[dict]) -> dict:
    """Verify all themes in a batch result against source abstracts."""
    themes = batch_result.get("themes", [])
    if not themes:
        return batch_result

    verification_results = []
    total_quote_grounding = 0.0
    total_article_grounding = 0.0
    hallucination_count = 0

    for theme in themes:
        verification = verify_theme_evidence(theme, batch_articles)
        verification_results.append(verification)
        total_quote_grounding += verification["quote_grounding"]
        total_article_grounding += verification["article_grounding"]
        hallucination_count += len(verification["hallucination_flags"])

        theme["_verification"] = {
            "grounding_score": verification["grounding_score"],
            "quote_grounding": verification["quote_grounding"],
            "article_grounding": verification["article_grounding"],
            "n_hallucination_flags": len(verification["hallucination_flags"]),
            "verified": verification["grounding_score"] >= 0.5,
        }

    n = len(themes)
    batch_result["_hallucination_control"] = {
        "total_themes": n,
        "avg_grounding_score": round(
            sum(v["grounding_score"] for v in verification_results) / n, 3
        ) if n else 0.0,
        "avg_quote_grounding": round(total_quote_grounding / n, 3) if n else 0.0,
        "avg_article_grounding": round(total_article_grounding / n, 3) if n else 0.0,
        "total_hallucination_flags": hallucination_count,
        "verification_details": verification_results,
    }

    if hallucination_count > 0:
        logger.warning(
            f"    Hallucination control: {hallucination_count} flags, "
            f"avg grounding: {batch_result['_hallucination_control']['avg_grounding_score']}"
        )

    return batch_result


# ---------------------------------------------------------------------------
# Theme reference verification (Mejora 10: thematic package matching)
# ---------------------------------------------------------------------------

def build_thematic_packages(taxonomy: list[dict]) -> list[ThematicPackage]:
    """Build ThematicPackage objects from Phase 1 taxonomy."""
    packages = []
    for theme in taxonomy:
        name = theme.get("theme", "")
        if not name:
            continue

        # Collect related concepts from batch-level data
        related = []
        if isinstance(theme.get("related_concepts"), list):
            related = theme["related_concepts"]

        packages.append(ThematicPackage(
            name=name,
            subtopics=theme.get("subthemes", []),
            related_concepts=related,
            articles=[],  # populated later if needed
        ))
    return packages


def verify_theme_references(
    result: dict, phase: str, taxonomy: list[dict],
    match_threshold: float = 0.5,
) -> dict:
    """
    Verify that theme references in Phase 2/3 exist in the Phase 1 taxonomy.

    Uses thematic package matching (Mejora 10) instead of exact string matching.
    """
    packages = build_thematic_packages(taxonomy)

    invalid_refs = []
    valid_refs = []

    def check_ref(ref: str) -> bool:
        if not ref:
            return True
        for pkg in packages:
            if pkg.match_score(ref) >= match_threshold:
                return True
        return False

    if phase == "2":
        for rel in result.get("key_relationships", []):
            for key in ["theme_a", "theme_b"]:
                ref = rel.get(key, "")
                if check_ref(ref):
                    valid_refs.append(ref)
                else:
                    invalid_refs.append(f"Relationship: {ref}")

    elif phase == "3":
        for fw in result.get("frameworks", []):
            for obj in fw.get("specific_objectives", []):
                for theme_ref in obj.get("key_themes", []):
                    if check_ref(theme_ref):
                        valid_refs.append(theme_ref)
                    else:
                        invalid_refs.append(f"Framework theme: {theme_ref}")

    total = len(valid_refs) + len(invalid_refs)
    theme_ref_grounding = len(valid_refs) / total if total > 0 else 1.0

    result["_theme_reference_check"] = {
        "valid_references": len(valid_refs),
        "invalid_references": len(invalid_refs),
        "invalid_details": invalid_refs[:10],
        "grounded": len(invalid_refs) == 0,
        "theme_reference_grounding": round(theme_ref_grounding, 3),
    }

    if invalid_refs:
        logger.warning(
            f"  Phase {phase}: {len(invalid_refs)} theme references not found in taxonomy"
        )

    return result


# ---------------------------------------------------------------------------
# Synthesis verification (Mejora 5: stronger structural verification)
# ---------------------------------------------------------------------------

def verify_synthesis(
    synthesis: dict,
    batch_results: list[dict],
    valid_articles: list[dict],
) -> dict:
    """
    Verify synthesis against original batch data with structural signatures.

    Enhanced checks (Mejora 5):
    1. Semantic overlap with batch theme names
    2. Article support overlap
    3. Subtopic consistency (trace to related_concepts from batches)
    4. Inherited evidence (at least one verbatim quote from batches)
    """
    taxonomy = synthesis.get("taxonomy", [])

    # Collect all original themes per batch
    original_themes_by_batch: dict[int, list[dict]] = {}
    all_original_themes = []
    all_original_articles = set()
    all_original_quotes = []

    for batch_idx, batch in enumerate(batch_results):
        themes = batch.get("themes", [])
        original_themes_by_batch[batch_idx] = themes
        all_original_themes.extend(themes)
        for theme in themes:
            # Collect articles
            arts = theme.get("articles", [])
            if isinstance(arts, list):
                all_original_articles.update(arts)
            # Collect evidence quotes
            evs = theme.get("evidence", [])
            if isinstance(evs, list):
                all_original_quotes.extend(evs)

    original_names = [t.get("name", "").lower() for t in all_original_themes]

    # Collect all related_concepts from batches
    all_related_concepts = set()
    for theme in all_original_themes:
        for concept in theme.get("related_concepts", []):
            if isinstance(concept, str):
                all_related_concepts.add(concept.lower().strip())

    # Valid article keys
    valid_keys = set(a.get("key", "").lower() for a in valid_articles if a.get("key"))

    verification = []
    structural_signatures = []

    for theme in taxonomy:
        theme_name = theme.get("theme", "").lower()
        n_studies = theme.get("n_studies_approx", 0)
        subthemes = theme.get("subthemes", [])
        definition = theme.get("definition", "")

        # 1. Name grounded in batch themes
        name_overlaps = [
            text_overlap(theme_name, orig) for orig in original_names
        ] if original_names else [0.0]
        best_name_overlap = max(name_overlaps)
        name_grounded = best_name_overlap > 0.3

        # 2. Find which batches contributed to this theme
        source_batches = []
        for batch_idx, themes_in_batch in original_themes_by_batch.items():
            for orig_theme in themes_in_batch:
                if text_overlap(theme_name, orig_theme.get("name", "").lower()) > 0.3:
                    source_batches.append(batch_idx)
                    break

        # 3. Article support overlap
        claimed_articles = []
        # Try to find articles associated with this synthesized theme from batches
        for orig_theme in all_original_themes:
            if text_overlap(theme_name, orig_theme.get("name", "").lower()) > 0.3:
                arts = orig_theme.get("articles", [])
                if isinstance(arts, list):
                    claimed_articles.extend(arts)
        claimed_articles = list(set(claimed_articles))

        articles_in_corpus = [
            a for a in claimed_articles if a.lower() in valid_keys
        ]
        article_support_ratio = (
            len(articles_in_corpus) / len(claimed_articles) if claimed_articles else 0.0
        )

        # 4. Subtopic consistency (trace to related_concepts)
        subtopic_grounded_count = 0
        for sub in subthemes:
            sub_lower = sub.lower().strip() if isinstance(sub, str) else ""
            if sub_lower in all_related_concepts:
                subtopic_grounded_count += 1
            elif any(text_overlap(sub_lower, rc) > 0.4 for rc in all_related_concepts):
                subtopic_grounded_count += 1
        subtopic_consistency = (
            subtopic_grounded_count / len(subthemes) if subthemes else 1.0
        )

        # 5. Inherited evidence (at least one matching quote)
        inherited_quotes = []
        for quote in all_original_quotes:
            if not isinstance(quote, str):
                continue
            # Check if quote is related to this theme's concepts
            quote_norm = normalize_text(quote)
            theme_words = set(normalize_text(theme_name).split())
            quote_words = set(quote_norm.split())
            if theme_words & quote_words:
                inherited_quotes.append(quote[:200])
        has_inherited_evidence = len(inherited_quotes) > 0

        # 6. Validate n_studies
        n_valid = True
        if isinstance(n_studies, (int, float)):
            n_valid = n_studies <= len(valid_articles)
        elif isinstance(n_studies, str):
            numbers = re.findall(r"\d+", str(n_studies))
            if numbers:
                max_n = max(int(n) for n in numbers)
                n_valid = max_n <= len(valid_articles)

        # Build structural signature (Mejora 5)
        sig_grounding = GroundingReport(
            quote_grounding=1.0 if has_inherited_evidence else 0.0,
            article_grounding=round(article_support_ratio, 3),
            taxonomy_grounding=round(best_name_overlap, 3),
            theme_reference_grounding=round(subtopic_consistency, 3),
        )
        sig_grounding.combined = GroundingReport.compute_combined(
            sig_grounding.quote_grounding,
            sig_grounding.article_grounding,
            sig_grounding.taxonomy_grounding,
            sig_grounding.theme_reference_grounding,
        )

        signature = StructuralSignature(
            name=theme.get("theme", ""),
            definition=definition,
            source_batches=source_batches,
            associated_articles=claimed_articles[:20],
            supporting_quotes=inherited_quotes[:5],
            subtopics=subthemes if isinstance(subthemes, list) else [],
            grounding=sig_grounding,
        )
        structural_signatures.append(signature)

        verification.append({
            "theme": theme.get("theme"),
            "name_grounded": name_grounded,
            "name_overlap_score": round(best_name_overlap, 3),
            "n_source_batches": len(source_batches),
            "article_support_ratio": round(article_support_ratio, 3),
            "subtopic_consistency": round(subtopic_consistency, 3),
            "has_inherited_evidence": has_inherited_evidence,
            "n_studies_valid": n_valid,
        })

    # Compute taxonomy-level grounding
    n_grounded = sum(1 for v in verification if v["name_grounded"])
    taxonomy_grounding = n_grounded / len(taxonomy) if taxonomy else 0.0

    synthesis["_synthesis_verification"] = {
        "themes_verified": n_grounded,
        "total_themes": len(taxonomy),
        "taxonomy_grounding": round(taxonomy_grounding, 3),
        "avg_article_support": round(
            sum(v["article_support_ratio"] for v in verification) / len(verification), 3
        ) if verification else 0.0,
        "avg_subtopic_consistency": round(
            sum(v["subtopic_consistency"] for v in verification) / len(verification), 3
        ) if verification else 0.0,
        "n_studies_all_valid": all(v["n_studies_valid"] for v in verification),
        "details": verification,
    }

    # Attach structural signatures
    synthesis["_structural_signatures"] = [s.to_dict() for s in structural_signatures]

    logger.info(
        f"  Synthesis verification: {n_grounded}/{len(taxonomy)} grounded, "
        f"taxonomy_grounding={taxonomy_grounding:.3f}, "
        f"n_studies valid: {synthesis['_synthesis_verification']['n_studies_all_valid']}"
    )

    return synthesis

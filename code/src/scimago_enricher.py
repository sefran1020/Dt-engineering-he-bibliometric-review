"""Fase 1e: Enriquecimiento via CSV local de SCImago (SJR, cuartiles, SNIP).

Requiere descargar scimagojr.csv de https://www.scimagojr.com/journalrank.php
y colocarlo en data/scimagojr.csv.  Sin API, sin limites de tasa.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from config import SCIMAGO_CSV_PATH, ENRICHED_PATH
from src.utils import save_json

logger = logging.getLogger("bibliometrico.scimago")


class SCImagoEnricher:
    """Enriquecedor de articulos via CSV local de SCImago."""

    def __init__(self, csv_path: Path = SCIMAGO_CSV_PATH):
        self.csv_path = csv_path
        self._index_by_issn: dict[str, dict] = {}
        self._index_by_title: dict[str, dict] = {}
        self._loaded = False

    def _load_csv(self) -> bool:
        """Load and index the SCImago CSV."""
        if self._loaded:
            return True
        if not self.csv_path.exists():
            logger.warning(
                f"SCImago CSV not found at {self.csv_path}. "
                "Download from https://www.scimagojr.com/journalrank.php"
            )
            return False

        logger.info(f"Loading SCImago CSV: {self.csv_path}")
        try:
            df = pd.read_csv(self.csv_path, sep=";", encoding="utf-8")
        except Exception:
            try:
                df = pd.read_csv(self.csv_path, sep=",", encoding="utf-8")
            except Exception as e:
                logger.error(f"Cannot parse SCImago CSV: {e}")
                return False

        # Normalize column names
        df.columns = [c.strip().lower() for c in df.columns]

        for _, row in df.iterrows():
            record = self._extract_record(row)
            if not record:
                continue

            # Index by all ISSNs
            issn_raw = str(row.get("issn", ""))
            for issn in self._parse_issns(issn_raw):
                self._index_by_issn[issn] = record

            # Index by normalized title
            title = str(row.get("title", "")).strip().lower()
            if title and title != "nan":
                self._index_by_title[title] = record

        self._loaded = True
        logger.info(
            f"SCImago loaded: {len(self._index_by_issn)} ISSN entries, "
            f"{len(self._index_by_title)} title entries"
        )
        return True

    @staticmethod
    def _parse_issns(issn_str: str) -> list[str]:
        """Extract and normalize ISSNs from a string."""
        if not issn_str or issn_str == "nan":
            return []
        # Find all 8-digit ISSN patterns (with or without dash)
        raw = re.findall(r"\d{4}-?\d{3}[\dXx]", issn_str)
        result = []
        for i in raw:
            clean = i.replace("-", "")
            # Format as XXXX-XXXX
            formatted = f"{clean[:4]}-{clean[4:]}"
            result.append(formatted)
            result.append(clean)  # Also store without dash
        return result

    @staticmethod
    def _parse_sjr(val) -> Optional[float]:
        """Parse SJR value which may use comma as decimal separator."""
        if pd.isna(val):
            return None
        s = str(val).strip().replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None

    def _extract_record(self, row: pd.Series) -> Optional[dict]:
        """Extract a SCImago record from a CSV row."""
        title = str(row.get("title", "")).strip()
        if not title or title == "nan":
            return None

        sjr = self._parse_sjr(row.get("sjr", None))
        best_quartile = str(row.get("sjr best quartile", row.get("best quartile", ""))).strip()
        if best_quartile == "nan":
            best_quartile = ""

        return {
            "title": title,
            "sjr": sjr,
            "sjr_best_quartile": best_quartile,
            "h_index": int(row["h index"]) if pd.notna(row.get("h index")) else None,
            "total_docs": int(row["total docs. (3years)"]) if pd.notna(row.get("total docs. (3years)")) else None,
            "total_refs": int(row["total refs."]) if pd.notna(row.get("total refs.")) else None,
            "total_cites_3years": int(row["total cites (3years)"]) if pd.notna(row.get("total cites (3years)")) else None,
            "citable_docs_3years": int(row["citable docs. (3years)"]) if pd.notna(row.get("citable docs. (3years)")) else None,
            "cites_per_doc_2years": self._parse_sjr(row.get("cites / doc. (2years)", None)),
            "country": str(row.get("country", "")).strip(),
            "publisher": str(row.get("publisher", "")).strip(),
            "categories": str(row.get("categories", "")).strip(),
            "areas": str(row.get("areas", "")).strip(),
            "type": str(row.get("type", "")).strip(),
        }

    def lookup(self, issn: str, journal_title: str = "") -> Optional[dict]:
        """Look up a journal by ISSN or title."""
        if not self._load_csv():
            return None

        # Try ISSN first
        for issn_variant in self._parse_issns(issn):
            if issn_variant in self._index_by_issn:
                return self._index_by_issn[issn_variant]

        # Fallback to title
        if journal_title:
            title_norm = journal_title.strip().lower()
            if title_norm in self._index_by_title:
                return self._index_by_title[title_norm]

        return None

    def enrich_article(self, article: dict) -> dict:
        """Enrich a single article with SCImago data."""
        issn = article.get("issn", "")
        journal_title = article.get("publication_title", "")
        record = self.lookup(issn, journal_title)

        if record:
            article["scimago"] = record
            article["sjr"] = record.get("sjr")
            article["sjr_quartile"] = record.get("sjr_best_quartile")

        return article


def run_phase1e(articles: list[dict]) -> list[dict]:
    """Ejecuta Fase 1e: Enriquecimiento SCImago (CSV local)."""
    logger.info("=== FASE 1e: Enriquecimiento SCImago ===")
    enricher = SCImagoEnricher()

    if not enricher._load_csv():
        logger.warning("SCImago enrichment skipped: CSV not available")
        return articles

    enriched = 0
    for article in tqdm(articles, desc="SCImago enrichment"):
        enricher.enrich_article(article)
        if article.get("sjr") is not None:
            enriched += 1

    logger.info(f"SCImago enriched: {enriched}/{len(articles)}")

    # Quartile distribution
    q_dist = {}
    for a in articles:
        q = a.get("sjr_quartile", "")
        if q:
            q_dist[q] = q_dist.get(q, 0) + 1
    if q_dist:
        logger.info(f"  Quartile distribution: {q_dist}")

    save_json(articles, ENRICHED_PATH)
    logger.info(f"Checkpoint guardado: {ENRICHED_PATH}")

    return articles

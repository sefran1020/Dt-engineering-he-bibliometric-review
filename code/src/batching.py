"""
Batching Strategies for Inductive Topic Discovery
===================================================
Reproducible batching with seed support and trace logging.

Mejora 2: Hacer explicita la politica de batching.
"""
from __future__ import annotations

import logging
import random
import statistics
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger("bibliometrico.inductive.batching")


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BatchingStrategy(ABC):
    """Base class for article batching strategies."""

    @abstractmethod
    def create_batches(
        self, articles: list[dict], batch_size: int
    ) -> tuple[list[list[dict]], dict]:
        """
        Split articles into batches.

        Returns:
            tuple: (list of batches, trace_info dict)
            trace_info contains: seed_used, article_order, batch_composition
        """
        ...


# ---------------------------------------------------------------------------
# Sequential (default, current behavior)
# ---------------------------------------------------------------------------

class SequentialBatching(BatchingStrategy):
    """Process articles in their original order."""

    def create_batches(self, articles, batch_size):
        batches = []
        for i in range(0, len(articles), batch_size):
            batches.append(articles[i : i + batch_size])

        trace = {
            "strategy": "sequential",
            "seed_used": None,
            "article_order": [a.get("key", str(i)) for i, a in enumerate(articles)],
            "batch_composition": [
                {
                    "batch_index": idx,
                    "n_articles": len(batch),
                    "article_keys": [a.get("key", "?") for a in batch],
                }
                for idx, batch in enumerate(batches)
            ],
        }

        return batches, trace


# ---------------------------------------------------------------------------
# Random seeded (for replicability)
# ---------------------------------------------------------------------------

class RandomSeededBatching(BatchingStrategy):
    """Shuffle articles with a deterministic seed, then chunk."""

    def __init__(self, seed: int):
        self.seed = seed

    def create_batches(self, articles, batch_size):
        rng = random.Random(self.seed)
        shuffled = list(articles)
        rng.shuffle(shuffled)

        batches = []
        for i in range(0, len(shuffled), batch_size):
            batches.append(shuffled[i : i + batch_size])

        trace = {
            "strategy": "random_seeded",
            "seed_used": self.seed,
            "article_order": [a.get("key", str(i)) for i, a in enumerate(shuffled)],
            "batch_composition": [
                {
                    "batch_index": idx,
                    "n_articles": len(batch),
                    "article_keys": [a.get("key", "?") for a in batch],
                }
                for idx, batch in enumerate(batches)
            ],
        }

        return batches, trace


# ---------------------------------------------------------------------------
# Stratified (by quality_level, round-robin distribution)
# ---------------------------------------------------------------------------

class StratifiedBatching(BatchingStrategy):
    """
    Group articles by quality_level, then distribute round-robin across batches.
    Ensures each batch has a balanced mix of quality levels.
    """

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed

    def create_batches(self, articles, batch_size):
        # Group by quality level
        groups: dict[str, list[dict]] = {}
        for article in articles:
            level = article.get("_quality_level", "unknown")
            groups.setdefault(level, []).append(article)

        # Shuffle within groups if seed provided
        if self.seed is not None:
            rng = random.Random(self.seed)
            for group in groups.values():
                rng.shuffle(group)

        # Round-robin distribution
        n_batches = max(1, (len(articles) + batch_size - 1) // batch_size)
        batches: list[list[dict]] = [[] for _ in range(n_batches)]

        # Interleave from each group
        all_interleaved = []
        max_group_len = max(len(g) for g in groups.values()) if groups else 0
        for i in range(max_group_len):
            for level in sorted(groups.keys()):
                if i < len(groups[level]):
                    all_interleaved.append(groups[level][i])

        for i, article in enumerate(all_interleaved):
            batches[i % n_batches].append(article)

        # Remove empty batches
        batches = [b for b in batches if b]

        trace = {
            "strategy": "stratified",
            "seed_used": self.seed,
            "stratification_groups": {k: len(v) for k, v in groups.items()},
            "article_order": [a.get("key", str(i)) for i, a in enumerate(all_interleaved)],
            "batch_composition": [
                {
                    "batch_index": idx,
                    "n_articles": len(batch),
                    "article_keys": [a.get("key", "?") for a in batch],
                    "quality_distribution": _count_quality(batch),
                }
                for idx, batch in enumerate(batches)
            ],
        }

        return batches, trace


def _count_quality(batch: list[dict]) -> dict:
    """Count quality levels in a batch."""
    counts: dict[str, int] = {}
    for a in batch:
        level = a.get("_quality_level", "unknown")
        counts[level] = counts.get(level, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_batching_strategy(policy: str, seed: int = None) -> BatchingStrategy:
    """
    Create a batching strategy from policy name.

    Args:
        policy: 'sequential', 'random_seeded', or 'stratified'
        seed: Random seed (required for random_seeded, optional for stratified)
    """
    if policy == "sequential":
        return SequentialBatching()
    elif policy == "random_seeded":
        if seed is None:
            raise ValueError("batch_seed is required for random_seeded batching")
        return RandomSeededBatching(seed)
    elif policy == "stratified":
        return StratifiedBatching(seed)
    else:
        raise ValueError(f"Unknown batching policy: {policy}")


# ---------------------------------------------------------------------------
# Batch size calculation (extracted from original class)
# ---------------------------------------------------------------------------

def calculate_batch_size(
    articles: list[dict],
    count_tokens_fn,
    context_tokens: int = 40000,
    prompt_overhead: int = 1000,
) -> int:
    """
    Calculate optimal batch size based on token estimates.

    Args:
        articles: Valid articles with abstracts
        count_tokens_fn: Function to count tokens in text
        context_tokens: Available context window
        prompt_overhead: Tokens reserved for prompt template
    """
    if not articles:
        return 10

    sample_size = min(20, len(articles))
    sample = articles[:sample_size]

    tokens_per_abstract = []
    for article in sample:
        abstract = str(article.get("abstract", ""))
        title = str(article.get("title", ""))
        text = f"Title: {title}\nAbstract: {abstract}"
        tokens_per_abstract.append(count_tokens_fn(text))

    if not tokens_per_abstract:
        return 10

    avg_tokens = statistics.mean(tokens_per_abstract)

    tokens_available = context_tokens - prompt_overhead - 500  # safety margin

    batch_size = int(tokens_available / max(avg_tokens, 100))
    batch_size = max(5, min(batch_size, 30))

    logger.info(f"  Calculated batch size: {batch_size} (avg {avg_tokens:.0f} tokens/abstract)")
    return batch_size

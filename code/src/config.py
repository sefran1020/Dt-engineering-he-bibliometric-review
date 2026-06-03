"""
Experiment Configuration for Inductive Topic Discovery
=======================================================
Frozen dataclass that encapsulates all experimental parameters,
enabling reproducibility and model-agnostic protocol invariance.

Mejoras 1 (separar configuracion) y 8 (modos de experimento).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional


# Valid experiment modes
EXPERIMENT_MODES = (
    "same_model_all_phases",
    "split_extraction_reasoning",
    "replicated_run",
    "ensemble_reasoning",  # future
)

# Valid batching policies
BATCHING_POLICIES = ("sequential", "random_seeded", "stratified")


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Immutable experimental configuration.

    Encapsulates all parameters that define a reproducible experiment,
    separated from pipeline logic. Allows stating methodologically:
    'the protocol remained constant while only the inference engine varied.'
    """

    # --- Corpus identity ---
    corpus_id: str = ""  # auto-generated if empty

    # --- Provider & models ---
    provider: str = "auto"
    extraction_model: Optional[str] = None
    reasoning_model: Optional[str] = None  # None=auto, "same"=same as extraction

    # --- Prompt & schema versioning ---
    prompt_version: str = "v1"
    schema_version: str = "v1"

    # --- Batching ---
    batching_policy: str = "sequential"
    batch_seed: Optional[int] = None
    batch_size: Optional[int] = None  # None = auto-calculate

    # --- Filtering ---
    min_abstract_length: int = 50

    # --- LLM parameters ---
    temperature: float = 0.3
    max_tokens: int = 8000
    context_tokens: int = 40000
    prompt_overhead_tokens: int = 1000

    # --- Verification thresholds ---
    verification_thresholds: tuple = field(default_factory=lambda: (
        ("quote_threshold", 0.75),
        ("grounding_verified", 0.50),
        ("synthesis_overlap", 0.3),
    ))

    # --- Cache ---
    use_cache: bool = True

    # --- Experiment mode (Mejora 8) ---
    experiment_mode: str = "same_model_all_phases"

    def __post_init__(self):
        if self.batching_policy not in BATCHING_POLICIES:
            raise ValueError(
                f"Invalid batching_policy: {self.batching_policy}. "
                f"Valid: {BATCHING_POLICIES}"
            )
        if self.experiment_mode not in EXPERIMENT_MODES:
            raise ValueError(
                f"Invalid experiment_mode: {self.experiment_mode}. "
                f"Valid: {EXPERIMENT_MODES}"
            )
        if self.experiment_mode == "ensemble_reasoning":
            raise NotImplementedError("ensemble_reasoning not yet implemented")

    @property
    def thresholds(self) -> dict:
        """Access verification_thresholds as a dict."""
        return dict(self.verification_thresholds)

    def to_dict(self) -> dict:
        """Serialize to dict for trace logs and JSON output."""
        return {
            "corpus_id": self.corpus_id,
            "provider": self.provider,
            "extraction_model": self.extraction_model,
            "reasoning_model": self.reasoning_model,
            "prompt_version": self.prompt_version,
            "schema_version": self.schema_version,
            "batching_policy": self.batching_policy,
            "batch_seed": self.batch_seed,
            "batch_size": self.batch_size,
            "min_abstract_length": self.min_abstract_length,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "context_tokens": self.context_tokens,
            "prompt_overhead_tokens": self.prompt_overhead_tokens,
            "verification_thresholds": self.thresholds,
            "use_cache": self.use_cache,
            "experiment_mode": self.experiment_mode,
        }

    @classmethod
    def from_legacy_kwargs(
        cls,
        articles: list[dict],
        provider: str = "auto",
        model: str = None,
        reasoning_model: str = None,
        min_abstract_length: int = 50,
        batch_size: int = None,
        use_cache: bool = True,
        **kwargs,
    ) -> "ExperimentConfig":
        """
        Create config from legacy run_phase2e_inductive kwargs.

        Ensures backwards compatibility with existing main.py calls.
        """
        # Auto-generate corpus_id from article keys
        keys = sorted(
            a.get("key", str(i)) for i, a in enumerate(articles)
        )
        corpus_hash = hashlib.sha256(
            "|".join(keys).encode()
        ).hexdigest()[:12]

        # Determine experiment mode
        if reasoning_model and reasoning_model != "same" and reasoning_model != model:
            mode = "split_extraction_reasoning"
        else:
            mode = "same_model_all_phases"

        return cls(
            corpus_id=corpus_hash,
            provider=provider,
            extraction_model=model,
            reasoning_model=reasoning_model,
            min_abstract_length=min_abstract_length,
            batch_size=batch_size,
            use_cache=use_cache,
            experiment_mode=kwargs.get("experiment_mode", mode),
            batching_policy=kwargs.get("batching_policy", "sequential"),
            batch_seed=kwargs.get("batch_seed", None),
            prompt_version=kwargs.get("prompt_version", "v1"),
            schema_version=kwargs.get("schema_version", "v1"),
            temperature=kwargs.get("temperature", 0.3),
            max_tokens=kwargs.get("max_tokens", 8000),
        )

    @classmethod
    def for_replicate(
        cls,
        base: "ExperimentConfig",
        seed: int,
    ) -> "ExperimentConfig":
        """Create a new config for a replicate run with a different seed."""
        return cls(
            corpus_id=base.corpus_id,
            provider=base.provider,
            extraction_model=base.extraction_model,
            reasoning_model=base.reasoning_model,
            prompt_version=base.prompt_version,
            schema_version=base.schema_version,
            batching_policy="random_seeded",
            batch_seed=seed,
            batch_size=base.batch_size,
            min_abstract_length=base.min_abstract_length,
            temperature=base.temperature,
            max_tokens=base.max_tokens,
            context_tokens=base.context_tokens,
            prompt_overhead_tokens=base.prompt_overhead_tokens,
            verification_thresholds=base.verification_thresholds,
            use_cache=False,  # replicates should not use cache
            experiment_mode="replicated_run",
        )

"""
Fase 2e: Descubrimiento Inductivo de Temas desde Abstracts
===========================================================
Backwards-compatible import path.

Real implementation in src/inductive/ package (v2.0).
Refactored into modular architecture:
- ExperimentConfig  : experiment parameters (frozen dataclass)
- ProviderAdapter   : multi-provider LLM abstraction
- InductivePipeline : 3-phase orchestrator
- AuditReporter     : markdown + JSON + trace log
- CSV export        : 7 tabular exports for audit
- Replication       : run_replicates() for stability testing

See mejorasInductive.txt for rationale behind each improvement.
"""
from src.inductive import run_phase2e_inductive  # noqa: F401

# Also expose the new API for direct usage
from src.inductive.config import ExperimentConfig  # noqa: F401
from src.inductive.pipeline import InductivePipeline  # noqa: F401
from src.inductive.replication import run_replicates  # noqa: F401

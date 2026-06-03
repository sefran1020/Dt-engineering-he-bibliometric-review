"""
Model Capabilities Registry
=============================
Centralizes model capability detection that was previously scattered
across if/else chains in llm_client.py.

Provides a unified capabilities map per (provider, model) pair,
replacing hardcoded model sets with a declarative registry.

Mejora 3 de mejorasTriangulacion: Capabilities map explicito.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# Valid API modes
API_MODES = ("native", "openai_compat", "fallback")


@dataclass(frozen=True)
class ModelCapabilities:
    """Immutable capability descriptor for a provider/model pair."""

    supports_streaming: bool = False
    supports_reasoning_tokens: bool = False
    supports_tools: bool = True
    supports_thinking_param: bool = False
    requires_fixed_temperature: bool = False
    fixed_temperature: float = 1.0
    reports_full_usage: bool = True
    api_mode: str = "openai_compat"

    def __post_init__(self):
        if self.api_mode not in API_MODES:
            raise ValueError(
                f"Invalid api_mode: {self.api_mode}. Valid: {API_MODES}"
            )


# ---------------------------------------------------------------------------
# Default capability profiles (reusable)
# ---------------------------------------------------------------------------

_DEFAULT = ModelCapabilities()

_REASONING_STREAMING = ModelCapabilities(
    supports_streaming=True,
    supports_reasoning_tokens=True,
    supports_tools=True,
)

_ZAI_THINKING = ModelCapabilities(
    supports_streaming=False,
    supports_reasoning_tokens=True,
    supports_tools=True,
    supports_thinking_param=True,
    api_mode="native",
)

_ZAI_THINKING_COMPAT = ModelCapabilities(
    supports_streaming=False,
    supports_reasoning_tokens=True,
    supports_tools=True,
    supports_thinking_param=True,
    api_mode="openai_compat",
)

_KIMI_THINKING = ModelCapabilities(
    supports_streaming=True,
    supports_reasoning_tokens=True,
    supports_tools=False,
    requires_fixed_temperature=True,
    fixed_temperature=1.0,
)

# DeepSeek v4-flash: razonador NATIVO con invocacion ESTANDAR (no-stream,
# sin reasoning_effort/thinking-param). supports_reasoning_tokens=True =>
# entra al bump de _effective_max_tokens (L1) y su reasoning_content se
# captura aparte en el path no-streaming de chat(). supports_streaming=False
# a proposito: needs_streaming() -> False, conserva la invocacion estandar
# medida como optima (finish=stop, determinista con seed).
_DEEPSEEK_FLASH = ModelCapabilities(
    supports_streaming=False,
    supports_reasoning_tokens=True,
    supports_tools=True,
)


# ---------------------------------------------------------------------------
# Registry: (provider, model) -> ModelCapabilities
# ---------------------------------------------------------------------------

CAPABILITIES_REGISTRY: dict[tuple[str, str], ModelCapabilities] = {
    # --- DeepSeek ---
    ("deepseek", "deepseek-reasoner"): _REASONING_STREAMING,
    ("deepseek", "deepseek-v4-flash"): _DEEPSEEK_FLASH,
    ("deepseek", "deepseek-chat"): _DEFAULT,

    # --- OpenAI ---
    ("openai", "gpt-4o"): _DEFAULT,
    ("openai", "gpt-4o-mini"): _DEFAULT,
    ("openai", "o3-mini"): ModelCapabilities(
        supports_reasoning_tokens=True,
    ),

    # --- Kimi (Moonshot AI) ---
    ("kimi", "kimi-k2-thinking"): _KIMI_THINKING,
    ("kimi", "kimi-k2"): _DEFAULT,
    ("kimi", "moonshot-v1-128k"): _DEFAULT,
    ("kimi", "moonshot-v1-32k"): _DEFAULT,
    ("kimi", "moonshot-v1-8k"): _DEFAULT,

    # --- Z.AI (ZhipuAI) ---
    ("zai", "glm-4.5"): _ZAI_THINKING,
    ("zai", "glm-z1"): _ZAI_THINKING,
    ("zai", "glm-z1-air"): _ZAI_THINKING,
    ("zai", "glm-z1-airx"): _ZAI_THINKING,
    ("zai", "glm-z1-flash"): _ZAI_THINKING,

    # --- OpenRouter models ---
    ("openrouter", "deepseek/deepseek-r1-0528"): _REASONING_STREAMING,
    ("openrouter", "deepseek/deepseek-r1-0528:free"): _REASONING_STREAMING,
    ("openrouter", "deepseek/deepseek-r1"): _REASONING_STREAMING,
    ("openrouter", "deepseek/deepseek-chat"): _DEFAULT,
    ("openrouter", "deepseek/deepseek-v3-0324"): _DEFAULT,
    ("openrouter", "anthropic/claude-sonnet-4-20250514"): _DEFAULT,
    ("openrouter", "anthropic/claude-sonnet-4"): _DEFAULT,
    ("openrouter", "anthropic/claude-sonnet-4.5"): _DEFAULT,
    ("openrouter", "anthropic/claude-opus-4"): _DEFAULT,
    ("openrouter", "anthropic/claude-3.5-sonnet"): _DEFAULT,
    ("openrouter", "anthropic/claude-haiku-3.5"): _DEFAULT,
    ("openrouter", "openai/gpt-4o"): _DEFAULT,
    ("openrouter", "openai/gpt-4o-mini"): _DEFAULT,
    ("openrouter", "openai/o3-mini"): ModelCapabilities(supports_reasoning_tokens=True),
    ("openrouter", "qwen/qwen3-235b-a22b"): _DEFAULT,
    ("openrouter", "qwen/qwen3-235b-a22b-2507"): _DEFAULT,
    ("openrouter", "qwen/qwen3-30b-a3b"): _DEFAULT,
    ("openrouter", "qwen/qwen3-8b"): _DEFAULT,
    ("openrouter", "google/gemini-2.5-flash-preview"): _DEFAULT,
    ("openrouter", "google/gemma-2-27b-it"): _DEFAULT,
    ("openrouter", "meta-llama/llama-3.1-70b-instruct"): _DEFAULT,
    ("openrouter", "meta-llama/llama-3.1-8b-instruct"): _DEFAULT,
    ("openrouter", "grok-3"): _DEFAULT,
    ("openrouter", "grok-3-mini"): _DEFAULT,
    ("openrouter", "grok-2"): _DEFAULT,
}


def get_capabilities(provider: str, model: str) -> ModelCapabilities:
    """
    Look up capabilities for a provider/model pair.

    Falls back to sensible defaults for unknown models, using
    heuristic detection for known model families.
    """
    # Exact match first
    caps = CAPABILITIES_REGISTRY.get((provider, model))
    if caps is not None:
        return caps

    # Heuristic: DeepSeek reasoning models
    if provider == "deepseek" and "reasoner" in model:
        return _REASONING_STREAMING

    # Heuristic: DeepSeek v4-flash (razonador nativo, invocacion estandar)
    if provider == "deepseek" and "flash" in model:
        return _DEEPSEEK_FLASH

    # Heuristic: Kimi thinking models
    if provider == "kimi" and "thinking" in model:
        return _KIMI_THINKING

    # Heuristic: Z.AI thinking models (glm-z1 family, glm-4.5)
    if provider == "zai" and ("glm-z1" in model or model == "glm-4.5"):
        return _ZAI_THINKING

    # Heuristic: OpenRouter DeepSeek R1 variants
    if provider == "openrouter" and "deepseek-r1" in model:
        return _REASONING_STREAMING

    # Default: standard OpenAI-compatible model
    return _DEFAULT


def needs_streaming(provider: str, model: str) -> bool:
    """Shortcut: does this model need streaming for reasoning tokens?"""
    caps = get_capabilities(provider, model)
    return caps.supports_streaming and caps.supports_reasoning_tokens


def needs_fixed_temperature(provider: str, model: str) -> Optional[float]:
    """Returns fixed temperature if required, else None."""
    caps = get_capabilities(provider, model)
    if caps.requires_fixed_temperature:
        return caps.fixed_temperature
    return None


def needs_thinking_param(provider: str, model: str) -> bool:
    """Shortcut: does this model need the thinking parameter?"""
    return get_capabilities(provider, model).supports_thinking_param

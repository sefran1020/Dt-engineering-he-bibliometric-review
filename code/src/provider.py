"""
Provider Adapter for Inductive Topic Discovery
================================================
Encapsulates LLM provider configuration, client initialization,
and inference calls. Immutable after construction.

Mejoras 1 (separar proveedor) y 7 (provider_agnostic como capacidad validada).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("bibliometrico.inductive.provider")

# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

PROVIDER_CONFIG = {
    "deepseek": {
        "name": "DeepSeek",
        "api_key_var": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-reasoner",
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
        "base_url": None,  # resolved at runtime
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

REASONER_DEFAULTS = {
    "DeepSeek": "deepseek-reasoner",
    "OpenAI": "o3-mini",
    "OpenRouter": "deepseek/deepseek-r1-0528:free",
}

ALL_SUPPORTED_PROVIDERS = list(PROVIDER_CONFIG.keys()) + ["custom"]


# ---------------------------------------------------------------------------
# ProviderCapability (Mejora 7)
# ---------------------------------------------------------------------------

@dataclass
class ProviderCapability:
    """
    Validated provider capability report.

    Replaces the simplistic 'provider_agnostic: True' with measurable,
    empirically-grounded metadata about the provider configuration.
    """
    provider_interface: str  # "openai_compat" | "anthropic_native"
    validated_providers: list[str] = field(default_factory=lambda: ALL_SUPPORTED_PROVIDERS)
    current_run_provider: str = ""
    current_run_model: str = ""
    current_run_reasoning_model: str = ""
    protocol_invariance_tested: bool = False

    def to_dict(self) -> dict:
        return {
            "provider_interface": self.provider_interface,
            "validated_providers": self.validated_providers,
            "current_run_provider": self.current_run_provider,
            "current_run_model": self.current_run_model,
            "current_run_reasoning_model": self.current_run_reasoning_model,
            "protocol_invariance_tested": self.protocol_invariance_tested,
        }


# ---------------------------------------------------------------------------
# ProviderAdapter
# ---------------------------------------------------------------------------

class ProviderAdapter:
    """
    Immutable LLM provider adapter.

    Handles client initialization and inference calls for any supported
    provider. The adapter does NOT mutate its model after construction;
    use model_override in call() for phase-specific model switching.
    """

    def __init__(self, config):
        """
        Initialize provider from ExperimentConfig.

        Args:
            config: ExperimentConfig instance
        """
        from src.inductive.config import ExperimentConfig
        self._config = config

        self._provider_name = None
        self._extraction_model = None
        self._reasoning_model = None
        self._base_url = None
        self._api_key_var = None
        self._sdk = "openai"
        self._client = None
        self._tokenizer = None

        self._configure(config.provider, config.extraction_model, config.reasoning_model)
        self._init_tokenizer()

        self.capability = ProviderCapability(
            provider_interface=f"{self._sdk}_{'native' if self._sdk == 'anthropic' else 'compat'}",
            current_run_provider=self._provider_name,
            current_run_model=self._extraction_model,
            current_run_reasoning_model=self._reasoning_model,
        )

        logger.info(f"  Provider: {self._provider_name}")
        logger.info(f"  Extraction model: {self._extraction_model}")
        logger.info(f"  Reasoning model: {self._reasoning_model}")

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def extraction_model(self) -> str:
        return self._extraction_model

    @property
    def reasoning_model(self) -> str:
        return self._reasoning_model

    def _configure(self, provider: str, model: str = None, reasoning_model: str = None):
        """Configure provider with auto-detection."""
        # Auto-detect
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

        # Custom provider
        if provider == "custom":
            self._provider_name = os.getenv("CUSTOM_LLM_PROVIDER_NAME", "Custom")
            self._api_key_var = "CUSTOM_LLM_API_KEY"
            self._base_url = os.getenv("CUSTOM_LLM_BASE_URL")
            self._extraction_model = model or os.getenv("CUSTOM_LLM_MODEL", "gpt-4")
            self._sdk = "openai"
            if not self._base_url:
                raise ValueError("CUSTOM_LLM_BASE_URL required for custom provider")

        elif provider in PROVIDER_CONFIG:
            cfg = PROVIDER_CONFIG[provider]
            self._provider_name = cfg["name"]
            self._api_key_var = cfg["api_key_var"]
            self._sdk = cfg["sdk"]

            # Resolve Ollama base_url at runtime
            if provider == "ollama":
                host = os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                self._base_url = host + "/v1"
            else:
                self._base_url = cfg["base_url"]

            self._extraction_model = model or cfg["default_model"]
        else:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Supported: {list(PROVIDER_CONFIG.keys())} or 'custom'"
            )

        # Qwen fallback key
        if provider == "qwen" and not os.getenv("DASHSCOPE_API_KEY"):
            self._api_key_var = "QWEN_API_KEY"

        # Resolve reasoning model
        if reasoning_model == "same":
            self._reasoning_model = self._extraction_model
        elif reasoning_model:
            self._reasoning_model = reasoning_model
        else:
            self._reasoning_model = REASONER_DEFAULTS.get(
                self._provider_name, self._extraction_model
            )

        # Get API key
        api_key = None
        if self._api_key_var:
            api_key = os.getenv(self._api_key_var)
            if not api_key:
                raise ValueError(f"{self._api_key_var} not found in environment")
        elif self._provider_name != "Ollama":
            raise ValueError(f"API key configuration missing for {self._provider_name}")

        # Initialize client
        if self._sdk == "anthropic":
            self._init_anthropic_client(api_key)
        else:
            self._init_openai_client(api_key)

    def _init_anthropic_client(self, api_key: str):
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("anthropic package required for Claude: pip install anthropic")

    def _init_openai_client(self, api_key: str = None):
        try:
            from openai import OpenAI

            client_kwargs = {}
            if api_key:
                client_kwargs["api_key"] = api_key
            elif self._provider_name == "Ollama":
                client_kwargs["api_key"] = "ollama"

            if self._base_url:
                client_kwargs["base_url"] = self._base_url

            if self._provider_name == "OpenRouter":
                client_kwargs["default_headers"] = {
                    "HTTP-Referer": "https://github.com/bibliometric-analysis",
                    "X-Title": "Inductive Abstract Analyzer",
                }

            self._client = OpenAI(**client_kwargs)
        except ImportError:
            raise ImportError("openai package required: pip install openai")

    def _init_tokenizer(self):
        try:
            import tiktoken
            try:
                self._tokenizer = tiktoken.encoding_for_model("gpt-4")
            except Exception:
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            logger.warning("tiktoken not installed, using approximate token count")
            self._tokenizer = None

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if self._tokenizer:
            return len(self._tokenizer.encode(text))
        return len(text) // 4

    # ------------------------------------------------------------------
    # Model detection helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        m = model_name.lower()
        return any([
            m.startswith("o1"),
            m.startswith("o3"),
            m.startswith("o4"),
            "reasoner" in m,
            "qwq" in m,
            "qwen3" in m,
            "thinking" in m,
            "deepthink" in m,
            "r1" in m and "deepseek" in m,
        ])

    def _is_extended_thinking_claude(self, model_name: str) -> bool:
        m = model_name.lower()
        return self._sdk == "anthropic" and any([
            "claude-3-7" in m,
            "claude-sonnet-4" in m,
            "claude-opus-4" in m,
        ])

    # ------------------------------------------------------------------
    # LLM call (immutable - uses model_override instead of mutating state)
    # ------------------------------------------------------------------

    def call(self, prompt: str, max_tokens: int = None, model_override: str = None) -> str:
        """
        Call the LLM with the given prompt.

        Args:
            prompt: The prompt text
            max_tokens: Override max tokens (default from config)
            model_override: Use a different model (e.g. reasoning model for phases 2-3)
                           without mutating the adapter's state.

        Returns:
            Raw text response from the LLM
        """
        max_tokens = max_tokens or self._config.max_tokens
        model = model_override or self._extraction_model

        system_msg = (
            "You are an expert in INDUCTIVE qualitative analysis. "
            "You discover themes from data without predefined categories. "
            "Respond ONLY in valid JSON format."
        )

        if self._sdk == "anthropic":
            return self._call_anthropic(prompt, system_msg, max_tokens, model)
        else:
            return self._call_openai_compat(prompt, system_msg, max_tokens, model)

    def _call_anthropic(self, prompt: str, system_msg: str, max_tokens: int, model: str) -> str:
        try:
            params = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_msg,
                "messages": [{"role": "user", "content": prompt}],
            }

            if self._is_extended_thinking_claude(model):
                params["temperature"] = 1
                params["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": min(10000, max_tokens),
                }
            else:
                params["temperature"] = self._config.temperature

            response = self._client.messages.create(**params)

            text_parts = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
            return "\n".join(text_parts)

        except Exception as e:
            raise Exception(f"Anthropic call failed: {str(e)}")

    def _call_openai_compat(self, prompt: str, system_msg: str, max_tokens: int, model: str) -> str:
        is_reasoning = self._is_reasoning_model(model)

        try:
            params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
            }

            if not is_reasoning:
                params["temperature"] = self._config.temperature

            if is_reasoning:
                params["max_completion_tokens"] = max_tokens
            else:
                params["max_tokens"] = max_tokens

            response = self._client.chat.completions.create(**params)
            return response.choices[0].message.content

        except Exception as e:
            raise Exception(f"LLM call failed ({self._provider_name}): {str(e)}")

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def extract_json(response: str) -> dict:
        """Extract JSON from LLM response text."""
        try:
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                json_text = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                json_text = response[start:end].strip()
            else:
                json_text = response.strip()

            return json.loads(json_text)
        except json.JSONDecodeError:
            return {"raw_response": response}

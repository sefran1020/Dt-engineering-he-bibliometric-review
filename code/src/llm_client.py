"""Cliente LLM proveedor-agnostico (ligero) para chat completions.

Soporta por defecto:
- deepseek: via OpenAI SDK con base_url DEEPSEEK
- openai: via OpenAI SDK estandar
- openrouter: via OpenAI SDK con base_url OpenRouter (acceso a xAI Grok, Claude, etc.)
- kimi: via OpenAI SDK con base_url Moonshot AI (Kimi) — soporta kimi-k2-thinking con streaming
- zai: via zai-sdk nativo (ZhipuAI / z.ai — modelos GLM), fallback a OpenAI SDK

Mejora 3 de mejorasTriangulacion: capabilities map en src/capabilities.py
reemplaza los sets hardcodeados de modelos.

Para otros (anthropic, groq, ollama) se pueden anadir implementaciones
cuando sean necesarios.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL,
    OPENROUTER_API_KEY,
    OPENAI_API_KEY,
    KIMI_API_KEY,
    ZAI_API_KEY,
)
from src.capabilities import (
    get_capabilities,
    needs_streaming,
    needs_fixed_temperature,
    needs_thinking_param,
)

logger = logging.getLogger("bibliometrico.llm_client")


def _effective_max_tokens(provider: str, model: str, requested: int) -> int:
    """L1 global: presupuesto de salida efectivo.

    SOLO para modelos razonadores (capabilities.supports_reasoning_tokens):
    el reasoning_content consume presupuesto -> sin holgura las secciones se
    truncan (finish=length) o el CoT se filtra al contenido. Sube el techo a
    [8000, 16000]. Para NO-razonadores devuelve `requested` SIN CAMBIO
    (byte-identico) -> cero regresion en screening/7a/citas/etc.
    """
    try:
        if not get_capabilities(provider, model).supports_reasoning_tokens:
            return requested
    except Exception:
        return requested
    return min(max(requested + 6000, 8000), 16000)


@dataclass
class ChatResponse:
    content: str
    model: str = ""
    provider: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    timestamp: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    response_id: str = ""
    latency_ms: float = 0.0
    reasoning_content: str = ""
    # Mejora 3: enriched metadata for audit
    request_hash: str = ""
    is_streaming_run: bool = False
    api_mode: str = ""

    def to_metadata_dict(self) -> dict:
        """Serializa metadata de la respuesta (sin content) para trazabilidad."""
        d = {
            "model": self.model,
            "provider": self.provider,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timestamp": self.timestamp,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
            "response_id": self.response_id,
            "latency_ms": self.latency_ms,
            "is_streaming_run": self.is_streaming_run,
            "api_mode": self.api_mode,
        }
        if self.reasoning_content:
            d["reasoning_content_length"] = len(self.reasoning_content)
        return d


class LLMClient:
    def __init__(self, provider: str = "deepseek", api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url
        self.client = None
        self._init()

    def _init(self):
        if self.provider == "zai":
            self._init_zai()
        elif self.provider in ("deepseek", "openai", "openrouter", "kimi"):
            self._init_openai_compat()
        else:
            logger.error("Provider %s not supported yet", self.provider)

    def _init_zai(self):
        """Initialize Z.AI (ZhipuAI) — native SDK preferred, OpenAI fallback."""
        key = self.api_key or ZAI_API_KEY
        if not key:
            logger.warning("Z.AI API key missing (set ZAI_API_KEY)")
            return

        # Try native zai-sdk first
        try:
            from zai import ZaiClient
            self.client = ZaiClient(api_key=key)
            self._zai_native = True
            logger.debug("Z.AI initialized with native zai-sdk")
            return
        except ImportError:
            logger.debug("zai-sdk not installed, falling back to OpenAI SDK")
        except Exception as e:
            logger.debug("zai-sdk init failed (%s), falling back to OpenAI SDK", e)

        # Fallback: OpenAI SDK with Z.AI base URL
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=key,
                base_url=self.base_url or "https://open.bigmodel.cn/api/paas/v4/",
            )
            self._zai_native = False
            logger.debug("Z.AI initialized with OpenAI SDK fallback")
        except ImportError:
            logger.error("Neither zai-sdk nor openai package installed")

    def _init_openai_compat(self):
        """Initialize OpenAI-compatible providers."""
        try:
            from openai import OpenAI
        except ImportError:
            logger.error("openai package not installed; cannot initialize %s", self.provider)
            return
        if self.provider == "deepseek":
            key = self.api_key or DEEPSEEK_API_KEY
            if not key:
                logger.warning("DeepSeek API key missing")
                return
            self.client = OpenAI(api_key=key, base_url=self.base_url or DEEPSEEK_BASE_URL)
        elif self.provider == "openrouter":
            key = self.api_key or OPENROUTER_API_KEY
            if not key:
                logger.warning("OpenRouter API key missing")
                return
            self.client = OpenAI(api_key=key, base_url=self.base_url or "https://openrouter.ai/api/v1")
        elif self.provider == "kimi":
            key = self.api_key or KIMI_API_KEY
            if not key:
                logger.warning("Kimi (Moonshot) API key missing")
                return
            self.client = OpenAI(api_key=key, base_url=self.base_url or "https://api.moonshot.ai/v1")
        else:  # openai
            key = self.api_key or OPENAI_API_KEY
            if not key:
                logger.warning("OpenAI API key missing")
                return
            self.client = OpenAI(api_key=key)

    def _is_thinking_model(self, model: str) -> bool:
        """Check if model is a thinking/reasoning model that needs streaming."""
        return needs_streaming(self.provider, model)

    def _chat_streaming(self, model: str, messages: List[Dict[str, Any]],
                        max_tokens: int, temperature: float) -> Optional[ChatResponse]:
        """Streaming chat for thinking models — collects reasoning_content + content."""
        t0 = time.perf_counter()

        # Apply fixed temperature if required by model capabilities
        fixed_temp = needs_fixed_temperature(self.provider, model)
        if fixed_temp is not None:
            temperature = fixed_temp

        stream = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )

        reasoning_parts = []
        content_parts = []
        finish_reason = ""
        response_id = ""
        resp_model = model

        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]

            # Capture response metadata from first chunk
            if not response_id and hasattr(chunk, "id") and chunk.id:
                response_id = chunk.id
            if hasattr(chunk, "model") and chunk.model:
                resp_model = chunk.model

            # Reasoning content (thinking tokens)
            if choice.delta and hasattr(choice.delta, "reasoning_content"):
                rc = getattr(choice.delta, "reasoning_content", None)
                if rc:
                    reasoning_parts.append(rc)

            # Regular content
            if choice.delta and choice.delta.content:
                content_parts.append(choice.delta.content)

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        latency_ms = (time.perf_counter() - t0) * 1000
        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts)

        if reasoning:
            logger.debug(
                "Thinking model %s: %d reasoning chars, %d content chars",
                model, len(reasoning), len(content),
            )

        caps = get_capabilities(self.provider, model)
        return ChatResponse(
            content=content,
            model=resp_model,
            provider=self.provider,
            temperature=temperature,
            max_tokens=max_tokens,
            timestamp=datetime.now().isoformat(),
            finish_reason=finish_reason,
            response_id=response_id,
            latency_ms=round(latency_ms, 1),
            reasoning_content=reasoning,
            is_streaming_run=True,
            api_mode=caps.api_mode,
        )

    def chat_with_tools(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_executor: Any = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        max_iterations: int = 8,
    ) -> Optional[ChatResponse]:
        """Multi-turn chat with tool calling support.

        Args:
            model: Model name.
            messages: Initial messages (will be extended in-place).
            tools: Tool definitions (OpenAI function calling format).
            tool_executor: Callable(function_name, arguments_dict) -> str.
                           If None, tool calls are skipped.
            max_tokens: Max tokens per LLM call.
            temperature: Temperature (overridden for models requiring fixed temp).
            max_iterations: Max tool-calling rounds to prevent infinite loops.

        Returns:
            Final ChatResponse with accumulated content, or None on failure.
        """
        if not self.client or not tools or not tool_executor:
            return self.chat(model, messages, max_tokens, temperature)

        import json as _json

        # Apply fixed temperature if required
        fixed_temp = needs_fixed_temperature(self.provider, model)
        if fixed_temp is not None:
            temperature = fixed_temp

        all_reasoning = []
        t0 = time.perf_counter()
        tool_calls_total = 0

        for iteration in range(max_iterations):
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                logger.error("Tool-calling LLM error (iter %d): %s", iteration, e)
                break

            msg = resp.choices[0].message

            # Capture reasoning_content if present
            if hasattr(msg, "reasoning_content") and msg.reasoning_content:
                all_reasoning.append(msg.reasoning_content)

            # Append assistant message to conversation
            messages.append(msg)

            # If no tool calls, we have the final answer
            if not msg.tool_calls:
                latency_ms = (time.perf_counter() - t0) * 1000
                content = (msg.content or "").strip()

                usage = getattr(resp, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0 if usage else 0

                logger.info(
                    "Tool-calling completed: %d iterations, %d tool calls",
                    iteration + 1, tool_calls_total,
                )

                caps = get_capabilities(self.provider, model)
                return ChatResponse(
                    content=content,
                    model=getattr(resp, "model", model) or model,
                    provider=self.provider,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timestamp=datetime.now().isoformat(),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    finish_reason=getattr(resp.choices[0], "finish_reason", "") or "",
                    response_id=getattr(resp, "id", "") or "",
                    latency_ms=round(latency_ms, 1),
                    reasoning_content="\n---\n".join(all_reasoning),
                    api_mode=caps.api_mode,
                )

            # Execute tool calls
            for tc in msg.tool_calls:
                tool_calls_total += 1
                func_name = tc.function.name
                try:
                    args = _json.loads(tc.function.arguments)
                except _json.JSONDecodeError:
                    args = {}

                logger.debug("Tool call [%d]: %s(%s)", tool_calls_total, func_name, args)

                try:
                    result = tool_executor(func_name, args)
                except Exception as e:
                    result = f"Error: {e}"
                    logger.warning("Tool execution error: %s — %s", func_name, e)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": func_name,
                    "content": str(result) if result else "",
                })

        # Exhausted iterations — return last content
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.warning("Tool-calling hit max iterations (%d)", max_iterations)
        last_content = ""
        for m in reversed(messages):
            if hasattr(m, "content") and m.content:
                last_content = m.content
                break
            elif isinstance(m, dict) and m.get("role") == "assistant" and m.get("content"):
                last_content = m["content"]
                break

        return ChatResponse(
            content=last_content,
            model=model,
            provider=self.provider,
            temperature=temperature,
            max_tokens=max_tokens,
            timestamp=datetime.now().isoformat(),
            latency_ms=round(latency_ms, 1),
            reasoning_content="\n---\n".join(all_reasoning),
        )

    def chat(self, model: str, messages: List[Dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0) -> Optional[ChatResponse]:
        if not self.client:
            return None
        try:
            # L1 global: presupuesto efectivo (solo sube para razonadores;
            # no-razonadores sin cambio). Unico punto -> cubre ambos paths.
            max_tokens = _effective_max_tokens(self.provider, model, max_tokens)

            # Use streaming for thinking models (capabilities-driven)
            if self._is_thinking_model(model):
                return self._chat_streaming(model, messages, max_tokens, temperature)

            t0 = time.perf_counter()

            # Apply fixed temperature if required
            fixed_temp = needs_fixed_temperature(self.provider, model)
            if fixed_temp is not None:
                temperature = fixed_temp

            kwargs: Dict[str, Any] = dict(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            # Z.AI native SDK: enable thinking for reasoning models
            if self.provider == "zai" and getattr(self, "_zai_native", False):
                if needs_thinking_param(self.provider, model):
                    kwargs["thinking"] = {"type": "enabled"}

            resp = self.client.chat.completions.create(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000

            content = resp.choices[0].message.content.strip()
            finish_reason = getattr(resp.choices[0], "finish_reason", "") or ""

            # Check for reasoning_content in non-streaming response (DeepSeek, etc.)
            reasoning = ""
            msg = resp.choices[0].message
            if hasattr(msg, "reasoning_content") and msg.reasoning_content:
                reasoning = msg.reasoning_content

            usage = getattr(resp, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0 if usage else 0
            total_tokens = getattr(usage, "total_tokens", 0) or 0 if usage else 0

            caps = get_capabilities(self.provider, model)
            return ChatResponse(
                content=content,
                model=getattr(resp, "model", model) or model,
                provider=self.provider,
                temperature=temperature,
                max_tokens=max_tokens,
                timestamp=datetime.now().isoformat(),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                finish_reason=finish_reason,
                response_id=getattr(resp, "id", "") or "",
                latency_ms=round(latency_ms, 1),
                reasoning_content=reasoning,
                is_streaming_run=False,
                api_mode=caps.api_mode,
            )
        except Exception as e:
            logger.error("LLM chat error: %s", e)
            return None

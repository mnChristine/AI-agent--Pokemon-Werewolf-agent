"""LLM provider implementations for the custom tournament agent.

Supports Google's Gemini API (including ``AQ.`` Auth keys via ``x-goog-api-key``)
with automatic retry and fallback across multiple Gemini models, as well as
OpenAI via ``examples.llm.providers.OpenAIProvider``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterable, Protocol

import httpx

try:
    from examples.llm.providers import ProviderError as _BaseProviderError
except ImportError:
    _BaseProviderError = RuntimeError

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_REQUEST_TIMEOUT_SECONDS = 60.0

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_REQUEST_TIMEOUT_SECONDS = 30.0
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ProviderError(_BaseProviderError):
    """The model request failed or its reply wasn't a JSON object."""


class LLMProvider(Protocol):
    model: str

    def complete_structured(
        self, messages: list[dict], schema_name: str, schema: dict, *, timeout: float | None = None
    ) -> dict: ...


class OpenAIProvider:
    """OpenAI Chat Completions with strict structured JSON-schema output."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = OPENAI_REQUEST_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"OpenAIProvider(model={self.model!r})"

    def complete_structured(
        self, messages: list[dict], schema_name: str, schema: dict, *, timeout: float | None = None
    ) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        extra = {"timeout": timeout} if timeout is not None else {}
        try:
            response = self._http.post("/chat/completions", json=body, **extra)
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI request failed ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise ProviderError(f"OpenAI request failed (HTTP {response.status_code})")
        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("OpenAI response had no message") from None
        if message.get("refusal"):
            raise ProviderError("the model refused to answer")
        try:
            data = json.loads(message.get("content") or "")
        except ValueError:
            raise ProviderError("the model's reply was not valid JSON") from None
        if not isinstance(data, dict):
            raise ProviderError("the model's reply was not a JSON object")
        return data


class GeminiProvider:
    """Native Gemini REST client using ``x-goog-api-key`` and JSON-schema output.

    Supports both legacy ``AIza...`` API keys and newer ``AQ....`` Auth keys.
    The key is sent only in the ``x-goog-api-key`` header and never included in
    ``repr``, logs, or exception strings.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        fallback_models: Iterable[str] = DEFAULT_GEMINI_FALLBACK_MODELS,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout: float = GEMINI_REQUEST_TIMEOUT_SECONDS,
        temperature: float = 0.4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._models = _unique_models([model, *fallback_models])
        self._temperature = temperature
        self._timeout = timeout
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"x-goog-api-key": api_key},
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model!r}, fallbacks={self._models[1:]!r})"

    def complete_structured(
        self,
        messages: list[dict],
        schema_name: str,  # kept for LLMProvider protocol compatibility
        schema: dict,
        *,
        timeout: float | None = None,
    ) -> dict:
        del schema_name
        body = self._build_request_body(messages, schema)
        deadline = None if timeout is None else time.monotonic() + timeout
        last_error = "Gemini request failed"

        for idx, model_name in enumerate(self._models):
            per_call_timeout = self._timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    break
                per_call_timeout = min(per_call_timeout, remaining)

            try:
                response = self._http.post(
                    f"/models/{model_name}:generateContent",
                    json=body,
                    timeout=per_call_timeout,
                )
            except httpx.HTTPError as exc:
                last_error = f"Gemini request failed on {model_name} ({type(exc).__name__})"
                continue

            if response.status_code == 200:
                return _parse_gemini_json_response(response)

            last_error = f"Gemini request failed on {model_name} (HTTP {response.status_code})"
            if response.status_code not in _RETRYABLE_STATUS_CODES:
                raise ProviderError(last_error)
            if idx + 1 < len(self._models) and (deadline is None or deadline - time.monotonic() > 1.5):
                time.sleep(0.25)

        raise ProviderError(last_error)

    def _build_request_body(self, messages: list[dict], schema: dict) -> dict:
        system_parts: list[dict] = []
        contents: list[dict] = []
        for msg in messages:
            role = msg.get("role")
            text = str(msg.get("content") or "")
            if not text:
                continue
            if role == "system":
                system_parts.append({"text": text})
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        body: dict = {
            "contents": contents or [{"role": "user", "parts": [{"text": "{}"}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                "temperature": self._temperature,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        return body


class FallbackProvider:
    """Tries a primary provider, falling back to a secondary provider on error."""

    def __init__(self, primary: LLMProvider, secondary: LLMProvider) -> None:
        self._primary = primary
        self._secondary = secondary
        self.model = getattr(primary, "model", "fallback")

    def complete_structured(
        self,
        messages: list[dict],
        schema_name: str,
        schema: dict,
        *,
        timeout: float | None = None,
    ) -> dict:
        try:
            return self._primary.complete_structured(messages, schema_name, schema, timeout=timeout)
        except ProviderError:
            return self._secondary.complete_structured(messages, schema_name, schema, timeout=timeout)


def _parse_gemini_json_response(response: httpx.Response) -> dict:
    try:
        payload = response.json()
        candidates = payload.get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if isinstance(part, dict)).strip()
    except (ValueError, KeyError, IndexError, TypeError):
        raise ProviderError("Gemini response had no candidate text") from None

    if not text:
        raise ProviderError("Gemini response text was empty")

    # Strip accidental markdown fences if a model ignores MIME formatting.
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    try:
        data = json.loads(text)
    except ValueError:
        raise ProviderError("Gemini reply was not valid JSON") from None
    if not isinstance(data, dict):
        raise ProviderError("Gemini reply was not a JSON object")
    return data


def _unique_models(models: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for m in models:
        clean = m.strip()
        if clean and clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return ordered


def provider_from_env() -> LLMProvider:
    """Build the active LLM provider from environment variables.

    - ``LLM_PROVIDER``: ``"gemini"`` (default when ``GEMINI_API_KEY`` is set),
      ``"openai"``, or ``"auto"`` (Gemini primary with OpenAI fallback if both set).
    - ``GEMINI_API_KEY``, ``GEMINI_MODEL``, ``GEMINI_FALLBACK_MODELS``
    - ``OPENAI_API_KEY``, ``OPENAI_MODEL``, ``OPENAI_BASE_URL``
    """
    choice = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()

    def make_gemini() -> GeminiProvider:
        model = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        raw_fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS")
        fallbacks = (
            [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
            if raw_fallbacks is not None
            else list(DEFAULT_GEMINI_FALLBACK_MODELS)
        )
        return GeminiProvider(gemini_key, model=model, fallback_models=fallbacks)

    def make_openai() -> OpenAIProvider:
        return OpenAIProvider(
            openai_key,
            os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
            base_url=os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
        )

    if choice == "openai":
        if not openai_key:
            raise RuntimeError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        return make_openai()

    if choice == "gemini":
        if not gemini_key:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set.")
        return make_gemini()

    if choice == "auto" and gemini_key and openai_key:
        return FallbackProvider(make_gemini(), make_openai())

    if gemini_key:
        return make_gemini()
    if openai_key:
        return make_openai()
    raise RuntimeError("No LLM API key configured — set GEMINI_API_KEY (or OPENAI_API_KEY) in .env.")

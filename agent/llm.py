"""Groq chat model configuration factory for Botivate Stock Helper."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable
from pathlib import Path

import groq
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import SecretStr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_RETRIES = 2

_PLACEHOLDER_KEYS = frozenset({"your_groq_api_key_here", "your_api_key_here", "changeme"})
_PLACEHOLDER_MODELS = frozenset({"your_groq_model_id", "your_supported_groq_model_id", "your_model_id_here"})


class GroqConfigurationError(ValueError):
    """Raised when Groq environment configuration is missing or invalid."""


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of a sensitive secret string with a redaction marker."""
    return redact_secrets(text, (secret,))


def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Replace any occurrence of multiple sensitive secrets safely (longest first)."""
    unique_secrets = sorted(
        {s for s in secrets if isinstance(s, str) and s},
        key=len,
        reverse=True,
    )
    redacted = text
    for secret in unique_secrets:
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


_MODEL_ERROR_CODES = frozenset(
    {
        "model_not_found",
        "model_decommissioned",
        "model_not_active",
        "invalid_model",
    }
)
_MODEL_ERROR_PHRASES = (
    "model_not_found",
    "model not found",
    "model_decommissioned",
    "has been decommissioned",
    "invalid model",
    "unsupported model",
    "unknown model",
)
_MODEL_ERROR_REGEX = re.compile(
    r"\bmodel\b[^.\n]{0,80}\b(does not exist|not exist|not available|not supported|not found|decommissioned)\b"
)


def _extract_groq_error_info(
    exc: Exception,
    raw_key: str | None,
    extra_secrets: Iterable[str | None] | None = None,
) -> tuple[str, str]:
    """Extract structured ``(api_code, api_message)`` from Groq SDK error bodies."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return ("", "")

    inner = body.get("error")
    err_obj = inner if isinstance(inner, dict) else body
    secrets = [raw_key, *(extra_secrets or ())]
    api_code = redact_secrets(str(err_obj.get("code") or ""), secrets).strip().lower()
    api_message = redact_secrets(str(err_obj.get("message") or ""), secrets).strip().lower()
    return (api_code, api_message)


def classify_groq_error(
    exc: Exception,
    raw_key: str | None = None,
    *,
    extra_secrets: Iterable[str | None] | None = None,
) -> tuple[str, str]:
    """Classify a Groq/transport exception into ``(error_code, safe_diagnostic)``."""
    exc_name = type(exc).__name__.lower()
    secrets = [raw_key, *(extra_secrets or ())]
    detail = redact_secrets(str(exc), secrets)
    lowered = detail.lower()
    api_code, api_message = _extract_groq_error_info(exc, raw_key, extra_secrets)
    combined_text = f"{lowered} {api_message}".strip()

    if (
        isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError))
        or api_code in {"invalid_api_key", "authentication_error", "permission_denied"}
        or "authentication" in exc_name
        or "permission" in exc_name
        or "invalid_api_key" in combined_text
        or "invalid api key" in combined_text
        or "401" in lowered
        or "403" in lowered
    ):
        return (
            "auth_error",
            "Groq API authentication failed. Verify your GROQ_API_KEY in .env.",
        )

    if (
        isinstance(exc, groq.RateLimitError)
        or api_code in {"rate_limit_exceeded", "insufficient_quota"}
        or "ratelimit" in exc_name
        or "rate_limit" in combined_text
        or "rate limit" in combined_text
        or "quota" in combined_text
        or "too many requests" in combined_text
        or "429" in lowered
    ):
        return (
            "rate_limit",
            "Groq API rate limit or quota exceeded. Wait briefly and retry or check your Groq usage limits.",
        )

    if (
        isinstance(exc, groq.NotFoundError)
        or "modelnotfound" in exc_name
        or api_code in _MODEL_ERROR_CODES
        or any(phrase in combined_text for phrase in _MODEL_ERROR_PHRASES)
        or bool(_MODEL_ERROR_REGEX.search(combined_text))
        or "404" in lowered
    ):
        return (
            "model_not_found",
            f"Invalid or unavailable GROQ_MODEL. Update GROQ_MODEL in .env (recommended: {DEFAULT_GROQ_MODEL}).",
        )

    if (
        isinstance(exc, (groq.APIConnectionError, groq.APITimeoutError, ConnectionError, TimeoutError, OSError))
        or "connect" in combined_text
        or "timeout" in combined_text
        or "network" in combined_text
        or "dns" in combined_text
        or "name resolution" in combined_text
    ):
        return (
            "network_error",
            "Network error reaching the Groq API. Check internet/proxy access and retry.",
        )

    if (
        isinstance(exc, groq.InternalServerError)
        or "internalservererror" in exc_name
        or "service unavailable" in combined_text
        or "bad gateway" in combined_text
        or any(code in lowered for code in ("500", "502", "503", "504"))
    ):
        return (
            "server_error",
            "Groq API is temporarily experiencing a server error. Please try again shortly.",
        )

    return ("service_error", f"Groq API request failed ({type(exc).__name__}): {detail}")


def _parse_temperature(raw_value: str | None, override: float | None) -> float:
    """Resolve and validate the Groq sampling temperature in [0.0, 2.0]."""
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, (int, float)):
            raise GroqConfigurationError(
                f"GROQ_TEMPERATURE must be a number (got {type(override).__name__})."
            )
        value = float(override)
    elif raw_value is None or not raw_value.strip():
        value = DEFAULT_TEMPERATURE
    else:
        try:
            value = float(raw_value.strip())
        except ValueError as exc:
            raise GroqConfigurationError(
                f"Invalid GROQ_TEMPERATURE value {raw_value!r}; expected a number between 0 and 2."
            ) from exc

    if not math.isfinite(value) or not (0.0 <= value <= 2.0):
        raise GroqConfigurationError(
            f"GROQ_TEMPERATURE must be between 0.0 and 2.0 (got {value})."
        )
    return value


def create_groq_model(
    model_name: str | None = None,
    temperature: float | None = None,
    *,
    api_key: str | None = None,
    dotenv_path: Path | None = None,
    load_env: bool = True,
) -> ChatGroq:
    """Create and return a configured ChatGroq model instance.

    Reads ``GROQ_API_KEY``, optional ``GROQ_MODEL`` (defaulting to
    ``openai/gpt-oss-120b``), and optional ``GROQ_TEMPERATURE`` (defaulting
    to ``0.2``) from environment variables (loading ``.env`` first via
    ``python-dotenv``). Never logs or exposes API keys in exception messages.
    """
    if load_env:
        load_dotenv(dotenv_path=ENV_PATH if dotenv_path is None else dotenv_path, override=False)

    raw_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    resolved_key = (raw_key or "").strip()
    if not resolved_key or resolved_key.lower() in _PLACEHOLDER_KEYS:
        raise GroqConfigurationError(
            "Missing or placeholder GROQ_API_KEY. Set a valid Groq API key in your local .env file."
        )

    raw_model = model_name if model_name is not None else os.getenv("GROQ_MODEL")
    resolved_model = (raw_model or "").strip() or DEFAULT_GROQ_MODEL
    if resolved_model.lower() in _PLACEHOLDER_MODELS:
        raise GroqConfigurationError(
            "Placeholder GROQ_MODEL detected. Set a valid Groq model ID in your local .env file "
            f"(recommended: {DEFAULT_GROQ_MODEL})."
        )

    resolved_temperature = _parse_temperature(os.getenv("GROQ_TEMPERATURE"), temperature)

    try:
        return ChatGroq(
            model=resolved_model,
            groq_api_key=SecretStr(resolved_key),
            temperature=resolved_temperature,
            max_retries=DEFAULT_MAX_RETRIES,
        )
    except Exception as exc:
        safe_detail = redact_secrets(
            str(exc),
            [resolved_key, os.getenv("LANGSMITH_API_KEY"), os.getenv("LANGCHAIN_API_KEY")],
        )
        raise GroqConfigurationError(
            f"Failed to initialize ChatGroq for model {resolved_model!r}: {safe_detail}"
        ) from None

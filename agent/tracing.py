"""Opt-in LangSmith tracing configuration and privacy normalization helpers."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

import agent.llm as llm_module

logger = logging.getLogger(__name__)

_DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
ENV_PATH = _DEFAULT_ENV_PATH

DEFAULT_LANGSMITH_PROJECT = "botivate-stock-helper"

_TRUTHY_BOOL_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSY_BOOL_VALUES = frozenset({"false", "0", "no", "off"})

_PLACEHOLDER_LANGSMITH_KEYS = frozenset(
    {
        "your_langsmith_api_key_here",
        "your_langchain_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
        "placeholder",
        "<your_langsmith_api_key>",
    }
)

_PRIVACY_BOOL_VARS = (
    "LANGSMITH_HIDE_INPUTS",
    "LANGSMITH_HIDE_OUTPUTS",
    "LANGSMITH_HIDE_METADATA",
)
_LEGACY_V1_TRACING_VARS = ("LANGCHAIN_TRACING", "LANGCHAIN_HANDLER")
_TRACING_V2_ALIAS_VARS = ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2")


@dataclass(frozen=True)
class LangSmithTracingStatus:
    """Resolved, non-secret status of optional LangSmith tracing configuration."""

    enabled: bool
    project: str | None
    endpoint: str | None
    hide_inputs: bool
    hide_outputs: bool
    hide_metadata: bool
    reason: str


def _resolve_dotenv_path(dotenv_path: Path | None) -> Path:
    """Resolve the .env path while honoring monkeypatches on tracing or llm modules."""
    if dotenv_path is not None:
        return dotenv_path
    if ENV_PATH != _DEFAULT_ENV_PATH:
        return ENV_PATH
    return llm_module.ENV_PATH


def _load_env_safe(
    target_env: MutableMapping[str, str],
    *,
    dotenv_path: Path | None,
    load_env: bool,
) -> None:
    """Load .env values without overwriting existing variables or mutating os.environ for custom dicts."""
    if not load_env:
        return
    resolved_path = _resolve_dotenv_path(dotenv_path)
    if target_env is os.environ:
        load_dotenv(dotenv_path=resolved_path, override=False)
        return
    if resolved_path.is_file():
        for key, value in dotenv_values(resolved_path).items():
            if value is not None and key not in target_env:
                target_env[key] = value


def parse_bool_env(raw_value: str | None) -> tuple[bool | None, bool]:
    """Parse an environment boolean safely.

    Returns ``(parsed_value, is_valid)``. Missing or blank inputs yield
    ``(None, True)``; unrecognized non-empty strings yield ``(None, False)``.
    """
    if raw_value is None:
        return (None, True)
    cleaned = raw_value.strip().strip('"').strip("'").lower()
    if not cleaned:
        return (None, True)
    if cleaned in _TRUTHY_BOOL_VALUES:
        return (True, True)
    if cleaned in _FALSY_BOOL_VALUES:
        return (False, True)
    return (None, False)


def _strip_wrapped_value(raw_value: str | None) -> str:
    """Trim surrounding whitespace and accidental quotes from an env value."""
    if raw_value is None:
        return ""
    return raw_value.strip().strip('"').strip("'")


def _is_valid_langsmith_api_key(raw_key: str | None) -> bool:
    """Return True when a non-empty, non-placeholder LangSmith API key is provided."""
    cleaned = _strip_wrapped_value(raw_key)
    if not cleaned:
        return False
    return cleaned.casefold() not in _PLACEHOLDER_LANGSMITH_KEYS


def _neutralize_legacy_tracing_vars(target_env: MutableMapping[str, str]) -> bool:
    """Remove legacy or conflicting tracing variables so only LANGSMITH_TRACING governs."""
    had_legacy_v1 = False
    for var_name in _LEGACY_V1_TRACING_VARS:
        raw = target_env.pop(var_name, None)
        if raw is not None and raw.strip():
            had_legacy_v1 = True
    for var_name in _TRACING_V2_ALIAS_VARS:
        target_env.pop(var_name, None)
    return had_legacy_v1


def _normalize_privacy_flags(
    target_env: MutableMapping[str, str],
    *,
    apply_defaults: bool,
) -> tuple[bool, bool, bool]:
    """Normalize LANGSMITH_HIDE_* booleans, defaulting fail-closed to true when tracing."""
    results: list[bool] = []
    for var_name in _PRIVACY_BOOL_VARS:
        raw_val = target_env.get(var_name)
        parsed, is_valid = parse_bool_env(raw_val)
        if not is_valid:
            logger.warning(
                "Invalid boolean value for %s; defaulting to 'true' for privacy protection.",
                var_name,
            )
            target_env[var_name] = "true"
            results.append(True)
        elif parsed is None:
            if apply_defaults:
                target_env[var_name] = "true"
                results.append(True)
            else:
                if var_name in target_env and not target_env[var_name].strip():
                    target_env.pop(var_name, None)
                results.append(False)
        else:
            target_env[var_name] = "true" if parsed else "false"
            results.append(parsed)
    return (results[0], results[1], results[2])


def _read_optional_project_and_endpoint(
    target_env: MutableMapping[str, str],
    *,
    normalize_for_enabled: bool,
) -> tuple[str | None, str | None]:
    """Normalize LANGSMITH_PROJECT and optional LANGSMITH_ENDPOINT without network I/O."""
    cleaned_project = _strip_wrapped_value(target_env.get("LANGSMITH_PROJECT"))
    if normalize_for_enabled:
        project = cleaned_project or DEFAULT_LANGSMITH_PROJECT
        target_env["LANGSMITH_PROJECT"] = project
    else:
        project = cleaned_project or None

    cleaned_endpoint = _strip_wrapped_value(target_env.get("LANGSMITH_ENDPOINT"))
    if normalize_for_enabled:
        if cleaned_endpoint:
            target_env["LANGSMITH_ENDPOINT"] = cleaned_endpoint
        else:
            target_env.pop("LANGSMITH_ENDPOINT", None)
    endpoint = cleaned_endpoint or None
    return (project, endpoint)


def _build_disabled_status(
    target_env: MutableMapping[str, str],
    *,
    reason: str,
    write_false_flag: bool,
) -> LangSmithTracingStatus:
    """Apply consistent disabled-state normalization without forcing missing keys."""
    if write_false_flag or "LANGSMITH_TRACING" in target_env:
        target_env["LANGSMITH_TRACING"] = "false"
    hide_in, hide_out, hide_meta = _normalize_privacy_flags(
        target_env, apply_defaults=False
    )
    project, endpoint = _read_optional_project_and_endpoint(
        target_env, normalize_for_enabled=False
    )
    return LangSmithTracingStatus(
        enabled=False,
        project=project,
        endpoint=endpoint,
        hide_inputs=hide_in,
        hide_outputs=hide_out,
        hide_metadata=hide_meta,
        reason=reason,
    )


def collect_sensitive_env_secrets(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return configured API key secret values for log/exception redaction."""
    mapping = os.environ if environ is None else environ
    candidates: list[str] = []
    for key_name in ("GROQ_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        raw = mapping.get(key_name)
        if not raw:
            continue
        cleaned = _strip_wrapped_value(raw)
        for value in (raw, cleaned):
            if value and value not in candidates:
                candidates.append(value)
    return tuple(candidates)


def configure_langsmith_tracing(
    *,
    dotenv_path: Path | None = None,
    load_env: bool = True,
    environ: MutableMapping[str, str] | None = None,
) -> LangSmithTracingStatus:
    """Safely configure optional native LangSmith tracing from environment/.env.

    Tracing remains disabled by default unless ``LANGSMITH_TRACING`` resolves to
    a valid truthy boolean AND ``LANGSMITH_API_KEY`` is non-empty and non-placeholder.
    Legacy ``LANGCHAIN_TRACING`` / ``LANGCHAIN_HANDLER`` variables are neutralized so
    they cannot trigger deprecated LangChainTracerV1 errors or unintended uploads.
    No LangSmith client or external network request is created here.
    """
    target_env: MutableMapping[str, str] = os.environ if environ is None else environ
    _load_env_safe(target_env, dotenv_path=dotenv_path, load_env=load_env)

    had_legacy_v1 = _neutralize_legacy_tracing_vars(target_env)
    parsed_tracing, tracing_bool_valid = parse_bool_env(target_env.get("LANGSMITH_TRACING"))

    if had_legacy_v1 and not parsed_tracing:
        logger.warning(
            "Ignored legacy LANGCHAIN_TRACING/LANGCHAIN_HANDLER configuration; "
            "LangSmith tracing remains disabled unless LANGSMITH_TRACING=true."
        )

    if not tracing_bool_valid:
        logger.warning(
            "Invalid boolean value for LANGSMITH_TRACING; keeping LangSmith tracing disabled."
        )
        return _build_disabled_status(
            target_env, reason="invalid_boolean", write_false_flag=True
        )

    if parsed_tracing is None:
        return _build_disabled_status(
            target_env, reason="not_configured", write_false_flag=had_legacy_v1
        )

    if parsed_tracing is False:
        return _build_disabled_status(
            target_env, reason="explicitly_disabled", write_false_flag=True
        )

    if not _is_valid_langsmith_api_key(target_env.get("LANGSMITH_API_KEY")):
        logger.warning(
            "LANGSMITH_TRACING is enabled, but LANGSMITH_API_KEY is missing, blank, or a "
            "placeholder; disabling LangSmith tracing."
        )
        return _build_disabled_status(
            target_env, reason="missing_or_placeholder_api_key", write_false_flag=True
        )

    target_env["LANGSMITH_TRACING"] = "true"
    target_env["LANGSMITH_API_KEY"] = _strip_wrapped_value(target_env.get("LANGSMITH_API_KEY"))
    hide_in, hide_out, hide_meta = _normalize_privacy_flags(
        target_env, apply_defaults=True
    )
    project, endpoint = _read_optional_project_and_endpoint(
        target_env, normalize_for_enabled=True
    )
    return LangSmithTracingStatus(
        enabled=True,
        project=project,
        endpoint=endpoint,
        hide_inputs=hide_in,
        hide_outputs=hide_out,
        hide_metadata=hide_meta,
        reason="enabled",
    )

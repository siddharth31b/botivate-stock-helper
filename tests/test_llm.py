"""Unit tests for Groq model configuration in agent/llm.py (no real API calls)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from langchain_groq import ChatGroq
from pydantic import SecretStr

import agent.llm as llm_module
from agent.graph import STOCK_TOOLS
from agent.llm import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TEMPERATURE,
    GroqConfigurationError,
    classify_groq_error,
    create_groq_model,
    redact_secret,
)
from scripts.test_groq_connection import _classify_connection_error, run_connection_test


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test from the host shell env and any local .env file."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(llm_module, "ENV_PATH", env_file)
    for var in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_TEMPERATURE"):
        monkeypatch.delenv(var, raising=False)
    return env_file


def test_model_factory_exists() -> None:
    """create_groq_model factory is exposed and callable."""
    assert callable(create_groq_model)


@pytest.mark.parametrize("bad_key", [None, "", "   ", "your_groq_api_key_here"])
def test_missing_or_placeholder_api_key_raises(
    bad_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, empty, or placeholder GROQ_API_KEY raises GroqConfigurationError."""
    monkeypatch.setenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if bad_key is not None:
        monkeypatch.setenv("GROQ_API_KEY", bad_key)

    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY"):
        create_groq_model()


@pytest.mark.parametrize("bad_model", ["your_groq_model_id", "your_supported_groq_model_id"])
def test_placeholder_model_raises(
    bad_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Placeholder GROQ_MODEL raises GroqConfigurationError."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_unit_test_key")
    monkeypatch.setenv("GROQ_MODEL", bad_model)

    with pytest.raises(GroqConfigurationError, match="GROQ_MODEL"):
        create_groq_model()


def test_env_file_configuration_and_constructor_args(
    _isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loads .env config via python-dotenv and passes expected kwargs to ChatGroq."""
    _isolated_env.write_text(
        "GROQ_API_KEY=gsk_dotenv_fake_key_xyz\n"
        "GROQ_MODEL=openai/gpt-oss-120b\n"
        "GROQ_TEMPERATURE=0.2\n",
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class StubChatModel:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "ChatGroq", StubChatModel)

    model = create_groq_model()
    assert isinstance(model, StubChatModel)
    assert captured["model"] == "openai/gpt-oss-120b"
    assert isinstance(captured["groq_api_key"], SecretStr)
    assert captured["groq_api_key"].get_secret_value() == "gsk_dotenv_fake_key_xyz"
    assert captured["temperature"] == 0.2
    assert captured["max_retries"] == DEFAULT_MAX_RETRIES


def test_default_model_and_tool_binding_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing GROQ_MODEL defaults to openai/gpt-oss-120b and supports bind_tools offline."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_offline_binding_key")

    model = create_groq_model()
    assert isinstance(model, ChatGroq)
    assert model.model_name == "openai/gpt-oss-120b"
    assert model.model_name == DEFAULT_GROQ_MODEL
    assert model.temperature == DEFAULT_TEMPERATURE
    assert model.max_retries == DEFAULT_MAX_RETRIES

    bound = model.bind_tools(STOCK_TOOLS)
    assert bound is not None


def test_temperature_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temperature defaults to 0.2, accepts valid floats, and rejects invalid values."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_unit_test_key")
    monkeypatch.setenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    captured: dict[str, Any] = {}

    class StubChatModel:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "ChatGroq", StubChatModel)

    create_groq_model()
    assert captured["temperature"] == DEFAULT_TEMPERATURE

    monkeypatch.setenv("GROQ_TEMPERATURE", "0.5")
    create_groq_model()
    assert captured["temperature"] == 0.5

    for invalid in ("not-a-number", "-0.1", "2.5", "nan", "inf"):
        monkeypatch.setenv("GROQ_TEMPERATURE", invalid)
        with pytest.raises(GroqConfigurationError, match="GROQ_TEMPERATURE"):
            create_groq_model()

    monkeypatch.delenv("GROQ_TEMPERATURE", raising=False)
    with pytest.raises(GroqConfigurationError, match="GROQ_TEMPERATURE"):
        create_groq_model(temperature=True)  # type: ignore[arg-type]


def test_no_api_key_leakage_in_exceptions_logs_or_repr(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """API keys are masked in SecretStr repr, logs, and sanitized exception messages."""
    secret_key = "gsk_SUPER_SECRET_UNIT_TEST_KEY_98765"
    monkeypatch.setenv("GROQ_API_KEY", secret_key)
    monkeypatch.setenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    with caplog.at_level(logging.DEBUG):
        real_model = create_groq_model()
        assert secret_key not in repr(real_model)
        assert secret_key not in caplog.text

    def failing_ctor(**_kwargs: Any) -> Any:
        raise RuntimeError(f"Upstream init failure with key={secret_key}")

    monkeypatch.setattr(llm_module, "ChatGroq", failing_ctor)

    with pytest.raises(GroqConfigurationError) as exc_info:
        create_groq_model()

    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert redact_secret("key=abc", "abc") == "key=[REDACTED]"


def test_connection_script_error_classification_and_missing_config(
    _isolated_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Connection script reports missing config and classifies Groq errors without leaking keys."""
    import scripts.test_groq_connection as conn_mod

    monkeypatch.setattr(conn_mod, "ENV_PATH", _isolated_env)

    assert run_connection_test() == 1
    out = capsys.readouterr().out
    assert "GROQ_API_KEY is missing" in out

    secret_key = "gsk_SECRET_CONN_TEST_KEY"
    assert secret_key not in _classify_connection_error(
        RuntimeError(f"401 invalid_api_key for {secret_key}"), secret_key
    )
    assert classify_groq_error(RuntimeError("401 invalid_api_key"), secret_key)[0] == "auth_error"
    assert classify_groq_error(RuntimeError("429 rate_limit exceeded"), secret_key)[0] == "rate_limit"
    assert (
        classify_groq_error(RuntimeError("404 model_not_found: bad-model"), secret_key)[0]
        == "model_not_found"
    )
    assert classify_groq_error(ConnectionError("connection reset"), secret_key)[0] == "network_error"
    assert classify_groq_error(RuntimeError("503 service unavailable"), secret_key)[0] == "server_error"


def test_precise_groq_bad_request_error_classification() -> None:
    """Actual invalid model errors map to model_not_found; unrelated BadRequestErrors stay service_error."""
    import groq
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    # 1. Genuine NotFoundError / structured model_not_found / model_decommissioned
    resp_404 = httpx.Response(404, request=req, json={"error": {"message": "Not found"}})
    not_found_err = groq.NotFoundError("404", response=resp_404, body={"error": {"message": "Not found"}})
    assert classify_groq_error(not_found_err)[0] == "model_not_found"

    bad_model_body = {
        "error": {
            "message": "The model `bad-model-id` does not exist or you do not have access to it.",
            "type": "invalid_request_error",
            "code": "model_not_found",
        }
    }
    resp_400 = httpx.Response(400, request=req, json=bad_model_body)
    bad_model_err = groq.BadRequestError("Error code: 400", response=resp_400, body=bad_model_body)
    assert classify_groq_error(bad_model_err)[0] == "model_not_found"

    decomm_body = {
        "error": {
            "message": "The model `legacy-model` has been decommissioned and is no longer supported.",
            "type": "invalid_request_error",
            "code": "model_decommissioned",
        }
    }
    decomm_err = groq.BadRequestError("Error code: 400", response=resp_400, body=decomm_body)
    assert classify_groq_error(decomm_err)[0] == "model_not_found"

    # 2. Unrelated BadRequestError mentioning the word "model" must NOT be misclassified
    tool_fail_body = {
        "error": {
            "message": "Failed to call a function: model output did not match tool JSON schema.",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
        }
    }
    tool_fail_err = groq.BadRequestError(
        "Error code: 400 - model output did not match tool JSON schema.",
        response=resp_400,
        body=tool_fail_body,
    )
    code, msg = classify_groq_error(tool_fail_err)
    assert code == "service_error"
    assert "BadRequestError" in msg

    ctx_body = {
        "error": {
            "message": "Please reduce message length; max_tokens exceeds model context window.",
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        }
    }
    ctx_err = groq.BadRequestError("Error code: 400", response=resp_400, body=ctx_body)
    assert classify_groq_error(ctx_err)[0] == "service_error"


def test_cli_scripts_redact_groq_and_langsmith_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI error helpers scrub GROQ_API_KEY, LANGSMITH_API_KEY, and LANGCHAIN_API_KEY."""
    import scripts.test_memory as memory_mod

    groq_secret = "gsk_CLI_SECRET_GROQ_111"
    ls_secret = "lsv2_CLI_SECRET_LS_222"
    lc_secret = "lc_CLI_SECRET_LC_333"

    monkeypatch.setenv("GROQ_API_KEY", groq_secret)
    monkeypatch.setenv("LANGSMITH_API_KEY", ls_secret)
    monkeypatch.setenv("LANGCHAIN_API_KEY", lc_secret)

    exc = RuntimeError(f"Failure exposing {groq_secret} {ls_secret} {lc_secret}")
    mem_msg = memory_mod._format_cli_error(exc)
    assert groq_secret not in mem_msg
    assert ls_secret not in mem_msg
    assert lc_secret not in mem_msg
    assert "[REDACTED]" in mem_msg

    conn_msg = _classify_connection_error(exc, groq_secret)
    assert groq_secret not in conn_msg
    assert ls_secret not in conn_msg
    assert lc_secret not in conn_msg
    assert "[REDACTED]" in conn_msg

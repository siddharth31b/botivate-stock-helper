"""Offline unit and integration tests for opt-in LangSmith tracing configuration."""

from __future__ import annotations

import json
import logging
import os
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import langchain_core.tracers.langchain as lctl
import langsmith.client as ls_client
import langsmith.run_trees as ls_run_trees
import langsmith.utils as ls_utils
import pytest
from langchain_core.callbacks import CallbackManager
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq
from pydantic import SecretStr

import agent.llm as llm_module
import agent.runtime as runtime_module
import agent.service as agent_service
import agent.tracing as tracing_module
from agent.llm import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TEMPERATURE,
    create_groq_model,
)
from agent.runtime import create_stock_runtime
from agent.service import ChatServiceError, chat_with_metadata
from agent.tracing import DEFAULT_LANGSMITH_PROJECT, configure_langsmith_tracing

_MANAGED_ENV_VARS = (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GROQ_TEMPERATURE",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_HIDE_INPUTS",
    "LANGSMITH_HIDE_OUTPUTS",
    "LANGSMITH_HIDE_METADATA",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_HANDLER",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_PROJECT",
    "LANGCHAIN_ENDPOINT",
)


class OfflineStockFakeModel(BaseChatModel):
    """Deterministic BaseChatModel fake supporting callbacks and optional error injection."""

    fail_message: str | None = None
    bound_tools: list[Any] = []
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "offline-stock-fake"

    def bind_tools(self, tools: Sequence[Any], **_kwargs: Any) -> OfflineStockFakeModel:
        return self.model_copy(update={"bound_tools": list(tools)})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        if self.fail_message is not None:
            raise RuntimeError(self.fail_message)
        if any(isinstance(msg, ToolMessage) for msg in messages) and isinstance(
            messages[-1], ToolMessage
        ):
            data = json.loads(messages[-1].content)
            reply_msg = AIMessage(
                content=(
                    f"{data['name']} ({data['sku']}) costs ₹{data['price_inr']} "
                    f"with {data['stock_qty']} units in stock."
                )
            )
        else:
            reply_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_trace_1",
                        "type": "tool_call",
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=reply_msg)])


class OfflineSpyTracer(lctl.LangChainTracer):
    """Offline stand-in for LangChainTracer recording runs without network or Client I/O."""

    captured_inits: list[dict[str, Any]] = []
    captured_events: list[tuple[str, str | None]] = []

    def __init__(self, **kwargs: Any) -> None:
        from langchain_core.tracers.base import BaseTracer

        type(self).captured_inits.append(kwargs)
        BaseTracer.__init__(self)
        self.example_id = None
        self.project_name = kwargs.get("project_name")
        self.address = kwargs.get("address")
        self.client = kwargs.get("client")
        self.tags = kwargs.get("tags") or []
        self.latest_run = None
        self.run_has_token_event_map = {}
        self.tracing_metadata = kwargs.get("metadata")

    def _persist_run_single(self, run: Any) -> None:
        type(self).captured_events.append((run.run_type, run.name))

    def _update_run_single(self, run: Any) -> None:
        return None


@pytest.fixture(autouse=True)
def _isolated_tracing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Isolate env, .env path, and LangSmith caches; block any real network or Client calls."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(llm_module, "ENV_PATH", env_file)
    monkeypatch.setattr(tracing_module, "ENV_PATH", env_file)
    for var_name in _MANAGED_ENV_VARS:
        monkeypatch.delenv(var_name, raising=False)

    ls_utils.get_env_var.cache_clear()
    ls_utils.get_tracer_project.cache_clear()
    monkeypatch.setattr(ls_run_trees, "_CLIENT", None)
    agent_service.reset_default_graph()
    OfflineSpyTracer.captured_inits = []
    OfflineSpyTracer.captured_events = []

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("External network connection attempted during offline tracing test")

    def _forbid_client(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("langsmith.Client must not be constructed during offline tracing test")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(ls_client, "Client", _forbid_client)
    monkeypatch.setattr(ls_run_trees, "Client", _forbid_client)
    yield env_file

    ls_utils.get_env_var.cache_clear()
    ls_utils.get_tracer_project.cache_clear()
    agent_service.reset_default_graph()


def test_tracing_disabled_when_configuration_missing() -> None:
    """Tracing stays disabled when LangSmith env vars and .env entries are absent."""
    status = configure_langsmith_tracing()

    assert status.enabled is False
    assert status.reason == "not_configured"
    assert status.project is None
    assert status.endpoint is None
    assert "LANGSMITH_TRACING" not in os.environ
    assert not ls_utils.tracing_is_enabled()


@pytest.mark.parametrize("raw_false", ["false", "False", "FALSE", "0", "no", "off", " false "])
def test_explicit_false_disables_tracing(
    raw_false: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit falsy values normalize LANGSMITH_TRACING to 'false' and keep tracing off."""
    monkeypatch.setenv("LANGSMITH_TRACING", raw_false)
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_fake_valid_looking_key")

    status = configure_langsmith_tracing()

    assert status.enabled is False
    assert status.reason == "explicitly_disabled"
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert not ls_utils.tracing_is_enabled()


@pytest.mark.parametrize("raw_true", ["true", "True", " true ", "1", "yes", "on"])
def test_valid_configuration_enables_tracing_with_privacy_defaults(
    raw_true: str, _isolated_tracing_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid tracing config loads .env with override=False and applies privacy-first defaults."""
    _isolated_tracing_env.write_text(
        f"LANGSMITH_TRACING={raw_true}\n"
        "LANGSMITH_API_KEY=lsv2_fake_valid_key_12345\n"
        "LANGSMITH_PROJECT=custom-stock-project\n",
        encoding="utf-8",
    )

    status = configure_langsmith_tracing()

    assert status.enabled is True
    assert status.reason == "enabled"
    assert status.project == "custom-stock-project"
    assert status.endpoint is None
    assert status.hide_inputs is True
    assert status.hide_outputs is True
    assert status.hide_metadata is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "custom-stock-project"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_METADATA"] == "true"
    assert ls_utils.tracing_is_enabled() is True

    # Environment overrides .env (override=False behavior)
    ls_utils.get_env_var.cache_clear()
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    overridden = configure_langsmith_tracing()
    assert overridden.enabled is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_valid_configuration_allows_privacy_opt_out_and_default_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Privacy flags accept explicit 'false' and project defaults to botivate-stock-helper."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_fake_valid_key_abc")
    monkeypatch.setenv("LANGSMITH_HIDE_INPUTS", "False")
    monkeypatch.setenv("LANGSMITH_HIDE_OUTPUTS", "0")
    monkeypatch.setenv("LANGSMITH_HIDE_METADATA", "no")

    status = configure_langsmith_tracing()

    assert status.enabled is True
    assert status.project == DEFAULT_LANGSMITH_PROJECT
    assert status.hide_inputs is False
    assert status.hide_outputs is False
    assert status.hide_metadata is False
    assert os.environ["LANGSMITH_PROJECT"] == DEFAULT_LANGSMITH_PROJECT
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "false"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "false"
    assert os.environ["LANGSMITH_HIDE_METADATA"] == "false"


def test_missing_api_key_disables_tracing_safely(caplog: pytest.LogCaptureFixture) -> None:
    """LANGSMITH_TRACING=true without LANGSMITH_API_KEY disables tracing with a warning."""
    os.environ["LANGSMITH_TRACING"] = "true"

    with caplog.at_level(logging.WARNING):
        status = configure_langsmith_tracing()

    assert status.enabled is False
    assert status.reason == "missing_or_placeholder_api_key"
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert not ls_utils.tracing_is_enabled()
    assert "LANGSMITH_API_KEY" in caplog.text


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        '""',
        "your_langsmith_api_key_here",
        "YOUR_LANGSMITH_API_KEY_HERE",
        "your_langchain_api_key_here",
        "your_api_key_here",
        "changeme",
        "<your_langsmith_api_key>",
    ],
)
def test_blank_and_placeholder_api_keys_disable_tracing(
    bad_key: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Blank or placeholder LangSmith API keys safely disable tracing."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", bad_key)

    with caplog.at_level(logging.WARNING):
        status = configure_langsmith_tracing()

    assert status.enabled is False
    assert status.reason == "missing_or_placeholder_api_key"
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert not ls_utils.tracing_is_enabled()


@pytest.mark.parametrize("bad_bool", ["maybe", "invalid", "2", "enabled", "tru"])
def test_invalid_boolean_values_do_not_activate_tracing(
    bad_bool: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Invalid boolean values fail closed (tracing off; hide flags fail closed to true)."""
    monkeypatch.setenv("LANGSMITH_TRACING", bad_bool)
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_fake_valid_key_xyz")
    monkeypatch.setenv("LANGSMITH_HIDE_INPUTS", bad_bool)

    with caplog.at_level(logging.WARNING):
        status = configure_langsmith_tracing()

    assert status.enabled is False
    assert status.reason == "invalid_boolean"
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert status.hide_inputs is True
    assert not ls_utils.tracing_is_enabled()


def test_legacy_langchain_tracing_vars_are_neutralized(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Legacy LANGCHAIN_TRACING / LANGCHAIN_HANDLER neither activate tracing nor crash LangChain."""
    monkeypatch.setenv("LANGCHAIN_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_HANDLER", "langchain")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    with caplog.at_level(logging.WARNING):
        status = configure_langsmith_tracing()

    assert status.enabled is False
    assert "LANGCHAIN_TRACING" not in os.environ
    assert "LANGCHAIN_HANDLER" not in os.environ
    assert "LANGCHAIN_TRACING_V2" not in os.environ
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert not ls_utils.tracing_is_enabled()
    manager = CallbackManager.configure()
    assert not any(isinstance(h, lctl.LangChainTracer) for h in manager.handlers)


def test_enabled_tracing_clears_legacy_conflicts_and_blank_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When LANGSMITH_TRACING=true with valid key, conflicting legacy vars and blank endpoint clear cleanly."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_fake_valid_key_cloud")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "   ")
    monkeypatch.setenv("LANGCHAIN_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    status = configure_langsmith_tracing()

    assert status.enabled is True
    assert status.endpoint is None
    assert "LANGSMITH_ENDPOINT" not in os.environ
    assert "LANGCHAIN_TRACING" not in os.environ
    assert "LANGCHAIN_TRACING_V2" not in os.environ
    assert ls_utils.tracing_is_enabled() is True


def test_existing_groq_configuration_remains_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling or disabling LangSmith leaves Groq model, temperature, retries, and key unchanged."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_groq_key_123")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_fake_ls_key_456")

    status = configure_langsmith_tracing()
    model = create_groq_model()

    assert status.enabled is True
    assert isinstance(model, ChatGroq)
    assert model.model_name == DEFAULT_GROQ_MODEL
    assert model.temperature == DEFAULT_TEMPERATURE
    assert model.max_retries == DEFAULT_MAX_RETRIES
    assert isinstance(model.groq_api_key, SecretStr)
    assert model.groq_api_key.get_secret_value() == "gsk_fake_groq_key_123"


def test_api_keys_are_not_exposed_in_logs_or_error_messages(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """GROQ_API_KEY, LANGSMITH_API_KEY, and LANGCHAIN_API_KEY are redacted across logs and errors."""
    groq_secret = "gsk_SECRET_GROQ_KEY_9988"
    ls_secret = "lsv2_SECRET_LANGSMITH_KEY_7766"
    lc_secret = "lc_SECRET_LANGCHAIN_KEY_5544"

    monkeypatch.setattr(lctl, "LangChainTracer", OfflineSpyTracer)
    monkeypatch.setenv("GROQ_API_KEY", groq_secret)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", ls_secret)
    monkeypatch.setenv("LANGCHAIN_API_KEY", lc_secret)

    leaking_model = OfflineStockFakeModel(
        fail_message=f"Transport failure with keys {groq_secret}, {ls_secret}, {lc_secret}"
    )
    graph = create_stock_runtime(model=leaking_model)

    with caplog.at_level(logging.INFO):
        with pytest.raises(ChatServiceError) as exc_info:
            chat_with_metadata("Price of BRG-6205?", thread_id="redact-thread", graph=graph)

    err_msg = str(exc_info.value)
    assert groq_secret not in err_msg
    assert ls_secret not in err_msg
    assert lc_secret not in err_msg
    assert "[REDACTED]" in err_msg
    assert groq_secret not in caplog.text
    assert ls_secret not in caplog.text
    assert lc_secret not in caplog.text

    # Also ensure create_groq_model() initialization errors scrub LangSmith keys alongside Groq keys
    def failing_chat_groq(**_kwargs: Any) -> Any:
        raise RuntimeError(f"Init boom {groq_secret} {ls_secret} {lc_secret}")

    monkeypatch.setattr(llm_module, "ChatGroq", failing_chat_groq)
    with pytest.raises(llm_module.GroqConfigurationError) as cfg_exc_info:
        create_groq_model()

    cfg_msg = str(cfg_exc_info.value)
    assert groq_secret not in cfg_msg
    assert ls_secret not in cfg_msg
    assert lc_secret not in cfg_msg


def test_runtime_initialization_works_with_tracing_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default and injected runtimes execute turns, memory, and tool attribution cleanly with tracing off."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(lctl, "LangChainTracer", OfflineSpyTracer)
    fake_model = OfflineStockFakeModel()

    factory_called = False
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_default_runtime_key")

    def fake_create_groq_model() -> OfflineStockFakeModel:
        nonlocal factory_called
        factory_called = True
        return fake_model

    monkeypatch.setattr(runtime_module, "create_groq_model", fake_create_groq_model)
    graph = create_stock_runtime()
    assert factory_called is True
    assert not ls_utils.tracing_is_enabled()

    turn = chat_with_metadata("Price of BRG-6205?", thread_id="disabled-rt", graph=graph)
    assert "BRG-6205" in turn.reply
    assert turn.tools_used == ("get_product",)
    assert OfflineSpyTracer.captured_inits == []
    assert OfflineSpyTracer.captured_events == []


def test_injected_model_runtime_respects_tracing_configuration(
    _isolated_tracing_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """create_stock_runtime(model=...) applies .env tracing config and attaches native tracer when enabled."""
    _isolated_tracing_env.write_text(
        "LANGSMITH_TRACING=true\n"
        "LANGSMITH_API_KEY=lsv2_fake_injected_runtime_key\n"
        "LANGSMITH_PROJECT=injected-runtime-project\n"
        "LANGSMITH_HIDE_INPUTS=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lctl, "LangChainTracer", OfflineSpyTracer)

    graph = create_stock_runtime(model=OfflineStockFakeModel())
    assert ls_utils.tracing_is_enabled() is True

    result = chat_with_metadata(
        "What is the price of BRG-6205?", thread_id="injected-traced", graph=graph
    )
    assert "BRG-6205" in result.reply
    assert result.tools_used == ("get_product",)
    assert len(OfflineSpyTracer.captured_inits) >= 1
    assert any(
        event[0] == "tool" and event[1] == "get_product"
        for event in OfflineSpyTracer.captured_events
    )
    assert any(event[0] == "llm" for event in OfflineSpyTracer.captured_events)

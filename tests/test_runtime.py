"""Unit tests for runtime wiring in agent/runtime.py (no real Groq API calls)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

import agent.llm as llm_module
import agent.runtime as runtime_module
from agent.graph import STOCK_TOOLS
from agent.llm import GroqConfigurationError
from agent.runtime import create_stock_runtime


class MockGroqModel:
    """Mock Groq chat model supporting bind_tools() and invoke() offline."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any]) -> MockGroqModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        turn = len(self.calls)
        self.calls.append(list(messages))
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_runtime_1",
                        "type": "tool_call",
                    }
                ],
            )
        tool_msg = messages[-1]
        assert isinstance(tool_msg, ToolMessage)
        data = json.loads(tool_msg.content)
        return AIMessage(
            content=f"{data['name']} ({data['sku']}) costs INR {data['price_inr']} with stock {data['stock_qty']}."
        )


def test_runtime_initializes_model_and_compiles_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_stock_runtime() creates model via create_groq_model() and compiles StateGraph."""
    mock_model = MockGroqModel()
    factory_called = False
    captured_graph_args: dict[str, Any] = {}

    def fake_create_groq_model() -> MockGroqModel:
        nonlocal factory_called
        factory_called = True
        return mock_model

    original_create_graph = runtime_module.create_stock_graph

    def spy_create_stock_graph(model: Any, checkpointer: Any = None) -> CompiledStateGraph:
        captured_graph_args["model"] = model
        captured_graph_args["checkpointer"] = checkpointer
        return original_create_graph(model, checkpointer=checkpointer)

    monkeypatch.setattr(runtime_module, "create_groq_model", fake_create_groq_model)
    monkeypatch.setattr(runtime_module, "create_stock_graph", spy_create_stock_graph)

    graph = create_stock_runtime()

    assert factory_called is True
    assert captured_graph_args["model"] is mock_model
    assert isinstance(captured_graph_args["checkpointer"], MemorySaver)
    assert isinstance(graph, CompiledStateGraph)
    assert isinstance(graph.checkpointer, MemorySaver)
    assert [t.name for t in mock_model.bound_tools] == [t.name for t in STOCK_TOOLS]

    result = graph.invoke(
        {"messages": [HumanMessage(content="Price and stock of BRG-6205?")]},
        config={"configurable": {"thread_id": "runtime-test-thread"}},
    )
    assert "Ball Bearing 6205 (BRG-6205) costs INR 85 with stock 12." == result["messages"][-1].content


def test_runtime_supports_injected_model_and_checkpointer() -> None:
    """Passing model and checkpointer into create_stock_runtime() reuses both without API."""
    mock_model = MockGroqModel()
    custom_saver = MemorySaver()
    graph = create_stock_runtime(model=mock_model, checkpointer=custom_saver)

    assert isinstance(graph, CompiledStateGraph)
    assert graph.checkpointer is custom_saver
    assert [t.name for t in mock_model.bound_tools] == [t.name for t in STOCK_TOOLS]


def test_runtime_handles_configuration_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing Groq configuration raises GroqConfigurationError before graph creation."""
    monkeypatch.setattr(llm_module, "ENV_PATH", tmp_path / ".env")
    for var in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_TEMPERATURE"):
        monkeypatch.delenv(var, raising=False)

    graph_called = False

    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal graph_called
        graph_called = True
        raise AssertionError("create_stock_graph must not be called on config error")

    monkeypatch.setattr(runtime_module, "create_stock_graph", fail_if_called)

    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY"):
        create_stock_runtime()

    assert graph_called is False

"""Offline tests for domain-scope restrictions, tool-skipping, Hinglish, and follow-ups."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import agent.llm as llm_module
import agent.runtime as agent_runtime
from agent.graph import OUT_OF_SCOPE_RESPONSE, SYSTEM_PROMPT, create_stock_graph
from agent.llm import create_groq_model
from agent.runtime import create_stock_runtime
from agent.service import chat
from agent.tools import check_availability, get_product, list_low_stock

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class ScopeAwareFakeModel:
    """Offline model simulating domain-restricted tool calling guided by SYSTEM_PROMPT."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []
        self.seen_system_prompts: list[str] = []

    def bind_tools(self, tools: Sequence[Any]) -> ScopeAwareFakeModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        assert isinstance(messages[0], SystemMessage)
        sys_text = str(messages[0].content)
        self.seen_system_prompts.append(sys_text)
        assert "ONLY answer questions related to hardware shop products and inventory" in sys_text
        assert "do NOT call any inventory tools" in sys_text

        last = messages[-1]
        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            latest_user = next(
                (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            ).lower()
            if "low_stock_count" in payload:
                skus = ", ".join(item["sku"] for item in payload["products"])
                return AIMessage(
                    content=f"There are {payload['low_stock_count']} low-stock products: {skus}."
                )
            if "available_stock" in payload:
                return AIMessage(
                    content=(
                        f"{payload['name']} ({payload['sku']}) has {payload['available_stock']} units in stock; "
                        f"requested {payload['requested_qty']} -> available={payload['available']}."
                    )
                )
            if "kitna" in latest_user or "bhav" in latest_user:
                return AIMessage(
                    content=(
                        f"{payload['name']} ({payload['sku']}) ka price ₹{payload['price_inr']} hai "
                        f"aur stock {payload['stock_qty']} units available hai."
                    )
                )
            if "price" in latest_user:
                return AIMessage(
                    content=f"The price of {payload['name']} ({payload['sku']}) is ₹{payload['price_inr']}."
                )
            return AIMessage(
                content=(
                    f"{payload['name']} ({payload['sku']}) currently has {payload['stock_qty']} units in stock "
                    f"(reorder level: {payload['reorder_level']})."
                )
            )

        assert isinstance(last, HumanMessage)
        text = last.content.lower()

        # Clearly out-of-scope prompts must not call tools
        if any(
            phrase in text
            for phrase in ("poem", "joke", "capital of france", "python code")
        ):
            return AIMessage(content=OUT_OF_SCOPE_RESPONSE)

        if "brg-6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_scope_sku",
                        "type": "tool_call",
                    }
                ],
            )

        if "ball bearing 6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_scope_name",
                        "type": "tool_call",
                    }
                ],
            )

        if "reorder level" in text or "below reorder" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_scope_low",
                        "type": "tool_call",
                    }
                ],
            )

        if "v-belt a42" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_scope_avail",
                        "type": "tool_call",
                    }
                ],
            )

        # Contextual follow-up without repeating SKU/name
        if "how much stock" in text:
            prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            if prior_tools:
                product = prior_tools[-1]
                return AIMessage(
                    content=f"We currently have {product['stock_qty']} units of {product['name']} ({product['sku']}) in stock."
                )

        return AIMessage(content=OUT_OF_SCOPE_RESPONSE)


def test_system_prompt_is_injected_dynamically_and_not_saved_in_state() -> None:
    """agent_node injects SystemMessage once per call without polluting MemorySaver history."""
    model = ScopeAwareFakeModel()
    graph = create_stock_runtime(model=model)

    reply = chat("Write me a poem.", thread_id="sys-check", graph=graph)
    assert reply == OUT_OF_SCOPE_RESPONSE
    assert len(model.seen_system_prompts) == 1
    assert model.seen_system_prompts[0] == SYSTEM_PROMPT

    saved_messages = graph.get_state({"configurable": {"thread_id": "sys-check"}}).values["messages"]
    assert [type(m) for m in saved_messages] == [HumanMessage, AIMessage]


@pytest.mark.parametrize(
    "unrelated_prompt",
    [
        "Write me a poem.",
        "Tell me a joke.",
        "What is the capital of France?",
        "Write Python code for me.",
    ],
)
def test_out_of_scope_queries_politely_declined_without_tools(
    unrelated_prompt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-scope queries return polite refusal and never execute inventory tools."""
    tool_invocations = 0

    original_get_func = get_product.func
    original_low_func = list_low_stock.func
    original_avail_func = check_availability.func

    def spy_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal tool_invocations
        tool_invocations += 1
        return original_get_func(*args, **kwargs)

    def spy_low(*args: Any, **kwargs: Any) -> Any:
        nonlocal tool_invocations
        tool_invocations += 1
        return original_low_func(*args, **kwargs)

    def spy_avail(*args: Any, **kwargs: Any) -> Any:
        nonlocal tool_invocations
        tool_invocations += 1
        return original_avail_func(*args, **kwargs)

    monkeypatch.setattr(get_product, "func", spy_get)
    monkeypatch.setattr(list_low_stock, "func", spy_low)
    monkeypatch.setattr(check_availability, "func", spy_avail)

    graph = create_stock_runtime(model=ScopeAwareFakeModel())
    trace = [
        node
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=unrelated_prompt)]},
            config={"configurable": {"thread_id": "oos-trace"}},
            stream_mode="updates",
        )
        for node in chunk.keys()
    ]
    assert trace == ["agent"]
    assert tool_invocations == 0

    reply = chat(unrelated_prompt, thread_id="oos-chat", graph=graph)
    assert reply == OUT_OF_SCOPE_RESPONSE
    assert tool_invocations == 0
    saved = graph.get_state({"configurable": {"thread_id": "oos-chat"}}).values["messages"]
    assert not any(isinstance(m, ToolMessage) for m in saved)


def test_in_scope_inventory_and_hinglish_queries_work() -> None:
    """In-scope price, stock, low-stock, availability, and Hinglish queries execute tools cleanly."""
    graph = create_stock_runtime(model=ScopeAwareFakeModel())

    price_reply = chat("What is the price of BRG-6205?", thread_id="in-1", graph=graph)
    assert "Ball Bearing 6205 (BRG-6205)" in price_reply
    assert "₹85" in price_reply

    stock_reply = chat("What is the stock of Ball Bearing 6205?", thread_id="in-2", graph=graph)
    assert "12 units" in stock_reply

    low_reply = chat("Which items are below reorder level?", thread_id="in-3", graph=graph)
    assert low_reply.startswith("Here are the items currently below their reorder levels:")
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in low_reply
    assert "BRG-6205" in low_reply

    avail_reply = chat("Is V-Belt A42 available in quantity 20?", thread_id="in-4", graph=graph)
    assert "38 units" in avail_reply
    assert "available=True" in avail_reply

    hinglish_reply = chat("BRG-6205 ka price aur stock kitna hai?", thread_id="in-5", graph=graph)
    assert "₹85" in hinglish_reply
    assert "12 units" in hinglish_reply


def test_contextual_followup_preserved_even_after_out_of_scope_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contextual follow-up resolves BRG-6205 from MemorySaver across out-of-scope turns and UI."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=ScopeAwareFakeModel()),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.chat_input[0].set_value("What is the stock of BRG-6205?").run()
    at.chat_input[0].set_value("Write me a poem.").run()
    at.chat_input[0].set_value("And how much stock do we have?").run()

    assert not at.exception
    assert not at.error
    replies = [m["content"] for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert "12 units in stock" in replies[0]
    assert replies[1] == OUT_OF_SCOPE_RESPONSE
    assert "12 units of Ball Bearing 6205 (BRG-6205)" in replies[2]


def test_existing_groq_model_configuration_supports_openai_gpt_oss_120b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured GROQ_MODEL (e.g. openai/gpt-oss-120b) is passed cleanly to ChatGroq."""
    monkeypatch.setattr(llm_module, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.2")

    model = create_groq_model()
    assert model.model_name == "openai/gpt-oss-120b"
    assert model.temperature == 0.2

    graph = create_stock_graph(model)
    assert graph is not None

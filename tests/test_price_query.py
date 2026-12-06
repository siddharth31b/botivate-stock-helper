"""Regression tests for BRG-6205 price queries, multi-turn UI flows, and error handling."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import agent.llm as llm_module
import agent.runtime as agent_runtime
from agent.llm import create_groq_model
from agent.runtime import create_stock_runtime
from agent.service import ChatServiceError, chat

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class PriceAndInventoryFakeModel:
    """Offline tool-calling model mimicking ChatGroq responses."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: Sequence[Any]) -> PriceAndInventoryFakeModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            first_user = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            ).lower()

            if "low_stock_count" in payload:
                text = f"There are {payload['low_stock_count']} low-stock products."
            elif "available_stock" in payload:
                text = (
                    f"{payload['name']} ({payload['sku']}) has {payload['available_stock']} in stock "
                    f"(requested {payload['requested_qty']} -> available={payload['available']})."
                )
            elif "price" in first_user:
                text = f"The price of {payload['name']} ({payload['sku']}) is ₹{payload['price_inr']}."
            elif "stock" in first_user:
                text = f"The current stock of {payload['name']} ({payload['sku']}) is {payload['stock_qty']} units."
            else:
                text = (
                    f"{payload['name']} ({payload['sku']}): ₹{payload['price_inr']}, "
                    f"stock={payload['stock_qty']}, reorder_level={payload['reorder_level']}."
                )

            # Return clean string content as ChatGroq produces
            return AIMessage(content=text)

        assert isinstance(last, HumanMessage)
        text = last.content.lower()

        if "brg-6205" in text:
            return AIMessage(
                content=[],
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_brg_sku",
                        "type": "tool_call",
                    }
                ],
            )
        if "ball bearing 6205" in text:
            return AIMessage(
                content=[],
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_brg_name",
                        "type": "tool_call",
                    }
                ],
            )
        if "reorder level" in text or "stock of it" in text:
            prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            product = prior_tools[-1]
            if "reorder level" in text:
                reply = (
                    f"Yes, {product['name']} has stock {product['stock_qty']}, which is below "
                    f"its reorder level of {product['reorder_level']}."
                )
            else:
                reply = f"The current stock of {product['name']} ({product['sku']}) is {product['stock_qty']} units."
            return AIMessage(content=reply)

        if "low-stock" in text or "restocking" in text:
            return AIMessage(
                content=[],
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_stock",
                        "type": "tool_call",
                    }
                ],
            )
        if "v-belt" in text:
            return AIMessage(
                content=[],
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_vbelt",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Ask about inventory products.")


def test_1_price_of_brg_6205_service_and_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    """Case 1: 'What is the price of BRG-6205?' returns ₹85 via service and Streamlit UI."""
    graph = create_stock_runtime(model=PriceAndInventoryFakeModel())
    reply = chat("What is the price of BRG-6205?", thread_id="price-sku", graph=graph)
    assert "Ball Bearing 6205 (BRG-6205)" in reply
    assert "₹85" in reply

    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=PriceAndInventoryFakeModel()),
    )
    at = AppTest.from_file(APP_PATH)
    at.run()
    at.chat_input[0].set_value("What is the price of BRG-6205?").run()

    assert not at.exception
    assert not at.error
    assert at.session_state["messages"][-1]["content"] == "The price of Ball Bearing 6205 (BRG-6205) is ₹85."


def test_2_price_of_ball_bearing_6205() -> None:
    """Case 2: 'What is the price of Ball Bearing 6205?' returns ₹85."""
    graph = create_stock_runtime(model=PriceAndInventoryFakeModel())
    reply = chat("What is the price of Ball Bearing 6205?", thread_id="price-name", graph=graph)
    assert reply == "The price of Ball Bearing 6205 (BRG-6205) is ₹85."


def test_3_stock_of_brg_6205() -> None:
    """Case 3: 'What is the stock of BRG-6205?' returns 12 units."""
    graph = create_stock_runtime(model=PriceAndInventoryFakeModel())
    reply = chat("What is the stock of BRG-6205?", thread_id="stock-sku", graph=graph)
    assert "12 units" in reply


def test_4_and_5_price_stock_and_followup_same_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cases 4 & 5: Price, stock, and reorder follow-up share memory in Streamlit UI."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=PriceAndInventoryFakeModel()),
    )
    at = AppTest.from_file(APP_PATH)
    at.run()
    thread_id = at.session_state["thread_id"]

    at.chat_input[0].set_value("What is the price of BRG-6205?").run()
    at.chat_input[0].set_value("What is the stock of it?").run()
    at.chat_input[0].set_value("Is it below the reorder level?").run()

    assert not at.exception
    assert not at.error
    assert at.session_state["thread_id"] == thread_id

    assistant_msgs = [m["content"] for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert assistant_msgs == [
        "The price of Ball Bearing 6205 (BRG-6205) is ₹85.",
        "The current stock of Ball Bearing 6205 (BRG-6205) is 12 units.",
        "Yes, Ball Bearing 6205 has stock 12, which is below its reorder level of 50.",
    ]


def test_6_all_three_tools_in_streamlit_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    """Case 6: get_product, list_low_stock, and check_availability all work via AppTest."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=PriceAndInventoryFakeModel()),
    )
    at = AppTest.from_file(APP_PATH)
    at.run()

    at.chat_input[0].set_value("What is the price of BRG-6205?").run()
    at.chat_input[0].set_value("Show me all low-stock products.").run()
    at.chat_input[0].set_value("Is V-Belt A42 available in quantity 20?").run()

    assert not at.exception
    assert not at.error
    replies = [m["content"] for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert "₹85" in replies[0]
    assert replies[1].startswith("Here are the items currently below their reorder levels:")
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in replies[1]
    assert "38 in stock" in replies[2]
    assert "available=True" in replies[2]


def test_7_rate_limit_and_error_diagnostics_without_secret_leak(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Case 7: Rate limits log redacted diagnostics and show clear safe UI errors."""
    secret_key = "gsk_TestSecretRateLimit999"
    monkeypatch.setenv("GROQ_API_KEY", secret_key)

    class GroqRateLimitError(RuntimeError):
        pass

    class QuotaExceededModel:
        def bind_tools(self, _tools: Sequence[Any]) -> QuotaExceededModel:
            return self

        def invoke(self, _msgs: list[BaseMessage]) -> AIMessage:
            raise GroqRateLimitError(
                f"429 rate_limit_exceeded for key={secret_key}: limit reached"
            )

    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=QuotaExceededModel()),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()
    with caplog.at_level(logging.ERROR):
        at.chat_input[0].set_value("What is the price of BRG-6205?").run()

    assert not at.exception
    assert len(at.error) == 1
    ui_error = at.error[0].value
    assert "rate limit or quota" in ui_error.lower()
    assert secret_key not in ui_error
    assert "Traceback" not in ui_error
    # Failed turn is not left dangling in displayed chat history
    assert at.session_state["messages"] == []

    # Terminal logs record diagnostic reason without exposing API key
    assert "rate_limit" in caplog.text
    assert "429 rate_limit_exceeded" in caplog.text
    assert secret_key not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_llm_sets_bounded_max_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """create_groq_model sets bounded max_retries so rate-limit errors fail fast."""
    monkeypatch.setattr(llm_module, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_retry_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    captured: dict[str, Any] = {}

    class StubModel:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "ChatGroq", StubModel)
    create_groq_model()
    assert captured["max_retries"] == llm_module.DEFAULT_MAX_RETRIES
    assert captured["max_retries"] <= 2


def test_empty_response_raises_categorized_error() -> None:
    """Empty AIMessage responses produce ChatServiceError(error_code='empty_response')."""

    class EmptyModel:
        def bind_tools(self, _tools: Sequence[Any]) -> EmptyModel:
            return self

        def invoke(self, _msgs: list[BaseMessage]) -> AIMessage:
            return AIMessage(content=[], response_metadata={"finish_reason": "SAFETY"})

    graph = create_stock_runtime(model=EmptyModel())
    with pytest.raises(ChatServiceError) as exc_info:
        chat("What is the price of BRG-6205?", thread_id="empty-resp", graph=graph)

    assert exc_info.value.error_code == "empty_response"

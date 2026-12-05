"""Offline unit and AppTest UI integration tests for app.py (no Groq API calls)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import agent.runtime as agent_runtime
import agent.service as agent_service
import app as app_module
from agent.llm import GroqConfigurationError
from agent.runtime import create_stock_runtime
from agent.service import ChatServiceError, ChatTurnResult

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class OfflineInventoryModel:
    """Offline fake tool-calling model verifying real tools + MemorySaver via Streamlit."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: Sequence[Any]) -> OfflineInventoryModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            if "low_stock_count" in payload:
                return AIMessage(
                    content=f"There are {payload['low_stock_count']} low-stock products."
                )
            if "available_stock" in payload:
                return AIMessage(
                    content=(
                        f"{payload['name']} available stock is {payload['available_stock']}; "
                        f"requested {payload['requested_qty']} -> available={payload['available']}."
                    )
                )
            return AIMessage(
                content=(
                    f"{payload['name']} ({payload['sku']}) has stock {payload['stock_qty']} "
                    f"at INR {payload['price_inr']}."
                )
            )

        assert isinstance(last, HumanMessage)
        text = last.content.lower()
        if "ball bearing 6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_ui_1",
                        "type": "tool_call",
                    }
                ],
            )
        if "reorder level" in text:
            prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            item = prior_tools[-1]
            return AIMessage(
                content=(
                    f"Yes, {item['name']} has stock {item['stock_qty']}, which is below "
                    f"its reorder level of {item['reorder_level']}."
                )
            )
        if "v-belt" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_ui_2",
                        "type": "tool_call",
                    }
                ],
            )
        if "low-stock" in text or "restocking" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_ui_3",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Ask me about inventory.")


def test_app_imports_and_state_helpers_work() -> None:
    """app.py imports cleanly and session state helpers manage UUID thread IDs properly."""
    assert app_module.APP_TITLE == "Botivate Stock Helper"
    assert app_module.APP_SUBTITLE == "AI-powered Inventory Management Assistant"

    state: dict[str, Any] = {}
    app_module.init_session_state(state)
    first_id = state["thread_id"]
    assert uuid.UUID(first_id).version == 4
    assert state["messages"] == []

    state["messages"].append({"role": "user", "content": "Hi"})
    app_module.init_session_state(state)
    assert state["thread_id"] == first_id
    assert len(state["messages"]) == 1

    second_id = app_module.reset_conversation(state)
    assert uuid.UUID(second_id).version == 4
    assert second_id != first_id
    assert state["messages"] == []


def test_app_initial_render_branding_sidebar_and_empty_state() -> None:
    """Initial Streamlit render shows core UI while omitting sidebar Example Questions and MemorySaver info."""
    at = AppTest.from_file(APP_PATH)
    at.run()

    assert not at.exception
    assert any(t.value == "Botivate Stock Helper" for t in at.title)
    assert any(c.value == "AI-powered Inventory Management Assistant" for c in at.caption)
    assert any("Welcome to **Botivate Stock Helper**" in m.value for m in at.markdown)
    assert len(at.chat_input) == 1

    # Core sidebar branding, New Chat, capabilities, and active thread remain present
    assert [b.label for b in at.sidebar.button] == ["New Chat"]
    sidebar_subheaders = [s.value for s in at.sidebar.subheader]
    assert "What I Can Help With" in sidebar_subheaders
    assert any("Active thread:" in c.value for c in at.sidebar.caption)

    # Removed sections must not appear anywhere (and leave only clean separators)
    assert "Example Questions" not in sidebar_subheaders
    assert len(at.sidebar.info) == 0
    assert len(at.info) == 0
    assert not any("MemorySaver" in str(getattr(el, "value", "") or "") for el in at.sidebar)
    assert not any(
        "Conversation memory is maintained" in str(getattr(el, "value", "") or "")
        for el in at.sidebar
    )
    assert len(at.sidebar.divider) == 2


def test_app_chat_calls_service_with_stable_thread_id_and_new_chat_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting prompts reuses thread_id and graph; New Chat clears history and rotates thread_id."""
    recorded_calls: list[tuple[str, str, Any]] = []
    runtime_inits = 0
    fake_graph = object()

    def fake_create_runtime() -> Any:
        nonlocal runtime_inits
        runtime_inits += 1
        return fake_graph

    def fake_chat(message: str, thread_id: str, graph: Any = None) -> str:
        recorded_calls.append((message, thread_id, graph))
        return f"Mock reply for: {message}"

    monkeypatch.setattr(agent_runtime, "create_stock_runtime", fake_create_runtime)
    monkeypatch.setattr(agent_service, "chat", fake_chat)

    at = AppTest.from_file(APP_PATH)
    at.run()
    initial_thread_id = at.session_state["thread_id"]
    assert uuid.UUID(initial_thread_id).version == 4

    at.chat_input[0].set_value("What is the stock of Ball Bearing 6205?").run()
    at.chat_input[0].set_value("Is it below the reorder level?").run()

    assert not at.exception
    assert runtime_inits == 1  # Graph + MemorySaver cached across turns
    assert len(recorded_calls) == 2
    assert recorded_calls[0] == (
        "What is the stock of Ball Bearing 6205?",
        initial_thread_id,
        fake_graph,
    )
    assert recorded_calls[1] == (
        "Is it below the reorder level?",
        initial_thread_id,
        fake_graph,
    )
    assert at.session_state["thread_id"] == initial_thread_id
    assert [m["role"] for m in at.session_state["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    # Click New Chat in sidebar
    new_chat_btn = next(b for b in at.sidebar.button if b.label == "New Chat")
    new_chat_btn.click().run()

    new_thread_id = at.session_state["thread_id"]
    assert uuid.UUID(new_thread_id).version == 4
    assert new_thread_id != initial_thread_id
    assert at.session_state["messages"] == []

    # Next message uses the new thread ID while reusing the same cached runtime
    at.chat_input[0].set_value("Show me all low-stock products.").run()
    assert runtime_inits == 1
    assert recorded_calls[2] == ("Show me all low-stock products.", new_thread_id, fake_graph)


def test_app_contextual_followup_with_real_memory_and_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AppTest verifies real StateGraph + MemorySaver + inventory tools across follow-up turns."""
    offline_model = OfflineInventoryModel()
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=offline_model),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.chat_input[0].set_value("What is the stock of Ball Bearing 6205?").run()
    at.chat_input[0].set_value("Is it below the reorder level?").run()

    assert not at.exception
    history = at.session_state["messages"]
    assert len(history) == 4
    assert "Ball Bearing 6205 (BRG-6205) has stock 12 at INR 85." == history[1]["content"]
    assert (
        "Yes, Ball Bearing 6205 has stock 12, which is below its reorder level of 50."
        == history[3]["content"]
    )


def test_app_example_button_triggers_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clicking an empty-state starter button triggers chat while sidebar stays free of examples."""
    seen: list[str] = []
    monkeypatch.setattr(agent_runtime, "create_stock_runtime", lambda: object())
    monkeypatch.setattr(
        agent_service,
        "chat",
        lambda msg, thread_id, graph=None: seen.append(msg) or f"Reply: {msg}",
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    assert [b.label for b in at.sidebar.button] == ["New Chat"]
    example_btn = next(
        b for b in at.main.button if b.label == "Is V-Belt A42 available in quantity 20?"
    )
    example_btn.click().run()

    assert not at.exception
    assert seen == ["Is V-Belt A42 available in quantity 20?"]
    assert len(at.session_state["messages"]) == 2
    assert len(at.sidebar.info) == 0


def test_app_handles_errors_safely_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Errors during runtime setup or chat never expose API keys, env vars, or tracebacks."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: (_ for _ in ()).throw(
            GroqConfigurationError("Missing GROQ_API_KEY=gsk_SecretLeak999")
        ),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()
    at.chat_input[0].set_value("Check stock").run()

    assert not at.exception
    assert len(at.error) == 1
    displayed_err = at.error[0].value
    assert "gsk_SecretLeak999" not in displayed_err
    assert "GROQ_API_KEY" not in displayed_err
    assert "Traceback" not in displayed_err

    # Also test ChatServiceError masking
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(agent_runtime, "create_stock_runtime", lambda: object())
    monkeypatch.setattr(
        agent_service,
        "chat",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            ChatServiceError("Traceback (most recent call last): secret=XYZ123")
        ),
    )

    at2 = AppTest.from_file(APP_PATH)
    at2.run()
    at2.chat_input[0].set_value("Check stock").run()

    assert not at2.exception
    assert len(at2.error) == 1
    assert "XYZ123" not in at2.error[0].value
    assert "Traceback" not in at2.error[0].value


def test_app_failed_turn_keeps_ui_and_memory_consistent_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After an API failure mid-conversation, UI and MemorySaver remain consistent on follow-up."""

    class FailOnceOnTurn2Model(OfflineInventoryModel):
        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if isinstance(last, HumanMessage) and "fail now" in last.content.lower():
                raise RuntimeError("429 rate_limit_exceeded")
            if isinstance(last, HumanMessage) and "reorder level" in last.content.lower():
                human_texts = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
                assert all("fail now" not in t.lower() for t in human_texts)
            return super().invoke(messages)

    model = FailOnceOnTurn2Model()
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=model),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()
    thread_id = at.session_state["thread_id"]

    at.chat_input[0].set_value("What is the stock of Ball Bearing 6205?").run()
    at.chat_input[0].set_value("Fail now").run()
    assert len(at.error) == 1
    assert len(at.session_state["messages"]) == 2

    at.chat_input[0].set_value("Is it below the reorder level?").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["thread_id"] == thread_id
    assert [m["role"] for m in at.session_state["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "below its reorder level of 50" in at.session_state["messages"][-1]["content"]


def test_app_chat_keeps_stable_element_positions_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting Turn 1..3 clears empty state immediately and keeps prior history indices fixed."""
    monkeypatch.setattr(agent_runtime, "create_stock_runtime", lambda: object())
    monkeypatch.setattr(
        agent_service,
        "chat",
        lambda msg, thread_id, graph=None: f"Reply: {msg}",
    )

    at = AppTest.from_file(APP_PATH)
    at.run()
    assert any(app_module.WELCOME_MESSAGE in m.value for m in at.markdown)
    assert any(b.label == app_module.EXAMPLE_QUESTIONS[0] for b in at.main.button)

    def _chat_texts(app_run: AppTest) -> list[str]:
        return [
            m.value
            for m in app_run.main.markdown
            if "<style>" not in m.value
        ]

    # Turn 1 via chat_input must immediately remove empty state so Turn 2 never shifts history
    at.chat_input[0].set_value("Turn 1 question").run()
    assert not at.exception
    assert not any(app_module.WELCOME_MESSAGE in m.value for m in at.markdown)
    assert _chat_texts(at) == ["Turn 1 question", "Reply: Turn 1 question"]
    flat_t1 = list(at.main)
    turn1_first_msg_idx = next(i for i, el in enumerate(flat_t1) if getattr(el, "value", None) == "Turn 1 question")
    turn1_first_reply_idx = next(i for i, el in enumerate(flat_t1) if getattr(el, "value", None) == "Reply: Turn 1 question")
    top_count_t1 = len(at.main.children)

    # Turn 2 and Turn 3 preserve exact element positions for all previous turns
    at.chat_input[0].set_value("Turn 2 question").run()
    assert _chat_texts(at) == [
        "Turn 1 question",
        "Reply: Turn 1 question",
        "Turn 2 question",
        "Reply: Turn 2 question",
    ]
    flat_t2 = list(at.main)
    assert len(at.main.children) == top_count_t1
    assert getattr(flat_t2[turn1_first_msg_idx], "value", None) == "Turn 1 question"
    assert getattr(flat_t2[turn1_first_reply_idx], "value", None) == "Reply: Turn 1 question"

    at.chat_input[0].set_value("Turn 3 question").run()
    assert _chat_texts(at) == [
        "Turn 1 question",
        "Reply: Turn 1 question",
        "Turn 2 question",
        "Reply: Turn 2 question",
        "Turn 3 question",
        "Reply: Turn 3 question",
    ]
    flat_t3 = list(at.main)
    assert len(at.main.children) == top_count_t1
    assert getattr(flat_t3[turn1_first_msg_idx], "value", None) == "Turn 1 question"
    assert getattr(flat_t3[turn1_first_reply_idx], "value", None) == "Reply: Turn 1 question"
    assert not any("Checking inventory..." in m.value for m in at.main.markdown)


def test_process_prompt_replaces_loading_indicator_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_process_prompt renders loading feedback at t=0 and replaces that same slot in-place."""
    events: list[str] = []

    class DummyContext:
        def __enter__(self) -> DummyContext:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class SpySlot:
        def markdown(self, body: str, **_kwargs: Any) -> None:
            events.append(f"slot.markdown:{body}")

        def error(self, body: str) -> None:
            events.append(f"slot.error:{body}")

    slot = SpySlot()
    monkeypatch.setattr(app_module.st, "chat_message", lambda _role: DummyContext())
    monkeypatch.setattr(app_module.st, "markdown", lambda body, **_kw: events.append(f"st.markdown:{body}"))
    monkeypatch.setattr(app_module.st, "empty", lambda: slot)
    monkeypatch.setattr(
        app_module,
        "send_chat_turn",
        lambda prompt, _state: events.append(f"send:{prompt}")
        or (True, ChatTurnResult(reply="Stock is 12 units.", tools_used=())),
    )

    state: dict[str, Any] = {"thread_id": "ui-slot-test", "messages": [], "pending_prompt": None}
    app_module._process_prompt("Check BRG-6205", state)

    assert events[0] == "st.markdown:Check BRG-6205"
    assert "Checking inventory..." in events[1] and events[1].startswith("slot.markdown:")
    assert events[2] == "send:Check BRG-6205"
    assert events[3] == "slot.markdown:Stock is 12 units."
    assert len(state["messages"]) == 2

"""Unit and integration tests for MemorySaver persistence and chat service (no API calls)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

import agent.runtime as runtime_module
from agent.runtime import create_memory_saver, create_stock_runtime
from agent.service import ChatServiceError, chat, reset_default_graph


class ScriptedMemoryModel:
    """Offline tool-calling chat model that records exact message histories per call."""

    def __init__(self, responder: Callable[[list[BaseMessage]], AIMessage]) -> None:
        self._responder = responder
        self.bound_tools: list[Any] = []
        self.recorded_histories: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any]) -> ScriptedMemoryModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        snapshot = list(messages)
        self.recorded_histories.append(snapshot)
        return self._responder(snapshot)


@pytest.fixture(autouse=True)
def _clean_default_graph() -> Any:
    reset_default_graph()
    yield
    reset_default_graph()


def test_1_memory_saver_initialization() -> None:
    """TEST 1: MemorySaver checkpointer initializes and attaches to compiled runtime."""
    saver = create_memory_saver()
    assert isinstance(saver, MemorySaver)
    assert isinstance(saver, BaseCheckpointSaver)

    model = ScriptedMemoryModel(lambda _msgs: AIMessage(content="ok"))
    graph = create_stock_runtime(model=model)
    assert isinstance(graph.checkpointer, MemorySaver)


def test_2_same_thread_memory() -> None:
    """TEST 2: Second turn on the same thread_id receives prior conversation messages."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        turn_count = sum(1 for m in messages if isinstance(m, HumanMessage))
        return AIMessage(content=f"Reply #{turn_count} (seen {len(messages)} messages)")

    model = ScriptedMemoryModel(responder)
    graph = create_stock_runtime(model=model)

    reply1 = chat("First message", thread_id="thread-same", graph=graph)
    reply2 = chat("Second message", thread_id="thread-same", graph=graph)

    assert reply1 == "Reply #1 (seen 2 messages)"
    assert reply2 == "Reply #2 (seen 4 messages)"

    second_call_msgs = model.recorded_histories[1]
    assert [type(m) for m in second_call_msgs] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        HumanMessage,
    ]
    assert [m.content for m in second_call_msgs[1:]] == [
        "First message",
        "Reply #1 (seen 2 messages)",
        "Second message",
    ]


def test_3_thread_isolation() -> None:
    """TEST 3: Distinct thread_ids maintain completely isolated message histories."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last_user = messages[-1].content
        prior_users = [m.content for m in messages[:-1] if isinstance(m, HumanMessage)]
        return AIMessage(content=f"Current={last_user} | Prior={prior_users}")

    model = ScriptedMemoryModel(responder)
    graph = create_stock_runtime(model=model)

    a1 = chat("Thread A question 1", thread_id="thread-A", graph=graph)
    b1 = chat("Thread B question 1", thread_id="thread-B", graph=graph)
    a2 = chat("Thread A question 2", thread_id="thread-A", graph=graph)
    b2 = chat("Thread B question 2", thread_id="thread-B", graph=graph)

    assert a1 == "Current=Thread A question 1 | Prior=[]"
    assert b1 == "Current=Thread B question 1 | Prior=[]"
    assert a2 == "Current=Thread A question 2 | Prior=['Thread A question 1']"
    assert b2 == "Current=Thread B question 2 | Prior=['Thread B question 1']"


def test_4_contextual_followup_with_tool_history() -> None:
    """TEST 4: Follow-up question uses prior Turn 1 product & ToolMessage from MemorySaver."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage) and "Ball Bearing 6205" in last.content:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_brg_mem",
                        "type": "tool_call",
                    }
                ],
            )
        if isinstance(last, ToolMessage):
            data = json.loads(last.content)
            return AIMessage(content=f"Stock is {data['stock_qty']}.")
        if isinstance(last, HumanMessage) and "reorder level" in last.content.lower():
            # Resolve product strictly from earlier ToolMessage in MemorySaver history
            prev_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            assert len(prev_tools) == 1
            product = prev_tools[0]
            status = "below" if product["low_stock"] else "at or above"
            return AIMessage(
                content=(
                    f"Yes, {product['name']} ({product['sku']}) has stock {product['stock_qty']}, "
                    f"which is {status} its reorder level of {product['reorder_level']}."
                )
            )
        return AIMessage(content="Fallback")

    graph = create_stock_runtime(model=ScriptedMemoryModel(responder))

    r1 = chat("What is the stock of Ball Bearing 6205?", thread_id="ctx-1", graph=graph)
    r2 = chat("Is it below the reorder level?", thread_id="ctx-1", graph=graph)

    assert r1 == "Stock is 12."
    assert r2 == "Yes, Ball Bearing 6205 (BRG-6205) has stock 12, which is below its reorder level of 50."


def test_5_multiple_turns_history_growth() -> None:
    """TEST 5: Conversation history grows accurately across multiple turns."""
    model = ScriptedMemoryModel(
        lambda msgs: AIMessage(content=f"Turn {sum(isinstance(m, HumanMessage) for m in msgs)}")
    )
    graph = create_stock_runtime(model=model)

    for turn in range(1, 5):
        reply = chat(f"Message {turn}", thread_id="multi-turn", graph=graph)
        assert reply == f"Turn {turn}"

    assert [len(h) for h in model.recorded_histories] == [2, 4, 6, 8]
    snapshot = graph.get_state({"configurable": {"thread_id": "multi-turn"}})
    assert len(snapshot.values["messages"]) == 8


@pytest.mark.parametrize("bad_message", ["", "   ", "\n\t", None, 123])
def test_6_empty_or_invalid_message_validation(bad_message: Any) -> None:
    """TEST 6: Empty or non-string user message raises ValueError."""
    graph = create_stock_runtime(model=ScriptedMemoryModel(lambda _m: AIMessage(content="ok")))
    with pytest.raises(ValueError, match="message"):
        chat(bad_message, thread_id="t-1", graph=graph)


@pytest.mark.parametrize("bad_thread", ["", "   ", "\t", None, 456])
def test_7_empty_or_invalid_thread_id_validation(bad_thread: Any) -> None:
    """TEST 7: Empty or non-string thread_id raises ValueError."""
    graph = create_stock_runtime(model=ScriptedMemoryModel(lambda _m: AIMessage(content="ok")))
    with pytest.raises(ValueError, match="thread_id"):
        chat("Hello", thread_id=bad_thread, graph=graph)


def test_8_runtime_integration_reuses_default_memory_saver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TEST 8: Default chat() runtime initializes MemorySaver once and reuses it across turns."""
    init_calls = 0

    def responder(messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content=f"Count={len(messages)}")

    model = ScriptedMemoryModel(responder)

    def fake_create_groq_model() -> ScriptedMemoryModel:
        nonlocal init_calls
        init_calls += 1
        return model

    monkeypatch.setattr(runtime_module, "create_groq_model", fake_create_groq_model)

    r1 = chat("Hello 1", thread_id="default-thread")
    r2 = chat("Hello 2", thread_id="default-thread")

    assert init_calls == 1
    assert r1 == "Count=2"
    assert r2 == "Count=4"


def test_9_checkpoint_persistence_inspection() -> None:
    """TEST 9: Graph state and history can be inspected via LangGraph checkpoint APIs."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage) and "low stock" in last.content.lower():
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_ckpt",
                        "type": "tool_call",
                    }
                ],
            )
        if isinstance(last, ToolMessage):
            data = json.loads(last.content)
            return AIMessage(content=f"Low stock count: {data['low_stock_count']}")
        return AIMessage(content="Noted.")

    graph = create_stock_runtime(model=ScriptedMemoryModel(responder))
    config = {"configurable": {"thread_id": "ckpt-thread"}}

    reply = chat("Show low stock items", thread_id="ckpt-thread", graph=graph)
    assert reply.startswith("Here are the items currently below their reorder levels:")
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in reply

    snapshot = graph.get_state(config)
    persisted_msgs = snapshot.values["messages"]
    assert [type(m) for m in persisted_msgs] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert json.loads(persisted_msgs[2].content)["low_stock_count"] == 7

    history = list(graph.get_state_history(config))
    assert len(history) >= 2


def test_10_thread_isolation_with_real_inventory_tools() -> None:
    """TEST 10 & Sec 8: Multi-turn memory works across all 3 real tools with thread isolation."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            if "low_stock_count" in payload:
                skus = [p["sku"] for p in payload["products"]]
                return AIMessage(
                    content=f"Low stock count={payload['low_stock_count']}; includes BRG-6205={ 'BRG-6205' in skus }."
                )
            if "available_stock" in payload:
                return AIMessage(
                    content=(
                        f"{payload['name']}: requested={payload['requested_qty']}, "
                        f"stock={payload['available_stock']}, available={payload['available']}."
                    )
                )
            return AIMessage(
                content=(
                    f"{payload['name']} ({payload['sku']}): stock={payload['stock_qty']}, "
                    f"reorder_level={payload['reorder_level']}, low_stock={payload['low_stock']}."
                )
            )

        assert isinstance(last, HumanMessage)
        text = last.content.lower()

        if "check ball bearing 6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_a1",
                        "type": "tool_call",
                    }
                ],
            )
        if "list all low stock" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_a2",
                        "type": "tool_call",
                    }
                ],
            )
        if "is it low stock" in text:
            # Must read BRG-6205 context from Thread A history; Thread B never had BRG-6205
            tool_payloads = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            brg_items = [p for p in tool_payloads if p.get("sku") == "BRG-6205"]
            assert len(brg_items) == 1
            return AIMessage(content="Yes, Ball Bearing 6205 is below reorder level (12 < 50).")
        if "20 v-belt a42" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_b1",
                        "type": "tool_call",
                    }
                ],
            )
        if "what about 50" in text:
            # Resolve product name "V-Belt A42" from Thread B's earlier ToolMessage
            prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            assert len(prior_tools) == 1
            product_name = prior_tools[0]["name"]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": product_name, "qty": 50},
                        "id": "call_b2",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Unexpected prompt")

    graph = create_stock_runtime(model=ScriptedMemoryModel(responder))

    # Thread A uses get_product + list_low_stock + contextual follow-up
    a1 = chat("Check Ball Bearing 6205.", thread_id="thread-A", graph=graph)
    a2 = chat("List all low stock items.", thread_id="thread-A", graph=graph)
    a3 = chat("Is it low stock?", thread_id="thread-A", graph=graph)

    # Thread B uses check_availability + contextual quantity follow-up
    b1 = chat("Do we have 20 V-Belt A42?", thread_id="thread-B", graph=graph)
    b2 = chat("What about 50 of them?", thread_id="thread-B", graph=graph)

    assert "Ball Bearing 6205 (BRG-6205): stock=12, reorder_level=50, low_stock=True." == a1
    assert "| BRG-6205 | Ball Bearing 6205 | 12 | 50 |" in a2
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in a2
    assert "Yes, Ball Bearing 6205 is below reorder level (12 < 50)." == a3

    assert "V-Belt A42: requested=20, stock=38, available=True." == b1
    assert "V-Belt A42: requested=50, stock=38, available=False." == b2

    snap_a = graph.get_state({"configurable": {"thread_id": "thread-A"}}).values["messages"]
    snap_b = graph.get_state({"configurable": {"thread_id": "thread-B"}}).values["messages"]

    tools_a = [m.name for m in snap_a if isinstance(m, ToolMessage)]
    tools_b = [m.name for m in snap_b if isinstance(m, ToolMessage)]
    assert tools_a == ["get_product", "list_low_stock"]
    assert tools_b == ["check_availability", "check_availability"]
    assert all("V-Belt" not in str(m.content) for m in snap_a)
    assert all("BRG-6205" not in str(m.content) for m in snap_b)


def test_chat_service_redacts_api_key_on_graph_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unexpected graph failures raise ChatServiceError with any GROQ_API_KEY redacted."""
    secret = "gsk_SECRET_CHAT_ERR_KEY"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    class FailingModel:
        def bind_tools(self, _tools: Sequence[Any]) -> FailingModel:
            return self

        def invoke(self, _msgs: list[BaseMessage]) -> AIMessage:
            raise RuntimeError(f"Transport error using {secret}")

    graph = create_stock_runtime(model=FailingModel())
    with pytest.raises(ChatServiceError) as exc_info:
        chat("Test failure", thread_id="err-thread", graph=graph)

    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_failed_turn_rolls_back_without_erasing_prior_memory() -> None:
    """Failed API turn removes unanswered turn messages while keeping prior thread memory intact."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]

        if isinstance(last, HumanMessage) and "stock of brg-6205" in last.content.lower():
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_ok_1",
                        "type": "tool_call",
                    }
                ],
            )
        if isinstance(last, ToolMessage):
            data = json.loads(last.content)
            return AIMessage(content=f"Stock is {data['stock_qty']} units.")
        if isinstance(last, HumanMessage) and "fail please" in last.content.lower():
            raise RuntimeError("429 rate_limit_exceeded")
        if isinstance(last, HumanMessage) and "reorder level" in last.content.lower():
            # Failed turn's HumanMessage must NOT remain in history
            human_texts = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
            assert all("fail please" not in txt.lower() for txt in human_texts)
            prev_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            assert len(prev_tools) == 1
            product = prev_tools[0]
            return AIMessage(
                content=f"Yes, {product['name']} ({product['sku']}) is below reorder level {product['reorder_level']}."
            )
        return AIMessage(content="Unexpected")

    model = ScriptedMemoryModel(responder)
    graph = create_stock_runtime(model=model)
    thread_id = "rollback-thread"
    config = {"configurable": {"thread_id": thread_id}}

    r1 = chat("What is the stock of BRG-6205?", thread_id=thread_id, graph=graph)
    assert r1 == "Stock is 12 units."

    with pytest.raises(ChatServiceError) as exc_info:
        chat("Fail please", thread_id=thread_id, graph=graph)
    assert exc_info.value.error_code == "rate_limit"

    # Active thread state contains only Turn 1 messages and has no pending next node
    snap_after_fail = graph.get_state(config)
    assert [type(m) for m in snap_after_fail.values["messages"]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert snap_after_fail.next == ()

    # Subsequent follow-up retry works cleanly using Turn 1 memory
    r3 = chat("Is it below the reorder level?", thread_id=thread_id, graph=graph)
    assert r3 == "Yes, Ball Bearing 6205 (BRG-6205) is below reorder level 50."


def test_mid_tool_failure_rolls_back_partial_turn_messages() -> None:
    """Failure after ToolNode executes rolls back HumanMessage, AIMessage, and ToolMessage of that turn."""

    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage) and "turn 1" in last.content.lower():
            return AIMessage(content="Turn 1 ok.")
        if isinstance(last, HumanMessage) and "trigger mid fail" in last.content.lower():
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_mid_fail",
                        "type": "tool_call",
                    }
                ],
            )
        if isinstance(last, ToolMessage):
            raise RuntimeError("Upstream error after tool execution")
        return AIMessage(content=f"Recovered with {sum(isinstance(m, HumanMessage) for m in messages)} user turns")

    graph = create_stock_runtime(model=ScriptedMemoryModel(responder))
    config = {"configurable": {"thread_id": "mid-fail-thread"}}

    assert chat("Turn 1", thread_id="mid-fail-thread", graph=graph) == "Turn 1 ok."
    with pytest.raises(ChatServiceError):
        chat("Trigger mid fail", thread_id="mid-fail-thread", graph=graph)

    snap = graph.get_state(config)
    assert [(type(m), m.content) for m in snap.values["messages"]] == [
        (HumanMessage, "Turn 1"),
        (AIMessage, "Turn 1 ok."),
    ]
    assert chat("Retry", thread_id="mid-fail-thread", graph=graph) == "Recovered with 2 user turns"


def test_empty_response_on_first_turn_rolls_back_cleanly() -> None:
    """Empty model response on initial turn rolls back the unanswered HumanMessage."""
    attempts = 0

    def responder(_messages: list[BaseMessage]) -> AIMessage:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return AIMessage(content="")
        return AIMessage(content="Valid answer on retry.")

    graph = create_stock_runtime(model=ScriptedMemoryModel(responder))
    config = {"configurable": {"thread_id": "empty-first-turn"}}

    with pytest.raises(ChatServiceError) as exc_info:
        chat("First try", thread_id="empty-first-turn", graph=graph)
    assert exc_info.value.error_code == "empty_response"

    snap = graph.get_state(config)
    assert snap.values.get("messages", []) == []

    assert chat("Second try", thread_id="empty-first-turn", graph=graph) == "Valid answer on retry."


def test_snapshot_failure_logs_warning_without_exposing_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Snapshot errors emit a safe WARNING log without leaking secrets and never mask turn errors."""
    secret_key = "gsk_TestSnapshotSecret987"
    monkeypatch.setenv("GROQ_API_KEY", secret_key)

    class FailingModel:
        def bind_tools(self, _tools: Sequence[Any]) -> FailingModel:
            return self

        def invoke(self, _messages: list[BaseMessage]) -> AIMessage:
            raise RuntimeError(f"503 upstream failure for {secret_key}")

    real_graph = create_stock_runtime(model=FailingModel())

    class BrokenSnapshotGraph:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.checkpointer = inner.checkpointer

        def get_state(self, _config: dict[str, Any]) -> Any:
            raise OSError(f"State backend error using {secret_key}")

        def update_state(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.update_state(*args, **kwargs)

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.invoke(*args, **kwargs)

    proxy_graph = BrokenSnapshotGraph(real_graph)

    with caplog.at_level(logging.WARNING, logger="agent.service"):
        with pytest.raises(ChatServiceError) as exc_info:
            chat("What is the price of BRG-6205?", thread_id="snap-warn-thread", graph=proxy_graph)

    assert exc_info.value.error_code == "server_error"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "snap-warn-thread" in warnings[0].message
    assert "OSError" in warnings[0].message
    assert secret_key not in caplog.text

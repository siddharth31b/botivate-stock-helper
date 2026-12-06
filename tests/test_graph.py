"""Unit tests for the custom LangGraph StateGraph in agent/graph.py."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, get_type_hints

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph

from agent.graph import (
    STOCK_TOOLS,
    create_stock_graph,
    extract_current_turn_messages,
    route_tools,
)
from agent.state import AgentState


class FakeToolCallingModel:
    """Deterministic fake chat model implementing bind_tools() and invoke() for tests."""

    def __init__(self, handler: Callable[[list[BaseMessage], int], AIMessage]) -> None:
        self._handler = handler
        self.bound_tools: list[Any] = []
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any]) -> FakeToolCallingModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        turn_index = len(self.calls)
        self.calls.append(list(messages))
        return self._handler(list(messages), turn_index)


def _last_tool_payloads(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Parse JSON payloads from the trailing contiguous block of ToolMessages."""
    trailing: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            break
        trailing.append(json.loads(msg.content))
    trailing.reverse()
    return trailing


def test_1_graph_construction_and_compilation() -> None:
    """TEST 1: Graph compiles cleanly, binds all 3 tools, and wires required nodes/edges."""
    model = FakeToolCallingModel(lambda _msgs, _idx: AIMessage(content="ok"))
    graph = create_stock_graph(model)

    assert isinstance(graph, CompiledStateGraph)
    assert graph.checkpointer is None
    assert [t.name for t in model.bound_tools] == [t.name for t in STOCK_TOOLS]

    drawable = graph.get_graph()
    assert set(drawable.nodes.keys()) == {START, "agent", "tools", END}

    edge_pairs = {(edge.source, edge.target, edge.conditional) for edge in drawable.edges}
    assert (START, "agent", False) in edge_pairs
    assert ("agent", "tools", True) in edge_pairs
    assert ("agent", END, True) in edge_pairs
    assert ("tools", "agent", False) in edge_pairs

    with pytest.raises(TypeError):
        create_stock_graph(object())


def test_1b_checkpointer_parameter_forwarded() -> None:
    """Optional checkpointer argument is passed through to compilation."""
    from langgraph.checkpoint.base import BaseCheckpointSaver

    class DummySaver(BaseCheckpointSaver):
        pass

    model = FakeToolCallingModel(lambda _msgs, _idx: AIMessage(content="ok"))
    saver = DummySaver()
    graph = create_stock_graph(model, checkpointer=saver)
    assert graph.checkpointer is saver


def test_2_normal_response_without_tool_calls() -> None:
    """TEST 2: Model response without tool calls terminates directly at END."""
    model = FakeToolCallingModel(
        lambda _msgs, _idx: AIMessage(content="Hello! Ask me about hardware stock levels.")
    )
    graph = create_stock_graph(model)

    visited_nodes: list[str] = []
    for update in graph.stream(
        {"messages": [HumanMessage(content="Hi")]},
        stream_mode="updates",
    ):
        visited_nodes.extend(update.keys())

    assert visited_nodes == ["agent"]
    assert len(model.calls) == 1

    final_state = graph.invoke({"messages": [HumanMessage(content="Hi")]})
    assert len(final_state["messages"]) == 2
    assert isinstance(final_state["messages"][0], HumanMessage)
    assert isinstance(final_state["messages"][1], AIMessage)
    assert "hardware stock" in final_state["messages"][1].content


def test_3_product_lookup_brg_6205() -> None:
    """TEST 3: Agent invokes real get_product('BRG-6205') via ToolNode and returns actual data."""

    def handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_brg_1",
                        "type": "tool_call",
                    }
                ],
            )
        payload = _last_tool_payloads(messages)[0]
        return AIMessage(
            content=(
                f"{payload['name']} ({payload['sku']}): "
                f"INR {payload['price_inr']}, stock={payload['stock_qty']}, "
                f"reorder_level={payload['reorder_level']}, low_stock={payload['low_stock']}."
            )
        )

    model = FakeToolCallingModel(handler)
    graph = create_stock_graph(model)

    result = graph.invoke({"messages": [HumanMessage(content="Details for BRG-6205?")]})
    messages = result["messages"]

    assert [type(m) for m in messages] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    tool_msg = messages[2]
    assert tool_msg.tool_call_id == "call_brg_1"
    tool_data = json.loads(tool_msg.content)
    assert tool_data["sku"] == "BRG-6205"
    assert tool_data["name"] == "Ball Bearing 6205"
    assert tool_data["price_inr"] == 85
    assert tool_data["stock_qty"] == 12
    assert tool_data["reorder_level"] == 50
    assert tool_data["low_stock"] is True

    final_text = messages[-1].content
    assert "Ball Bearing 6205" in final_text
    assert "BRG-6205" in final_text
    assert "85" in final_text
    assert "12" in final_text
    assert "50" in final_text


def test_4_low_stock_lookup() -> None:
    """TEST 4: Agent invokes real list_low_stock() and returns actual database results."""

    def handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_1",
                        "type": "tool_call",
                    }
                ],
            )
        payload = _last_tool_payloads(messages)[0]
        skus = ", ".join(item["sku"] for item in payload["products"])
        return AIMessage(
            content=f"Found {payload['low_stock_count']} low-stock products: {skus}."
        )

    model = FakeToolCallingModel(handler)
    graph = create_stock_graph(model)

    result = graph.invoke({"messages": [HumanMessage(content="Which items are low on stock?")]})
    tool_msg = result["messages"][2]
    assert isinstance(tool_msg, ToolMessage)
    tool_data = json.loads(tool_msg.content)
    assert tool_data["low_stock_count"] == 7
    assert "BRG-6205" in [item["sku"] for item in tool_data["products"]]
    assert result["messages"][-1].content.startswith(
        "Here are the items currently below their reorder levels:"
    )
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in result["messages"][-1].content
    assert "BRG-6205" in result["messages"][-1].content


def test_5_availability_lookup() -> None:
    """TEST 5: Agent invokes real check_availability('V-Belt A42', 20)."""

    def handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_vbelt_1",
                        "type": "tool_call",
                    }
                ],
            )
        payload = _last_tool_payloads(messages)[0]
        return AIMessage(
            content=(
                f"{payload['name']} ({payload['sku']}): requested {payload['requested_qty']}, "
                f"available stock={payload['available_stock']}, available={payload['available']}."
            )
        )

    model = FakeToolCallingModel(handler)
    graph = create_stock_graph(model)

    result = graph.invoke({"messages": [HumanMessage(content="Do we have 20 V-Belt A42?")]})
    tool_msg = result["messages"][2]
    assert isinstance(tool_msg, ToolMessage)
    tool_data = json.loads(tool_msg.content)
    assert tool_data["sku"] == "VBL-A42"
    assert tool_data["available_stock"] == 38
    assert tool_data["available"] is True
    assert "available stock=38" in result["messages"][-1].content
    assert "available=True" in result["messages"][-1].content


def test_6_multiple_parallel_and_sequential_tool_calls() -> None:
    """TEST 6: Graph executes both parallel tool calls in one turn and sequential multi-turn loops."""

    def parallel_handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_p1",
                        "type": "tool_call",
                    },
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_p2",
                        "type": "tool_call",
                    },
                ],
            )
        payloads = _last_tool_payloads(messages)
        return AIMessage(
            content=f"BRG stock={payloads[0]['stock_qty']}; V-Belt available={payloads[1]['available']}."
        )

    parallel_graph = create_stock_graph(FakeToolCallingModel(parallel_handler))
    parallel_res = parallel_graph.invoke({"messages": [HumanMessage(content="Check both items")]})
    assert [type(m) for m in parallel_res["messages"]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        ToolMessage,
        AIMessage,
    ]
    assert "BRG stock=12; V-Belt available=True." == parallel_res["messages"][-1].content

    def sequential_handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_s1",
                        "type": "tool_call",
                    }
                ],
            )
        if turn == 1:
            low_payload = _last_tool_payloads(messages)[0]
            second_sku = low_payload["products"][1]["sku"]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": second_sku},
                        "id": "call_s2",
                        "type": "tool_call",
                    }
                ],
            )
        prod_payload = _last_tool_payloads(messages)[0]
        return AIMessage(content=f"Checked {prod_payload['sku']} ({prod_payload['name']}).")

    seq_graph = create_stock_graph(FakeToolCallingModel(sequential_handler))
    seq_res = seq_graph.invoke({"messages": [HumanMessage(content="Inspect low stock details")]})
    assert [type(m) for m in seq_res["messages"]] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert "Checked BRG-6306 (Deep Groove Bearing 6306)." == seq_res["messages"][-1].content


def test_7_tool_execution_errors_controlled() -> None:
    """TEST 7: Unknown products and invalid tool arguments produce controlled ToolMessages."""

    def error_handler(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "XYZ-999"},
                        "id": "call_err_unknown",
                        "type": "tool_call",
                    },
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": -5},
                        "id": "call_err_neg",
                        "type": "tool_call",
                    },
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": "bad"},
                        "id": "call_err_type",
                        "type": "tool_call",
                    },
                ],
            )
        payloads = _last_tool_payloads(messages)
        return AIMessage(content=f"Handled {len(payloads)} tool error responses.")

    graph = create_stock_graph(FakeToolCallingModel(error_handler))
    result = graph.invoke({"messages": [HumanMessage(content="Run invalid lookups")]})

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3

    unknown_data = json.loads(tool_msgs[0].content)
    neg_data = json.loads(tool_msgs[1].content)
    type_data = json.loads(tool_msgs[2].content)

    assert unknown_data["status"] == "not_found"
    assert "not found" in unknown_data["error"].lower()
    assert neg_data["status"] == "error"
    assert "validation error" in neg_data["error"].lower()
    assert type_data["status"] == "error"
    assert "validation error" in type_data["error"].lower()
    assert result["messages"][-1].content == "Handled 3 tool error responses."


def test_8_conditional_routing_direct_and_end_to_end() -> None:
    """TEST 8: Conditional routing distinguishes tool calls vs final text in unit & graph runs."""
    state_empty: AgentState = {"messages": []}
    assert route_tools(state_empty) == END

    state_no_tools: AgentState = {"messages": [AIMessage(content="No tools needed.")]}
    assert route_tools(state_no_tools) == END

    state_with_tools: AgentState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_route_1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }
    assert route_tools(state_with_tools) == "tools"

    # End-to-end node execution trace without tool calls: agent -> END
    direct_graph = create_stock_graph(
        FakeToolCallingModel(lambda _msgs, _idx: AIMessage(content="Direct answer."))
    )
    direct_trace = [
        node
        for chunk in direct_graph.stream(
            {"messages": [HumanMessage(content="Direct question")]},
            stream_mode="updates",
        )
        for node in chunk.keys()
    ]
    assert direct_trace == ["agent"]

    # End-to-end node execution trace with tool call: agent -> tools -> agent -> END
    def tool_then_answer(_msgs: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_route_2",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Tool-assisted answer.")

    tool_graph = create_stock_graph(FakeToolCallingModel(tool_then_answer))
    tool_trace = [
        node
        for chunk in tool_graph.stream(
            {"messages": [HumanMessage(content="Tool question")]},
            stream_mode="updates",
        )
        for node in chunk.keys()
    ]
    assert tool_trace == ["agent", "tools", "agent"]


def test_extract_current_turn_messages_boundaries_and_state_typing() -> None:
    """Shared current-turn slicer handles empty, no-HumanMessage, and multi-turn boundaries."""
    assert extract_current_turn_messages([]) == []

    no_human = [
        AIMessage(content="", tool_calls=[{"name": "list_low_stock", "args": {}, "id": "c1", "type": "tool_call"}]),
        ToolMessage(content="{}", name="list_low_stock", tool_call_id="c1"),
    ]
    assert extract_current_turn_messages(no_human) == no_human

    multi_turn = [
        HumanMessage(content="Turn 1"),
        AIMessage(content="Reply 1"),
        HumanMessage(content="Turn 2"),
        AIMessage(content="", tool_calls=[{"name": "get_product", "args": {"sku_or_name": "BRG-6205"}, "id": "c2", "type": "tool_call"}]),
        ToolMessage(content='{"sku": "BRG-6205"}', name="get_product", tool_call_id="c2"),
        AIMessage(content="Reply 2"),
    ]
    assert extract_current_turn_messages(multi_turn) == multi_turn[3:]
    assert extract_current_turn_messages([HumanMessage(content="Only human")]) == []

    hints = get_type_hints(AgentState, include_extras=True)
    assert "messages" in hints
    assert AgentState.__required_keys__ == frozenset({"messages"})

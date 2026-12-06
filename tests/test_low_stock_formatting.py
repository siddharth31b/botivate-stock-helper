"""Regression tests for deterministic low-stock Markdown table formatting."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.graph import (
    _extract_verified_low_stock_products,
    _format_low_stock_table,
    _maybe_format_low_stock_response,
    create_stock_graph,
)
from agent.runtime import create_stock_runtime
from agent.service import chat_with_metadata
from agent.tools import list_low_stock


class FakeLowStockModel:
    """Minimal fake tool-calling chat model for deterministic low-stock tests."""

    def __init__(self, handler: Callable[[list[BaseMessage], int], AIMessage]) -> None:
        self._handler = handler
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any]) -> FakeLowStockModel:
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        turn_index = len(self.calls)
        self.calls.append(list(messages))
        return self._handler(list(messages), turn_index)


def _extract_table_data_rows(reply: str) -> list[str]:
    """Return rendered Markdown table data lines, skipping header and separator rows."""
    table_lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("|")]
    return table_lines[2:]


def test_elc_con20_corrupted_llm_table_is_replaced_with_verified_data() -> None:
    """Corrupted LLM cells (?????? / blank reorder) must be replaced from ToolMessage."""

    def handler(_messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_corrupt_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(
            content=(
                "Here are the 7 products currently below their reorder level:\n\n"
                "| SKU | Product Name | Stock Qty | Reorder Level |\n"
                "| :--- | :--- | ---: | ---: |\n"
                "| ELC-CON20 | Contactor Relay 20A 230V | ?????? |  |\n"
                "| BRG-6205 | Ball Bearing 6205 | 999 | 0 |"
            )
        )

    graph = create_stock_runtime(model=FakeLowStockModel(handler))
    result = chat_with_metadata(
        "Which items are below reorder level?",
        thread_id="low-stock-corrupt-elc",
        graph=graph,
    )

    assert result.tools_used == ("list_low_stock",)
    assert "??????" not in result.reply
    assert "999" not in result.reply
    assert result.reply.startswith("Here are the 7 products currently below their reorder level:")
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in result.reply


def test_all_seven_low_stock_products_match_list_low_stock_tool_output() -> None:
    """Every row in the low-stock table must match verified list_low_stock() JSON."""
    expected_payload = list_low_stock.invoke({})
    expected_products = expected_payload["products"]
    assert len(expected_products) == 7

    def handler(_messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_all_1",
                        "type": "tool_call",
                    }
                ],
            )
        # Simulate an incomplete, corrupted bullet draft from the LLM.
        return AIMessage(
            content=(
                "Low stock items:\n"
                "- ELC-CON20: ?????? (reorder blank)\n"
                "- BRG-6205: 99 units"
            )
        )

    graph = create_stock_runtime(model=FakeLowStockModel(handler))
    result = chat_with_metadata(
        "List all low stock products.",
        thread_id="low-stock-all-seven",
        graph=graph,
    )

    assert "| SKU | Product Name | Stock Qty | Reorder Level |" in result.reply
    data_rows = _extract_table_data_rows(result.reply)
    assert len(data_rows) == 7

    for item in expected_products:
        expected_row = (
            f"| {item['sku']} | {item['name']} | {item['stock_qty']} | {item['reorder_level']} |"
        )
        assert expected_row in data_rows


def test_old_turn_list_low_stock_tool_message_not_reused_on_followup() -> None:
    """Follow-up turns and non-final list_low_stock turns must not reuse old tables."""

    def handler(messages: list[BaseMessage], _turn: int) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            lowered = last.content.lower()
            if "below reorder level" in lowered:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "list_low_stock",
                            "args": {},
                            "id": "call_turn1_low",
                            "type": "tool_call",
                        }
                    ],
                )
            if "price of v-belt a42" in lowered:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_product",
                            "args": {"sku_or_name": "V-Belt A42"},
                            "id": "call_turn2_price",
                            "type": "tool_call",
                        }
                    ],
                )
            if "confirm without tool" in lowered:
                return AIMessage(content="Sure, let me know which SKU you want to inspect next.")
            if "inspect highest priority" in lowered:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "list_low_stock",
                            "args": {},
                            "id": "call_turn4_low",
                            "type": "tool_call",
                        }
                    ],
                )

        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            if last.name == "list_low_stock":
                human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
                latest_question = human_msgs[-1].content.lower()
                if "inspect highest priority" in latest_question:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_product",
                                "args": {"sku_or_name": "BRG-6306"},
                                "id": "call_turn4_get",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="Here are the 7 low-stock products:")
            if last.name == "get_product":
                return AIMessage(
                    content=(
                        f"{payload['name']} ({payload['sku']}): "
                        f"price_inr={payload['price_inr']}, stock={payload['stock_qty']}."
                    )
                )

        return AIMessage(content="Done.")

    graph = create_stock_runtime(model=FakeLowStockModel(handler))

    t1 = chat_with_metadata("Which items are below reorder level?", thread_id="no-reuse", graph=graph)
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in t1.reply

    t2 = chat_with_metadata("What is the price of V-Belt A42?", thread_id="no-reuse", graph=graph)
    assert t2.tools_used == ("get_product",)
    assert "ELC-CON20" not in t2.reply
    assert "| SKU | Product Name |" not in t2.reply

    t3 = chat_with_metadata("Confirm without tool.", thread_id="no-reuse", graph=graph)
    assert t3.tools_used == ()
    assert t3.reply == "Sure, let me know which SKU you want to inspect next."

    t4 = chat_with_metadata("Inspect highest priority low item.", thread_id="no-reuse", graph=graph)
    assert t4.tools_used == ("list_low_stock", "get_product")
    assert "| ELC-CON20 |" not in t4.reply
    assert "BRG-6306" in t4.reply


@pytest.mark.parametrize(
    ("user_prompt", "draft_reply", "expected_intro", "unexpected_fragment"),
    [
        (
            "Which items are below reorder level?",
            "Currently 7 inventory items need restocking:\n\n| SKU | Product Name | Stock Qty | Reorder Level |\n| ELC-CON20 | X | ?? | |",
            "Currently 7 inventory items need restocking:",
            "??",
        ),
        (
            "Kaunse items reorder level se kam hain?",
            "Abhi ye 7 items reorder level se kam stock mein hain:\n\n| ELC-CON20 | Contactor | ?????? | |",
            "Abhi ye 7 items reorder level se kam stock mein hain:",
            "??????",
        ),
        (
            "Which items are below reorder level?",
            "ELC-CON20 stock is 999 and reorder level is 0:\n\n| ELC-CON20 | Contactor | 999 | 0 |",
            "Here are the 7 products currently below their reorder level:",
            "999",
        ),
        (
            "Kaunse items reorder level se kam stock mein hain?",
            "ये 7 प्रोडक्ट्स कम हैं ??\n\n| ELC-CON20 | Contactor | ?????? | |",
            "Abhi ye 7 products reorder level se kam stock mein hain:",
            "प्रोडक्ट्स",
        ),
    ],
)
def test_english_and_hinglish_intros_preserved_or_safely_defaulted(
    user_prompt: str,
    draft_reply: str,
    expected_intro: str,
    unexpected_fragment: str,
) -> None:
    """Clean English/Roman Hinglish intros stay; corrupted/wrong/Devanagari intros fall back."""

    def handler(_messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_lang_low",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=draft_reply)

    graph = create_stock_graph(FakeLowStockModel(handler))
    result = graph.invoke({"messages": [HumanMessage(content=user_prompt)]})
    final_reply = result["messages"][-1].content

    assert final_reply.startswith(expected_intro)
    assert unexpected_fragment not in final_reply
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in final_reply


@pytest.mark.parametrize(
    "tool_content",
    [
        "{not valid json",
        json.dumps({"status": "error", "message": "read failure"}),
        json.dumps({"status": "ok", "products": "not-a-list"}),
        json.dumps(
            {
                "status": "ok",
                "products": [
                    {
                        "sku": "ELC-CON20",
                        "name": "Contactor Relay 20A 230V",
                        "stock_qty": True,
                        "reorder_level": 15,
                    }
                ],
            }
        ),
        json.dumps(
            {
                "status": "ok",
                "products": [
                    {
                        "sku": "ELC-CON20",
                        "name": "",
                        "stock_qty": 7,
                        "reorder_level": 15,
                    }
                ],
            }
        ),
        json.dumps(
            {
                "status": "ok",
                "products": [
                    {
                        "sku": "ELC-CON20",
                        "name": "Contactor Relay 20A 230V",
                        "stock_qty": 7,
                        "reorder_level": 0,
                    }
                ],
            }
        ),
    ],
)
def test_malformed_or_error_low_stock_tool_message_does_not_fabricate(tool_content: str) -> None:
    """Malformed, error, or invalid ToolMessage payloads must never fabricate table rows."""
    state_messages = [
        HumanMessage(content="Which items are low on stock?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "list_low_stock", "args": {}, "id": "call_bad", "type": "tool_call"}],
        ),
        ToolMessage(content=tool_content, name="list_low_stock", tool_call_id="call_bad"),
    ]
    assert _extract_verified_low_stock_products(state_messages) is None

    draft = AIMessage(content="Fallback response without table.")
    formatted = _maybe_format_low_stock_response(draft, state_messages)
    assert formatted is draft


def test_format_low_stock_table_escapes_pipe_characters() -> None:
    """Pipe characters inside product names must be escaped in Markdown table cells."""
    table = _format_low_stock_table(
        [
            {
                "sku": "TST-01",
                "name": "Valve | Brass 1/2",
                "stock_qty": 2,
                "reorder_level": 5,
            }
        ]
    )
    assert r"| TST-01 | Valve \| Brass 1/2 | 2 | 5 |" in table

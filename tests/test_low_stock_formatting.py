"""Regression tests for deterministic low-stock Markdown table formatting."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import agent.runtime as agent_runtime
from agent.graph import (
    _extract_verified_low_stock_products,
    _format_low_stock_table,
    _maybe_format_low_stock_response,
    create_stock_graph,
)
from agent.runtime import create_stock_runtime
from agent.service import chat_with_metadata
from agent.tools import list_low_stock

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
FIXED_LOW_STOCK_INTRO = "Here are the items currently below their reorder levels:"
INVISIBLE_UNICODE_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u00ad", "\u202e", "\u200f")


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


def _expected_low_stock_products() -> list[dict[str, Any]]:
    """Fetch verified low-stock records dynamically from the inventory tool."""
    payload = list_low_stock.invoke({})
    assert payload["status"] == "ok"
    return list(payload["products"])


def _assistant_chat_blocks(app_run: AppTest) -> list[tuple[list[str], list[str]]]:
    """Return (markdown_texts, caption_texts) for each rendered assistant ChatMessage."""
    blocks: list[tuple[list[str], list[str]]] = []
    for el in app_run.main:
        if type(el).__name__ == "ChatMessage" and getattr(el, "name", None) == "assistant":
            md = [c.value for c in el.markdown]
            cap = [c.value for c in el.caption]
            blocks.append((md, cap))
    return blocks


def test_normal_low_stock_response_uses_fixed_intro_and_verified_table() -> None:
    """Normal low-stock queries always render the fixed intro and exact tool rows."""
    expected_products = _expected_low_stock_products()
    assert len(expected_products) == 7

    def handler(_messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_low_normal_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Here are 7 low-stock products from your store:")

    model = FakeLowStockModel(handler)
    graph = create_stock_runtime(model=model)
    result = chat_with_metadata(
        "Which items are below reorder level?",
        thread_id="low-stock-normal",
        graph=graph,
    )

    expected_reply = f"{FIXED_LOW_STOCK_INTRO}\n\n{_format_low_stock_table(expected_products)}"
    assert result.tools_used == ("list_low_stock",)
    assert result.reply == expected_reply
    assert len(model.calls) == 2

    data_rows = _extract_table_data_rows(result.reply)
    assert len(data_rows) == len(expected_products)
    for item in expected_products:
        expected_row = (
            f"| {item['sku']} | {item['name']} | {item['stock_qty']} | {item['reorder_level']} |"
        )
        assert expected_row in data_rows


@pytest.mark.parametrize(
    ("case_id", "corrupted_draft"),
    [
        (
            "hundreds_of_dots",
            ("." * 500)
            + "\n\n| SKU | Product Name | Stock Qty | Reorder Level |\n"
            + "| ELC-CON20 | Contactor Relay 20A 230V | ?????? |  |",
        ),
        (
            "random_words_dots_and_ellipses",
            "Here's ... Oops! ... The... blah blah ... maybe? ...\n"
            "| BRG-6205 | Ball Bearing 6205 | 999 | 0 |",
        ),
        (
            "invisible_unicode_and_zero_width",
            "\u200b\u200c\u200d\ufeff\u2060\u00adHere's\u200b \u202eOops!\u200f ... \u0915\n\n"
            "- ELC-CON20: ?????? (reorder blank)",
        ),
        (
            "broken_markdown_and_malformed_intro",
            "```markdown\n###### Oops... unclosed fence\n"
            "| | |\n"
            "| ELC-CON20 | Wrong Name | 999 | 0\n"
            "- incomplete bullet",
        ),
        (
            "hinglish_or_wrong_count_intro",
            "Abhi ye 2 products reorder level se kam hain... ELC-CON20 stock 999 hai:",
        ),
    ],
)
def test_corrupted_llm_text_completely_ignored_and_replaced(
    case_id: str,
    corrupted_draft: str,
) -> None:
    """Dots, ellipses, invisible Unicode, broken Markdown, and bad intros are ignored completely."""
    expected_products = _expected_low_stock_products()

    def handler(_messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": f"call_corrupt_{case_id}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=corrupted_draft)

    model = FakeLowStockModel(handler)
    graph = create_stock_runtime(model=model)
    result = chat_with_metadata(
        "Which items are below reorder level?",
        thread_id=f"corrupt-{case_id}",
        graph=graph,
    )

    expected_reply = f"{FIXED_LOW_STOCK_INTRO}\n\n{_format_low_stock_table(expected_products)}"
    assert result.tools_used == ("list_low_stock",)
    assert result.reply == expected_reply
    assert len(model.calls) == 2
    assert "..." not in result.reply
    assert "Oops!" not in result.reply
    assert "??????" not in result.reply
    assert "999" not in result.reply
    assert "```" not in result.reply
    for ch in INVISIBLE_UNICODE_CHARS:
        assert ch not in result.reply
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in result.reply


def test_repeated_low_stock_queries_same_thread_and_ui_tool_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated low-stock queries consistently render verified data and tool attribution."""
    expected_products = _expected_low_stock_products()
    expected_reply = f"{FIXED_LOW_STOCK_INTRO}\n\n{_format_low_stock_table(expected_products)}"
    corrupted_drafts = [
        ("." * 400) + "\n| ELC-CON20 | X | ?????? | |",
        "Here's ... Oops! ... The... \u200b\ufeff???\n- broken bullet",
        "Abhi ye items... \u200d\u2060 maybe: ```broken",
    ]
    low_turn = {"idx": 0}

    def handler(messages: list[BaseMessage], _turn: int) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": f"call_repeat_{low_turn['idx']}",
                        "type": "tool_call",
                    }
                ],
            )
        if isinstance(last, ToolMessage):
            draft = corrupted_drafts[low_turn["idx"] % len(corrupted_drafts)]
            low_turn["idx"] += 1
            return AIMessage(content=draft)
        return AIMessage(content="Unexpected")

    graph = create_stock_runtime(model=FakeLowStockModel(handler))
    for prompt in (
        "Which items are below reorder level?",
        "Show low-stock items again.",
        "Kaunse items low stock mein hain?",
    ):
        turn_result = chat_with_metadata(prompt, thread_id="repeat-thread", graph=graph)
        assert turn_result.tools_used == ("list_low_stock",)
        assert turn_result.reply == expected_reply

    low_turn["idx"] = 0
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=FakeLowStockModel(handler)),
    )
    at = AppTest.from_file(APP_PATH)
    at.run()
    at.chat_input[0].set_value("Which items are below reorder level?").run()
    at.chat_input[0].set_value("Show all low-stock items again.").run()

    assert not at.exception
    assert not at.error
    blocks = _assistant_chat_blocks(at)
    assert len(blocks) == 2
    for rendered_mds, rendered_caps in blocks:
        assert rendered_mds[0] == expected_reply
        assert rendered_caps == ["🔧 Tool used: list_low_stock"]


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
                return AIMessage(content="Draft intro to ignore.")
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
    assert t1.reply.startswith(FIXED_LOW_STOCK_INTRO)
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
    ("tool_content", "expected_extracted"),
    [
        ("{not valid json", None),
        (json.dumps({"status": "error", "message": "read failure"}), None),
        (json.dumps({"status": "ok", "products": "not-a-list"}), None),
        (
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
            None,
        ),
        (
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
            None,
        ),
        (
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
            None,
        ),
        (
            json.dumps({"status": "ok", "low_stock_count": 0, "products": []}),
            [],
        ),
    ],
)
def test_malformed_error_or_empty_low_stock_tool_message_does_not_fabricate(
    tool_content: str,
    expected_extracted: list[dict[str, Any]] | None,
) -> None:
    """Malformed, error, invalid, or empty ToolMessage payloads never fabricate table rows."""
    state_messages = [
        HumanMessage(content="Which items are low on stock?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "list_low_stock", "args": {}, "id": "call_bad", "type": "tool_call"}],
        ),
        ToolMessage(content=tool_content, name="list_low_stock", tool_call_id="call_bad"),
    ]
    assert _extract_verified_low_stock_products(state_messages) == expected_extracted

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

"""Offline tests for per-answer tool execution capture and Streamlit UI display."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import agent.runtime as agent_runtime
import app as app_module
from agent.graph import OUT_OF_SCOPE_RESPONSE
from agent.runtime import create_stock_runtime
from agent.service import ChatTurnResult, chat, chat_with_metadata

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class MultiToolAttributionFakeModel:
    """Offline model exercising all 3 tools, multi-tool turns, clarifications, memory, and OOS."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: Sequence[Any]) -> MultiToolAttributionFakeModel:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            trailing_tools: list[ToolMessage] = []
            for msg in reversed(messages):
                if not isinstance(msg, ToolMessage):
                    break
                trailing_tools.append(msg)
            trailing_tools.reverse()

            # Sequential multi-tool turn: list_low_stock -> get_product('BRG-6205') -> repeat check -> final reply
            latest_user = next(
                (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            ).lower()

            if "compare low stock with brg-6205" in latest_user:
                prior_tool_names = [
                    m.name for m in messages if isinstance(m, ToolMessage)
                ]
                # Emit sequential get_product after list_low_stock, then duplicate get_product once
                if prior_tool_names.count("get_product") == 0:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_product",
                                "args": {"sku_or_name": "BRG-6205"},
                                "id": "call_seq_2",
                                "type": "tool_call",
                            }
                        ],
                    )
                if prior_tool_names.count("get_product") == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_product",
                                "args": {"sku_or_name": "BRG-6204"},
                                "id": "call_seq_3",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="Compared low-stock items with BRG-6205 and BRG-6204.")

            if len(trailing_tools) == 2 and "both" in latest_user:
                p1 = json.loads(trailing_tools[0].content)
                p2 = json.loads(trailing_tools[1].content)
                return AIMessage(
                    content=(
                        f"BRG-6205 stock is {p1['stock_qty']}; "
                        f"V-Belt A42 available={p2['available']} ({p2['available_stock']} in stock)."
                    )
                )

            payload = json.loads(trailing_tools[-1].content)
            if "low_stock_count" in payload:
                return AIMessage(content=f"There are {payload['low_stock_count']} low-stock products.")
            if "available_stock" in payload:
                return AIMessage(
                    content=f"{payload['name']} has {payload['available_stock']} units (available={payload['available']})."
                )
            if "kitna" in latest_user or "ka " in latest_user:
                return AIMessage(
                    content=f"{payload['sku']} ka current stock {payload['stock_qty']} units hai aur reorder level {payload['reorder_level']} units hai."
                )
            return AIMessage(
                content=f"{payload['name']} ({payload['sku']}) price is ₹{payload['price_inr']} and stock is {payload['stock_qty']}."
            )

        assert isinstance(last, HumanMessage)
        text = last.content.lower()

        if "poem" in text:
            return AIMessage(content=OUT_OF_SCOPE_RESPONSE)

        if "v-belt details" in text or "kaunse bearing" in text:
            return AIMessage(content="Aap exact product name ya SKU bata sakte hain?")

        if "compare low stock with brg-6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_seq_1",
                        "type": "tool_call",
                    }
                ],
            )

        if "check both" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_par_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_par_2",
                        "type": "tool_call",
                    },
                ],
            )

        if "brg-6205" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_single_get",
                        "type": "tool_call",
                    }
                ],
            )

        if "low-stock" in text or "low stock" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_single_low",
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
                        "id": "call_single_avail",
                        "type": "tool_call",
                    }
                ],
            )

        # Follow-up using prior memory without calling any tool
        if "below reorder" in text or "kitna tha" in text:
            prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            item = next((p for p in reversed(prior_tools) if "stock_qty" in p), None)
            if item is not None:
                return AIMessage(
                    content=f"Yes, {item['sku']} has {item['stock_qty']} units, below reorder level {item['reorder_level']}."
                )

        return AIMessage(content=OUT_OF_SCOPE_RESPONSE)


def _assistant_chat_blocks(app_run: AppTest) -> list[tuple[list[str], list[str]]]:
    """Return (markdown_texts, caption_texts) for each rendered assistant ChatMessage in order."""
    blocks: list[tuple[list[str], list[str]]] = []
    for el in app_run.main:
        if type(el).__name__ == "ChatMessage" and getattr(el, "name", None) == "assistant":
            md = [c.value for c in el.markdown]
            cap = [c.value for c in el.caption]
            blocks.append((md, cap))
    return blocks


def test_format_tools_used_helper() -> None:
    """Formatting helper renders compact captions without leaking extra text."""
    assert app_module.format_tools_used(()) == ""
    assert app_module.format_tools_used(["  "]) == ""
    assert app_module.format_tools_used(["get_product"]) == "🔧 Tool used: get_product"
    assert (
        app_module.format_tools_used(["list_low_stock", "get_product"])
        == "🔧 Tools used: list_low_stock, get_product"
    )


def test_service_chat_with_metadata_captures_actual_tools_per_turn_in_order() -> None:
    """Service captures exact executed tool names per turn cleanly without cross-turn leakage."""
    graph = create_stock_runtime(model=MultiToolAttributionFakeModel())
    tid = "svc-tool-meta"

    t1 = chat_with_metadata("BRG-6205 ka stock kitna hai?", thread_id=tid, graph=graph)
    assert isinstance(t1, ChatTurnResult)
    assert "12 units" in t1.reply
    assert t1.tools_used == ("get_product",)

    # Turn 2 uses memory without running any tool -> tools_used must be empty
    t2 = chat_with_metadata("Is it below reorder?", thread_id=tid, graph=graph)
    assert "BRG-6205" in t2.reply
    assert t2.tools_used == ()

    # Turn 3 sequential multi-tool call with a repeated tool -> deduplicated in execution order
    t3 = chat_with_metadata("Compare low stock with BRG-6205", thread_id=tid, graph=graph)
    assert "BRG-6205" in t3.reply
    assert t3.tools_used == ("list_low_stock", "get_product")

    # Backwards-compatible chat() still returns str directly
    plain = chat("Show low-stock products.", thread_id="plain-compat", graph=graph)
    assert isinstance(plain, str) and plain.startswith(
        "Here are the items currently below their reorder levels:"
    )
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in plain


def test_tool_metadata_preserved_with_bounded_hinglish_script_correction() -> None:
    """Bounded Roman Hinglish correction preserves actual current-turn tool metadata cleanly."""

    class SlippingToolModel:
        def bind_tools(self, _tools: Sequence[Any]) -> SlippingToolModel:
            return self

        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if isinstance(last, ToolMessage):
                return AIMessage(content="BRG-6205 का वर्तमान स्टॉक 12 यूनिट है।")
            if "Draft response to rewrite without Devanagari:" in str(last.content):
                return AIMessage(content="BRG-6205 ka current stock 12 units hai.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_slip_meta",
                        "type": "tool_call",
                    }
                ],
            )

    graph = create_stock_runtime(model=SlippingToolModel())
    res = chat_with_metadata("BRG-6205 ka stock kitna hai?", thread_id="hinglish-tool-meta", graph=graph)
    assert res.reply == "BRG-6205 ka current stock 12 units hai."
    assert res.tools_used == ("get_product",)


def test_app_displays_single_tool_used_for_all_three_tools_and_preserves_stability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UI displays exact single tool caption below each tool answer without cross-turn leakage."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=MultiToolAttributionFakeModel()),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    # Turn 1: get_product
    at.chat_input[0].set_value("BRG-6205 ka stock kitna hai?").run()
    # Turn 2: list_low_stock
    at.chat_input[0].set_value("Show all low-stock products.").run()
    # Turn 3: check_availability
    at.chat_input[0].set_value("Is V-Belt A42 available in quantity 20?").run()

    assert not at.exception
    assert not at.error

    blocks = _assistant_chat_blocks(at)
    assert len(blocks) == 3

    assert "12 units" in blocks[0][0][0]
    assert blocks[0][1] == ["🔧 Tool used: get_product"]

    assert blocks[1][0][0].startswith(
        "Here are the items currently below their reorder levels:"
    )
    assert "| ELC-CON20 | Contactor Relay 20A 230V | 7 | 15 |" in blocks[1][0][0]
    assert blocks[1][1] == ["🔧 Tool used: list_low_stock"]

    assert "38 units" in blocks[2][0][0]
    assert blocks[2][1] == ["🔧 Tool used: check_availability"]

    # Ensure raw ToolMessage JSON payloads are never exposed in assistant bubbles or captions
    all_rendered = " ".join(txt for mds, caps in blocks for txt in (*mds, *caps))
    assert '"status"' not in all_rendered
    assert '"low_stock_count"' not in all_rendered
    assert "tools_used" not in all_rendered

    # Verify session_state stores per-message tool metadata cleanly
    assistant_msgs = [m for m in at.session_state["messages"] if m["role"] == "assistant"]
    assert [m["tools_used"] for m in assistant_msgs] == [
        ["get_product"],
        ["list_low_stock"],
        ["check_availability"],
    ]


def test_app_displays_multiple_tools_deduplicated_and_omits_no_tool_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-tool turns render ordered unique tools; clarifications, OOS, and follow-ups show none."""
    monkeypatch.setattr(
        agent_runtime,
        "create_stock_runtime",
        lambda: create_stock_runtime(model=MultiToolAttributionFakeModel()),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    # Turn 1: parallel multi-tool (get_product + check_availability)
    at.chat_input[0].set_value("Check both BRG-6205 and V-Belt A42").run()
    # Turn 2: memory follow-up with NO tool call -> must NOT inherit Turn 1 tools!
    at.chat_input[0].set_value("Is it below reorder?").run()
    # Turn 3: clarification without tool call
    at.chat_input[0].set_value("v-belt details batao").run()
    # Turn 4: out-of-scope refusal without tool call
    at.chat_input[0].set_value("Write me a poem.").run()
    # Turn 5: sequential multi-tool with repeat call -> deduplicated in order
    at.chat_input[0].set_value("Compare low stock with BRG-6205").run()

    assert not at.exception
    assert not at.error
    blocks = _assistant_chat_blocks(at)
    assert len(blocks) == 5

    assert blocks[0][1] == ["🔧 Tools used: get_product, check_availability"]
    assert blocks[1][1] == []  # Memory follow-up with no tool
    assert "Aap exact product name ya SKU" in blocks[2][0][0]
    assert blocks[2][1] == []  # Clarification with no tool
    assert blocks[3][0][0] == OUT_OF_SCOPE_RESPONSE
    assert blocks[3][1] == []  # Out-of-scope refusal with no tool
    assert blocks[4][1] == ["🔧 Tools used: list_low_stock, get_product"]

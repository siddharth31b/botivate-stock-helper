"""Focused offline tests for the finalized two-mode language policy (English and Roman Hinglish)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.graph import (
    OUT_OF_SCOPE_RESPONSE,
    SYSTEM_PROMPT,
    LanguageMode,
    contains_devanagari,
    is_roman_hinglish_request,
    resolve_target_language,
)
from agent.runtime import create_stock_runtime
from agent.service import chat


class TwoModeFakeModel:
    """Offline tool-calling model verifying SYSTEM_PROMPT and responding in English or Roman Hinglish."""

    def __init__(self) -> None:
        self.bound_tools: list[Any] = []
        self.calls: list[list[BaseMessage]] = []
        self.seen_system_prompts: list[str] = []

    def bind_tools(self, tools: Sequence[Any]) -> TwoModeFakeModel:
        self.bound_tools = list(tools)
        return self

    def _format_product_reply(
        self,
        payload: dict[str, Any],
        latest_user_text: str,
        mode: LanguageMode,
    ) -> str:
        if payload.get("status") != "ok":
            query = payload.get("query", "")
            if mode == "hinglish":
                return (
                    f"Maaf kijiye, product {query} inventory mein nahi mila. "
                    "Kripya exact SKU ya product name check karein."
                )
            return f"Sorry, product {query} was not found in the inventory. Please check the SKU or product name."

        sku = payload["sku"]
        name = payload["name"]
        price = payload["price_inr"]
        stock = payload["stock_qty"]
        reorder = payload["reorder_level"]
        low_stock = payload["low_stock"]
        lowered = latest_user_text.lower()

        if "reorder" in lowered or "kam" in lowered:
            if mode == "hinglish":
                if low_stock:
                    return (
                        f"Haan, aapko reorder karna chahiye. Abhi {name} ({sku}) ka stock "
                        f"{stock} units hai aur reorder level {reorder} units hai."
                    )
                return f"{name} ({sku}) ka stock {stock} units hai, jo reorder level {reorder} units se upar hai."
            comparison = "below" if low_stock else "at or above"
            return f"{name} ({sku}) has {stock} units in stock, which is {comparison} its reorder level of {reorder}."

        if "price" in lowered and ("stock" in lowered or "kitna" in lowered):
            if mode == "hinglish":
                return f"{sku} ({name}) ka price ₹{price} per unit hai aur current stock {stock} units hai."
            return f"{sku} ({name}) is priced at ₹{price} per unit and has {stock} units in stock."

        if "price" in lowered or "कीमत" in latest_user_text:
            if mode == "hinglish":
                return f"{sku} ({name}) ka price ₹{price} per unit hai."
            return f"The price of {sku} ({name}) is ₹{price} per unit."

        if mode == "hinglish":
            return f"{sku} ka current stock {stock} units hai."
        return f"The current stock of {sku} is {stock} units."

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        assert isinstance(messages[0], SystemMessage)
        sys_text = str(messages[0].content)
        self.seen_system_prompts.append(sys_text)
        assert "You ONLY respond in TWO output modes:" in sys_text
        assert "NEVER generate Devanagari Hindi characters" in sys_text

        latest_user_text = next(
            (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
            "",
        )
        mode = resolve_target_language(latest_user_text)
        last = messages[-1]

        if isinstance(last, ToolMessage):
            payload = json.loads(last.content)
            if "low_stock_count" in payload:
                skus = ", ".join(item["sku"] for item in payload["products"])
                count = payload["low_stock_count"]
                if mode == "hinglish":
                    return AIMessage(content=f"Abhi {count} low-stock products hain: {skus}.")
                return AIMessage(content=f"There are {count} low-stock products: {skus}.")

            if "available_stock" in payload:
                name = payload["name"]
                sku = payload["sku"]
                req_qty = payload["requested_qty"]
                avail_qty = payload["available_stock"]
                is_avail = payload["available"]
                if mode == "hinglish":
                    ans = "available hai" if is_avail else "available nahi hai"
                    return AIMessage(
                        content=f"Haan, {name} ({sku}) ke {req_qty} units {ans}; abhi {avail_qty} units stock mein hain."
                    )
                return AIMessage(
                    content=f"{name} ({sku}) has {avail_qty} units in stock for requested quantity {req_qty} (available={is_avail})."
                )

            return AIMessage(content=self._format_product_reply(payload, latest_user_text, mode))

        assert isinstance(last, HumanMessage)
        lowered = last.content.lower()

        if "poem" in lowered:
            return AIMessage(content=OUT_OF_SCOPE_RESPONSE)

        if "xyz-999" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "XYZ-999"},
                        "id": "call_two_mode_unknown",
                        "type": "tool_call",
                    }
                ],
            )

        if "brg-6205" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_two_mode_brg",
                        "type": "tool_call",
                    }
                ],
            )

        if "ball bearing 6205" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "Ball Bearing 6205"},
                        "id": "call_two_mode_brg_name",
                        "type": "tool_call",
                    }
                ],
            )

        if "v-belt a42" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_availability",
                        "args": {"name": "V-Belt A42", "qty": 20},
                        "id": "call_two_mode_vbelt",
                        "type": "tool_call",
                    }
                ],
            )

        if "v-belt" in lowered or "v belt" in lowered:
            return AIMessage(content="Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye.")

        if "low-stock" in lowered or "low stock" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_low_stock",
                        "args": {},
                        "id": "call_two_mode_low",
                        "type": "tool_call",
                    }
                ],
            )

        prior_tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
        if prior_tools and (
            "reorder" in lowered or "kam hai" in lowered or "price" in lowered or "stock" in lowered
        ):
            return AIMessage(content=self._format_product_reply(prior_tools[-1], last.content, mode))

        return AIMessage(content=OUT_OF_SCOPE_RESPONSE)


def test_system_prompt_enforces_two_mode_policy_and_preserves_scope() -> None:
    """SYSTEM_PROMPT enforces only English and Roman Hinglish while keeping out-of-scope rules intact."""
    required_fragments = [
        "ONLY answer questions related to hardware shop products and inventory",
        "do NOT call any inventory tools",
        OUT_OF_SCOPE_RESPONSE,
        "LANGUAGE & WRITING STYLE POLICY:",
        "You ONLY respond in TWO output modes:",
        "1. English",
        "2. Roman Hinglish",
        "NEVER generate Devanagari Hindi characters",
        'Explicit "Reply in English"',
        'Explicit "Hinglish mein batao"',
        "Unexpected Devanagari Hindi input -> Respond in natural Roman Hinglish",
        "BRG-6205 ka stock kitna hai?",
        "BRG-6205 ka current stock 12 units hai.",
        "Aap mujhe V-Belt ki details batao.",
        "Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye.",
        "What is the price of BRG-6205?",
        "The price of BRG-6205 is ₹85 per unit.",
        "BRG-6205 का स्टॉक कितना है?",
        "error or clarification responses",
    ]
    for fragment in required_fragments:
        assert fragment in SYSTEM_PROMPT

    model = TwoModeFakeModel()
    graph = create_stock_runtime(model=model)
    chat("What is the price of BRG-6205?", thread_id="two-mode-sys", graph=graph)
    assert len(model.seen_system_prompts) == 2
    assert all(p == SYSTEM_PROMPT for p in model.seen_system_prompts)
    saved = graph.get_state({"configurable": {"thread_id": "two-mode-sys"}}).values["messages"]
    assert not any(isinstance(m, SystemMessage) for m in saved)


def test_language_mode_resolver_covers_all_inputs() -> None:
    """Mode resolver selects 'english' or 'hinglish' cleanly across all supported/unexpected inputs."""
    assert resolve_target_language("What is the price of BRG-6205?") == "english"
    assert resolve_target_language("Check the main bearing stock") == "english"
    assert resolve_target_language("Please check the current stock of BRG-6205 yaar.") == "english"
    assert resolve_target_language("BRG-6205 ka price kya hai? Reply in English.") == "english"
    assert resolve_target_language("BRG-6205 का स्टॉक कितना है? Reply in English.") == "english"

    assert resolve_target_language("BRG-6205 ka stock kitna hai?") == "hinglish"
    assert resolve_target_language("Aap mujhe V-Belt ki details batao.") == "hinglish"
    assert resolve_target_language("sorry main V-Belt A42 keh rha tha") == "hinglish"
    assert resolve_target_language("Agar stock 12 hai toh kya mujhe reorder karna chahiye?") == "hinglish"
    assert resolve_target_language("What is the price of BRG-6205? Hinglish mein batao.") == "hinglish"
    assert resolve_target_language("BRG-6205 का स्टॉक कितना है?") == "hinglish"

    assert is_roman_hinglish_request("BRG-6205 का स्टॉक कितना है?") is True
    assert is_roman_hinglish_request("What is the price of BRG-6205?") is False


def test_english_and_roman_hinglish_work_without_extra_calls() -> None:
    """Valid English and Roman Hinglish responses incur zero script correction calls."""
    model = TwoModeFakeModel()
    graph = create_stock_runtime(model=model)

    en_reply = chat("What is the price of BRG-6205?", thread_id="en-clean", graph=graph)
    assert en_reply == "The price of BRG-6205 (Ball Bearing 6205) is ₹85 per unit."
    assert not contains_devanagari(en_reply)
    assert len(model.calls) == 2  # agent(tool_call) + agent(final)

    calls_before = len(model.calls)
    hi_stock = chat("BRG-6205 ka stock kitna hai?", thread_id="hi-clean", graph=graph)
    assert hi_stock == "BRG-6205 ka current stock 12 units hai."
    assert not contains_devanagari(hi_stock)
    assert len(model.calls) == calls_before + 2

    calls_before = len(model.calls)
    hi_clarify = chat("Aap mujhe V-Belt ki details batao.", thread_id="hi-clarify", graph=graph)
    assert hi_clarify == "Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye."
    assert not contains_devanagari(hi_clarify)
    assert len(model.calls) == calls_before + 1

    hi_reorder = chat("Agar stock 12 hai toh kya mujhe reorder karna chahiye?", thread_id="hi-clean", graph=graph)
    assert "haan, aapko reorder karna chahiye" in hi_reorder.lower()
    assert "12 units" in hi_reorder and "50 units" in hi_reorder
    assert not contains_devanagari(hi_reorder)


def test_unexpected_devanagari_input_produces_roman_hinglish_response() -> None:
    """Unexpected Devanagari user input responds in Roman Hinglish directly and under slip correction."""
    model = TwoModeFakeModel()
    graph = create_stock_runtime(model=model)

    direct = chat("BRG-6205 का स्टॉक कितना है?", thread_id="dev-input-direct", graph=graph)
    assert direct == "BRG-6205 ka current stock 12 units hai."
    assert not contains_devanagari(direct)
    assert len(model.calls) == 2

    class SlippingOnDevanagariInputModel:
        def __init__(self) -> None:
            self.calls: list[list[BaseMessage]] = []

        def bind_tools(self, _tools: Sequence[Any]) -> SlippingOnDevanagariInputModel:
            return self

        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            self.calls.append(list(messages))
            last = messages[-1]
            if isinstance(last, ToolMessage):
                return AIMessage(content="BRG-6205 का वर्तमान स्टॉक 12 यूनिट है।")
            last_text = str(last.content)
            if "Draft response to rewrite without Devanagari:" in last_text:
                assert "natural Roman Hinglish" in last_text
                assert "BRG-6205" in last_text and '"stock_qty": 12' in last_text
                return AIMessage(content="BRG-6205 ka current stock 12 units hai.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product",
                        "args": {"sku_or_name": "BRG-6205"},
                        "id": "call_dev_in_slip",
                        "type": "tool_call",
                    }
                ],
            )

    slip_model = SlippingOnDevanagariInputModel()
    slip_graph = create_stock_runtime(model=slip_model)
    cfg = {"configurable": {"thread_id": "dev-input-slip"}}
    corrected = chat("BRG-6205 का स्टॉक कितना है?", thread_id="dev-input-slip", graph=slip_graph)
    assert corrected == "BRG-6205 ka current stock 12 units hai."
    assert not contains_devanagari(corrected)
    assert len(slip_model.calls) == 3

    saved = slip_graph.get_state(cfg).values["messages"]
    assert [type(m) for m in saved] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert not any(isinstance(m, AIMessage) and contains_devanagari(str(m.content)) for m in saved)


def test_mixed_inputs_and_explicit_overrides_enforce_two_modes() -> None:
    """Mixed queries and explicit 'Reply in English' / 'Hinglish mein batao' strictly obey two modes."""
    graph = create_stock_runtime(model=TwoModeFakeModel())

    mix_hi = chat(
        "Bhai check karke batao V-Belt A42 quantity 20 available hai kya?",
        thread_id="mix-hi",
        graph=graph,
    )
    assert "V-Belt A42 (VBL-A42)" in mix_hi and "38 units" in mix_hi
    assert "stock mein hain" in mix_hi.lower() and not contains_devanagari(mix_hi)

    mix_en = chat("Please check the current stock of BRG-6205 yaar.", thread_id="mix-en", graph=graph)
    assert mix_en == "The current stock of BRG-6205 is 12 units."
    assert not contains_devanagari(mix_en)

    forced_en = chat("BRG-6205 का स्टॉक कितना है? Reply in English.", thread_id="ov-en", graph=graph)
    assert forced_en == "The current stock of BRG-6205 is 12 units."
    assert not contains_devanagari(forced_en)

    forced_hi = chat("What is the price of BRG-6205? Hinglish mein batao.", thread_id="ov-hi", graph=graph)
    assert forced_hi == "BRG-6205 (Ball Bearing 6205) ka price ₹85 per unit hai."
    assert not contains_devanagari(forced_hi)


def test_language_switching_and_contextual_followups_preserve_two_modes() -> None:
    """Consecutive turns switch cleanly between English and Roman Hinglish using MemorySaver."""
    graph = create_stock_runtime(model=TwoModeFakeModel())
    thread_id = "switch-two-mode"

    t1 = chat("What is the stock of Ball Bearing 6205?", thread_id=thread_id, graph=graph)
    assert t1 == "The current stock of BRG-6205 is 12 units."
    assert not contains_devanagari(t1)

    t2 = chat("Kya yeh reorder level se kam hai?", thread_id=thread_id, graph=graph)
    assert "haan, aapko reorder karna chahiye" in t2.lower()
    assert "12 units" in t2 and "50 units" in t2 and not contains_devanagari(t2)

    t3 = chat("BRG-6205 का स्टॉक कितना है?", thread_id=thread_id, graph=graph)
    assert t3 == "BRG-6205 ka current stock 12 units hai."
    assert not contains_devanagari(t3)

    t4 = chat("Reply in English: what is its price?", thread_id=thread_id, graph=graph)
    assert t4 == "The price of BRG-6205 (Ball Bearing 6205) is ₹85 per unit."
    assert not contains_devanagari(t4)


def test_error_and_clarification_responses_match_mode_and_correct_devanagari() -> None:
    """Errors/clarifications match English or Roman Hinglish and rewrite Devanagari drafts once cleanly."""
    graph = create_stock_runtime(model=TwoModeFakeModel())

    err_hi = chat("XYZ-999 ka stock kitna hai?", thread_id="err-hi", graph=graph)
    assert "XYZ-999" in err_hi and "nahi mila" in err_hi.lower()
    assert not contains_devanagari(err_hi)

    err_en = chat("What is the stock of XYZ-999?", thread_id="err-en", graph=graph)
    assert "XYZ-999" in err_en and "not found" in err_en.lower()
    assert not contains_devanagari(err_en)

    class SlippingClarificationAndEnglishModel:
        def __init__(self) -> None:
            self.calls: list[list[BaseMessage]] = []

        def bind_tools(self, _tools: Sequence[Any]) -> SlippingClarificationAndEnglishModel:
            return self

        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            self.calls.append(list(messages))
            last = messages[-1]
            if isinstance(last, ToolMessage):
                # Accidental Devanagari slip after English prompt + tool call
                return AIMessage(content="BRG-6205 की कीमत ₹85 प्रति यूनिट है।")
            last_text = str(last.content)
            if "Draft response to rewrite without Devanagari:" in last_text:
                if "Rewrite the draft reply into clear, natural English" in last_text:
                    return AIMessage(content="The price of BRG-6205 is ₹85 per unit.")
                return AIMessage(content="Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye.")
            if "brg-6205" in last_text.lower():
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_product",
                            "args": {"sku_or_name": "BRG-6205"},
                            "id": "call_en_slip",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="माफ़ कीजिए, हमारे इन्वेंट्री में V Belt नाम का कोई प्रोडक्ट नहीं मिला।")

    slip_model = SlippingClarificationAndEnglishModel()
    slip_graph = create_stock_runtime(model=slip_model)

    clarified = chat("aap mujhe v belt kitni hai batao", thread_id="clarify-rewrite", graph=slip_graph)
    assert clarified == "Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye."
    assert not contains_devanagari(clarified)
    assert len(slip_model.calls) == 2
    saved_clarify = slip_graph.get_state({"configurable": {"thread_id": "clarify-rewrite"}}).values["messages"]
    assert [type(m) for m in saved_clarify] == [HumanMessage, AIMessage]

    calls_before_en = len(slip_model.calls)
    en_corrected = chat("What is the price of BRG-6205?", thread_id="en-rewrite", graph=slip_graph)
    assert en_corrected == "The price of BRG-6205 is ₹85 per unit."
    assert not contains_devanagari(en_corrected)
    assert len(slip_model.calls) == calls_before_en + 3


def test_correction_bounded_to_one_attempt_guarantees_zero_devanagari_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Even if correction fails or repeats Devanagari, attempts stop at 1 and output has zero Devanagari."""

    class AlwaysDevanagariModel:
        def __init__(self) -> None:
            self.call_count = 0

        def bind_tools(self, _tools: Sequence[Any]) -> AlwaysDevanagariModel:
            return self

        def invoke(self, _messages: list[BaseMessage]) -> AIMessage:
            self.call_count += 1
            return AIMessage(content="वर्तमान स्टॉक 12 यूनिट है।")

    always_dev = AlwaysDevanagariModel()
    always_graph = create_stock_runtime(model=always_dev)
    with caplog.at_level(logging.WARNING, logger="agent.graph"):
        fallback_reply = chat(
            "BRG-6205 ka stock kitna hai?",
            thread_id="bounded-once",
            graph=always_graph,
        )
    assert always_dev.call_count == 2
    assert not contains_devanagari(fallback_reply)
    assert "Maaf kijiye" in fallback_reply
    assert "empty or Devanagari" in caplog.text
    saved = always_graph.get_state({"configurable": {"thread_id": "bounded-once"}}).values["messages"]
    assert [type(m) for m in saved] == [HumanMessage, AIMessage]
    assert not any(contains_devanagari(str(m.content)) for m in saved if isinstance(m, AIMessage))

    caplog.clear()
    secret_key = "gsk_CorrectionSecretLeak555"
    monkeypatch.setenv("GROQ_API_KEY", secret_key)

    class ErrorOnCorrectionModel:
        def __init__(self) -> None:
            self.call_count = 0

        def bind_tools(self, _tools: Sequence[Any]) -> ErrorOnCorrectionModel:
            return self

        def invoke(self, _messages: list[BaseMessage]) -> AIMessage:
            self.call_count += 1
            if self.call_count == 1:
                return AIMessage(content="वर्तमान स्टॉक 12 यूनिट है।")
            raise RuntimeError(f"Transient rewrite error using {secret_key}")

    err_model = ErrorOnCorrectionModel()
    with caplog.at_level(logging.WARNING, logger="agent.graph"):
        safe_reply = chat(
            "What is the stock of BRG-6205?",
            thread_id="safe-correction-error",
            graph=create_stock_runtime(model=err_model),
        )
    assert err_model.call_count == 2
    assert not contains_devanagari(safe_reply)
    assert "Sorry, I could not format the response" in safe_reply
    assert "RuntimeError" in caplog.text
    assert secret_key not in caplog.text
    assert secret_key not in safe_reply

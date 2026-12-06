"""Custom LangGraph StateGraph implementation for Botivate Stock Helper."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.tools import check_availability, get_product, list_low_stock

logger = logging.getLogger(__name__)

STOCK_TOOLS = [get_product, list_low_stock, check_availability]

LanguageMode = Literal["english", "hinglish"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_EXPLICIT_HINGLISH_MARKERS = (
    "hinglish mein",
    "in hinglish",
    "roman hinglish",
    "roman hindi",
    "hindi mein",
    "in hindi",
    "हिंदी में",
)
_EXPLICIT_ENGLISH_MARKERS = (
    "reply in english",
    "answer in english",
    "speak in english",
    "in english",
    "english mein",
)
_SAFE_FALLBACK_BY_MODE: dict[LanguageMode, str] = {
    "english": "Sorry, I could not format the response clearly right now. Please ask your inventory question again.",
    "hinglish": "Maaf kijiye, abhi response sahi format mein generate nahi ho paya. Kripya apna sawal dobara poochein.",
}
_LOW_STOCK_DEFAULT_INTRO_BY_MODE: dict[LanguageMode, str] = {
    "english": "Here are the {count} products currently below their reorder level:",
    "hinglish": "Abhi ye {count} products reorder level se kam stock mein hain:",
}
_LIST_ITEM_LINE_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_INTRO_INTEGER_RE = re.compile(r"\b\d+\b")
_SKU_TOKEN_RE = re.compile(r"\b[A-Z]{2,6}-[A-Z0-9]{2,}\b")
_CORRUPT_PRODUCT_CLAIM_RE = re.compile(
    r"\b(?:qty|quantity|reorder|units?|pcs|blank|missing|unknown|n/a)\b"
    r"|\bstock\s*(?:is|=|:|\d)",
    re.IGNORECASE,
)
_STRONG_ROMAN_HINDI_WORDS = frozenset(
    {
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "aapko",
        "abhi",
        "agar",
        "aur",
        "batao",
        "bataiye",
        "bataiyega",
        "bhav",
        "bhai",
        "chahiye",
        "chahie",
        "daam",
        "dekho",
        "dijiye",
        "dunga",
        "haan",
        "hai",
        "hain",
        "hoga",
        "hogi",
        "honge",
        "hoon",
        "humara",
        "humari",
        "humare",
        "iska",
        "iski",
        "iske",
        "isliye",
        "itna",
        "itni",
        "itne",
        "jabki",
        "ka",
        "kaise",
        "kaisa",
        "kaisi",
        "karein",
        "karna",
        "karni",
        "karo",
        "kaun",
        "kaunsa",
        "kaunsi",
        "ke",
        "keh",
        "ki",
        "kiska",
        "kiski",
        "kitna",
        "kitne",
        "kitni",
        "konsa",
        "konsi",
        "kripya",
        "kuch",
        "kya",
        "kyu",
        "kyunki",
        "liye",
        "mein",
        "mera",
        "meri",
        "mere",
        "milega",
        "milegi",
        "milenge",
        "mujhe",
        "nahi",
        "nahin",
        "naya",
        "nayi",
        "naye",
        "paas",
        "raha",
        "rahe",
        "rahi",
        "rha",
        "rhe",
        "rhi",
        "saare",
        "sabhi",
        "sahi",
        "sakta",
        "sakte",
        "sakti",
        "sirf",
        "thoda",
        "thodi",
        "toh",
        "tum",
        "uska",
        "uski",
        "uske",
        "wala",
        "wale",
        "wali",
        "woh",
        "yaar",
        "yeh",
        "zaroori",
        "zyada",
    }
)
_SECONDARY_ROMAN_HINDI_WORDS = frozenset(
    {
        "bata",
        "hu",
        "hum",
        "kam",
        "ko",
        "main",
        "sab",
        "se",
        "tha",
        "thi",
        "ye",
    }
)

OUT_OF_SCOPE_RESPONSE = (
    "I'm sorry, I can only help with product information, prices, stock levels, "
    "availability, and reorder-related questions."
)

SYSTEM_PROMPT = f"""You are Botivate Stock Helper, an inventory management assistant for a hardware shop.

SCOPE & ALLOWED TOPICS:
You ONLY answer questions related to hardware shop products and inventory:
- Product names and SKUs
- Product prices (in INR)
- Stock quantities
- Product availability for requested quantities
- Low-stock products and reorder levels
- Contextual follow-up questions in the ongoing conversation about previously discussed products or inventory (including casual wording or Hinglish such as "kitna stock hai", "price kya hai", or "available hai kya")

STRICT OUT-OF-SCOPE POLICY:
- If the user asks for anything unrelated to products or inventory — such as writing poems, jokes, stories, general knowledge or trivia (for example capitals, history, or science), programming or coding help, or unrelated conversation — do NOT fulfill the request and do NOT call any inventory tools.
- Decline politely by replying: "{OUT_OF_SCOPE_RESPONSE}"

LANGUAGE & WRITING STYLE POLICY:
- You ONLY respond in TWO output modes:
  1. English
  2. Roman Hinglish (Hindi written using English/Roman letters A-Z, naturally mixing common English inventory/business terms such as stock, price, units, reorder level, available)
- NEVER generate Devanagari Hindi characters (हिंदी अक्षर) in ANY assistant response under any circumstance.
- Evaluate the user's LATEST message on EVERY turn. Never permanently lock the conversation to an earlier turn's language:
  - Explicit "Reply in English" (or similar) instruction -> Respond in natural English.
  - Explicit "Hinglish mein batao" (or similar) instruction -> Respond in natural Roman Hinglish.
  - English input -> Respond in natural English.
    Example: User: "What is the price of BRG-6205?" -> Assistant: "The price of BRG-6205 is ₹85 per unit."
  - Roman Hinglish input -> Respond in natural Roman Hinglish using ONLY English/Roman letters.
    Example 1: User: "BRG-6205 ka stock kitna hai?" -> Assistant: "BRG-6205 ka current stock 12 units hai."
    Example 2: User: "Aap mujhe V-Belt ki details batao." -> Assistant: "Bilkul! Aap V-Belt ka exact product name ya SKU bata dijiye."
    Example 3: User: "Agar stock 12 hai toh kya mujhe reorder karna chahiye?" -> Assistant: "Haan, aapko reorder karna chahiye. Abhi stock 12 units hai aur reorder level 50 units hai."
  - Unexpected Devanagari Hindi input -> Respond in natural Roman Hinglish (using ONLY English/Roman letters, NEVER Devanagari).
    Example: User: "BRG-6205 का स्टॉक कितना है?" -> Assistant: "BRG-6205 ka current stock 12 units hai."
  - Mixed English and Roman Hinglish input -> Identify the dominant conversational language of the user's latest message and match it (English or Roman Hinglish).
- Preserve exact identifiers and data: Keep product names, SKUs, numbers, INR prices (₹), technical terms, and tool values exact. Never translate SKUs or product names.
- Apply this policy across all inventory replies: product prices, stock queries, reorder-level queries, availability checks, low-stock reports, contextual follow-ups, and error or clarification responses (even though tool outputs are JSON with English keys).

TOOL & MEMORY RULES:
- Use `get_product`, `list_low_stock`, and `check_availability` to fetch real inventory data. Never invent or guess product prices, stock levels, or SKUs.
- Never call any tool for clearly out-of-scope requests.
- If a follow-up question is brief or ambiguous (for example "And how much stock do we have?", "Is it below reorder level?", or "kitna stock hai?"), use the conversation history to identify the referenced product and reply in the latest user's matched mode (English or Roman Hinglish) instead of rejecting a valid inventory follow-up."""


def extract_ai_text(msg: AIMessage) -> str:
    """Extract clean trimmed text from an AIMessage, ignoring reasoning/thinking blocks."""
    text = str(msg.text).strip()
    if text:
        return text

    if isinstance(msg.content, list):
        fallback_parts = [
            str(block["text"])
            for block in msg.content
            if isinstance(block, dict)
            and block.get("type") != "thinking"
            and isinstance(block.get("text"), str)
            and block["text"].strip()
        ]
        return "".join(fallback_parts).strip()

    return ""


def contains_devanagari(text: str) -> bool:
    """Return True when text contains at least one Devanagari script character."""
    return bool(_DEVANAGARI_RE.search(text))


def resolve_target_language(text: str) -> LanguageMode:
    """Resolve the required output mode ('english' or 'hinglish') from the latest user prompt."""
    if not isinstance(text, str) or not text.strip():
        return "english"

    lowered = text.lower()
    if any(marker in lowered for marker in _EXPLICIT_ENGLISH_MARKERS):
        return "english"
    if any(marker in lowered for marker in _EXPLICIT_HINGLISH_MARKERS):
        return "hinglish"
    if contains_devanagari(text):
        return "hinglish"

    tokens = re.findall(r"[a-z]+", lowered)
    if not tokens:
        return "english"

    strong_hits = sum(1 for tok in tokens if tok in _STRONG_ROMAN_HINDI_WORDS)
    if strong_hits >= 2:
        return "hinglish"
    if strong_hits == 1:
        secondary_hits = sum(1 for tok in tokens if tok in _SECONDARY_ROMAN_HINDI_WORDS)
        if secondary_hits >= 1 or (strong_hits / len(tokens)) >= 0.25:
            return "hinglish"
    return "english"


def is_roman_hinglish_request(text: str) -> bool:
    """Return True when the latest user prompt maps to Roman Hinglish output mode."""
    return resolve_target_language(text) == "hinglish"


def _latest_human_text(messages: Sequence[AnyMessage]) -> str:
    """Return the content of the most recent HumanMessage in state."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def extract_current_turn_messages(messages: Sequence[Any]) -> list[Any]:
    """Return messages emitted after the latest HumanMessage in chronological order."""
    current_turn: list[Any] = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        current_turn.append(msg)
    current_turn.reverse()
    return current_turn


def _current_turn_tool_outputs(messages: Sequence[AnyMessage]) -> list[str]:
    """Collect ToolMessage payloads emitted since the latest HumanMessage."""
    return [
        str(msg.content)
        for msg in extract_current_turn_messages(messages)
        if isinstance(msg, ToolMessage)
    ]


def _build_script_correction_messages(
    *,
    system_prompt: str | None,
    latest_user_text: str,
    draft_reply: str,
    tool_outputs: list[str],
    target_mode: LanguageMode,
) -> list[AnyMessage]:
    """Construct a single-turn rewrite prompt eliminating any Devanagari script."""
    tool_section = ""
    if tool_outputs:
        joined_tools = "\n".join(tool_outputs)
        tool_section = f"\nVerified tool data from this turn:\n{joined_tools}\n"

    if target_mode == "english":
        mode_instruction = (
            "Rewrite the draft reply into clear, natural English using ONLY English/Roman letters (A-Z)."
        )
    else:
        mode_instruction = (
            "Rewrite the draft reply into a COMPLETE, natural Roman Hinglish response using ONLY English/Roman letters (A-Z), "
            "naturally mixing common English business/technical terms (such as stock, price, units, reorder level, available). "
            "Do NOT switch to pure English."
        )

    instruction = (
        "Assistant replies MUST ONLY use English or Roman Hinglish—NEVER Devanagari Hindi characters.\n"
        f"{mode_instruction}\n"
        "Strict rules:\n"
        "- Do NOT include ANY Devanagari characters anywhere in the output.\n"
        "- Preserve every product name, SKU, INR price (₹), stock quantity, reorder level, and inventory or clarification fact verbatim.\n"
        "- Do NOT call any tools and do NOT invent missing information.\n"
        "- Return ONLY the rewritten response.\n\n"
        f"Latest user message: {latest_user_text}"
        f"{tool_section}\n"
        f"Draft response to rewrite without Devanagari:\n{draft_reply}"
    )

    messages: list[AnyMessage] = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=instruction))
    return messages


def _maybe_correct_script_response(
    response: Any,
    state_messages: Sequence[AnyMessage],
    invoker: Any,
    system_prompt: str | None,
) -> Any:
    """Ensure final assistant text never contains Devanagari via at most one bounded rewrite."""
    if not isinstance(response, AIMessage) or getattr(response, "tool_calls", None):
        return response

    draft_text = extract_ai_text(response)
    if not draft_text or not contains_devanagari(draft_text):
        return response

    latest_user_text = _latest_human_text(state_messages)
    target_mode = resolve_target_language(latest_user_text)
    correction_messages = _build_script_correction_messages(
        system_prompt=system_prompt,
        latest_user_text=latest_user_text,
        draft_reply=draft_text,
        tool_outputs=_current_turn_tool_outputs(state_messages),
        target_mode=target_mode,
    )

    response_id = getattr(response, "id", None)
    try:
        corrected = invoker.invoke(correction_messages)
    except Exception as exc:
        logger.warning(
            "Script correction failed (%s); returning safe %s fallback without Devanagari",
            type(exc).__name__,
            target_mode,
        )
        return AIMessage(content=_SAFE_FALLBACK_BY_MODE[target_mode], id=response_id)

    if not isinstance(corrected, AIMessage) or getattr(corrected, "tool_calls", None):
        logger.warning(
            "Script correction returned non-final response; returning safe %s fallback without Devanagari",
            target_mode,
        )
        return AIMessage(content=_SAFE_FALLBACK_BY_MODE[target_mode], id=response_id)

    corrected_text = extract_ai_text(corrected)
    if not corrected_text or contains_devanagari(corrected_text):
        logger.warning(
            "Script correction returned empty or Devanagari text; returning safe %s fallback without Devanagari",
            target_mode,
        )
        return AIMessage(content=_SAFE_FALLBACK_BY_MODE[target_mode], id=response_id)

    return AIMessage(
        content=corrected_text,
        id=response_id,
        response_metadata=dict(getattr(corrected, "response_metadata", {}) or {}),
    )


def _extract_verified_low_stock_products(
    state_messages: Sequence[AnyMessage],
) -> list[dict[str, Any]] | None:
    """Return validated product records from the latest current-turn list_low_stock ToolMessage.

    Returns ``None`` when no current-turn ``list_low_stock`` tool result ran, when the
    tool reported an error, or when the payload is malformed. Never accesses turns prior
    to the latest ``HumanMessage``.
    """
    current_turn_msgs = extract_current_turn_messages(state_messages)
    if not current_turn_msgs:
        return None

    call_id_to_name: dict[str, str] = {}
    latest_tool_name = ""
    latest_tool_msg: ToolMessage | None = None
    for msg in current_turn_msgs:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or ():
                if isinstance(call, dict):
                    call_id = call.get("id")
                    call_name = call.get("name")
                    if call_id is not None and isinstance(call_name, str) and call_name.strip():
                        call_id_to_name[str(call_id)] = call_name.strip()
        elif isinstance(msg, ToolMessage):
            raw_name = getattr(msg, "name", None)
            tool_name = str(raw_name).strip() if isinstance(raw_name, str) else ""
            if not tool_name:
                tool_call_id = getattr(msg, "tool_call_id", None)
                if tool_call_id is not None:
                    tool_name = call_id_to_name.get(str(tool_call_id), "")
            latest_tool_name = tool_name
            latest_tool_msg = msg

    if latest_tool_name != "list_low_stock" or latest_tool_msg is None:
        return None

    raw_content = getattr(latest_tool_msg, "content", None)
    if isinstance(raw_content, dict):
        payload: Any = raw_content
    elif isinstance(raw_content, str):
        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed JSON from list_low_stock ToolMessage")
            return None
    else:
        logger.warning("Ignoring unsupported list_low_stock ToolMessage content type")
        return None

    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return None

    raw_products = payload.get("products")
    if not isinstance(raw_products, list):
        logger.warning("Ignoring list_low_stock ToolMessage without a products list")
        return None

    verified_products: list[dict[str, Any]] = []
    for item in raw_products:
        if not isinstance(item, dict):
            logger.warning("Ignoring malformed item inside list_low_stock ToolMessage")
            return None
        sku = item.get("sku")
        name = item.get("name")
        stock_qty = item.get("stock_qty")
        reorder_level = item.get("reorder_level")
        if (
            not isinstance(sku, str)
            or not sku.strip()
            or not isinstance(name, str)
            or not name.strip()
            or isinstance(stock_qty, bool)
            or not isinstance(stock_qty, int)
            or stock_qty < 0
            or isinstance(reorder_level, bool)
            or not isinstance(reorder_level, int)
            or reorder_level <= 0
        ):
            logger.warning("Ignoring invalid product fields inside list_low_stock ToolMessage")
            return None
        verified_products.append(
            {
                "sku": sku.strip(),
                "name": name.strip(),
                "stock_qty": stock_qty,
                "reorder_level": reorder_level,
            }
        )

    return verified_products


def _format_markdown_cell(value: str) -> str:
    """Escape pipe characters and newlines so a cell cannot break Markdown table layout."""
    return value.replace("\r", " ").replace("\n", " ").replace("|", r"\|").strip()


def _strip_verified_product_refs(
    line: str,
    products: Sequence[dict[str, Any]],
) -> tuple[str, bool]:
    """Remove verified SKUs/names so count validation does not trip on model numbers or SKU digits."""
    stripped = line
    mentioned_product = False
    for item in products:
        sku_pattern = re.compile(rf"\b{re.escape(item['sku'])}\b", re.IGNORECASE)
        if sku_pattern.search(stripped):
            mentioned_product = True
            stripped = sku_pattern.sub("", stripped)
        name_pattern = re.compile(re.escape(item["name"]), re.IGNORECASE)
        if name_pattern.search(stripped):
            mentioned_product = True
            stripped = name_pattern.sub("", stripped)
    return stripped, mentioned_product


def _select_low_stock_intro(
    draft_text: str,
    products: Sequence[dict[str, Any]],
    target_mode: LanguageMode,
) -> str:
    """Keep a clean English/Hinglish intro line without trusting product details or tables."""
    product_count = len(products)
    default_intro = _LOW_STOCK_DEFAULT_INTRO_BY_MODE[target_mode].format(count=product_count)
    if not draft_text:
        return default_intro

    fallback_markers = tuple(_SAFE_FALLBACK_BY_MODE.values())
    intro_lines: list[str] = []
    for raw_line in draft_text.splitlines():
        line = raw_line.strip()
        if not line:
            if intro_lines:
                break
            continue
        if "|" in line or _LIST_ITEM_LINE_RE.match(line):
            break
        if "??" in line or contains_devanagari(line) or line in fallback_markers:
            return default_intro
        stripped_line, mentioned_product = _strip_verified_product_refs(line, products)
        if _SKU_TOKEN_RE.search(stripped_line):
            return default_intro
        if mentioned_product and _CORRUPT_PRODUCT_CLAIM_RE.search(stripped_line):
            return default_intro
        for num_text in _INTRO_INTEGER_RE.findall(stripped_line):
            if int(num_text) != product_count:
                return default_intro
        intro_lines.append(line)

    if not intro_lines:
        return default_intro
    return " ".join(intro_lines)


def _format_low_stock_table(products: Sequence[dict[str, Any]]) -> str:
    """Build a deterministic 4-column Markdown table from verified low-stock ToolMessage rows."""
    lines = [
        "| SKU | Product Name | Stock Qty | Reorder Level |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for item in products:
        lines.append(
            f"| {_format_markdown_cell(item['sku'])} "
            f"| {_format_markdown_cell(item['name'])} "
            f"| {item['stock_qty']} "
            f"| {item['reorder_level']} |"
        )
    return "\n".join(lines)


def _maybe_format_low_stock_response(
    response: Any,
    state_messages: Sequence[AnyMessage],
) -> Any:
    """Replace untrusted low-stock table/list output with verified ToolMessage records."""
    if not isinstance(response, AIMessage) or getattr(response, "tool_calls", None):
        return response

    verified_products = _extract_verified_low_stock_products(state_messages)
    if verified_products is None or not verified_products:
        return response

    draft_text = extract_ai_text(response)
    target_mode = resolve_target_language(_latest_human_text(state_messages))
    intro = _select_low_stock_intro(draft_text, verified_products, target_mode)
    table_md = _format_low_stock_table(verified_products)
    formatted_content = f"{intro}\n\n{table_md}" if intro else table_md

    return AIMessage(
        content=formatted_content,
        id=getattr(response, "id", None),
        response_metadata=dict(getattr(response, "response_metadata", {}) or {}),
    )


def _build_model_messages(
    messages: list[AnyMessage],
    system_prompt: str | None,
) -> list[AnyMessage]:
    """Prepend the domain system instruction without storing duplicates in state."""
    if not system_prompt:
        return list(messages)
    if messages and isinstance(messages[0], SystemMessage):
        return list(messages)
    return [SystemMessage(content=system_prompt), *messages]


def route_tools(state: AgentState) -> Literal["tools", "__end__"]:
    """Route to the tool node when the latest AIMessage requests tool calls, else END."""
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    if isinstance(last_message, AIMessage) and bool(last_message.tool_calls):
        return "tools"
    return END


def create_stock_graph(
    model: Any,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    system_prompt: str | None = SYSTEM_PROMPT,
) -> CompiledStateGraph:
    """Build and compile the custom Botivate Stock Helper StateGraph.

    Args:
        model: Chat model supporting LangChain tool calling via ``bind_tools``.
        checkpointer: Optional LangGraph checkpointer for conversation persistence.
        system_prompt: System instruction enforcing inventory-domain boundaries.

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for invocation.
    """
    if model is None or not hasattr(model, "bind_tools") or not callable(model.bind_tools):
        raise TypeError("model must implement a callable bind_tools(tools) method.")

    model_with_tools = model.bind_tools(STOCK_TOOLS)
    correction_invoker = (
        model if hasattr(model, "invoke") and callable(model.invoke) else model_with_tools
    )

    def agent_node(state: AgentState) -> dict[str, list[AnyMessage]]:
        """Invoke the tool-bound chat model with system rules and conversation history."""
        prompt_messages = _build_model_messages(state["messages"], system_prompt)
        response = model_with_tools.invoke(prompt_messages)
        script_validated = _maybe_correct_script_response(
            response,
            state["messages"],
            correction_invoker,
            system_prompt,
        )
        validated = _maybe_format_low_stock_response(script_validated, state["messages"])
        return {"messages": [validated]}

    tool_node = ToolNode(STOCK_TOOLS)

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_tools,
        {
            "tools": "tools",
            END: END,
        },
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)

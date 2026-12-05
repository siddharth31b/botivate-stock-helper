"""Streamlit chat interface for the Botivate Stock Helper AI Agent."""

from __future__ import annotations

import logging
import uuid
from collections.abc import MutableMapping, Sequence
from typing import Any

import streamlit as st
from langgraph.graph.state import CompiledStateGraph

import agent.runtime as agent_runtime
import agent.service as agent_service
from agent.llm import GroqConfigurationError
from agent.service import ChatServiceError, ChatTurnResult

logger = logging.getLogger(__name__)

APP_TITLE = "Botivate Stock Helper"
APP_SUBTITLE = "AI-powered Inventory Management Assistant"

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "What is the stock of Ball Bearing 6205?",
    "Show me all low-stock products.",
    "Is V-Belt A42 available in quantity 20?",
    "Which products need restocking?",
)

WELCOME_MESSAGE = (
    "Welcome to **Botivate Stock Helper**. I can check product prices and stock levels, "
    "verify stock availability for specific order quantities, and list low-stock items that "
    "need restocking. Ask a question below or pick an example to get started."
)


def generate_thread_id() -> str:
    """Create a unique conversation thread identifier."""
    return str(uuid.uuid4())


def init_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Ensure required chat session state keys exist without overwriting active history."""
    if "thread_id" not in session_state or not str(session_state["thread_id"]).strip():
        session_state["thread_id"] = generate_thread_id()
    if "messages" not in session_state or not isinstance(session_state["messages"], list):
        session_state["messages"] = []
    if "pending_prompt" not in session_state:
        session_state["pending_prompt"] = None


def reset_conversation(session_state: MutableMapping[str, Any]) -> str:
    """Clear displayed history and assign a brand-new conversation thread ID."""
    previous_id = session_state.get("thread_id")
    new_id = generate_thread_id()
    while new_id == previous_id:
        new_id = generate_thread_id()
    session_state["thread_id"] = new_id
    session_state["messages"] = []
    session_state["pending_prompt"] = None
    return new_id


@st.cache_resource(show_spinner=False)
def get_cached_stock_graph() -> CompiledStateGraph:
    """Create and reuse one compiled LangGraph runtime and MemorySaver across reruns."""
    return agent_runtime.create_stock_runtime()


_SAFE_SERVICE_ERROR_MESSAGES: dict[str, str] = {
    "rate_limit": (
        "Groq API rate limit or quota has been exceeded. Please wait briefly before retrying, "
        "or check your Groq usage limits and model configuration."
    ),
    "auth_error": (
        "Groq API authentication failed. Please check your local API key configuration."
    ),
    "model_not_found": (
        "The configured Groq model is unavailable or invalid. "
        "Please check your local model configuration."
    ),
    "network_error": (
        "Unable to reach the Groq API due to a network or timeout issue. "
        "Please check your connection and try again."
    ),
    "server_error": (
        "Groq API is temporarily experiencing a server error. Please try again shortly."
    ),
    "empty_response": (
        "The assistant returned an empty response. Please try rephrasing your question."
    ),
}


def format_safe_error(exc: Exception) -> str:
    """Convert internal exceptions into safe user-facing messages without leaking secrets."""
    if isinstance(exc, ValueError):
        return "Please enter a valid non-empty question."
    if isinstance(exc, GroqConfigurationError):
        return (
            "The AI assistant is currently unavailable due to missing or invalid model "
            "configuration. Please verify your local setup and try again."
        )
    if isinstance(exc, ChatServiceError):
        return _SAFE_SERVICE_ERROR_MESSAGES.get(
            getattr(exc, "error_code", "service_error"),
            "Unable to complete your inventory request right now. Please try again in a moment.",
        )
    return "An unexpected error occurred while processing your request. Please try again."


def format_tools_used(tools_used: Sequence[str]) -> str:
    """Format deduplicated executed tool names for compact display below an answer."""
    clean_tools = [str(name).strip() for name in tools_used if isinstance(name, str) and name.strip()]
    if not clean_tools:
        return ""
    label = "Tool used" if len(clean_tools) == 1 else "Tools used"
    return f"🔧 {label}: {', '.join(clean_tools)}"


def _render_tools_used(tools_used: Sequence[str]) -> None:
    """Render compact tool attribution caption beneath an assistant answer when tools ran."""
    formatted = format_tools_used(tools_used)
    if formatted:
        st.caption(formatted)


def send_chat_turn(
    prompt: str,
    session_state: MutableMapping[str, Any],
    graph: CompiledStateGraph | None = None,
) -> tuple[bool, ChatTurnResult | str]:
    """Send a user prompt through agent.service and return structured turn metadata or a safe error."""
    init_session_state(session_state)
    clean_prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not clean_prompt:
        return False, "Please enter a valid non-empty question."

    thread_id = str(session_state["thread_id"])
    try:
        active_graph = get_cached_stock_graph() if graph is None else graph
        default_chat = getattr(agent_service, "_DEFAULT_CHAT_FN", None)
        default_meta = getattr(agent_service, "_DEFAULT_CHAT_WITH_METADATA_FN", None)
        if (
            default_chat is not None
            and agent_service.chat is not default_chat
            and agent_service.chat_with_metadata is default_meta
        ):
            raw_reply = agent_service.chat(clean_prompt, thread_id=thread_id, graph=active_graph)
            if isinstance(raw_reply, ChatTurnResult):
                return True, raw_reply
            return True, ChatTurnResult(reply=str(raw_reply), tools_used=())

        result = agent_service.chat_with_metadata(
            clean_prompt, thread_id=thread_id, graph=active_graph
        )
        if isinstance(result, ChatTurnResult):
            return True, result
        return True, ChatTurnResult(reply=str(result), tools_used=())
    except Exception as exc:
        if not isinstance(exc, (ValueError, GroqConfigurationError, ChatServiceError)):
            logger.error(
                "Unexpected chat UI error (%s) on thread=%s",
                type(exc).__name__,
                thread_id,
            )
        return False, format_safe_error(exc)


def _apply_responsive_styles() -> None:
    """Apply clean, responsive spacing that adapts to light/dark themes and screen sizes."""
    st.markdown(
        """
        <style>
        [data-testid="stAppScrollToBottomContainer"] {
            scrollbar-gutter: stable;
        }
        .block-container {
            max-width: 860px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .botivate-status {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            min-height: 1.5rem;
            opacity: 0.85;
        }
        .botivate-spinner {
            width: 0.95rem;
            height: 0.95rem;
            border: 2px solid rgba(128, 128, 128, 0.35);
            border-top-color: currentColor;
            border-radius: 50%;
            animation: botivate-spin 0.75s linear infinite;
            flex-shrink: 0;
        }
        @keyframes botivate-spin {
            to {
                transform: rotate(360deg);
            }
        }
        @media (max-width: 640px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(session_state: MutableMapping[str, Any]) -> None:
    """Render branding, New Chat action, capabilities summary, and active thread ID."""
    with st.sidebar:
        st.header(APP_TITLE)
        st.caption(APP_SUBTITLE)

        if st.button("New Chat", key="new_chat_btn", type="primary", use_container_width=True):
            reset_conversation(session_state)
            st.rerun()

        st.divider()
        st.subheader("What I Can Help With")
        st.markdown(
            "- Look up product prices, SKUs, and stock quantities\n"
            "- Check availability for requested order quantities\n"
            "- List low-stock products below reorder thresholds\n"
            "- Answer contextual follow-up questions in the same chat"
        )

        short_thread = str(session_state.get("thread_id", ""))[:8]
        if short_thread:
            st.divider()
            st.caption(f"Active thread: `{short_thread}...`")


def _render_empty_state(session_state: MutableMapping[str, Any]) -> None:
    """Render welcome message and empty-state starter suggestions."""
    with st.chat_message("assistant"):
        st.markdown(WELCOME_MESSAGE)

    st.markdown("#### Try asking")
    cols = st.columns(2)
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        with cols[idx % 2]:
            if st.button(
                question,
                key=f"empty_example_{idx}",
                use_container_width=True,
            ):
                session_state["pending_prompt"] = question
                st.rerun()


def _process_prompt(prompt: str, session_state: MutableMapping[str, Any]) -> None:
    """Append user prompt, invoke the assistant safely, and display the response in-place."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        return

    session_state["messages"].append({"role": "user", "content": clean_prompt})
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        response_slot = st.empty()
        response_slot.markdown(
            '<div class="botivate-status" role="status" aria-live="polite">'
            '<span class="botivate-spinner" aria-hidden="true"></span>'
            "<span>Checking inventory...</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        ok, outcome = send_chat_turn(clean_prompt, session_state)

        if ok:
            turn = (
                outcome
                if isinstance(outcome, ChatTurnResult)
                else ChatTurnResult(reply=str(outcome))
            )
            response_slot.markdown(turn.reply)
            _render_tools_used(turn.tools_used)
            session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": turn.reply,
                    "tools_used": list(turn.tools_used),
                }
            )
        else:
            session_state["messages"].pop()
            response_slot.error(str(outcome))


def main() -> None:
    """Configure and render the Streamlit chat interface."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📦",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _apply_responsive_styles()
    init_session_state(st.session_state)

    _render_sidebar(st.session_state)

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    # Register chat_input in the bottom container before any blocking LLM call.
    user_input = st.chat_input("Ask about product stock, prices, availability, or restocking...")
    queued_prompt = st.session_state.get("pending_prompt")
    if queued_prompt:
        st.session_state["pending_prompt"] = None
    active_prompt = str(queued_prompt) if queued_prompt else user_input

    messages: list[dict[str, str]] = st.session_state["messages"]
    empty_slot = st.empty()
    chat_container = st.container()

    if not messages and not active_prompt:
        with empty_slot.container():
            _render_empty_state(st.session_state)
    else:
        empty_slot.empty()

    with chat_container:
        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_tools_used(msg.get("tools_used") or ())

        if active_prompt:
            _process_prompt(active_prompt, st.session_state)


if __name__ == "__main__":
    main()

"""Conversation service for multi-turn Botivate Stock Helper interactions."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from agent.graph import extract_ai_text, extract_current_turn_messages
from agent.llm import GroqConfigurationError, classify_groq_error, redact_secrets
from agent.runtime import create_stock_runtime
from agent.tracing import collect_sensitive_env_secrets, configure_langsmith_tracing

logger = logging.getLogger(__name__)

_RUNTIME_LOCK = threading.Lock()
_DEFAULT_GRAPH: CompiledStateGraph | None = None


class ChatServiceError(RuntimeError):
    """Raised when the agent graph fails to process a conversation turn."""

    def __init__(self, message: str, *, error_code: str = "service_error") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured response and tool metadata for a single conversation turn."""

    reply: str
    tools_used: tuple[str, ...] = ()


def _get_default_graph() -> CompiledStateGraph:
    """Lazily create and reuse a single compiled runtime with MemorySaver."""
    global _DEFAULT_GRAPH
    if _DEFAULT_GRAPH is None:
        with _RUNTIME_LOCK:
            if _DEFAULT_GRAPH is None:
                _DEFAULT_GRAPH = create_stock_runtime()
    return _DEFAULT_GRAPH


def reset_default_graph() -> None:
    """Clear the cached default runtime (intended for tests and resets)."""
    global _DEFAULT_GRAPH
    with _RUNTIME_LOCK:
        _DEFAULT_GRAPH = None


def _extract_latest_ai_text(state: dict[str, Any]) -> str:
    """Extract the clean text reply from the latest AIMessage in graph state."""
    messages = state.get("messages")
    if not isinstance(messages, list):
        raise ChatServiceError(
            "Graph returned an invalid state without a messages list.",
            error_code="service_error",
        )

    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            extracted = extract_ai_text(msg)
            if extracted:
                return extracted

            logger.warning(
                "Assistant returned empty text content (response_metadata=%s).",
                getattr(msg, "response_metadata", {}),
            )
            raise ChatServiceError(
                "Assistant returned an empty response.",
                error_code="empty_response",
            )

    raise ChatServiceError(
        "Graph execution completed without an assistant response.",
        error_code="empty_response",
    )


def _extract_current_turn_tools(state: dict[str, Any]) -> tuple[str, ...]:
    """Return deduplicated executed tool names for only the latest user turn in order."""
    messages = state.get("messages")
    if not isinstance(messages, list):
        return ()

    current_turn_msgs = extract_current_turn_messages(messages)

    call_id_to_name: dict[str, str] = {}
    tools_used: list[str] = []
    seen: set[str] = set()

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
            if tool_name and tool_name not in seen:
                seen.add(tool_name)
                tools_used.append(tool_name)

    return tuple(tools_used)


def _snapshot_message_ids(graph: Any, config: dict[str, Any]) -> set[str] | None:
    """Return existing checkpointed message IDs for a thread if checkpointer is active."""
    if not getattr(graph, "checkpointer", None):
        return None
    if not hasattr(graph, "get_state") or not callable(graph.get_state):
        return None
    try:
        snapshot = graph.get_state(config)
        values = getattr(snapshot, "values", None) or {}
        return {
            msg.id
            for msg in values.get("messages", [])
            if getattr(msg, "id", None) is not None
        }
    except Exception as snapshot_exc:
        logger.warning(
            "Failed to snapshot pre-turn message IDs on thread=%s (%s); "
            "failed-turn rollback will be skipped if this turn fails",
            (config.get("configurable") or {}).get("thread_id"),
            type(snapshot_exc).__name__,
        )
        return None


def _rollback_failed_turn(
    graph: Any,
    config: dict[str, Any],
    pre_turn_ids: set[str] | None,
) -> None:
    """Remove messages added during a failed turn without erasing prior thread history."""
    if pre_turn_ids is None or not getattr(graph, "checkpointer", None):
        return
    if not hasattr(graph, "get_state") or not hasattr(graph, "update_state"):
        return
    try:
        post_snapshot = graph.get_state(config)
        values = getattr(post_snapshot, "values", None) or {}
        added_ids = [
            msg.id
            for msg in values.get("messages", [])
            if getattr(msg, "id", None) is not None and msg.id not in pre_turn_ids
        ]
        if added_ids:
            graph.update_state(
                config,
                {"messages": [RemoveMessage(id=msg_id) for msg_id in added_ids]},
                as_node="agent",
            )
    except Exception as rollback_exc:
        logger.warning(
            "Failed to roll back incomplete turn on thread=%s (%s)",
            config.get("configurable", {}).get("thread_id"),
            type(rollback_exc).__name__,
        )


def chat_with_metadata(
    message: str,
    thread_id: str,
    graph: CompiledStateGraph | None = None,
) -> ChatTurnResult:
    """Send a user message for a thread_id and return reply text plus executed tool names.

    Args:
        message: Non-empty user prompt text.
        thread_id: Non-empty conversation identifier passed to LangGraph's
            ``configurable.thread_id`` for checkpointed memory isolation.
        graph: Optional compiled LangGraph runtime. When omitted, reuses a lazily
            initialized runtime created by ``create_stock_runtime()``.

    Returns:
        A ``ChatTurnResult`` containing the assistant's text reply and the deduplicated
        tool names executed during this turn in execution order.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Validation error: message must be a non-empty string.")

    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("Validation error: thread_id must be a non-empty string.")

    clean_message = message.strip()
    clean_thread_id = thread_id.strip()
    config: dict[str, Any] = {"configurable": {"thread_id": clean_thread_id}}

    active_graph: Any = None
    pre_turn_ids: set[str] | None = None
    try:
        configure_langsmith_tracing()
        active_graph = _get_default_graph() if graph is None else graph
        pre_turn_ids = _snapshot_message_ids(active_graph, config)
        result = active_graph.invoke(
            {"messages": [HumanMessage(content=clean_message)]},
            config=config,
        )
        reply = _extract_latest_ai_text(result)
        tools_used = _extract_current_turn_tools(result)
        return ChatTurnResult(reply=reply, tools_used=tools_used)
    except ValueError:
        _rollback_failed_turn(active_graph, config, pre_turn_ids)
        raise
    except GroqConfigurationError as exc:
        _rollback_failed_turn(active_graph, config, pre_turn_ids)
        safe_exc = redact_secrets(str(exc), collect_sensitive_env_secrets())
        logger.error("Chat configuration error on thread=%s: %s", clean_thread_id, safe_exc)
        raise
    except ChatServiceError as exc:
        _rollback_failed_turn(active_graph, config, pre_turn_ids)
        safe_exc = redact_secrets(str(exc), collect_sensitive_env_secrets())
        logger.error(
            "Chat service error [%s] on thread=%s: %s",
            exc.error_code,
            clean_thread_id,
            safe_exc,
        )
        raise
    except Exception as exc:
        _rollback_failed_turn(active_graph, config, pre_turn_ids)
        raw_key = os.getenv("GROQ_API_KEY")
        sensitive_secrets = collect_sensitive_env_secrets()
        error_code, safe_diagnostic = classify_groq_error(
            exc, raw_key, extra_secrets=sensitive_secrets
        )
        safe_raw = redact_secrets(str(exc), sensitive_secrets)
        logger.error(
            "Chat failed [%s] on thread=%s (%s): %s | detail=%s",
            error_code,
            clean_thread_id,
            type(exc).__name__,
            safe_diagnostic,
            safe_raw,
        )
        raise ChatServiceError(safe_diagnostic, error_code=error_code) from None


def chat(
    message: str,
    thread_id: str,
    graph: CompiledStateGraph | None = None,
) -> str:
    """Send a user message for a given thread_id and return the assistant reply."""
    return chat_with_metadata(message, thread_id=thread_id, graph=graph).reply


_DEFAULT_CHAT_FN = chat
_DEFAULT_CHAT_WITH_METADATA_FN = chat_with_metadata

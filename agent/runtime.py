"""Application runtime wiring connecting Groq, StateGraph, and MemorySaver."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent.graph import create_stock_graph
from agent.llm import create_groq_model
from agent.tracing import configure_langsmith_tracing


def create_memory_saver() -> MemorySaver:
    """Create a reusable in-memory LangGraph checkpointer for conversation state."""
    return MemorySaver()


def create_stock_runtime(
    model: Any | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Initialize tracing config, Groq, MemorySaver, and compiled stock StateGraph.

    Args:
        model: Optional pre-built chat model (primarily for testing or custom injection).
            When omitted, creates the configured Groq model via ``create_groq_model()``.
        checkpointer: Optional LangGraph checkpointer. When omitted, creates a
            reusable ``MemorySaver`` instance for multi-turn conversation memory.

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for multi-turn invocation.
    """
    configure_langsmith_tracing()
    resolved_model = create_groq_model() if model is None else model
    resolved_checkpointer = create_memory_saver() if checkpointer is None else checkpointer
    return create_stock_graph(model=resolved_model, checkpointer=resolved_checkpointer)

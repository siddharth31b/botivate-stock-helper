"""LangGraph conversation state schema for Botivate Stock Helper."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Typed conversation state passed between nodes in the stock helper StateGraph.

    Uses LangGraph's ``add_messages`` reducer so ``HumanMessage``, ``AIMessage``,
    and ``ToolMessage`` instances are appended cleanly across agent and tool turns.
    """

    messages: Annotated[list[AnyMessage], add_messages]

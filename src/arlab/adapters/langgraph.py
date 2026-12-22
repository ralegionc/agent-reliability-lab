"""LangGraph adapter.

LangGraph binds tools at graph-construction time, so to keep fault injection
live the adapter takes a **graph factory** — a callable that receives the bridged
tools and returns a compiled graph. The factory is invoked once per attempt with
a freshly-wrapped registry, which is what makes each attempt independently
faultable.

Passing an already-compiled ``graph`` also works, but then the graph owns its own
tools and the harness can only measure the agent end-to-end (no injection). The
adapter says so explicitly rather than quietly reporting misleading numbers.

Usage::

    from langgraph.prebuilt import create_react_agent
    from arlab.adapters import LangGraphAgent

    agent = LangGraphAgent(
        graph_factory=lambda tools: create_react_agent(model, tools),
        name="my-langgraph-agent",
    )

Conversations: the graph is built once per conversation and reused for its turns.
If it was compiled with a checkpointer, each turn sends only the new user message
under a ``thread_id`` unique to the conversation, and LangGraph keeps the memory.
Otherwise the adapter carries the returned ``messages`` (tool results included)
into the next turn itself. For graphs with a different input schema, name the key
that should receive the transcript with ``history_key``.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from ..agent import AgentContext, AgentResult, BaseAgent
from .bridge import to_langchain_tools

_GRAPH = "arlab.langgraph.graph"
_MESSAGES = "arlab.langgraph.messages"


class LangGraphAgent(BaseAgent):
    """Wrap a LangGraph graph so `arlab` can evaluate it."""

    def __init__(
        self,
        graph: Any = None,
        graph_factory: Callable[[list[Any]], Any] | None = None,
        name: str = "langgraph-agent",
        input_key: str = "messages",
        output_extractor: Callable[[Any], Any] | None = None,
        config: dict[str, Any] | None = None,
        history_key: str | None = None,
    ):
        if graph is None and graph_factory is None:
            raise ValueError("provide either `graph` or `graph_factory`")
        if graph is not None and graph_factory is None:
            warnings.warn(
                "LangGraphAgent was given a pre-compiled graph, so its tools bypass "
                "arlab's registry: fault injection and tool tracing will NOT apply. "
                "Pass `graph_factory` to enable them.",
                UserWarning,
                stacklevel=2,
            )
        self.graph = graph
        self.graph_factory = graph_factory
        self.name = name
        self.input_key = input_key
        self.output_extractor = output_extractor or extract_last_message
        self.config = config or {}
        self.history_key = history_key

    def run(self, ctx: AgentContext) -> AgentResult:
        graph = self.graph
        if self.graph_factory is not None:
            # Build once per conversation, so the current (possibly faulted) registry
            # is used and an in-memory checkpointer survives between turns.
            graph = ctx.state.get(_GRAPH)
            if graph is None:
                graph = self.graph_factory(to_langchain_tools(ctx.tools))
                ctx.state[_GRAPH] = graph

        config = self.config
        remembers = getattr(graph, "checkpointer", None) not in (None, False)
        if remembers:
            # Always our own thread: a fixed thread_id would leak memory across attempts.
            configurable = {**config.get("configurable", {}), "thread_id": ctx.conversation_id}
            config = {**config, "configurable": configurable}

        payload = self._build_input(ctx, remembers)
        state = graph.invoke(payload, **({"config": config} if config else {}))
        if isinstance(state, dict) and self.input_key == "messages" and not remembers:
            ctx.state[_MESSAGES] = state.get("messages")
        return AgentResult(answer=self.output_extractor(state), metadata={"state_keys":
                           list(state) if isinstance(state, dict) else []})

    def _build_input(self, ctx: AgentContext, remembers: bool) -> Any:
        if self.input_key == "messages":
            new = {"role": "user", "content": str(ctx.task_input)}
            if remembers:
                return {"messages": [new]}
            return {"messages": [*self._carried(ctx), new]}
        payload = {self.input_key: ctx.task_input}
        if self.history_key:
            payload[self.history_key] = ctx.history
        return payload

    @staticmethod
    def _carried(ctx: AgentContext) -> list[Any]:
        """Earlier messages: the graph's own if it returned the full list, else ours.

        Some graphs return only the new reply; carrying that alone would drop the
        user's side of the conversation.
        """
        own = ctx.state.get(_MESSAGES) or []
        return list(own) if len(own) >= len(ctx.history) else ctx.history


def extract_last_message(state: Any) -> Any:
    """Best-effort extraction of the final assistant message from graph state."""
    if isinstance(state, dict):
        messages = state.get("messages")
        if messages:
            last = messages[-1]
            for attr in ("content", "text"):
                if hasattr(last, attr):
                    return getattr(last, attr)
            if isinstance(last, dict):
                return last.get("content", last)
            return last
        for key in ("output", "answer", "result", "response"):
            if key in state:
                return state[key]
    return state

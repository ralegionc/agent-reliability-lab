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
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from ..agent import AgentContext, AgentResult, BaseAgent
from .bridge import to_langchain_tools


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

    def run(self, ctx: AgentContext) -> AgentResult:
        graph = self.graph
        if self.graph_factory is not None:
            # Rebuild per attempt so the current (possibly faulted) registry is used.
            graph = self.graph_factory(to_langchain_tools(ctx.tools))

        payload = self._build_input(ctx.task_input)
        state = graph.invoke(payload, **({"config": self.config} if self.config else {}))
        return AgentResult(answer=self.output_extractor(state), metadata={"state_keys":
                           list(state) if isinstance(state, dict) else []})

    def _build_input(self, task_input: Any) -> Any:
        if self.input_key == "messages":
            return {"messages": [{"role": "user", "content": str(task_input)}]}
        return {self.input_key: task_input}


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

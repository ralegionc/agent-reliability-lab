"""Tool abstraction.

An agent under test does its work by calling :class:`Tool` objects from a
:class:`ToolRegistry`. Because every call routes through ``Tool.__call__``, the
harness gets a single choke point to trace calls and to inject faults, without
the agent code needing to know either is happening.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .tracing import Tracer


@dataclass
class Tool:
    """A named, callable capability exposed to an agent.

    ``fn`` is the real implementation. ``cost_usd`` and token attributes are
    recorded on the span so cost/latency scorers have something to aggregate.
    """

    name: str
    fn: Callable[..., Any]
    description: str = ""
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0

    def __call__(self, *args: Any, _tracer: Tracer | None = None, **kwargs: Any) -> Any:
        if _tracer is None:
            return self.fn(*args, **kwargs)
        with _tracer.span(self.name, kind="tool") as span:
            span.input = {"args": list(args), "kwargs": kwargs}
            span.cost_usd = self.cost_usd
            span.tokens_in = self.tokens_in
            span.tokens_out = self.tokens_out
            result = self.fn(*args, **kwargs)
            span.output = result
            return result


class ToolRegistry:
    """A bag of tools bound to a single tracer for the duration of one run."""

    def __init__(self, tracer: Tracer | None = None):
        self._tools: dict[str, Tool] = {}
        self._tracer = tracer
        self.call_count: int = 0

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def add(self, name: str, fn: Callable[..., Any], **kwargs: Any) -> Tool:
        tool = Tool(name=name, fn=fn, **kwargs)
        self.register(tool)
        return tool

    def bind(self, tracer: Tracer) -> ToolRegistry:
        self._tracer = tracer
        return self

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name!r} (have: {self.names()})")
        self.call_count += 1
        return self._tools[name](*args, _tracer=self._tracer, **kwargs)

"""Tracing primitives.

Every tool call an agent makes is recorded as a :class:`Span`. The full ordered
list of spans for a single task run is a :class:`Trace`. Traces are what the
scorers consume, so keeping this record accurate is the backbone of the whole
harness.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    """A single recorded operation (usually a tool call) inside a task run."""

    name: str
    kind: str = "tool"  # "tool" | "llm" | "agent" | "error"
    input: Any = None
    output: Any = None
    error: str | None = None
    started_at: float = 0.0
    ended_at: float = 0.0
    # Optional accounting; agents/tools may populate these.
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return max(0.0, (self.ended_at - self.started_at) * 1000.0)

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "input": _safe(self.input),
            "output": _safe(self.output),
            "error": self.error,
            "latency_ms": round(self.latency_ms, 3),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "attributes": self.attributes,
        }


@dataclass
class Trace:
    """Ordered record of everything that happened during one task run."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spans: list[Span] = field(default_factory=list)
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float = 0.0

    def add(self, span: Span) -> None:
        self.spans.append(span)

    def finish(self) -> None:
        self.ended_at = time.perf_counter()

    # -- convenient aggregates the scorers lean on --------------------------
    @property
    def wall_ms(self) -> float:
        end = self.ended_at or time.perf_counter()
        return max(0.0, (end - self.started_at) * 1000.0)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.spans)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens_in + s.tokens_out for s in self.spans)

    @property
    def tool_calls(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "tool"]

    @property
    def errors(self) -> list[Span]:
        return [s for s in self.spans if not s.ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "wall_ms": round(self.wall_ms, 3),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_tokens": self.total_tokens,
            "spans": [s.to_dict() for s in self.spans],
        }


class Tracer:
    """Context-manager based span recorder handed to tools at call time."""

    def __init__(self, trace: Trace):
        self._trace = trace

    def span(self, name: str, kind: str = "tool", **attributes: Any) -> _SpanCtx:
        return _SpanCtx(self._trace, name, kind, attributes)


class _SpanCtx:
    def __init__(self, trace: Trace, name: str, kind: str, attributes: dict[str, Any]):
        self._trace = trace
        self._span = Span(name=name, kind=kind, attributes=attributes)

    def __enter__(self) -> Span:
        self._span.started_at = time.perf_counter()
        return self._span

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._span.ended_at = time.perf_counter()
        if exc is not None:
            self._span.error = f"{exc_type.__name__}: {exc}"
        self._trace.add(self._span)
        return False  # never swallow exceptions


def _safe(value: Any) -> Any:
    """Best-effort JSON-friendly rendering for arbitrary tool payloads."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in list(value.items())[:50]}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in list(value)[:50]]
    return repr(value)[:500]

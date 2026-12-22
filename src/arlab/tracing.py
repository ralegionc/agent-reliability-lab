"""Tracing primitives.

Every tool call an agent makes is recorded as a :class:`Span`. The full ordered
list of spans for a single task run is a :class:`Trace`. Traces are what the
scorers consume, so keeping this record accurate is the backbone of the whole
harness.
"""
from __future__ import annotations

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# (tracer run id, span id) of the span currently open in this context. A context
# variable rather than a stack on the tracer, so tools a framework runs in
# parallel become siblings instead of nesting inside each other.
_open_span: ContextVar[tuple[str, str] | None] = ContextVar("arlab_open_span", default=None)


@dataclass
class Span:
    """A single recorded operation (usually a tool call) inside a task run."""

    name: str
    # "tool" | "llm" | "agent" | "error" | "conversation" | "fault"
    kind: str = "tool"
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
    # 1-based conversation turn (None for spans that cover the whole conversation).
    turn: int | None = None
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parent_id: str | None = None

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
            "turn": self.turn,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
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

    def in_turn(self, turn: int) -> list[Span]:
        return [s for s in self.spans if s.turn == turn]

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
        # Set by the runner before each turn; stamped on every span opened after.
        self.turn: int | None = None
        # Parent for spans opened on a thread that did not inherit our context.
        self._root_id: str | None = None

    def span(self, name: str, kind: str = "tool", **attributes: Any) -> _SpanCtx:
        return _SpanCtx(self, name, kind, attributes)

    def record(self, span: Span) -> Span:
        """Add an instantaneous span, placed in the current turn and parent."""
        self._place(span)
        span.started_at = span.ended_at = time.perf_counter()
        self._trace.add(span)
        return span

    def _place(self, span: Span) -> None:
        span.turn = self.turn
        current = _open_span.get()
        inherited = current is not None and current[0] == self._trace.run_id
        span.parent_id = current[1] if inherited else self._root_id


class _SpanCtx:
    def __init__(self, tracer: Tracer, name: str, kind: str, attributes: dict[str, Any]):
        self._tracer = tracer
        self._trace = tracer._trace
        self._span = Span(name=name, kind=kind, attributes=attributes)

    def __enter__(self) -> Span:
        self._tracer._place(self._span)
        self._token = _open_span.set((self._trace.run_id, self._span.span_id))
        self._outer_root = self._tracer._root_id
        if self._span.kind in ("agent", "conversation"):
            self._tracer._root_id = self._span.span_id
        self._span.started_at = time.perf_counter()
        return self._span

    def __exit__(self, exc_type, exc, tb) -> bool:
        _open_span.reset(self._token)
        if self._span.kind in ("agent", "conversation"):
            self._tracer._root_id = self._outer_root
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

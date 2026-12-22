"""Agent interface.

The harness treats an agent as a black box that receives a task input plus a
:class:`~arlab.tools.ToolRegistry` and returns an answer. You adapt your own
agent (LangGraph, CrewAI, a raw OpenAI loop, whatever) by subclassing
:class:`Agent` or wrapping a function with :func:`function_agent`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .tools import ToolRegistry


@dataclass
class ConversationState:
    """What survives from one turn to the next. Fresh for every attempt.

    ``history`` is the visible transcript (``{"role", "content"}`` messages, the
    shape chat models and frameworks already take). ``state`` is the agent's own
    scratchpad. Faults may damage both between turns.
    """

    conversation_id: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentContext:
    """Everything an agent is given for one turn (a single-shot task is one turn).

    Agent objects are shared between attempts, so conversation memory belongs in
    ``state``, never on ``self``.
    """

    task_input: Any
    tools: ToolRegistry
    metadata: dict[str, Any] = field(default_factory=dict)
    turn: int = 1
    history: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    conversation_id: str = ""


@dataclass
class AgentResult:
    """What an agent returns. ``answer`` is scored; the rest is optional."""

    answer: Any
    intermediate: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    """Structural type for anything the runner can drive."""

    name: str

    def run(self, ctx: AgentContext) -> AgentResult:  # pragma: no cover - protocol
        ...


class BaseAgent:
    """Convenience base class with a ``name`` attribute."""

    name: str = "agent"

    def run(self, ctx: AgentContext) -> AgentResult:  # pragma: no cover - abstract
        raise NotImplementedError


def function_agent(fn: Callable[[AgentContext], Any], name: str = "fn-agent") -> BaseAgent:
    """Wrap a plain function ``ctx -> answer`` (or ``-> AgentResult``) as an Agent."""

    class _FnAgent(BaseAgent):
        pass

    agent = _FnAgent()
    agent.name = name

    def run(ctx: AgentContext) -> AgentResult:
        out = fn(ctx)
        return out if isinstance(out, AgentResult) else AgentResult(answer=out)

    agent.run = run  # type: ignore[method-assign]
    return agent

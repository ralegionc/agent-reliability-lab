"""The runner: drive an agent across a suite and collect results.

For each task the runner builds a fresh tracer + tool registry, runs the agent
(optionally multiple times to measure flakiness), applies the task's checks,
and packages everything into a :class:`TaskResult`. Fault injection is applied
here by transforming the tool registry before the agent sees it.

A task is a script of one or more user turns. All turns of an attempt share one
registry, one trace and one :class:`~arlab.agent.ConversationState`; the runner
sends them in order, carrying the transcript and the agent's state forward.
"""
from __future__ import annotations

import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent, AgentContext, AgentResult, ConversationState
from .task import CheckResult, Suite, Task
from .tools import ToolRegistry
from .tracing import Span, Trace, Tracer

# A fault policy takes the base registry + tracer and returns a wrapped registry.
FaultPolicy = Callable[[ToolRegistry, Tracer], ToolRegistry]
# A tool factory builds a fresh registry per run (tools may hold state).
ToolFactory = Callable[[], ToolRegistry]


@dataclass
class TurnResult:
    """What happened in one turn of an attempt."""

    index: int  # 1-based
    input: Any = None
    answer: Any = None
    # Every check that is about this turn, whether declared on the turn or not.
    checks: list[tuple[str, CheckResult]] = field(default_factory=list)
    reached: bool = False  # False when an earlier turn crashed
    crashed: bool = False

    @property
    def passed(self) -> bool:
        """Reached, did not crash, and no check blames it.

        A turn without expectations passes by surviving.
        """
        return self.reached and not self.crashed and all(c.passed for _, c in self.checks)


@dataclass
class Attempt:
    """One execution of the agent against one task."""

    answer: Any = None
    trace: Trace = field(default_factory=Trace)
    checks: list[tuple[str, CheckResult]] = field(default_factory=list)
    crashed: bool = False
    error: str | None = None
    # One entry per scripted turn; a single-shot task has exactly one.
    turns: list[TurnResult] = field(default_factory=list)

    @property
    def first_failed_turn(self) -> int | None:
        return next((t.index for t in self.turns if not t.passed), None)

    @property
    def passed(self) -> bool:
        return not self.crashed and bool(self.checks) and all(c.passed for _, c in self.checks)

    @property
    def score(self) -> float:
        if self.crashed or not self.checks:
            return 0.0
        return sum(c.score for _, c in self.checks) / len(self.checks)


@dataclass
class TaskResult:
    task: Task
    attempts: list[Attempt] = field(default_factory=list)
    condition: str = "baseline"  # e.g. "baseline" or "fault:flaky@0.3"

    @property
    def passed(self) -> bool:
        """A task passes a condition only if every attempt passed (strict)."""
        return bool(self.attempts) and all(a.passed for a in self.attempts)

    @property
    def pass_rate(self) -> float:
        if not self.attempts:
            return 0.0
        return sum(1 for a in self.attempts if a.passed) / len(self.attempts)

    @property
    def mean_score(self) -> float:
        if not self.attempts:
            return 0.0
        return sum(a.score for a in self.attempts) / len(self.attempts)

    @property
    def crashed_any(self) -> bool:
        return any(a.crashed for a in self.attempts)

    @property
    def turn_pass_rates(self) -> list[float]:
        """Share of attempts in which each turn passed, in turn order."""
        if not self.attempts:
            return []
        return [
            sum(1 for t in turns if t.passed) / len(turns)
            for turns in zip(*(a.turns for a in self.attempts))
        ]


@dataclass
class RunResult:
    suite_name: str
    agent_name: str
    condition: str
    task_results: list[TaskResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)


def _took_something(span: Span) -> bool:
    """Did an injected fault deprive the agent of something it needed?

    An error, garbage or lost history does. Text appended to a good result does not:
    the answer is still there to be read.
    """
    if not span.attributes.get("fault"):
        return False
    clean = span.attributes.get("clean_output")
    return clean is None or not str(span.output).startswith(clean)


class Runner:
    """Execute an agent over a suite under an optional fault condition."""

    def __init__(
        self,
        tools_factory: ToolFactory,
        repeats: int = 1,
        fault: FaultPolicy | None = None,
        condition: str = "baseline",
    ):
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        self.tools_factory = tools_factory
        self.repeats = repeats
        self.fault = fault
        self.condition = condition

    def run(self, agent: Agent, suite: Suite) -> RunResult:
        # Reset fault RNG so each run is reproducible regardless of prior use.
        if self.fault is not None and hasattr(self.fault, "reset"):
            self.fault.reset()
        self._warn_unreachable_turns(suite)
        result = RunResult(
            suite_name=suite.name, agent_name=agent.name, condition=self.condition
        )
        for task in suite:
            tr = TaskResult(task=task, condition=self.condition)
            for _ in range(self.repeats):
                tr.attempts.append(self._run_once(agent, task))
            result.task_results.append(tr)
        return result

    def _warn_unreachable_turns(self, suite: Suite) -> None:
        """A fault aimed past the end of every script would silently test nothing."""
        longest = max((len(task.script()) for task in suite), default=0)
        for injector in getattr(self.fault, "injectors", [self.fault]):
            turns = getattr(injector, "turns", None)
            if turns and longest and min(turns) > longest:
                warnings.warn(
                    f"condition {self.condition!r} targets turn(s) {sorted(turns)} but the "
                    f"longest task in {suite.name!r} has {longest}; the fault never fires",
                    UserWarning,
                    stacklevel=3,
                )

    def _run_once(self, agent: Agent, task: Task) -> Attempt:
        trace = Trace()
        tracer = Tracer(trace)
        registry = self.tools_factory().bind(tracer)
        if self.fault is not None:
            registry = self.fault(registry, tracer)

        attempt = Attempt(
            trace=trace,
            turns=[TurnResult(index=i, input=turn.input)
                   for i, turn in enumerate(task.script(), start=1)],
        )
        if task.multi_turn:
            with tracer.span(task.id, kind="conversation") as root:
                root.input = [t.input for t in attempt.turns]
                self._converse(agent, attempt, registry, tracer)
                root.output = attempt.answer
        else:
            self._converse(agent, attempt, registry, tracer)
        trace.finish()

        # After a crash the turns before it are still judged on their own checks.
        # Otherwise a bad turn 2 would look healthy just because turn 4 crashed.
        answers = [t.answer for t in attempt.turns if t.reached and not t.crashed]
        attempt.checks = task.evaluate_conversation(
            answers, complete=not attempt.crashed,
            broken_turns={s.turn for s in trace.spans if s.turn and _took_something(s)})
        for name, result in attempt.checks:
            for turn in attempt.turns:
                if turn.index in result.turns:
                    turn.checks.append((name, result))
        return attempt

    def _converse(self, agent: Agent, attempt: Attempt, registry: ToolRegistry,
                  tracer: Tracer) -> None:
        """Send every scripted turn, stopping at the first crash."""
        convo = ConversationState(conversation_id=attempt.trace.run_id)
        before_turn = getattr(self.fault, "before_turn", None)

        for turn in attempt.turns:
            tracer.turn = turn.index
            turn.reached = True
            with tracer.span(agent.name, kind="agent") as span:
                span.input = turn.input
                if before_turn is not None:
                    before_turn(convo, tracer)
                try:
                    out = agent.run(AgentContext(
                        task_input=turn.input,
                        tools=registry,
                        turn=turn.index,
                        history=[dict(m) for m in convo.history],
                        state=convo.state,
                        conversation_id=convo.conversation_id,
                    ))
                    turn.answer = out.answer if isinstance(out, AgentResult) else out
                    span.output = turn.answer
                except Exception as exc:  # agent blew up, that is a reliability signal
                    turn.crashed = attempt.crashed = True
                    attempt.error = f"{type(exc).__name__}: {exc}"
                    tracer.record(
                        Span(name="agent-crash", kind="error", error=attempt.error,
                             attributes={"traceback": traceback.format_exc()[-800:]})
                    )
            if turn.crashed:
                break
            convo.history += [
                {"role": "user", "content": str(turn.input)},
                {"role": "assistant", "content": str(turn.answer)},
            ]
        tracer.turn = None
        if not attempt.crashed:
            attempt.answer = attempt.turns[-1].answer

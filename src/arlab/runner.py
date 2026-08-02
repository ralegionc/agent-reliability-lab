"""The runner: drive an agent across a suite and collect results.

For each task the runner builds a fresh tracer + tool registry, runs the agent
(optionally multiple times to measure flakiness), applies the task's checks,
and packages everything into a :class:`TaskResult`. Fault injection is applied
here by transforming the tool registry before the agent sees it.
"""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent, AgentContext, AgentResult
from .task import CheckResult, Suite, Task
from .tools import ToolRegistry
from .tracing import Span, Trace, Tracer

# A fault policy takes the base registry + tracer and returns a wrapped registry.
FaultPolicy = Callable[[ToolRegistry, Tracer], ToolRegistry]
# A tool factory builds a fresh registry per run (tools may hold state).
ToolFactory = Callable[[], ToolRegistry]


@dataclass
class Attempt:
    """One execution of the agent against one task."""

    answer: Any = None
    trace: Trace = field(default_factory=Trace)
    checks: list[tuple[str, CheckResult]] = field(default_factory=list)
    crashed: bool = False
    error: str | None = None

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


@dataclass
class RunResult:
    suite_name: str
    agent_name: str
    condition: str
    task_results: list[TaskResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)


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
        result = RunResult(
            suite_name=suite.name, agent_name=agent.name, condition=self.condition
        )
        for task in suite:
            tr = TaskResult(task=task, condition=self.condition)
            for _ in range(self.repeats):
                tr.attempts.append(self._run_once(agent, task))
            result.task_results.append(tr)
        return result

    def _run_once(self, agent: Agent, task: Task) -> Attempt:
        trace = Trace()
        tracer = Tracer(trace)
        registry = self.tools_factory().bind(tracer)
        if self.fault is not None:
            registry = self.fault(registry, tracer)

        attempt = Attempt(trace=trace)
        with tracer.span(agent.name, kind="agent") as root:
            root.input = task.input
            try:
                out = agent.run(AgentContext(task_input=task.input, tools=registry))
                answer = out.answer if isinstance(out, AgentResult) else out
                attempt.answer = answer
                root.output = answer
            except Exception as exc:  # agent blew up — that is a reliability signal
                attempt.crashed = True
                attempt.error = f"{type(exc).__name__}: {exc}"
                trace.add(
                    Span(name="agent-crash", kind="error", error=attempt.error,
                         attributes={"traceback": traceback.format_exc()[-800:]})
                )
        trace.finish()

        if not attempt.crashed:
            attempt.checks = task.evaluate(attempt.answer)
        return attempt

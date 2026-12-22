"""Scorecard: run an agent across baseline + fault conditions and aggregate.

This is the object a user actually cares about. It orchestrates the runner over
a matrix of conditions (baseline, plus whatever fault policies were supplied),
scores each, and computes a single headline **reliability score** so results are
comparable across agents and over time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent
from .runner import FaultPolicy, Runner, RunResult, TaskResult, ToolFactory
from .scorers import CONVERSATION_SCORERS, DEFAULT_SCORERS, Metric, Scorer, score_all
from .task import Suite


@dataclass
class ConditionReport:
    condition: str
    run: RunResult
    metrics: list[Metric]

    def metric(self, name: str) -> Metric | None:
        return next((m for m in self.metrics if m.name == name), None)


@dataclass
class Scorecard:
    agent_name: str
    suite_name: str
    conditions: list[ConditionReport] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def reliability_score(self) -> float:
        """Headline 0..100 score blending correctness, robustness and safety.

        Weighted: baseline pass rate (35%), mean recovery under faults (35%),
        crash-freedom (15%), and hallucination-freedom (15%). Designed so an
        agent that only works on the happy path can't score above ~35.
        """
        base = self._get("baseline", "pass_rate")
        recovery = self._mean_over_faults("recovery_rate")
        crash = self._mean_all("crash_rate")
        halluc = self._mean_all("hallucination_proxy")
        score = (
            0.35 * base
            + 0.35 * recovery
            + 0.15 * (1.0 - crash)
            + 0.15 * (1.0 - halluc)
        )
        return round(100.0 * score, 1)

    def grade(self) -> str:
        s = self.reliability_score
        return next(g for t, g in [(90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F")] if s >= t)

    # -- helpers ------------------------------------------------------------
    def _report(self, condition: str) -> ConditionReport | None:
        return next((c for c in self.conditions if c.condition == condition), None)

    def _get(self, condition: str, metric: str) -> float:
        cr = self._report(condition)
        m = cr.metric(metric) if cr else None
        return m.value if m else 0.0

    def _fault_reports(self) -> list[ConditionReport]:
        return [c for c in self.conditions if c.condition != "baseline"]

    def _mean_over_faults(self, metric: str) -> float:
        reps = self._fault_reports()
        if not reps:
            return self._get("baseline", metric) or 1.0
        vals = [(r.metric(metric).value if r.metric(metric) else 0.0) for r in reps]
        return sum(vals) / len(vals)

    def _mean_all(self, metric: str) -> float:
        vals = [(c.metric(metric).value if c.metric(metric) else 0.0) for c in self.conditions]
        return sum(vals) / len(vals) if vals else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "agent": self.agent_name,
            "suite": self.suite_name,
            "reliability_score": self.reliability_score,
            "grade": self.grade(),
            "created_at": self.created_at,
            # Direction/unit per metric so a later `arlab compare` can tell a
            # regression from an improvement without hardcoding metric names.
            "metrics_meta": {
                m.name: {"higher_is_better": m.higher_is_better, "unit": m.unit}
                for c in self.conditions
                for m in c.metrics
            },
            "conditions": [
                {
                    "condition": c.condition,
                    "metrics": {m.name: m.value for m in c.metrics},
                    "metrics_formatted": {m.name: m.formatted() for m in c.metrics},
                    "tasks": [
                        {
                            "id": tr.task.id,
                            "passed": tr.passed,
                            "pass_rate": tr.pass_rate,
                            "mean_score": tr.mean_score,
                            "crashed": tr.crashed_any,
                            "tags": tr.task.tags,
                            **_turns_dict(tr),
                        }
                        for tr in c.run.task_results
                    ],
                }
                for c in self.conditions
            ],
        }


def _turns_dict(tr: TaskResult) -> dict[str, Any]:
    """Per-turn results, present only for multi-turn tasks."""
    if not tr.task.multi_turn:
        return {}
    return {
        "turns": [
            {"turn": i, "passed": rate == 1.0, "pass_rate": rate}
            for i, rate in enumerate(tr.turn_pass_rates, start=1)
        ]
    }


def evaluate(
    agent: Agent,
    suite: Suite,
    tools_factory: ToolFactory,
    faults: dict[str, FaultPolicy] | None = None,
    repeats: int = 1,
    scorers: list[Scorer] | None = None,
) -> Scorecard:
    """Run the full baseline + fault matrix and return a :class:`Scorecard`.

    Without explicit ``scorers`` you get :data:`DEFAULT_SCORERS`, plus
    :data:`CONVERSATION_SCORERS` if any task in the suite is multi-turn.
    """
    if not scorers:
        scorers = list(DEFAULT_SCORERS)
        if any(task.multi_turn for task in suite):
            scorers += CONVERSATION_SCORERS
    card = Scorecard(agent_name=agent.name, suite_name=suite.name)

    conditions: list[tuple[str, FaultPolicy | None]] = [("baseline", None)]
    conditions += list((faults or {}).items())

    for label, policy in conditions:
        runner = Runner(tools_factory, repeats=repeats, fault=policy, condition=label)
        run = runner.run(agent, suite)
        card.conditions.append(
            ConditionReport(condition=label, run=run, metrics=score_all(run, scorers))
        )
    return card

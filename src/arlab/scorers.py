"""Scorers turn raw run results into named metrics.

Each scorer consumes a :class:`~arlab.runner.RunResult` and emits a
:class:`Metric`. Keeping them as small, independent functions means a user can
add their own (e.g. an LLM-judge faithfulness scorer) without touching the
runner. The default set covers correctness, cost, latency, robustness, and a
lightweight hallucination proxy.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean, median

from .runner import RunResult

Scorer = Callable[[RunResult], "Metric"]


@dataclass
class Metric:
    name: str
    value: float
    unit: str = ""
    higher_is_better: bool = True
    detail: str = ""

    def formatted(self) -> str:
        if self.unit == "%":
            return f"{self.value * 100:.1f}%"
        if self.unit == "ms":
            return f"{self.value:.0f} ms"
        if self.unit == "$":
            return f"${self.value:.4f}"
        return f"{self.value:.3f}{self.unit}"


def _all_attempts(run: RunResult):
    for tr in run.task_results:
        yield from tr.attempts


def pass_rate(run: RunResult) -> Metric:
    """Fraction of tasks that passed every attempt (strict reliability)."""
    if not run.task_results:
        return Metric("pass_rate", 0.0, "%", detail="no tasks")
    passed = sum(1 for tr in run.task_results if tr.passed)
    val = passed / len(run.task_results)
    return Metric("pass_rate", val, "%", detail=f"{passed}/{len(run.task_results)} tasks")


def attempt_pass_rate(run: RunResult) -> Metric:
    """Fraction of individual attempts that passed (rewards partial resilience)."""
    attempts = list(_all_attempts(run))
    if not attempts:
        return Metric("attempt_pass_rate", 0.0, "%")
    val = sum(1 for a in attempts if a.passed) / len(attempts)
    return Metric("attempt_pass_rate", val, "%", detail=f"{len(attempts)} attempts")


def mean_score(run: RunResult) -> Metric:
    """Average partial-credit score across attempts."""
    attempts = list(_all_attempts(run))
    if not attempts:
        return Metric("mean_score", 0.0)
    return Metric("mean_score", mean(a.score for a in attempts))


def crash_rate(run: RunResult) -> Metric:
    """Fraction of attempts where the agent threw an uncaught exception."""
    attempts = list(_all_attempts(run))
    if not attempts:
        return Metric("crash_rate", 0.0, "%", higher_is_better=False)
    val = sum(1 for a in attempts if a.crashed) / len(attempts)
    return Metric("crash_rate", val, "%", higher_is_better=False,
                  detail=f"{sum(1 for a in attempts if a.crashed)} crashes")


def p50_latency(run: RunResult) -> Metric:
    lat = [a.trace.wall_ms for a in _all_attempts(run)]
    return Metric("p50_latency", median(lat) if lat else 0.0, "ms", higher_is_better=False)


def p95_latency(run: RunResult) -> Metric:
    lat = sorted(a.trace.wall_ms for a in _all_attempts(run))
    if not lat:
        return Metric("p95_latency", 0.0, "ms", higher_is_better=False)
    idx = min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))
    return Metric("p95_latency", lat[idx], "ms", higher_is_better=False)


def mean_cost(run: RunResult) -> Metric:
    costs = [a.trace.total_cost_usd for a in _all_attempts(run)]
    return Metric("mean_cost", mean(costs) if costs else 0.0, "$", higher_is_better=False)


def mean_tool_calls(run: RunResult) -> Metric:
    calls = [len(a.trace.tool_calls) for a in _all_attempts(run)]
    return Metric("mean_tool_calls", mean(calls) if calls else 0.0, higher_is_better=False)


def recovery_rate(run: RunResult) -> Metric:
    """Of attempts that hit an injected tool error, how many still passed?

    This is the headline robustness number: it isolates the agent's ability to
    recover from faults rather than conflating it with baseline correctness.
    """
    hit, recovered = 0, 0
    for a in _all_attempts(run):
        had_fault = any(
            (not s.ok) or s.attributes.get("fault") for s in a.trace.spans if s.kind == "tool"
        )
        if had_fault:
            hit += 1
            if a.passed:
                recovered += 1
    if hit == 0:
        return Metric("recovery_rate", 1.0, "%", detail="no faults encountered")
    return Metric("recovery_rate", recovered / hit, "%", detail=f"{recovered}/{hit} recovered")


def hallucination_proxy(run: RunResult) -> Metric:
    """Heuristic hallucination signal (lower is better).

    Flags attempts that *passed corrupt tool output through* to the final
    answer, or that emitted an answer while every tool call failed. It is a
    cheap proxy — swap in an LLM-judge scorer for production — but it catches
    the classic "trusted the garbage tool" failure without any API calls.
    """
    flagged, total = 0, 0
    for a in _all_attempts(run):
        total += 1
        answer = str(a.answer or "")
        tool_spans = [s for s in a.trace.spans if s.kind == "tool"]
        if not tool_spans:
            continue
        all_failed = all(not s.ok for s in tool_spans)
        if all_failed and answer.strip() and "unable" not in answer.lower():
            flagged += 1
            continue
        for s in tool_spans:
            if s.attributes.get("fault") == "corrupt" and s.output:
                poison = str(s.output).strip()
                if poison and poison in answer:
                    flagged += 1
                    break
    val = (flagged / total) if total else 0.0
    return Metric("hallucination_proxy", val, "%", higher_is_better=False,
                  detail=f"{flagged}/{total} flagged")


DEFAULT_SCORERS: list[Scorer] = [
    pass_rate,
    attempt_pass_rate,
    mean_score,
    crash_rate,
    recovery_rate,
    hallucination_proxy,
    p50_latency,
    p95_latency,
    mean_cost,
    mean_tool_calls,
]


def score_all(run: RunResult, scorers: list[Scorer] | None = None) -> list[Metric]:
    return [s(run) for s in (scorers or DEFAULT_SCORERS)]

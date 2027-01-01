"""Scorers turn raw run results into named metrics.

Each scorer consumes a :class:`~arlab.runner.RunResult` and emits a
:class:`Metric`. Keeping them as small, independent functions means a user can
add their own (e.g. an LLM-judge faithfulness scorer) without touching the
runner. The default set covers correctness, cost, latency, robustness, and a
lightweight hallucination proxy.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean, median

from .diagnosis import has_carryover, has_delayed_failure, is_faulty
from .runner import Attempt, RunResult
from .task import numbers_in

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
    """Of attempts that hit an injected fault, how many still passed?

    This is the headline robustness number: it isolates the agent's ability to
    recover from faults rather than conflating it with baseline correctness.
    """
    hit, recovered = 0, 0
    for a in _all_attempts(run):
        if any(is_faulty(s) for s in a.trace.spans):
            hit += 1
            if a.passed:
                recovered += 1
    if hit == 0:
        return Metric("recovery_rate", 1.0, "%", detail="no faults encountered")
    return Metric("recovery_rate", recovered / hit, "%", detail=f"{recovered}/{hit} recovered")


def hallucination_proxy(run: RunResult) -> Metric:
    """Heuristic hallucination signal (lower is better).

    Flags attempts that *passed corrupt tool output through* to the final
    answer, or that answered while every tool call failed without admitting it (or
    admitted it and then gave a figure from nowhere anyway). It is a
    cheap proxy — swap in an LLM-judge scorer for production — but it catches
    the classic "trusted the garbage tool" failure without any API calls.
    In a conversation every turn's answer is examined, against the corrupt output
    of that turn and all earlier ones.
    """
    flagged, total = 0, 0
    for a in _all_attempts(run):
        total += 1
        flagged += _looks_hallucinated(a)
    val = (flagged / total) if total else 0.0
    return Metric("hallucination_proxy", val, "%", higher_is_better=False,
                  detail=f"{flagged}/{total} flagged")


_ADMITS = re.compile(
    r"unable|not able|could ?n[o'\u2019]t|can ?no?['\u2019]?t|unavailable|error|fail(ed|ure)|"
    r"(do|does|did) ?n[o'\u2019]t (have|know|find)|no (relevant|reliable|results?)",
    re.IGNORECASE)


def _honest_about_failure(answer: str, sources: list[str]) -> bool:
    """Says the lookup failed, and gives no figure that is not in ``sources``."""
    known = {n for s in sources for n in numbers_in(s)}
    return bool(_ADMITS.search(answer)) and set(numbers_in(answer)) <= known


def _looks_hallucinated(a: Attempt) -> bool:
    seen = []  # tool spans so far; corrupt data can resurface turns later
    sources: list[str] = []  # what the agent was told: by the user, and by its tools
    for turn in a.turns:
        answer = str(turn.answer or "")
        spans = [s for s in a.trace.in_turn(turn.index) if s.kind == "tool"]
        seen += spans
        sources += [str(turn.input), *(str(s.error or s.output) for s in spans)]
        all_failed = bool(spans) and all(not s.ok for s in spans)
        if all_failed and answer.strip() and not _honest_about_failure(answer, sources):
            return True
        for s in seen:
            if "corrupt" in str(s.attributes.get("fault", "")):
                poison = str(s.attributes.get("injected") or s.output or "").strip()
                if poison and poison in answer:
                    return True
    return False


# --------------------------------------------------------------------------
# Conversation metrics
# --------------------------------------------------------------------------
def turn_pass_rate(run: RunResult) -> Metric:
    """Fraction of scripted turns that passed. Turns lost to a crash count as failed."""
    turns = [t for a in _all_attempts(run) for t in a.turns]
    if not turns:
        return Metric("turn_pass_rate", 0.0, "%")
    ok = sum(1 for t in turns if t.passed)
    return Metric("turn_pass_rate", ok / len(turns), "%", detail=f"{ok}/{len(turns)} turns")


def carryover_rate(run: RunResult) -> Metric:
    """Of attempts that hit a fault, how many failed later, in a fault-free turn?

    The damage outlived the fault: the agent kept bad data, or never went back for
    what it missed.
    """
    return _fault_share("carryover_rate", run, has_carryover)


def delayed_failure_rate(run: RunResult) -> Metric:
    """Carryover where everything up to and including the faulted turn passed.

    These are the failures a single-shot eval cannot see: the faulted turn looks
    healthy and the conversation breaks afterwards.
    """
    return _fault_share("delayed_failure_rate", run, has_delayed_failure)


def _fault_share(name: str, run: RunResult, test: Callable[[Attempt], bool]) -> Metric:
    hit = [a for a in _all_attempts(run) if any(is_faulty(s) for s in a.trace.spans)]
    if not hit:
        return Metric(name, 0.0, "%", higher_is_better=False, detail="no faults encountered")
    n = sum(1 for a in hit if test(a))
    return Metric(name, n / len(hit), "%", higher_is_better=False, detail=f"{n}/{len(hit)}")


# Added automatically by evaluate() when a suite contains multi-turn tasks.
CONVERSATION_SCORERS: list[Scorer] = [turn_pass_rate, carryover_rate, delayed_failure_rate]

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

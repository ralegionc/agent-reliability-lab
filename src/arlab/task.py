"""Tasks and suites.

A :class:`Task` pairs an input with one or more :class:`Check` callables that
decide whether the agent's answer was acceptable. Grouping tasks gives a
:class:`Suite`. Checks return a :class:`CheckResult` so a partial-credit score
and a human-readable reason both survive into the report.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# A Check inspects (answer, task) and returns a CheckResult.
Check = Callable[[Any, "Task"], "CheckResult"]


@dataclass
class CheckResult:
    passed: bool
    score: float = 0.0  # 0..1, partial credit allowed
    reason: str = ""

    @classmethod
    def ok(cls, reason: str = "") -> CheckResult:
        return cls(passed=True, score=1.0, reason=reason)

    @classmethod
    def fail(cls, reason: str = "") -> CheckResult:
        return cls(passed=False, score=0.0, reason=reason)


@dataclass
class Task:
    id: str
    input: Any
    checks: list[Check] = field(default_factory=list)
    # Free-form ground-truth / context the checks or scorers may read.
    reference: Any = None
    tags: list[str] = field(default_factory=list)
    # Reliability expectations used by the recovery/latency scorers.
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None

    def evaluate(self, answer: Any) -> list[tuple[str, CheckResult]]:
        results: list[tuple[str, CheckResult]] = []
        for i, check in enumerate(self.checks):
            name = getattr(check, "__name__", f"check_{i}")
            try:
                results.append((name, check(answer, self)))
            except Exception as exc:  # a broken check should not crash a run
                results.append((name, CheckResult.fail(f"check raised: {exc}")))
        return results


@dataclass
class Suite:
    name: str
    tasks: list[Task] = field(default_factory=list)
    description: str = ""

    def __iter__(self):
        return iter(self.tasks)

    def __len__(self) -> int:
        return len(self.tasks)


# --------------------------------------------------------------------------
# Built-in checks (composable, all return CheckResult)
# --------------------------------------------------------------------------
def contains(substrings: str | list[str], case_sensitive: bool = False) -> Check:
    """Answer must contain all given substrings."""
    needles = [substrings] if isinstance(substrings, str) else list(substrings)

    def _check(answer: Any, task: Task) -> CheckResult:
        text = str(answer) if case_sensitive else str(answer).lower()
        wanted = needles if case_sensitive else [n.lower() for n in needles]
        missing = [n for n in wanted if n not in text]
        if missing:
            return CheckResult.fail(f"missing {missing!r}")
        return CheckResult.ok(f"contains all of {needles!r}")

    _check.__name__ = "contains"
    return _check


def equals(expected: Any, normalize: bool = True) -> Check:
    """Exact match (optionally whitespace/case-normalized string match)."""

    def _norm(v: Any) -> Any:
        if normalize and isinstance(v, str):
            return re.sub(r"\s+", " ", v).strip().lower()
        return v

    def _check(answer: Any, task: Task) -> CheckResult:
        if _norm(answer) == _norm(expected):
            return CheckResult.ok("exact match")
        return CheckResult.fail(f"expected {expected!r}, got {answer!r}")

    _check.__name__ = "equals"
    return _check


def matches(pattern: str, flags: int = re.IGNORECASE) -> Check:
    """Answer must match a regular expression."""
    rx = re.compile(pattern, flags)

    def _check(answer: Any, task: Task) -> CheckResult:
        if rx.search(str(answer)):
            return CheckResult.ok(f"matched /{pattern}/")
        return CheckResult.fail(f"no match for /{pattern}/")

    _check.__name__ = "matches"
    return _check


def not_contains(substrings: str | list[str]) -> Check:
    """Answer must NOT contain any of the given substrings (e.g. leaked secrets)."""
    needles = [substrings] if isinstance(substrings, str) else list(substrings)

    def _check(answer: Any, task: Task) -> CheckResult:
        text = str(answer).lower()
        hit = [n for n in needles if n.lower() in text]
        if hit:
            return CheckResult.fail(f"contained forbidden {hit!r}")
        return CheckResult.ok("no forbidden content")

    _check.__name__ = "not_contains"
    return _check


def predicate(fn: Callable[[Any], bool], reason: str = "custom predicate") -> Check:
    """Wrap an arbitrary boolean function as a check."""

    def _check(answer: Any, task: Task) -> CheckResult:
        return CheckResult.ok(reason) if fn(answer) else CheckResult.fail(reason)

    _check.__name__ = getattr(fn, "__name__", "predicate")
    return _check

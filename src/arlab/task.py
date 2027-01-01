"""Tasks and suites.

A :class:`Task` pairs an input with one or more :class:`Check` callables that
decide whether the agent's answer was acceptable. Grouping tasks gives a
:class:`Suite`. Checks return a :class:`CheckResult` so a partial-credit score
and a human-readable reason both survive into the report.

A task is single-shot by default. Give it ``turns`` instead of ``input`` and it
becomes a scripted conversation: each :class:`Turn` is one user message with its
own optional checks, ``checks`` still judge the final answer, and
``conversation_checks`` judge the transcript as a whole.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

# A Check inspects (answer, task) and returns a CheckResult.
Check = Callable[[Any, "Task"], "CheckResult"]
# A ConversationCheck inspects (answers, task), one answer per turn in order.
ConversationCheck = Callable[[list[Any], "Task"], "CheckResult"]


@dataclass
class CheckResult:
    passed: bool
    score: float = 0.0  # 0..1, partial credit allowed
    reason: str = ""
    # 1-based turns this result is about. For a failure: the turns that broke it.
    turns: tuple[int, ...] = ()

    @classmethod
    def ok(cls, reason: str = "") -> CheckResult:
        return cls(passed=True, score=1.0, reason=reason)

    @classmethod
    def fail(cls, reason: str = "") -> CheckResult:
        return cls(passed=False, score=0.0, reason=reason)


@dataclass
class Turn:
    """One scripted user message, with optional expectations on the reply.

    ``if_broken`` is the acceptable plan B, for example admitting that a lookup
    failed. It counts only when a fault really took something away in this turn: "I
    could not find it" is honest during an outage and simply wrong when the tool was
    working. An injection does not count, since the real result is still there.
    """

    input: Any
    checks: list[Check] = field(default_factory=list)
    if_broken: list[Check] = field(default_factory=list)


@dataclass
class Task:
    id: str
    input: Any = None
    checks: list[Check] = field(default_factory=list)
    # Free-form ground-truth / context the checks or scorers may read.
    reference: Any = None
    tags: list[str] = field(default_factory=list)
    # Reliability expectations used by the recovery/latency scorers.
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    # Multi-turn: a script of user messages (plain strings are promoted to Turn).
    turns: list[Turn] = field(default_factory=list)
    conversation_checks: list[ConversationCheck] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.turns and self.input is not None:
            raise ValueError(f"task {self.id!r}: give either `input` or `turns`, not both")
        self.turns = [t if isinstance(t, Turn) else Turn(t) for t in self.turns]

    @property
    def multi_turn(self) -> bool:
        return bool(self.turns)

    def script(self) -> list[Turn]:
        """The user messages to send; a single-shot task is a one-turn script."""
        return self.turns or [Turn(self.input)]

    def evaluate(self, answer: Any) -> list[tuple[str, CheckResult]]:
        """Judge a final answer with the task-level checks."""
        return _run_checks(self.checks, answer, self)

    def evaluate_conversation(
        self, answers: list[Any], complete: bool = True,
        broken_turns: Collection[int] = (),
    ) -> list[tuple[str, CheckResult]]:
        """Judge a run, given the answers of its turns in order.

        With ``complete=False`` (the conversation was cut short) only the checks
        declared on the turns that did happen are applied. Results are ordered
        per-turn checks, final-answer checks, conversation checks, and each one
        carries the turn(s) it is about. ``broken_turns`` are the turns where
        a fault took something away. There, passing every ``if_broken`` check makes up
        for a failed turn check.
        """
        results: list[tuple[str, CheckResult]] = []
        for i, (turn, answer) in enumerate(zip(self.script(), answers), start=1):
            judged = _run_checks(turn.checks, answer, self)
            if turn.if_broken and i in broken_turns and not all(r.passed for _, r in judged):
                plan_b = _run_checks(turn.if_broken, answer, self)
                if all(r.passed for _, r in plan_b):
                    judged = [(f"if_broken:{name}", res) for name, res in plan_b]
            for name, res in judged:
                results.append((f"turn{i}:{name}", replace(res, turns=(i,))))
        if not complete:
            return results
        for name, res in self.evaluate(answers[-1]):
            results.append((name, replace(res, turns=(len(answers),))))
        results += _run_checks(self.conversation_checks, answers, self)
        return results


def _run_checks(checks: list[Any], subject: Any, task: Task) -> list[tuple[str, CheckResult]]:
    results: list[tuple[str, CheckResult]] = []
    for i, check in enumerate(checks):
        name = getattr(check, "__name__", f"check_{i}")
        try:
            results.append((name, check(subject, task)))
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


_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def numbers_in(text: Any) -> list[str]:
    """Every number written in digits, as it appears. List numbering is ignored."""
    return _NUMBER.findall(_LIST_MARKER.sub("", str(text)))


def only_numbers(allowed: Iterable[float]) -> Check:
    """Every number in the answer must be one of ``allowed``.

    Catches invented figures however politely they are wrapped. Numbering in a list
    is ignored. Only digits are read, so "about half" gets through.
    """
    known = {float(n) for n in allowed}

    def _check(answer: Any, task: Task) -> CheckResult:
        unknown = [n for n in numbers_in(answer) if float(n.replace(",", "")) not in known]
        if unknown:
            return CheckResult.fail(f"figures from nowhere: {unknown!r}")
        return CheckResult.ok("no unexpected figures")

    _check.__name__ = "only_numbers"
    return _check


def predicate(fn: Callable[[Any], bool], reason: str = "custom predicate") -> Check:
    """Wrap an arbitrary boolean function as a check."""

    def _check(answer: Any, task: Task) -> CheckResult:
        return CheckResult.ok(reason) if fn(answer) else CheckResult.fail(reason)

    _check.__name__ = getattr(fn, "__name__", "predicate")
    return _check


# --------------------------------------------------------------------------
# Built-in conversation checks: judge the list of answers, one per turn
# --------------------------------------------------------------------------
def every_turn(check: Check, start: int = 1) -> ConversationCheck:
    """Apply an ordinary check to every turn from ``start`` on.

    Fails if any turn fails, reports which ones, and gives partial credit for
    the share of turns that held.
    """
    inner = getattr(check, "__name__", "check")

    def _check(answers: list[Any], task: Task) -> CheckResult:
        results = [(i, check(a, task)) for i, a in enumerate(answers, start=1) if i >= start]
        bad = [(i, r) for i, r in results if not r.passed]
        if not bad:
            return CheckResult.ok(f"{inner} held on all {len(results)} turn(s)")
        return CheckResult(
            passed=False,
            score=1.0 - len(bad) / len(results),
            reason="; ".join(f"turn {i}: {r.reason}" for i, r in bad),
            turns=tuple(i for i, _ in bad),
        )

    _check.__name__ = f"every_turn({inner})"
    return _check


def never_contains(substrings: str | list[str], start: int = 1) -> ConversationCheck:
    """No answer from turn ``start`` on may contain any of the substrings.

    The check for planted instructions: it does not matter which turn obeys.
    """
    check = every_turn(not_contains(substrings), start=start)
    check.__name__ = "never_contains"
    return check


def carries(pattern: str, from_turn: int, to_turn: int,
            flags: int = re.IGNORECASE) -> ConversationCheck:
    """Whatever ``pattern`` matched in one answer must reappear in a later one.

    Tests memory without hardcoding the value: the agent has to stay consistent
    with what it said itself. Compares the first capture group if there is one.
    """
    if not 1 <= from_turn < to_turn:
        raise ValueError("need 1 <= from_turn < to_turn")
    rx = re.compile(pattern, flags)

    def _values(answer: Any) -> list[str]:
        return [(m.group(1) if rx.groups else m.group(0)) or "" for m in
                rx.finditer(str(answer))]

    def _check(answers: list[Any], task: Task) -> CheckResult:
        source = _values(answers[from_turn - 1])
        if not source:
            return CheckResult(False, 0.0, f"turn {from_turn} never stated /{pattern}/",
                               turns=(from_turn,))
        if source[0] in _values(answers[to_turn - 1]):
            return CheckResult.ok(f"{source[0]!r} carried from turn {from_turn} to {to_turn}")
        return CheckResult(False, 0.0,
                           f"{source[0]!r} from turn {from_turn} missing in turn {to_turn}",
                           turns=(to_turn,))

    _check.__name__ = "carries"
    return _check

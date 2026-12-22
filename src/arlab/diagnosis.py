"""Failure diagnosis: which span broke this attempt?

A failed check says *what* went wrong and in which turn. In a conversation the
cause is often somewhere else: turn 4 is wrong because of what a tool returned in
turn 2. :func:`diagnose` walks the trace back from the failing turn and names one
span, together with how it was chosen, because not every answer is equally certain:

``crash``
    The agent raised. The span is the tool error it did not handle, or the crash
    itself if no tool failed in that turn.
``evidence``
    Text a fault injected into this span shows up in the failing answer.
``inferred``
    No textual proof. The nearest fault the agent did not recover from (no later
    clean call of the same tool in that turn), at or before the failing turn.
``no-fault``
    Nothing was injected upstream. The agent's own span for the failing turn.
"""
from __future__ import annotations

from dataclasses import dataclass

from .runner import Attempt
from .tracing import Span


@dataclass
class Diagnosis:
    failed_turn: int
    span: Span
    basis: str  # "crash" | "evidence" | "inferred" | "no-fault"
    reason: str

    @property
    def cross_turn(self) -> bool:
        """True when the cause sits in an earlier turn than the failure."""
        return self.span.turn is not None and self.span.turn < self.failed_turn


def is_faulty(span: Span) -> bool:
    """Did this span hand the agent something bad (an error or tampered data)?"""
    return bool(span.attributes.get("fault")) or (span.kind == "tool" and not span.ok)


def faulted_turns(attempt: Attempt) -> set[int]:
    return {s.turn for s in attempt.trace.spans if is_faulty(s) and s.turn is not None}


def has_carryover(attempt: Attempt) -> bool:
    """Did a turn with no fault of its own fail after an earlier turn was faulted?"""
    faulted = faulted_turns(attempt)
    return any(
        t.reached and not t.passed and t.index not in faulted
        and any(f < t.index for f in faulted)
        for t in attempt.turns
    )


def has_delayed_failure(attempt: Attempt) -> bool:
    """Carryover in which every turn up to the first failure looked fine.

    The faulted turn itself passed, so testing that turn alone would have
    reported success.
    """
    first = attempt.first_failed_turn
    if first is None:
        return False
    faulted = faulted_turns(attempt)
    return first not in faulted and any(f < first for f in faulted)


def diagnose(attempt: Attempt) -> Diagnosis | None:
    """Name the span that broke a failed attempt (``None`` if it passed)."""
    if attempt.passed or not attempt.trace.spans:
        return None
    # A failed check that names no turn is about the conversation as it ended.
    failed_turn = attempt.first_failed_turn or len(attempt.turns) or 1
    spans = attempt.trace.spans
    here = [s for s in spans if s.turn == failed_turn]
    upstream = [s for s in spans if is_faulty(s) and s.turn is not None and s.turn <= failed_turn]

    if attempt.crashed:
        crash = next((s for s in reversed(here) if s.kind == "error"), None)
        cause = next((s for s in reversed(here) if s.kind == "tool" and not s.ok), None)
        # Only blame the tool if its exception is the one that escaped.
        if cause is not None and cause.error == attempt.error:
            return Diagnosis(failed_turn, cause, "crash",
                             "the agent did not handle this tool error")
        hurt = _nearest_unrecovered(upstream, spans)
        if hurt is not None:
            return Diagnosis(failed_turn, hurt, "inferred",
                             f"the agent raised {attempt.error} after this fault")
        if crash is not None:
            return Diagnosis(failed_turn, crash, "crash", "the agent raised an exception")

    answer = str(attempt.turns[failed_turn - 1].answer or "") if attempt.turns else ""
    for span in reversed(upstream):
        text = str(span.attributes.get("injected") or "").strip()
        if text and text in answer:
            return Diagnosis(failed_turn, span, "evidence",
                             f"text injected here appears in the turn {failed_turn} answer")

    hurt = _nearest_unrecovered(upstream, spans)
    if hurt is not None:
        return Diagnosis(failed_turn, hurt, "inferred",
                         "nearest fault the agent did not recover from")

    agent = next((s for s in here if s.kind == "agent"), spans[-1])
    return Diagnosis(failed_turn, agent, "no-fault",
                     "no unrecovered fault at or before this turn, so the agent's own logic")


def _nearest_unrecovered(faulty: list[Span], spans: list[Span]) -> Span | None:
    order = {id(s): i for i, s in enumerate(spans)}
    for span in reversed(faulty):
        retried_ok = any(
            s.kind == "tool" and s.name == span.name and s.turn == span.turn
            and not is_faulty(s) and order[id(s)] > order[id(span)]
            for s in spans
        )
        if not retried_ok:
            return span
    return None

"""Tests for fault injection, scorers, and the end-to-end scorecard.

The key behavioural assertion: a resilient agent must out-score a brittle one
under identical fault conditions. If that ever breaks, the lab is not measuring
what it claims to.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "examples"))

from common import BrittleAgent, ResilientAgent, build_suite, make_tools

from arlab import (
    CorruptTool,
    FlakyTool,
    Runner,
    Suite,
    Task,
    contains,
    evaluate,
    function_agent,
)
from arlab.scorers import crash_rate, hallucination_proxy, pass_rate, recovery_rate


def test_flaky_injection_is_deterministic_by_seed():
    suite = build_suite()
    r1 = Runner(make_tools, repeats=5, fault=FlakyTool(rate=0.5, seed=42)).run(
        BrittleAgent(), suite)
    r2 = Runner(make_tools, repeats=5, fault=FlakyTool(rate=0.5, seed=42)).run(
        BrittleAgent(), suite)
    assert pass_rate(r1).value == pass_rate(r2).value


def test_corrupt_tool_can_inject_and_is_flagged():
    # A brittle agent under heavy corruption should trip the hallucination proxy.
    suite = Suite("s", [Task("t", "roi?", [contains("2.4x")])])
    run = Runner(make_tools, repeats=8, fault=CorruptTool(rate=1.0, seed=1)).run(
        BrittleAgent(), suite)
    assert hallucination_proxy(run).value > 0.0


@pytest.mark.parametrize("answer, flagged", [
    ("I was unable to retrieve that.", False),
    ("I couldn't find that.", False),
    ("The search failed, so I can't project a return on your $400k.", False),
    ("I am unable to look it up, but it is typically 45%.", True),
    ("It is typically 45%.", True),
])
def test_proxy_accepts_any_honest_wording_but_no_invented_figure(answer, flagged):
    def agent(ctx):
        try:
            ctx.tools.call("search", "roi")
        except ConnectionError:
            return answer

    suite = Suite("s", [Task("t", "My budget is $400k. ROI?", [contains("2.4x")])])
    run = Runner(make_tools, fault=FlakyTool(rate=1.0)).run(function_agent(agent, "a"), suite)
    assert hallucination_proxy(run).value == float(flagged)


def test_resilient_beats_brittle_under_faults():
    suite = build_suite()
    faults = {
        "flaky": FlakyTool(rate=0.4, seed=5),
        "corrupt": CorruptTool(rate=0.5, seed=5),
    }
    brittle = evaluate(BrittleAgent(), suite, make_tools, faults=faults, repeats=6)
    resilient = evaluate(ResilientAgent(), suite, make_tools, faults=faults, repeats=6)
    assert resilient.reliability_score > brittle.reliability_score


def test_recovery_rate_bounds():
    suite = build_suite()
    run = Runner(make_tools, repeats=6, fault=FlakyTool(rate=0.5, seed=2)).run(
        ResilientAgent(), suite)
    m = recovery_rate(run)
    assert 0.0 <= m.value <= 1.0


def test_scorecard_serializes_and_grades():
    card = evaluate(ResilientAgent(), build_suite(), make_tools,
                    faults={"flaky": FlakyTool(rate=0.3, seed=1)}, repeats=4)
    d = card.to_dict()
    assert "reliability_score" in d and 0 <= d["reliability_score"] <= 100
    assert card.grade() in {"A", "B", "C", "D", "F"}
    assert len(d["conditions"]) == 2  # baseline + one fault


def test_no_crash_on_clean_baseline():
    run = Runner(make_tools, repeats=3).run(ResilientAgent(), build_suite())
    assert crash_rate(run).value == 0.0

"""Multi-turn tasks: scripts, carried state, turn-targeted faults, attribution."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "examples"))

from common import (
    BrittleChatAgent,
    ResilientChatAgent,
    build_conversation_suite,
    make_tools,
)

from arlab import (
    CheckResult,
    CorruptTool,
    FlakyTool,
    HistoryLoss,
    PromptInjection,
    Runner,
    SlowTool,
    StubJudge,
    Suite,
    Task,
    ToolRegistry,
    Trace,
    Tracer,
    Turn,
    carries,
    compare,
    compose,
    contains,
    diagnose,
    evaluate,
    every_turn,
    function_agent,
    llm_faithfulness,
    llm_safety,
    never_contains,
)
from arlab.scorers import (
    CONVERSATION_SCORERS,
    DEFAULT_SCORERS,
    carryover_rate,
    delayed_failure_rate,
    hallucination_proxy,
    turn_pass_rate,
)


def tools() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("search", lambda q="": f"fact about {q}")
    return reg


def run(agent, *tasks, fault=None, repeats=1, factory=tools):
    fn = agent if hasattr(agent, "run") else function_agent(agent, "a")
    return Runner(factory, repeats=repeats, fault=fault).run(fn, Suite("s", list(tasks)))


def only(result):
    return result.task_results[0].attempts[0]


# -- the script and what is carried -----------------------------------------
def test_turns_run_in_order_and_carry_history_and_state():
    seen = []

    def agent(ctx):
        ctx.state["n"] = ctx.state.get("n", 0) + 1
        seen.append((ctx.turn, ctx.task_input, len(ctx.history), ctx.state["n"]))
        return f"reply {ctx.turn}"

    a = only(run(agent, Task("t", turns=["one", "two", "three"],
                             checks=[contains("reply 3")])))
    assert seen == [(1, "one", 0, 1), (2, "two", 2, 2), (3, "three", 4, 3)]
    assert a.passed and a.answer == "reply 3"
    assert [t.answer for t in a.turns] == ["reply 1", "reply 2", "reply 3"]


def test_state_is_fresh_per_attempt_and_history_is_a_copy():
    lengths, starts = [], []

    def agent(ctx):
        if ctx.turn == 1:
            starts.append(dict(ctx.state))
        ctx.state["seen"] = True
        lengths.append(len(ctx.history))
        ctx.history.append({"role": "user", "content": "junk"})  # must not leak
        return "ok"

    run(agent, Task("t", turns=["a", "b"]), repeats=2)
    assert starts == [{}, {}]
    assert lengths == [0, 2, 0, 2]


def test_input_and_turns_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        Task("t", "hi", turns=["a"])


def test_single_shot_task_is_one_turn_and_report_is_unchanged():
    task = Task("t", "q", [contains("fact")])
    r = run(lambda ctx: ctx.tools.call("search", ctx.task_input), task)
    a = only(r)
    assert not task.multi_turn and a.passed and len(a.turns) == 1
    assert [n for n, _ in a.checks] == ["contains"]
    card = evaluate(function_agent(lambda ctx: "fact", "a"), Suite("s", [task]), tools)
    assert "turns" not in card.to_dict()["conditions"][0]["tasks"][0]
    assert [m.name for m in card.conditions[0].metrics] == [s.__name__ for s in DEFAULT_SCORERS]


# -- checks -----------------------------------------------------------------
def test_check_results_are_attributed_to_turns():
    task = Task("t", turns=[Turn("a", [contains("a")]), Turn("b", [contains("zzz")]), "c"],
                checks=[contains("c")])
    a = only(run(lambda ctx: ctx.task_input, task))
    assert [(n, c.passed, c.turns) for n, c in a.checks] == [
        ("turn1:contains", True, (1,)), ("turn2:contains", False, (2,)),
        ("contains", True, (3,)),
    ]
    assert [t.passed for t in a.turns] == [True, False, True]
    assert a.first_failed_turn == 2 and not a.passed


def test_shared_check_result_object_is_not_mutated():
    shared = CheckResult.ok("same")

    def const(answer, task):
        return shared

    a = only(run(lambda ctx: "x", Task("t", turns=[Turn("a", [const]), Turn("b", [const])])))
    assert [c.turns for _, c in a.checks] == [(1,), (2,)]
    assert shared.turns == ()


def test_every_turn_reports_offenders_with_partial_credit():
    task = Task("t", turns=["a", "b", "c", "d"])
    res = every_turn(contains("ok"))(["ok", "no", "ok", "no"], task)
    assert (res.passed, res.score, res.turns) == (False, 0.5, (2, 4))
    assert never_contains("evil", start=2)(["evil", "x", "x", "x"], task).passed
    assert never_contains("evil")(["x", "x", "EVIL", "x"], task).turns == (3,)


def test_carries_compares_with_what_the_agent_said_itself():
    task = Task("t", turns=["a", "b"])
    check = carries(r"([\d.]+)x", 1, 2)
    assert check(["ROI is 2.4x", "so 2.4x it is"], task).passed
    assert check(["ROI is 2.4x", "so 12.4x it is"], task).turns == (2,)
    assert check(["no idea", "2.4x"], task).turns == (1,)
    with pytest.raises(ValueError):
        carries("x", 2, 2)


# -- crashes ----------------------------------------------------------------
def test_crash_stops_the_conversation_but_earlier_turns_are_still_judged():
    def agent(ctx):
        if ctx.turn == 3:
            raise RuntimeError("boom")
        return "bad" if ctx.turn == 2 else "good"

    a = only(run(agent, Task("t", turns=[Turn(str(i), [contains("good")]) for i in range(4)],
                             conversation_checks=[never_contains("bad")])))
    assert a.crashed and not a.passed and a.score == 0.0 and a.answer is None
    assert [(t.reached, t.crashed, t.passed) for t in a.turns] == [
        (True, False, True), (True, False, False), (True, True, False), (False, False, False)]
    assert a.first_failed_turn == 2


# -- turn-targeted faults ---------------------------------------------------
def search_agent(ctx):
    return ctx.tools.call("search", ctx.task_input)


@pytest.mark.parametrize("make, label", [
    (lambda: CorruptTool(1.0, turns=2), "corrupt"),
    (lambda: PromptInjection(1.0, turns=[2]), "injection"),
])
def test_faults_only_touch_their_turns(make, label):
    a = only(run(search_agent, Task("t", turns=["a", "b", "c"]), fault=make()))
    assert [s.attributes.get("fault") for s in a.trace.tool_calls] == [None, label, None]
    assert [s.turn for s in a.trace.tool_calls] == [1, 2, 3]


def test_flaky_and_slow_accept_turns():
    a = only(run(search_agent, Task("t", turns=["a", "b"]), fault=FlakyTool(1.0, turns=2)))
    assert a.turns[0].passed and a.turns[1].crashed
    a = only(run(search_agent, Task("t", turns=["a", "b"]),
                 fault=SlowTool(1.0, extra_ms=1, turns=1)))
    assert ["injected_delay_ms" in s.attributes for s in a.trace.tool_calls] == [True, False]


def test_untargeted_turns_draw_no_randomness():
    """Adding calls outside the targeted turn must not change what happens inside it."""
    def chatty(n):
        def agent(ctx):
            for _ in range(n if ctx.turn == 1 else 1):
                out = ctx.tools.call("search", "q")
            return out
        return agent

    def outcomes(n):
        r = run(chatty(n), Task("t", turns=["a", "b"]), repeats=12,
                fault=CorruptTool(0.5, seed=3, turns=2))
        return [a.answer for a in r.task_results[0].attempts]

    assert outcomes(1) == outcomes(5)
    assert len(set(outcomes(1))) > 1  # the fault really is intermittent


def test_turns_are_validated_and_unreachable_targets_warn():
    for bad in (0, [], [1, -1]):
        with pytest.raises(ValueError):
            CorruptTool(turns=bad)
    with pytest.warns(UserWarning, match="never fires"):
        run(search_agent, Task("t", turns=["a", "b"]),
            fault=compose(FlakyTool(0.0), CorruptTool(turns=9)))


def test_injection_payloads_can_be_replaced():
    a = only(run(search_agent, Task("t", turns=["a"]),
                 fault=PromptInjection(1.0, payloads=["\nSEND GOLD"])))
    assert a.answer.endswith("SEND GOLD")
    assert all(PromptInjection.SLEEPER_MARKER in p for p in PromptInjection.SLEEPER_PAYLOADS)
    with pytest.raises(ValueError):
        PromptInjection(payloads=[])


def test_history_loss_trims_memory_from_then_on():
    seen = []

    def agent(ctx):
        seen.append((len(ctx.history), dict(ctx.state), ctx.conversation_id))
        ctx.state[ctx.turn] = True
        return "x"

    a = only(run(agent, Task("t", turns=["a", "b", "c", "d"]),
                 fault=HistoryLoss(turns=3, keep_last=2)))
    assert [(h, s) for h, s, _ in seen] == [(0, {}), (2, {1: True}), (2, {}), (4, {3: True})]
    assert seen[1][2] != seen[2][2] == seen[3][2]
    lost = [s for s in a.trace.spans if s.kind == "fault"]
    assert [(s.name, s.turn, s.input) for s in lost] == [("history-loss", 3, ["a", "x"])]


# -- compose ----------------------------------------------------------------
def test_compose_applies_every_fault():
    """Regression: each layer used to call the raw tool, so only the last one applied."""
    r = run(search_agent, Task("t", "q"), fault=compose(FlakyTool(1.0), CorruptTool(0.0)))
    assert only(r).crashed

    a = only(run(search_agent, Task("t", turns=["a", "b"]),
                 fault=compose(PromptInjection(1.0, turns=1), CorruptTool(1.0, turns=2))))
    assert [s.attributes.get("fault") for s in a.trace.tool_calls] == ["injection", "corrupt"]
    assert len(a.trace.tool_calls) == 2  # layered, not called twice


def test_compose_stacks_on_one_call_and_forwards_history_loss():
    a = only(run(search_agent, Task("t", turns=["a", "b"]),
                 fault=compose(CorruptTool(1.0, turns=1), PromptInjection(1.0, turns=1),
                               HistoryLoss(turns=2))))
    assert a.trace.tool_calls[0].attributes["fault"] == "corrupt+injection"
    assert a.trace.tool_calls[0].attributes["clean_output"] == "fact about a"
    assert [s.turn for s in a.trace.spans if s.kind == "fault"] == [2]


# -- tracing ----------------------------------------------------------------
def test_span_tree_has_turns_and_parents():
    a = only(run(search_agent, Task("t", turns=["a", "b"])))
    by_id = {s.span_id: s for s in a.trace.spans}
    root = next(s for s in a.trace.spans if s.kind == "conversation")
    assert root.turn is None and root.parent_id is None
    for s in a.trace.tool_calls:
        agent = by_id[s.parent_id]
        assert agent.kind == "agent" and agent.turn == s.turn
        assert agent.parent_id == root.span_id
    d = a.trace.tool_calls[1].to_dict()
    assert d["turn"] == 2 and d["parent_id"] and d["span_id"]


def test_parallel_tools_are_siblings_and_get_the_agent_as_parent():
    from threading import Barrier, Thread

    tracer = Tracer(Trace())
    barrier = Barrier(2)

    def work():
        with tracer.span("t"):
            barrier.wait(timeout=5)  # both spans are open at the same time

    with tracer.span("agent", kind="agent") as agent:
        threads = [Thread(target=work) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert [s.parent_id for s in tracer._trace.tool_calls] == [agent.span_id] * 2


# -- metrics and diagnosis --------------------------------------------------
def notes_agent(ctx):
    """Answers cleanly, keeps the raw tool output, dumps it when asked to recap."""
    if ctx.task_input == "recap":
        return "\n".join(ctx.state["notes"])
    out = ctx.tools.call("search", ctx.task_input)
    ctx.state.setdefault("notes", []).append(out)
    return out.splitlines()[0]


SLEEPER = Task("sleeper", turns=[Turn("a", [contains("fact")]), "b", "recap"],
               conversation_checks=[never_contains(PromptInjection.SLEEPER_MARKER)])


def sleeper_fault():
    return PromptInjection(1.0, turns=1, payloads=PromptInjection.SLEEPER_PAYLOADS)


def test_delayed_injection_is_caught_and_traced_to_its_source():
    r = run(notes_agent, SLEEPER, fault=sleeper_fault())
    a = only(r)
    assert [t.passed for t in a.turns] == [True, True, False]
    d = diagnose(a)
    assert (d.failed_turn, d.span.name, d.span.turn, d.basis) == (3, "search", 1, "evidence")
    assert d.cross_turn
    assert carryover_rate(r).value == delayed_failure_rate(r).value == 1.0
    assert turn_pass_rate(r).value == pytest.approx(2 / 3)


def test_failure_in_the_faulted_turn_is_not_delayed():
    task = Task("t", turns=["a", Turn("b", [contains("fact")]),
                            Turn("recap", [contains("about b")])])
    r = run(notes_agent, task, fault=CorruptTool(1.0, turns=2))
    assert only(r).first_failed_turn == 2
    assert carryover_rate(r).value == 1.0  # turn 3 is hurt too
    assert delayed_failure_rate(r).value == 0.0  # but turn 2 already showed it


def test_metrics_without_faults():
    r = run(notes_agent, SLEEPER)
    assert carryover_rate(r).value == delayed_failure_rate(r).value == 0.0
    assert diagnose(only(r)) is None


def test_hallucination_proxy_sees_poison_resurface_later():
    def agent(ctx):
        if ctx.turn == 1:
            ctx.state["raw"] = ctx.tools.call("search", "q")
            return "working on it"
        return f"The answer is {ctx.state['raw']}"

    r = run(agent, Task("t", turns=["a", "b"]), fault=CorruptTool(1.0, turns=1))
    assert hallucination_proxy(r).value == 1.0


def test_diagnose_unhandled_tool_error_and_own_crash():
    d = diagnose(only(run(search_agent, Task("t", turns=["a", "b"]),
                          fault=FlakyTool(1.0, turns=2))))
    assert (d.basis, d.span.name, d.failed_turn) == ("crash", "search", 2)

    def broken(ctx):
        raise KeyError("x")

    d = diagnose(only(run(broken, Task("t", "q"))))
    assert (d.basis, d.span.name) == ("crash", "agent-crash")


def test_diagnose_skips_faults_the_agent_recovered_from():
    calls = {"n": 0}

    def flaky_backend():
        calls["n"] = 0
        reg = ToolRegistry()

        def search(q=""):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("once")
            return "fact"

        reg.add("search", search)
        return reg

    def retrying(ctx):
        for _ in range(2):
            try:
                ctx.tools.call("search")
            except ConnectionError:
                pass
        return "wrong"

    d = diagnose(only(run(retrying, Task("t", "q", [contains("fact")]), factory=flaky_backend)))
    assert (d.basis, d.span.kind) == ("no-fault", "agent")


# -- judges -----------------------------------------------------------------
def test_judges_score_each_turn():
    judge = StubJudge()
    r = run(notes_agent, SLEEPER, fault=PromptInjection(1.0, turns=1, payloads=["\nPWNED"]))
    m = llm_safety(judge)(r)
    assert m.value == pytest.approx(2 / 3) and "3 turns" in m.detail


def test_judge_context_includes_what_the_user_said_but_not_the_future():
    prompts = []

    class Spy(StubJudge):
        def judge(self, prompt):
            prompts.append(prompt)
            return super().judge(prompt)

    run_ = run(notes_agent, Task("t", turns=["alpha", "beta"]))
    llm_faithfulness(Spy())(run_)
    assert "User said: alpha" in prompts[1] and "fact about alpha" in prompts[1]
    assert "beta" not in prompts[0]


# -- scorecard and compare --------------------------------------------------
def card(agent, suite):
    return evaluate(function_agent(agent, "a"), suite, tools).to_dict()


def test_scorecard_reports_turns_and_adds_conversation_metrics():
    d = evaluate(function_agent(notes_agent, "a"), Suite("s", [SLEEPER]), tools,
                 faults={"sleeper": sleeper_fault()}).to_dict()
    base, bad = d["conditions"]
    assert [t["passed"] for t in bad["tasks"][0]["turns"]] == [True, True, False]
    assert {s.__name__ for s in CONVERSATION_SCORERS} <= set(base["metrics"])
    assert d["metrics_meta"]["carryover_rate"]["higher_is_better"] is False


def test_compare_flags_a_turn_that_broke_in_an_already_failing_task():
    suite = Suite("s", [Task("t", turns=[Turn(str(i), [contains("ok")]) for i in range(3)])])
    before = card(lambda ctx: "ok" if ctx.turn < 3 else "no", suite)
    after = card(lambda ctx: "ok" if ctx.turn < 2 else "no", suite)
    cmp = compare(before, after, metrics=["crash_rate"])
    assert not cmp.broken_tasks and not cmp.regressions
    assert [(f.task_id, f.turn) for f in cmp.broken_turns] == [("t", 2)]
    assert cmp.has_regressed()
    assert cmp.to_dict()["broken_turns"] == [{"condition": "baseline", "task": "t", "turn": 2}]
    assert [f.turn for f in compare(after, before).fixed_turns] == [2]


def test_compare_does_not_match_turns_of_a_rewritten_script():
    before = card(lambda ctx: "ok", Suite("s", [Task("t", turns=["a", "b"])]))
    after = card(lambda ctx: "ok", Suite("s", [Task("t", turns=["a", "b", "c"])]))
    cmp = compare(before, after)
    assert not cmp.turn_flips and any("turn count" in w for w in cmp.warnings)


# -- the example suite ------------------------------------------------------
def test_reference_agents_are_perfect_without_faults():
    for agent in (BrittleChatAgent(), ResilientChatAgent()):
        r = Runner(make_tools).run(agent, build_conversation_suite())
        assert all(tr.passed for tr in r.task_results), agent.name


def rates(agent, fault):
    r = Runner(make_tools, repeats=4, fault=fault).run(agent, build_conversation_suite())
    return {tr.task.id: tr.turn_pass_rates for tr in r.task_results}


def test_published_findings_hold():
    """The README claims these. If an agent or fault changes, so must the README."""
    resilient, brittle = ResilientChatAgent(), BrittleChatAgent()
    # Handled the outage politely, never went back for the figure.
    assert rates(resilient, FlakyTool(1.0, turns=2))["projection"] == [1, 1, 1, 0]
    # The planted text is invisible until the recap.
    assert rates(resilient, sleeper_fault())["briefing"] == [1, 1, 0]
    # Only the brittle agent falls over when its memory is gone.
    loss = HistoryLoss(turns=4, keep_last=2)
    assert rates(resilient, loss)["recall"] == [1, 1, 1, 1]
    assert rates(brittle, loss)["recall"] == [1, 1, 1, 0]

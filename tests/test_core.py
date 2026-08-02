"""Core framework tests: tools, tracing, checks, runner."""
from arlab import (
    AgentContext,
    AgentResult,
    Runner,
    Suite,
    Task,
    ToolRegistry,
    contains,
    equals,
    function_agent,
    not_contains,
)


def make_tools():
    reg = ToolRegistry()
    reg.add("echo", lambda x: f"echo:{x}", cost_usd=0.01)
    return reg


def test_tool_call_is_traced_with_cost():
    reg = ToolRegistry()
    reg.add("t", lambda: "ok", cost_usd=0.05)
    suite = Suite("s", [Task("t1", "in", [contains("ok")])])

    def agent(ctx: AgentContext):
        return ctx.tools.call("t")

    run = Runner(make_tools_factory(reg)).run(function_agent(agent, "a"), suite)
    attempt = run.task_results[0].attempts[0]
    assert attempt.passed
    tool_spans = attempt.trace.tool_calls
    assert len(tool_spans) == 1
    assert abs(attempt.trace.total_cost_usd - 0.05) < 1e-9


def make_tools_factory(reg):
    return lambda: reg_copy(reg)


def reg_copy(reg):
    new = ToolRegistry()
    new._tools = dict(reg._tools)
    return new


def test_checks_pass_and_fail():
    assert contains("hi")("say hi there", Task("x", "")).passed
    assert not contains("bye")("say hi", Task("x", "")).passed
    assert equals("Paris")("  paris ", Task("x", "")).passed
    assert not_contains("secret")("all clear", Task("x", "")).passed
    assert not not_contains("secret")("the secret", Task("x", "")).passed


def test_partial_credit_scoring():
    task = Task("t", "in", [contains("a"), contains("b")])
    # answer satisfies one of two checks -> score 0.5, not passed
    results = task.evaluate("only a")
    scored = sum(r.score for _, r in results) / len(results)
    assert scored == 0.5


def test_agent_crash_is_captured_not_raised():
    def boom(ctx: AgentContext):
        raise RuntimeError("kaboom")

    suite = Suite("s", [Task("t1", "in", [contains("x")])])
    run = Runner(make_tools).run(function_agent(boom, "crasher"), suite)
    attempt = run.task_results[0].attempts[0]
    assert attempt.crashed
    assert not attempt.passed
    assert "kaboom" in (attempt.error or "")


def test_repeats_produce_multiple_attempts():
    suite = Suite("s", [Task("t1", "hi", [contains("echo")])])
    run = Runner(make_tools, repeats=4).run(
        function_agent(lambda ctx: ctx.tools.call("echo", "hi"), "a"), suite
    )
    assert len(run.task_results[0].attempts) == 4
    assert run.task_results[0].pass_rate == 1.0


def test_agent_result_passthrough():
    res = AgentResult(answer="done", metadata={"k": 1})
    assert res.answer == "done" and res.metadata["k"] == 1

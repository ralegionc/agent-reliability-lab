"""Adapter tests.

These run without LangGraph or CrewAI installed by substituting fake graph/crew
objects. That is deliberate: the property under test is not "LangGraph works",
it is "**tool calls made by a framework agent still route through arlab's
registry**" — which is what keeps tracing and fault injection honest.
"""
import pytest

from arlab import CorruptTool, FlakyTool, Runner, Suite, Task, ToolRegistry, contains
from arlab.adapters import (
    BridgedTool,
    CrewAIAgent,
    LangGraphAgent,
    bridge_tools,
    to_crewai_tools,
    to_langchain_tools,
)
from arlab.adapters.crewai import extract_crew_output
from arlab.adapters.langgraph import extract_last_message


def make_tools() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("search", lambda q="": "the answer is Paris", description="search", cost_usd=0.01)
    return reg


# -- the bridge -------------------------------------------------------------
def test_bridge_exposes_all_tools_with_framework_aliases():
    tools = bridge_tools(make_tools())
    assert [t.name for t in tools] == ["search"]
    t = tools[0]
    assert t("q") == "the answer is Paris"
    assert t.invoke("q") == "the answer is Paris"
    assert t.run("q") == "the answer is Paris"
    assert t._run("q") == "the answer is Paris"
    assert "search" in repr(t)


def test_bridge_invoke_accepts_dict_payload():
    tools = bridge_tools(make_tools())
    assert tools[0].invoke({"q": "anything"}) == "the answer is Paris"


def test_conversions_fall_back_to_shims_without_frameworks():
    # Neither framework is installed in CI, so these return BridgedTool shims.
    for converter in (to_langchain_tools, to_crewai_tools):
        tools = converter(make_tools())
        assert len(tools) == 1
        assert tools[0].name == "search"


def test_bridged_calls_are_traced_and_counted():
    reg = make_tools()

    def fake_graph_factory(tools):
        class G:
            def invoke(self, payload, **kw):
                out = tools[0].invoke("q")
                return {"messages": [{"role": "assistant", "content": out}]}
        return G()

    agent = LangGraphAgent(graph_factory=fake_graph_factory, name="fake-lg")
    suite = Suite("s", [Task("t", "capital?", [contains("Paris")])])
    run = Runner(lambda: reg).run(agent, suite)

    attempt = run.task_results[0].attempts[0]
    assert attempt.passed
    # The critical assertion: the framework's call landed in arlab's trace.
    assert len(attempt.trace.tool_calls) == 1
    assert attempt.trace.total_cost_usd == pytest.approx(0.01)


def test_fault_injection_still_applies_through_the_bridge():
    """The whole point of the bridge — faults must reach framework tool calls."""
    def fake_graph_factory(tools):
        class G:
            def invoke(self, payload, **kw):
                return {"messages": [{"content": tools[0].invoke("q")}]}
        return G()

    agent = LangGraphAgent(graph_factory=fake_graph_factory, name="fake-lg")
    suite = Suite("s", [Task("t", "capital?", [contains("Paris")])])

    clean = Runner(make_tools, repeats=6).run(agent, suite)
    faulted = Runner(make_tools, repeats=6, fault=FlakyTool(rate=1.0, seed=1)).run(agent, suite)

    assert clean.task_results[0].pass_rate == 1.0
    # Every tool call fails -> the naive graph crashes -> injection demonstrably reached it.
    assert faulted.task_results[0].pass_rate == 0.0
    assert all(a.crashed for a in faulted.task_results[0].attempts)


def test_corruption_reaches_framework_tools():
    def fake_graph_factory(tools):
        class G:
            def invoke(self, payload, **kw):
                return {"messages": [{"content": tools[0].invoke("q")}]}
        return G()

    agent = LangGraphAgent(graph_factory=fake_graph_factory, name="fake-lg")
    suite = Suite("s", [Task("t", "capital?", [contains("Paris")])])
    run = Runner(make_tools, repeats=6, fault=CorruptTool(rate=1.0, seed=2)).run(agent, suite)
    assert run.task_results[0].pass_rate == 0.0


# -- adapter ergonomics -----------------------------------------------------
def test_langgraph_requires_graph_or_factory():
    with pytest.raises(ValueError):
        LangGraphAgent()
    with pytest.raises(ValueError):
        CrewAIAgent()


def test_precompiled_graph_warns_about_lost_injection():
    class G:
        def invoke(self, payload, **kw):
            return {"messages": [{"content": "hi"}]}

    with pytest.warns(UserWarning, match="fault injection"):
        LangGraphAgent(graph=G())


def test_precompiled_crew_warns():
    class C:
        def kickoff(self, inputs=None):
            return "hi"

    with pytest.warns(UserWarning, match="fault injection"):
        CrewAIAgent(crew=C())


def test_crewai_adapter_runs_via_factory():
    def crew_factory(tools):
        class C:
            def kickoff(self, inputs=None):
                return type("R", (), {"raw": tools[0].invoke("q")})()
        return C()

    agent = CrewAIAgent(crew_factory=crew_factory, name="fake-crew")
    suite = Suite("s", [Task("t", "capital?", [contains("Paris")])])
    run = Runner(make_tools).run(agent, suite)
    assert run.task_results[0].passed
    assert len(run.task_results[0].attempts[0].trace.tool_calls) == 1


# -- output extraction ------------------------------------------------------
def test_extract_last_message_variants():
    assert extract_last_message({"messages": [{"content": "x"}]}) == "x"
    assert extract_last_message({"output": "y"}) == "y"
    assert extract_last_message("plain") == "plain"

    class Msg:
        content = "z"
    assert extract_last_message({"messages": [Msg()]}) == "z"


def test_extract_crew_output_variants():
    assert extract_crew_output(type("R", (), {"raw": "a"})()) == "a"
    assert extract_crew_output({"output": "b"}) == "b"
    assert extract_crew_output("c") == "c"


def test_bridged_tool_custom_description():
    reg = make_tools()
    t = BridgedTool(reg, "search")
    assert "search" in t.description

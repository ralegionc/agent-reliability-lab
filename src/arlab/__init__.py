"""Agent Reliability Lab (arlab).

A pytest-style harness for stress-testing, tracing, and scoring AI agents.

Quick start
-----------
    from arlab import Suite, Task, contains, evaluate, ToolRegistry
    from arlab import function_agent, AgentContext, FlakyTool

    def make_tools():
        reg = ToolRegistry()
        reg.add("search", lambda q: "AI adoption is rising", cost_usd=0.001)
        return reg

    def my_agent(ctx: AgentContext):
        return ctx.tools.call("search", ctx.task_input)

    suite = Suite("demo", [Task("t1", "trend?", [contains("rising")])])
    card = evaluate(function_agent(my_agent, "demo-agent"), suite, make_tools,
                    faults={"flaky@0.5": FlakyTool(rate=0.5)}, repeats=5)
    print(card.reliability_score, card.grade())
"""
from .agent import (
    Agent,
    AgentContext,
    AgentResult,
    BaseAgent,
    ConversationState,
    function_agent,
)
from .compare import (
    Comparison,
    MetricDelta,
    TaskFlip,
    TurnFlip,
    compare,
    compare_files,
    load_report,
)
from .diagnosis import Diagnosis, diagnose
from .explorer import write_explorer
from .faults import (
    CorruptTool,
    FaultInjector,
    FlakyTool,
    HistoryLoss,
    PromptInjection,
    SlowTool,
    compose,
)
from .judges import (
    AnthropicJudge,
    CachingJudge,
    Judge,
    OpenAIJudge,
    StubJudge,
    Verdict,
    judge_scorers,
    llm_faithfulness,
    llm_relevance,
    llm_safety,
)
from .runner import Attempt, Runner, RunResult, TaskResult, TurnResult
from .scorecard import ConditionReport, Scorecard, evaluate
from .scorers import CONVERSATION_SCORERS, DEFAULT_SCORERS, Metric, score_all
from .stats import wilson_interval
from .task import (
    Check,
    CheckResult,
    ConversationCheck,
    Suite,
    Task,
    Turn,
    carries,
    contains,
    equals,
    every_turn,
    matches,
    never_contains,
    not_contains,
    only_numbers,
    predicate,
)
from .tools import Tool, ToolRegistry
from .tracing import Span, Trace, Tracer

__version__ = "0.1.0"

__all__ = [
    "CONVERSATION_SCORERS",
    "DEFAULT_SCORERS",
    "Agent",
    "AgentContext",
    "AgentResult",
    "AnthropicJudge",
    "Attempt",
    "BaseAgent",
    "CachingJudge",
    "Check",
    "CheckResult",
    "Comparison",
    "ConversationCheck",
    "ConversationState",
    "ConditionReport",
    "CorruptTool",
    "Diagnosis",
    "FaultInjector",
    "FlakyTool",
    "HistoryLoss",
    "Judge",
    "Metric",
    "MetricDelta",
    "OpenAIJudge",
    "PromptInjection",
    "StubJudge",
    "Verdict",
    "RunResult",
    "Runner",
    "Scorecard",
    "SlowTool",
    "Span",
    "Suite",
    "Task",
    "TaskFlip",
    "TaskResult",
    "Tool",
    "ToolRegistry",
    "Trace",
    "Tracer",
    "Turn",
    "TurnFlip",
    "TurnResult",
    "__version__",
    "carries",
    "compare",
    "compare_files",
    "compose",
    "contains",
    "diagnose",
    "equals",
    "evaluate",
    "every_turn",
    "load_report",
    "function_agent",
    "judge_scorers",
    "llm_faithfulness",
    "llm_relevance",
    "llm_safety",
    "matches",
    "never_contains",
    "not_contains",
    "wilson_interval",
    "only_numbers",
    "predicate",
    "score_all",
    "write_explorer",
]

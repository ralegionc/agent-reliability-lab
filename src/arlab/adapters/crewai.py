"""CrewAI adapter.

Same principle as the LangGraph adapter: CrewAI attaches tools to agents at
construction time, so the harness takes a **crew factory** that receives bridged
tools and returns a ``Crew``. Rebuilding per attempt is what keeps fault
injection and tracing in force.

Usage::

    from crewai import Agent, Crew, Task
    from arlab.adapters import CrewAIAgent

    def build_crew(tools):
        researcher = Agent(role="Researcher", goal="Answer accurately",
                           backstory="...", tools=tools)
        return Crew(agents=[researcher], tasks=[...])

    agent = CrewAIAgent(crew_factory=build_crew, name="my-crew")

Conversations: ``kickoff`` is stateless, so the transcript so far is passed as an
extra input (empty on turn 1). Use it in a task description, for example
``"Conversation so far: {history}. Now answer: {question}"``. A crew that never
mentions ``{history}`` will not see earlier turns (unless it has its own memory;
the crew object is reused within a conversation).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from ..agent import AgentContext, AgentResult, BaseAgent
from .bridge import to_crewai_tools

_CREW = "arlab.crewai.crew"


class CrewAIAgent(BaseAgent):
    """Wrap a CrewAI crew so `arlab` can evaluate it."""

    def __init__(
        self,
        crew: Any = None,
        crew_factory: Callable[[list[Any]], Any] | None = None,
        name: str = "crewai-agent",
        inputs_key: str = "question",
        output_extractor: Callable[[Any], Any] | None = None,
        history_key: str = "history",
    ):
        if crew is None and crew_factory is None:
            raise ValueError("provide either `crew` or `crew_factory`")
        if crew is not None and crew_factory is None:
            warnings.warn(
                "CrewAIAgent was given a pre-built crew, so its tools bypass arlab's "
                "registry: fault injection and tool tracing will NOT apply. Pass "
                "`crew_factory` to enable them.",
                UserWarning,
                stacklevel=2,
            )
        self.crew = crew
        self.crew_factory = crew_factory
        self.name = name
        self.inputs_key = inputs_key
        self.output_extractor = output_extractor or extract_crew_output
        self.history_key = history_key

    def run(self, ctx: AgentContext) -> AgentResult:
        crew = self.crew
        if self.crew_factory is not None:
            crew = ctx.state.get(_CREW)
            if crew is None:
                crew = self.crew_factory(to_crewai_tools(ctx.tools))
                ctx.state[_CREW] = crew

        inputs = {self.inputs_key: str(ctx.task_input)}
        # Turn 1 of a conversation is indistinguishable from a single-shot task, so a
        # template that uses {history} needs the key there too.
        inputs[self.history_key] = "\n".join(f"{m['role']}: {m['content']}" for m in ctx.history)
        result = crew.kickoff(inputs=inputs)
        return AgentResult(answer=self.output_extractor(result))


def extract_crew_output(result: Any) -> Any:
    """Pull the final text out of a CrewAI result object across versions."""
    for attr in ("raw", "output", "result", "final_output"):
        if hasattr(result, attr):
            value = getattr(result, attr)
            if value is not None:
                return value
    if isinstance(result, dict):
        for key in ("raw", "output", "result", "answer"):
            if key in result:
                return result[key]
    return str(result)

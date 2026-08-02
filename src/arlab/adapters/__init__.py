"""Adapters for third-party agent frameworks.

Each adapter wraps a framework-native agent in the `arlab`
:class:`~arlab.agent.Agent` interface while routing its tool calls back through
the traced (and possibly fault-injected) registry — see :mod:`arlab.adapters.bridge`.

Framework SDKs are imported lazily, so ``import arlab.adapters`` works whether or
not LangGraph or CrewAI is installed.
"""
from .bridge import BridgedTool, bridge_tools, to_crewai_tools, to_langchain_tools
from .crewai import CrewAIAgent, extract_crew_output
from .langgraph import LangGraphAgent, extract_last_message

__all__ = [
    "BridgedTool",
    "CrewAIAgent",
    "LangGraphAgent",
    "bridge_tools",
    "extract_crew_output",
    "extract_last_message",
    "to_crewai_tools",
    "to_langchain_tools",
]

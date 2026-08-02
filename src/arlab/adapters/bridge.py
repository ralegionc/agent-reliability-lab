"""Bridging arlab tools into third-party agent frameworks.

This is the load-bearing piece of every adapter. LangGraph, CrewAI and friends
each want tools in their own format — but if the framework calls the *original*
function directly, the harness loses tracing and, more importantly, fault
injection silently stops applying. The evaluation would then measure a
completely different system than the one it reports on.

So every bridged tool is a thin shim that calls back into the arlab
:class:`~arlab.tools.ToolRegistry` it was built from. Whatever fault policy wraps
that registry stays in force, and every call still lands in the trace.
"""
from __future__ import annotations

from typing import Any

from ..tools import ToolRegistry


class BridgedTool:
    """Framework-agnostic callable that proxies back into a arlab registry.

    Exposes the several method names different frameworks reach for
    (``invoke`` / ``run`` / ``_run`` / ``__call__``) so it duck-types widely
    even without a framework installed.
    """

    def __init__(self, registry: ToolRegistry, name: str, description: str = ""):
        self.registry = registry
        self.name = name
        self.description = description or f"arlab tool: {name}"
        # Some frameworks introspect these attributes.
        self.args_schema = None
        self.return_direct = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.registry.call(self.name, *args, **kwargs)

    # Aliases various frameworks look for.
    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        # LangChain often invokes with a single dict of arguments.
        if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            return self.registry.call(self.name, **args[0])
        return self(*args, **kwargs)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self.invoke(*args, **kwargs)

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        return self.invoke(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<BridgedTool {self.name!r}>"


def bridge_tools(registry: ToolRegistry) -> list[BridgedTool]:
    """Wrap every tool in ``registry`` as a framework-agnostic shim."""
    return [
        BridgedTool(registry, name, registry._tools[name].description)
        for name in registry.names()
    ]


def to_langchain_tools(registry: ToolRegistry) -> list[Any]:
    """Convert to LangChain ``StructuredTool`` objects when available.

    Falls back to :class:`BridgedTool` shims if ``langchain_core`` is not
    installed, so importing this module never hard-fails.
    """
    shims = bridge_tools(registry)
    try:
        from langchain_core.tools import StructuredTool
    except ImportError:
        return list(shims)

    out = []
    for shim in shims:
        out.append(
            StructuredTool.from_function(
                func=_positional_adapter(shim),
                name=shim.name,
                description=shim.description,
            )
        )
    return out


def to_crewai_tools(registry: ToolRegistry) -> list[Any]:
    """Convert to CrewAI tools when available, else return the shims."""
    shims = bridge_tools(registry)
    try:
        from crewai_tools import BaseTool  # type: ignore
    except ImportError:
        return list(shims)

    out = []
    for shim in shims:
        # Build a concrete BaseTool subclass per bridged tool.
        cls = type(
            f"Arlab_{shim.name}",
            (BaseTool,),
            {
                "name": shim.name,
                "description": shim.description,
                "_run": staticmethod(_positional_adapter(shim)),
            },
        )
        out.append(cls())
    return out


def _positional_adapter(shim: BridgedTool):
    """Give the shim a plain ``(query: str)`` signature for schema inference.

    Most framework tool wrappers introspect the function signature to build an
    argument schema; ``*args/**kwargs`` infers poorly. Single-string input covers
    the overwhelming majority of agent tools.
    """

    def _fn(query: str = "") -> Any:
        return shim(query)

    _fn.__name__ = shim.name
    _fn.__doc__ = shim.description
    return _fn

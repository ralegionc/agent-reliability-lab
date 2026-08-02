"""Load an evaluation spec from a Python file.

A suite file is any ``.py`` that exposes module-level names the CLI can find:

    AGENT          : an Agent instance (required)
    SUITE          : a Suite instance (required)
    TOOLS_FACTORY  : a zero-arg callable returning a ToolRegistry (required)
    FAULTS         : optional dict[str, FaultPolicy]
    REPEATS        : optional int
    SCORERS        : optional list[Scorer] (defaults to DEFAULT_SCORERS; supply
                     this to add LLM-judge scorers)

Using a Python file (rather than pure YAML) keeps agents/tools first-class while
still giving the CLI a single entrypoint to discover.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EvalSpec:
    agent: Any
    suite: Any
    tools_factory: Any
    faults: dict[str, Any]
    repeats: int
    scorers: list[Any] | None = None


def load_spec(path: str | Path) -> EvalSpec:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(f"arlab_suite_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    missing = [n for n in ("AGENT", "SUITE", "TOOLS_FACTORY") if not hasattr(module, n)]
    if missing:
        raise AttributeError(
            f"{path.name} is missing required name(s): {', '.join(missing)}"
        )

    return EvalSpec(
        agent=module.AGENT,
        suite=module.SUITE,
        tools_factory=module.TOOLS_FACTORY,
        faults=getattr(module, "FAULTS", {}) or {},
        repeats=int(getattr(module, "REPEATS", 1)),
        scorers=getattr(module, "SCORERS", None),
    )

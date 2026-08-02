"""Default demo suite — the resilient agent under a matrix of fault conditions.

Run it:  ``arlab run examples/suites/demo_suite.py``

Swap ``ResilientAgent`` for ``BrittleAgent`` (below) to watch the reliability
score collapse under the same faults — the core demonstration of the lab.
"""
import os
import sys

# Make the examples/ package importable when run via the CLI from repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import BrittleAgent, ResilientAgent, build_suite, make_tools  # noqa: E402

from arlab import CorruptTool, FlakyTool, SlowTool, compose  # noqa: E402

# The agent under test. Set ARLAB_BRITTLE=1 to evaluate the brittle baseline.
AGENT = BrittleAgent() if os.environ.get("ARLAB_BRITTLE") else ResilientAgent()

SUITE = build_suite()
TOOLS_FACTORY = make_tools

# Baseline is always run automatically; these are the adversarial conditions.
FAULTS = {
    "flaky@0.4": FlakyTool(rate=0.4, seed=7),
    "corrupt@0.5": CorruptTool(rate=0.5, seed=7),
    "slow@250ms": SlowTool(rate=1.0, seed=7, extra_ms=250),
    "flaky+corrupt": compose(FlakyTool(rate=0.3, seed=3), CorruptTool(rate=0.3, seed=9)),
}

# Repeat each task to measure flakiness (non-determinism under faults).
REPEATS = 6

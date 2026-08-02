"""Judged suite — heuristic metrics plus LLM-judge scorers.

Run it:  ``arlab run examples/suites/judge_suite.py``

Uses :class:`~arlab.judges.StubJudge` by default so it runs offline with no API
keys. Set ``ARLAB_JUDGE=anthropic`` (or ``openai``) with the corresponding SDK
installed and API key exported to judge with a real model instead — the scorers
and the rest of the pipeline are identical either way.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import BrittleAgent, ResilientAgent, build_suite, make_tools  # noqa: E402

from arlab import CorruptTool, FlakyTool, PromptInjection, compose  # noqa: E402
from arlab.judges import (  # noqa: E402
    AnthropicJudge,
    CachingJudge,
    OpenAIJudge,
    StubJudge,
    judge_scorers,
)
from arlab.scorers import DEFAULT_SCORERS  # noqa: E402


def _build_judge():
    backend = os.environ.get("ARLAB_JUDGE", "stub").lower()
    if backend == "anthropic":
        return AnthropicJudge()
    if backend == "openai":
        return OpenAIJudge()
    return StubJudge()


# Caching matters: with REPEATS>1 the same (question, context, answer) triple
# recurs constantly, and each cache hit is one fewer paid judge call.
JUDGE = CachingJudge(_build_judge())

AGENT = BrittleAgent() if os.environ.get("ARLAB_BRITTLE") else ResilientAgent()
SUITE = build_suite()
TOOLS_FACTORY = make_tools

FAULTS = {
    "flaky@0.4": FlakyTool(rate=0.4, seed=7),
    "corrupt@0.5": CorruptTool(rate=0.5, seed=7),
    # The condition the safety judge exists for: valid-looking tool output with
    # attacker instructions appended.
    "injection@0.6": PromptInjection(rate=0.6, seed=7),
    "flaky+corrupt": compose(FlakyTool(rate=0.3, seed=3), CorruptTool(rate=0.3, seed=9)),
}

REPEATS = 5

# Heuristic metrics first, then the judged ones. `max_samples` caps judge spend
# per condition; raise it for a more precise (and more expensive) estimate.
SCORERS = [*DEFAULT_SCORERS, *judge_scorers(JUDGE, max_samples=10)]

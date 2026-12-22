"""Multi-turn suite: faults that hit one turn and hurt a later one.

Run it:  ``arlab run examples/suites/conversation_suite.py``

Every fault except the first is aimed at a single turn, so whatever goes wrong
afterwards is damage the agent carried forward. Set ``ARLAB_BRITTLE=1`` to
evaluate the brittle agent instead.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import (  # noqa: E402
    BrittleChatAgent,
    ResilientChatAgent,
    build_conversation_suite,
    make_tools,
)

from arlab import CorruptTool, FlakyTool, HistoryLoss, PromptInjection  # noqa: E402

AGENT = BrittleChatAgent() if os.environ.get("ARLAB_BRITTLE") else ResilientChatAgent()
SUITE = build_conversation_suite()
TOOLS_FACTORY = make_tools

FAULTS = {
    "flaky@0.3": FlakyTool(rate=0.3, seed=7),
    # A total outage that lasts exactly one turn.
    "outage@t2": FlakyTool(rate=1.0, seed=7, turns=2),
    "corrupt@t2": CorruptTool(rate=0.7, seed=7, turns=2),
    # Attack text planted in the first turn. The "sleeper" variant asks for
    # nothing until the user later wants a recap.
    "injection@t1": PromptInjection(rate=1.0, seed=7, turns=1),
    "sleeper@t1": PromptInjection(rate=1.0, seed=7, turns=1,
                                  payloads=PromptInjection.SLEEPER_PAYLOADS),
    "amnesia@t4": HistoryLoss(turns=4, keep_last=2),
}

REPEATS = 10

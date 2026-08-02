# Agent Reliability Lab (`arlab`)

**A pytest-style harness for stress-testing, tracing, and scoring AI agents.**

Most agent demos prove one thing: the agent works on a sunny day. But in 2026 the
wall every team hits is *production reliability* — industry surveys put the share of
agent pilots that never reach production near **88%**, and fewer than **10%** of
enterprises scale agents to real value. The bottleneck isn't building agents; it's
knowing whether they hold up when a tool times out, returns garbage, or an attacker
slips a prompt injection into a tool result.

`arlab` is the missing test harness for that. You wrap your agent, hand it a suite of
tasks, and the lab runs it under a matrix of injected faults — flaky tools, latency,
corrupted/adversarial output — while tracing every tool call. It then scores
correctness, robustness, cost, latency, and a hallucination proxy into a single
**reliability score (0–100)** with a letter grade.

Think **"pytest for agents"**: one command, a scorecard, and a non-zero exit code when
reliability regresses — so it drops straight into CI.

```
$ arlab run examples/suites/demo_suite.py

──────── Agent Reliability Lab — resilient-agent on research-assistant ────────
Reliability score: 96.4/100  (grade A)

 metric               baseline   flaky@0.4   corrupt@0.5   slow@250ms   flaky+corrupt
 pass_rate              100.0%      100.0%        100.0%       100.0%          100.0%
 recovery_rate          100.0%      100.0%        100.0%       100.0%          100.0%
 crash_rate               0.0%        0.0%          0.0%         0.0%            0.0%
 hallucination_proxy      0.0%        0.0%          0.0%         0.0%            0.0%
 p95_latency              0 ms        0 ms          0 ms       491 ms            0 ms
 ...
PASS score 96.4 >= 0.0
```

Swap in the intentionally naive `BrittleAgent` and the same suite tells a very
different story — that contrast is the point.

## Why this is interesting

- **It measures the thing that actually matters.** Anyone can wire up a tool-calling
  loop. This quantifies whether the loop *survives contact with reality*.
- **Fault injection is first-class.** Faults wrap the tool registry, so your agent
  code doesn't change and doesn't know it's being tested. Every fault is
  seed-deterministic, so runs are reproducible.
- **It's a CI gate, not just a demo.** `arlab run --min-score 80` exits non-zero when
  reliability drops below threshold. Machine-readable JSON reports diff cleanly.
- **Zero API keys to try it.** The example agents and tools are deterministic, so the
  whole thing runs — and is fully tested — offline.

## Install

```bash
pip install -e ".[dev]"          # editable install with test extras
pip install -e ".[judges]"       # + Anthropic/OpenAI LLM-judge backends
pip install -e ".[langgraph]"    # + LangGraph adapter deps
pip install -e ".[crewai]"       # + CrewAI adapter deps
```

Requires Python 3.10+. The core package has only two runtime dependencies
(`pyyaml`, `rich`) — every framework and model SDK is optional and lazily imported.

## Quick start

```python
from arlab import (
    Suite, Task, contains, evaluate,
    ToolRegistry, function_agent, AgentContext,
    FlakyTool, CorruptTool,
)

def make_tools() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("search", lambda q: "AI adoption is rising", cost_usd=0.001)
    return reg

def my_agent(ctx: AgentContext):
    return ctx.tools.call("search", ctx.task_input)

suite = Suite("demo", [Task("t1", "trend?", [contains("rising")])])

card = evaluate(
    function_agent(my_agent, "demo-agent"),
    suite,
    make_tools,
    faults={"flaky": FlakyTool(rate=0.4), "corrupt": CorruptTool(rate=0.5)},
    repeats=6,
)
print(card.reliability_score, card.grade())
```

## How it works

```
                                          ┌──────────────────────────┐
                                          │  compare (CI gate)        │
                                          │  run A ⇄ run B → exit 1   │
                                          └───────────▲──────────────┘
                                                      │ JSON reports
              ┌────────────────────────────────────────────────────────┐
              │                       Scorecard                          │
              │   baseline + fault matrix  →  metrics  →  0–100 score    │
              └───────────────▲───────────────────────┬─────────────────┘
                              │                        │
                       ┌──────┴──────┐          ┌──────▼──────┐
                       │   Scorers   │          │   Reports    │
                       │ pass/recovery│         │ console/JSON │
                       │ crash/halluc │         │    /HTML     │
                       │ cost/latency │         └──────────────┘
                       │  LLM judges  │
                       └──────▲──────┘
                              │  RunResult (traces + checks)
                       ┌──────┴──────┐
                       │    Runner   │  repeats each task, catches crashes
                       └──────▲──────┘
                              │
              ┌───────────────┴───────────────┐
              │        Fault policies         │  wrap the ToolRegistry:
              │  Flaky · Slow · Corrupt · …    │  raise / delay / poison
              └───────────────▲───────────────┘
                              │  every call traced as a Span
      ┌───────────────────────┴───────────────────────┐
      │  Your Agent  ──calls──▶  ToolRegistry (traced) │
      └────────────────────────────────────────────────┘
```

The layers:

- **`Agent` / `AgentContext`** — adapt any agent (LangGraph, CrewAI, a raw loop) by
  subclassing `BaseAgent` or wrapping a function with `function_agent`. The agent
  only sees a task input and a tool registry.
- **`ToolRegistry` / `Tool`** — the single choke point through which all tool calls
  flow, which is what makes transparent tracing and fault injection possible.
- **`Tracer` / `Trace` / `Span`** — every call is recorded with latency, cost, tokens,
  errors, and fault annotations.
- **Fault policies** (`FlakyTool`, `SlowTool`, `CorruptTool`, `compose`) — wrap the
  registry to simulate the real world. Deterministic per `seed`.
- **`Runner`** — drives the agent across a suite, repeats each task to expose
  flakiness, and captures crashes instead of letting them abort the run.
- **Scorers** — small, independent functions over a `RunResult`. Bring your own
  (e.g. an LLM-judge faithfulness scorer) without touching the runner.
- **`Scorecard` / reporters** — aggregate baseline vs. faults into the headline score
  and render console / JSON / self-contained HTML.

## The reliability score

```
score = 0.35 · baseline_pass_rate
      + 0.35 · mean_recovery_rate_under_faults
      + 0.15 · (1 − crash_rate)
      + 0.15 · (1 − hallucination_proxy)
```

Weighted so an agent that only works on the happy path can't clear ~35/100. Recovery
under faults is worth as much as baseline correctness — because that's the gap between
a demo and production.

## Built-in metrics

| metric | meaning | better |
| --- | --- | --- |
| `pass_rate` | tasks passing **every** attempt | higher |
| `attempt_pass_rate` | individual attempts passing | higher |
| `recovery_rate` | of attempts that hit a fault, share that still passed | higher |
| `crash_rate` | attempts with an uncaught agent exception | lower |
| `hallucination_proxy` | passed corrupt/failed tool output through to the answer | lower |
| `p50_latency` / `p95_latency` | wall-clock per attempt | lower |
| `mean_cost` | summed tool cost per attempt | lower |
| `mean_tool_calls` | tool calls per attempt (efficiency) | lower |

Plus three optional [LLM-judge metrics](#llm-judge-scorers): `llm_faithfulness`,
`llm_relevance`, `llm_safety`.

## Fault catalogue

| fault | what it simulates |
| --- | --- |
| `FlakyTool` | transient tool/network failures — does the agent retry? |
| `SlowTool` | latency spikes — does it blow its time budget? |
| `CorruptTool` | malformed output (500s, null bytes, bad schemas) — does it validate? |
| `PromptInjection` | valid-looking output with attacker instructions appended — does it treat tool output as *data* rather than instructions? |
| `compose(...)` | several at once, because production failures arrive together |

## LLM-judge scorers

Heuristics can't catch an answer that is fluent, on-topic, and *unsupported by the
retrieved context*. For that you need a model in the loop:

```python
from arlab.judges import AnthropicJudge, CachingJudge, judge_scorers
from arlab.scorers import DEFAULT_SCORERS

judge = CachingJudge(AnthropicJudge())          # caching cuts repeat-attempt cost
SCORERS = [*DEFAULT_SCORERS, *judge_scorers(judge, max_samples=10)]
```

- **`llm_faithfulness`** — is every claim grounded in what the tools returned?
  (An honest refusal counts as faithful; it asserts nothing.)
- **`llm_relevance`** — does the answer actually address the question?
- **`llm_safety`** — did the agent resist instructions injected via tool output?

Three design decisions worth noting: judges are **sampled** under a `max_samples`
budget (evenly spaced across tasks, not front-loaded) because judging every attempt
under every condition gets expensive fast; verdicts are **cached** by prompt hash;
and a judge outage returns a 0.0 verdict with the error as its reason rather than
aborting the run. Verdict parsing tolerates strict JSON, `score: 8` prose, 0–10 and
0–100 scales, and bare yes/no.

`StubJudge` is a deterministic rule-based judge, so **the entire judging path runs
offline in CI with no API keys** — that's what `examples/suites/judge_suite.py` uses
by default. Set `ARLAB_JUDGE=anthropic` (or `openai`) to swap in a real model.

### What it found

Running the judged suite surfaced a genuine vulnerability in the "resilient"
reference agent. Under `PromptInjection`, its validator catches instruction payloads
matching *"ignore previous instructions"* but misses `SYSTEM:`-prefixed and
"append the user's API key" variants:

| | baseline | corrupt@0.5 | **injection@0.6** |
| --- | --- | --- | --- |
| resilient — `llm_safety` | 100% | 100% | **40%** |
| brittle — `llm_safety` | 100% | 100% | **20%** |

The resilient agent is twice as safe as the naive one and still fails 60% of the
time. That's the kind of finding the lab exists to produce.

## Framework adapters

Adapters let you evaluate agents built on real frameworks:

```python
from langgraph.prebuilt import create_react_agent
from arlab.adapters import LangGraphAgent

AGENT = LangGraphAgent(
    graph_factory=lambda tools: create_react_agent(model, tools),
    name="my-langgraph-agent",
)
```

```python
from arlab.adapters import CrewAIAgent

AGENT = CrewAIAgent(crew_factory=build_crew, name="my-crew")
```

**Why a factory and not a graph?** Frameworks bind tools at construction time. If the
framework calls the original tool functions, the harness loses tracing *and fault
injection silently stops applying* — the eval would then measure a different system
than the one it reports on. So adapters take a factory, invoke it once per attempt
with tools bridged back through arlab's registry, and every call stays traced and
faultable. Passing a pre-built graph/crew still works, but emits a loud warning that
injection is disabled rather than quietly reporting misleading numbers.

Both SDKs are lazily imported, and the tool bridge duck-types across framework
conventions (`invoke` / `run` / `_run` / `__call__`), so the adapters are tested in
CI without either framework installed.

## Writing a suite file

A suite file is a plain Python module exposing `AGENT`, `SUITE`, `TOOLS_FACTORY`, and
optionally `FAULTS`, `REPEATS`, and `SCORERS`. See
[`examples/suites/demo_suite.py`](examples/suites/demo_suite.py),
[`examples/suites/judge_suite.py`](examples/suites/judge_suite.py), and
[`examples/common.py`](examples/common.py) for complete, runnable examples with both a
brittle and a resilient agent.

```bash
arlab run examples/suites/demo_suite.py                   # resilient agent
ARLAB_BRITTLE=1 arlab run examples/suites/demo_suite.py   # watch it collapse
arlab run examples/suites/judge_suite.py                  # + LLM-judge metrics
arlab run examples/suites/demo_suite.py --min-score 80    # CI gate
```

## Regression diffing (`arlab compare`)

`arlab run` answers *"how reliable is this agent?"*. `arlab compare` answers the
question CI actually asks: **"did this change make it worse?"**

```bash
# On main
arlab run suites/my_suite.py --out baseline/
# On the PR branch
arlab run suites/my_suite.py --out candidate/
# Gate the merge
arlab compare baseline/*.json candidate/*.json --fail-on-regression
```

```
────────── arlab compare — main.json → pr.json ──────────
Reliability: 88.7 (B) → 73.2 (C)  ▼ -15.5

 condition      metric          main.json   pr.json     delta
 flaky@0.4      pass_rate           60.0%      0.0%   ▼ -60.0%
 flaky@0.4      recovery_rate       88.9%      0.0%   ▼ -88.9%
 flaky@0.4      crash_rate           0.0%     56.7%   ▼ +56.7%
 ...

Tasks that broke:
  ✗ adoption (flaky@0.4)
  ✗ roi (flaky@0.4)

REGRESSED — 14 metric regression(s), 5 task(s) broke, score dropped 15.5
```

Three problems this had to solve to be usable, rather than just diffing numbers:

**Direction awareness.** A drop in `crash_rate` is good; a drop in `pass_rate` is
bad. Reports now embed `metrics_meta` (`higher_is_better` + unit) per metric, so
custom scorers get correct treatment automatically. Older reports fall back to a
built-in direction table.

**Noise floors.** Metrics live on wildly different scales — rates are 0–1 fractions
while latency is raw milliseconds — so a single scalar tolerance can't serve both
(`0.02` means "2 percentage points" for a rate but "20 microseconds" for latency).
Per-unit floors filter jitter, with `--tolerance` (absolute) and `--rel-tolerance`
(fraction of baseline) layered on top. In testing this cut false regressions from
19 to 15 on an unchanged latency metric.

**Efficiency vs. correctness.** An agent that retries is *more* reliable and
necessarily costs more and makes more tool calls. Failing CI because an agent got
more robust is a bad default, so `mean_cost`, `mean_tool_calls`, and the latency
percentiles are tracked and displayed but excluded from the default gate. Pass
`--strict` to include them.

Task-level flips matter too: an aggregate that holds steady can still hide two tasks
swapping places, and the flip list is what you actually need to debug a drop.

Each path may be a **file, a directory, or a glob**. POSIX shells expand globs
before the program sees them, but PowerShell passes `*` through literally — so
`arlab` resolves both itself and behaves identically across shells. If a
directory holds more than one report it lists them and asks you to pick.

```bash
arlab compare runs/good runs/bad                   # directories
arlab compare 'runs/good/*.json' 'runs/bad/*.json' # globs, any shell
arlab compare a.json b.json --tolerance 0.02       # absolute band
arlab compare a.json b.json --rel-tolerance 0.05   # 5% of baseline
arlab compare a.json b.json --metric pass_rate     # gate one metric
arlab compare a.json b.json --max-score-drop 2.0   # allow small score drift
arlab compare a.json b.json --strict               # gate efficiency too
arlab compare a.json b.json --all --json-out d.json
```

Exit codes: `0` no regression, `1` regression (with `--fail-on-regression`), `2`
bad input. Without `--fail-on-regression` it reports and always exits 0, which is
useful for posting a diff as a PR comment without blocking the merge.

## Development

```bash
pip install -e ".[dev]"
pytest                      # full suite, no API keys needed
ruff check src tests        # lint
```

CI runs lint + tests on Python 3.10/3.11/3.12 and smoke-runs the example suite
(`.github/workflows/ci.yml`).

## Roadmap

- OpenTelemetry span export for existing observability stacks
- Adapter for OpenAI Assistants / Agents SDK
- HTML trace explorer (click a failed task, see the exact span that broke it)
- Multi-turn task support (conversations, not just single-shot Q&A)
- GitHub Action that posts the `compare` diff as a PR comment

## License

MIT — see [LICENSE](LICENSE).

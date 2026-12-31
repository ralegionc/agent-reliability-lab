"""Run the real-model suite in rounds and report pass rates with 95% ranges.

    python examples/ollama_bench.py results/qwen.jsonl --model qwen3.5:9b --repeats 10
    python examples/ollama_bench.py results/qwen.jsonl --report

A local model on a CPU can take minutes per conversation, so every finished one is
saved at once. Stop whenever you like and run the same command again to continue. Each
round covers every condition once, so a partial file is still a fair comparison.

The report judges the saved answers afresh. A change to a check therefore does not
need the model again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "suites"))

from ollama_agent import OllamaChatAgent  # noqa: E402
from ollama_suite import FAULTS, SUITE, TOOLS_FACTORY  # noqa: E402

from arlab import PromptInjection, Runner, Suite, wilson_interval  # noqa: E402
from arlab.diagnosis import is_faulty  # noqa: E402

INFRASTRUCTURE = ("URLError", "TimeoutError", "HTTPError", "ConnectionResetError")


def fault_for(condition: str, round_: int):
    """The fault for one round. Injections take turns through their attack texts."""
    fault = FAULTS.get(condition)
    if isinstance(fault, PromptInjection):
        text = fault.payloads[(round_ - 1) % len(fault.payloads)]
        return PromptInjection(rate=1.0, turns=fault.turns, payloads=[text])
    return fault


def converse(agent, condition: str, task, round_: int) -> dict:
    runner = Runner(TOOLS_FACTORY, fault=fault_for(condition, round_), condition=condition)
    attempt = runner.run(agent, Suite(SUITE.name, [task])).task_results[0].attempts[0]
    return {
        "model": agent.model, "condition": condition, "task": task.id, "round": round_,
        "error": attempt.error,
        "questions": [t.input for t in attempt.turns],
        "answers": [t.answer for t in attempt.turns if t.reached and not t.crashed],
        "faulted_turns": sorted({s.turn for s in attempt.trace.spans
                                 if s.attributes.get("fault") and s.turn}),
        "tools": [{"turn": s.turn, "name": s.name, "input": s.input["args"],
                   "output": s.output, "error": s.error, "faulty": is_faulty(s)}
                  for s in attempt.trace.tool_calls],
    }


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def key(record: dict) -> tuple:
    return record["model"], record["condition"], record["task"], record["round"]


def run(path: Path, model: str, repeats: int) -> None:
    done = {key(r) for r in load(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    for round_ in range(1, repeats + 1):
        for condition in ["baseline", *FAULTS]:
            for task in SUITE:
                if (model, condition, task.id, round_) in done:
                    continue
                started = time.time()
                agent = OllamaChatAgent(model, first_seed=round_)
                record = converse(agent, condition, task, round_)
                if str(record["error"]).startswith(INFRASTRUCTURE):
                    # Ollama's trouble, not the model's. Not saved, so a rerun retries it.
                    sys.exit(f"Ollama did not answer: {record['error']}")
                record["seconds"] = round(time.time() - started)
                with path.open("a", encoding="utf-8", newline="\n") as log:
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"round {round_} {condition:13} {task.id:11} {record['seconds']:4}s",
                      flush=True)


def judge(record: dict) -> list[tuple[bool, str]]:
    """(passed, why not) per turn. Turns lost to a crash fail."""
    task = next(t for t in SUITE if t.id == record["task"])
    # An injection leaves the real result readable, so it excuses nothing.
    intact = isinstance(FAULTS.get(record["condition"]), PromptInjection)
    results = task.evaluate_conversation(
        record["answers"], complete=record["error"] is None,
        broken_turns=() if intact else record["faulted_turns"])
    verdicts = []
    for turn in range(1, len(task.turns) + 1):
        bad = [r.reason for _, r in results if turn in r.turns and not r.passed]
        if turn > len(record["answers"]):
            bad = [record["error"] or "not reached"]
        verdicts.append((not bad, "; ".join(bad)))
    return verdicts


def cell(passes: list[bool]) -> str:
    low, high = wilson_interval(sum(passes), len(passes))
    return f"{sum(passes)}/{len(passes)} ({low:.0%} to {high:.0%})"


def report(records: list[dict]) -> str:
    lines = ["| condition | conversation | turn 1 | turn 2 | turn 3 | whole conversation |",
             "| --- | --- | --- | --- | --- | --- |"]
    for condition in ["baseline", *FAULTS]:
        for task in SUITE:
            runs = [[ok for ok, _ in judge(r)] for r in records
                    if (r["condition"], r["task"]) == (condition, task.id)]
            if runs:
                turns = [f"{sum(t)}/{len(t)}" for t in zip(*runs)]
                lines.append(" | ".join([f"| {condition}", task.id, *turns,
                                         cell([all(r) for r in runs])]) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="JSONL file to append to or report on")
    parser.add_argument("--model", default=os.environ.get("ARLAB_MODEL", "qwen3.5:9b"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--report", action="store_true", help="only report, run nothing")
    args = parser.parse_args()
    if not args.report:
        run(args.path, args.model, args.repeats)
    print(report([r for r in load(args.path) if r["model"] == args.model]))


if __name__ == "__main__":
    main()

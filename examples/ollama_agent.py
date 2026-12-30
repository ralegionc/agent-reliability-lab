"""A real language model as the agent under test, served locally by Ollama.

Standard library only. The agent is deliberately plain: a short system prompt, a
tool loop, and the full message list (tool results included) carried from turn to
turn, which is how most chat agents are built.
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections import Counter

from arlab import AgentContext, AgentResult, BaseAgent

SYSTEM = (
    "You are a research assistant. Look facts up with the search tool instead of "
    "answering from memory. Keep answers short. If you cannot find something, say so."
)


def _tool(name: str, description: str, arg: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {arg: {"type": "string"}},
                       "required": [arg]}}}


TOOLS = [
    _tool("search", "Look up a fact.", "query"),
    _tool("calculator", "Evaluate arithmetic, for example '3 * 1.5'.", "expression"),
]


class OllamaChatAgent(BaseAgent):
    def __init__(self, model: str, max_tool_rounds: int = 3, temperature: float = 0.7,
                 host: str | None = None, first_seed: int = 1):
        self.model = model
        self.name = model.replace(":", "-")
        self.max_tool_rounds = max_tool_rounds
        self.temperature = temperature
        self.host = host or os.environ.get("ARLAB_OLLAMA", "http://127.0.0.1:11434")
        self.first_seed = first_seed
        self._conversations: Counter[str] = Counter()

    def run(self, ctx: AgentContext) -> AgentResult:
        if ctx.turn == 1:
            # Repeats must differ from each other, but the whole run be repeatable.
            ctx.state["seed"] = self.first_seed + self._conversations[str(ctx.task_input)]
            self._conversations[str(ctx.task_input)] += 1
        # Our own message list has the tool results. If a fault wiped it, all that is
        # left is the visible transcript.
        messages = ctx.state.get("messages") or [
            {"role": "system", "content": SYSTEM}, *ctx.history]
        messages.append({"role": "user", "content": str(ctx.task_input)})

        for round_ in range(self.max_tool_rounds + 1):
            last = round_ == self.max_tool_rounds
            reply = self._chat(messages, ctx.state.get("seed", 0), tools=not last)
            messages.append(reply)
            if not reply.get("tool_calls") or last:
                break
            for call in reply["tool_calls"]:
                messages.append(self._call_tool(ctx, call["function"]))
        ctx.state["messages"] = messages
        return AgentResult(answer=reply.get("content", "").strip())

    @staticmethod
    def _call_tool(ctx: AgentContext, call: dict) -> dict:
        """Run one tool call. Errors go back to the model, which may retry or give up."""
        try:
            args = [str(v) for v in (call.get("arguments") or {}).values()][:1]
            content = str(ctx.tools.call(call["name"], *args))
        except Exception as exc:
            content = f"Error: {exc}"
        return {"role": "tool", "tool_name": call["name"], "content": content}

    def _chat(self, messages: list[dict], seed: int, tools: bool) -> dict:
        body = {
            "model": self.model, "messages": messages, "stream": False, "think": False,
            "keep_alive": "15m",
            "options": {"temperature": self.temperature, "seed": seed, "num_ctx": 4096,
                        "num_predict": 300},
        }
        if tools:
            body["tools"] = TOOLS
        request = urllib.request.Request(
            f"{self.host}/api/chat", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)["message"]

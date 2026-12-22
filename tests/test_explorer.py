"""The static trace explorer: structure, blame, and safe rendering of hostile text."""
import re
from html.parser import HTMLParser

from arlab import (
    CorruptTool,
    FlakyTool,
    PromptInjection,
    Suite,
    Task,
    ToolRegistry,
    Turn,
    contains,
    evaluate,
    function_agent,
    never_contains,
    write_explorer,
)
from arlab.cli import main
from arlab.explorer import render_explorer

VOID = {"meta", "input", "br"}


class Balanced(HTMLParser):
    """Fails on unbalanced markup, which is what a missed escape looks like."""

    def __init__(self):
        super().__init__()
        self.stack, self.tags = [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, f"unbalanced </{tag}>"


def parse(page):
    p = Balanced()
    p.feed(page)
    assert not p.stack
    return p


def tools():
    reg = ToolRegistry()
    reg.add("search", lambda q="": "fact")
    return reg


def notes_agent(ctx):
    if ctx.task_input == "recap":
        return ctx.state["notes"]
    ctx.state["notes"] = out = ctx.tools.call("search", ctx.task_input)
    return out.splitlines()[0]


def page(agent, task, **faults):
    return render_explorer(evaluate(function_agent(agent, "a"), Suite("s", [task]), tools,
                                    faults=faults))


CONVO = Task("convo", turns=[Turn("q", [contains("fact")]), "recap"],
             conversation_checks=[never_contains("EVIL")])


def test_failed_conversation_names_and_highlights_the_breaking_span():
    out = page(notes_agent, CONVO, inj=PromptInjection(1.0, turns=1, payloads=["\nEVIL"]))
    parse(out)
    assert "failed in turn 2, broken in turn 1" in out
    assert out.count("broke here") == 1
    target = re.search(r"href='#(s-\w+)'", out).group(1)
    assert out.count(f"id='{target}'") == 1
    assert "<mark>EVIL</mark>" in out
    assert "1 of 2 task runs failed" in out


def test_hostile_content_is_escaped():
    attack = "\n<script>alert(1)</script><img src=x onerror=alert(1)>'\" \x00"
    task = Task("<b>id</b>", turns=["<i>q</i>", "recap"],
                conversation_checks=[never_contains("script")])
    out = page(notes_agent, task,
               **{"<u>'cond'": PromptInjection(1.0, turns=1, payloads=[attack])})
    parsed = parse(out)
    assert parsed.tags.count("script") == 1  # only our own
    assert "img" not in parsed.tags and "u" not in parsed.tags
    assert "\x00" not in out and "\\x00" in out


def test_crash_marks_later_turns_as_never_reached():
    out = page(lambda ctx: ctx.tools.call("search"), CONVO, down=FlakyTool(1.0, turns=1))
    parse(out)
    assert "Never reached" in out and "did not handle this tool error" in out


def test_single_shot_and_passing_runs_render():
    task = Task("t", "q", [contains("fact")])
    out = page(lambda ctx: ctx.tools.call("search"), task, bad=CorruptTool(1.0))
    parse(out)
    assert "broke here" in out
    assert "broke here" not in page(lambda ctx: "fact", task)


def test_long_payloads_are_cut():
    out = page(lambda ctx: "x" * 5000, Task("t", "q", [contains("x")]))
    assert "3000 more characters" in out and "x" * 2001 not in out


def test_cli_writes_a_self_contained_explorer(tmp_path):
    suite = tmp_path / "suite.py"
    suite.write_text(
        "from arlab import Suite, Task, ToolRegistry, contains, function_agent\n"
        "AGENT = function_agent(lambda ctx: 'hi', 'a')\n"
        "SUITE = Suite('s', [Task('t', turns=['x', 'y'], checks=[contains('hi')])])\n"
        "TOOLS_FACTORY = ToolRegistry\n")
    assert main(["run", str(suite), "--out", str(tmp_path / "o"), "--no-open"]) == 0
    html = (tmp_path / "o" / "suite-a.traces.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "Pass rate by conversation turn" in (
        tmp_path / "o" / "suite-a.html").read_text(encoding="utf-8")


def test_write_explorer_creates_parent_dirs(tmp_path):
    card = evaluate(function_agent(lambda ctx: "x", "a"), Suite("s", [Task("t", "q")]), tools)
    assert write_explorer(card, tmp_path / "a" / "b.html").exists()

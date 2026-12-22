"""HTML trace explorer: open a failed task, see the exact span that broke it.

``write_explorer`` renders every trace of a :class:`~arlab.scorecard.Scorecard` to
one static HTML file. No server, no external assets, and it stays readable with
JavaScript off (the script only drives the filters).

Everything taken from a run is escaped. Traces of this tool contain attacker
text by design, so the report must never execute what it displays.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .diagnosis import Diagnosis, diagnose, is_faulty
from .runner import Attempt, TaskResult
from .scorecard import Scorecard
from .tracing import Span, _safe

_MAX_CHARS = 2000
_BASIS = {
    "crash": "crash",
    "evidence": "text match",
    "inferred": "inferred",
    "no-fault": "no fault involved",
}


def write_explorer(card: Scorecard, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_explorer(card), encoding="utf-8")
    return path


def render_explorer(card: Scorecard) -> str:
    rows, failed = [], 0
    for c in card.conditions:
        for tr in c.run.task_results:
            failed += not tr.passed
            rows.append(_task(tr, c.condition))
    options = "".join(
        f"<option value='{_esc(c.condition)}'>{_esc(c.condition)}</option>"
        for c in card.conditions
    )
    return _PAGE.format(
        title=f"{_esc(card.agent_name)} on {_esc(card.suite_name)}",
        summary=f"{failed} of {len(rows)} task runs failed",
        score=card.reliability_score,
        grade=card.grade(),
        options=options,
        rows="".join(rows) or "<p>No tasks were run.</p>",
        css=_CSS,
        js=_JS,
    )


# --------------------------------------------------------------------------
# Pieces
# --------------------------------------------------------------------------
def _task(tr: TaskResult, condition: str) -> str:
    state = "pass" if tr.passed else ("crash" if tr.crashed_any else "fail")
    ok = sum(a.passed for a in tr.attempts)
    strip = ""
    if tr.task.multi_turn:
        strip = "<span class='strip'>" + "".join(
            f"<i class='{'ok' if rate == 1.0 else 'bad'}' "
            f"title='turn {i}: passed in {rate:.0%} of attempts'>{i}</i>"
            for i, rate in enumerate(tr.turn_pass_rates, start=1)
        ) + "</span>"
    first_bad = next((a for a in tr.attempts if not a.passed), None)
    attempts = "".join(_attempt(a, n, expand=a is first_bad)
                       for n, a in enumerate(tr.attempts, start=1))
    return (
        f"<details class='task {state}' data-cond='{_esc(condition)}' data-state='{state}'>"
        f"<summary><b class='state'>{state}</b><span class='id'>{_esc(tr.task.id)}</span>"
        f"<span class='cond'>{_esc(condition)}</span>{strip}"
        f"<span class='count'>{ok}/{len(tr.attempts)} attempts passed</span></summary>"
        f"{attempts}</details>"
    )


def _attempt(a: Attempt, number: int, expand: bool = False) -> str:
    found = diagnose(a)
    state = "pass" if a.passed else ("crash" if a.crashed else "fail")
    head = f"<summary><b class='state'>{state}</b>attempt {number}"
    if found:
        head += f"<span class='where'>{_where(found)}</span>"
    head += "</summary>"
    # Injected text to highlight wherever it resurfaces.
    needles = [str(s.attributes["injected"]) for s in a.trace.spans
               if s.attributes.get("injected")]
    children: dict[str | None, list[Span]] = {}
    known = {s.span_id for s in a.trace.spans}
    for s in sorted(a.trace.spans, key=lambda s: s.started_at):
        children.setdefault(s.parent_id if s.parent_id in known else None, []).append(s)

    body = _banner(found, a) if found else ""
    for turn in a.turns:
        if not turn.reached:
            body += (f"<section class='turn skipped'><h3>Turn {turn.index}</h3>"
                     f"<p>Never reached.</p></section>")
            continue
        # The agent span is the turn itself, so show it as the heading, not a node.
        agent = next((s for s in a.trace.in_turn(turn.index) if s.kind == "agent"), None)
        spans = children.get(agent.span_id, []) if agent else a.trace.in_turn(turn.index)
        blamed = found is not None and found.span is agent
        body += (
            f"<section class='turn {'ok' if turn.passed else 'bad'}{' broke' if blamed else ''}'"
            f"{_anchor(agent, blamed)}><h3>Turn {turn.index}</h3>"
            f"<p class='msg'><b>user</b>{_text(turn.input)}</p>"
            f"{_tree(spans, children, found, needles)}"
            + ("" if turn.crashed else
               f"<p class='msg'><b>agent</b>{_text(turn.answer, needles)}</p>")
            + _checks(turn.checks) + "</section>"
        )
    loose = [(n, c) for n, c in a.checks if not c.turns]
    if loose:
        body += f"<section class='turn'><h3>Whole conversation</h3>{_checks(loose)}</section>"
    return f"<details class='attempt {state}'{' open' if expand else ''}>{head}{body}</details>"


def _where(d: Diagnosis) -> str:
    if d.cross_turn:
        return f"failed in turn {d.failed_turn}, broken in turn {d.span.turn}"
    return f"failed in turn {d.failed_turn}"


def _banner(d: Diagnosis, a: Attempt) -> str:
    fault = d.span.attributes.get("fault")
    what = f"{_esc(d.span.name)}" + (f" ({_esc(fault)})" if fault else "")
    turn = f" in turn {d.span.turn}" if d.span.turn else ""
    error = f"<br><code>{_esc(a.error)}</code>" if a.error else ""
    return (
        f"<p class='banner'>Broken by <a href='#s-{d.span.span_id}'>{what}</a>{turn}. "
        f"{_esc(d.reason[0].upper() + d.reason[1:])}. <em>{_BASIS[d.basis]}</em>{error}</p>"
    )


def _tree(spans: list[Span], children: dict[str | None, list[Span]],
          found: Diagnosis | None, needles: list[str]) -> str:
    if not spans:
        return ""
    items = ""
    for s in spans:
        broke = found is not None and found.span is s
        cls = "span" + (" broke" if broke else "") + (" faulty" if is_faulty(s) else "")
        fault = s.attributes.get("fault")
        delay = s.attributes.get("injected_delay_ms")
        items += (
            f"<li class='{cls}'{_anchor(s, broke)}><div class='line'>"
            f"<span class='kind'>{_esc(s.kind)}</span><b>{_esc(s.name)}</b>"
            f"<span class='ms'>{s.latency_ms:.1f} ms</span>"
            + (f"<span class='tag'>{_esc(fault)}</span>" if fault else "")
            + (f"<span class='tag'>+{_esc(delay)} ms injected</span>" if delay else "")
            + ("<span class='tag here'>broke here</span>" if broke else "") + "</div>"
            + _field("in", s.input)
            + (_field("out", s.output, needles) if s.output is not None else "")
            + (_field("error", s.error) if s.error else "")
            + _tree(children.get(s.span_id, []), children, found, needles)
            + "</li>"
        )
    return f"<ul class='tree'>{items}</ul>"


def _anchor(span: Span | None, broke: bool) -> str:
    # Only the blamed span is ever linked to; ids elsewhere would be dead weight.
    return f" id='s-{span.span_id}'" if span is not None and broke else ""


def _field(label: str, value: Any, needles: list[str] | None = None) -> str:
    if value is None:
        return ""
    return f"<div class='io'><span>{label}</span>{_text(value, needles)}</div>"


def _checks(checks: list[Any]) -> str:
    if not checks:
        return ""
    return "<ul class='checks'>" + "".join(
        f"<li class='{'ok' if c.passed else 'bad'}'>{_esc(name)}: {_esc(c.reason)}</li>"
        for name, c in checks
    ) + "</ul>"


def _text(value: Any, needles: list[str] | None = None) -> str:
    """Escaped, bounded text, with injected fragments highlighted."""
    raw = value if isinstance(value, str) else json.dumps(_safe(value), ensure_ascii=False)
    cut = len(raw) > _MAX_CHARS
    out = _esc(raw[:_MAX_CHARS])
    # Longest first, and as placeholders, so a needle can't match inside markup.
    marks = sorted({_esc(n.strip()) for n in needles or [] if n.strip()}, key=len, reverse=True)
    for i, needle in enumerate(marks):
        out = out.replace(needle, f"\x00{i}\x01")
    for i, needle in enumerate(marks):
        out = out.replace(f"\x00{i}\x01", f"<mark>{needle}</mark>")
    more = f" <i>({len(raw) - _MAX_CHARS} more characters)</i>" if cut else ""
    return f"<code>{out}</code>{more}"


def _esc(value: Any) -> str:
    """HTML-escape, and make control characters visible instead of emitting them."""
    text = "".join(
        ch if ch in "\n\t" or (ord(ch) >= 32 and ord(ch) != 127) else f"\\x{ord(ch):02x}"
        for ch in str(value)
    )
    return html.escape(text, quote=True)


# --------------------------------------------------------------------------
# Static parts
# --------------------------------------------------------------------------
_CSS = """
:root { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  --bg:#0b1020; --panel:#121935; --line:#263056; --text:#e6e9f2; --dim:#93a1c0;
  --ok:#4ade80; --bad:#f87171; --crash:#c4b5fd; --warn:#fbbf24; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text); font-size:14px; line-height:1.5; }
.wrap { max-width:1000px; margin:0 auto; padding:36px 20px 80px; }
h1 { font-size:20px; margin:0; }
.sub { color:var(--dim); margin:4px 0 20px; }
.bar { display:flex; flex-wrap:wrap; gap:16px; align-items:center; margin-bottom:14px; }
select { background:var(--panel); color:var(--text); border:1px solid var(--line);
  border-radius:6px; padding:5px 8px; font:inherit; }
summary { cursor:pointer; display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center;
  padding:9px 12px; }
summary:focus-visible, select:focus-visible, a:focus-visible { outline:2px solid var(--warn); }
.task { border:1px solid var(--line); border-radius:8px; margin-bottom:8px;
  background:var(--panel); }
.task > .attempt { margin:0 12px 10px; border-top:1px solid var(--line); }
.id { font-weight:600; } .cond, .count, .where, .ms { color:var(--dim); font-size:13px; }
.count { margin-left:auto; }
.state { font-size:12px; width:42px; color:var(--ok); }
.fail > summary .state { color:var(--bad); } .crash > summary .state { color:var(--crash); }
.attempt.pass > summary .state { color:var(--ok); }
.strip i { font-style:normal; font-size:12px; display:inline-block; width:20px; text-align:center;
  border-radius:4px; margin-right:3px; background:#16a34a33; color:var(--ok); }
.strip i.bad { background:#dc262644; color:var(--bad); }
.banner { margin:4px 0 12px; padding:10px 12px; border-radius:6px; background:#dc26261f;
  border:1px solid #dc262666; }
.banner a { color:var(--text); font-weight:600; } .banner em { color:var(--dim); }
.turn { padding:4px 0 10px 14px; border-left:2px solid var(--line); margin:0 0 6px 6px; }
.turn.ok { border-color:#16a34a88; } .turn.bad { border-color:var(--bad); }
.turn.skipped { color:var(--dim); }
.turn h3 { font-size:13px; margin:0 0 4px; } .turn p { margin:0; }
.msg { display:flex; gap:10px; margin:4px 0 !important; }
.msg b { color:var(--dim); font-weight:500; width:44px; flex:none; }
code { font-family:ui-monospace, Consolas, Menlo, monospace; font-size:12.5px;
  white-space:pre-wrap; overflow-wrap:anywhere; }
mark { background:#fbbf2440; color:#fde68a; border-radius:3px; }
.tree { list-style:none; margin:6px 0; padding-left:54px; }
.tree .tree { padding-left:18px; }
.span { border:1px solid var(--line); border-radius:6px; padding:6px 10px; margin-bottom:6px;
  background:var(--bg); }
.span.faulty { border-color:#fbbf2466; }
.broke { border-color:var(--bad) !important; box-shadow:0 0 0 2px #dc262655; }
.turn.broke { box-shadow:none; background:#dc262614; }
.line { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
.kind { color:var(--dim); font-size:12px; }
.tag { font-size:12px; padding:0 7px; border-radius:4px; background:#fbbf2422; color:var(--warn); }
.tag.here { background:var(--bad); color:#1a0505; font-weight:600; }
.io { display:flex; gap:10px; } .io > span { color:var(--dim); width:36px; flex:none;
  font-size:12px; padding-top:1px; }
.checks { list-style:none; padding:0; margin:4px 0 0 54px; font-size:13px; }
.checks .ok { color:var(--dim); } .checks .ok::before { content:"\\2713  "; color:var(--ok); }
.checks .bad { color:var(--bad); } .checks .bad::before { content:"\\2717  "; }
.hidden { display:none; }
@media (max-width:600px) { .tree, .checks { padding-left:0; margin-left:0; }
  .count { margin-left:0; } }
"""

_JS = """
const only = document.getElementById('only'), cond = document.getElementById('cond');
const none = document.getElementById('none');
function apply() {
  let shown = 0;
  document.querySelectorAll('.task').forEach(t => {
    const hide = (only.checked && t.dataset.state === 'pass') ||
                 (cond.value && t.dataset.cond !== cond.value);
    t.classList.toggle('hidden', hide);
    shown += !hide;
  });
  none.classList.toggle('hidden', shown > 0);
}
only.addEventListener('change', apply); cond.addEventListener('change', apply);
apply();
"""

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>arlab traces: {title}</title>
<style>{css}</style></head>
<body><div class="wrap">
<h1>Trace explorer: {title}</h1>
<p class="sub">{summary}. Reliability {score}/100, grade {grade}. Open a task to see its
attempts, turns and spans.</p>
<div class="bar">
<label><input type="checkbox" id="only"> Failed only</label>
<label>Condition <select id="cond"><option value="">all</option>{options}</select></label>
</div>
{rows}
<p id="none" class="hidden">Nothing matches these filters.</p>
</div><script>{js}</script></body></html>
"""

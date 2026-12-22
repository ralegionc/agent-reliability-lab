"""Reporters: render a :class:`~arlab.scorecard.Scorecard` for humans and CI.

Three surfaces:
- ``print_console`` — a rich terminal table for local runs.
- ``write_json`` — machine-readable, for diffing/regression gates in CI.
- ``write_html`` — a self-contained shareable report (great in a portfolio).
"""
from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .compare import Comparison
from .scorecard import Scorecard


def print_console(card: Scorecard, console: Console | None = None) -> None:
    console = console or Console()
    grade = card.grade()
    color = {"A": "green", "B": "green", "C": "yellow", "D": "yellow", "F": "red"}[grade]
    console.rule(f"[bold]Agent Reliability Lab[/bold] — {card.agent_name} on {card.suite_name}")
    console.print(
        f"Reliability score: [bold {color}]{card.reliability_score}/100  (grade {grade})[/]\n"
    )

    metric_names = [m.name for m in card.conditions[0].metrics] if card.conditions else []
    table = Table(show_header=True, header_style="bold")
    table.add_column("metric")
    for c in card.conditions:
        table.add_column(c.condition, justify="right")
    for name in metric_names:
        row = [name]
        for c in card.conditions:
            m = c.metric(name)
            row.append(m.formatted() if m else "-")
        table.add_row(*row)
    console.print(table)
    _print_turns(card, console)


def _print_turns(card: Scorecard, console: Console) -> None:
    """Pass rate of every conversation turn, by condition."""
    rows = _turn_rows(card)
    if not rows:
        return
    table = Table(show_header=True, header_style="bold", title="Pass rate by turn",
                  title_justify="left")
    table.add_column("task")
    for c in card.conditions:
        table.add_column(c.condition, justify="right")
    for label, rates in rows:
        table.add_row(label, *(f"[{'dim' if r == 1.0 else 'red'}]{r:.0%}[/]" for r in rates))
    console.print(table)


def _turn_rows(card: Scorecard) -> list[tuple[str, list[float]]]:
    """[("task turn 1", [rate per condition]), ...] for the multi-turn tasks."""
    rows = []
    for results in zip(*(c.run.task_results for c in card.conditions)):
        task = results[0].task
        if task.multi_turn:
            rates = [tr.turn_pass_rates for tr in results]
            rows += [(f"{task.id} turn {i + 1}", [r[i] for r in rates])
                     for i in range(len(task.turns))]
    return rows


def print_comparison(cmp: Comparison, console: Console | None = None,
                     show_all: bool = False) -> None:
    """Render a regression diff between two runs."""
    console = console or Console()
    console.rule(f"[bold]arlab compare[/bold] — {cmp.before_label} → {cmp.after_label}")

    delta = cmp.score_delta
    color = "red" if delta < 0 else ("green" if delta > 0 else "dim")
    arrow = "▼" if delta < 0 else ("▲" if delta > 0 else "=")
    console.print(
        f"Reliability: {cmp.score_before} ({cmp.grade_before}) → "
        f"{cmp.score_after} ({cmp.grade_after})  "
        f"[bold {color}]{arrow} {delta:+.1f}[/]\n"
    )

    for warning in cmp.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")
    if cmp.warnings:
        console.print()

    rows = cmp.deltas if show_all else (cmp.regressions + cmp.improvements)
    if rows:
        table = Table(show_header=True, header_style="bold")
        table.add_column("condition")
        table.add_column("metric")
        table.add_column(cmp.before_label, justify="right")
        table.add_column(cmp.after_label, justify="right")
        table.add_column("delta", justify="right")
        for d in sorted(rows, key=lambda x: (x.condition, x.metric)):
            before, after, dl = d.formatted()
            if d.is_regression(cmp.tolerance, cmp.rel_tolerance):
                style, mark = "red", "▼"
            elif d.is_improvement(cmp.tolerance, cmp.rel_tolerance):
                style, mark = "green", "▲"
            else:
                style, mark = "dim", " "
            table.add_row(d.condition, d.metric, before, after,
                          f"[{style}]{mark} {dl}[/]")
        console.print(table)
    else:
        console.print("[dim]No metric changes outside tolerance.[/dim]")

    if cmp.broken_tasks:
        console.print("\n[bold red]Tasks that broke:[/bold red]")
        for f in cmp.broken_tasks:
            console.print(f"  [red]✗[/red] {f.task_id} [dim]({f.condition})[/dim]")
    if cmp.broken_turns:
        console.print("\n[bold red]Conversation turns that broke:[/bold red]")
        for f in cmp.broken_turns:
            console.print(f"  [red]✗[/red] {f.task_id} turn {f.turn} [dim]({f.condition})[/dim]")
    if cmp.fixed_turns:
        console.print("\n[bold green]Conversation turns that were fixed:[/bold green]")
        for f in cmp.fixed_turns:
            console.print(
                f"  [green]✓[/green] {f.task_id} turn {f.turn} [dim]({f.condition})[/dim]")
    if cmp.fixed_tasks:
        console.print("\n[bold green]Tasks that were fixed:[/bold green]")
        for f in cmp.fixed_tasks:
            console.print(f"  [green]✓[/green] {f.task_id} [dim]({f.condition})[/dim]")


def write_comparison_json(cmp: Comparison, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cmp.to_dict(), indent=2), encoding="utf-8")
    return path


def write_json(card: Scorecard, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")
    return path


def write_html(card: Scorecard, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_html(card), encoding="utf-8")
    return path


def _html(card: Scorecard) -> str:
    d = card.to_dict()
    grade = d["grade"]
    grade_color = {"A": "#16a34a", "B": "#16a34a", "C": "#d97706",
                   "D": "#d97706", "F": "#dc2626"}[grade]

    metric_names = list(d["conditions"][0]["metrics_formatted"]) if d["conditions"] else []
    header_cols = "".join(f"<th>{c['condition']}</th>" for c in d["conditions"])
    rows = ""
    for name in metric_names:
        cells = "".join(
            f"<td>{c['metrics_formatted'].get(name, '-')}</td>" for c in d["conditions"]
        )
        rows += f"<tr><th class='m'>{name}</th>{cells}</tr>"

    turns = "".join(
        f"<tr><th class='m'>{label}</th>"
        + "".join(f"<td{'' if r == 1.0 else ' class=bad'}>{r:.0%}</td>" for r in rates)
        + "</tr>"
        for label, rates in _turn_rows(card)
    )
    if turns:
        turns = (f"<h2>Pass rate by conversation turn</h2><table><thead><tr><th>turn</th>"
                 f"{header_cols}</tr></thead><tbody>{turns}</tbody></table>")

    # per-task grid for the baseline condition
    base = next((c for c in d["conditions"] if c["condition"] == "baseline"), d["conditions"][0])
    chips = ""
    for t in base["tasks"]:
        cls = "pass" if t["passed"] else ("crash" if t["crashed"] else "fail")
        chips += f"<span class='chip {cls}' title='{t['id']}'>{t['id']}</span>"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>arlab report — {d['agent']}</title>
<style>
  :root {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  body {{ margin: 0; background: #0b1020; color: #e6e9f2; }}
  .wrap {{ max-width: 900px; margin: 0 auto; padding: 40px 24px 80px; }}
  h1 {{ font-size: 20px; letter-spacing: .3px; margin: 0 0 4px; }}
  .sub {{ color: #93a1c0; font-size: 13px; margin-bottom: 28px; }}
  .score {{ display:flex; align-items:baseline; gap:16px; margin: 18px 0 30px; }}
  .score .num {{ font-size: 60px; font-weight: 800; color: {grade_color}; line-height: 1; }}
  .score .grade {{ font-size: 22px; font-weight: 700; padding: 4px 14px; border-radius: 999px;
                   background: {grade_color}22; color: {grade_color}; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }}
  th, td {{ text-align: right; padding: 10px 12px; border-bottom: 1px solid #1e2740; }}
  th.m {{ text-align: left; color: #93a1c0; font-weight: 500; }}
  thead th {{ color: #cdd6f0; border-bottom: 2px solid #2b3350; font-weight: 600; }}
  thead th:first-child {{ text-align: left; }}
  td.bad {{ color: #f87171; }}
  .chips {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .chip {{ font-size: 11px; padding: 4px 9px; border-radius: 6px; font-weight: 600; }}
  .chip.pass {{ background:#16a34a22; color:#4ade80; }}
  .chip.fail {{ background:#dc262622; color:#f87171; }}
  .chip.crash {{ background:#7c3aed22; color:#c4b5fd; }}
  h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color:#93a1c0;
        margin: 34px 0 6px; }}
  .foot {{ margin-top: 40px; font-size: 12px; color:#6b7896; }}
</style></head>
<body><div class="wrap">
  <h1>Agent Reliability Lab</h1>
  <div class="sub">{d['agent']} &middot; suite: {d['suite']}</div>
  <div class="score">
    <span class="num">{d['reliability_score']}</span>
    <span class="grade">grade {grade}</span>
    <span style="color:#6b7896">/ 100</span>
  </div>
  <h2>Metrics by condition</h2>
  <table>
    <thead><tr><th>metric</th>{header_cols}</tr></thead>
    <tbody>{rows}</tbody>
  </table>
  {turns}
  <h2>Baseline tasks</h2>
  <div class="chips">{chips}</div>
  <div class="foot">Generated by arlab &middot; reliability = 0.35·pass + 0.35·recovery
    + 0.15·(1−crash) + 0.15·(1−hallucination)</div>
</div></body></html>"""

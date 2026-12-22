"""Command-line interface: ``arlab run <suite.py>``.

Mirrors the ergonomics of a test runner. Exit code is non-zero when the
reliability score falls below ``--min-score``, so the same command doubles as a
CI regression gate.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from rich.console import Console

from .compare import compare_files
from .explorer import write_explorer
from .loader import load_spec
from .report import (
    print_comparison,
    print_console,
    write_comparison_json,
    write_html,
    write_json,
)
from .scorecard import evaluate


def _cmd_run(args: argparse.Namespace) -> int:
    console = Console()
    try:
        spec = load_spec(args.suite)
    except Exception as exc:
        console.print(f"[red]Failed to load suite:[/red] {exc}")
        return 2

    repeats = args.repeats if args.repeats is not None else spec.repeats
    with console.status("[bold]Running reliability evaluation..."):
        card = evaluate(
            agent=spec.agent,
            suite=spec.suite,
            tools_factory=spec.tools_factory,
            faults=spec.faults,
            repeats=repeats,
            scorers=spec.scorers,
        )

    print_console(card, console)

    outdir = Path(args.out)
    # Include the suite *filename*, not just the Suite's name: two different
    # suite files can share an agent and a suite name (demo_suite and
    # judge_suite both evaluate 'resilient-agent' on 'research-assistant'), and
    # without this they silently overwrite each other's reports.
    stem = f"{Path(args.suite).stem}-{card.agent_name}".replace(" ", "_")
    json_path = write_json(card, outdir / f"{stem}.arlab.json")
    console.print(f"\n[dim]JSON report:[/dim] {json_path}")
    if not args.no_html:
        html_path = write_html(card, outdir / f"{stem}.html")
        console.print(f"[dim]HTML report:[/dim] {html_path}")
        traces_path = write_explorer(card, outdir / f"{stem}.traces.html")
        console.print(f"[dim]Trace explorer:[/dim] {traces_path}")
        if not args.no_open:
            try:
                webbrowser.open(html_path.resolve().as_uri())
            except Exception:
                pass

    if card.reliability_score < args.min_score:
        console.print(
            f"\n[red]FAIL[/red] score {card.reliability_score} < min-score {args.min_score}"
        )
        return 1
    console.print(f"\n[green]PASS[/green] score {card.reliability_score} >= {args.min_score}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    console = Console()
    try:
        cmp = compare_files(
            args.before,
            args.after,
            tolerance=args.tolerance,
            metrics=args.metric or None,
            rel_tolerance=args.rel_tolerance,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Failed to compare:[/red] {exc}")
        return 2

    print_comparison(cmp, console, show_all=args.all)

    if args.json_out:
        path = write_comparison_json(cmp, args.json_out)
        console.print(f"\n[dim]Diff JSON:[/dim] {path}")

    gated = cmp.regressions if args.strict else cmp.critical_regressions
    regressed = cmp.has_regressed(min_score_drop=args.max_score_drop, strict=args.strict)

    if not args.strict and cmp.efficiency_regressions:
        names = sorted({d.metric for d in cmp.efficiency_regressions})
        console.print(
            f"\n[dim]note: {len(cmp.efficiency_regressions)} efficiency regression(s) "
            f"({', '.join(names)}) not gated — pass --strict to include them.[/dim]"
        )

    if regressed:
        detail = []
        if gated:
            detail.append(f"{len(gated)} metric regression(s)")
        if cmp.broken_tasks:
            detail.append(f"{len(cmp.broken_tasks)} task(s) broke")
        if cmp.broken_turns:
            detail.append(f"{len(cmp.broken_turns)} turn(s) broke")
        if cmp.score_delta < -abs(args.max_score_drop):
            detail.append(f"score dropped {abs(cmp.score_delta):.1f}")
        console.print(f"\n[red]REGRESSED[/red] — {', '.join(detail)}")
        return 1 if args.fail_on_regression else 0

    console.print("\n[green]OK[/green] — no regressions detected")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arlab",
        description="Agent Reliability Lab — stress-test, trace, and score AI agents.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite file and produce a scorecard")
    run.add_argument("suite",
                     help="Python suite file defining AGENT/SUITE/TOOLS_FACTORY")
    run.add_argument("--repeats", type=int, default=None,
                     help="attempts per task (overrides suite REPEATS)")
    run.add_argument("--out", default="reports", help="output directory (default: reports/)")
    run.add_argument("--min-score", type=float, default=0.0,
                     help="fail (exit 1) if reliability score is below this")
    run.add_argument("--no-html", action="store_true",
                     help="skip the HTML report and trace explorer")
    run.add_argument("--no-open", action="store_true", help="do not open HTML in a browser")
    run.set_defaults(func=_cmd_run)

    cmp_p = sub.add_parser("compare", help="diff two scorecard reports for regressions")
    cmp_p.add_argument("before",
                       help="baseline report: a JSON file, a directory, or a glob")
    cmp_p.add_argument("after",
                       help="candidate report: a JSON file, a directory, or a glob")
    cmp_p.add_argument("--tolerance", type=float, default=0.0,
                       help="ignore absolute metric moves within +/- this band")
    cmp_p.add_argument("--rel-tolerance", type=float, default=0.0,
                       help="ignore moves smaller than this fraction of the baseline "
                            "(e.g. 0.05 = 5%%); useful for noisy latency/cost")
    cmp_p.add_argument("--metric", action="append", default=[],
                       help="restrict the diff to this metric (repeatable)")
    cmp_p.add_argument("--max-score-drop", type=float, default=0.0,
                       help="allowed reliability-score drop before flagging")
    cmp_p.add_argument("--fail-on-regression", action="store_true",
                       help="exit 1 when a regression is detected (CI gate)")
    cmp_p.add_argument("--strict", action="store_true",
                       help="also gate on efficiency metrics (cost, latency, tool calls)")
    cmp_p.add_argument("--all", action="store_true",
                       help="show every metric, not just changed ones")
    cmp_p.add_argument("--json-out", default=None, help="write the diff as JSON")
    cmp_p.set_defaults(func=_cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

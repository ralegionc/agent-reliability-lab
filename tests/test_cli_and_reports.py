"""End-to-end tests for the loader, reporters, and CLI entrypoint."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "examples"))

from common import ResilientAgent, build_suite, make_tools  # noqa: E402

from arlab import FlakyTool, evaluate  # noqa: E402
from arlab.cli import main  # noqa: E402
from arlab.loader import load_spec  # noqa: E402
from arlab.report import write_html, write_json  # noqa: E402

SUITE_FILE = Path(__file__).parent.parent / "examples" / "suites" / "demo_suite.py"


def test_loader_reads_required_names():
    spec = load_spec(SUITE_FILE)
    assert spec.agent is not None
    assert len(spec.suite) > 0
    assert callable(spec.tools_factory)
    assert isinstance(spec.faults, dict) and spec.faults


def test_loader_missing_file_raises():
    try:
        load_spec("does_not_exist.py")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_json_and_html_reports_written(tmp_path):
    card = evaluate(ResilientAgent(), build_suite(), make_tools,
                    faults={"flaky": FlakyTool(rate=0.3, seed=1)}, repeats=3)
    jpath = write_json(card, tmp_path / "r.json")
    hpath = write_html(card, tmp_path / "r.html")

    data = json.loads(jpath.read_text())
    assert data["agent"] == "resilient-agent"
    assert "reliability_score" in data

    html = hpath.read_text()
    assert "Agent Reliability Lab" in html
    assert str(card.reliability_score) in html


def test_cli_run_exit_codes(tmp_path):
    # Passing threshold -> exit 0
    ok = main(["run", str(SUITE_FILE), "--out", str(tmp_path),
               "--no-html", "--min-score", "0"])
    assert ok == 0
    assert list(tmp_path.glob("*.arlab.json"))

    # Impossible threshold -> exit 1 (the CI regression-gate behaviour)
    fail = main(["run", str(SUITE_FILE), "--out", str(tmp_path),
                 "--no-html", "--min-score", "101"])
    assert fail == 1


def test_report_filenames_include_suite_file(tmp_path):
    """Different suite files must not overwrite each other's reports.

    demo_suite and judge_suite both evaluate 'resilient-agent' on the
    'research-assistant' suite, so a stem built only from agent+suite name
    collides and one silently clobbers the other.
    """
    judge_file = SUITE_FILE.parent / "judge_suite.py"

    assert main(["run", str(SUITE_FILE), "--out", str(tmp_path), "--no-html"]) == 0
    assert main(["run", str(judge_file), "--out", str(tmp_path), "--no-html"]) == 0

    names = sorted(p.name for p in tmp_path.glob("*.arlab.json"))
    assert len(names) == 2, f"reports collided: {names}"
    assert any(n.startswith("demo_suite-") for n in names)
    assert any(n.startswith("judge_suite-") for n in names)


def test_cli_bad_suite_returns_2(tmp_path):
    bad = tmp_path / "bad_suite.py"
    bad.write_text("X = 1\n")  # missing AGENT/SUITE/TOOLS_FACTORY
    assert main(["run", str(bad), "--out", str(tmp_path), "--no-html"]) == 2

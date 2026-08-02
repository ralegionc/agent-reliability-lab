"""Tests for regression diffing (`arlab compare`)."""
import json

import pytest

from arlab.cli import main
from arlab.compare import (
    EFFICIENCY_METRICS,
    MetricDelta,
    compare,
    compare_files,
    load_report,
    resolve_report_path,
)


def make_report(score=90.0, grade="A", pass_rate=1.0, crash_rate=0.0,
                mean_cost=0.001, p95=10.0, tasks=None, agent="a", suite="s"):
    """Build a minimal but schema-accurate report dict."""
    return {
        "schema_version": 1,
        "agent": agent,
        "suite": suite,
        "reliability_score": score,
        "grade": grade,
        "created_at": 0.0,
        "metrics_meta": {
            "pass_rate": {"higher_is_better": True, "unit": "%"},
            "crash_rate": {"higher_is_better": False, "unit": "%"},
            "mean_cost": {"higher_is_better": False, "unit": "$"},
            "p95_latency": {"higher_is_better": False, "unit": "ms"},
        },
        "conditions": [
            {
                "condition": "baseline",
                "metrics": {"pass_rate": pass_rate, "crash_rate": crash_rate,
                            "mean_cost": mean_cost, "p95_latency": p95},
                "metrics_formatted": {},
                "tasks": tasks if tasks is not None else [
                    {"id": "t1", "passed": True, "pass_rate": 1.0,
                     "mean_score": 1.0, "crashed": False, "tags": []},
                ],
            }
        ],
    }


# -- direction awareness ----------------------------------------------------
def test_higher_is_better_direction():
    d = MetricDelta("baseline", "pass_rate", before=1.0, after=0.5,
                    higher_is_better=True, unit="%")
    assert d.is_regression() and not d.is_improvement()
    assert d.delta == -0.5


def test_lower_is_better_direction():
    """A *rise* in crash_rate is a regression, not an improvement."""
    d = MetricDelta("baseline", "crash_rate", before=0.0, after=0.5,
                    higher_is_better=False, unit="%")
    assert d.is_regression() and not d.is_improvement()

    d2 = MetricDelta("baseline", "crash_rate", before=0.5, after=0.0,
                     higher_is_better=False, unit="%")
    assert d2.is_improvement() and not d2.is_regression()


def test_fallback_direction_for_legacy_reports():
    """Reports without metrics_meta still get correct directions."""
    before = make_report(crash_rate=0.0)
    after = make_report(crash_rate=0.5)
    del before["metrics_meta"], after["metrics_meta"]

    cmp = compare(before, after)
    crash = next(d for d in cmp.deltas if d.metric == "crash_rate")
    assert crash.higher_is_better is False
    assert crash.is_regression()


# -- noise floors -----------------------------------------------------------
def test_sub_millisecond_latency_jitter_is_not_a_regression():
    cmp = compare(make_report(p95=10.0), make_report(p95=10.4))
    assert not cmp.regressions


def test_real_latency_move_is_a_regression():
    cmp = compare(make_report(p95=10.0), make_report(p95=40.0))
    assert any(d.metric == "p95_latency" for d in cmp.regressions)


def test_tiny_rate_wobble_is_ignored():
    cmp = compare(make_report(pass_rate=1.0), make_report(pass_rate=0.998))
    assert not cmp.regressions


def test_absolute_tolerance_band():
    a, b = make_report(pass_rate=1.0), make_report(pass_rate=0.9)
    assert compare(a, b).regressions
    assert not compare(a, b, tolerance=0.2).regressions


def test_relative_tolerance_band():
    a, b = make_report(p95=100.0), make_report(p95=104.0)
    assert compare(a, b).regressions                      # 4ms > 1ms floor
    assert not compare(a, b, rel_tolerance=0.10).regressions  # within 10%


# -- task flips -------------------------------------------------------------
def test_task_flip_detection():
    before = make_report(tasks=[
        {"id": "t1", "passed": True, "pass_rate": 1.0, "mean_score": 1.0,
         "crashed": False, "tags": []},
        {"id": "t2", "passed": False, "pass_rate": 0.0, "mean_score": 0.0,
         "crashed": False, "tags": []},
    ])
    after = make_report(tasks=[
        {"id": "t1", "passed": False, "pass_rate": 0.0, "mean_score": 0.0,
         "crashed": False, "tags": []},
        {"id": "t2", "passed": True, "pass_rate": 1.0, "mean_score": 1.0,
         "crashed": False, "tags": []},
    ])
    cmp = compare(before, after)
    assert [f.task_id for f in cmp.broken_tasks] == ["t1"]
    assert [f.task_id for f in cmp.fixed_tasks] == ["t2"]
    # Aggregate pass_rate is unchanged, but the flips still surface.
    assert cmp.has_regressed()


# -- efficiency vs correctness gating --------------------------------------
def test_efficiency_regression_not_gated_by_default():
    """Costing more because the agent retries must not fail the default gate."""
    cmp = compare(make_report(mean_cost=0.001), make_report(mean_cost=0.005))
    assert cmp.efficiency_regressions
    assert not cmp.critical_regressions
    assert not cmp.has_regressed()
    assert cmp.has_regressed(strict=True)


def test_correctness_regression_is_always_gated():
    cmp = compare(make_report(pass_rate=1.0), make_report(pass_rate=0.5))
    assert cmp.critical_regressions
    assert cmp.has_regressed()


def test_efficiency_metric_set_is_sane():
    assert "mean_cost" in EFFICIENCY_METRICS
    assert "pass_rate" not in EFFICIENCY_METRICS


def test_score_drop_threshold():
    cmp = compare(make_report(score=90.0), make_report(score=85.0))
    assert cmp.score_delta == -5.0
    assert cmp.has_regressed()
    assert not cmp.has_regressed(min_score_drop=10.0)


# -- structural warnings ----------------------------------------------------
def test_warns_on_agent_and_suite_mismatch():
    cmp = compare(make_report(agent="a1", suite="s1"), make_report(agent="a2", suite="s2"))
    assert any("agent differs" in w for w in cmp.warnings)
    assert any("suite differs" in w for w in cmp.warnings)


def test_warns_on_added_and_removed_conditions():
    before = make_report()
    after = make_report()
    after["conditions"].append({"condition": "flaky", "metrics": {},
                                "metrics_formatted": {}, "tasks": []})
    assert any("condition added" in w for w in compare(before, after).warnings)
    assert any("condition removed" in w for w in compare(after, before).warnings)


def test_warns_on_added_and_removed_metrics():
    before = make_report()
    after = make_report()
    after["conditions"][0]["metrics"]["brand_new"] = 1.0
    assert any("metric added" in w for w in compare(before, after).warnings)
    assert any("metric removed" in w for w in compare(after, before).warnings)


def test_metric_filter_restricts_diff():
    cmp = compare(make_report(pass_rate=1.0, crash_rate=0.0),
                  make_report(pass_rate=0.5, crash_rate=0.5),
                  metrics=["pass_rate"])
    assert {d.metric for d in cmp.deltas} == {"pass_rate"}


def test_identical_reports_show_no_change():
    cmp = compare(make_report(), make_report())
    assert not cmp.regressions and not cmp.improvements and not cmp.flips
    assert not cmp.has_regressed()


def test_to_dict_round_trips():
    cmp = compare(make_report(pass_rate=1.0), make_report(pass_rate=0.5))
    d = cmp.to_dict()
    assert d["regressed"] is True
    assert json.dumps(d)  # must be JSON-serializable
    assert d["regressions"][0]["metric"] == "pass_rate"


# -- file loading & CLI -----------------------------------------------------
def test_load_report_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_report(tmp_path / "nope.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_report(bad)

    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"hello": 1}')
    with pytest.raises(ValueError, match="does not look like"):
        load_report(wrong)


def _write(tmp_path, name, report):
    p = tmp_path / name
    p.write_text(json.dumps(report))
    return p


def test_compare_files_uses_filenames_as_labels(tmp_path):
    a = _write(tmp_path, "main.json", make_report(pass_rate=1.0))
    b = _write(tmp_path, "pr.json", make_report(pass_rate=0.5))
    cmp = compare_files(a, b)
    assert cmp.before_label == "main.json" and cmp.after_label == "pr.json"
    assert cmp.regressions


def test_cli_compare_exit_codes(tmp_path):
    good = _write(tmp_path, "good.json", make_report(score=90.0, pass_rate=1.0))
    bad = _write(tmp_path, "bad.json", make_report(score=60.0, pass_rate=0.4))

    # Regression + gate -> exit 1
    assert main(["compare", str(good), str(bad), "--fail-on-regression"]) == 1
    # Regression without the gate flag -> still exit 0 (report-only mode)
    assert main(["compare", str(good), str(bad)]) == 0
    # No change -> exit 0
    assert main(["compare", str(good), str(good), "--fail-on-regression"]) == 0


def test_cli_compare_strict_gates_efficiency(tmp_path):
    a = _write(tmp_path, "a.json", make_report(mean_cost=0.001))
    b = _write(tmp_path, "b.json", make_report(mean_cost=0.009))
    assert main(["compare", str(a), str(b), "--fail-on-regression"]) == 0
    assert main(["compare", str(a), str(b), "--fail-on-regression", "--strict"]) == 1


# -- path resolution (directories & globs) ---------------------------------
def test_resolve_plain_file_is_returned_unchanged(tmp_path):
    p = _write(tmp_path, "a.arlab.json", make_report())
    assert resolve_report_path(p) == p


def test_resolve_directory_with_single_report(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    p = _write(d, "only.arlab.json", make_report())
    assert resolve_report_path(d) == p


def test_resolve_glob_pattern(tmp_path):
    """PowerShell passes globs through literally; we must expand them ourselves."""
    d = tmp_path / "run"
    d.mkdir()
    p = _write(d, "only.arlab.json", make_report())
    assert resolve_report_path(str(d / "*.json")) == p


def test_resolve_glob_with_backslash_separators(tmp_path):
    """Windows-style separators must resolve too (PowerShell emits these)."""
    d = tmp_path / "run"
    d.mkdir()
    p = _write(d, "only.arlab.json", make_report())
    pattern = f"{d}\\*.json" if "\\" in str(d) else str(d / "*.json")
    assert resolve_report_path(pattern) == p


def test_resolve_glob_in_parent_segment(tmp_path):
    """A pattern in a directory segment, not just the filename."""
    (tmp_path / "runA").mkdir()
    p = _write(tmp_path / "runA", "report.arlab.json", make_report())
    assert resolve_report_path(str(tmp_path / "run*" / "report.arlab.json")) == p


def test_resolve_glob_no_matches_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no report files"):
        resolve_report_path(str(tmp_path / "nothing-here*.json"))


def test_resolve_ambiguous_glob_lists_candidates(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    _write(d, "one.arlab.json", make_report())
    _write(d, "two.arlab.json", make_report())
    with pytest.raises(ValueError, match="matches 2 reports"):
        resolve_report_path(str(d / "*.json"))


def test_resolve_directory_ignores_non_report_files(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    p = _write(d, "only.arlab.json", make_report())
    (d / "only.html").write_text("<html></html>")
    assert resolve_report_path(d) == p


def test_resolve_ambiguous_directory_lists_candidates(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    _write(d, "one.arlab.json", make_report())
    _write(d, "two.arlab.json", make_report())
    with pytest.raises(ValueError, match="matches 2 reports"):
        resolve_report_path(d)


def test_resolve_empty_directory_raises(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(FileNotFoundError, match="no report files"):
        resolve_report_path(d)


def test_cli_compare_accepts_directories(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    _write(good, "r.arlab.json", make_report(score=90.0, pass_rate=1.0))
    _write(bad, "r.arlab.json", make_report(score=60.0, pass_rate=0.4))
    assert main(["compare", str(good), str(bad), "--fail-on-regression"]) == 1


def test_cli_compare_accepts_globs(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    _write(good, "r.arlab.json", make_report(score=90.0, pass_rate=1.0))
    _write(bad, "r.arlab.json", make_report(score=60.0, pass_rate=0.4))
    assert main(["compare", str(good / "*.json"), str(bad / "*.json"),
                 "--fail-on-regression"]) == 1


def test_cli_compare_ambiguous_dir_exits_2(tmp_path):
    d = tmp_path / "many"
    d.mkdir()
    _write(d, "one.arlab.json", make_report())
    _write(d, "two.arlab.json", make_report())
    other = _write(tmp_path, "other.arlab.json", make_report())
    assert main(["compare", str(d), str(other)]) == 2


def test_cli_compare_writes_json_and_handles_bad_input(tmp_path):
    a = _write(tmp_path, "a.json", make_report(pass_rate=1.0))
    b = _write(tmp_path, "b.json", make_report(pass_rate=0.2))
    out = tmp_path / "diff.json"
    assert main(["compare", str(a), str(b), "--json-out", str(out), "--all"]) == 0
    assert json.loads(out.read_text())["regressed"] is True

    assert main(["compare", str(tmp_path / "missing.json"), str(b)]) == 2

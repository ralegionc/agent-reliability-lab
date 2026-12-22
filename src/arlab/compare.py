"""Regression diffing between two scorecard reports.

``arlab run`` answers "how reliable is this agent?". ``arlab compare`` answers the
question CI actually asks: **"did this change make it worse?"**

Given two JSON reports it computes per-metric deltas (direction-aware, so a drop
in ``crash_rate`` counts as an improvement while a drop in ``pass_rate`` is a
regression), finds tasks that flipped pass↔fail, and reports conditions or
metrics that were added or removed between runs.

Two details that keep this usable in practice:

- **Tolerance.** Agent evals are stochastic. A metric that moves 0.3% is noise,
  not a regression. Every comparison takes a tolerance band and only counts moves
  outside it.
- **Task-level flips.** An aggregate that holds steady can still hide two tasks
  swapping places. Flips surface that, and they are what an engineer actually
  needs in order to debug a drop.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Fallback direction table for reports written before ``metrics_meta`` existed.
_FALLBACK_DIRECTION = {
    "crash_rate": False,
    "hallucination_proxy": False,
    "p50_latency": False,
    "p95_latency": False,
    "mean_cost": False,
    "mean_tool_calls": False,
}

# Per-unit noise floors. Metrics live on wildly different scales — rates are
# 0..1 fractions while latency is raw milliseconds — so a single scalar
# tolerance cannot serve both: 0.02 means "2 percentage points" for a rate but
# "20 microseconds" for latency. Below these floors a change is measurement
# jitter, not signal, and is never reported as a regression.
_NOISE_FLOOR = {
    "%": 0.005,      # half a percentage point
    "ms": 1.0,       # sub-millisecond timing noise
    "$": 0.00001,    # sub-hundredth-of-a-cent
    "": 0.001,       # bare counts/scores
}


# Efficiency metrics trade off *against* reliability: an agent that retries is
# more robust and necessarily costs more and makes more tool calls. Failing a CI
# gate because an agent got more reliable is a bad default, so these are tracked
# and displayed but excluded from the default gate. Use --strict (or --metric to
# target one explicitly) to gate on them.
EFFICIENCY_METRICS = frozenset(
    {"mean_cost", "mean_tool_calls", "p50_latency", "p95_latency"}
)


def _significant(delta: float, unit: str, tolerance: float, rel_tolerance: float,
                 before: float) -> bool:
    """Is this delta large enough to be worth reporting?"""
    threshold = max(
        _NOISE_FLOOR.get(unit, 0.001),
        abs(tolerance),
        abs(rel_tolerance) * abs(before),
    )
    return abs(delta) > threshold


def resolve_report_path(path: str | Path) -> Path:
    """Resolve a directory or glob to a single report file.

    Users naturally type ``arlab compare runs/good runs/bad`` or
    ``runs/good/*.json``. POSIX shells expand globs before the program sees
    them, but PowerShell does not — so the literal ``*`` arrives as an argument
    and the lookup fails with a confusing "file not found". Resolving both forms
    here makes the CLI behave identically across shells.
    """
    raw = str(path)

    # Check for glob characters FIRST, on the raw string. Doing this before any
    # filesystem call matters on Windows, where `*` is an invalid filename
    # character and stat-based probes (Path.is_dir) take an error path. The
    # stdlib `glob` module handles separators and escaping on both platforms,
    # and supports patterns in parent segments (e.g. "runs/*/report.json").
    if any(ch in raw for ch in "*?["):
        candidates = [Path(m) for m in sorted(glob.glob(raw))]
        where = f"pattern {raw}"
    else:
        p = Path(path)
        if not p.is_dir():
            return p
        candidates = sorted(p.glob("*.arlab.json")) or sorted(p.glob("*.json"))
        where = f"directory {p}"

    if not candidates:
        raise FileNotFoundError(f"no report files found in {where}")
    if len(candidates) > 1:
        listing = "\n  ".join(c.name for c in candidates)
        raise ValueError(
            f"{where} matches {len(candidates)} reports; specify one:\n  {listing}"
        )
    return candidates[0]


def load_report(path: str | Path) -> dict[str, Any]:
    """Load a scorecard JSON report from disk (accepts a file, dir, or glob)."""
    p = resolve_report_path(path)
    if not p.exists():
        raise FileNotFoundError(f"report not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p} is not valid JSON: {exc}") from exc
    if "conditions" not in data or "reliability_score" not in data:
        raise ValueError(f"{p} does not look like an arlab report")
    return data


@dataclass
class MetricDelta:
    condition: str
    metric: str
    before: float
    after: float
    higher_is_better: bool
    unit: str = ""

    @property
    def delta(self) -> float:
        return self.after - self.before

    def is_significant(self, tolerance: float = 0.0, rel_tolerance: float = 0.0) -> bool:
        return _significant(self.delta, self.unit, tolerance, rel_tolerance, self.before)

    def is_regression(self, tolerance: float = 0.0, rel_tolerance: float = 0.0) -> bool:
        if not self.is_significant(tolerance, rel_tolerance):
            return False
        return self.delta < 0 if self.higher_is_better else self.delta > 0

    def is_improvement(self, tolerance: float = 0.0, rel_tolerance: float = 0.0) -> bool:
        if not self.is_significant(tolerance, rel_tolerance):
            return False
        return self.delta > 0 if self.higher_is_better else self.delta < 0

    def formatted(self) -> tuple[str, str, str]:
        """(before, after, signed delta) rendered for display."""
        return (_fmt(self.before, self.unit),
                _fmt(self.after, self.unit),
                _fmt(self.delta, self.unit, signed=True))


def _fmt(value: float, unit: str, signed: bool = False) -> str:
    sign = "+" if signed and value > 0 else ""
    if unit == "%":
        return f"{sign}{value * 100:.1f}%"
    if unit == "ms":
        return f"{sign}{value:.0f} ms"
    if unit == "$":
        return f"{sign}${value:.4f}"
    return f"{sign}{value:.3f}"


@dataclass
class TaskFlip:
    condition: str
    task_id: str
    before_passed: bool
    after_passed: bool

    @property
    def broke(self) -> bool:
        return self.before_passed and not self.after_passed

    @property
    def fixed(self) -> bool:
        return not self.before_passed and self.after_passed


@dataclass
class TurnFlip:
    """A conversation turn that flipped between passing and failing.

    Finer than a task flip: it says where in the conversation behaviour changed,
    and it catches a task that was already failing and now fails earlier.
    """

    condition: str
    task_id: str
    turn: int
    before_passed: bool
    after_passed: bool

    @property
    def broke(self) -> bool:
        return self.before_passed and not self.after_passed


@dataclass
class Comparison:
    before_label: str
    after_label: str
    score_before: float
    score_after: float
    grade_before: str
    grade_after: str
    deltas: list[MetricDelta] = field(default_factory=list)
    flips: list[TaskFlip] = field(default_factory=list)
    turn_flips: list[TurnFlip] = field(default_factory=list)
    tolerance: float = 0.0
    rel_tolerance: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def score_delta(self) -> float:
        return round(self.score_after - self.score_before, 1)

    @property
    def regressions(self) -> list[MetricDelta]:
        return [d for d in self.deltas
                if d.is_regression(self.tolerance, self.rel_tolerance)]

    @property
    def improvements(self) -> list[MetricDelta]:
        return [d for d in self.deltas
                if d.is_improvement(self.tolerance, self.rel_tolerance)]

    @property
    def critical_regressions(self) -> list[MetricDelta]:
        """Regressions excluding efficiency trade-offs (cost, latency, call count)."""
        return [d for d in self.regressions if d.metric not in EFFICIENCY_METRICS]

    @property
    def efficiency_regressions(self) -> list[MetricDelta]:
        return [d for d in self.regressions if d.metric in EFFICIENCY_METRICS]

    @property
    def broken_tasks(self) -> list[TaskFlip]:
        return [f for f in self.flips if f.broke]

    @property
    def fixed_tasks(self) -> list[TaskFlip]:
        return [f for f in self.flips if f.fixed]

    @property
    def broken_turns(self) -> list[TurnFlip]:
        return [f for f in self.turn_flips if f.broke]

    @property
    def fixed_turns(self) -> list[TurnFlip]:
        return [f for f in self.turn_flips if not f.broke]

    def has_regressed(self, min_score_drop: float = 0.0, strict: bool = False) -> bool:
        """True if anything got materially worse.

        A regression is any out-of-tolerance correctness-metric drop, any task
        or conversation turn that flipped from passing to failing, or a headline score drop beyond
        ``min_score_drop``. With ``strict=True``, efficiency metrics (cost,
        latency, tool-call count) also count.
        """
        regressions = self.regressions if strict else self.critical_regressions
        return bool(
            regressions
            or self.broken_tasks
            or self.broken_turns
            or self.score_delta < -abs(min_score_drop)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before_label,
            "after": self.after_label,
            "score_before": self.score_before,
            "score_after": self.score_after,
            "score_delta": self.score_delta,
            "grade_before": self.grade_before,
            "grade_after": self.grade_after,
            "tolerance": self.tolerance,
            "rel_tolerance": self.rel_tolerance,
            "regressed": self.has_regressed(),
            "regressed_strict": self.has_regressed(strict=True),
            "regressions": [
                {"condition": d.condition, "metric": d.metric,
                 "before": d.before, "after": d.after, "delta": d.delta,
                 "efficiency": d.metric in EFFICIENCY_METRICS}
                for d in self.regressions
            ],
            "improvements": [
                {"condition": d.condition, "metric": d.metric,
                 "before": d.before, "after": d.after, "delta": d.delta}
                for d in self.improvements
            ],
            "broken_tasks": [
                {"condition": f.condition, "task": f.task_id} for f in self.broken_tasks
            ],
            "fixed_tasks": [
                {"condition": f.condition, "task": f.task_id} for f in self.fixed_tasks
            ],
            "broken_turns": [
                {"condition": f.condition, "task": f.task_id, "turn": f.turn}
                for f in self.broken_turns
            ],
            "fixed_turns": [
                {"condition": f.condition, "task": f.task_id, "turn": f.turn}
                for f in self.fixed_turns
            ],
            "warnings": self.warnings,
        }


def compare(
    before: dict[str, Any],
    after: dict[str, Any],
    tolerance: float = 0.0,
    metrics: list[str] | None = None,
    before_label: str = "before",
    after_label: str = "after",
    rel_tolerance: float = 0.0,
) -> Comparison:
    """Diff two scorecard dicts.

    ``metrics`` optionally restricts the diff to a subset of metric names.
    ``tolerance`` is an absolute band; ``rel_tolerance`` is a fraction of the
    baseline value. Per-unit noise floors apply on top of both.
    """
    cmp = Comparison(
        before_label=before_label,
        after_label=after_label,
        score_before=float(before.get("reliability_score", 0.0)),
        score_after=float(after.get("reliability_score", 0.0)),
        grade_before=str(before.get("grade", "?")),
        grade_after=str(after.get("grade", "?")),
        tolerance=tolerance,
        rel_tolerance=rel_tolerance,
    )

    # Comparing different agents or suites is usually a mistake, but sometimes
    # intentional (A/B-ing two agents), so warn rather than refuse.
    for key, label in (("agent", "agent"), ("suite", "suite")):
        if before.get(key) != after.get(key):
            cmp.warnings.append(
                f"{label} differs: {before.get(key)!r} -> {after.get(key)!r}"
            )

    meta = {**before.get("metrics_meta", {}), **after.get("metrics_meta", {})}
    before_conds = {c["condition"]: c for c in before.get("conditions", [])}
    after_conds = {c["condition"]: c for c in after.get("conditions", [])}

    for name in sorted(set(before_conds) - set(after_conds)):
        cmp.warnings.append(f"condition removed: {name!r}")
    for name in sorted(set(after_conds) - set(before_conds)):
        cmp.warnings.append(f"condition added: {name!r}")

    for cond in [c for c in after.get("conditions", []) if c["condition"] in before_conds]:
        name = cond["condition"]
        b_metrics = before_conds[name].get("metrics", {})
        a_metrics = cond.get("metrics", {})

        for metric in sorted(set(b_metrics) & set(a_metrics)):
            if metrics and metric not in metrics:
                continue
            info = meta.get(metric, {})
            cmp.deltas.append(
                MetricDelta(
                    condition=name,
                    metric=metric,
                    before=float(b_metrics[metric]),
                    after=float(a_metrics[metric]),
                    higher_is_better=bool(
                        info.get("higher_is_better", _FALLBACK_DIRECTION.get(metric, True))
                    ),
                    unit=str(info.get("unit", "")),
                )
            )

        for metric in sorted(set(a_metrics) - set(b_metrics)):
            cmp.warnings.append(f"metric added in {name!r}: {metric!r}")
        for metric in sorted(set(b_metrics) - set(a_metrics)):
            cmp.warnings.append(f"metric removed in {name!r}: {metric!r}")

        # Task-level flips
        b_tasks = {t["id"]: t for t in before_conds[name].get("tasks", [])}
        for task in cond.get("tasks", []):
            prev = b_tasks.get(task["id"])
            if prev is None:
                continue
            if bool(prev["passed"]) != bool(task["passed"]):
                cmp.flips.append(
                    TaskFlip(
                        condition=name,
                        task_id=task["id"],
                        before_passed=bool(prev["passed"]),
                        after_passed=bool(task["passed"]),
                    )
                )
            b_turns, a_turns = prev.get("turns", []), task.get("turns", [])
            if len(b_turns) != len(a_turns):
                # A rewritten script: turn N is no longer the same question.
                cmp.warnings.append(
                    f"turn count of {task['id']!r} in {name!r} changed: "
                    f"{len(b_turns)} -> {len(a_turns)}, turns not compared"
                )
                continue
            for bt, at in zip(b_turns, a_turns):
                if bool(bt["passed"]) != bool(at["passed"]):
                    cmp.turn_flips.append(TurnFlip(name, task["id"], int(at["turn"]),
                                                   bool(bt["passed"]), bool(at["passed"])))

    return cmp


def compare_files(
    before_path: str | Path,
    after_path: str | Path,
    tolerance: float = 0.0,
    metrics: list[str] | None = None,
    rel_tolerance: float = 0.0,
) -> Comparison:
    """Convenience wrapper: load two reports and diff them.

    Each path may be a file, a directory, or a glob (see
    :func:`resolve_report_path`). Labels use the *resolved* filename so the
    header is meaningful even when the user passed a directory.
    """
    before_file = resolve_report_path(before_path)
    after_file = resolve_report_path(after_path)
    return compare(
        load_report(before_file),
        load_report(after_file),
        tolerance=tolerance,
        metrics=metrics,
        before_label=before_file.name,
        after_label=after_file.name,
        rel_tolerance=rel_tolerance,
    )

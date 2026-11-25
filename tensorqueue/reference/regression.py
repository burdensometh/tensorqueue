"""Compare two device runs for semantic drift and scheduling regressions."""

from __future__ import annotations

from dataclasses import dataclass

from .audit import describe_paths
from .document import EvidenceError
from .timeline import analyze_timeline


@dataclass(frozen=True, slots=True)
class Limits:
    ticks: int | None = None
    queue_delay: int | None = None
    scratch: int | None = None
    arena: int | None = None

    def __post_init__(self):
        for value in (self.ticks, self.queue_delay, self.scratch, self.arena):
            if value is not None and (type(value) is not int or value < 0):
                raise EvidenceError("regression limits must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class Timing:
    submitted: int
    start: int | None
    end: int

    @classmethod
    def from_job(cls, row):
        return cls(row["submitted"], row["started"], row["ended"])

    @property
    def wait(self):
        return None if self.start is None else self.start - self.submitted

    @property
    def execution(self):
        return None if self.start is None else self.end - self.start


def _compare_timing(before: Timing, after: Timing):
    return {
        "submitted": after.submitted - before.submitted,
        "queue_wait": None if None in (after.wait, before.wait) else after.wait - before.wait,
        "execution": None if None in (after.execution, before.execution) else after.execution - before.execution,
        "settled": after.end - before.end,
    }


def _actions(document):
    return [row["kind"] for row in document["actions"]]


def _commands(document):
    return {row["command"]["label"]: row["command"] for row in document["admissions"]}


def _observations(document):
    return {
        row["name"]: {
            "action": row["action"], "view": row["view"], "values": row["values"],
        }
        for row in document["observations"]
    }


def _compact_priors(row, labels):
    return {
        labels[item["ticket"]]: item["reasons"]
        for item in row["dependencies"]
    }


def _compact_accesses(admission):
    return sorted(
        (
            row["view"], row["allocation"], row["generation"],
            row["mode"], row["start"], row["stop"],
        )
        for row in admission["accesses"]
    )


def _index(document):
    labels = {row["ticket"]: row["label"] for row in document["jobs"]}
    admissions = {row["ticket"]: row for row in document["admissions"]}
    rows = {}
    for row in document["jobs"]:
        ticket = row["ticket"]
        rows[row["label"]] = {
            "state": row["state"],
            "error": row["error"],
            "stream": row["stream"],
            "prerequisites": _compact_priors(row, labels),
            "accesses": _compact_accesses(admissions[ticket]),
        }
    return rows


def _reported_arena_peak(evidence):
    summary = evidence["summary"]["storage"]
    if not isinstance(summary, dict) or not isinstance(summary.get("arena"), dict):
        raise EvidenceError("expected arena summary in evidence")
    peak = summary["arena"].get("peak")
    if type(peak) is not int or peak < 0:
        raise EvidenceError("invalid arena peak")
    return peak


def _differences(before, after, limit):
    fields = (
        ("actions", _actions),
        ("commands", _commands),
        ("outputs", lambda row: row["outputs"]),
        ("observations", _observations),
        ("jobs", _index),
    )
    result = []
    for section, select in fields:
        for row in describe_paths(select(before), select(after), f"$.{section}"):
            result.append(row.to_dict())
            if len(result) == limit:
                return result
    return result


def _compare_metrics(before, after, before_timeline, after_timeline, limits):
    specs = (
        ("ticks", before_timeline["ticks"], after_timeline["ticks"], limits.ticks),
        ("queue_delay", before_timeline["max_queue_delay"], after_timeline["max_queue_delay"], limits.queue_delay),
        ("scratch", before_timeline["scratch_peak"], after_timeline["scratch_peak"], limits.scratch),
        ("arena", _reported_arena_peak(before), _reported_arena_peak(after), limits.arena),
    )
    samples = {}
    violated = []
    for name, previous, current, increase in specs:
        samples[name] = {"before": previous, "after": current, "delta": current - previous}
        if increase is not None and current > previous + increase:
            violated.append({"metric": name, "allowed_increase": increase, **samples[name]})
    return samples, violated


def _job_deltas(before, after):
    rows = []
    mapping = {row["label"]: row for row in before["jobs"]}
    for row in after["jobs"]:
        label = row["label"]
        if label not in mapping:
            continue
        delta = _compare_timing(Timing.from_job(mapping[label]), Timing.from_job(row))
        if any(value not in (None, 0) for value in delta.values()):
            rows.append({"label": label, **delta})
    rows.sort(key=lambda row: (-abs(row["settled"]), row["label"]))
    return rows


def compare(before, after, limits=None, *, difference_limit=20):
    if type(difference_limit) is not int or difference_limit < 1:
        raise EvidenceError("difference limit must be positive")
    if limits is None:
        limits = Limits()
    before_timeline = analyze_timeline(before)
    after_timeline = analyze_timeline(after)
    metrics, violations = _compare_metrics(before, after, before_timeline, after_timeline, limits)
    differences = _differences(before, after, difference_limit)
    return {
        "ok": not differences and not violations,
        "semantic_differences": differences,
        "metrics": metrics,
        "limit_violations": violations,
        "job_timing_changes": _job_deltas(before, after)[:difference_limit],
    }
